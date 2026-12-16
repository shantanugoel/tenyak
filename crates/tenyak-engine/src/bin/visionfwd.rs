//! Verifies the text-side integration: image embeddings land on the
//! `image_token_id` rows of the embedding matrix, in order, and nowhere else.
//!
//! ```text
//! ./target/release/visionfwd models/qwen4-35b-a3b refdata/oracle/vision
//! ```
//!
//! This is deliberately *not* a full 27-layer run.  The splice is the only
//! thing `forward.rs` contributes, and it happens between `gather_rows` and
//! `repeat_streams`, so `TENYAK_CHECK=max-layers=0` (set below) stops the forward
//! immediately after the embedding stage.  That keeps the check cheap while
//! still running the real `Engine` on the real checkpoint — the point is that
//! the integration path is exercised, not that 100 GiB of text weights are
//! pushed through 48 layers for a check that only reads one buffer.
//!
//! Three things are asserted:
//!
//! 1. **Exactly the placeholder rows change.**  Run the same token sequence
//!    with and without images and compare the captured `[T, hidden]` embedding
//!    matrix: the rows whose token is `image_token_id` must differ, every other
//!    row must be bit-identical.
//! 2. **The changed rows are the tower's output, bit for bit**, in image order.
//! 3. **A wrong placeholder count is rejected** rather than silently
//!    misaligned, because a misalignment here would put image content on text
//!    tokens with no error anywhere.

use std::path::Path;

use tenyak_cuda::Stream;
use tenyak_engine::checkkit;
use tenyak_engine::forward::ImageInput;
use tenyak_engine::golden::Golden;
use tenyak_engine::vision::{Grid, VisionTower};
use tenyak_model::Config;

fn main() {
    // The splice is read out of the embedding matrix, so stop right after it: the
    // forward always runs zero layers, whatever the caller set.  The override goes
    // above the snapshot, so the banner shows it too.
    std::env::remove_var("TENYAK_MAX_LAYERS");  // deprecated alias, goes in 0.11.0 (#108)
    std::env::set_var(
        "TENYAK_CHECK",
        knobs::ns::with_entry(std::env::var("TENYAK_CHECK").ok().as_deref(), "max-layers", Some("0")),
    );
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    if args.len() < 3 {
        eprintln!("usage: visionfwd <model-dir> <golden-dir>");
        std::process::exit(2);
    }
    let model_dir = Path::new(&args[1]);
    let golden_dir = Path::new(&args[2]);

    let full = Config::load(model_dir).expect("config");
    let vcfg = full
        .vision_config
        .as_ref()
        .expect("the checkpoint has no vision_config")
        .clone();
    let image_token = full.image_token_id.expect("image_token_id") as u32;
    let hidden = full.text_config.hidden_size;

    let golden = Golden::open(&golden_dir.join("vision_sdpa.safetensors")).expect("golden");
    let pixel_values: Vec<f32> = golden.f32s("pixel_values").expect("pixel_values");
    let grid: Vec<Grid> = golden
        .ints("grid_thw")
        .expect("grid_thw")
        .as_chunks::<3>().0.iter()
        .map(|c| [c[0] as u32, c[1] as u32, c[2] as u32])
        .collect();
    let merged: usize = grid
        .iter()
        .map(|g| {
            g[0] as usize * g[1] as usize * g[2] as usize
                / (vcfg.spatial_merge_size * vcfg.spatial_merge_size)
        })
        .sum();

    // A prompt shaped like a real one: text, vision_start, N placeholders,
    // vision_end, text.  The text ids are arbitrary but fixed.
    let pre = [9707u32, 11, 1879, 0, 248053];
    let post = [248054u32, 13, 1879];
    let mut tokens: Vec<u32> = pre.to_vec();
    tokens.extend(std::iter::repeat_n(image_token, merged));
    tokens.extend_from_slice(&post);
    let t = tokens.len();
    let positions: Vec<usize> = tokens
        .iter()
        .enumerate()
        .filter(|(_, &x)| x == image_token)
        .map(|(i, _)| i)
        .collect();
    println!(
        "prompt: {t} tokens, {} image placeholders at {:?}..{:?}, hidden {hidden}",
        positions.len(),
        positions.first().unwrap(),
        positions.last().unwrap()
    );

    let images = vec![ImageInput {
        pixel_values: pixel_values.clone(),
        grid: grid[0],
    }];

    let mut engine = checkkit::build(checkkit::options(model_dir, t.max(16), 1, t.max(64), 1)).expect("engine");
    engine.enable_vision(1200).expect("enable_vision");
    engine.set_capture(true);

    // ---- run 1: with images ---------------------------------------------
    engine
        .forward_with_images(0, &tokens, &images)
        .expect("forward_with_images");
    let (caps_img, _) = engine.take_captures();
    let emb_img: Vec<f32> = caps_img
        .iter()
        .find(|(n, _)| n == "embed_tokens.out")
        .map(|(_, v)| v.clone())
        .expect("embed_tokens.out capture");

    // ---- run 2: the same tokens, no images ------------------------------
    engine.set_capture(true);
    engine
        .forward_with_images(0, &tokens, &[])
        .expect("forward (text only)");
    let (caps_txt, _) = engine.take_captures();
    let emb_txt: Vec<f32> = caps_txt
        .iter()
        .find(|(n, _)| n == "embed_tokens.out")
        .map(|(_, v)| v.clone())
        .expect("embed_tokens.out capture");

    assert_eq!(emb_img.len(), t * hidden);
    assert_eq!(emb_txt.len(), t * hidden);

    // ---- the tower's own output, for comparison --------------------------
    let stream = Stream::new().expect("stream");
    let store = engine.store().clone();
    let mut tower = VisionTower::new(&store, &vcfg, 1200).expect("tower");
    let out = tower.encode(&stream, &pixel_values, &grid).expect("encode");
    assert_eq!(out.rows(), merged);

    let mut ok = true;

    // 1. exactly the placeholder rows changed
    let mut changed_wrong = 0usize;
    let mut unchanged_wrong = 0usize;
    for (i, (a, b)) in emb_img.chunks(hidden).zip(emb_txt.chunks(hidden)).enumerate() {
        let differs = a.iter().zip(b).any(|(x, y)| x != y);
        let is_img = positions.contains(&i);
        if is_img && !differs {
            unchanged_wrong += 1;
        }
        if !is_img && differs {
            changed_wrong += 1;
        }
    }
    println!(
        "rows changed: {} expected; {unchanged_wrong} placeholders left untouched, \
         {changed_wrong} text rows modified",
        positions.len()
    );
    ok &= unchanged_wrong == 0 && changed_wrong == 0;

    // 2. the changed rows are the tower's output, bit for bit, in order
    let mut mismatched = 0usize;
    let mut worst = 0f32;
    for (j, &p) in positions.iter().enumerate() {
        let row = &emb_img[p * hidden..(p + 1) * hidden];
        let want = &out.tokens[j * hidden..(j + 1) * hidden];
        let bad = row.iter().zip(want).filter(|(a, b)| a != b).count();
        if bad > 0 {
            mismatched += 1;
            let d = row
                .iter()
                .zip(want)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            worst = worst.max(d);
        }
    }
    println!(
        "image rows matching the tower's output bit for bit: {} of {} (worst abs diff {worst:.3e})",
        positions.len() - mismatched,
        positions.len()
    );
    ok &= mismatched == 0;

    // 3. a wrong placeholder count must be an error, not a misalignment
    let mut short = tokens.clone();
    short.retain(|&x| x != image_token);
    short.insert(pre.len(), image_token); // one placeholder short
    let err = engine.forward_with_images(0, &short, &images);
    match &err {
        Ok(_) => {
            println!("placeholder-count mismatch: ACCEPTED (BAD)");
            ok = false;
        }
        Err(e) => println!("placeholder-count mismatch rejected: {e}"),
    }

    // and with images but no tower at all
    let mut bare = checkkit::build(checkkit::options(model_dir, t.max(16), 1, t.max(64), 1)).expect("engine");
    match bare.forward_with_images(0, &tokens, &images) {
        Ok(_) => {
            println!("forward with images and no tower: ACCEPTED (BAD)");
            ok = false;
        }
        Err(e) => println!("forward with images and no tower rejected: {e}"),
    }

    if ok {
        println!("\nPASS");
    } else {
        println!("\nFAIL");
        std::process::exit(1);
    }
}
