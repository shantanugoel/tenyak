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
use tenyak_engine::arch::nemochonk::vision::NemoVisionTower;
use tenyak_engine::checkkit;
use tenyak_engine::runner::ImageInput;
use tenyak_engine::golden::Golden;
use tenyak_engine::vision::{Grid, VisionTower};
use tenyak_model::{Config, ModelConfig, VisionArchConfig};

fn main() {
    // The splice is read out of the embedding matrix, so stop right after it: the
    // forward always runs zero layers, whatever the caller set.  The override goes
    // above the snapshot, so the banner shows it too.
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
    let mcfg = ModelConfig::from_dir(model_dir).expect("model config");
    if matches!(mcfg.arch, tenyak_model::ArchConfig::NemoChonk(_)) {
        let ok = run_nemo(&args, model_dir, golden_dir, &mcfg);
        std::process::exit(if ok { 0 } else { 1 });
    }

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

fn run_nemo(args: &[String], model_dir: &Path, golden_dir: &Path, mcfg: &ModelConfig) -> bool {
    let vcfg = match &mcfg.vision {
        Some(VisionArchConfig::Nemo(v)) => v.clone(),
        _ => panic!("expected NemoChonk vision_config"),
    };
    let image_token = mcfg.image_token_id.expect("image_token_id") as u32;
    let hidden = mcfg.common.hidden_size;
    let opt = |flag: &str| -> Option<String> {
        args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1).cloned())
    };
    let max_image = args.iter().any(|a| a == "--max-image");
    let golden = if golden_dir.join("vision.safetensors").is_file() {
        Golden::open(&golden_dir.join("vision.safetensors")).expect("golden")
    } else if golden_dir.join("goldens/fp32/vision.safetensors").is_file() {
        Golden::open(&golden_dir.join("goldens/fp32/vision.safetensors")).expect("golden")
    } else {
        panic!("{}: no vision.safetensors", golden_dir.display());
    };
    let case = match opt("--case") {
        Some(c) => c,
        None => golden
            .names()
            .into_iter()
            .find_map(|n| n.strip_suffix(".inputs.patches").map(str::to_string))
            .expect("no case in golden"),
    };
    let patches = golden.f32s(&format!("{case}.inputs.patches")).expect("patches");
    let grids = golden.ints(&format!("{case}.inputs.grids")).expect("grids");
    let patch_counts: Vec<usize> = golden
        .ints(&format!("{case}.inputs.patch_counts"))
        .expect("patch_counts")
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let merged_counts: Vec<usize> = golden
        .ints(&format!("{case}.inputs.merged_counts"))
        .expect("merged_counts")
        .into_iter()
        .map(|v| v as usize)
        .collect();
    let row_len = vcfg.patch_elems();
    let mut images = Vec::new();
    let mut off = 0usize;
    for (j, &n) in patch_counts.iter().enumerate() {
        let rows = grids[2 * j] as u32;
        let cols = grids[2 * j + 1] as u32;
        images.push(ImageInput {
            pixel_values: patches[off * row_len..(off + n) * row_len].to_vec(),
            grid: [1, rows, cols],
        });
        off += n;
    }
    let merged: usize = merged_counts.iter().sum();
    let total_patches: usize = patch_counts.iter().sum();

    let build_tokens = |images: &[ImageInput]| -> (Vec<u32>, Vec<usize>) {
        let pre = [11u32, 123, 45];
        let post = [67u32, 89];
        let mut tokens = pre.to_vec();
        for img in images {
            let rows = img.grid[1] as usize / vcfg.spatial_merge_size;
            let cols = img.grid[2] as usize / vcfg.spatial_merge_size;
            for row in 0..rows {
                tokens.extend(std::iter::repeat_n(image_token, cols));
                tokens.push(if row + 1 == rows {
                    vcfg.image_end_token_id as u32
                } else {
                    vcfg.image_break_token_id as u32
                });
            }
        }
        tokens.extend_from_slice(&post);
        let positions = tokens
            .iter()
            .enumerate()
            .filter(|(_, &x)| x == image_token)
            .map(|(i, _)| i)
            .collect();
        (tokens, positions)
    };
    let (tokens, positions) = build_tokens(&images);
    let t = tokens.len();
    let mut ok = true;
    println!(
        "nemochonk visionfwd: case {case}, {} image(s), {tokens_len} tokens ({merged} [IMG]), hidden {hidden}",
        images.len(),
        tokens_len = t
    );
    // Two forwards of the same t tokens run on one engine (with and without images),
    // and the slot keeps its length between them; with --max-image the same engine also
    // runs the largest image, so size its rows, context and vision workspace for both.
    let max_img_rows = 110 / vcfg.spatial_merge_size;
    let max_img_cols = 110 / vcfg.spatial_merge_size;
    let max_img_tokens = 3 + max_img_rows * (max_img_cols + 1) + 2;
    let max_tokens = if max_image { t.max(16).max(max_img_tokens) } else { t.max(16) };
    let max_len = if max_image { (2 * t).max(max_img_tokens + 16) } else { (2 * t).max(64) };
    let mut engine =
        checkkit::build(checkkit::options(model_dir, max_tokens, 1, max_len, 1)).expect("engine");
    let vis_patches = images
        .iter()
        .map(|i| i.grid[1] as usize * i.grid[2] as usize)
        .sum::<usize>()
        .max(1200)
        .max(if max_image { 110 * 110 } else { 0 });
    engine.enable_vision(vis_patches).expect("enable_vision");
    engine.set_capture(true);
    engine
        .forward_with_images(0, &tokens, &images)
        .expect("forward_with_images");
    let (caps_img, _) = engine.take_captures();
    let emb_img = caps_img
        .iter()
        .find(|(n, _)| n == "embedding")
        .map(|(_, v)| v.clone())
        .expect("embedding capture");
    engine.set_capture(true);
    engine
        .forward_with_images(0, &tokens, &[])
        .expect("forward (text only)");
    let (caps_txt, _) = engine.take_captures();
    let emb_txt = caps_txt
        .iter()
        .find(|(n, _)| n == "embedding")
        .map(|(_, v)| v.clone())
        .expect("embedding capture");
    assert_eq!(emb_img.len(), t * hidden);
    assert_eq!(emb_txt.len(), t * hidden);
    let stream = Stream::new().expect("stream");
    let mut tower = NemoVisionTower::load(engine.store().clone(), &vcfg, total_patches.max(1200))
        .expect("nemochonk tower");
    let out = tower.encode(&stream, &images).expect("encode");
    assert_eq!(out.len(), merged * hidden);
    let (mut changed_wrong, mut unchanged_wrong) = (0usize, 0usize);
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
        "rows changed: {} expected; {unchanged_wrong} placeholders left untouched, {changed_wrong} text rows modified",
        positions.len()
    );
    ok &= unchanged_wrong == 0 && changed_wrong == 0;
    let mut mismatched = 0usize;
    let mut worst = 0f32;
    for (j, &p) in positions.iter().enumerate() {
        let row = &emb_img[p * hidden..(p + 1) * hidden];
        let want = &out[j * hidden..(j + 1) * hidden];
        if row.iter().zip(want).any(|(a, b)| a != b) {
            mismatched += 1;
            let d = row.iter().zip(want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            worst = worst.max(d);
        }
    }
    println!(
        "image rows matching the tower's output bit for bit: {} of {} (worst abs diff {worst:.3e})",
        positions.len() - mismatched,
        positions.len()
    );
    ok &= mismatched == 0;

    let mut short = tokens.clone();
    if let Some(i) = short.iter().position(|&x| x == image_token) {
        short.remove(i);
    }
    let err = engine.forward_with_images(0, &short, &images);
    match &err {
        Ok(_) => {
            println!("placeholder-count mismatch: ACCEPTED (BAD)");
            ok = false;
        }
        Err(e) => println!("placeholder-count mismatch rejected: {e}"),
    }
    // The real checkpoint fits one engine at a time: release the vision-enabled engine
    // and the standalone tower before building the bare engine that also runs max-image.
    drop(tower);
    drop(engine);
    let mut bare =
        checkkit::build(checkkit::options(model_dir, max_tokens, 1, max_len, 1)).expect("engine");
    match bare.forward_with_images(0, &tokens, &images) {
        Ok(_) => {
            println!("forward with images and no tower: ACCEPTED (BAD)");
            ok = false;
        }
        Err(e) => println!("forward with images and no tower rejected: {e}"),
    }
    if max_image {
        // The maximum image: 110x110 patches -> 55x55 merged tokens, 55 rows of
        // 55 [IMG] + terminator = 3,080 prompt tokens (12,100 patches).
        let grid = [1u32, 110, 110];
        let n = 110 * 110 * row_len;
        let mut s: u64 = 0x1234_5678;
        let pv: Vec<f32> = (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
            })
            .collect();
        let big = vec![ImageInput { pixel_values: pv, grid }];
        let (btokens, bpos) = build_tokens(&big);
        let bt = btokens.len();
        bare.enable_vision(110 * 110).expect("enable_vision max image");
        bare.forward_with_images(0, &btokens, &big)
            .unwrap_or_else(|err| panic!("max image forward failed: {err}"));
        println!(
            "max image: grid {grid:?}, {} patches, {bt} prompt tokens, {} [IMG] tokens: forward ok",
            sum_patches(&big),
            bpos.len()
        );
        ok &= bpos.len() == 55 * 55;
    }
    if ok {
        println!("\nPASS");
    } else {
        println!("\nFAIL");
    }
    ok
}

fn sum_patches(images: &[ImageInput]) -> usize {
    images.iter().map(|i| i.grid[1] as usize * i.grid[2] as usize).sum()
}
