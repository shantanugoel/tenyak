//! An image request end to end against upstream: the engine vs
//! `tools/oracle/mm_dump.py` (HF `Qwen4MoeForConditionalGeneration` on the
//! same checkpoint, image and prompt).
//!
//! ```text
//! ./target/release/mmcheck models/qwen4-35b-a3b refdata/mm/ref [--image refdata/test-image.png]
//! ./target/release/mmcheck ... --inject-vision refdata/oracle/vision   # upstream's tower stream
//! ./target/release/mmcheck ... --spec 160          # speculative decoding after an image (below)
//! ./target/release/mmcheck models/qwen4-35b-a3b refdata/mm/video-ref   # a video (mm_video_dump.py)
//! ./target/release/mmcheck ... --spec 160 --drafter dflash2 --drafter-dir models/dflash2
//! ```
//!
//! `--spec N` runs the scheduler instead: the image request alone, then the
//! image request twice next to the same prompt without its image (three
//! sequences, the multi-sequence path), each generating `N` greedy tokens with
//! speculation off and then on.  The outputs must be identical, and the
//! drafts accepted show the head (or DFlash2) keeps working past the image.
//!
//! ```text
//! ```
//!
//! What it checks:
//!
//! 1. with `--image`, that our processor's `pixel_values` equal HF's, bit for bit;
//! 2. the rotary rows: every text row's equals upstream's M-RoPE position, and
//!    every image row's cos/sin in the device table equals the row computed from
//!    upstream's `(t, h, w)` positions;
//! 3. one prefill of the whole prompt: argmax agreement over every row and the
//!    logits of the last rows against HF's;
//! 4. greedy decoding after it, token for token against HF's `generate`.
//!
//! A video reference (`mm_video_dump.py`, marked by a `video` tensor) is run
//! the way the server runs one: each frame pair is an image of grid
//! `(1, h, w)` behind `<|video_pad|>` placeholders, with the timestamp text
//! between pairs; upstream splits `video_grid_thw` the same way.
//!
//! Exit status 1 if the rotary rows or the greedy tokens differ.

use std::path::Path;

use tenyak_cuda::testutil::diff;
use tenyak_engine::checkkit;
use tenyak_engine::runner::ImageInput;
use tenyak_engine::golden::Golden;
use tenyak_engine::scheduler::{SPEC_MAX_K, SPEC_MAX_ROWS};
use tenyak_engine::Scheduler;
use tenyak_model::{Config, ModelArch, ModelConfig};

/// The verdicts compare argmaxes, which skip a NaN, so non-finite logits are their own failure.
fn non_finite(what: &str, logits: &[f32]) -> bool {
    let n = logits.iter().filter(|x| !x.is_finite()).count();
    if n > 0 {
        println!("FAIL: {what}: {n} non-finite logits");
    }
    n > 0
}

fn argmax(v: &[f32]) -> usize {
    let mut b = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[b] {
            b = i;
        }
    }
    b
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    if args.len() < 3 {
        eprintln!("usage: mmcheck <model-dir> <ref-dir> [--image PNG] [--spec N]");
        std::process::exit(2);
    }
    let dir = Path::new(&args[1]);
    let ref_dir = Path::new(&args[2]);
    let mcfg = ModelConfig::from_dir(dir).expect("model config");
    match mcfg.common.arch {
        ModelArch::Inkling2Loop => {
            run_inkling2(dir, ref_dir, &mcfg, &args);
            return;
        }
        ModelArch::Qwen4Moe => {}
    }

    let g = Golden::open(&ref_dir.join("mm.safetensors")).expect("mm.safetensors");
    let ids: Vec<u32> = g.ints("input_ids").expect("input_ids").iter().map(|&x| x as u32).collect();
    let pixel_values = g.f32s("pixel_values").expect("pixel_values");
    let gr = g.ints("grid_thw").expect("grid_thw");
    let grid = [gr[0] as u32, gr[1] as u32, gr[2] as u32];
    let is_video = g.has("video");
    let pos = g.ints("position_ids").expect("position_ids");
    let last = g.f32s("last_logits").expect("last_logits");
    let pam = g.ints("prompt_argmax").expect("prompt_argmax");
    let gen: Vec<u32> = g.ints("gen").expect("gen").iter().map(|&x| x as u32).collect();
    let t = ids.len();
    let full = Config::load(dir).expect("config");
    let vocab = full.text_config.vocab_size;
    let k_last = last.len() / vocab;
    let mut bad = false;
    // the placeholder id, and the vision inputs in prompt order
    let placeholder = if is_video {
        full.video_token_id.expect("video_token_id")
    } else {
        full.image_token_id.expect("image_token_id")
    };
    let inputs: Vec<ImageInput> = if grid[0] == 0 {
        Vec::new()
    } else if is_video {
        let per = (grid[1] * grid[2]) as usize;
        let row = pixel_values.len() / (grid[0] as usize * per);
        pixel_values
            .chunks_exact(per * row)
            .map(|c| ImageInput { pixel_values: c.to_vec(), grid: [1, grid[1], grid[2]] })
            .collect()
    } else {
        vec![ImageInput { pixel_values: pixel_values.clone(), grid }]
    };
    let max_patches = inputs.iter().map(|x| (x.grid[0] * x.grid[1] * x.grid[2]) as usize).max().unwrap_or(0);

    if let Some(i) = args.iter().position(|a| a == "--image") {
        let img_path = args.get(i + 1).expect("--image requires a path");
        let png = std::fs::read(img_path).expect("image");
        let (ours, og) = tenyak_engine::imageproc::process_image(&png).expect("process");
        let same = og == grid && ours.len() == pixel_values.len()
            && ours.iter().zip(&pixel_values).all(|(a, b)| a.to_bits() == b.to_bits());
        println!("pixel_values: ours {:?} {} values, HF {:?} {} values: {}", og, ours.len(), grid, pixel_values.len(),
            if same { "bit-identical" } else { "DIFFER" });
        bad |= !same;
    }

    if let Some(i) = args.iter().position(|a| a == "--spec") {
        let n: usize = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(128);
        let ok = spec_check(dir, &ids, inputs, placeholder, n);
        std::process::exit(if ok && !bad { 0 } else { 1 });
    }

    let max_len = t + gen.len() + 16;
    let mut e = checkkit::build(checkkit::options(dir, t, 1, max_len, t)).expect("engine");
    // a text-only control run has an empty grid
    let images: Vec<ImageInput> = if inputs.is_empty() {
        Vec::new()
    } else {
        e.enable_vision(max_patches).expect("vision");
        // --inject-vision DIR: replay upstream's stream into the merger (the
        // vision golden of this image), isolating the tower's bf16 drift
        if let Some(i) = args.iter().position(|a| a == "--inject-vision") {
            let vdir = args.get(i + 1).expect("--inject-vision requires a dir");
            let vg = Golden::open(&Path::new(vdir).join("vision_sdpa.safetensors")).expect("vision golden");
            let last = (0..64).rev().find(|l| vg.has(&format!("block.{l}.hidden_out"))).expect("blocks");
            let m = vg.f32s(&format!("block.{last}.hidden_out")).expect("merger input");
            e.vision_mut().unwrap().set_injection(None, Some(m));
            println!("vision: upstream's stream injected before the merger (after block {last})");
        }
        inputs
    };
    let rows: Vec<usize> = (0..t).collect();
    let t0 = std::time::Instant::now();
    let logits = e.forward_rows_with_images(&ids, &vec![0; t], &rows, &images).expect("prefill");
    println!("prefill of {t} tokens ({} image) in {:.1} ms", images.len(), t0.elapsed().as_secs_f64() * 1e3);

    // ---- rotary rows -------------------------------------------------------
    let image_token = placeholder as u32;
    let rd = e.as_qwen4().rope.rotary_dim;
    let mut cos = vec![0f32; e.as_qwen4().rope.cos.bytes() / 4];
    let mut sin = vec![0f32; e.as_qwen4().rope.sin.bytes() / 4];
    e.as_qwen4().rope.cos.copy_to_host(&mut cos).expect("cos");
    e.as_qwen4().rope.sin.copy_to_host(&mut sin).expect("sin");
    let (mut text_bad, mut img_bad, mut n_img) = (0usize, 0usize, 0usize);
    for (r, &tok) in ids.iter().enumerate() {
        let p = [pos[r], pos[t + r], pos[2 * t + r]];
        let row = e.rope_row(0, r) as usize;
        if tok == image_token {
            n_img += 1;
            let (wc, ws) = tenyak_engine::rope::mrope_rows(&e.as_qwen4().cfg, &[p]);
            if cos[row * rd..(row + 1) * rd] != wc[..] || sin[row * rd..(row + 1) * rd] != ws[..] {
                img_bad += 1;
            }
        } else if p[0] != p[1] || p[0] != p[2] || row as i64 != p[0] {
            text_bad += 1;
        }
    }
    println!(
        "rotary rows: {} text rows, {text_bad} off upstream's position; {n_img} image rows, {img_bad} whose cos/sin differ",
        t - n_img
    );
    bad |= text_bad + img_bad > 0;

    // ---- prefill logits ----------------------------------------------------
    bad |= non_finite("prefill", &logits);
    let agree = (0..t).filter(|&r| argmax(&logits[r * vocab..(r + 1) * vocab]) as i64 == pam[r]).count();
    let agree_txt = (0..t)
        .filter(|&r| ids[r] != image_token)
        .filter(|&r| argmax(&logits[r * vocab..(r + 1) * vocab]) as i64 == pam[r])
        .count();
    println!("prompt argmax vs HF: {agree}/{t} rows agree ({agree_txt}/{} text rows)", t - n_img);
    let (mut sum_mean, mut sum_max) = (0f64, 0f64);
    for j in 0..k_last {
        let r = t - k_last + j;
        let ours = &logits[r * vocab..(r + 1) * vocab];
        let want = &last[j * vocab..(j + 1) * vocab];
        let maxd = diff(ours, want).max_abs;
        let mean = ours.iter().zip(want).map(|(a, b)| (a - b).abs()).sum::<f32>() / vocab as f32;
        sum_mean += mean as f64;
        sum_max += maxd as f64;
        if std::env::var("MMCHECK_ROWS").is_ok() {
            println!("  row {r}: max |dlogit| {maxd:.4}, mean {mean:.5}, argmax ours {} HF {}", argmax(ours), argmax(want));
        }
    }
    let am = (0..k_last)
        .filter(|&j| {
            let r = t - k_last + j;
            argmax(&logits[r * vocab..(r + 1) * vocab]) == argmax(&last[j * vocab..(j + 1) * vocab])
        })
        .count();
    println!(
        "last {k_last} rows: mean |dlogit| {:.4}, mean of row max |dlogit| {:.3}, argmax agree {am}/{k_last}",
        sum_mean / k_last as f64,
        sum_max / k_last as f64
    );

    // MMCHECK_SAVE=FILE: the last rows' logits as raw f32, for A/B comparisons
    if let Ok(path) = std::env::var("MMCHECK_SAVE") {
        let rows = &logits[(t - k_last) * vocab..t * vocab];
        let bytes: Vec<u8> = rows.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&path, bytes).expect("save");
    }

    // ---- greedy decode -----------------------------------------------------
    let mut tok = argmax(&logits[(t - 1) * vocab..t * vocab]) as u32;
    let mut out = vec![tok];
    // our logit gap between our pick and HF's at each step, to tell a near-tie
    // flip (a gap well inside the measured logit drift) from a real error
    let gap = |l: &[f32], i: usize| l[argmax(l)] - l[gen.get(i).copied().unwrap_or(0) as usize];
    let mut gaps = vec![gap(&logits[(t - 1) * vocab..t * vocab], 0)];
    // after a divergence, keep feeding HF's tokens (teacher forcing): a
    // near-tie flip leaves every later step agreeing; a real error does not
    let mut forced: Option<usize> = None;
    let mut forced_miss: Vec<(usize, f32)> = Vec::new();
    while out.len() < gen.len() {
        let i = out.len();
        if forced.is_none() && out[i - 1] != gen[i - 1] {
            forced = Some(i - 1);
        }
        let feed = if forced.is_some() { gen[i - 1] } else { tok };
        let l = e.forward(0, &[feed]).expect("decode");
        bad |= non_finite(&format!("decode step {i}"), &l[..vocab]);
        tok = argmax(&l[..vocab]) as u32;
        gaps.push(gap(&l[..vocab], i));
        if forced.is_some() && tok != gen[i] {
            forced_miss.push((i, gaps[i]));
        }
        out.push(tok);
    }
    if let Some(f) = forced {
        println!(
            "teacher-forced on HF's tokens after token {f}: {} of {} later steps agree with HF{}",
            gen.len() - 1 - f - forced_miss.len(),
            gen.len() - 1 - f,
            if forced_miss.is_empty() { String::new() } else { format!("; misses (step, gap): {forced_miss:?}") }
        );
        // the greedy run's own tokens stop at the divergence
        out.truncate(f + 1);
        out.resize(gen.len(), u32::MAX);
    }
    match (0..gen.len()).find(|&i| out[i] != gen[i]) {
        None => println!("greedy: {} tokens identical to HF", gen.len()),
        Some(i) => {
            println!(
                "greedy: DIFFERS at token {i} of {}: ours {} HF {} (our logit for ours - for HF's: {:.4})",
                gen.len(),
                out[i],
                gen[i],
                gaps[i]
            );
            println!("  ours {:?}\n  HF   {:?}", out, gen);
            bad = true;
        }
    }
    std::process::exit(if bad { 1 } else { 0 });
}

/// Greedy generation through the scheduler with speculation off, then on:
/// identical outputs, and the acceptance it got.
fn spec_check(dir: &Path, ids: &[u32], images: Vec<ImageInput>, image_token: u64, n: usize) -> bool {
    // the same prompt without its image: drop the placeholders and the
    // vision_start / vision_end around them
    let first = ids.iter().position(|&x| x as u64 == image_token).expect("an image");
    let last = ids.iter().rposition(|&x| x as u64 == image_token).unwrap();
    let mut text: Vec<u32> = ids[..first.saturating_sub(1)].to_vec();
    text.extend_from_slice(&ids[(last + 2).min(ids.len())..]);

    let slots = 3;
    let budget = 2 * ids.len() + text.len() + SPEC_MAX_ROWS;
    let mut e = checkkit::build(checkkit::options(dir, budget, slots, ids.len() + n + 32, slots.max(SPEC_MAX_K + 1).max(SPEC_MAX_ROWS)))
        .expect("engine");
    let max_patches = images.iter().map(|x| (x.grid[0] * x.grid[1] * x.grid[2]) as usize).max().expect("an image");
    e.enable_vision(max_patches).expect("vision");
    let dflash = e.enable_planned_dflash().expect("dflash");
    let mut sched = Scheduler::new(e, budget, budget).expect("scheduler");
    let k0 = sched.speculative();
    if k0 == 0 {
        println!("speculation is off (`--spec-k 0`?)");
        return false;
    }
    let drafter = if dflash { "DFlash2" } else { "MTP" };
    let mut ok = true;
    for (label, reqs) in [
        ("1 image request", vec![true]),
        ("2 image requests + 1 text request", vec![true, false, true]),
    ] {
        let mut outs: Vec<Vec<Vec<u32>>> = Vec::new();
        let mut stats = (0u64, 0u64);
        let mut ms = [0f64; 2];
        for (pass, k) in [0usize, k0].into_iter().enumerate() {
            sched.set_speculative(k);
            let (s0, a0) = sched.spec_stats();
            let mut idv = Vec::new();
            for &img in &reqs {
                let id = if img {
                    sched.submit_with(ids.to_vec(), n, images.clone(), Some(image_token), Vec::new(), None).expect("submit")
                } else {
                    sched.submit(text.clone(), n)
                };
                idv.push(id);
            }
            let t0 = std::time::Instant::now();
            while !sched.is_idle() {
                sched.step().expect("step");
            }
            ms[pass] = t0.elapsed().as_secs_f64() * 1e3;
            let done = sched.take_finished();
            outs.push(idv.iter().map(|id| done.iter().find(|(i, _)| i == id).unwrap().1.clone()).collect());
            let (s1, a1) = sched.spec_stats();
            stats = (s1 - s0, a1 - a0);
        }
        let same = outs[0] == outs[1];
        ok &= same;
        let toks: usize = outs[1].iter().map(|o| o.len()).sum();
        println!(
            "{label}: {drafter} k={k0} output {} plain ({toks} tokens); {} speculative steps, {} drafts accepted; \
             {:.0} ms plain, {:.0} ms speculative (prefill included)",
            if same { "identical to" } else { "DIFFERS from" },
            stats.0,
            stats.1,
            ms[0],
            ms[1]
        );
        if !same {
            for (j, (a, b)) in outs[0].iter().zip(&outs[1]).enumerate() {
                if let Some(p) = a.iter().zip(b).position(|(x, y)| x != y) {
                    println!("  request {j}: first difference at token {p}: plain {} speculative {}", a[p], b[p]);
                }
            }
        }
        if stats.1 == 0 {
            println!("  no draft was accepted: speculation did not run after the image");
            ok = false;
        }
    }
    ok
}

fn run_inkling2(dir: &Path, ref_dir: &Path, mcfg: &ModelConfig, args: &[String]) {
    let fg = Golden::open(&ref_dir.join("forward.safetensors")).expect("forward.safetensors");
    let ids: Vec<u32> = fg
        .ints("input_ids")
        .expect("input_ids")
        .iter()
        .map(|&x| x as u32)
        .collect();
    let pixel_values = fg.f32s("pixel_values").expect("pixel_values");
    let gr = fg.ints("image_grid_thw").expect("image_grid_thw");
    let grid = [gr[0] as u32, gr[1] as u32, gr[2] as u32];
    let oracle_logits = fg.f32s("logits").expect("logits");

    let vocab = mcfg.common.unpadded_vocab_size;
    let t = ids.len();
    let placeholder = mcfg.image_token_id.expect("image_token_id");
    let inputs = vec![ImageInput {
        pixel_values: pixel_values.clone(),
        grid,
    }];
    let n_tokens = (grid[0] * grid[1] * grid[2]) as usize;
    let merge = match &mcfg.vision {
        Some(tenyak_model::VisionArchConfig::Inkling2(v)) => v.adapter_merge_size.max(1),
        _ => 1,
    };
    let max_patches = n_tokens * merge * merge;
    let mut bad = false;

    if let Some(i) = args.iter().position(|a| a == "--image") {
        let img_path = args.get(i + 1).expect("--image requires a path");
        let png = std::fs::read(img_path).expect("image");
        let (ours, og) = tenyak_engine::arch::inkling2::imageproc_inkling2::process_image(&png).expect("process");
        let same = og == grid
            && ours.len() == pixel_values.len()
            && ours
                .iter()
                .zip(&pixel_values)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        println!(
            "pixel_values (inkling2): ours {:?} {} values, HF {:?} {} values: {}",
            og,
            ours.len(),
            grid,
            pixel_values.len(),
            if same { "bit-identical" } else { "DIFFER" }
        );
        bad |= !same;
    }

    if let Some(i) = args.iter().position(|a| a == "--spec") {
        let n: usize = args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(64);
        let ok = spec_check_inkling2(dir, &ids, inputs, placeholder, merge, n);
        std::process::exit(if ok && !bad { 0 } else { 1 });
    }

    let dg = Golden::open(&ref_dir.join("decode.safetensors")).expect("decode.safetensors");
    let dec_ids: Vec<u32> = dg
        .ints("decode.input_ids")
        .expect("decode.input_ids")
        .iter()
        .map(|&x| x as u32)
        .collect();
    let n_steps = dec_ids.len();
    let max_len = t + n_steps + 16;

    let mut e = checkkit::build(checkkit::options(dir, t, 1, max_len, t)).expect("engine");
    e.enable_vision(max_patches).expect("enable_vision");

    let rows: Vec<usize> = (0..t).collect();
    let t0 = std::time::Instant::now();
    let logits = e
        .forward_rows_with_images(&ids, &vec![0; t], &rows, &inputs)
        .expect("prefill");
    println!(
        "prefill of {t} tokens ({} image, {} tokens) in {:.1} ms",
        inputs.len(),
        n_tokens,
        t0.elapsed().as_secs_f64() * 1e3
    );

    bad |= non_finite("prefill", &logits);

    let image_token = placeholder as u32;
    let mut n_img = 0usize;
    let mut agree = 0usize;
    let mut agree_txt = 0usize;
    for r in 0..t {
        let ours_am = argmax(&logits[r * vocab..(r + 1) * vocab]);
        let want_am = argmax(&oracle_logits[r * vocab..(r + 1) * vocab]);
        if ids[r] == image_token {
            n_img += 1;
        } else if ours_am == want_am {
            agree_txt += 1;
        }
        if ours_am == want_am {
            agree += 1;
        }
    }
    println!(
        "prompt argmax vs oracle: {agree}/{t} rows agree ({agree_txt}/{} text rows)",
        t - n_img
    );

    let last_ours = &logits[(t - 1) * vocab..t * vocab];
    let last_want = &oracle_logits[(t - 1) * vocab..t * vocab];
    let last_maxd = diff(last_ours, last_want).max_abs;
    let last_mean = last_ours
        .iter()
        .zip(last_want)
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / vocab as f32;
    let last_am_ours = argmax(last_ours) as u32;
    let last_am_want = argmax(last_want) as u32;
    println!(
        "prefill last row: mean |dlogit| {last_mean:.4}, max |dlogit| {last_maxd:.3}, argmax ours {last_am_ours} oracle {last_am_want}"
    );
    if last_am_ours != last_am_want {
        println!("FAIL: prefill last row argmax differs ({last_am_ours} vs {last_am_want})");
        bad = true;
    }

    for (s, &feed) in dec_ids.iter().enumerate() {
        let step_logits = e.forward(0, &[feed]).expect("decode step");
        let ours_s = &step_logits[..vocab];
        let want_s = dg
            .f32s(&format!("step.{s}.logits"))
            .expect("step.s.logits");
        bad |= non_finite(&format!("decode step {s}"), ours_s);
        let maxd = diff(ours_s, &want_s).max_abs;
        let mean = ours_s
            .iter()
            .zip(&want_s)
            .map(|(a, b)| (a - b).abs())
            .sum::<f32>()
            / vocab as f32;
        let am_ours = argmax(ours_s) as u32;
        let am_want = argmax(&want_s) as u32;
        println!(
            "decode step {s} (in={feed}): mean |dlogit| {mean:.4}, max |dlogit| {maxd:.3}, argmax ours {am_ours} oracle {am_want}"
        );
        if am_ours != am_want {
            println!("FAIL: decode step {s} argmax differs ({am_ours} vs {am_want})");
            bad = true;
        }
    }

    std::process::exit(if bad { 1 } else { 0 });
}

fn spec_check_inkling2(
    dir: &Path,
    ids: &[u32],
    images: Vec<ImageInput>,
    image_token: u64,
    merge: usize,
    n: usize,
) -> bool {
    let first = ids
        .iter()
        .position(|&x| x as u64 == image_token)
        .expect("an image");
    let last = ids
        .iter()
        .rposition(|&x| x as u64 == image_token)
        .unwrap();
    let mut text: Vec<u32> = ids[..first].to_vec();
    text.extend_from_slice(&ids[last + 1..]);

    let slots = 3;
    let budget = 2 * ids.len() + text.len() + SPEC_MAX_ROWS;
    let mut e = checkkit::build(checkkit::options(dir, budget, slots, ids.len() + n + 32, slots.max(SPEC_MAX_K + 1).max(SPEC_MAX_ROWS)))
    .expect("engine");
    let n_tokens = images
        .iter()
        .map(|x| (x.grid[0] * x.grid[1] * x.grid[2]) as usize)
        .max()
        .expect("an image");
    let max_patches = n_tokens * merge * merge;
    e.enable_vision(max_patches).expect("vision");
    let caps = e.drafter_caps();
    if caps.max_k == 0 {
        println!("speculation is off (no DSpark drafter loaded)");
        return false;
    }
    let mut sched = Scheduler::new(e, budget, budget).expect("scheduler");
    let mut ok = true;
    for (label, reqs) in [
        ("1 image request", vec![true]),
        ("2 image requests + 1 text request", vec![true, false, true]),
    ] {
        let mut outs: Vec<Vec<Vec<u32>>> = Vec::new();
        let mut stats = (0u64, 0u64);
        let mut ms = [0f64; 2];
        for (pass, k) in [0usize, 1usize].into_iter().enumerate() {
            sched.set_speculative(k);
            let (s0, a0) = sched.spec_stats();
            let mut idv = Vec::new();
            for &img in &reqs {
                let id = if img {
                    sched
                        .submit_with(
                            ids.to_vec(),
                            n,
                            images.clone(),
                            Some(image_token),
                            Vec::new(),
                            None,
                        )
                        .expect("submit")
                } else {
                    sched.submit(text.clone(), n)
                };
                idv.push(id);
            }
            let t0 = std::time::Instant::now();
            while !sched.is_idle() {
                sched.step().expect("step");
            }
            ms[pass] = t0.elapsed().as_secs_f64() * 1e3;
            let done = sched.take_finished();
            outs.push(
                idv.iter()
                    .map(|id| done.iter().find(|(i, _)| i == id).unwrap().1.clone())
                    .collect(),
            );
            let (s1, a1) = sched.spec_stats();
            stats = (s1 - s0, a1 - a0);
        }
        let same = outs[0] == outs[1];
        ok &= same;
        let toks: usize = outs[1].iter().map(|o| o.len()).sum();
        println!(
            "{label}: {} k={} output {} plain ({toks} tokens); {} speculative steps, {} drafts accepted; \
             {:.0} ms plain, {:.0} ms speculative (prefill included)",
            caps.name,
            caps.max_k,
            if same { "identical to" } else { "DIFFERS from" },
            stats.0,
            stats.1,
            ms[0],
            ms[1]
        );
        if !same {
            for (j, (a, b)) in outs[0].iter().zip(&outs[1]).enumerate() {
                if let Some(p) = a.iter().zip(b).position(|(x, y)| x != y) {
                    println!(
                        "  request {j}: first difference at token {p}: plain {} speculative {}",
                        a[p], b[p]
                    );
                }
            }
        }
        if stats.1 == 0 {
            println!("  no draft was accepted: DSpark speculation did not accept after the image");
            ok = false;
        }
    }
    ok
}
