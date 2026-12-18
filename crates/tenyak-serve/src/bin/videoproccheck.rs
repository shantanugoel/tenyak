//! The video pipeline against the checkpoint's own processor, bit for bit.
//!
//! ```text
//! refdata/venv-video/bin/python tools/oracle/video/refgen.py   # once
//! ./target/release/videoproccheck models/qwen4-35b-a3b refdata/video
//! ```
//!
//! For every case `refgen.py` recorded (transformers' `Qwen3VLVideoProcessor`
//! for the pixels, the checkpoint's vendored `replace_video_token` for the
//! prompt), this runs the server's `FfmpegVideoProcessor` on the same file with
//! the same options and requires:
//!
//! * the decoded frames at the sampled indices equal torchcodec's, byte for byte;
//! * the sampled indices and the grid are the same;
//! * `pixel_values_videos` is the same, bit for bit;
//! * the prompt ids equal the tokenizer's ids for the checkpoint's replacement
//!   text, and the text itself is the same.
//!
//! Then the negative controls, each of which must be caught: a single flipped
//! bit in the pixels, the per-frame cap switched off, timestamps anchored at
//! the first frame of a pair instead of the middle, and frames decoded one
//! index late.  A check that cannot fail is not a check.

use std::path::{Path, PathBuf};

use serde_json::Value;
use tenyak_engine::videoproc::{format_seconds, ProcessedVideo};
use tenyak_serve::video::{placeholder_ids, FfmpegVideoProcessor, VideoOptions, VideoProcessor};

const TOWER_PATCHES: usize = 4096; // the server's default

struct Case {
    name: String,
    video: PathBuf,
    opts: VideoOptions,
    meta: Value,
    pv: Vec<f32>,
    frames: Vec<u8>,
}

fn load_cases(dir: &Path) -> Vec<Case> {
    let refdir = dir.join("ref");
    let mut names: Vec<String> = std::fs::read_dir(&refdir)
        .unwrap_or_else(|e| panic!("{}: {e} (run tools/oracle/video/refgen.py)", refdir.display()))
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().to_str()?.strip_suffix(".json").map(str::to_string))
        .collect();
    names.sort();
    names
        .into_iter()
        .map(|name| {
            let meta: Value =
                serde_json::from_str(&std::fs::read_to_string(refdir.join(format!("{name}.json"))).unwrap()).unwrap();
            let pv_bytes = std::fs::read(refdir.join(format!("{name}.pv.f32"))).unwrap();
            let pv = pv_bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
            let frames = std::fs::read(refdir.join(format!("{name}.frames.u8"))).unwrap();
            let o = &meta["options"];
            let opts = VideoOptions {
                fps: o.get("fps").and_then(Value::as_f64),
                num_frames: o.get("num_frames").and_then(Value::as_u64).map(|n| n as usize),
            };
            Case { video: dir.join(meta["video"].as_str().unwrap()), name, opts, meta, pv, frames }
        })
        .collect()
}

fn flat_pixels(v: &ProcessedVideo) -> Vec<f32> {
    v.pairs.iter().flat_map(|(p, _)| p.iter().copied()).collect()
}

/// `None` when bit-identical, else a description of the first difference.
fn compare_bits(ours: &[f32], want: &[f32]) -> Option<String> {
    if ours.len() != want.len() {
        return Some(format!("{} values, expected {}", ours.len(), want.len()));
    }
    let diff: Vec<usize> = (0..ours.len()).filter(|&i| ours[i].to_bits() != want[i].to_bits()).collect();
    if diff.is_empty() {
        return None;
    }
    let max = diff.iter().map(|&i| (ours[i] - want[i]).abs()).fold(0f32, f32::max);
    let i = diff[0];
    Some(format!(
        "{} of {} values differ (max |d| {max:e}); first at {i}: {} vs {}",
        diff.len(),
        ours.len(),
        ours[i],
        want[i]
    ))
}

/// The checkpoint's replacement text for `v`, rebuilt with a timestamp rule.
fn replacement(v: &ProcessedVideo, merge: usize, start_anchor: bool, fps: f64) -> String {
    if !start_anchor {
        return v.placeholder_text(merge);
    }
    // negative control: the first frame of each pair, not the pair's middle
    let mut idx = v.indices.clone();
    if idx.len() % 2 == 1 {
        idx.push(*idx.last().unwrap());
    }
    let per = v.tokens_per_pair(merge);
    idx.chunks(2)
        .map(|p| {
            format!(
                "<{} seconds><|vision_start|>{}<|vision_end|>",
                format_seconds(p[0] as f64 / fps),
                "<|video_pad|>".repeat(per)
            )
        })
        .collect()
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 3 {
        eprintln!("usage: videoproccheck MODEL_DIR REFDATA_VIDEO_DIR");
        std::process::exit(2);
    }
    let model = Path::new(&args[1]);
    let dir = Path::new(&args[2]);
    let proc = FfmpegVideoProcessor::from_model_dir(model, TOWER_PATCHES).expect("processor");
    proc.available().expect("ffmpeg");
    let cfg = tenyak_model::ModelConfig::from_dir(model).expect("model config");
    let tok = cfg.load_tokenizer(model).expect("tokenizer");
    let video_pad = tok.special_token_id("<|video_pad|>").expect("<|video_pad|>");
    let vision_end = tok.special_token_id("<|vision_end|>").expect("<|vision_end|>");
    let merge = proc.cfg.merge_size as usize;

    let cases = load_cases(dir);
    assert!(!cases.is_empty(), "no reference cases");
    let mut failures = 0usize;
    let mut fail = |case: &str, what: &str, msg: String| {
        println!("  FAIL {case}: {what}: {msg}");
        failures += 1;
    };

    let mut by_name = std::collections::HashMap::new();
    for c in &cases {
        let want_idx: Vec<usize> =
            c.meta["indices"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
        let want_grid: Vec<u32> = c.meta["grid"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();

        // decode
        let (w, h, frames) = proc.decode_frames(&c.video, &want_idx).expect("decode");
        let flat: Vec<u8> = frames.concat();
        let decode_ok = flat == c.frames;
        if !decode_ok {
            let n = flat.iter().zip(&c.frames).filter(|(a, b)| a != b).count();
            fail(&c.name, "decode", format!("{w}x{h}: {n} of {} bytes differ from torchcodec", c.frames.len()));
        }

        // the whole pipeline
        let v = match proc.process(&c.video, &c.opts) {
            Ok(v) => v,
            Err(e) => {
                fail(&c.name, "process", e.to_string());
                continue;
            }
        };
        if v.indices != want_idx {
            fail(&c.name, "indices", format!("{:?} vs {want_idx:?}", v.indices));
        }
        if v.grid.to_vec() != want_grid {
            fail(&c.name, "grid", format!("{:?} vs {want_grid:?}", v.grid));
        }
        let pv = flat_pixels(&v);
        if let Some(d) = compare_bits(&pv, &c.pv) {
            fail(&c.name, "pixel_values", d);
        }
        let want_text = c.meta["replacement"].as_str().unwrap();
        let text = v.placeholder_text(merge);
        if text != want_text {
            fail(&c.name, "replacement text", format!("{:.80}… vs {:.80}…", text, want_text));
        }
        let ids = placeholder_ids(&tok, &v, video_pad, vision_end, merge);
        let want_ids = tok.tokenize_segment(want_text, true);
        if ids != want_ids {
            fail(&c.name, "prompt ids", format!("{} ids vs {}", ids.len(), want_ids.len()));
        }
        println!(
            "{:16} {:>4} frames @ {:<9.4} -> {:>2} pairs of {}x{} patches, {} tokens: {}",
            c.name,
            c.meta["total_frames"],
            c.meta["fps"].as_f64().unwrap(),
            v.pairs.len(),
            v.grid[1],
            v.grid[2],
            ids.len(),
            if decode_ok && v.indices == want_idx && compare_bits(&pv, &c.pv).is_none() && text == want_text && ids == want_ids {
                "identical"
            } else {
                "DIFFERS"
            }
        );
        by_name.insert(c.name.clone(), (v, pv));
    }

    // ---- negative controls: each must be caught ----
    println!("negative controls:");
    let mut controls = 0usize;
    let mut caught = 0usize;
    let mut control = |name: &str, detected: bool| {
        controls += 1;
        if detected {
            caught += 1;
        }
        println!("  {name}: {}", if detected { "caught" } else { "NOT CAUGHT" });
    };
    let case = |n: &str| cases.iter().find(|c| c.name == n).unwrap_or_else(|| panic!("case {n}"));

    // 1. one flipped mantissa bit in the pixels
    let c = case("testsrc2-default");
    let (v, pv) = &by_name[&c.name];
    let mut bad = pv.clone();
    bad[pv.len() / 2] = f32::from_bits(bad[pv.len() / 2].to_bits() ^ 1);
    control("one flipped bit in pixel_values", compare_bits(&bad, &c.pv).is_some());

    // 2. the per-frame cap off (transformers' current default)
    let c1080 = case("1080p-default");
    let mut nocap = proc.clone();
    nocap.cfg.cap_pixels_per_frame = false;
    nocap.cfg.tower_max_patches = 1 << 20;
    let caught_cap = match nocap.process(&c1080.video, &c1080.opts) {
        Ok(v2) => compare_bits(&flat_pixels(&v2), &c1080.pv).is_some(),
        Err(_) => true,
    };
    control("cap_pixels_per_frame off", caught_cap);

    // 3. timestamps at the first frame of each pair
    let fps = c.meta["fps"].as_f64().unwrap();
    control(
        "timestamps anchored at the pair's first frame",
        replacement(v, merge, true, fps) != c.meta["replacement"].as_str().unwrap(),
    );

    // 4. frames decoded one index late
    let late: Vec<usize> = c.meta["indices"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize + 1).collect();
    let late: Vec<usize> = late.into_iter().map(|i| i.min(c.meta["total_frames"].as_u64().unwrap() as usize - 1)).collect();
    let (_, _, lf) = proc.decode_frames(&c.video, &late).expect("decode");
    control("frames decoded one index late", lf.concat() != c.frames);

    println!(
        "videoproccheck: {} cases, {failures} failure(s); {caught}/{controls} negative controls caught",
        cases.len()
    );
    if failures == 0 && caught == controls {
        println!("videoproccheck: PASS");
    } else {
        println!("videoproccheck: FAIL");
        std::process::exit(1);
    }
}
