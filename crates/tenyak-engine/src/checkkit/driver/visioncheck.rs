//! Verifies the vision tower against the oracle's goldens, stage by stage.
//!
//! Run with:
//!   ./target/release/visioncheck models/qwen4-35b-a3b refdata/oracle/vision \
//!       --fp32 refdata/oracle/vision-fp32
//!
//! The goldens come from `tools/oracle/vision_dump.py`, which runs the
//! **upstream** `Qwen4MoeVisionModel` on the real checkpoint and records every
//! intermediate with forward hooks.
//!
//! # The bound: the same two-run structure as `forwardcheck`
//!
//! `forwardcheck.rs` runs the input twice — once replaying the goldens'
//! discrete decisions, once choosing for itself — and bounds the second run by
//! `drift + |own - injected|`.  That is an exact triangle inequality, not a
//! fitted constant.
//!
//! The vision tower has no discrete decisions (no top-k, no routing, no
//! tie-break), so its injected run replays the reference's **residual stream**:
//! before every block, and before the merger, the engine's hidden state is
//! overwritten with the reference's own value.  Every stage is then computed
//! from exactly the reference's input, so its error is purely *local* and the
//! per-stage bound is the single-stage one — sharp at every depth.
//!
//! * **injected run**: `|inj - want| <= drift`, where `drift = 2%` of the
//!   reference magnitude.  This is the check with teeth: a wrong weight, a
//!   wrong formula or a wrong layout shows up here at any of the 27 blocks.
//! * **free run**: `|own - want| <= drift + |own - inj|`.  The second term is a
//!   *measurement* of this engine's own sensitivity to its bf16 rounding and
//!   cannot be tuned.
//!
//! # Why the two runs are load-bearing here
//!
//! This checkpoint is severely ill-conditioned late in the tower: dim 514
//! carries massive activations that grow from ~15 at block 8 to ~668 at block
//! 9 to ~1e4 at block 26.  Upstream's own bf16 run is **58% off the exact fp32
//! answer at block 26** and **12.4% off on the final image embeddings**, and
//! upstream's `sdpa` and `eager` attention disagree with each other by 71% on
//! `block.26.attn`.  So a single free-running comparison can only ever be as
//! tight as the reference's own noise, and at the last block that is useless.
//!
//! The injected run is what makes the verification meaningful at depth: it
//! removes the accumulated drift from the *input* of each stage, so a broken
//! kernel cannot hide behind 26 blocks of amplified rounding.  The free run then
//! checks end-to-end consistency, and its large `flip` at depth is reported
//! honestly rather than being laundered into a pass.
//!
//! The fp32 dump (`--fp32`) is corroboration only, exactly as in `forwardcheck`:
//! it reports the reference's own bf16-vs-fp32 error per stage, so the reader
//! can see which stages are reference-limited and by how much.  It is **not**
//! part of the pass/fail rule.

use std::path::Path;
use std::time::Instant;

use knobs::Ns;

use tenyak_cuda::testutil::{diff, worse};
use tenyak_cuda::{bf16_to_f32, DeviceBuf, Stream};
use crate::runner::ImageInput;
use crate::golden::Golden;
use crate::vision::{Grid, VisionTower};
use crate::arch::inkling2::vision_inkling2::Inkling2VisionTower;
use crate::arch::nemochonk::vision::{NemoVisionFault, NemoVisionTower};
use tenyak_model::{
    Config, ModelConfig, ModelStore, StoreOptions, StorePolicy, VisionArchConfig,
};

/// Largest elementwise disagreement between two equally shaped tensors; NaN, which fails every
/// bound and every control, when a value is not finite.
fn spread(a: &[f32], b: &[f32]) -> f32 {
    diff(a, b).max_abs
}

/// Exact equality for the integer stages (patch order, attention segments).
fn exact(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x == y)
}

/// The single-stage drift bound: 2% of the reference magnitude.
///
/// The injected run has no accumulated drift by construction — its input is the
/// reference's own value — so this is the whole bound.  Upstream's own local
/// bf16 error on these stages measures 0.2–0.8% of scale (see the `fp32 err`
/// column), so 2% is a real check rather than a rubber stamp: a transposed
/// weight, a wrong tap or a wrong activation moves a stage by far more.
const DRIFT_REL: f32 = 0.02;

pub(super) struct Args {
    model_dir: String,
    golden_dir: String,
    fp32_dir: Option<String>,
    served_dir: Option<String>,
    case_filter: Option<String>,
    capture_blocks: Vec<usize>,
    neg_control: bool,
    bench_grid: Option<(usize, usize)>,
    bench_iters: usize,
    /// Open the *whole* checkpoint instead of the vision-only view.  Only
    /// useful for measuring what the vision-only store saves.
    full_store: bool,
}

fn parse_args() -> Args {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 3 {
        eprintln!(
            "usage: visioncheck <model-dir> <golden-dir> [--fp32 <dir>] \
             [--capture-blocks 0,13,26] [--neg-control] [--bench-grid H,W] \
             [--bench-iters N] [--full-store]"
        );
        std::process::exit(2);
    }
    let mut args = Args {
        model_dir: a[1].clone(),
        golden_dir: a[2].clone(),
        fp32_dir: None,
        served_dir: None,
        case_filter: None,
        capture_blocks: vec![0, 13, 26],
        neg_control: false,
        bench_grid: None,
        bench_iters: 20,
        full_store: false,
    };
    let mut i = 3;
    while i < a.len() {
        match a[i].as_str() {
            "--fp32" => {
                args.fp32_dir = a.get(i + 1).cloned();
                i += 2;
            }
            "--served" => {
                args.served_dir = a.get(i + 1).cloned();
                i += 2;
            }
            "--case" => {
                args.case_filter = a.get(i + 1).cloned();
                i += 2;
            }
            "--capture-blocks" => {
                args.capture_blocks = a
                    .get(i + 1)
                    .map(|s| {
                        s.split(',')
                            .filter(|x| !x.trim().is_empty())
                            .filter_map(|x| x.trim().parse().ok())
                            .collect()
                    })
                    .unwrap_or_default();
                i += 2;
            }
            "--neg-control" => {
                args.neg_control = true;
                i += 1;
            }
            "--bench-grid" => {
                let s = a.get(i + 1).cloned().unwrap_or_default();
                let mut it = s.split(',');
                let h: usize = it.next().unwrap_or("64").trim().parse().unwrap_or(64);
                let w: usize = it.next().unwrap_or("64").trim().parse().unwrap_or(64);
                args.bench_grid = Some((h, w));
                i += 2;
            }
            "--bench-iters" => {
                args.bench_iters = a.get(i + 1).and_then(|s| s.parse().ok()).unwrap_or(20);
                i += 2;
            }
            "--full-store" => {
                args.full_store = true;
                i += 1;
            }
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
    }
    args
}

/// One stage's verdict, kept so the negative controls can reuse the same rule.
struct Stage {
    name: String,
    got_own: Vec<f32>,
    got_inj: Vec<f32>,
    want: Vec<f32>,
    scale: f32,
    drift: f32,
    inj: f32,
    flip: f32,
    own: f32,
    fp32_err: Option<f32>,
    /// The free run's distance from the **exact** (fp32) reference.  This is
    /// the number that matters for the deliverable: `fp32_err` is upstream's own
    /// bf16 error on the same stage, so the two together say whether the engine
    /// is as faithful to the true answer as upstream's bf16 run is.
    own_fp32: Option<f32>,
    exact_ok: Option<bool>,
    ok: bool,
}

impl Stage {
    /// The pass rule.  `exact_ok` stages are integer/geometry stages and must
    /// match bit for bit.
    fn bound(&self) -> f32 {
        self.drift + self.flip
    }
    fn rule(&self) -> String {
        if self.exact_ok.is_some() {
            "exact".to_string()
        } else {
            format!("inj <= {:.3e}, own <= {:.3e}", self.drift, self.bound())
        }
    }
}

fn read_f32_bin(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(bytes.len() % 4, 0, "bad f32 len in {}", path.display());
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn read_i64_bin(path: &Path) -> Vec<i64> {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(bytes.len() % 8, 0, "bad i64 len in {}", path.display());
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect()
}

fn compare_vision_metrics(got: &[f32], want: &[f32]) -> (f64, f64, f32) {
    assert_eq!(got.len(), want.len());
    let mut dot = 0.0f64;
    let mut norm_g = 0.0f64;
    let mut norm_w = 0.0f64;
    let mut diff_sq = 0.0f64;
    let mut max_abs = 0.0f32;
    for (&g, &w) in got.iter().zip(want.iter()) {
        let gf = g as f64;
        let wf = w as f64;
        dot += gf * wf;
        norm_g += gf * gf;
        norm_w += wf * wf;
        let d = gf - wf;
        diff_sq += d * d;
        max_abs = max_abs.max((g - w).abs());
    }
    let cos = dot / (norm_g.sqrt() * norm_w.sqrt());
    let rel_l2 = diff_sq.sqrt() / norm_w.sqrt();
    (cos, rel_l2, max_abs)
}

pub(super) fn run_inkling2(model_cfg: &ModelConfig, args: &Args) {
    let model_dir = Path::new(&args.model_dir);
    let golden_dir = Path::new(&args.golden_dir);
    let vcfg = match &model_cfg.vision {
        Some(VisionArchConfig::Inkling2(v)) => v.clone(),
        other => panic!("expected Inkling2 vision_config, got {other:?}"),
    };

    let t_store = Instant::now();
    let policy = StorePolicy::from_config(model_cfg, false);
    let store = std::sync::Arc::new(if args.full_store {
        ModelStore::open_with_policy(model_dir, policy, StoreOptions { include_mtp: false })
            .expect("store")
    } else {
        ModelStore::open_prefixed_with_policy(
            model_dir,
            "model.visual.",
            policy,
            StoreOptions { include_mtp: false },
        )
        .expect("store")
    });
    let t_store = t_store.elapsed();
    let stream = Stream::new().expect("stream");
    println!(
        "store: {} shards mapped, {} tensors indexed, {:.2} GiB (store open {:.1} ms)",
        store.shards.len(),
        store.infos.len(),
        store.total_bytes() as f64 / (1u64 << 30) as f64,
        t_store.as_secs_f64() * 1e3
    );

    let pv_bin = golden_dir.join("pixel_values.bin");
    let grid_bin = golden_dir.join("image_grid_thw.bin");
    let out_bin = golden_dir.join("vision_out.bin");
    let (pixel_values, grid_raw, want) = if pv_bin.exists() && grid_bin.exists() && out_bin.exists() {
        (read_f32_bin(&pv_bin), read_i64_bin(&grid_bin), read_f32_bin(&out_bin))
    } else {
        let g = Golden::open(&golden_dir.join("forward.safetensors"))
            .expect("open forward.safetensors or *.bin in golden_dir");
        (
            g.f32s("pixel_values").expect("pixel_values"),
            g.ints("image_grid_thw").expect("image_grid_thw"),
            g.f32s("vision_out").expect("vision_out"),
        )
    };
    assert_eq!(grid_raw.len(), 3, "expected single image grid [1, rows, cols]");
    let grid: Grid = [grid_raw[0] as u32, grid_raw[1] as u32, grid_raw[2] as u32];
    let n_tokens = (grid[0] * grid[1] * grid[2]) as usize;

    println!(
        "inkling2 vision tower: {} blocks, hidden {}, heads {}, patch {}, merge {}, grid {:?} -> {} tokens",
        vcfg.num_hidden_layers,
        vcfg.hidden_size,
        vcfg.num_attention_heads,
        vcfg.native_patch_size,
        vcfg.adapter_merge_size,
        grid,
        n_tokens
    );

    let t_load = Instant::now();
    let mut tower = Inkling2VisionTower::load(store, &vcfg, n_tokens).expect("load inkling2 vision");
    let images = vec![ImageInput { pixel_values, grid }];
    let got = tower.encode(&stream, &images).expect("encode");
    println!("encode complete in {:.1} ms", t_load.elapsed().as_secs_f64() * 1e3);

    let (cos, rel_l2, max_abs) = compare_vision_metrics(&got, &want);
    println!("vision_out vs oracle: cos={cos:.6}, rel_l2={rel_l2:.6}, max_abs_diff={max_abs:.6}");

    let mut ok = cos > 0.999 && rel_l2 < 0.03;
    if !ok {
        println!("FAIL: vision_out outside bounds (cos > 0.999, rel_l2 < 0.03)");
    }

    let mut dev_out =
        DeviceBuf::new(n_tokens * tower.text_hidden_size() * 2).expect("alloc dev_out");
    let written = tower
        .encode_into(&stream, &images, &mut dev_out)
        .expect("encode_into");
    assert_eq!(written, n_tokens);
    let mut bits = vec![0u16; n_tokens * tower.text_hidden_size()];
    dev_out.copy_to_host(&mut bits).expect("copy dev_out");
    let got_into: Vec<f32> = bits.into_iter().map(bf16_to_f32).collect();
    if got_into != got {
        println!("FAIL: encode_into differs from encode");
        ok = false;
    }

    if args.neg_control {
        tower.set_wrong_act_for_test(true);
        let bad = tower.encode(&stream, &images).expect("encode wrong act");
        let (bad_cos, bad_rel_l2, bad_max_abs) = compare_vision_metrics(&bad, &want);
        let caught = bad_rel_l2 > 0.1 || bad_cos < 0.99;
        println!(
            "NEGATIVE CONTROL (SiLU instead of GELU): cos={bad_cos:.6}, rel_l2={bad_rel_l2:.6}, max_abs_diff={bad_max_abs:.6} -> {}",
            if caught { "CAUGHT (ok)" } else { "MISSED (FAIL)" }
        );
        ok &= caught;
    }

    if ok {
        println!("visioncheck (inkling2): PASS");
    } else {
        println!("visioncheck (inkling2): FAIL");
        std::process::exit(1);
    }
}

pub fn run() {
    let args = parse_args();
    let mcfg = super::model_config(Path::new(&args.model_dir));
    let run = super::require_vision(&mcfg, "visioncheck", |d| d.vision);
    run(&mcfg, &args);
}

fn rel_l2_diff(got: &[f32], want: &[f32]) -> Option<(f64, f32)> {
    if got.len() != want.len() {
        return None;
    }
    let d = diff(got, want);
    if d.non_finite > 0 {
        return None;
    }
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for (&g, &w) in got.iter().zip(want) {
        let df = g as f64 - w as f64;
        num += df * df;
        den += (w as f64) * (w as f64);
    }
    let rel = if den == 0.0 {
        if num == 0.0 { 0.0 } else { f64::INFINITY }
    } else {
        (num / den).sqrt()
    };
    Some((rel, d.max_abs))
}

fn nemo_golden_dirs(args: &Args) -> Result<(std::path::PathBuf, std::path::PathBuf), String> {
    let base = Path::new(&args.golden_dir);
    let pick = |candidate: &Path| candidate.join("vision.safetensors").is_file().then(|| candidate.to_path_buf());
    let from_base = if let Some(p) = pick(&base.join("goldens/fp32")) {
        Some((
            p,
            pick(&base.join("goldens/served")).ok_or_else(|| {
                format!("{}: missing goldens/served/vision.safetensors", base.display())
            })?,
        ))
    } else if let Some(p) = pick(&base.join("fp32")) {
        Some((
            p,
            pick(&base.join("served")).ok_or_else(|| {
                format!("{}: missing served/vision.safetensors", base.display())
            })?,
        ))
    } else {
        None
    };
    if let Some(pair) = from_base {
        return Ok(pair);
    }
    if let Some(fp32) = &args.fp32_dir {
        let fp32 = Path::new(fp32).to_path_buf();
        let served = match &args.served_dir {
            Some(s) => Path::new(s).to_path_buf(),
            None => return Err("pass --served <served-golden-dir> with --fp32".into()),
        };
        return Ok((fp32, served));
    }
    Err(format!(
        "{}: no goldens/fp32/vision.safetensors (pass a real-vision/tiny-vision base dir or --fp32/--served)",
        base.display()
    ))
}

pub(super) fn run_nemo(model_cfg: &ModelConfig, args: &Args) {
    let vcfg = match &model_cfg.vision {
        Some(VisionArchConfig::Nemo(v)) => v.clone(),
        other => panic!("expected NemoChonk vision_config, got {other:?}"),
    };
    let t_store = Instant::now();
    let store = std::sync::Arc::new(
        ModelStore::open_with_policy(
            Path::new(&args.model_dir),
            StorePolicy::identity(),
            StoreOptions { include_mtp: false },
        )
        .expect("store"),
    );
    println!(
        "store: {} shards mapped, {} tensors indexed, {:.2} GiB (store open {:.1} ms)",
        store.shards.len(),
        store.infos().len(),
        store.total_bytes() as f64 / (1u64 << 30) as f64,
        t_store.elapsed().as_secs_f64() * 1e3
    );
    let (fp32_dir, served_dir) = match nemo_golden_dirs(args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("visioncheck (nemochonk): {e}");
            std::process::exit(2);
        }
    };
    let fp32 = Golden::open(&fp32_dir.join("vision.safetensors")).expect("fp32 golden");
    let served = Golden::open(&served_dir.join("vision.safetensors")).expect("served golden");
    let manifest_path = fp32_dir.join("manifest.json");
    let mut cases: Vec<String> = if let Ok(text) = std::fs::read_to_string(&manifest_path) {
        serde_json::from_str::<serde_json::Value>(&text)
            .ok()
            .and_then(|v| {
                v.get("cases").and_then(serde_json::Value::as_array).map(|a| {
                    a.iter()
                        .filter_map(|c| c.get("name").and_then(serde_json::Value::as_str))
                        .map(str::to_string)
                        .collect()
                })
            })
            .unwrap_or_default()
    } else {
        Vec::new()
    };
    if cases.is_empty() {
        let mut names: Vec<String> = fp32
            .names()
            .into_iter()
            .filter_map(|n| n.strip_suffix(".inputs.patches").map(str::to_string))
            .collect();
        names.sort();
        cases = names;
    }
    if let Some(only) = &args.case_filter {
        cases.retain(|c| c == only);
    }
    if cases.is_empty() {
        println!("visioncheck (nemochonk): no cases selected");
        std::process::exit(1);
    }
    println!(
        "nemochonk vision tower: {} layers, hidden {}, heads {}, head_dim {}, patch {}, merge {}, cases {:?}",
        vcfg.num_hidden_layers,
        vcfg.hidden_size,
        vcfg.num_attention_heads,
        vcfg.head_dim(),
        vcfg.patch_size,
        vcfg.spatial_merge_size,
        cases
    );

    struct CaseInputs {
        name: String,
        images: Vec<ImageInput>,
        patch_counts: Vec<usize>,
        merged_counts: Vec<usize>,
    }
    let mut inputs = Vec::new();
    let mut max_patches = 1usize;
    for name in &cases {
        let key = format!("{name}.inputs.patches");
        let patches = fp32.f32s(&key).unwrap_or_else(|e| panic!("{key}: {e}"));
        let grids = fp32
            .ints(&format!("{name}.inputs.grids"))
            .unwrap_or_else(|e| panic!("{name}.inputs.grids: {e}"));
        let patch_counts: Vec<usize> = fp32
            .ints(&format!("{name}.inputs.patch_counts"))
            .unwrap_or_else(|e| panic!("{name}.inputs.patch_counts: {e}"))
            .into_iter()
            .map(|v| v as usize)
            .collect();
        let merged_counts: Vec<usize> = fp32
            .ints(&format!("{name}.inputs.merged_counts"))
            .unwrap_or_else(|e| panic!("{name}.inputs.merged_counts: {e}"))
            .into_iter()
            .map(|v| v as usize)
            .collect();
        let total_patches: usize = patch_counts.iter().sum();
        let row_len = patches.len() / total_patches.max(1);
        assert_eq!(row_len, vcfg.patch_elems(), "{name}: patch row length");
        let mut images = Vec::with_capacity(patch_counts.len());
        let mut off = 0usize;
        for (j, &n) in patch_counts.iter().enumerate() {
            let rows = grids[2 * j] as u32;
            let cols = grids[2 * j + 1] as u32;
            let pv = patches[off * row_len..(off + n) * row_len].to_vec();
            images.push(ImageInput { pixel_values: pv, grid: [1, rows, cols] });
            off += n;
        }
        max_patches = max_patches.max(total_patches);
        inputs.push(CaseInputs { name: name.clone(), images, patch_counts, merged_counts });
    }

    let stream = Stream::new().expect("stream");
    let mut tower = NemoVisionTower::load(store, &vcfg, max_patches).expect("load nemochonk vision");
    println!(
        "nemochonk vision workspace: max {} patches, {:.1} MiB device bytes",
        tower.max_patches(),
        tower.device_bytes() as f64 / (1024.0 * 1024.0)
    );
    let text_hidden = tower.text_hidden_size();
    let h = vcfg.hidden_size;

    let run_case = |tower: &mut NemoVisionTower, case: &CaseInputs| -> Vec<(String, Vec<f32>)> {
        tower.set_capture(true);
        let out = tower.encode(&stream, &case.images).expect("encode");
        let mut caps: std::collections::HashMap<String, Vec<f32>> =
            tower.take_captures().into_iter().collect();
        tower.set_capture(false);
        let total_merged: usize = case.merged_counts.iter().sum();
        assert_eq!(out.len(), total_merged * text_hidden, "encode output length");
        if let Some(p) = caps.get("projected") {
            assert_eq!(p, &out, "encode output differs from projected capture");
        }
        let final_v = caps.get("final").cloned().unwrap_or_default();
        let mut off_p = 0usize;
        for (j, &n) in case.patch_counts.iter().enumerate() {
            caps.insert(
                format!("final.image.{j}"),
                final_v[off_p * h..(off_p + n) * h].to_vec(),
            );
            off_p += n;
        }
        let projected = caps.get("projected").cloned().unwrap_or_default();
        let mut off_m = 0usize;
        for (j, &n) in case.merged_counts.iter().enumerate() {
            caps.insert(
                format!("projected.image.{j}"),
                projected[off_m * text_hidden..(off_m + n) * text_hidden].to_vec(),
            );
            off_m += n;
        }
        let mut v: Vec<(String, Vec<f32>)> = caps.into_iter().collect();
        v.sort_by(|a, b| a.0.cmp(&b.0));
        v
    };

    // (field, case, own_vs_fp32, floor=served_vs_fp32, vs_served, bound)
    let mut rows: Vec<(String, String, f64, f64, f64, bool)> = Vec::new();
    let mut ok = true;
    for case in &inputs {
        let caps = run_case(&mut tower, case);
        let prefix = format!("{}.", case.name);
        let mut seen = std::collections::HashSet::new();
        for (field, got) in &caps {
            let key = format!("{prefix}{field}");
            if !fp32.has(&key) {
                continue;
            }
            seen.insert(field.clone());
            let int_field = field.starts_with("inputs.");
            let want = fp32
                .f32s(&key)
                .or_else(|_| fp32.ints(&key).map(|v| v.into_iter().map(|x| x as f32).collect()))
                .unwrap_or_else(|e| panic!("golden {key}: {e}"));
            let served_v = served
                .f32s(&key)
                .or_else(|_| served.ints(&key).map(|v| v.into_iter().map(|x| x as f32).collect()))
                .unwrap_or_else(|e| panic!("served golden {key}: {e}"));
            if got.len() != want.len() || served_v.len() != want.len() {
                println!("{:<44} FAIL (length {} vs golden {}, served {})", key, got.len(), want.len(), served_v.len());
                ok = false;
                continue;
            }
            let (own, floor, vs_served, field_ok);
            if int_field {
                // Geometry tables must match the golden exactly.
                let exact_got = got.iter().zip(&want).all(|(a, b)| a == b);
                own = if exact_got { 0.0 } else { f64::INFINITY };
                floor = if served_v.iter().zip(&want).all(|(a, b)| a == b) { 0.0 } else { f64::INFINITY };
                vs_served = if got.iter().zip(&served_v).all(|(a, b)| a == b) { 0.0 } else { f64::INFINITY };
                field_ok = exact_got;
            } else {
                let (o, oa) = rel_l2_diff(got, &want).unwrap_or((f64::INFINITY, f32::NAN));
                let (f, _) = rel_l2_diff(&served_v, &want).unwrap_or((f64::INFINITY, f32::NAN));
                let (s, _) = rel_l2_diff(got, &served_v).unwrap_or((f64::INFINITY, f32::NAN));
                own = o;
                floor = f;
                vs_served = s;
                // The measured BF16 rounding floor is the served golden's own
                // distance from the exact fp32 answer (SPEC-vision section 7).
                // The engine is a second independent BF16 realization (and
                // uses ops::rmsnorm's one-round form where the served oracle
                // rounds the normalised value first, <=1 BF16 ulp per norm),
                // so it may sit up to two measured floors from fp32: one for
                // the served oracle's distance and one for its own BF16
                // rounding.  Fields whose goldens agree bit for bit must be
                // matched bit for bit.
                if served_v.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits()) {
                    field_ok = oa == 0.0;
                } else {
                    let bound = 2.0 * floor;
                    field_ok = own <= bound && own.is_finite() && floor.is_finite();
                }
            }
            if !field_ok {
                ok = false;
            }
            rows.push((key, field.clone(), own, floor, vs_served, field_ok));
        }
        // Every golden field of the case must have been captured.
        let mut missing = Vec::new();
        for name in fp32.names() {
            if let Some(field) = name.strip_prefix(&prefix) {
                if !seen.contains(field) {
                    missing.push(field.to_string());
                }
            }
        }
        if !missing.is_empty() {
            missing.sort();
            println!("case {}: {} golden fields not captured: {}", case.name, missing.len(), missing.join(", "));
            ok = false;
        }
    }
    rows.sort_by(|a, b| {
        let ra = if a.3 > 0.0 { a.2 / a.3 } else if a.2 == 0.0 { 1.0 } else { f64::INFINITY };
        let rb = if b.3 > 0.0 { b.2 / b.3 } else if b.2 == 0.0 { 1.0 } else { f64::INFINITY };
        rb.total_cmp(&ra)
    });
    println!(
        "{:<44} {:>11} {:>11} {:>11}  {:<6}",
        "field", "own/fp32", "floor", "vs served", "verdict"
    );
    for (key, _, own, floor, vs_served, field_ok) in &rows {
        println!(
            "{key:<44} {:>11.3e} {:>11.3e} {:>11.3e}  {:<6}",
            own,
            floor,
            vs_served,
            if *field_ok { "ok" } else { "FAIL" }
        );
    }
    let n_fail = rows.iter().filter(|r| !r.5).count();
    println!(
        "\nchecked {} fields in {} case(s) against the fp32 goldens; {n_fail} failed",
        rows.len(),
        inputs.len()
    );

    // The device-output paths the runner uses must agree with encode().
    {
        let mini = inputs
            .iter()
            .min_by_key(|c| c.images.iter().map(|i| i.pixel_values.len()).sum::<usize>())
            .unwrap();
        let merged: usize = mini.merged_counts.iter().sum();
        let mut dev = DeviceBuf::new(merged * text_hidden * 2).expect("vision out");
        let written = tower.encode_into(&stream, &mini.images, &mut dev).expect("encode_into");
        assert_eq!(written, merged);
        let written = tower
            .encode_into_ptr(&stream, &mini.images, dev.as_ptr(), merged)
            .expect("encode_into_ptr");
        assert_eq!(written, merged);
        stream.sync().expect("sync");
        let mut bits = vec![0u16; merged * text_hidden];
        dev.copy_to_host(&mut bits).expect("D2H");
        let got: Vec<f32> = bits.into_iter().map(bf16_to_f32).collect();
        let want = tower.encode(&stream, &mini.images).expect("encode");
        let same = got.iter().zip(&want).all(|(a, b)| a.to_bits() == b.to_bits());
        println!(
            "device output (encode_into / encode_into_ptr) on {}: {} encode()",
            mini.name,
            if same { "identical to" } else { "DIFFERS from" }
        );
        ok &= same;
    }

    if args.neg_control {
        println!("\nnegative controls (every one must be rejected):");
        let mut controls_ok = true;
        let faults = [
            ("patch-major merge", NemoVisionFault::PatchMajorMerge),
            ("swapped h/w RoPE", NemoVisionFault::SwappedRopeHw),
            ("cross-image attention", NemoVisionFault::CrossImageAttention),
        ];
        for (label, fault) in faults {
            let Some(case) = inputs.iter().find(|c| {
                if fault == NemoVisionFault::CrossImageAttention {
                    c.images.len() > 1
                } else {
                    true
                }
            }) else {
                if fault == NemoVisionFault::CrossImageAttention {
                    println!("  {label}: no multi-image case selected, skipped");
                }
                continue;
            };
            tower.set_fault(Some(fault));
            let caps = run_case(&mut tower, case);
            tower.set_fault(None);
            let prefix = format!("{}.", case.name);
            let mut worst = (String::new(), 0.0f64);
            let mut rejected = false;
            for (field, got) in &caps {
                let key = format!("{prefix}{field}");
                if !fp32.has(&key) || field.starts_with("inputs.") {
                    continue;
                }
                let want = fp32
                    .f32s(&key)
                    .or_else(|_| fp32.ints(&key).map(|v| v.into_iter().map(|x| x as f32).collect()))
                    .unwrap();
                let served_v = served
                    .f32s(&key)
                    .or_else(|_| served.ints(&key).map(|v| v.into_iter().map(|x| x as f32).collect()))
                    .unwrap();
                let (own, _) = rel_l2_diff(got, &want).unwrap_or((f64::INFINITY, f32::NAN));
                let (floor, _) = rel_l2_diff(&served_v, &want).unwrap_or((f64::INFINITY, f32::NAN));
                if !(own <= 2.0 * floor) {
                    rejected = true;
                    let ratio = if floor > 0.0 { own / floor } else { f64::INFINITY };
                    if ratio > worst.1 {
                        worst = (key, ratio);
                    }
                }
            }
            println!(
                "  {label} ({}): {}",
                case.name,
                if rejected {
                    format!("rejected (ok), worst {} at {:.1}x the floor", worst.0, worst.1)
                } else {
                    "ACCEPTED (BAD)".to_string()
                }
            );
            controls_ok &= rejected;
        }
        ok &= controls_ok;
    }

    if ok {
        println!("\nvisioncheck (nemochonk): PASS");
    } else {
        println!("\nvisioncheck (nemochonk): FAIL");
        std::process::exit(1);
    }
}

pub(super) fn run_qwen4(_cfg: &ModelConfig, args: &Args) {
    let t_cfg = Instant::now();
    let cfg = Config::load(Path::new(&args.model_dir)).expect("config");
    let vcfg = cfg
        .vision_config
        .as_ref()
        .expect("the checkpoint has no vision_config");
    let t_cfg = t_cfg.elapsed();

    // The tower only ever reads `model.visual.*`, so open a store that maps
    // just the four shards holding those 333 tensors instead of all 33.  The
    // tensors are promoted to device memory lazily, so nothing else is ever
    // copied — this only stops the other ~93 GiB from being mapped at all.
    let t_store = Instant::now();
    let store = std::sync::Arc::new(if args.full_store {
        ModelStore::open(Path::new(&args.model_dir)).expect("store")
    } else {
        ModelStore::open_prefixed(Path::new(&args.model_dir), "model.visual.").expect("store")
    });
    let t_store = t_store.elapsed();
    let stream = Stream::new().expect("stream");
    println!(
        "store: {} of {} shards mapped, {} tensors indexed, {:.2} GiB of tensor bytes \
         (config {:.1} ms, store open {:.1} ms)",
        store.shards.len(),
        if args.full_store { 33 } else { 4 },
        store.infos.len(),
        store.total_bytes() as f64 / (1u64 << 30) as f64,
        t_cfg.as_secs_f64() * 1e3,
        t_store.as_secs_f64() * 1e3
    );

    let golden = Golden::open(&Path::new(&args.golden_dir).join("vision_sdpa.safetensors"))
        .expect("golden (run tools/oracle/vision_dump.py first)");
    let fp32 = args
        .fp32_dir
        .as_ref()
        .and_then(|d| Golden::open(&Path::new(d).join("vision_sdpa.safetensors")).ok());

    let pixel_values: Vec<f32> = golden.f32s("pixel_values").expect("pixel_values");
    let grid: Vec<Grid> = golden
        .ints("grid_thw")
        .expect("grid_thw")
        .as_chunks::<3>().0.iter()
        .map(|c| [c[0] as u32, c[1] as u32, c[2] as u32])
        .collect();
    let patches: usize = grid
        .iter()
        .map(|g| g[0] as usize * g[1] as usize * g[2] as usize)
        .sum();
    let merged: usize = grid
        .iter()
        .map(|g| {
            g[0] as usize * g[1] as usize * g[2] as usize
                / (vcfg.spatial_merge_size * vcfg.spatial_merge_size)
        })
        .sum();
    let depth = vcfg.depth;

    println!(
        "vision tower: {depth} blocks, hidden {}, heads {}, head_dim {}, patch {}, merge {}",
        vcfg.hidden_size,
        vcfg.num_heads,
        vcfg.hidden_size / vcfg.num_heads,
        vcfg.patch_size,
        vcfg.spatial_merge_size
    );
    println!(
        "input: {} patches, grid {:?} -> {} merged tokens ({} per image)\n",
        patches,
        grid,
        merged,
        merged / grid.len()
    );

    // ---- the injection set: the reference's residual stream -----------------
    //
    // `inject[l]` is the reference's hidden state *before* block `l`, so
    // `inject[0]` is the post-position-embedding stream and `inject[l]` is block
    // `l-1`'s output.  The merger gets the last block's output.
    let mut inject: Vec<Vec<f32>> = Vec::with_capacity(depth);
    inject.push(golden.f32s("hidden_pos").expect("hidden_pos"));
    for l in 1..depth {
        inject.push(
            golden
                .f32s(&format!("block.{}.hidden_out", l - 1))
                .unwrap_or_else(|_| panic!("golden block.{}.hidden_out", l - 1)),
        );
    }
    let inject_merger = golden
        .f32s(&format!("block.{}.hidden_out", depth - 1))
        .expect("last block hidden_out");

    // ---- run 1: injected (replaying the reference's residual stream) -------
    let t_weights = Instant::now();
    let mut tower = VisionTower::new(&store, vcfg, patches.max(1024)).expect("vision tower");
    tower.set_capture(true, &args.capture_blocks);
    tower.set_injection(Some(inject.clone()), Some(inject_merger.clone()));
    let _out_inj = tower.encode(&stream, &pixel_values, &grid).expect("encode (injected)");
    let caps_inj = tower.take_captures();
    println!(
        "weights: {} tensors promoted to the device, {:.3} GiB resident, \
         first encode (tower build + promote + 27 blocks) {:.2} s",
        store.warmed_tensors.load(std::sync::atomic::Ordering::Relaxed),
        store.resident_bytes() as f64 / (1u64 << 30) as f64,
        t_weights.elapsed().as_secs_f64()
    );

    // ---- run 2: free (the engine's own residual stream) -------------------
    tower.set_injection(None, None);
    let out_own = tower.encode(&stream, &pixel_values, &grid).expect("encode (free)");
    let caps_own = tower.take_captures();

    // TENYAK_DEBUG=dump-dir=<dir> writes every capture as a raw little-endian f32
    // file (name sanitised) so mismatches can be inspected offline.
    if let Some(dir) = knobs::ns::value(Ns::Debug, "dump-dir") {
        let dir = Path::new(&dir);
        std::fs::create_dir_all(dir).expect("dump dir");
        for (tag, caps) in [("inj", &caps_inj), ("own", &caps_own)] {
            for (name, got) in caps {
                let safe: String = name
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '_' { c } else { '_' })
                    .collect();
                let bytes: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
                std::fs::write(dir.join(format!("{tag}.{safe}.f32")), bytes).expect("write capture");
            }
        }
        println!("captures written to {}", dir.display());
    }

    let inj_map: std::collections::HashMap<&str, &Vec<f32>> =
        caps_inj.iter().map(|(n, v)| (n.as_str(), v)).collect();

    // ---- compare every stage ---------------------------------------------
    let mut stages: Vec<Stage> = Vec::new();
    let mut ok = true;
    let mut skipped: Vec<String> = Vec::new();
    let mut n_exact = 0usize;
    let mut n_strict = 0usize;

    for (name, got) in &caps_own {
        if !golden.has(name) {
            skipped.push(name.clone());
            continue;
        }
        // The geometry stages are dumped as int64; everything else as fp32.
        let want = golden
            .f32s(name)
            .or_else(|_| golden.ints(name).map(|v| v.into_iter().map(|x| x as f32).collect()))
            .expect("golden tensor");
        if got.len() != want.len() {
            println!("{:<34} FAIL (length {} vs golden {})", name, got.len(), want.len());
            ok = false;
            continue;
        }
        let scale = want.iter().fold(0f32, |m, w| m.max(w.abs()));
        let got_inj = inj_map.get(name.as_str()).cloned().cloned().unwrap_or_default();
        let is_int = name == "position_ids" || name == "cu_seqlens";
        let inj = if got_inj.len() == want.len() { spread(&got_inj, &want) } else { f32::NAN };
        let flip = if got_inj.len() == want.len() { spread(got, &got_inj) } else { f32::NAN };
        let own = spread(got, &want);
        let drift = (DRIFT_REL * scale).max(1e-6);
        let exact_ok = is_int.then(|| exact(got, &want));
        let fp32_err = fp32.as_ref().filter(|f| f.has(name)).and_then(|f| {
            let b = f.f32s(name).ok()?;
            let b: Vec<f32> = if b.len() == want.len() {
                b
            } else {
                f.ints(name).ok()?.into_iter().map(|x| x as f32).collect()
            };
            (b.len() == want.len()).then(|| spread(&want, &b))
        });
        let own_fp32 = fp32.as_ref().filter(|f| f.has(name)).and_then(|f| {
            let b = f.f32s(name).ok()?;
            let b: Vec<f32> = if b.len() == got.len() {
                b
            } else {
                f.ints(name).ok()?.into_iter().map(|x| x as f32).collect()
            };
            (b.len() == got.len()).then(|| spread(got, &b))
        });
        let stage_ok = if let Some(e) = exact_ok {
            e
        } else {
            // `own` and `flip` can both overflow to +inf, and `inf <= inf` passes
            [inj, own, flip].iter().all(|e| e.is_finite()) && inj <= drift && own <= drift + flip
        };
        if exact_ok.is_some() {
            n_exact += 1;
        } else if own <= drift && inj <= drift {
            n_strict += 1;
        }
        stages.push(Stage {
            name: name.clone(),
            got_own: got.clone(),
            got_inj,
            want,
            scale,
            drift,
            inj,
            flip,
            own,
            fp32_err,
            own_fp32,
            exact_ok,
            ok: stage_ok,
        });
    }

    println!(
        "{:<34} {:>10} {:>10} {:>10} {:>10} {:>10} {:>10}  {:<6} rule",
        "stage", "inj", "flip", "own", "max|ref|", "ref bf16", "own fp32", "verdict"
    );
    for s in &stages {
        let verdict = if !s.ok { "FAIL" } else { "ok" };
        let col = |v: Option<f32>| v.map_or_else(|| "     -".to_string(), |v| format!("{v:>10.2e}"));
        println!(
            "{:<34} {:>10.3e} {:>10.3e} {:>10.3e} {:>10.3e} {} {}  {:<6} {}",
            s.name,
            s.inj,
            s.flip,
            s.own,
            s.scale,
            col(s.fp32_err),
            col(s.own_fp32),
            verdict,
            s.rule()
        );
        if !s.ok && s.exact_ok.is_none() {
            let worst = diff(&s.got_own, &s.want).worst;
            println!(
                "    worst at flat index {worst}: own {:e} inj {:e} want {:e}",
                s.got_own[worst], s.got_inj[worst], s.want[worst]
            );
        }
        ok &= s.ok;
    }

    let checked = stages.len();
    println!(
        "\nchecked {checked} stages ({} geometry stages exact, {n_strict} inside the strict \
         single-stage bound), {} skipped (not in the golden)",
        n_exact,
        skipped.len()
    );
    if !skipped.is_empty() {
        println!("skipped: {}", skipped.join(", "));
    }

    // The two right-hand columns are the honest headline: `ref bf16` is how far
    // upstream's own bf16 run sits from the exact fp32 answer, `own fp32` is how
    // far this engine's free run sits from it.  Where the engine is comparable to
    // upstream, no bf16 implementation can do better on this checkpoint.
    if fp32.is_some() {
        println!(
            "\nfree-run fidelity vs the exact (fp32) reference, worst stages by upstream's own error:"
        );
        let mut rows: Vec<(&str, f32, f32, f32)> = stages
            .iter()
            .filter_map(|s| Some((s.name.as_str(), s.fp32_err?, s.own_fp32?, s.scale)))
            .collect();
        rows.sort_by(|a, b| {
            let (x, y) = (a.1 / a.3.max(1e-30), b.1 / b.3.max(1e-30));
            y.total_cmp(&x)
        });
        for (name, r, o, scale) in rows.iter().take(8) {
            println!(
                "  {name:<34} upstream bf16 {:>8.3e}  engine {:>8.3e}  (rel to max|ref| {scale:.3e})",
                r / scale.max(1e-30),
                o / scale.max(1e-30)
            );
        }
    }

    // The reference's own bf16 error, for the reader's benefit.  Stages where
    // the reference is itself far from the exact answer cannot be checked more
    // tightly than that by anyone; the injected run sidesteps this by removing
    // the drift from each stage's *input*.
    if let Some(_f) = &fp32 {
        println!("\nthe reference's own bf16 error (vs the fp32 dump), largest stages:");
        let mut rows: Vec<(&str, f32, f32)> = stages
            .iter()
            .filter_map(|s| s.fp32_err.map(|e| (s.name.as_str(), e, s.scale)))
            .collect();
        rows.sort_by(|a, b| {
            let (x, y) = (a.1 / a.2.max(1e-30), b.1 / b.2.max(1e-30));
            y.total_cmp(&x)
        });
        for (name, e, scale) in rows.iter().take(8) {
            println!(
                "  {name:<34} fp32 err {e:>10.3e}  max|ref| {scale:>10.3e}  rel {:>8.3e}",
                e / scale.max(1e-30)
            );
        }
    }

    // ---- negative controls -------------------------------------------------
    if args.neg_control {
        println!("\nnegative controls (every one must be rejected):");
        let mut controls_ok = true;

        // 1. A corrupted golden: bump one element past the stage's bound.
        for (name, frac) in [("patch_embed", 0.05f32), ("block.0.norm1", 0.05), ("merger.out", 0.05)] {
            let Some(s) = stages.iter().find(|s| s.name == name) else {
                continue;
            };
            let mut corrupt = s.want.clone();
            let last = corrupt.len() - 1;
            corrupt[last] += frac * s.scale;
            let d_inj = spread(&s.got_inj, &corrupt);
            let rejected = d_inj > s.drift;
            println!(
                "  corrupted golden {name} (+{:.0}% of scale): inj {:>10.3e} vs drift {:>10.3e} -> {}",
                100.0 * frac,
                d_inj,
                s.drift,
                if rejected { "rejected (ok)" } else { "ACCEPTED (BAD)" }
            );
            controls_ok &= rejected;
        }

        // 2. A corrupted input must move the output past the free-run bound.
        {
            let mut bad_pixels = pixel_values.clone();
            for v in bad_pixels.iter_mut() {
                *v += 0.5; // the pixels are normalised to [-1, 1]
            }
            let mut t2 = VisionTower::new(&store, vcfg, patches.max(1024)).expect("tower");
            let out2 = t2.encode(&stream, &bad_pixels, &grid).expect("encode (corrupt)");
            let s = stages.iter().find(|s| s.name == "merger.out").expect("merger.out stage");
            let d = spread(&out2.tokens, &s.want);
            let rejected = d > s.bound();
            println!(
                "  corrupted input (+0.5 per pixel): merger.out {:>10.3e} vs bound {:>10.3e} -> {}",
                d,
                s.bound(),
                if rejected { "rejected (ok)" } else { "ACCEPTED (BAD)" }
            );
            controls_ok &= rejected;
        }

        // 3. A corrupted *stage*: make block 13 read block 12's qkv weight.
        //    This is the control that proves the per-stage injected check has
        //    teeth deep in the tower, where the free run is reference-limited.
        {
            let mut t3 = VisionTower::new(&store, vcfg, patches.max(1024)).expect("tower");
            let wrong = tower.weights.blocks[12].qkv_w;
            t3.set_sabotage(Some((13, "qkv_w", wrong)));
            t3.set_capture(true, &args.capture_blocks);
            t3.set_injection(Some(inject.clone()), Some(inject_merger.clone()));
            t3.encode(&stream, &pixel_values, &grid).expect("encode (sabotaged)");
            let caps3 = t3.take_captures();
            let got = caps3
                .iter()
                .find(|(n, _)| n == "block.13.qkv")
                .map(|(_, v)| v.clone())
                .unwrap_or_default();
            let s = stages
                .iter()
                .find(|s| s.name == "block.13.qkv")
                .expect("block.13.qkv stage");
            let d = spread(&got, &s.want);
            let rejected = d > s.drift;
            println!(
                "  sabotaged stage (block 13 reads block 12's qkv weight): inj {:>10.3e} \
                 vs drift {:>10.3e} -> {}",
                d,
                s.drift,
                if rejected { "rejected (ok)" } else { "ACCEPTED (BAD)" }
            );
            controls_ok &= rejected;
        }

        // 4. A genuinely wrong activation: SiLU in the MLP.  Must be rejected.
        {
            let mut t4 = VisionTower::new(&store, vcfg, patches.max(1024)).expect("tower");
            t4.set_mlp_activation_override(Some(2));
            t4.set_capture(true, &args.capture_blocks);
            t4.set_injection(Some(inject.clone()), Some(inject_merger.clone()));
            t4.encode(&stream, &pixel_values, &grid).expect("encode (silu)");
            let caps4 = t4.take_captures();
            let mut any_rejected = false;
            let mut worst = (String::new(), 0f32);
            for want_stage in stages.iter().filter(|s| s.name.ends_with(".mlp")) {
                let Some(got) = caps4.iter().find(|(n, _)| *n == want_stage.name) else {
                    continue;
                };
                let d = spread(&got.1, &want_stage.want);
                if d > want_stage.drift {
                    any_rejected = true;
                    let r = d / want_stage.drift;
                    if r > worst.1 {
                        worst = (want_stage.name.clone(), r);
                    }
                }
            }
            println!(
                "  wrong activation (SiLU in the MLP): {}",
                if any_rejected {
                    format!("rejected (ok), {} at {:.0}x the stage bound", worst.0, worst.1)
                } else {
                    "ACCEPTED (BAD)".to_string()
                }
            );
            controls_ok &= any_rejected;
        }

        // 5. The activation variant the spec warns about: the MLP uses
        //    `gelu_pytorch_tanh` and the merger plain `nn.GELU()`.  Both are
        //    implemented that way here, but the *distinction* turns out to be
        //    unresolvable at bf16: in fp32 the two functions differ by at most
        //    0.046 ulp over this tower's activation range, so after rounding
        //    they differ by at most one ulp.  This probe measures that, and gates
        //    on it: each stage must move by at most 2 ulps.  A genuinely wrong
        //    activation moves them by orders of magnitude more (control 4), so
        //    this both documents the finding and would catch a real mistake.
        {
            let mut t5 = VisionTower::new(&store, vcfg, patches.max(1024)).expect("tower");
            t5.set_mlp_activation_override(Some(1));
            t5.set_capture(true, &args.capture_blocks);
            t5.set_injection(Some(inject.clone()), Some(inject_merger.clone()));
            t5.encode(&stream, &pixel_values, &grid).expect("encode (erf gelu)");
            let caps5 = t5.take_captures();
            let mut worst_ulp = 0f32;
            let mut worst_name = String::new();
            let mut seen = 0usize;
            for want_stage in stages.iter().filter(|s| s.name.ends_with(".mlp")) {
                let Some(got) = caps5.iter().find(|(n, _)| *n == want_stage.name) else {
                    continue;
                };
                seen += 1;
                let d = spread(&got.1, &want_stage.want);
                let ulp = want_stage.scale * 2f32.powi(-8);
                let u = d / ulp.max(1e-30);
                if worse(u, worst_ulp) {
                    worst_ulp = u;
                    worst_name = want_stage.name.clone();
                }
            }
            let within = seen > 0 && worst_ulp <= 2.0;
            println!(
                "  activation variant (erf GELU in the MLP): largest move {:.2} ulp ({worst_name}) \
                 -> {}",
                worst_ulp,
                if within {
                    "indistinguishable at bf16, as predicted (ok)"
                } else {
                    "MOVES MORE THAN 2 ULP (BAD)"
                }
            );
            controls_ok &= within;
        }

        ok &= controls_ok;
    }

    // ---- the splice the text tower has to do -------------------------------
    {
        // Build a fake `inputs_embeds` with the image tokens' rows marked, and
        // check that the helper puts the embeddings there and nowhere else.
        let hidden = 2048usize;
        let seq = out_own.rows() + 7;
        let mut embeds = vec![-1.0f32; seq * hidden];
        let positions: Vec<usize> = (0..out_own.rows()).collect();
        crate::vision::splice_image_embeddings(
            &mut embeds,
            &positions,
            &out_own.tokens,
            hidden,
        )
        .expect("splice");
        let mut bad = 0usize;
        for (i, row) in embeds.chunks(hidden).enumerate() {
            let inside = positions.contains(&i);
            let changed = row.iter().any(|v| *v != -1.0);
            if inside != changed {
                bad += 1;
            }
        }
        let exact = embeds[..out_own.rows() * hidden]
            .iter()
            .zip(out_own.tokens.iter())
            .filter(|(a, b)| a != b)
            .count();
        println!(
            "\nsplice: {seq} rows, {} image rows, {bad} misplaced, {exact} mismatched values",
            out_own.rows()
        );
        ok &= bad == 0 && exact == 0;
    }

    // ---- the same splice, on the device -------------------------------------
    {
        // This is the path `forward.rs` takes: the tower writes the merged
        // embeddings straight into a device buffer, and they are copied into
        // the text tower's embedding matrix without ever touching the host.
        let hidden = 2048usize;
        let seq = out_own.rows() + 7;
        let positions: Vec<usize> = (0..out_own.rows()).collect();

        tower.set_capture(false, &[]);
        let mut embeds = tenyak_cuda::DeviceBuf::new(out_own.rows() * hidden * 2).expect("embeds");
        let rows = tower
            .encode_into(&stream, &pixel_values, &grid, &mut embeds)
            .expect("encode_into");
        assert_eq!(rows, out_own.rows());

        let mut dst = tenyak_cuda::DeviceBuf::new(seq * hidden * 2).expect("dst");
        dst.zero().expect("zero");

        crate::vision::splice_image_embeddings_device(
            &stream,
            &embeds,
            &positions,
            &mut dst,
            hidden,
        )
        .expect("device splice");
        stream.sync().expect("sync");

        let mut bits = vec![0u16; seq * hidden];
        dst.copy_to_host(&mut bits).expect("D2H");
        let vals: Vec<f32> = bits.iter().map(|b| tenyak_cuda::bf16_to_f32(*b)).collect();

        let mut bad = 0usize;
        let mut mism = 0usize;
        for (i, row) in vals.chunks(hidden).enumerate() {
            let inside = positions.contains(&i);
            let nonzero = row.iter().any(|v| *v != 0.0);
            if inside != nonzero {
                bad += 1;
            }
            if inside
                && row
                    .iter()
                    .zip(&out_own.tokens[i * hidden..(i + 1) * hidden])
                    .any(|(a, b)| a != b)
            {
                mism += 1;
            }
        }
        println!(
            "device splice: {seq} rows, {} image rows, {bad} misplaced, {mism} mismatched rows",
            out_own.rows()
        );
        ok &= bad == 0 && mism == 0;
    }

    // ---- throughput --------------------------------------------------------
    println!("\nthroughput:");
    tower.set_capture(false, &[]);
    let ms = bench(&mut tower, &stream, &pixel_values, &grid, args.bench_iters);
    println!(
        "  {}x{} px ({} patches, {} tokens): {:.2} ms/image",
        grid[0][2] * vcfg.patch_size as u32,
        grid[0][1] * vcfg.patch_size as u32,
        patches,
        merged,
        ms
    );
    // The same image through the other attention implementation, so the
    // before/after is measured in one process under one lease rather than
    // across two runs.
    {
        let other = if tower.attn_variant == tenyak_cuda::vision::variant::MMA {
            tenyak_cuda::vision::variant::FMA
        } else {
            tenyak_cuda::vision::variant::MMA
        };
        tower.set_attn_variant(other);
        let ms_other = bench(&mut tower, &stream, &pixel_values, &grid, args.bench_iters);
        tower.set_attn_variant(tenyak_cuda::vision::default_variant());
        println!(
            "  {}x{} px with attention variant {}: {:.2} ms/image  ({:.2}x vs variant {})",
            grid[0][2] * vcfg.patch_size as u32,
            grid[0][1] * vcfg.patch_size as u32,
            if other == tenyak_cuda::vision::variant::MMA { "mma" } else { "fma" },
            ms_other,
            ms_other / ms,
            if tower.attn_variant == tenyak_cuda::vision::variant::MMA { "mma" } else { "fma" },
        );
    }
    // How much of the per-image time is the attention kernel?  Time 27 calls
    // of it at exactly the shapes one image produces, against the same buffers
    // the tower uses, so the split is measured rather than guessed.  Both
    // implementations are timed.
    {
        let nh = vcfg.num_heads;
        let hd = vcfg.hidden_size / nh;
        let hh = vcfg.hidden_size;
        let iters = 27 * args.bench_iters;
        let bytes = patches * hh * 2;
        let q = tenyak_cuda::DeviceBuf::new(bytes * 2).expect("q");
        let kv = tenyak_cuda::DeviceBuf::new(bytes * 3).expect("kv");
        let out = tenyak_cuda::DeviceBuf::new(bytes).expect("out");
        let cu = tenyak_cuda::DeviceBuf::new(16).expect("cu");
        let cus: Vec<i32> = vec![0, patches as i32];
        cu.copy_from_host(&cus).expect("cu");
        q.zero().expect("zero");
        kv.zero().expect("zero");
        for (name, variant) in [
            ("mma", tenyak_cuda::vision::variant::MMA),
            ("fma", tenyak_cuda::vision::variant::FMA),
        ] {
            for _ in 0..3 {
                tenyak_cuda::vision::attn_variant(
                    &stream, q.as_ptr(), q.as_ptr(), kv.as_ptr(), cu.as_ptr(),
                    out.as_ptr(), patches, nh, hd, 1, patches,
                    0, 2 * hh, hh, 2 * hh, 2 * hh, 3 * hh, (hd as f32).powf(-0.5),
                    variant,
                )
                .expect("attn");
            }
            stream.sync().expect("sync");
            let t0 = Instant::now();
            for _ in 0..iters {
                tenyak_cuda::vision::attn_variant(
                    &stream, q.as_ptr(), q.as_ptr(), kv.as_ptr(), cu.as_ptr(),
                    out.as_ptr(), patches, nh, hd, 1, patches,
                    0, 2 * hh, hh, 2 * hh, 2 * hh, 3 * hh, (hd as f32).powf(-0.5),
                    variant,
                )
                .expect("attn");
            }
            stream.sync().expect("sync");
            let per = t0.elapsed().as_secs_f64() * 1000.0 / args.bench_iters as f64;
            println!(
                "  attention alone, {name} (27 blocks, {patches} patches, {nh} heads x {hd}): \
                 {per:.2} ms/image = {:.0}% of the total",
                100.0 * per / ms
            );
        }
    }

    if let Some((h, w)) = args.bench_grid {
        let gp = h * w;
        let pixels = synthetic_pixels(gp * 3 * 2 * 16 * 16);
        let g = vec![[1u32, h as u32, w as u32]];
        let mut t = VisionTower::new(&store, vcfg, gp.max(1024)).expect("tower");
        for (name, variant) in [
            ("mma", tenyak_cuda::vision::variant::MMA),
            ("fma", tenyak_cuda::vision::variant::FMA),
        ] {
            t.set_attn_variant(variant);
            let ms = bench(&mut t, &stream, &pixels, &g, args.bench_iters);
            println!(
                "  {}x{} px ({} patches, {} tokens), attention {name}: {:.2} ms/image",
                w * vcfg.patch_size,
                h * vcfg.patch_size,
                gp,
                gp / (vcfg.spatial_merge_size * vcfg.spatial_merge_size),
                ms
            );
            // The attention share at this shape, measured the same way as above.
            let nh = vcfg.num_heads;
            let hd = vcfg.hidden_size / nh;
            let hh = vcfg.hidden_size;
            let bytes = gp * hh * 2;
            let q = tenyak_cuda::DeviceBuf::new(bytes * 2).expect("q");
            let kv = tenyak_cuda::DeviceBuf::new(bytes * 3).expect("kv");
            let out = tenyak_cuda::DeviceBuf::new(bytes).expect("out");
            let cu = tenyak_cuda::DeviceBuf::new(16).expect("cu");
            let cus: Vec<i32> = vec![0, gp as i32];
            cu.copy_from_host(&cus).expect("cu");
            q.zero().expect("zero");
            kv.zero().expect("zero");
            let iters = 27 * args.bench_iters;
            for _ in 0..3 {
                tenyak_cuda::vision::attn_variant(
                    &stream, q.as_ptr(), q.as_ptr(), kv.as_ptr(), cu.as_ptr(),
                    out.as_ptr(), gp, nh, hd, 1, gp, 0, 2 * hh, hh, 2 * hh, 2 * hh,
                    3 * hh, (hd as f32).powf(-0.5), variant,
                )
                .expect("attn");
            }
            stream.sync().expect("sync");
            let t0 = Instant::now();
            for _ in 0..iters {
                tenyak_cuda::vision::attn_variant(
                    &stream, q.as_ptr(), q.as_ptr(), kv.as_ptr(), cu.as_ptr(),
                    out.as_ptr(), gp, nh, hd, 1, gp, 0, 2 * hh, hh, 2 * hh, 2 * hh,
                    3 * hh, (hd as f32).powf(-0.5), variant,
                )
                .expect("attn");
            }
            stream.sync().expect("sync");
            let per = t0.elapsed().as_secs_f64() * 1000.0 / args.bench_iters as f64;
            println!(
                "      attention alone, {name}: {per:.2} ms/image = {:.0}% of the total",
                100.0 * per / ms
            );
        }
    }

    if ok {
        println!("\nPASS");
    } else {
        println!("\nFAIL");
        std::process::exit(1);
    }
}

/// Time `iters` encodes and return the best ms per image.
fn bench(
    tower: &mut VisionTower,
    stream: &Stream,
    pixels: &[f32],
    grid: &[Grid],
    iters: usize,
) -> f64 {
    // warm up: the first call also pulls the vision weights onto the device
    for _ in 0..3 {
        tower.encode(stream, pixels, grid).expect("warmup");
    }
    let mut best = f64::MAX;
    let mut best_prep = 0u128;
    let mut best_gpu = 0u128;
    for _ in 0..iters {
        let t0 = Instant::now();
        tower.encode(stream, pixels, grid).expect("bench");
        stream.sync().expect("sync");
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        if ms < best {
            best = ms;
            best_prep = tower.prep_us;
            best_gpu = tower.gpu_us;
        }
    }
    println!(
        "    best run: {:.2} ms total = {:.2} ms host input prep + {:.2} ms device",
        best,
        best_prep as f64 / 1000.0,
        best_gpu as f64 / 1000.0
    );
    best
}

/// Pseudo-random pixel values for a synthetic grid (timing only).
fn synthetic_pixels(n: usize) -> Vec<f32> {
    let mut v = Vec::with_capacity(n);
    let mut x: u32 = 0x1234_5678;
    for _ in 0..n {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        v.push(((x >> 8) as f32 / (1u32 << 24) as f32) - 0.5);
    }
    v
}
