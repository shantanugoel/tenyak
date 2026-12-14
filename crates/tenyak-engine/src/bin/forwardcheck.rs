//! Runs the engine's full forward pass on the oracle's tiny model and diffs
//! every intermediate the oracle dumped, layer by layer.
//!
//! Every bound comes from the two oracles alone.  A capture or a golden that
//! is not finite fails: `spread` returns `+inf` for a NaN or a one-sided
//! infinity, and every comparison tests the result for finiteness, so an
//! infinite bound cannot launder a NaN into a pass.
//!
//! On Inkling the greedy next token may also be grounded in the oracle floor:
//! when the fp32 reference and the bf16 floor pick different tokens on the
//! last row, the engine's flip passes as long as its shortfall is inside twice
//! the two oracles' own spread on that row.
//!
//! Run with:
//!   ./target/release/forwardcheck tools/oracle/tiny-model-stacked tools/oracle/goldens/tiny-bf16

use std::path::{Path, PathBuf};

use knobs::Ns;

use tenyak_engine::golden::Golden;
use tenyak_engine::Engine;
use tenyak_model::{Config, ModelArch, ModelConfig, ModelStore};

/// How many layers of accumulated rounding sit behind a captured tensor.
///
/// A tensor belonging to layer `l` is computed from a residual stream that has
/// already been through `l` layers, so its bound has to account for that drift.
/// Tensors after the stack (`final_hidden_state`, `logits`) sit at the full
/// depth.
fn depth_of(name: &str, n_layers: usize) -> usize {
    if name.starts_with("embed_tokens") {
        return 0;
    }
    if name.starts_with("final_hidden_state") || name == "logits" {
        return n_layers;
    }
    let mut parts = name.split('.');
    if let Some(second) = parts.nth(1) {
        if let Ok(l) = second.parse::<usize>() {
            return l + 1;
        }
    }
    0
}

/// Layout facts needed to bring an engine capture and a golden into the same
/// element order.
struct Dims {
    t: usize,
    nkv: usize,
    hd: usize,
    conv_dim: usize,
    k: usize,
}

/// Bring an engine capture and its golden into one element order.
///
/// The KV cache is the awkward one: the engine captures the whole allocated
/// buffer while the golden holds only the rows this run filled, so the row
/// count has to come from the golden.
fn align(name: &str, got: &[f32], want: &[f32], d: &Dims) -> (Vec<f32>, Vec<f32>) {
    if name.contains(".keys") || name.contains(".values") {
        // oracle: [1, nkv, kv_len, hd]; engine: [max_len, nkv, hd]
        let kv_len = want.len() / (d.nkv * d.hd);
        let mut a = Vec::with_capacity(want.len());
        let mut b = Vec::with_capacity(want.len());
        for hh in 0..d.nkv {
            for p in 0..kv_len {
                for x in 0..d.hd {
                    a.push(got[(p * d.nkv + hh) * d.hd + x]);
                    b.push(want[(hh * kv_len + p) * d.hd + x]);
                }
            }
        }
        (a, b)
    } else if name.ends_with(".conv") && name.starts_with("deltanet.") {
        // goldens: conv1d output before SiLU, channel-major [conv_dim, T];
        // engine: after SiLU, token-major [T, conv_dim]
        let mut b = Vec::with_capacity(want.len());
        for p in 0..d.t {
            for c in 0..d.conv_dim {
                let x = want[c * d.t + p];
                b.push(x / (1.0 + (-x).exp()));
            }
        }
        (got.to_vec(), b)
    } else if name.contains("conv_state") {
        // engine keeps the last k-1 tokens, oracle the last k
        let mut a = Vec::with_capacity(want.len() / d.k * (d.k - 1));
        let mut b = Vec::with_capacity(want.len() / d.k * (d.k - 1));
        for c in 0..d.conv_dim {
            for j in 1..d.k {
                a.push(got[c * (d.k - 1) + (j - 1)]);
                b.push(want[c * d.k + j]);
            }
        }
        (a, b)
    } else {
        (got.to_vec(), want.to_vec())
    }
}

/// Largest elementwise disagreement between two equally shaped tensors.
///
/// A `NaN` on either side, or an infinity on one side only, is not a
/// disagreement that can be bounded: it returns `+inf`, so every comparison
/// that uses it fails.  The callers also test the result for finiteness,
/// because `+inf <= +inf` would otherwise pass.  A matching pair of
/// infinities scores 0.  Finite inputs give exactly what they gave before.
fn spread(a: &[f32], b: &[f32]) -> f32 {
    let mut m = 0f32;
    for (x, y) in a.iter().zip(b) {
        if x.is_nan() || y.is_nan() {
            return f32::INFINITY;
        }
        if x.is_infinite() || y.is_infinite() {
            if x != y {
                return f32::INFINITY;
            }
            continue;
        }
        m = m.max((x - y).abs());
    }
    m
}

/// Write the goldens' own discrete decisions in the engine's injection format:
/// `router.<l>.idx.i32` + `router.<l>.w.bf16`, and `qsa.<l>.i32`.
///
/// The dump stores bf16 tensors widened to fp32, so truncating to the top 16
/// bits recovers the exact bf16 the reference used.
fn write_injections(g: &Golden, dir: &Path) {
    std::fs::create_dir_all(dir).expect("injection dir");
    for name in g.names() {
        let Some(layer) = name.split('.').nth(1).and_then(|s| s.parse::<usize>().ok()) else {
            continue;
        };
        let i32_bytes = |v: Vec<i64>| -> Vec<u8> {
            v.iter().flat_map(|x| (*x as i32).to_le_bytes()).collect()
        };
        if name.starts_with("router.") && name.ends_with("topk_indices") {
            std::fs::write(dir.join(format!("router.{layer}.idx.i32")), i32_bytes(g.ints(name).unwrap()))
                .expect("write router idx");
        } else if name.starts_with("router.") && name.ends_with("topk_weights") {
            let bytes: Vec<u8> = g
                .f32s(name)
                .unwrap()
                .iter()
                .flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes())
                .collect();
            std::fs::write(dir.join(format!("router.{layer}.w.bf16")), bytes)
                .expect("write router weights");
        } else if name.starts_with("qsa.") && name.ends_with("topk_indices") {
            std::fs::write(dir.join(format!("qsa.{layer}.i32")), i32_bytes(g.ints(name).unwrap()))
                .expect("write indexer selection");
        }
    }
}

/// Compare one tensor across both runs.
///
/// `got` is the engine choosing for itself, `want` the golden.  `flip` is
/// `|own - injected|`, measured by running the same input twice, and `inj` is
/// the injected run's own distance from the golden.
///
/// The bound is `drift + flip`, which is exact rather than estimated: the
/// injected run made the reference's choices, so
/// `|own - want| <= |own - inj| + |inj - want| <= flip + drift`.  `flip` is a
/// measurement of this engine's own selection sensitivity, so it cannot be
/// tuned, and it needs no fp32 dump.
///
/// `inj <= drift` is checked separately and is what keeps the bound honest: a
/// broken kernel shows up there, and the flip term cannot launder it because a
/// broken kernel would also move the injected run.
fn compare_terms(
    name: &str,
    got: &[f32],
    want: &[f32],
    drift: f32,
    flip: Option<f32>,
    inj: Option<f32>,
    floor: Option<f32>,
) -> bool {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    let own = spread(got, want);
    let scale = want.iter().fold(0f32, |m, w| m.max(w.abs()));
    let strict = own <= (0.02 * scale).max(1e-6);
    let flip = flip.unwrap_or(0.0);
    let bound = drift + flip;
    let own_ok = own.is_finite() && bound.is_finite() && own <= bound.max(1e-6);
    let inj_ok = inj.is_none_or(|a| a.is_finite() && drift.is_finite() && a <= drift.max(1e-6));
    let ok = own_ok && inj_ok;
    let verdict = match (own_ok, inj_ok, strict) {
        (false, _, _) => "FAIL",
        (_, false, _) => "FAIL (injected)",
        (true, true, true) => "ok",
        (true, true, false) if flip > 0.0 => "ok (selection flip)",
        (true, true, false) => "ok (drift)",
    };
    println!(
        "{:<40} own {:>9.3e} inj {:>9.3e} max|ref| {:>9.3e} {:<19} \
         [bound {:.3e} = drift {:.3e} + flip {:.3e}; strict 2%: {}{}]",
        name,
        own,
        inj.unwrap_or(f32::NAN),
        scale,
        verdict,
        bound,
        drift,
        flip,
        if strict { "ok" } else { "over" },
        floor.map_or(String::new(), |f| format!("; oracle floor {f:.3e}"))
    );
    if !ok {
        // a non-finite element is what made it fail: name the first one
        // instead of ranking differences that are not numbers
        let worst = got
            .iter()
            .zip(want)
            .position(|(x, y)| !x.is_finite() || !y.is_finite())
            .or_else(|| {
                got.iter()
                    .zip(want)
                    .enumerate()
                    .max_by(|a, b| (a.1 .0 - a.1 .1).abs().total_cmp(&(b.1 .0 - b.1 .1).abs()))
                    .map(|(i, _)| i)
            })
            .unwrap();
        println!(
            "    worst at flat index {worst}: got {:e} want {:e}",
            got[worst], want[worst]
        );
    }
    ok
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: forwardcheck <model-dir> <oracle-dump-dir> [fp32-dump-dir] [inject-dir]");
        std::process::exit(2);
    }
    let model_dir = Path::new(&args[1]);
    let dump_dir = Path::new(&args[2]);
    let fp32_dir = args.get(3).map(|d| Path::new(d).to_path_buf());
    let inject_dir = args
        .get(4)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("tmp/forwardcheck-inject"));

    let model_cfg = ModelConfig::from_dir(model_dir).expect("model config");
    match model_cfg.common.arch {
        ModelArch::Qwen4Moe => run_qwen4(model_dir, dump_dir, fp32_dir, inject_dir),
        ModelArch::Inkling2Loop => run_inkling2(&model_cfg, model_dir, dump_dir, fp32_dir, inject_dir),
    }
}

fn read_bin_f32(path: &Path) -> Result<Vec<f32>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() % 4 != 0 {
        return Err(format!("{}: byte length {} not divisible by 4", path.display(), bytes.len()));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect())
}

fn write_inkling2_injections(g: &Golden, n_visits: usize, dir: &Path) {
    std::fs::create_dir_all(dir).expect("injection dir");
    for v in 0..n_visits {
        let idx_name = format!("v{v}.router_indices");
        let w_name = format!("v{v}.router_weights");
        let idx_bytes: Vec<u8> = g
            .ints(&idx_name)
            .unwrap_or_else(|e| panic!("{idx_name}: {e}"))
            .iter()
            .flat_map(|x| (*x as i32).to_le_bytes())
            .collect();
        let w_bytes: Vec<u8> = g
            .f32s(&w_name)
            .unwrap_or_else(|e| panic!("{w_name}: {e}"))
            .iter()
            .flat_map(|x| x.to_le_bytes())
            .collect();
        std::fs::write(dir.join(format!("v{v}.router_indices.i32")), idx_bytes)
            .expect("write router indices");
        std::fs::write(dir.join(format!("v{v}.router_weights.f32")), w_bytes)
            .expect("write router weights");
    }
}

fn discover_inkling2_floor(dump_dir: &Path, fp32_dir: Option<&PathBuf>) -> Option<(PathBuf, Golden)> {
    if let Some(d) = fp32_dir {
        if let Ok(g) = Golden::open(&d.join("forward.safetensors")) {
            return Some((d.clone(), g));
        }
    }
    let s = dump_dir.to_string_lossy();
    let mut candidates: Vec<PathBuf> = Vec::new();
    if s.contains("fp32-w4a4") {
        candidates.push(PathBuf::from(s.replace("fp32-w4a4", "bf16-w4a4")));
        candidates.push(PathBuf::from(s.replace("fp32-w4a4", "hf-stock")));
    }
    if let Some(stem) = s.strip_suffix("-check") {
        candidates.push(PathBuf::from(format!("{stem}-bf16-w4a4")));
        candidates.push(PathBuf::from(format!("{stem}-stock")));
    }
    candidates.push(PathBuf::from(format!("{s}-bf16-w4a4")));
    candidates.push(PathBuf::from(format!("{s}-stock")));
    for cand in candidates {
        if cand != dump_dir {
            if let Ok(g) = Golden::open(&cand.join("forward.safetensors")) {
                return Some((cand, g));
            }
        }
    }
    None
}

fn load_inkling2_gate_biases(model_dir: &Path, tc: &tenyak_model::Inkling2TextConfig) -> Vec<Vec<f32>> {
    let visits = tc.effective_visits();
    let e = tc.n_routed_experts;
    if !tc.use_gate_bias {
        return vec![vec![0.0; e]; visits.len()];
    }
    let store = ModelStore::open(model_dir).expect("open model store for gate bias");
    visits
        .iter()
        .map(|&(_, phys, _)| {
            let name = format!("model.llm.layers.{phys}.mlp.gate.bias");
            let info = store.require(&name).expect("gate bias");
            let bytes = store.host_bytes(info.id);
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect()
        })
        .collect()
}

fn run_inkling2(
    model_cfg: &ModelConfig,
    model_dir: &Path,
    dump_dir: &Path,
    fp32_dir: Option<PathBuf>,
    inject_dir: PathBuf,
) {
    let tc = model_cfg.as_inkling2().expect("inkling2 text config");
    let n_visits = tc.total_num_hidden_layers();
    let v_unpad = tc.unpadded_vocab_size();
    let gate_biases = load_inkling2_gate_biases(model_dir, tc);

    let manifest_path = dump_dir.join("manifest.json");
    let manifest_txt = std::fs::read_to_string(&manifest_path)
        .unwrap_or_else(|e| panic!("read {}: {e}", manifest_path.display()));
    assert!(
        manifest_txt.contains(&format!("\"visits\": {n_visits}")),
        "{}: visits mismatch (expected {n_visits})",
        manifest_path.display()
    );

    let g = Golden::open(&dump_dir.join("forward.safetensors")).expect("forward.safetensors");
    let floor_info = discover_inkling2_floor(dump_dir, fp32_dir.as_ref());
    if let Some((ref fdir, _)) = floor_info {
        println!("empirical floor dump: {}", fdir.display());
    } else {
        println!("empirical floor dump: none (strict 2% single-stage bound)");
    }
    let floor_golden = floor_info.as_ref().map(|(_, g)| g);
    let ids: Vec<u32> = g
        .ints("input_ids")
        .expect("input_ids")
        .into_iter()
        .map(|x| x as u32)
        .collect();
    let t = ids.len();
    assert!(
        manifest_txt.contains(&format!("\"seq_len\": {t}")),
        "{}: seq_len mismatch (expected {t})",
        manifest_path.display()
    );

    // Cross-check raw .bin oracle artifacts if present alongside forward.safetensors.
    let logits_bin_path = dump_dir.join("logits.bin");
    if logits_bin_path.exists() {
        let bin_logits = read_bin_f32(&logits_bin_path).expect("logits.bin");
        let sf_logits = g.f32s("logits").expect("logits");
        assert_eq!(bin_logits, sf_logits, "logits.bin vs forward.safetensors mismatch");
    }

    let mut engine = Engine::new(model_dir, t, 4, t.max(512), t).expect("engine");
    engine.set_capture(true);

    write_inkling2_injections(&g, n_visits, &inject_dir);

    engine.set_router_injection(Some(inject_dir.display().to_string()));
    let slot_inj = engine.new_sequence().expect("slot_inj");
    let logits_inj = engine.forward(slot_inj, &ids).expect("injected forward");
    let (caps_inj, caps_i_inj) = engine.take_captures();

    engine.set_router_injection(None);
    let slot = engine.new_sequence().expect("slot");
    let logits = engine.forward(slot, &ids).expect("forward");
    let (caps, caps_i) = engine.take_captures();
    let caps_inj_map: std::collections::HashMap<String, Vec<f32>> = caps_inj.into_iter().collect();
    let caps_i_map: std::collections::HashMap<String, Vec<i64>> = caps_i.iter().cloned().collect();
    let caps_i_inj_map: std::collections::HashMap<String, Vec<i64>> = caps_i_inj.into_iter().collect();

    if let Some(dir) = knobs::ns::value(Ns::Debug, "dump-dir") {
        let dir = Path::new(&dir);
        std::fs::create_dir_all(dir).expect("dump dir");
        for (name, got) in &caps {
            let safe: String = name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '_' { c } else { '_' })
                .collect();
            let bytes: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(dir.join(format!("{safe}.f32")), bytes).expect("write capture");
        }
        for (name, got) in &caps_inj_map {
            let safe: String = name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '_' { c } else { '_' })
                .collect();
            let bytes: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(dir.join(format!("{safe}.inj.f32")), bytes).expect("write capture");
        }
        for (name, got) in &caps_i {
            let safe: String = name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '_' { c } else { '_' })
                .collect();
            let bytes: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(dir.join(format!("{safe}.i64")), bytes).expect("write capture");
        }
    }

    let mut ok = true;
    let mut checked = 0usize;
    let mut skipped: Vec<String> = Vec::new();
    let top_k = tc.num_experts_per_tok;
    let sort_router_weights = |idx: &[i64], w: &[f32]| -> Vec<f32> {
        let mut out = Vec::with_capacity(w.len());
        for (ic, wc) in idx.chunks_exact(top_k).zip(w.chunks_exact(top_k)) {
            let mut pairs: Vec<(i64, f32)> = ic.iter().copied().zip(wc.iter().copied()).collect();
            pairs.sort_by_key(|p| p.0);
            out.extend(pairs.into_iter().map(|p| p.1));
        }
        out
    };
    let mut v0_moe_drift = 0.0f32;

    for (name, got) in &caps {
        if !g.has(name) {
            skipped.push(name.clone());
            continue;
        }
        let want_raw = g.f32s(name).expect("golden f32");
        if let Some(prefix) = name.strip_suffix(".router_weights") {
            let iname = format!("{prefix}.router_indices");
            let g_idx = caps_i_map.get(&iname).expect("router idx own");
            let w_idx = g.ints(&iname).expect("golden router idx");
            let b_raw = caps_inj_map.get(name);
            let b_idx = caps_i_inj_map.get(&iname);

            // Compare weights only for matching expert IDs per token (Fix Bug B).
            let mut m_own = Vec::new();
            let mut m_want = Vec::new();
            let mut m_inj = Vec::new();
            for tok in 0..t {
                let gi = &g_idx[tok * top_k..(tok + 1) * top_k];
                let gw = &got[tok * top_k..(tok + 1) * top_k];
                let wi = &w_idx[tok * top_k..(tok + 1) * top_k];
                let ww = &want_raw[tok * top_k..(tok + 1) * top_k];
                for (pos_w, &exp_id) in wi.iter().enumerate() {
                    if let Some(pos_g) = gi.iter().position(|&x| x == exp_id) {
                        m_own.push(gw[pos_g]);
                        m_want.push(ww[pos_w]);
                        if let (Some(br), Some(bi)) = (b_raw, b_idx) {
                            let bi_tok = &bi[tok * top_k..(tok + 1) * top_k];
                            let bw_tok = &br[tok * top_k..(tok + 1) * top_k];
                            let pos_b = bi_tok
                                .iter()
                                .position(|&x| x == exp_id)
                                .expect("injected expert id matches golden");
                            m_inj.push(bw_tok[pos_b]);
                        }
                    }
                }
            }

            // Full-slice injected vs golden check (expert IDs are identical in injected run).
            let w_sorted = sort_router_weights(&w_idx, &want_raw);
            let inj_full = b_raw.zip(b_idx).map(|(b, bi)| {
                let b_sorted = sort_router_weights(bi, b);
                spread(&b_sorted, &w_sorted)
            });

            let scale = want_raw.iter().fold(0f32, |m, w| m.max(w.abs()));
            let floor = floor_golden.and_then(|f| {
                let fw = f.f32s(name).ok()?;
                let fi = f.ints(&iname).ok()?;
                let mut f_want = Vec::new();
                let mut f_floor = Vec::new();
                for tok in 0..t {
                    let wi = &w_idx[tok * top_k..(tok + 1) * top_k];
                    let ww = &want_raw[tok * top_k..(tok + 1) * top_k];
                    let fi_tok = &fi[tok * top_k..(tok + 1) * top_k];
                    let fw_tok = &fw[tok * top_k..(tok + 1) * top_k];
                    for (pos_w, &exp_id) in wi.iter().enumerate() {
                        if let Some(pos_f) = fi_tok.iter().position(|&x| x == exp_id) {
                            f_want.push(ww[pos_w]);
                            f_floor.push(fw_tok[pos_f]);
                        }
                    }
                }
                (!f_want.is_empty()).then(|| spread(&f_want, &f_floor))
            });
            let drift = match floor {
                Some(fl) => 1.5 * fl + 0.02 * scale,
                None => 0.02 * scale,
            };
            let own_s = if m_own.is_empty() {
                f32::INFINITY
            } else {
                spread(&m_own, &m_want)
            };
            let flip_s = if m_own.is_empty() || m_inj.len() != m_own.len() {
                0.0
            } else {
                spread(&m_own, &m_inj)
            };
            let inj_s = inj_full;
            let bound = drift + flip_s;
            // a NaN in a weight of an expert the golden did not pick would not
            // reach `m_own`, so the whole capture is checked for finiteness here
            let own_ok = got.iter().all(|x| x.is_finite())
                && own_s.is_finite()
                && bound.is_finite()
                && own_s <= bound.max(1e-6);
            let inj_ok = inj_s.is_none_or(|a| a.is_finite() && drift.is_finite() && a <= drift.max(1e-6));
            let pass = own_ok && inj_ok;
            let strict = own_s <= (0.02 * scale).max(1e-6);
            let verdict = match (own_ok, inj_ok, strict) {
                (false, _, _) => "FAIL",
                (_, false, _) => "FAIL (injected)",
                (true, true, true) => "ok",
                (true, true, false) if flip_s > 0.0 => "ok (selection flip)",
                (true, true, false) => "ok (drift)",
            };
            println!(
                "{:<40} own {:>9.3e} inj {:>9.3e} max|ref| {:>9.3e} {:<19} \
                 [bound {:.3e} = drift {:.3e} + flip {:.3e}; matched {}/{}; strict 2%: {}{}]",
                name,
                own_s,
                inj_s.unwrap_or(f32::NAN),
                scale,
                verdict,
                bound,
                drift,
                flip_s,
                m_own.len(),
                want_raw.len(),
                if strict { "ok" } else { "over" },
                floor.map_or(String::new(), |f| format!("; oracle floor {f:.3e}"))
            );
            ok &= pass;
            checked += 1;
            continue;
        }

        let scale = want_raw.iter().fold(0f32, |m, w| m.max(w.abs()));
        let (flip, inj) = match caps_inj_map.get(name) {
            Some(b) if b.len() == want_raw.len() => (Some(spread(got, b)), Some(spread(b, &want_raw))),
            _ => (None, None),
        };
        let floor = floor_golden.and_then(|f| {
            let b32 = f.f32s(name).ok()?;
            (b32.len() == want_raw.len()).then(|| spread(&want_raw, &b32))
        });
        let drift = match floor {
            Some(fl) => 1.5 * fl + 0.02 * scale,
            None => 0.02 * scale,
        };
        if name == "v0.moe_out" {
            v0_moe_drift = drift;
        }
        let pass = compare_terms(name, got, &want_raw, drift, flip, inj, floor);
        ok &= pass;
        checked += 1;
    }

    for (name, got) in &caps_i {
        if !g.has(name) {
            skipped.push(name.clone());
            continue;
        }
        let want = g.ints(name).expect("golden ints");
        checked += 1;
        let visit_idx = name
            .strip_prefix('v')
            .and_then(|r| r.split_once('.'))
            .and_then(|(v_str, _)| v_str.parse::<usize>().ok());

        // True unordered set difference per token.
        let mut set_diffs = 0usize;
        let mut tok_diffs = 0usize;
        for (gc, wc) in got.chunks_exact(top_k).zip(want.chunks_exact(top_k)) {
            let d = gc.iter().filter(|x| !wc.contains(x)).count();
            set_diffs += d;
            if d > 0 {
                tok_diffs += 1;
            }
        }
        if set_diffs == 0 {
            println!("{:<40} ok (0 of {} entries differ)", name, want.len());
            continue;
        }
        // v0 has identical inputs (exact embed_out & 1-ULP attn), so router indices must match exactly.
        if visit_idx == Some(0) {
            println!(
                "{:<40} FAIL ({} of {} entries differ over {} tokens; v0 must match)",
                name,
                set_diffs,
                want.len(),
                tok_diffs
            );
            ok = false;
            continue;
        }

        // Fix Bug A: never launder router_indices via downstream moe_out; verify own top-k
        // optimality and ground any flips in router score error & empirical floor.
        let Some(vi) = visit_idx else {
            println!("{:<40} FAIL ({} of {} entries differ; ungrounded)", name, set_diffs, want.len());
            ok = false;
            continue;
        };
        let lg_name = format!("v{vi}.router_logits");
        let (Some(mine_lg), Ok(gold_lg)) = (caps.iter().find(|(n, _)| *n == lg_name), g.f32s(&lg_name)) else {
            println!(
                "{:<40} FAIL ({} of {} entries differ; no router_logits to ground flips)",
                name,
                set_diffs,
                want.len()
            );
            ok = false;
            continue;
        };
        let e = tc.n_routed_experts;
        let bias = &gate_biases[vi];
        let sigmoid = |x: f32| 1.0f32 / (1.0f32 + (-x).exp());
        let mut score_tol = 0.0f32;
        let mut worst_deficit = 0.0f32;
        let mut worst_own = f32::NEG_INFINITY;
        let mut own_scores = vec![0.0f32; e];
        let mut gold_scores = vec![0.0f32; e];
        for tok in 0..t {
            let my_row = &mine_lg.1[tok * e..(tok + 1) * e];
            let g_row = &gold_lg[tok * e..(tok + 1) * e];
            for j in 0..e {
                own_scores[j] = sigmoid(my_row[j]) + bias[j];
                gold_scores[j] = sigmoid(g_row[j]) + bias[j];
                score_tol = score_tol.max((own_scores[j] - gold_scores[j]).abs());
            }
            let my_idx = &got[tok * top_k..(tok + 1) * top_k];
            let g_idx = &want[tok * top_k..(tok + 1) * top_k];
            let own_weak = my_idx.iter().map(|&i| own_scores[i as usize]).fold(f32::INFINITY, f32::min);
            let best_unpicked = (0..e)
                .filter(|j| !my_idx.contains(&(*j as i64)))
                .map(|j| own_scores[j])
                .fold(f32::NEG_INFINITY, f32::max);
            worst_own = worst_own.max(best_unpicked - own_weak);

            let gold_weak = g_idx.iter().map(|&i| gold_scores[i as usize]).fold(f32::INFINITY, f32::min);
            for &i in my_idx {
                if !g_idx.contains(&i) {
                    worst_deficit = worst_deficit.max(gold_weak - gold_scores[i as usize]);
                }
            }
        }
        let floor_score_tol = floor_golden.and_then(|fg| {
            let fl_lg = fg.f32s(&lg_name).ok()?;
            let mut m = 0.0f32;
            for tok in 0..t {
                for j in 0..e {
                    let gs = sigmoid(gold_lg[tok * e + j]) + bias[j];
                    let fs = sigmoid(fl_lg[tok * e + j]) + bias[j];
                    m = m.max((gs - fs).abs());
                }
            }
            Some(m)
        });
        let tol = match floor_score_tol {
            Some(ft) => 2.0 * score_tol.max(ft),
            None => 2.0 * score_tol,
        };
        let optimal_ok = worst_own <= 1e-5;
        let grounded_ok = floor_golden.is_some() && worst_deficit <= tol;
        let pass = optimal_ok && grounded_ok;
        println!(
            "{:<40} {} ({} of {} entries differ over {} tokens; deficit {:.3e} <= tol {:.3e}; own top-k err {:.3e}; floor_score_tol {})",
            name,
            if pass {
                "ok (within score/floor tol)"
            } else if !optimal_ok {
                "FAIL (suboptimal top-k)"
            } else if floor_golden.is_none() {
                "FAIL (ungrounded: no floor dump)"
            } else {
                "FAIL"
            },
            set_diffs,
            want.len(),
            tok_diffs,
            worst_deficit,
            tol,
            worst_own,
            floor_score_tol.map_or("none".into(), |v| format!("{v:.3e}"))
        );
        ok &= pass;
    }

    if logits.is_empty() {
        println!("\n{checked} checks (early stop, logits not compared)");
        if !ok {
            std::process::exit(1);
        }
        return;
    }

    let want_logits = g.f32s("logits").expect("golden logits");
    let logit_scale = want_logits.iter().fold(0f32, |m, w| m.max(w.abs()));
    let logit_floor = floor_golden
        .and_then(|f| f.f32s("logits").ok())
        .map(|b| spread(&want_logits, &b));
    let logit_drift = match logit_floor {
        Some(fl) => 1.5 * fl + 0.02 * logit_scale,
        None => 0.02 * logit_scale,
    };
    let (logit_flip, logit_inj) = if logits_inj.len() == want_logits.len() {
        (
            Some(spread(&logits, &logits_inj)),
            Some(spread(&logits_inj, &want_logits)),
        )
    } else {
        (None, None)
    };
    ok &= compare_terms(
        "logits",
        &logits,
        &want_logits,
        logit_drift,
        logit_flip,
        logit_inj,
        logit_floor,
    );
    checked += 1;

    let last = &logits[(t - 1) * v_unpad..t * v_unpad];
    // `total_cmp` never panics on a NaN, and a non-finite engine row fails
    // the line outright rather than being ranked
    let finite = last.iter().all(|x| x.is_finite());
    let next = last
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap();
    let want_row = &want_logits[(t - 1) * v_unpad..t * v_unpad];
    let mut best = (0usize, f32::NEG_INFINITY);
    for (i, x) in want_row.iter().enumerate() {
        if *x > best.1 {
            best = (i, *x);
        }
    }
    let mut sorted: Vec<f32> = want_row.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let margin = sorted[0] - sorted[1];
    let same = next == best.0;
    // The two oracles' own disagreement on this row, which says nothing about
    // the engine: when the bf16 floor picks a different token than the fp32
    // reference, the reference's own noise is larger than the engine's
    // shortfall, and the flip is grounded in that alone.
    let floor_last: Option<Vec<f32>> = floor_golden
        .and_then(|f| f.f32s("logits").ok())
        .filter(|b| b.len() == want_logits.len())
        .map(|b| b[(t - 1) * v_unpad..t * v_unpad].to_vec());
    let floor_best = floor_last.as_ref().map(|fr| {
        let mut fb = (0usize, f32::NEG_INFINITY);
        for (i, x) in fr.iter().enumerate() {
            if *x > fb.1 {
                fb = (i, *x);
            }
        }
        fb.0
    });
    let floor_bound = floor_last.as_ref().map(|fr| 2.0 * spread(want_row, fr));
    let deficit = want_row[best.0] - want_row[next];
    let grounded = match (floor_best, floor_bound) {
        (Some(f), Some(b)) => f != best.0 && b.is_finite() && deficit <= b,
        _ => false,
    };
    let verdict = if !finite {
        "FAIL"
    } else if same {
        "ok"
    } else if margin < 0.01 {
        "ok (inside the tie margin)"
    } else if grounded {
        "ok"
    } else {
        "FAIL"
    };
    let detail = match (floor_best, floor_bound) {
        (Some(f), Some(b)) if f != best.0 => format!(
            "oracle and its floor disagree: engine {next}, oracle {}, floor {f}; deficit {deficit:.4} <= floor bound {b:.4}",
            best.0
        ),
        (Some(f), Some(b)) => format!(
            "engine {next} vs oracle {}, floor {f}; top-1/top-2 margin {margin:.4}; deficit {deficit:.4}; floor bound {b:.4}",
            best.0
        ),
        _ => format!("engine {next} vs oracle {}, top-1/top-2 margin {margin:.4}", best.0),
    };
    println!(
        "{:<40} {} ({detail}{})",
        "greedy next token",
        verdict,
        if finite { "" } else { "; the engine's last row has a non-finite value" }
    );
    ok &= finite && (same || margin < 0.01 || grounded);

    // Negative control (Fix Bug C): corrupt v0.router_indices relative to golden ((gold_idx + 1) % E)
    // and verify the comparator rejects it (at v0.moe_out and/or logits).
    let neg_dir = inject_dir.join("neg-control");
    write_inkling2_injections(&g, n_visits, &neg_dir);
    let gold_v0_idx = g.ints("v0.router_indices").expect("v0.router_indices");
    let bad_idx: Vec<u8> = gold_v0_idx
        .iter()
        .flat_map(|&x| (((x as i32) + 1) % (tc.n_routed_experts as i32)).to_le_bytes())
        .collect();
    std::fs::write(neg_dir.join("v0.router_indices.i32"), bad_idx).expect("write neg idx");
    engine.set_capture(true);
    engine.set_router_injection(Some(neg_dir.display().to_string()));
    let slot_neg = engine.new_sequence().expect("slot_neg");
    let logits_neg = engine.forward(slot_neg, &ids).expect("neg forward");
    let (caps_neg, _) = engine.take_captures();
    engine.set_router_injection(None);
    engine.set_capture(false);
    let neg_v0_moe = caps_neg
        .iter()
        .find(|(n, _)| n == "v0.moe_out")
        .zip(g.f32s("v0.moe_out").ok())
        .map(|((_, a), b)| spread(a, &b))
        .unwrap_or(0.0);
    let neg_spread = spread(&logits_neg, &want_logits);
    let neg_rejected = neg_v0_moe > v0_moe_drift || neg_spread > logit_drift;
    println!(
        "{:<40} {} (corrupted v0.moe_out {:.3e} vs {:.3e}; logits {:.3e} vs {:.3e})",
        "negative control",
        if neg_rejected { "ok (rejected)" } else { "FAIL (not detected)" },
        neg_v0_moe,
        v0_moe_drift,
        neg_spread,
        logit_drift
    );
    ok &= neg_rejected;
    checked += 1;

    if !skipped.is_empty() {
        println!("\nnot in the goldens (skipped): {}", skipped.join(", "));
    }
    println!("\n{checked} checks, {}", if ok { "all passed" } else { "SOME FAILED" });
    if !ok {
        std::process::exit(1);
    }
}

fn run_qwen4(
    model_dir: &Path,
    dump_dir: &Path,
    fp32_dir: Option<PathBuf>,
    inject_dir: PathBuf,
) {
    let cfg = Config::load(model_dir).expect("config");
    let tc = &cfg.text_config;
    let n_layers = tc.num_hidden_layers;
    let g = Golden::open(&dump_dir.join("forward_seq48.safetensors")).expect("golden");
    let fp32_golden = fp32_dir
        .as_ref()
        .and_then(|d| Golden::open(&d.join("forward_seq48.safetensors")).ok());
    let ids: Vec<u32> = g.i64s("input_ids").unwrap().into_iter().map(|v| v as u32).collect();
    let t = ids.len();
    let v = tc.vocab_size;
    let nkv = tc.num_key_value_heads;
    let hd = tc.head_dim();
    let conv_dim = tc.linear_key_head_dim * tc.linear_num_key_heads * 2
        + tc.linear_value_head_dim * tc.linear_num_value_heads;
    let k = tc.linear_conv_kernel_dim;

    let mut engine = Engine::new(model_dir, t, 2, 512, t).expect("engine");
    engine.set_capture(true);

    // Two runs of the same input.  The first replays the goldens' own discrete
    // decisions (router top-k and indexer selection), so every stage's
    // arithmetic is checked against a run that made the *same* choices.  The
    // second lets the engine choose for itself.  The difference between the two
    // is a direct measurement of what a different-but-equally-valid selection
    // changes, which is the term the second run's bound needs -- no fp32 dump
    // and no fitted constant.
    write_injections(&g, &inject_dir);

    engine.set_indexer_injection(Some(inject_dir.display().to_string()), None);
    engine.set_router_injection(Some(inject_dir.display().to_string()));
    let slot_inj = engine.new_sequence().expect("slot");
    let logits_inj = engine.forward(slot_inj, &ids).expect("injected forward");
    let (caps_inj, _) = engine.take_captures();

    engine.set_indexer_injection(None, None);
    engine.set_router_injection(None);
    let slot = engine.new_sequence().expect("slot");
    let logits = engine.forward(slot, &ids).expect("forward");
    let (caps, caps_i) = engine.take_captures();
    let caps_inj: std::collections::HashMap<String, Vec<f32>> = caps_inj.into_iter().collect();

    // TENYAK_DEBUG=dump-dir=<dir> writes every capture as a raw little-endian file
    // (`.f32` / `.i32`, name sanitised) so mismatches can be inspected offline.
    if let Some(dir) = knobs::ns::value(Ns::Debug, "dump-dir") {
        let dir = Path::new(&dir);
        std::fs::create_dir_all(dir).expect("dump dir");
        let write = |name: &str, ext: &str, bytes: &[u8]| {
            let safe: String = name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() || c == '.' || c == '_' { c } else { '_' })
                .collect();
            std::fs::write(dir.join(format!("{safe}.{ext}")), bytes).expect("write capture");
        };
        for (name, got) in &caps {
            let bytes: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
            write(name, "f32", &bytes);
        }
        for (name, got) in &caps_i {
            let bytes: Vec<u8> = got.iter().flat_map(|v| v.to_le_bytes()).collect();
            write(name, "i64", &bytes);
        }
        println!("captures written to {}", dir.display());
    }

    let mut ok = true;
    let mut checked = 0usize;
    let mut skipped: Vec<String> = Vec::new();

    let dims = Dims { t, nkv, hd, conv_dim, k };

    for (name, got) in &caps {
        if !g.has(name) {
            skipped.push(name.clone());
            continue;
        }
        let golden = g.f32s(name).unwrap();
        let (got, want) = align(name, got, &golden, &dims);
        let depth = depth_of(name, n_layers);
        let scale = want.iter().fold(0f32, |m, w| m.max(w.abs()));
        // A 4-layer model has no meaningful drift, so keep the single-stage
        // bound there and use the depth-aware one for a deep stack.
        let drift = if n_layers <= 8 {
            0.02 * scale
        } else {
            0.02 * (1.0 + depth as f32).sqrt() * scale
        };
        // both terms come from the run that replayed the goldens' decisions
        let (flip, inj) = match caps_inj.get(name) {
            Some(b) => {
                let (b, _) = align(name, b, &golden, &dims);
                if b.len() == want.len() {
                    (Some(spread(&got, &b)), Some(spread(&b, &want)))
                } else {
                    (None, None)
                }
            }
            None => (None, None),
        };
        // corroboration only: the oracle's own bf16-vs-fp32 spread, when an fp32
        // dump exists
        let floor = fp32_golden.as_ref().and_then(|f| {
            if !f.has(name) {
                return None;
            }
            let (_, b32) = align(name, &golden, &f.f32s(name).ok()?, &dims);
            (b32.len() == want.len()).then(|| spread(&want, &b32))
        });
        ok &= compare_terms(name, &got, &want, drift, flip, inj, floor);
        checked += 1;
    }

    for (name, got) in &caps_i {
        if !g.has(name) {
            skipped.push(name.clone());
            continue;
        }
        let want = g.ints(name).unwrap();
        checked += 1;

        if name.starts_with("qsa.") && name.ends_with("topk_indices") {
            let width = want.len() / t;
            let rows = t;
            let row_diffs = |a: &[i64], b: &[i64]| -> usize {
                (0..rows)
                    .filter(|&r| a[r * width..(r + 1) * width] != b[r * width..(r + 1) * width])
                    .count()
            };
            let n_entry = got.iter().zip(&want).filter(|(a, b)| a != b).count();

            // The selection's index space is token positions, so row `r` can
            // attend at most `0..=r`.  When the budget is large enough that
            // every row's selection covers all of those, the selection cannot
            // change the output at all -- sparse attention degenerates to full
            // causal attention -- so any difference from the goldens is
            // immaterial.  This is checkable without an fp32 dump.
            let covers_all = (0..rows).all(|r| {
                let row = &got[r * width..(r + 1) * width];
                (0..=r).all(|i| row.contains(&(i as i64)))
            });
            if covers_all {
                println!(
                    "{:<40} ok (immaterial) ({} of {} entries differ, but every row's selection \
                     covers all {rows} causal positions, so any selection attends the same keys)",
                    name, n_entry, want.len()
                );
                continue;
            }

            // Otherwise the selection matters, and the indexer's top-k is over
            // scores that are often within a few thousandths of each other, so a
            // bf16 run and an fp32 run of the *same* model legitimately select
            // different groups.  With an fp32 dump available, the bar is the
            // reference's own sensitivity: the engine may not flip more rows
            // against fp32 than upstream's own bf16 run does.
            let Some(fp32) = fp32_dir.as_ref().and_then(|d| Golden::open(&d.join("forward_seq48.safetensors")).ok()) else {
                let same = got == &want;
                println!(
                    "{:<40} {} ({} of {} entries differ; no fp32 dump to judge bf16 sensitivity)",
                    name,
                    if same { "ok" } else { "FAIL" },
                    n_entry,
                    want.len()
                );
                ok &= same;
                continue;
            };
            let want32 = fp32.ints(name).unwrap();
            let engine_vs_fp32 = row_diffs(got, &want32);
            let oracle_bf16_vs_fp32 = row_diffs(&want, &want32);
            // a floor of one row keeps a model with no ties from failing on a
            // single flip
            let budget = oracle_bf16_vs_fp32.max(1);
            let pass = engine_vs_fp32 <= budget;
            println!(
                "{:<40} {} (engine differs from fp32 in {} of {} rows; upstream's own bf16 \
                 differs in {}; vs bf16 goldens {} of {} entries)",
                name,
                if pass { "ok (within bf16 sensitivity)" } else { "FAIL" },
                engine_vs_fp32,
                rows,
                oracle_bf16_vs_fp32,
                n_entry,
                want.len()
            );
            ok &= pass;
            continue;
        }

        if name.starts_with("router.") && name.ends_with("topk_indices") {
            // Two separate questions, because they fail for different reasons.
            //
            // 1. Is the engine's selection optimal for its *own* logits?  If an
            //    unpicked expert beats a picked one, the router kernel is wrong.
            // 2. Is a pick upstream did not make within the engine's own logit
            //    error of upstream's boundary?  The real checkpoint's 8th/9th
            //    logit gap is about one bf16 ulp, so the boundary sits below
            //    what bf16 can resolve and a selection difference there is not
            //    a disagreement -- but only up to the error actually measured.
            let layer = name.split('.').nth(1).unwrap();
            let lg_name = format!("router.{layer}.logits");
            let (Some(mine_lg), Some(gold_lg)) = (caps.iter().find(|(n, _)| *n == lg_name), g.f32s(&lg_name).ok())
            else {
                println!("{:<40} FAIL (no router logits to judge the tie-break)", name);
                ok = false;
                continue;
            };
            let e = gold_lg.len() / t;
            let k = want.len() / t;
            // the engine's own logit error on this layer, and one bf16 ulp of it
            let tol = mine_lg
                .1
                .iter()
                .zip(&gold_lg)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            let ulp = gold_lg.iter().fold(0f32, |m, x| m.max(x.abs())) * 2f32.powi(-8);
            let mut n_diff = 0usize;
            let mut n_tok_diff = 0usize;
            let mut worst_deficit = 0f32;
            let mut worst_own = f32::NEG_INFINITY;
            let mut bad = false;
            for tok in 0..t {
                let my_row = &mine_lg.1[tok * e..(tok + 1) * e];
                let g_row = &gold_lg[tok * e..(tok + 1) * e];
                let my_idx = &got[tok * k..(tok + 1) * k];
                let g_idx = &want[tok * k..(tok + 1) * k];
                let d = my_idx.iter().zip(g_idx).filter(|(a, b)| a != b).count();
                if d > 0 {
                    n_diff += d;
                    n_tok_diff += 1;
                }
                // every expert we picked that the goldens did not must be within
                // our own logit error of the goldens' weakest pick
                let weak = g_idx
                    .iter()
                    .map(|&i| g_row[i as usize])
                    .fold(f32::INFINITY, f32::min);
                for &i in my_idx {
                    if !g_idx.contains(&i) {
                        let deficit = weak - g_row[i as usize];
                        worst_deficit = worst_deficit.max(deficit);
                        if deficit > tol {
                            bad = true;
                        }
                    }
                }
                // and the picks must be optimal for our own logits
                let own_weak = my_idx
                    .iter()
                    .map(|&i| my_row[i as usize])
                    .fold(f32::INFINITY, f32::min);
                let best_unpicked = (0..e)
                    .filter(|j| !my_idx.contains(&(*j as i64)))
                    .map(|j| my_row[j])
                    .fold(f32::NEG_INFINITY, f32::max);
                worst_own = worst_own.max(best_unpicked - own_weak);
            }
            if worst_own > ulp {
                bad = true;
            }
            println!(
                "{:<40} {} ({} of {} entries differ over {} tokens; worst deficit {:.3e} vs logit \
                 error {:.3e}; optimal for own logits: {:.3e} <= ulp {:.3e})",
                name,
                if bad { "FAIL" } else { "ok (within logit error)" },
                n_diff,
                want.len(),
                n_tok_diff,
                worst_deficit,
                tol,
                worst_own,
                ulp
            );
            ok &= !bad;
            continue;
        }

        let same = got == &want;
        let n_diff = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        println!(
            "{:<40} {} ({} of {} entries differ)",
            name,
            if same { "ok" } else { "FAIL" },
            n_diff,
            want.len()
        );
        ok &= same;
    }

    // logits come back from forward(); `TENYAK_CHECK=max-layers` stops early and
    // returns none, in which case only the per-stage captures are compared.
    if logits.is_empty() {
        println!("\n{checked} checks (early stop, logits not compared)");
        if !ok {
            std::process::exit(1);
        }
        return;
    }
    let want_logits = g.f32s("logits").unwrap();
    let logit_scale = want_logits.iter().fold(0f32, |m, w| m.max(w.abs()));
    let logit_drift = if n_layers <= 8 {
        0.02 * logit_scale
    } else {
        0.02 * (1.0 + n_layers as f32).sqrt() * logit_scale
    };
    let logit_floor = fp32_golden
        .as_ref()
        .and_then(|f| f.f32s("logits").ok())
        .map(|b| spread(&want_logits, &b));
    let (logit_flip, logit_inj) = if logits_inj.len() == want_logits.len() {
        (
            Some(spread(&logits, &logits_inj)),
            Some(spread(&logits_inj, &want_logits)),
        )
    } else {
        (None, None)
    };
    ok &= compare_terms(
        "logits",
        &logits,
        &want_logits,
        logit_drift,
        logit_flip,
        logit_inj,
        logit_floor,
    );
    checked += 1;

    // Greedy next token: the argmax of the last position's logits.  These are
    // already in `logits` (the engine was built with `logits_rows = t`), so this
    // needs no second forward — which also means it works with an injected
    // indexer selection, whose recording only matches a T-token call.
    let last = &logits[(t - 1) * v..t * v];
    let next = last
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap();
    let want_row = &want_logits[(t - 1) * v..t * v];
    let mut best = (0usize, f32::NEG_INFINITY);
    for (i, x) in want_row.iter().enumerate() {
        if *x > best.1 {
            best = (i, *x);
        }
    }
    // The top-1/top-2 margin matters: a flip inside the reference's own
    // bf16-vs-fp32 spread is a coin flip, not a disagreement.
    let mut sorted: Vec<f32> = want_row.to_vec();
    sorted.sort_by(|a, b| b.partial_cmp(a).unwrap());
    let margin = sorted[0] - sorted[1];
    let same = next == best.0;
    println!(
        "{:<40} {} (engine {} vs oracle {}, top-1/top-2 margin {:.4})",
        "greedy next token",
        if same { "ok" } else if margin < 0.01 { "ok (inside the tie margin)" } else { "FAIL" },
        next,
        best.0,
        margin
    );
    ok &= same || margin < 0.01;

    if !skipped.is_empty() {
        println!("\nnot in the goldens (skipped): {}", skipped.join(", "));
    }
    println!("\n{checked} checks, {}", if ok { "all passed" } else { "SOME FAILED" });
    if !ok {
        std::process::exit(1);
    }
}
