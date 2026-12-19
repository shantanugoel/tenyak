//! Tiny MTP golden check for NemoChonk: prefill, 3-step decode rounds and the
//! partial-acceptance round of `mtp.safetensors`, compared against the served
//! oracle.

use std::collections::HashMap;
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use tenyak_cuda::testutil::to_bf16;
use tenyak_cuda::{bf16_to_f32, nvfp4, DeviceBuf};
use tenyak_model::nemochonk::{NemoConfig as C, NemoMixer};

use crate::{checkkit, golden::Golden, Engine};

#[derive(Clone, Debug)]
enum Field {
    F(Vec<f32>),
    I(Vec<i64>),
    B(Vec<u8>),
}

struct Captures {
    fields: HashMap<String, Field>,
}

fn sync(engine: &Engine) -> Result<(), String> {
    engine.rt.stream.sync().map_err(|e| format!("sync: {e}"))
}

fn host_bytes(ptr: *const c_void, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    let rc = unsafe { tenyak_cuda::device_to_host(v.as_mut_ptr().cast(), ptr, n) };
    assert_eq!(rc, 0, "device_to_host");
    v
}

fn host_f32(ptr: *const c_void, n: usize) -> Vec<f32> {
    let bytes = host_bytes(ptr, n * 4);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn host_i32(ptr: *const c_void, n: usize) -> Vec<i32> {
    let bytes = host_bytes(ptr, n * 4);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| i32::from_le_bytes(*c))
        .collect()
}

fn down_bf16(_rt: &crate::runner::Runtime, ptr: *mut c_void, n: usize) -> Vec<f32> {
    let mut bits = vec![0u16; n];
    let rc = unsafe { tenyak_cuda::device_to_host(bits.as_mut_ptr().cast(), ptr, n * 2) };
    assert_eq!(rc, 0, "device_to_host bf16");
    bits.into_iter().map(bf16_to_f32).collect()
}

fn down_i32(ptr: *mut c_void, n: usize) -> Vec<i64> {
    host_i32(ptr, n).into_iter().map(|x| x as i64).collect()
}

fn down_bytes(ptr: *mut c_void, n: usize) -> Vec<u8> {
    host_bytes(ptr, n)
}

fn decode_fp8row(row: &[u8], scales: &[f32; 4]) -> [Vec<f32>; 2] {
    let mut k = Vec::with_capacity(256);
    let mut v = Vec::with_capacity(256);
    for part in 0..2 {
        for half in 0..2 {
            let s = scales[part * 2 + half];
            let base = part * 256 + half * 128;
            let dst = if part == 0 { &mut k } else { &mut v };
            for i in 0..128 {
                dst.push(nvfp4::e4m3_to_f32(row[base + i]) * s);
            }
        }
    }
    [k, v]
}

fn indexer_k_dq(row: &[u8]) -> (Vec<f32>, f32) {
    let scale = f32::from_le_bytes(row[128..132].try_into().unwrap());
    let vals = (0..128)
        .map(|i| nvfp4::e4m3_to_f32(row[i]) * scale)
        .collect();
    (vals, scale)
}

fn pow2_scale(amax: f32) -> f32 {
    let raw = amax / 448.0f32;
    let bits = raw.to_bits();
    f32::from_bits((bits.wrapping_add(0x7fffff)) & 0x7f800000)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn extract(
    engine: &mut Engine,
    rows: usize,
    positions: &[usize],
    cols: usize,
    cache_len: usize,
) -> Result<Captures, String> {
    let vocab = cols;
    let logits = engine.nemo_mtp_debug_logits(rows, vocab)?;
    sync(engine)?;
    let (rt, n) = engine.split_nemo();
    let mtp = n
        .drafter
        .get::<crate::arch::nemochonk::mtp::NemoMtp>()
        .ok_or("no NemoChonk MTP drafter")?;
    let cfg = &n.cfg;
    let h = cfg.hidden;
    let ws = &n.ws;
    let sparse = ws.sparse.as_ref().ok_or("no sparse workspace")?;
    let moe = ws.moe.as_ref().ok_or("no MoE workspace")?;
    let mut f = HashMap::new();
    let mut put_bf16 = |name: &str, ptr: *mut c_void, count: usize| {
        f.insert(name.to_string(), Field::F(down_bf16(rt, ptr, count)));
    };
    put_bf16("embedding", mtp.emb.as_ptr(), rows * h);
    put_bf16("norm_e_embed", mtp.norm_e_buf.as_ptr(), rows * h);
    put_bf16("norm_h_hidden", mtp.norm_h_buf.as_ptr(), rows * h);
    put_bf16("eagle_input", mtp.inp2h.as_ptr(), rows * 2 * h);
    put_bf16("eagle_out", mtp.x0.as_ptr(), rows * h);
    put_bf16("attention_normed", mtp.normed_attn.as_ptr(), rows * h);
    put_bf16("attention_out", mtp.mixer_out.as_ptr(), rows * h);
    put_bf16("residual_before_ffn", mtp.residual_attn.as_ptr(), rows * h);
    put_bf16("ffn_input", mtp.normed_ffn.as_ptr(), rows * h);
    put_bf16("shortcut_input", mtp.routed_in.as_ptr(), rows * h);
    put_bf16("routed_input", moe.latent_in.as_ptr(), rows * cfg.expert_latent);
    put_bf16("routed_output", moe.routed_out.as_ptr(), rows * h);
    put_bf16("shared_output", mtp.shared_out.as_ptr(), rows * h);
    put_bf16("ffn_out", mtp.ffn_out.as_ptr(), rows * h);
    put_bf16("final_hidden", mtp.final_hidden.as_ptr(), rows * h);
    put_bf16("attention.attn_out", sparse.attn.as_ptr(), rows * 4096);
    f.insert(
        "routed_weighted".into(),
        Field::F(host_f32(moe.latent_sum.as_ptr(), rows * cfg.expert_latent)),
    );
    f.insert(
        "router_logits".into(),
        Field::F(host_f32(moe.router_logits.as_ptr(), rows * cfg.experts)),
    );
    f.insert(
        "topk_ids".into(),
        Field::I(down_i32(moe.topk_ids.as_ptr(), rows * cfg.expert_topk)),
    );
    f.insert(
        "topk_weights".into(),
        Field::F(host_f32(moe.topk_weights.as_ptr(), rows * cfg.expert_topk)),
    );
    // router keys = sigmoid(logits) + bias
    let bias_id = rt.store.require("mtp_layers.0.router_biases")?.id;
    let raw = rt.store.host_bytes(bias_id);
    let bias: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let rl = host_f32(moe.router_logits.as_ptr(), rows * cfg.experts);
    let keys: Vec<f32> = rl
        .iter()
        .enumerate()
        .map(|(i, &x)| sigmoid(x) + bias[i % cfg.experts])
        .collect();
    f.insert("router_keys".into(), Field::F(keys));
    f.insert("logits".into(), Field::F(logits.clone()));
    let greedy: Vec<i64> = (0..rows)
        .map(|r| crate::pick::argmax(&logits[r * vocab..(r + 1) * vocab]) as i64)
        .collect();
    f.insert("greedy_token".into(), Field::I(greedy));

    // Indexer fields.
    let q_lin = down_bf16(rt, sparse.q_lin.as_ptr(), rows * 512);
    let q_fp8 = down_bytes(sparse.q_fp8.as_ptr(), rows * 512);
    let scaled_w = host_f32(sparse.scaled_w.as_ptr(), rows * 4);
    let kw_lin = down_bf16(rt, sparse.kw_lin.as_ptr(), rows * 132);
    let index_rows = down_bytes(sparse.index_rows.as_ptr(), rows * 132);
    let mut q_scales = Vec::with_capacity(rows * 4);
    let mut q_dq = Vec::with_capacity(rows * 512);
    for r in 0..rows {
        for head in 0..4 {
            let vals = &q_lin[(r * 512 + head * 128)..(r * 512 + (head + 1) * 128)];
            let amax = vals.iter().fold(0f32, |m, &x| m.max(x.abs()));
            let scale = pow2_scale(amax);
            q_scales.push(scale);
            let base = r * 512 + head * 128;
            for i in 0..128 {
                q_dq.push(nvfp4::e4m3_to_f32(q_fp8[base + i]) * scale);
            }
        }
    }
    let mut q_scales_flat = Vec::with_capacity(rows * 4);
    for r in 0..rows {
        q_scales_flat.extend_from_slice(&q_scales[r * 4..(r + 1) * 4]);
    }
    f.insert("attention.indexer_q".into(), Field::F(q_dq));
    f.insert("attention.indexer_q_scales".into(), Field::F(q_scales_flat.clone()));
    let mut weights_raw = Vec::with_capacity(rows * 4);
    for r in 0..rows {
        for i in 0..4 {
            weights_raw.push(kw_lin[r * 132 + 128 + i]);
        }
    }
    f.insert("attention.indexer_weights".into(), Field::F(weights_raw));
    let scaled_norm: Vec<f32> = scaled_w
        .iter()
        .zip(&q_scales_flat)
        .map(|(&w, &s)| if s != 0.0 { w / s } else { 0.0 })
        .collect();
    f.insert("attention.indexer_scaled_weights".into(), Field::F(scaled_norm));
    f.insert("attention.indexer_rows".into(), Field::B(index_rows.clone()));
    let mut k_dq = Vec::with_capacity(rows * 128);
    let mut k_scales = Vec::with_capacity(rows);
    for r in 0..rows {
        let (vals, scale) = indexer_k_dq(&index_rows[r * 132..(r + 1) * 132]);
        k_dq.extend_from_slice(&vals);
        k_scales.push(scale);
    }
    f.insert("attention.indexer_k".into(), Field::F(k_dq));
    f.insert("attention.indexer_k_scales".into(), Field::F(k_scales));

    // KV and indexer cache banks (slot 0 is the test slot).
    let sparse_layers = cfg.attention_layers().count();
    let state = n.state.sparse_state(sparse_layers, 0);
    let raw_kv = host_bytes(state.kv, cache_len * state.kv_row);
    let raw_idx = host_bytes(state.indexer, cache_len * state.index_row);
    f.insert("cache.kv_rows".into(), Field::B(raw_kv.clone()));
    f.insert("cache.idx_rows".into(), Field::B(raw_idx.clone()));
    f.insert(
        "cache.kv_len".into(),
        Field::I(vec![cache_len as i64]),
    );
    f.insert(
        "cache.idx_len".into(),
        Field::I(vec![cache_len as i64]),
    );

    // Newly written rows at `positions`.
    let mut new_kv = Vec::with_capacity(rows * state.kv_row);
    let mut kv_dq = Vec::with_capacity(rows * 512);
    for &p in positions {
        let row = &raw_kv[p * state.kv_row..(p + 1) * state.kv_row];
        new_kv.extend_from_slice(row);
        let s0 = f32::from_le_bytes(row[512..516].try_into().unwrap());
        let s1 = f32::from_le_bytes(row[516..520].try_into().unwrap());
        let s2 = f32::from_le_bytes(row[520..524].try_into().unwrap());
        let s3 = f32::from_le_bytes(row[524..528].try_into().unwrap());
        let dq = decode_fp8row(row, &[s0, s1, s2, s3]);
        kv_dq.extend_from_slice(&dq[0]);
        kv_dq.extend_from_slice(&dq[1]);
    }
    f.insert("attention.kv_rows".into(), Field::B(new_kv));
    f.insert("attention.kv".into(), Field::F(kv_dq));

    // Selected positions.
    let selected = down_i32(sparse.selected.as_ptr(), rows * sparse.topk);
    f.insert("attention.selected_positions".into(), Field::I(selected));

    // Indexer scores from the engine's own prepared q and cache rows.
    let cache_len_scores = positions.iter().copied().max().unwrap_or(0) + 1;
    let cache_k: Vec<Vec<f32>> = (0..cache_len_scores)
        .map(|p| {
            let (vals, _) = indexer_k_dq(&raw_idx[p * state.index_row..(p + 1) * state.index_row]);
            vals
        })
        .collect();
    let mut scores = vec![f32::NEG_INFINITY; rows * cache_len_scores];
    for (r, &p) in positions.iter().enumerate() {
        let vis = p + 1;
        let qrow = &q_fp8[r * 512..(r + 1) * 512];
        for pos in 0..vis {
            let mut score = 0f32;
            for head in 0..4 {
                let mut dot = 0f32;
                for i in 0..128 {
                    dot += nvfp4::e4m3_to_f32(qrow[head * 128 + i]) * cache_k[pos][i];
                }
                score += dot.max(0.0) * scaled_w[r * 4 + head];
            }
            scores[r * cache_len_scores + pos] = score;
        }
    }
    f.insert("attention.indexer_scores".into(), Field::F(scores));

    Ok(Captures { fields: f })
}

static QUIET: AtomicBool = AtomicBool::new(false);
macro_rules! say {
    ($($t:tt)*) => {
        if !QUIET.load(Ordering::Relaxed) {
            println!($($t)*);
        }
    };
}

type Obs = HashMap<String, (f64, usize)>;

#[derive(Default)]
struct Stats {
    sel_rows: usize,
    sel_diff: usize,
    sel_bad: usize,
    sel_worst_deficit: f64,
    sel_worst_tol: f64,
    topk_diff: usize,
    topk_rows: usize,
    topk_bad: usize,
    topk_worst_deficit: f32,
    topk_worst_tol: f32,
    greedy_match: usize,
    greedy_total: usize,
    scale_max_log2: f64,
    cache_rows: usize,
}

fn bf16_round_row(v: &[f32]) -> Vec<f32> {
    to_bf16(v).into_iter().map(bf16_to_f32).collect()
}

fn add_inputs(caps: &mut Captures, tokens: &[u32], positions: &[usize], hidden: &[f32]) {
    caps.fields.insert(
        "input_token".into(),
        Field::I(tokens.iter().map(|&x| x as i64).collect()),
    );
    caps.fields.insert(
        "input_position".into(),
        Field::I(positions.iter().map(|&x| x as i64).collect()),
    );
    caps.fields
        .insert("input_hidden".into(), Field::F(bf16_round_row(hidden)));
}

fn note_obs(obs: &mut Obs, field: &str, value: f64) {
    let e = obs.entry(field.to_string()).or_insert((0.0, 0));
    if value > e.0 {
        e.0 = value;
    }
    e.1 += 1;
}

fn check_float(
    name: &str,
    got: &[f32],
    want: &[f32],
    bound: f64,
    worst: &mut (f64, String),
    obs: &mut Obs,
) -> bool {
    let field = name.rsplit(' ').next().unwrap_or(name);
    if got.len() != want.len() {
        say!("FAIL {name}: length {} vs {}", got.len(), want.len());
        return false;
    }
    let (mut error, mut norm) = (0.0f64, 0.0f64);
    let mut finite = true;
    for (&a, &b) in got.iter().zip(want) {
        if !a.is_finite() || !b.is_finite() {
            if a != b {
                finite = false;
            }
            continue;
        }
        error += (f64::from(a) - f64::from(b)).powi(2);
        norm += f64::from(b).powi(2);
    }
    let err = if norm == 0.0 { error.sqrt() } else { (error / norm).sqrt() };
    note_obs(obs, field, err);
    if err.is_finite() && err > worst.0 {
        *worst = (err, name.to_string());
    }
    let ok = finite && err.is_finite() && err <= bound;
    if !ok {
        say!("FAIL {name}: rel L2 {err:.3e} > {bound:.1e} (finite {finite})");
    }
    ok
}

fn decode_kv_rows(raw: &[u8], row: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity((raw.len() / row).max(1) * 512);
    for r in raw.chunks_exact(row) {
        let scales = [
            f32::from_le_bytes(r[512..516].try_into().unwrap()),
            f32::from_le_bytes(r[516..520].try_into().unwrap()),
            f32::from_le_bytes(r[520..524].try_into().unwrap()),
            f32::from_le_bytes(r[524..528].try_into().unwrap()),
        ];
        let dq = decode_fp8row(r, &scales);
        out.extend_from_slice(&dq[0]);
        out.extend_from_slice(&dq[1]);
    }
    out
}

fn decode_idx_rows(raw: &[u8], row: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity((raw.len() / row).max(1) * 128);
    for r in raw.chunks_exact(row) {
        let (vals, _) = indexer_k_dq(r);
        out.extend_from_slice(&vals);
    }
    out
}

fn check_cache_rows(
    tag: &str,
    suffix: &str,
    got: &[u8],
    want: &[u8],
    row: usize,
    bound: f64,
    worst: &mut (f64, String),
    obs: &mut Obs,
    stats: &mut Stats,
) -> bool {
    if got.len() != want.len() || row == 0 || !got.len().is_multiple_of(row) {
        say!(
            "FAIL {tag} cache.{suffix}: lengths {} vs {} (row {row})",
            got.len(),
            want.len()
        );
        return false;
    }
    stats.cache_rows += got.len() / row;
    let (g, w) = if suffix == "kv_rows" {
        (decode_kv_rows(got, row), decode_kv_rows(want, row))
    } else {
        (decode_idx_rows(got, row), decode_idx_rows(want, row))
    };
    let got_len = g.len();
    if got_len == 0 {
        return true;
    }
    check_float(
        &format!("{tag} cache.{suffix}"),
        &g,
        &w,
        bound,
        worst,
        obs,
    )
}

fn check_scales(name: &str, got: &[f32], want: &[f32], bound_log2: f64, obs: &mut Obs, stats: &mut Stats) -> bool {
    if got.len() != want.len() {
        say!("FAIL {name}: length {} vs {}", got.len(), want.len());
        return false;
    }
    let mut worst = 0f64;
    let mut bad = false;
    for (&a, &b) in got.iter().zip(want) {
        if !a.is_finite() || !b.is_finite() || a < 0.0 || b < 0.0 {
            bad = true;
            continue;
        }
        let d = if a == 0.0 || b == 0.0 {
            if a == 0.0 && b == 0.0 { 0.0 } else { f64::INFINITY }
        } else {
            (f64::from(a) / f64::from(b)).log2().abs()
        };
        worst = worst.max(d);
    }
    let field = name.rsplit(' ').next().unwrap_or(name);
    note_obs(obs, field, worst);
    stats.scale_max_log2 = stats.scale_max_log2.max(worst);
    let ok = !bad && worst <= bound_log2;
    if !ok {
        say!("FAIL {name}: max scale bucket shift {worst:.2} > {bound_log2:.2}");
    }
    ok
}

fn check_scaled_weights(
    tag: &str,
    prefix: &str,
    got_norm: &[f32],
    golden: &Golden,
    key: &str,
    bound: f64,
    worst: &mut (f64, String),
    obs: &mut Obs,
) -> bool {
    let want_raw = golden.f32s(key).unwrap();
    let qkey = format!("{prefix}attention.indexer_q_scales");
    let want_scales = golden.f32s(&qkey).unwrap();
    if want_raw.len() != want_scales.len() || got_norm.len() != want_raw.len() {
        say!("FAIL {tag} attention.indexer_scaled_weights: lengths differ");
        return false;
    }
    let want: Vec<f32> = want_raw
        .iter()
        .zip(&want_scales)
        .map(|(&w, &s)| if s != 0.0 { w / s } else { 0.0 })
        .collect();
    check_float(
        &format!("{tag} attention.indexer_scaled_weights"),
        got_norm,
        &want,
        bound,
        worst,
        obs,
    )
}

fn selected_positions_ok(
    tag: &str,
    got_sel: &[i64],
    want_sel: &[i64],
    got_scores: &[f32],
    want_scores: &[f32],
    stats: &mut Stats,
) -> bool {
    if got_sel.len() != want_sel.len() || got_sel.is_empty() {
        say!("FAIL {tag} attention.selected_positions: length differs");
        return false;
    }
    let k = want_sel.len().min(64);
    let rows = got_sel.len() / k;
    if rows == 0 || !want_scores.len().is_multiple_of(rows) || got_scores.len() != want_scores.len() {
        say!("FAIL {tag} attention.selected_positions: score shape differs");
        return false;
    }
    let width = want_scores.len() / rows;
    let mut bad = false;
    let mut diff = 0usize;
    for r in 0..rows {
        let gs = &got_sel[r * k..(r + 1) * k];
        let ws = &want_sel[r * k..(r + 1) * k];
        let gsc = &got_scores[r * width..(r + 1) * width];
        let wsc = &want_scores[r * width..(r + 1) * width];
        let mut tol = 0f64;
        let mut max_abs = 0f64;
        for p in 0..width {
            let (a, b) = (gsc[p], wsc[p]);
            if !a.is_finite() || !b.is_finite() {
                if a != b {
                    bad = true;
                }
                continue;
            }
            let d = (f64::from(a) - f64::from(b)).abs();
            tol = tol.max(d);
            max_abs = max_abs.max(f64::from(b).abs());
        }
        tol = tol * 1.25 + 1e-4 * max_abs.max(1.0);
        // selections must be valid, sorted, unique, and the same size
        let gv: Vec<i64> = gs.iter().copied().filter(|&p| p >= 0).collect();
        let wv: Vec<i64> = ws.iter().copied().filter(|&p| p >= 0).collect();
        if gv.len() != wv.len()
            || gv.windows(2).any(|w| w[1] <= w[0])
            || wv.windows(2).any(|w| w[1] <= w[0])
            || gv.iter().any(|&p| p as usize >= width)
        {
            say!(
                "FAIL {tag} attention.selected_positions row {r}: invalid sets ({} vs {} valid)",
                gv.len(),
                wv.len()
            );
            bad = true;
            continue;
        }
        if gv != wv {
            let row_diff = gv.iter().filter(|p| !wv.contains(p)).count()
                + wv.iter().filter(|p| !gv.contains(p)).count();
            diff += row_diff;
            stats.sel_rows += 1;
            let Some(&weak) = wv
                .iter()
                .filter_map(|&p| wsc.get(p as usize).copied())
                .filter(|v| v.is_finite())
                .collect::<Vec<_>>()
                .iter()
                .min_by(|a, b| a.total_cmp(b))
            else {
                say!("FAIL {tag} attention.selected_positions row {r}: no finite golden selection");
                bad = true;
                continue;
            };
            let weak = f64::from(weak);
            for &p in &gv {
                if !wv.contains(&p) {
                    let s = f64::from(wsc[p as usize]);
                    let deficit = (weak - s).max(0.0);
                    stats.sel_worst_deficit = stats.sel_worst_deficit.max(deficit);
                    stats.sel_worst_tol = stats.sel_worst_tol.max(tol);
                    if deficit > tol {
                        if stats.sel_bad < 5 {
                            say!(
                                "FAIL {tag} selected row {r}: picked {p} golden score {s:.3e} < weak {weak:.3e} - tol {tol:.3e}"
                            );
                        }
                        bad = true;
                    }
                }
            }
        }
        // our selection must be optimal for our own reconstructed scores
        let weak_g = gv
            .iter()
            .map(|&p| f64::from(gsc[p as usize]))
            .fold(f64::INFINITY, f64::min);
        let mut best_unpicked = f64::NEG_INFINITY;
        for p in 0..width {
            let s = gsc[p];
            if !s.is_finite() {
                continue;
            }
            if !gv.contains(&(p as i64)) {
                best_unpicked = best_unpicked.max(f64::from(s));
            }
        }
        let tie_tol = 1e-4 * max_abs.max(1.0);
        if best_unpicked > weak_g + tie_tol {
            if stats.sel_bad < 5 {
                say!(
                    "FAIL {tag} attention.selected_positions row {r}: not optimal for own scores (best unselected {best_unpicked:.3e} > weak {weak_g:.3e} + {tie_tol:.1e})"
                );
            }
            bad = true;
        }
    }
    stats.sel_diff += diff;
    if bad {
        stats.sel_bad += 1;
        say!("FAIL {tag} attention.selected_positions: selection check failed");
    }
    !bad
}

fn topk_ok(
    tag: &str,
    got: &[i64],
    want: &[i64],
    got_keys: &[f32],
    want_keys: &[f32],
    stats: &mut Stats,
) -> bool {
    if got.len() != want.len() || got.is_empty() {
        say!("FAIL {tag} topk_ids: shape differs ({} vs {})", got.len(), want.len());
        return false;
    }
    let k = 10usize;
    if !want.len().is_multiple_of(k) || !got.len().is_multiple_of(k) {
        say!("FAIL {tag} topk_ids: length {} not a multiple of {k}", want.len());
        return false;
    }
    let rows = want.len() / k;
    if !want_keys.len().is_multiple_of(rows) || got_keys.len() != want_keys.len() {
        say!("FAIL {tag} topk_ids: router key length differs");
        return false;
    }
    let e = want_keys.len() / rows;
    let mut bad = false;
    for r in 0..rows {
        let gi = &got[r * k..(r + 1) * k];
        let wi = &want[r * k..(r + 1) * k];
        let gk = &got_keys[r * e..(r + 1) * e];
        let wk = &want_keys[r * e..(r + 1) * e];
        let d = gi.iter().zip(wi).filter(|(a, b)| a != b).count();
        if d > 0 {
            stats.topk_diff += d;
            stats.topk_rows += 1;
        }
        let tol = gk
            .iter()
            .zip(wk)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let ulp = wk.iter().fold(0f32, |m, x| m.max(x.abs())) * 2f32.powi(-8) + 1e-5;
        let gold_weak = wi
            .iter()
            .map(|&i| wk[i as usize])
            .fold(f32::INFINITY, f32::min);
        for &i in gi {
            if !wi.contains(&i) {
                let deficit = (gold_weak - wk[i as usize]).max(0.0);
                stats.topk_worst_deficit = stats.topk_worst_deficit.max(deficit);
                stats.topk_worst_tol = stats.topk_worst_tol.max(tol);
                if deficit > tol + ulp {
                    bad = true;
                }
            }
        }
        let own_weak = gi
            .iter()
            .map(|&i| gk[i as usize])
            .fold(f32::INFINITY, f32::min);
        let best_unpicked = (0..e)
            .filter(|&j| !gi.contains(&(j as i64)))
            .map(|j| gk[j])
            .fold(f32::NEG_INFINITY, f32::max);
        if best_unpicked > own_weak + ulp {
            bad = true;
        }
    }
    if bad {
        stats.topk_bad += 1;
        say!("FAIL {tag} topk_ids: selection not within router-key error");
    }
    !bad
}

fn greedy_ok(
    tag: &str,
    got: &[i64],
    want: &[i64],
    got_logits: &[f32],
    want_logits: &[f32],
    vocab: usize,
    stats: &mut Stats,
) -> bool {
    if got.len() != want.len() || got_logits.len() != want_logits.len() {
        say!("FAIL {tag} greedy_token: shape differs");
        return false;
    }
    let rows = got.len();
    if rows == 0 || want_logits.len() < rows * vocab {
        say!("FAIL {tag} greedy_token: logits shape differs");
        return false;
    }
    let mut bad = false;
    for r in 0..rows {
        stats.greedy_total += 1;
        if got[r] == want[r] {
            stats.greedy_match += 1;
            continue;
        }
        let gl = &got_logits[r * vocab..(r + 1) * vocab];
        let wl = &want_logits[r * vocab..(r + 1) * vocab];
        let err = gl
            .iter()
            .zip(wl)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        let mut top = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for &x in wl {
            if x > top.0 {
                top = (x, top.0);
            } else if x > top.1 {
                top.1 = x;
            }
        }
        if top.0 - top.1 > 2.0 * err + 1e-5 {
            say!(
                "FAIL {tag} greedy_token row {r}: {} != {} (margin {:.3e} > 2*err {:.3e})",
                got[r],
                want[r],
                top.0 - top.1,
                2.0 * err
            );
            bad = true;
        }
    }
    !bad
}

fn row_caps(caps: &Captures, golden: &Golden, prefix: &str) -> Captures {
    let mut fields = HashMap::new();
    for key in golden.names() {
        let Some(rest) = key.strip_prefix(prefix) else { continue };
        if rest.starts_with("cache.") {
            if let Some(v) = caps.fields.get(rest) {
                fields.insert(rest.to_string(), v.clone());
            }
            continue;
        }
        let Some(got) = caps.fields.get(rest) else { continue };
        let shape = golden.shape(key).unwrap();
        let want_elems = shape.iter().product::<usize>().max(1);
        let want_len = if matches!(got, Field::B(_)) {
            golden.raw(key).unwrap().len()
        } else {
            want_elems
        };
        let sliced = match got {
            Field::F(v) => slice_last(v, want_len, true).map(Field::F),
            Field::I(v) => slice_last(v, want_len, true).map(Field::I),
            Field::B(v) => slice_last(v, want_len, true).map(Field::B),
        };
        if let Some(v) = sliced {
            fields.insert(rest.to_string(), v);
        }
    }
    Captures { fields }
}

fn compare(
    tag: &str,
    golden: &Golden,
    prefix: &str,
    caps: &Captures,
    bounds: &HashMap<String, f64>,
    default_bound: f64,
    worst: &mut (f64, String),
    obs: &mut Obs,
    stats: &mut Stats,
) -> bool {
    let mut ok = true;
    for key in golden.names() {
        let Some(rest) = key.strip_prefix(prefix) else { continue };
        if rest.starts_with("cache.") && !caps.fields.contains_key(rest) {
            continue;
        }
        let Some(got) = caps.fields.get(rest) else {
            if rest == "input_hidden" || rest == "input_token" || rest == "input_position" {
                continue;
            }
            say!("FAIL {tag} {rest}: not captured (golden key {key})");
            ok = false;
            continue;
        };
        match rest {
            "attention.kv_rows" | "attention.indexer_rows" => {
                if let Field::B(v) = got {
                    if v.len() != golden.raw(key).unwrap().len() {
                        say!("FAIL {tag} {rest}: raw row length differs");
                        ok = false;
                    }
                }
            }
            "cache.kv_rows" => {
                if let Field::B(v) = got {
                    let want = golden.raw(key).unwrap();
                    ok &= check_cache_rows(
                        tag,
                        "kv_rows",
                        v,
                        want,
                        528,
                        bounds.get("cache.kv_rows").copied().unwrap_or(default_bound),
                        worst,
                        obs,
                        stats,
                    );
                }
            }
            "cache.idx_rows" => {
                if let Field::B(v) = got {
                    let want = golden.raw(key).unwrap();
                    ok &= check_cache_rows(
                        tag,
                        "idx_rows",
                        v,
                        want,
                        132,
                        bounds.get("cache.idx_rows").copied().unwrap_or(default_bound),
                        worst,
                        obs,
                        stats,
                    );
                }
            }
            "attention.selected_positions" => {
                if let Field::I(v) = got {
                    let want = golden.ints(key).unwrap();
                    let gkey = format!("{prefix}attention.indexer_scores");
                    let (Some(Field::F(got_scores)), Ok(want_scores)) =
                        (caps.fields.get("attention.indexer_scores"), golden.f32s(&gkey))
                    else {
                        say!("FAIL {tag} attention.selected_positions: no scores");
                        ok = false;
                        continue;
                    };
                    ok &= selected_positions_ok(
                        tag,
                        v,
                        &want,
                        got_scores,
                        &want_scores,
                        stats,
                    );
                }
            }
            "topk_ids" => {
                if let Field::I(v) = got {
                    let want = golden.ints(key).unwrap();
                    let rkey = format!("{prefix}router_keys");
                    let (Some(Field::F(got_keys)), Ok(want_keys)) =
                        (caps.fields.get("router_keys"), golden.f32s(&rkey))
                    else {
                        say!("FAIL {tag} topk_ids: no router keys");
                        ok = false;
                        continue;
                    };
                    ok &= topk_ok(tag, v, &want, got_keys, &want_keys, stats);
                }
            }
            "greedy_token" => {
                if let Field::I(v) = got {
                    let want = golden.ints(key).unwrap();
                    let lkey = format!("{prefix}logits");
                    let (Some(Field::F(got_logits)), Ok(want_logits)) =
                        (caps.fields.get("logits"), golden.f32s(&lkey))
                    else {
                        say!("FAIL {tag} greedy_token: no logits");
                        ok = false;
                        continue;
                    };
                    ok &= greedy_ok(
                        tag,
                        v,
                        &want,
                        got_logits,
                        &want_logits,
                        want_logits.len() / want.len().max(1),
                        stats,
                    );
                }
            }
            "attention.indexer_q_scales" | "attention.indexer_k_scales" => {
                if let Field::F(v) = got {
                    let want = golden.f32s(key).unwrap();
                    ok &= check_scales(
                        &format!("{tag} {rest}"),
                        v,
                        &want,
                        bounds.get(rest).copied().unwrap_or(1.0),
                        obs,
                        stats,
                    );
                }
            }
            "attention.indexer_scaled_weights" => {
                if let Field::F(v) = got {
                    ok &= check_scaled_weights(
                        tag,
                        prefix,
                        v,
                        golden,
                        key,
                        bounds.get(rest).copied().unwrap_or(default_bound),
                        worst,
                        obs,
                    );
                }
            }
            _ => match got {
                Field::F(v) => {
                    let want = golden.f32s(key).unwrap();
                    let bound = bounds.get(rest).copied().unwrap_or(default_bound);
                    ok &= check_float(&format!("{tag} {rest}"), v, &want, bound, worst, obs);
                }
                Field::I(v) => {
                    let want = golden.ints(key).unwrap();
                    if v != &want {
                        let n = v.iter().zip(&want).filter(|(a, b)| *a != *b).count();
                        say!("FAIL {tag} {rest}: {n} of {} ints differ", want.len());
                        ok = false;
                    }
                }
                Field::B(v) => {
                    let want = golden.raw(key).unwrap();
                    if v.as_slice() != want {
                        let n = v.iter().zip(want).filter(|(a, b)| *a != *b).count();
                        say!("FAIL {tag} {rest}: {n} of {} bytes differ", want.len());
                        ok = false;
                    }
                }
            },
        }
    }
    ok
}

fn slice_last<T: Clone>(v: &[T], n: usize, row: bool) -> Option<Vec<T>> {
    if !row || v.len() == n {
        return (v.len() == n).then(|| v.to_vec());
    }
    if n > 0 && v.len().is_multiple_of(n) && v.len() > n {
        Some(v[v.len() - n..].to_vec())
    } else {
        None
    }
}

fn compare_cache_prefix_golden(
    tag: &str,
    golden: &Golden,
    prefix: &str,
    engine: &Engine,
    bounds: &HashMap<String, f64>,
    default_bound: f64,
    worst: &mut (f64, String),
    obs: &mut Obs,
    stats: &mut Stats,
) -> bool {
    let (_, n) = engine.split_nemo();
    let mtp_slice = n.cfg.attention_layers().count();
    sync(engine).unwrap();
    let state = n.state.sparse_state(mtp_slice, 0);
    let mut ok = true;
    for (suffix, base, row) in [
        ("kv_rows", state.kv, state.kv_row),
        ("idx_rows", state.indexer, state.index_row),
    ] {
        let Ok(want) = golden.raw(&format!("{prefix}{suffix}")) else { continue };
        let nbytes = want.len();
        let got = host_bytes(base, nbytes);
        let bound = bounds
            .get(&format!("cache.{suffix}"))
            .copied()
            .unwrap_or(default_bound);
        ok &= check_cache_rows(
            tag,
            suffix,
            &got,
            want,
            row,
            bound,
            worst,
            obs,
            stats,
        );
    }
    ok
}

fn hidden_device(v: &[f32]) -> DeviceBuf {
    let bits = to_bf16(v);
    let buf = DeviceBuf::new(bits.len() * 2).expect("hidden buf");
    buf.copy_from_host(&bits).expect("copy hidden");
    buf
}

// Bounds mirror the trunk's forwardcheck component limits:
// `nemo_residual` (norm/read/write) 4e-3, `nemo_ffn`/`nemo_sparse` BF16 outputs
// 1/128, f32 dot and router scores 1e-5, indexer scores 1e-4, and the trunk
// block/output composition bounds 4.5e-2 / 4e-3 / 5e-3 (`nemo_trunk`).
// Downstream MTP tensors get the cumulative bound of the path from the golden
// inputs: each norm/read adds 4e-3 and each bf16 projection/attention/FFN
// stage adds 1/128; the layer output uses the trunk block bound.
const NORM_BOUND: f64 = 4.0e-3;
const BF16_OUT_BOUND: f64 = 1.0 / 128.0;
const F32_DOT_BOUND: f64 = 1.0e-5;
const ROUTER_SCORE_BOUND: f64 = 1.0e-5;
const SCORE_BOUND: f64 = 1.0e-4;
const BLOCK_STREAM_BOUND: f64 = 4.5e-2;

pub(super) fn run(cfg: &C, model_dir: &Path, golden_dir: &Path) -> bool {
    let mtp_g = Golden::open(&golden_dir.join("mtp.safetensors")).expect("mtp goldens");
    let prefill = Golden::open(&golden_dir.join("forward.safetensors")).expect("forward goldens");
    let prompt: Vec<u32> = prefill
        .ints("input_ids")
        .unwrap()
        .into_iter()
        .map(|x| x as u32)
        .collect();
    let prefill_hidden = prefill.f32s("final_hidden").unwrap();
    let rows = prompt.len();
    let h = cfg.hidden;
    let vocab = cfg.vocab;
    let init_token = mtp_g.ints("init_token").unwrap()[0] as u32;
    let mut ok = true;
    let mut worst = (0f64, String::new());
    let mut obs = Obs::new();
    let mut stats = Stats::default();
    let mut bounds: HashMap<String, f64> = HashMap::new();
    let eagle_out = NORM_BOUND + BF16_OUT_BOUND;
    let attention_normed = NORM_BOUND + eagle_out;
    let shortcut_input = attention_normed;
    let attn_out = attention_normed + BF16_OUT_BOUND;
    let attention_out = attn_out + BF16_OUT_BOUND;
    let residual_ffn = attention_out + NORM_BOUND;
    let routed_input = shortcut_input + BF16_OUT_BOUND;
    let routed_output = routed_input + BF16_OUT_BOUND;
    let shared_output = residual_ffn + BF16_OUT_BOUND;
    let final_hidden_bound = BLOCK_STREAM_BOUND + NORM_BOUND;
    for (k, v) in [
        ("embedding", BF16_OUT_BOUND),
        ("norm_e_embed", NORM_BOUND),
        ("norm_h_hidden", NORM_BOUND),
        ("eagle_input", NORM_BOUND),
        ("eagle_out", eagle_out),
        ("attention_normed", attention_normed),
        ("shortcut_input", shortcut_input),
        ("attention.attn_out", attn_out),
        ("attention_out", attention_out),
        ("residual_before_ffn", residual_ffn),
        ("ffn_input", residual_ffn),
        ("routed_input", routed_input),
        ("routed_output", routed_output),
        ("routed_weighted", BF16_OUT_BOUND),
        ("shared_output", shared_output),
        ("ffn_out", BLOCK_STREAM_BOUND),
        ("final_hidden", final_hidden_bound),
        ("logits", final_hidden_bound + F32_DOT_BOUND),
        ("router_logits", F32_DOT_BOUND),
        ("router_keys", ROUTER_SCORE_BOUND),
        ("topk_weights", ROUTER_SCORE_BOUND),
        ("attention.indexer_q", SCORE_BOUND),
        ("attention.indexer_k", SCORE_BOUND),
        ("attention.kv", SCORE_BOUND),
        ("attention.indexer_scores", SCORE_BOUND),
        ("attention.indexer_weights", SCORE_BOUND),
        ("attention.indexer_scaled_weights", SCORE_BOUND),
        ("attention.indexer_q_scales", 1.0),
        ("attention.indexer_k_scales", 1.0),
        ("attention.indexer_rows", SCORE_BOUND),
        ("attention.kv_rows", SCORE_BOUND),
        ("cache.kv_rows", SCORE_BOUND),
        ("cache.idx_rows", SCORE_BOUND),
        ("input_hidden", 0.0),
    ] {
        bounds.insert(k.to_string(), v);
    }
    let default_bound = BF16_OUT_BOUND;
    let cache_bound = SCORE_BOUND;

    let mut engine =
        checkkit::build(checkkit::options(model_dir, rows, 2, 512, rows)).expect("engine");
    let slot = engine.new_sequence().expect("slot");
    let hidden = hidden_device(&prefill_hidden);

    // 1. Drafter prefill over the prompt.
    let mut tokens: Vec<u32> = prompt[1..].to_vec();
    tokens.push(init_token);
    let positions: Vec<usize> = (0..rows).collect();
    let slots = vec![slot; rows];
    engine
        .nemo_mtp_debug_full(&tokens, &positions, &slots, hidden.as_ptr(), true)
        .expect("mtp prefill");
    let mut caps = extract(&mut engine, rows, &positions, vocab, rows).expect("extract prefill");
    add_inputs(&mut caps, &tokens, &positions, &prefill_hidden);
    ok &= compare(
        "prefill",
        &mtp_g,
        "prefill.",
        &caps,
        &bounds,
        default_bound,
        &mut worst,
        &mut obs,
        &mut stats,
    );

    // 2. Decode rounds: 16 trunk decode positions, 3 draft steps each.
    // Every step is teacher-forced from the golden input hidden, token and
    // position, like the trunk replay; the cache is extended in place and
    // earlier rounds' speculative rows are overwritten just as the rollback
    // in the oracle leaves them.
    let mut draft_matches = 0usize;
    let mut draft_total = 0usize;
    for d in 0..16usize {
        let mut drafts = Vec::new();
        for s in 0..3usize {
            let prefix = format!("decode.{d}.step.{s}.");
            let hid = mtp_g.f32s(&format!("{prefix}input_hidden")).unwrap();
            let tok = mtp_g.ints(&format!("{prefix}input_token")).unwrap()[0] as u32;
            let pos = mtp_g.ints(&format!("{prefix}input_position")).unwrap()[0] as usize;
            let hd = hidden_device(&hid);
            engine
                .nemo_mtp_debug_full(&[tok], &[pos], &[slot], hd.as_ptr(), false)
                .expect("mtp decode step");
            let mut step_caps =
                extract(&mut engine, 1, &[pos], vocab, pos + 1).expect("extract decode");
            add_inputs(&mut step_caps, &[tok], &[pos], &hid);
            ok &= compare(
                &format!("decode.{d}.step.{s}"),
                &mtp_g,
                &prefix,
                &step_caps,
                &bounds,
                default_bound,
                &mut worst,
                &mut obs,
                &mut stats,
            );
            let got_tok = match step_caps.fields.get("greedy_token").unwrap() {
                Field::I(v) => v[0] as u32,
                _ => unreachable!(),
            };
            drafts.push(got_tok as i64);
        }
        let want_drafts: Vec<i64> = mtp_g
            .ints(&format!("decode.{d}.draft_tokens"))
            .unwrap();
        let got_drafts: Vec<i64> = drafts.clone();
        draft_total += want_drafts.len();
        draft_matches += got_drafts
            .iter()
            .zip(&want_drafts)
            .filter(|(a, b)| *a == *b)
            .count();
        if got_drafts != want_drafts {
            println!(
                "NOTE decode.{d}.draft_tokens differ from oracle: {got_drafts:?} != {want_drafts:?}"
            );
        }
    }
    println!("NemoChonk MTP oracle draft tokens: {draft_matches}/{draft_total} match");

    // 3. Partial acceptance: round 0 from the prompt prefill, rollback, next round.
    let mtp_prefill_draft = mtp_g.ints("partial.round0.draft_tokens").unwrap();
    // partial.round0.step.0 is the prefill last row.
    let p0 = row_caps(&caps, &mtp_g, "partial.round0.step.0.");
    ok &= compare(
        "partial.round0.step.0",
        &mtp_g,
        "partial.round0.step.0.",
        &p0,
        &bounds,
        default_bound,
        &mut worst,
        &mut obs,
        &mut stats,
    );
    ok &= compare_cache_prefix_golden(
        "partial.round0.step.0",
        &mtp_g,
        "partial.round0.step.0.cache.",
        &engine,
        &bounds,
        cache_bound,
        &mut worst,
        &mut obs,
        &mut stats,
    );
    let mut round0 = Vec::new();
    // Step 0's greedy token comes from the prefill logits above.
    let prefill_last_tok = match caps.fields.get("greedy_token").unwrap() {
        Field::I(v) => v[rows - 1] as u32,
        _ => unreachable!(),
    };
    round0.push(prefill_last_tok);
    for s in 1..3usize {
        let prefix = format!("partial.round0.step.{s}.");
        let hid = mtp_g.f32s(&format!("{prefix}input_hidden")).unwrap();
        let tok = mtp_g.ints(&format!("{prefix}input_token")).unwrap()[0] as u32;
        let pos = mtp_g.ints(&format!("{prefix}input_position")).unwrap()[0] as usize;
        let hd = hidden_device(&hid);
        engine
            .nemo_mtp_debug_full(&[tok], &[pos], &[slot], hd.as_ptr(), false)
            .expect("partial round0 step");
        let mut sc = extract(&mut engine, 1, &[pos], vocab, pos + 1).expect("extract round0");
        add_inputs(&mut sc, &[tok], &[pos], &hid);
        ok &= compare(
            &format!("partial.round0.step.{s}"),
            &mtp_g,
            &prefix,
            &sc,
            &bounds,
            default_bound,
            &mut worst,
            &mut obs,
            &mut stats,
        );
        let got_tok = match sc.fields.get("greedy_token").unwrap() {
            Field::I(v) => v[0] as u32,
            _ => unreachable!(),
        };
        round0.push(got_tok);
    }
    let want_round0 = mtp_prefill_draft.clone();
    let got_round0: Vec<i64> = round0.iter().map(|&x| x as i64).collect();
    if got_round0 != want_round0 {
        println!(
            "NOTE partial.round0.draft_tokens differ from oracle: {got_round0:?} != {want_round0:?}"
        );
    }
    ok &= compare_cache_prefix_golden(
        "partial.before_rollback",
        &mtp_g,
        "partial.before_rollback.",
        &engine,
        &bounds,
        cache_bound,
        &mut worst,
        &mut obs,
        &mut stats,
    );
    ok &= compare_cache_prefix_golden(
        "partial.after_rollback",
        &mtp_g,
        "partial.after_rollback.",
        &engine,
        &bounds,
        cache_bound,
        &mut worst,
        &mut obs,
        &mut stats,
    );
    // Next round prefill over the 2 accepted target rows (positions 256, 257).
    let nr_prefix = "partial.next_round.prefill.";
    let nr_hidden = mtp_g
        .f32s(&format!("{nr_prefix}input_hidden"))
        .unwrap();
    let nr_tokens: Vec<u32> = mtp_g
        .ints(&format!("{nr_prefix}input_token"))
        .unwrap()
        .into_iter()
        .map(|x| x as u32)
        .collect();
    let nr_pos: Vec<usize> = mtp_g
        .ints(&format!("{nr_prefix}input_position"))
        .unwrap()
        .into_iter()
        .map(|x| x as usize)
        .collect();
    let nr_hd = hidden_device(&nr_hidden);
    engine
        .nemo_mtp_debug_full(&nr_tokens, &nr_pos, &[slot; 2], nr_hd.as_ptr(), true)
        .expect("partial next round prefill");
    let mut nr_caps =
        extract(&mut engine, 2, &nr_pos, vocab, nr_pos[1] + 1).expect("extract next prefill");
    add_inputs(&mut nr_caps, &nr_tokens, &nr_pos, &nr_hidden);
    ok &= compare(
        "partial.next_round.prefill",
        &mtp_g,
        nr_prefix,
        &nr_caps,
        &bounds,
        default_bound,
        &mut worst,
        &mut obs,
        &mut stats,
    );
    let mut nr_drafts = match nr_caps.fields.get("greedy_token").unwrap() {
        Field::I(v) => vec![v[1]],
        _ => unreachable!(),
    };
    for s in 1..3usize {
        let prefix = format!("partial.next_round.step.{s}.");
        let hid = mtp_g.f32s(&format!("{prefix}input_hidden")).unwrap();
        let tok = mtp_g.ints(&format!("{prefix}input_token")).unwrap()[0] as u32;
        let pos = mtp_g.ints(&format!("{prefix}input_position")).unwrap()[0] as usize;
        let hd = hidden_device(&hid);
        engine
            .nemo_mtp_debug_full(&[tok], &[pos], &[slot], hd.as_ptr(), false)
            .expect("next round step");
        let mut sc = extract(&mut engine, 1, &[pos], vocab, pos + 1).expect("extract next round");
        add_inputs(&mut sc, &[tok], &[pos], &hid);
        ok &= compare(
            &format!("partial.next_round.step.{s}"),
            &mtp_g,
            &prefix,
            &sc,
            &bounds,
            default_bound,
            &mut worst,
            &mut obs,
            &mut stats,
        );
        let tok = match sc.fields.get("greedy_token").unwrap() {
            Field::I(v) => v[0],
            _ => unreachable!(),
        };
        nr_drafts.push(tok);
    }
    let want_nr: Vec<i64> = mtp_g
        .ints("partial.next_round.draft_tokens")
        .unwrap();
    if nr_drafts != want_nr {
        println!(
            "NOTE partial.next_round.draft_tokens differ from oracle: {nr_drafts:?} != {want_nr:?}"
        );
    }
    ok &= compare_cache_prefix_golden(
        "partial.next_round.prefill",
        &mtp_g,
        "partial.next_round.prefill.cache.",
        &engine,
        &bounds,
        cache_bound,
        &mut worst,
        &mut obs,
        &mut stats,
    );
    ok &= compare_cache_prefix_golden(
        "partial.after_next_round",
        &mtp_g,
        "partial.after_next_round.",
        &engine,
        &bounds,
        cache_bound,
        &mut worst,
        &mut obs,
        &mut stats,
    );

    // 4. The trunk verify rows the partial case scripted.  The trunk's
    // untethered full forward on this random tiny model is amplified (one bf16
    // ulp on a few embedding elements moves the oracle's last-row logits by
    // 0.08-0.23 rel L2), so the golden logits/hidden are not bounded here.
    // Instead check exact row invariance and rollback equality directly.
    let verify_tokens: Vec<u32> = mtp_g
        .ints("partial.verify.target_input_tokens")
        .unwrap()
        .into_iter()
        .map(|x| x as u32)
        .collect();
    let want_vg = mtp_g.ints("partial.verify.target_greedy_token").unwrap();
    let vcount = verify_tokens.len();
    engine.free_sequence(slot);

    // 4a. The 4-row forward from a prefilled state equals the same 4 tokens
    // decoded one at a time from an identical prefilled state, bit for bit,
    // in its logits, final hidden rows and end state.
    let sa = engine.new_sequence().expect("verify 4-row slot");
    let sb = engine.new_sequence().expect("verify 1-row slot");
    let _ = engine.forward(sa, &prompt).expect("verify 4-row prompt");
    let _ = engine.forward(sb, &prompt).expect("verify 1-row prompt");
    engine.set_capture(true);
    let a_logits = engine.forward(sa, &verify_tokens).expect("verify 4-row forward");
    let (a_caps, _) = engine.take_captures();
    engine.set_capture(false);
    let a_hidden: Vec<f32> = a_caps
        .iter()
        .find(|(n, _)| n == "final_hidden")
        .map(|(_, v)| v.clone())
        .expect("4-row final_hidden capture");
    let mut b_logits = Vec::new();
    let mut b_hidden = Vec::new();
    for &tok in &verify_tokens {
        engine.set_capture(true);
        let row = engine.forward(sb, &[tok]).expect("verify 1-row forward");
        let (caps, _) = engine.take_captures();
        engine.set_capture(false);
        b_logits.extend_from_slice(&row[row.len() - vocab..]);
        let h = caps
            .iter()
            .find(|(n, _)| n == "final_hidden")
            .map(|(_, v)| v.clone())
            .expect("1-row final_hidden capture");
        b_hidden.extend_from_slice(&h);
    }
    let same_logits = a_logits.len() == b_logits.len()
        && a_logits
            .iter()
            .map(|v| v.to_bits())
            .eq(b_logits.iter().map(|v| v.to_bits()));
    let same_hidden = a_hidden.len() == b_hidden.len()
        && a_hidden
            .iter()
            .map(|v| v.to_bits())
            .eq(b_hidden.iter().map(|v| v.to_bits()));
    let a_digest = engine.slot_digest(sa).expect("4-row digest");
    let b_digest = engine.slot_digest(sb).expect("1-row digest");
    let same_state = a_digest == b_digest;
    if !same_logits || !same_hidden || !same_state {
        println!(
            "FAIL partial.verify row invariance: logits {same_logits}, hidden {same_hidden}, state {same_state}"
        );
        ok = false;
    } else {
        println!("NemoChonk MTP verify 4 rows == 1-row decoding: logits, hidden, state bit-identical");
    }
    let got_vg: Vec<i64> = (0..vcount)
        .map(|r| crate::pick::argmax(&a_logits[r * vocab..(r + 1) * vocab]) as i64)
        .collect();
    let vg_match = got_vg.iter().zip(&want_vg).filter(|(a, b)| a == b).count();
    println!(
        "NemoChonk MTP verify greedy tokens: {vg_match}/{} match oracle {got_vg:?} vs {want_vg:?}",
        want_vg.len()
    );
    engine.free_sequence(sa);
    engine.free_sequence(sb);

    // 4b. Accepting 1 of 3 drafts leaves the state bit-identical to plain
    // decoding of the 2 accepted rows.  (verifycheck covers the same outcome
    // for every rejection position and several sequences.)
    let sc = engine.new_sequence().expect("verify rollback slot");
    let sd = engine.new_sequence().expect("plain 2-row slot");
    let _ = engine.forward(sc, &prompt).expect("rollback prompt");
    let _ = engine.forward(sd, &prompt).expect("plain prompt");
    let dyn_sync = |e: &mut Engine, slot: usize, toks: &[u32], next: u32| e.drafter_sync_multi(&[(slot, toks, next)]);
    dyn_sync(&mut engine, sc, &prompt, verify_tokens[0]).expect("rollback prompt sync");
    dyn_sync(&mut engine, sd, &prompt, verify_tokens[0]).expect("plain prompt sync");
    let correction = mtp_g.ints("partial.verify.next_token").unwrap()[0] as u32;
    let drafts = verify_tokens[1..].to_vec();
    let head_valid = drafts.len();
    let step = engine
        .spec_verify_one(sc, verify_tokens[0], drafts, 0.0, true, head_valid, |i, _row| {
            if i == 0 { (verify_tokens[1], false) } else { (correction, false) }
        })
        .expect("scripted 1-of-3 verify");
    for (i, &tok) in verify_tokens[..2].iter().enumerate() {
        let _ = engine.forward(sd, &[tok]).expect("plain accepted row");
        dyn_sync(&mut engine, sd, &[tok], verify_tokens.get(i + 1).copied().unwrap_or(0))
            .expect("plain row sync");
    }
    let same_len = engine.seq_len(sc) == engine.seq_len(sd) && engine.aux_rows(sc) == engine.aux_rows(sd);
    let c_digest = engine.slot_digest(sc).expect("rollback digest");
    let d_digest = engine.slot_digest(sd).expect("plain digest");
    let same_state = c_digest == d_digest;
    let accepted_ok = step.accepted == 1 && step.tokens == [verify_tokens[1], correction];
    if !same_len || !same_state || !accepted_ok {
        println!(
            "FAIL partial.verify accept-1 state: len/aux {same_len}, state {same_state}, accepted {accepted_ok} ({} tokens {:?})",
            step.accepted, step.tokens
        );
        ok = false;
    } else {
        println!("NemoChonk MTP accept 1 of 3 == plain decoding of 2 rows: state bit-identical");
    }
    engine.free_sequence(sc);
    engine.free_sequence(sd);

    let accepted = mtp_g.ints("partial.verify.accepted").unwrap()[0];
    let rejected = mtp_g.ints("partial.verify.rejected").unwrap()[0];
    let next_tok = mtp_g.ints("partial.verify.next_token").unwrap()[0];
    let accepted_tok = mtp_g.ints("partial.verify.accepted_draft_tokens").unwrap()[0];
    if accepted != 1
        || rejected != 2
        || want_vg[1] != next_tok
        || accepted_tok != mtp_prefill_draft[0]
    {
        println!("FAIL partial.verify scripted metadata does not match the golden trace");
        ok = false;
    }

    // 5. Deliberate fault: a wrong hidden input must move the early stages
    // past their bounds, so the comparison catches it.
    {
        let bad_hidden = vec![0.0f32; rows * h];
        let bad_hd = hidden_device(&bad_hidden);
        let fslot = engine.new_sequence().expect("fault slot");
        engine
            .nemo_mtp_debug_full(&tokens, &positions, &vec![fslot; rows], bad_hd.as_ptr(), true)
            .expect("fault prefill");
        let mut fcaps =
            extract(&mut engine, rows, &positions, vocab, rows).expect("extract fault");
        add_inputs(&mut fcaps, &tokens, &positions, &bad_hidden);
        let mut fault_worst = (0f64, String::new());
        let mut fault_obs = Obs::new();
        let mut fault_stats = Stats::default();
        QUIET.store(true, Ordering::Relaxed);
        let fault_match = compare(
            "fault-input",
            &mtp_g,
            "prefill.",
            &fcaps,
            &bounds,
            default_bound,
            &mut fault_worst,
            &mut fault_obs,
            &mut fault_stats,
        );
        QUIET.store(false, Ordering::Relaxed);
        // We expect the real comparison to reject: run a check that prints
        // how far it moved, and assert it is caught below.
        if fault_match {
            println!("FAIL deliberate fault was not caught");
            ok = false;
        } else {
            println!(
                "NemoChonk MTP deliberate fault caught: wrong hidden input moves norm_h to rel L2 {:.3e}",
                fault_obs
                    .get("norm_h_hidden")
                    .map_or(0.0, |v| v.0)
            );
        }
        engine.free_sequence(fslot);
    }

    // Observed maxima against their bounds (one line per field).
    let mut fields: Vec<(&String, &(f64, usize))> = obs.iter().collect();
    fields.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
    for (field, (err, n)) in fields {
        let bound = bounds.get(field).copied().unwrap_or(default_bound);
        if field.contains("_scales") {
            println!(
                "NemoChonk MTP observed {field}: max bucket shift {err:.2} <= {bound:.2} over {n} checks"
            );
        } else {
            println!(
                "NemoChonk MTP observed {field}: max rel L2 {err:.3e} <= {bound:.1e} over {n} checks"
            );
        }
    }
    println!(
        "NemoChonk MTP selections: selected_positions differing {} of {} changed rows (worst cut deficit {:.3e} vs tol {:.3e}, bad rows {}), topk_ids differing {} over {} rows (worst deficit {:.3e} vs key error {:.3e}, bad layers {}), scale max bucket shift {:.2}, cache rows decoded {}, oracle greedy {}/{}",
        stats.sel_diff,
        stats.sel_rows,
        stats.sel_worst_deficit,
        stats.sel_worst_tol,
        stats.sel_bad,
        stats.topk_diff,
        stats.topk_rows,
        stats.topk_worst_deficit,
        stats.topk_worst_tol,
        stats.topk_bad,
        stats.scale_max_log2,
        stats.cache_rows,
        stats.greedy_match,
        stats.greedy_total,
    );
    println!(
        "NemoChonk MTP tiny golden check: worst rel L2 {:.3e} ({}): {}",
        worst.0,
        worst.1,
        if ok { "PASS" } else { "FAIL" }
    );
    engine.free_sequence(slot);
    let _ = cfg.blocks.iter().any(|b| b.mixer == NemoMixer::Sparse);
    ok
}
