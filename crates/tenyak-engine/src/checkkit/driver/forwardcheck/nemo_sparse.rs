//! Teacher-forced checks of the NemoChonk sparse layers: indexer and KV rows,
//! selected positions, scores, attention output, mixer output, paging and row
//! invariance.

use std::ffi::c_void;
use std::hash::{DefaultHasher, Hasher};

use tenyak_cuda::testutil::to_bf16;
use tenyak_cuda::{bf16_to_f32, DeviceBuf, Lt, Stream};
use tenyak_model::nemochonk::{NemoConfig as C, NemoMixer};
use tenyak_model::ModelStore;

use crate::arch::nemochonk::sparse::{SparseWeights, SparseWorkspace};
use crate::arch::nemochonk::state::{StatePlan, StatePool};
use crate::golden::Golden;

use super::nemo_gdp::relative_l2;

fn bf16_bits_to_f32(raw: &[u8]) -> Vec<f32> {
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
        .collect()
}

fn download_bf16_bits(buf: &DeviceBuf, n: usize) -> Vec<u16> {
    let mut v = vec![0u16; n];
    buf.copy_to_host(&mut v).unwrap();
    v
}

const BF16_BOUND: f64 = 1.0 / 128.0;
const SCORE_BOUND: f64 = 1e-4;
// Real text600 teacher-forced prefill uses the same MXFP8 wo input rule as the
// fork; the attention output is rounded to BF16 once (half-ulp 2^-8 = 3.9e-3)
// before PV, and its propagation through wo is bounded by 1e-2 (2.5 half-ulps,
// well below one E4M3 step 2^-4 = 6.25e-2).  Decode runs the fork's split
// reduction against our tile-64 chunk combine: attention outputs differ by
// ~8e-4 relative, and the per-32 MXFP8 activation quantization of the wo input
// can flip codes near a scale boundary and amplifies that to ~0.7-1.6% in
// mixer.out across captures; 2e-2 covers ~3-5 BF16 half-ulps plus that FP8 code
// boundary effect and stays below one E4M3 rounding step.
const REAL_PREFILL_BOUND: f64 = 1e-2;
const REAL_DECODE_BOUND: f64 = 2e-2;

fn raw_bytes<T: Copy>(buf: &DeviceBuf, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n * size_of::<T>()];
    buf.copy_to_host(&mut v).unwrap();
    v
}

fn device_bytes(ptr: *const c_void, n: usize) -> Vec<u8> {
    let mut v = vec![0u8; n];
    let rc = unsafe { tenyak_cuda::device_to_host(v.as_mut_ptr().cast(), ptr, n) };
    assert_eq!(rc, 0, "device_to_host");
    v
}

fn offset_ptr<T>(ptr: *mut c_void, bytes: usize) -> *mut T {
    unsafe { (ptr as *mut u8).add(bytes) as *mut T }
}

fn setup<'a>(
    cfg: &C,
    store: &'a ModelStore,
    capacity: usize,
    max_len: usize,
    slots: usize,
) -> (
    Stream,
    Lt,
    StatePlan,
    StatePool,
    SparseWorkspace,
    Vec<SparseWeights<'a>>,
) {
    let stream = Stream::new().unwrap();
    let lt = Lt::new(32).unwrap();
    let plan = StatePlan::with_granularity(
        cfg,
        slots,
        max_len,
        false,
        tenyak_cuda::kernels::KvDtype::Fp8,
        1,
    )
    .unwrap();
    let pool = StatePool::build(cfg, &plan).unwrap();
    let topk = cfg.index_topk;
    let ws = SparseWorkspace::new(capacity, cfg.hidden, max_len, topk, 1 << 20).unwrap();
    let mut weights = Vec::new();
    for block in &cfg.blocks {
        if block.mixer == NemoMixer::Sparse {
            weights.push(SparseWeights::resolve(store, block.sublayer, cfg).unwrap());
        }
    }
    (stream, lt, plan, pool, ws, weights)
}

#[allow(clippy::too_many_arguments)]
fn check_block(
    cfg: &C,
    golden: &Golden,
    decode: &Golden,
    sparse_index: usize,
    block_index: usize,
    weights: &SparseWeights<'_>,
    plan: &StatePlan,
    pool: &StatePool,
    ws: &SparseWorkspace,
    stream: &Stream,
    lt: &Lt,
    negative: bool,
) -> bool {
    let rows = golden
        .shape(&format!("block.{block_index}.entry.mixer_normed"))
        .unwrap()[0];
    let hidden = cfg.hidden;
    let topk = cfg.index_topk;
    let stride = ws.max_len;
    let mut ok = true;
    let input = DeviceBuf::new(rows * hidden * 2).unwrap();
    let output = DeviceBuf::new(rows * hidden * 2).unwrap();
    let x = golden
        .f32s(&format!("block.{block_index}.entry.mixer_normed"))
        .unwrap();
    input.copy_from_host(&to_bf16(&x)).unwrap();
    let state = pool.sparse_layer(sparse_index);

    // Prefill in one chunk.
    ws.prefill(
        stream,
        lt,
        weights,
        state,
        0,
        input.as_ptr(),
        output.as_ptr(),
        0,
        rows,
    )
    .unwrap();
    stream.sync().unwrap();

    let want_idx = golden
        .raw(&format!("block.{block_index}.indexer_rows"))
        .unwrap();
    let got_idx = raw_bytes::<u8>(&ws.index_rows, rows * 132);
    let idx_bad = got_idx.iter().zip(want_idx).filter(|(a, b)| a != b).count();
    let want_kv = golden
        .raw(&format!("block.{block_index}.kv_rows"))
        .unwrap();
    let got_kv = device_bytes(state.kv, rows * plan.kv_row);
    let kv_bad = got_kv.iter().zip(want_kv).filter(|(a, b)| a != b).count();
    println!(
        "block {block_index} prefill indexer rows mismatch {idx_bad} bytes, KV rows mismatch {kv_bad} bytes"
    );
    ok &= idx_bad == 0 && kv_bad == 0;

    let want_sel = golden
        .i32s(&format!("block.{block_index}.selected_positions"))
        .unwrap();
    let got_sel = {
        let mut v = vec![0i32; rows * topk];
        ws.selected.copy_to_host(&mut v).unwrap();
        v
    };
    let sel_bad = got_sel
        .iter()
        .zip(&want_sel)
        .filter(|(a, b)| a != b)
        .count();
    println!("block {block_index} prefill selected positions mismatch {sel_bad} entries");
    ok &= sel_bad == 0;

    let want_scores = golden
        .f32s(&format!("block.{block_index}.indexer_scores"))
        .unwrap();
    let got_scores = {
        let mut v = vec![0f32; rows * stride];
        ws.scores.copy_to_host(&mut v).unwrap();
        v
    };
    let mut valid = Vec::new();
    let mut want_valid = Vec::new();
    for t in topk..rows {
        for p in 0..=t {
            valid.push(got_scores[t * stride + p]);
            want_valid.push(want_scores[t * rows + p]);
        }
    }
    let score_err = relative_l2(&valid, &want_valid);
    let score_ok = score_err.is_finite() && score_err <= SCORE_BOUND;
    println!(
        "block {block_index} prefill scores rel L2 {score_err:.3e} <= {SCORE_BOUND:.1e} {}",
        if score_ok { "PASS" } else { "FAIL" }
    );
    ok &= score_ok;

    let want_attn = golden
        .f32s(&format!("block.{block_index}.attn_out"))
        .unwrap();
    let got_attn = tenyak_cuda::testutil::download(&ws.attn, rows * 4096);
    let attn_err = relative_l2(&got_attn, &want_attn);
    let want_mix = golden
        .f32s(&format!("block.{block_index}.mixer_out"))
        .unwrap();
    let got_mix = tenyak_cuda::testutil::download(&output, rows * hidden);
    let mix_err = relative_l2(&got_mix, &want_mix);
    let am_ok =
        attn_err.is_finite() && attn_err <= BF16_BOUND && mix_err.is_finite() && mix_err <= BF16_BOUND;
    println!(
        "block {block_index} prefill attn_out rel L2 {attn_err:.3e}, mixer_out rel L2 {mix_err:.3e} <= {BF16_BOUND:.1e} {}",
        if am_ok { "PASS" } else { "FAIL" }
    );
    ok &= am_ok;

    if negative {
        let mut sel_last = vec![-1i32; rows * topk];
        for t in 0..rows {
            let first = (t + 1).saturating_sub(topk);
            let count = t + 1 - first;
            for e in 0..count {
                sel_last[t * topk + e] = (first + e) as i32;
            }
        }
        let sel_buf = DeviceBuf::new(rows * topk * 4).unwrap();
        sel_buf.copy_from_host(&sel_last).unwrap();
        ws.finish_prefill(
            stream,
            lt,
            weights,
            state,
            0,
            sel_buf.as_ptr().cast(),
            rows,
            output.as_ptr(),
        )
        .unwrap();
        stream.sync().unwrap();
        let neg_got = tenyak_cuda::testutil::download(&output, rows * hidden);
        let neg = relative_l2(
            &neg_got[topk * hidden..],
            &want_mix[topk * hidden..],
        );
        let neg_ok = neg.is_finite() && neg > BF16_BOUND;
        println!(
            "block {block_index} negative control (last {topk} positions) rel L2 {neg:.3e} > {BF16_BOUND:.1e}: {}",
            if neg_ok { "PASS" } else { "FAIL" }
        );
        ok &= neg_ok;
    }

    // Uneven chunks on a fresh state.
    let plan2 = StatePlan::with_granularity(
        cfg,
        1,
        plan.max_len,
        false,
        tenyak_cuda::kernels::KvDtype::Fp8,
        1,
    )
    .unwrap();
    let pool2 = StatePool::build(cfg, &plan2).unwrap();
    let state2 = pool2.sparse_layer(sparse_index);
    let output2 = DeviceBuf::new(rows * hidden * 2).unwrap();
    let mut offset = 0usize;
    let mut split_sel_bad = 0usize;
    let mut split_score_bad = 0usize;
    let mut split_attn_err = 0f64;
    for count in [1usize, 2, 33, rows - 36] {
        let slice = &x[offset * hidden..(offset + count) * hidden];
        input.copy_from_host(&to_bf16(slice)).unwrap();
        let out_ptr = offset_ptr::<c_void>(output2.as_ptr(), offset * hidden * 2);
        ws.prefill(
            stream,
            lt,
            weights,
            state2,
            0,
            input.as_ptr(),
            out_ptr.cast(),
            offset,
            count,
        )
        .unwrap();
        stream.sync().unwrap();
        let got_chunk_attn = tenyak_cuda::testutil::download(&ws.attn, count * 4096);
        let want_chunk_attn = &want_attn[offset * 4096..(offset + count) * 4096];
        let ae = relative_l2(&got_chunk_attn, want_chunk_attn);
        if !ae.is_finite() || ae > split_attn_err {
            split_attn_err = if ae.is_finite() { ae } else { f64::INFINITY };
        }
        let mut sel = vec![0i32; count * topk];
        ws.selected.copy_to_host(&mut sel).unwrap();
        let want = &want_sel[offset * topk..(offset + count) * topk];
        split_sel_bad += sel.iter().zip(want).filter(|(a, b)| a != b).count();
        let mut scores = vec![0f32; count * stride];
        ws.scores.copy_to_host(&mut scores).unwrap();
        for r in 0..count {
            let t = offset + r;
            if t < topk {
                continue;
            }
            for p in 0..=t {
                let got = scores[r * stride + p];
                let want = want_scores[t * rows + p];
                if !((got - want).abs() <= 1e-6 + SCORE_BOUND as f32 * want.abs()) {
                    split_score_bad += 1;
                }
            }
        }
        offset += count;
    }
    let split_got_idx = device_bytes(state2.indexer, rows * 132);
    let split_idx_bad = split_got_idx
        .iter()
        .zip(want_idx)
        .filter(|(a, b)| a != b)
        .count();
    let split_got_kv = device_bytes(state2.kv, rows * plan2.kv_row);
    let split_kv_bad = split_got_kv
        .iter()
        .zip(want_kv)
        .filter(|(a, b)| a != b)
        .count();
    let split_got_mix = tenyak_cuda::testutil::download(&output2, rows * hidden);
    let split_mix_err = relative_l2(&split_got_mix, &want_mix);
    let split_ok = split_idx_bad == 0
        && split_kv_bad == 0
        && split_sel_bad == 0
        && split_score_bad == 0
        && split_attn_err.is_finite()
        && split_attn_err <= BF16_BOUND
        && split_mix_err.is_finite()
        && split_mix_err <= BF16_BOUND;
    println!(
        "block {block_index} uneven chunks indexer {split_idx_bad}, KV {split_kv_bad}, selected {split_sel_bad}, scores {split_score_bad}, attn_out rel L2 {split_attn_err:.3e}, mixer_out rel L2 {split_mix_err:.3e} <= {BF16_BOUND:.1e}: {}",
        if split_ok { "PASS" } else { "FAIL" }
    );
    ok &= split_ok;

    // 16 decode steps carrying the state from the one-chunk prefill.
    let slots = DeviceBuf::new(4).unwrap();
    let positions = DeviceBuf::new(4).unwrap();
    let mut decode_bad = 0usize;
    let mut dec_attn: f64 = 0.0;
    let mut dec_mix: f64 = 0.0;
    for step in 0..16usize {
        let pref = format!("step.{step}.block.{block_index}");
        let dx = decode
            .f32s(&format!("{pref}.entry.mixer_normed"))
            .unwrap();
        input.copy_from_host(&to_bf16(&dx)).unwrap();
        let pos = rows + step;
        slots.copy_from_host(&[0i32]).unwrap();
        positions.copy_from_host(&[pos as i32]).unwrap();
        ws.decode(
            stream,
            lt,
            weights,
            state,
            input.as_ptr(),
            output.as_ptr(),
            1,
            slots.as_ptr().cast(),
            positions.as_ptr().cast(),
            pos + 1,
        )
        .unwrap();
        stream.sync().unwrap();
        let wa = decode.f32s(&format!("{pref}.attn_out")).unwrap();
        let ga = tenyak_cuda::testutil::download(&ws.attn, 4096);
        let ae = relative_l2(&ga, &wa);
        let wm = decode.f32s(&format!("{pref}.mixer_out")).unwrap();
        let gm = tenyak_cuda::testutil::download(&output, hidden);
        let me = relative_l2(&gm, &wm);
        if !ae.is_finite() || ae > BF16_BOUND {
            decode_bad += 1;
        }
        if !me.is_finite() || me > BF16_BOUND {
            decode_bad += 1;
        }
        if ae.is_finite() && ae > dec_attn {
            dec_attn = ae;
        }
        if me.is_finite() && me > dec_mix {
            dec_mix = me;
        }
        let want_row = decode.raw(&format!("{pref}.indexer_rows")).unwrap();
        let got_row = raw_bytes::<u8>(&ws.index_rows, 132);
        decode_bad += got_row.iter().zip(want_row).filter(|(a, b)| a != b).count();
        let want_kv_row = decode.raw(&format!("{pref}.kv_rows")).unwrap();
        let got_kv_row = device_bytes(
            unsafe { (state.kv as *const u8).add(pos * plan.kv_row) }.cast(),
            plan.kv_row,
        );
        decode_bad += got_kv_row
            .iter()
            .zip(want_kv_row)
            .filter(|(a, b)| a != b)
            .count();
        let want_step_sel = decode
            .i32s(&format!("{pref}.selected_positions"))
            .unwrap();
        let got_step_sel = {
            let mut v = vec![0i32; topk];
            ws.selected.copy_to_host(&mut v).unwrap();
            v
        };
        decode_bad += got_step_sel
            .iter()
            .zip(&want_step_sel)
            .filter(|(a, b)| a != b)
            .count();
        let want_step_scores = decode.f32s(&format!("{pref}.indexer_scores")).unwrap();
        let mut got_step_scores = vec![0f32; pos + 1];
        ws.scores.copy_to_host(&mut got_step_scores).unwrap();
        if got_step_scores
            .iter()
            .zip(&want_step_scores)
            .any(|(a, b)| !((a - b).abs() <= 1e-6 + SCORE_BOUND as f32 * b.abs()))
        {
            decode_bad += 1;
        }
    }
    println!(
        "block {block_index} 16 decode steps mismatches {decode_bad}, worst attn_out rel L2 {dec_attn:.3e}, mixer_out rel L2 {dec_mix:.3e}"
    );
    ok &= decode_bad == 0;
    ok
}

fn paged_check(
    cfg: &C,
    golden: &Golden,
    block_index: usize,
    weights: &SparseWeights<'_>,
    ws: &SparseWorkspace,
) -> bool {
    let rows = golden
        .shape(&format!("block.{block_index}.entry.mixer_normed"))
        .unwrap()[0];
    let hidden = cfg.hidden;
    let topk = cfg.index_topk;
    let stream = Stream::new().unwrap();
    let lt = Lt::new(32).unwrap();
    let x = golden
        .f32s(&format!("block.{block_index}.entry.mixer_normed"))
        .unwrap();
    let input = DeviceBuf::new(rows * hidden * 2).unwrap();
    input.copy_from_host(&to_bf16(&x)).unwrap();
    let out_dense = DeviceBuf::new(rows * hidden * 2).unwrap();
    let out_paged = DeviceBuf::new(rows * hidden * 2).unwrap();
    let dense_plan =
        StatePlan::with_granularity(cfg, 1, ws.max_len, false, tenyak_cuda::kernels::KvDtype::Fp8, 1)
            .unwrap();
    let dense_pool = StatePool::build(cfg, &dense_plan).unwrap();
    ws.prefill(
        &stream,
        &lt,
        weights,
        dense_pool.sparse_layer(0),
        0,
        input.as_ptr(),
        out_dense.as_ptr(),
        0,
        rows,
    )
    .unwrap();
    stream.sync().unwrap();

    let paged_plan = StatePlan::new(cfg, 1, ws.max_len, true, tenyak_cuda::kernels::KvDtype::Fp8).unwrap();
    let paged_pool = StatePool::build(cfg, &paged_plan).unwrap();
    let need = paged_pool.need(0, rows);
    let mapped = paged_pool.commit(0, rows).unwrap();
    let committed = paged_pool.committed(0);
    let mut ok = need == mapped && mapped == committed && mapped > 0;
    ws.prefill(
        &stream,
        &lt,
        weights,
        paged_pool.sparse_layer(0),
        0,
        input.as_ptr(),
        out_paged.as_ptr(),
        0,
        rows,
    )
    .unwrap();
    stream.sync().unwrap();
    let want = tenyak_cuda::testutil::download(&out_dense, rows * hidden);
    let got = tenyak_cuda::testutil::download(&out_paged, rows * hidden);
    let exact = want
        .iter()
        .zip(&got)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    ok &= exact;
    let freed = paged_pool.trim(0, None).unwrap();
    let after_trim = paged_pool.committed(0);
    ok &= freed == mapped && after_trim == 0;
    let remapped = paged_pool.commit(0, rows).unwrap();
    ws.prefill(
        &stream,
        &lt,
        weights,
        paged_pool.sparse_layer(0),
        0,
        input.as_ptr(),
        out_paged.as_ptr(),
        0,
        rows,
    )
    .unwrap();
    stream.sync().unwrap();
    let got2 = tenyak_cuda::testutil::download(&out_paged, rows * hidden);
    let exact2 = want
        .iter()
        .zip(&got2)
        .all(|(a, b)| a.to_bits() == b.to_bits());
    ok &= remapped == mapped && exact2;
    let _ = topk;
    println!(
        "block {block_index} paged state need {need}, mapped {mapped}, freed {freed}, remapped {remapped}, dense==paged bit-exact {exact}, remap bit-exact {exact2}: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn bf16_check(
    cfg: &C,
    golden: &Golden,
    block_index: usize,
    weights: &SparseWeights<'_>,
    ws: &SparseWorkspace,
) -> bool {
    let rows = golden
        .shape(&format!("block.{block_index}.entry.mixer_normed"))
        .unwrap()[0];
    let hidden = cfg.hidden;
    let stream = Stream::new().unwrap();
    let lt = Lt::new(32).unwrap();
    let plan =
        StatePlan::with_granularity(cfg, 1, ws.max_len, false, tenyak_cuda::kernels::KvDtype::Bf16, 1)
            .unwrap();
    let pool = StatePool::build(cfg, &plan).unwrap();
    let state = pool.sparse_layer(0);
    let input = DeviceBuf::new(rows * hidden * 2).unwrap();
    let output = DeviceBuf::new(rows * hidden * 2).unwrap();
    let x = golden
        .f32s(&format!("block.{block_index}.entry.mixer_normed"))
        .unwrap();
    input.copy_from_host(&to_bf16(&x)).unwrap();
    ws.prefill(
        &stream,
        &lt,
        weights,
        state,
        0,
        input.as_ptr(),
        output.as_ptr(),
        0,
        rows,
    )
    .unwrap();
    stream.sync().unwrap();
    let want_idx = golden
        .raw(&format!("block.{block_index}.indexer_rows"))
        .unwrap();
    let got_idx = raw_bytes::<u8>(&ws.index_rows, rows * 132);
    let idx_bad = got_idx.iter().zip(want_idx).filter(|(a, b)| a != b).count();
    let want_k = raw_bytes::<u8>(&ws.k, rows * 256 * 2);
    let got_k = device_bytes(state.k, rows * 512);
    let k_bad = want_k.iter().zip(&got_k).filter(|(a, b)| a != b).count();
    let want_v = raw_bytes::<u8>(&ws.v, rows * 256 * 2);
    let got_v = device_bytes(state.v, rows * 512);
    let v_bad = want_v.iter().zip(&got_v).filter(|(a, b)| a != b).count();
    let want_mix = golden
        .f32s(&format!("block.{block_index}.mixer_out"))
        .unwrap();
    let got_mix = tenyak_cuda::testutil::download(&output, rows * hidden);
    let mix_err = relative_l2(&got_mix, &want_mix);
    // E4M3 KV stores 4 significant bits (half-ulp 2^-4); a bf16 cache is the
    // unrounded projection, so the mixer difference is bounded by 2x that.
    let bf16_kv_bound = 1.0 / 16.0;
    let mut ok = idx_bad == 0
        && k_bad == 0
        && v_bad == 0
        && mix_err.is_finite()
        && mix_err <= bf16_kv_bound;
    println!(
        "block {block_index} bf16 KV rows: indexer mismatch {idx_bad}, K bank mismatch {k_bad}, V bank mismatch {v_bad}, mixer_out rel L2 {mix_err:.3e} <= {bf16_kv_bound:.1e}: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    // A short-context decode selects fewer positions than the tile width, so
    // the selection has -1 padding rows.  Poison the row just before the bank
    // with NaN: a decode that read row -1 instead of zero-filling would put
    // NaN into V for those masked positions and fail the bound below.
    let short = (cfg.index_topk / 2).max(1);
    let short_plan = StatePlan::with_granularity(
        cfg,
        1,
        ws.max_len,
        false,
        tenyak_cuda::kernels::KvDtype::Bf16,
        1,
    )
    .unwrap();
    let short_pool = StatePool::build(cfg, &short_plan).unwrap();
    let bytes = ws.max_len * 512 + 512;
    let kbuf = DeviceBuf::new(bytes).unwrap();
    let vbuf = DeviceBuf::new(bytes).unwrap();
    let mut poison = vec![0u8; bytes];
    for c in 0..256 {
        poison[2 * c..2 * c + 2].copy_from_slice(&0x7fc0u16.to_le_bytes());
    }
    kbuf.copy_from_host(&poison).unwrap();
    vbuf.copy_from_host(&poison).unwrap();
    let mut poison_state = short_pool.sparse_layer(0);
    poison_state.k = unsafe { (kbuf.as_ptr() as *mut u8).add(512).cast() };
    poison_state.v = unsafe { (vbuf.as_ptr() as *mut u8).add(512).cast() };
    input.copy_from_host(&to_bf16(&x[..short * hidden])).unwrap();
    ws.prefill(
        &stream,
        &lt,
        weights,
        poison_state,
        0,
        input.as_ptr(),
        output.as_ptr(),
        0,
        short,
    )
    .unwrap();
    stream.sync().unwrap();
    input
        .copy_from_host(&to_bf16(&x[short * hidden..(short + 1) * hidden]))
        .unwrap();
    let slots = DeviceBuf::new(4).unwrap();
    let positions = DeviceBuf::new(4).unwrap();
    slots.copy_from_host(&[0i32]).unwrap();
    positions.copy_from_host(&[short as i32]).unwrap();
    ws.decode(
        &stream,
        &lt,
        weights,
        poison_state,
        input.as_ptr(),
        output.as_ptr(),
        1,
        slots.as_ptr().cast(),
        positions.as_ptr().cast(),
        short + 1,
    )
    .unwrap();
    stream.sync().unwrap();
    let got_sel = {
        let mut v = vec![0i32; cfg.index_topk];
        ws.selected.copy_to_host(&mut v).unwrap();
        v
    };
    let want_sel = golden
        .i32s(&format!("block.{block_index}.selected_positions"))
        .unwrap();
    let want_row = &want_sel[short * cfg.index_topk..(short + 1) * cfg.index_topk];
    let sel_ok = got_sel == want_row;
    let got_dec = tenyak_cuda::testutil::download(&output, hidden);
    let want_dec = &want_mix[short * hidden..(short + 1) * hidden];
    let dec_err = relative_l2(&got_dec, want_dec);
    let dec_ok = got_dec.iter().all(|v| v.is_finite())
        && dec_err.is_finite()
        && dec_err <= bf16_kv_bound;
    println!(
        "block {block_index} bf16 KV short decode (pos {short}): selection exact {sel_ok}, mixer_out rel L2 {dec_err:.3e} <= {bf16_kv_bound:.1e}: {}",
        if sel_ok && dec_ok { "PASS" } else { "FAIL" }
    );
    ok &= sel_ok && dec_ok;
    ok
}

fn decode_invariance(
    cfg: &C,
    golden: &Golden,
    decode: &Golden,
    block_index: usize,
    weights: &SparseWeights<'_>,
    ws: &SparseWorkspace,
) -> bool {
    let hidden = cfg.hidden;
    let topk = cfg.index_topk;
    let max_len = ws.max_len;
    let stream = Stream::new().unwrap();
    let lt = Lt::new(32).unwrap();
    let plan = StatePlan::with_granularity(
        cfg,
        4,
        max_len,
        false,
        tenyak_cuda::kernels::KvDtype::Fp8,
        1,
    )
    .unwrap();
    let batch_pool = StatePool::build(cfg, &plan).unwrap();
    let solo_pool = StatePool::build(cfg, &plan).unwrap();
    let lengths = [5usize, 70, 33, 200];
    let x = golden
        .f32s(&format!("block.{block_index}.entry.mixer_normed"))
        .unwrap();
    let input = DeviceBuf::new(lengths.iter().copied().max().unwrap() * hidden * 2).unwrap();
    for (slot, &len) in lengths.iter().enumerate() {
        let slice = &x[..len * hidden];
        input.copy_from_host(&to_bf16(slice)).unwrap();
        let out = DeviceBuf::new(len * hidden * 2).unwrap();
        for pool in [&batch_pool, &solo_pool] {
            ws.prefill(
                &stream,
                &lt,
                weights,
                pool.sparse_layer(0),
                slot,
                input.as_ptr(),
                out.as_ptr(),
                0,
                len,
            )
            .unwrap();
        }
        stream.sync().unwrap();
    }
    let mut dec_x = Vec::new();
    for step in 0..4usize {
        dec_x.extend(
            decode
                .f32s(&format!("step.{step}.block.{block_index}.entry.mixer_normed"))
                .unwrap(),
        );
    }
    input.copy_from_host(&to_bf16(&dec_x)).unwrap();
    let slots_dev = DeviceBuf::new(4 * 4).unwrap();
    let pos_dev = DeviceBuf::new(4 * 4).unwrap();
    slots_dev.copy_from_host(&[0i32, 1, 2, 3]).unwrap();
    let positions: Vec<i32> = lengths.iter().map(|&l| l as i32).collect();
    pos_dev.copy_from_host(&positions).unwrap();
    let max_vis = lengths.iter().copied().max().unwrap() + 1;
    let out_batch = DeviceBuf::new(4 * hidden * 2).unwrap();
    ws.decode(
        &stream,
        &lt,
        weights,
        batch_pool.sparse_layer(0),
        input.as_ptr(),
        out_batch.as_ptr(),
        4,
        slots_dev.as_ptr().cast(),
        pos_dev.as_ptr().cast(),
        max_vis,
    )
    .unwrap();
    stream.sync().unwrap();
    let batch_sel = {
        let mut v = vec![0i32; 4 * topk];
        ws.selected.copy_to_host(&mut v).unwrap();
        v
    };
    let batch_attn = tenyak_cuda::testutil::download(&ws.attn, 4 * 4096);
    let batch_mix = tenyak_cuda::testutil::download(&out_batch, 4 * hidden);
    let batch_idx = raw_bytes::<u8>(&ws.index_rows, 4 * 132);
    let mut batch_kv = Vec::new();
    for (slot, &len) in lengths.iter().enumerate() {
        let st = batch_pool.sparse_state(0, slot);
        let p = unsafe { (st.kv as *const u8).add(len * plan.kv_row) };
        batch_kv.extend(device_bytes(p.cast(), plan.kv_row));
    }
    let mut digest = DefaultHasher::new();
    for v in &batch_sel {
        digest.write_i32(*v);
    }
    for v in &batch_attn {
        digest.write_u32(v.to_bits());
    }
    for v in &batch_mix {
        digest.write_u32(v.to_bits());
    }
    digest.write(&batch_idx);
    digest.write(&batch_kv);
    let mut ok = true;
    for (slot, &len) in lengths.iter().enumerate() {
        let single_slot = DeviceBuf::new(4).unwrap();
        let single_pos = DeviceBuf::new(4).unwrap();
        single_slot.copy_from_host(&[slot as i32]).unwrap();
        single_pos.copy_from_host(&[len as i32]).unwrap();
        let out_solo = DeviceBuf::new(hidden * 2).unwrap();
        let in_ptr = offset_ptr::<c_void>(input.as_ptr(), slot * hidden * 2);
        ws.decode(
            &stream,
            &lt,
            weights,
            solo_pool.sparse_layer(0),
            in_ptr.cast(),
            out_solo.as_ptr(),
            1,
            single_slot.as_ptr().cast(),
            single_pos.as_ptr().cast(),
            len + 1,
        )
        .unwrap();
        stream.sync().unwrap();
        let solo_sel = {
            let mut v = vec![0i32; topk];
            ws.selected.copy_to_host(&mut v).unwrap();
            v
        };
        let solo_attn = tenyak_cuda::testutil::download(&ws.attn, 4096);
        let solo_mix = tenyak_cuda::testutil::download(&out_solo, hidden);
        let solo_idx = raw_bytes::<u8>(&ws.index_rows, 132);
        let st = solo_pool.sparse_state(0, slot);
        let p = unsafe { (st.kv as *const u8).add(len * plan.kv_row) };
        let solo_kv = device_bytes(p.cast(), plan.kv_row);
        let sel_eq = solo_sel[..] == batch_sel[slot * topk..(slot + 1) * topk];
        let attn_eq = solo_attn
            .iter()
            .zip(&batch_attn[slot * 4096..(slot + 1) * 4096])
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let mix_eq = solo_mix
            .iter()
            .zip(&batch_mix[slot * hidden..(slot + 1) * hidden])
            .all(|(a, b)| a.to_bits() == b.to_bits());
        let idx_eq = solo_idx[..] == batch_idx[slot * 132..(slot + 1) * 132];
        let kv_eq = solo_kv[..] == batch_kv[slot * plan.kv_row..(slot + 1) * plan.kv_row];
        ok &= sel_eq && attn_eq && mix_eq && idx_eq && kv_eq;
        println!(
            "block {block_index} decode slot {slot} len {len} solo == batch: selected {sel_eq}, attn {attn_eq}, mixer {mix_eq}, indexer row {idx_eq}, KV row {kv_eq}"
        );
    }
    println!(
        "NemoChonk tiny sparse decode digest {:016x} (4 slots lengths {:?})",
        digest.finish(),
        lengths
    );
    ok
}


fn raw_bf16(golden: &Golden, name: &str) -> Vec<f32> {
    bf16_bits_to_f32(golden.raw(name).unwrap())
}

// With identical Q, K, V and selected positions, compare both CUDA paths to
// a double-precision scalar softmax and to the fork's BF16 p*V-scale rule.
fn attention_references(q: &[f32], cache: &[u8], selected: &[i32]) -> (Vec<f32>, Vec<f32>) {
    use tenyak_cuda::f32_to_bf16;
    fn e4m3(byte: u8) -> f64 {
        let sign = if byte & 128 == 0 { 1.0 } else { -1.0 };
        let exp = i32::from((byte >> 3) & 15);
        let frac = f64::from(byte & 7) / 8.0;
        if exp == 0 { sign * frac * 2f64.powi(-6) }
        else { sign * (1.0 + frac) * 2f64.powi(exp - 7) }
    }
    let keys: Vec<_> = selected.iter().copied().filter(|&pos| pos >= 0).map(|pos| {
        let row = &cache[pos as usize * 528..][..528];
        let scale: Vec<_> = row[512..].as_chunks::<4>().0.iter().map(|p| f64::from(f32::from_le_bytes(*p))).collect();
        let k: Vec<_> = row[..256].iter().enumerate().map(|(d, &b)| e4m3(b) * scale[d / 128]).collect();
        let v: Vec<_> = row[256..512].iter().map(|&b| e4m3(b)).collect();
        (k, v, [scale[2], scale[3]])
    }).collect();
    let mut math = Vec::new();
    let mut scaled_p = Vec::new();
    for query in q.as_chunks::<256>().0 {
        let dots: Vec<f64> = keys.iter().map(|(k, _, _)| query.iter().zip(k).map(|(&a, b)| f64::from(a) * b).sum::<f64>() / 16.0).collect();
        let max = dots.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let p: Vec<_> = dots.iter().map(|d| (d - max).exp()).collect();
        let sum = p.iter().sum::<f64>();
        for d in 0..256 {
            let mut exact = 0.0;
            let mut rounded = 0.0;
            for (prob, (_, v, scales)) in p.iter().zip(&keys) {
                let ps = prob * scales[d / 128];
                exact += ps * v[d];
                rounded += f64::from(bf16_to_f32(f32_to_bf16(ps as f32))) * v[d];
            }
            math.push((exact / sum) as f32);
            scaled_p.push((rounded / sum) as f32);
        }
    }
    (math, scaled_p)
}

fn check_real_capture(cfg: &C, store: &ModelStore, dir: &std::path::Path) -> bool {
    let golden = Golden::open(&dir.join("text600.safetensors")).expect("text600 capture");
    let prompt: serde_json::Value =
        serde_json::from_slice(&std::fs::read(dir.join("text600.json")).expect("text600.json"))
            .expect("text600.json json");
    let out_ids: Vec<usize> = prompt["out_ids"]
        .as_array()
        .expect("out_ids")
        .iter()
        .map(|v| v.as_u64().expect("out id") as usize)
        .collect();
    assert!(out_ids.len() >= 7);
    let rows = golden
        .shape("call0.block3.mixer.in.normed_hidden_states")
        .unwrap()[0];
    assert_eq!(rows, 600);
    let hidden = cfg.hidden;
    let max_len = rows + 8;
    let stream = Stream::new().unwrap();
    let lt = Lt::new(32).unwrap();
    let plan = StatePlan::with_granularity(
        cfg,
        1,
        max_len,
        false,
        tenyak_cuda::kernels::KvDtype::Fp8,
        1,
    )
    .unwrap();
    let pool = StatePool::build(cfg, &plan).unwrap();
    let ws = SparseWorkspace::new(rows, hidden, max_len, cfg.index_topk, 256 << 20).unwrap();
    let input = DeviceBuf::new(rows * hidden * 2).unwrap();
    let output = DeviceBuf::new(rows * hidden * 2).unwrap();
    let slots = DeviceBuf::new(4).unwrap();
    let positions = DeviceBuf::new(4).unwrap();
    slots.copy_from_host(&[0i32]).unwrap();
    let mut ok = true;
    let mut worst_pre: f64 = 0.0;
    let mut worst_dec: f64 = 0.0;
    let mut sparse_index = 0usize;
    for (block_index, block) in cfg.blocks.iter().enumerate() {
        if block.mixer != NemoMixer::Sparse {
            continue;
        }
        if block_index == 3 {
            // continue below with block3 as usual
        }
        let w = SparseWeights::resolve(store, block.sublayer, cfg).unwrap();
        let state = pool.sparse_layer(sparse_index);
        let pref = format!("call0.block{block_index}");
        let raw_in = golden
            .raw(&format!("{pref}.mixer.in.normed_hidden_states"))
            .unwrap();
        assert_eq!(raw_in.len(), rows * hidden * 2);
        input.copy_from_host(raw_in).unwrap();
        ws.prefill(
            &stream,
            &lt,
            &w,
            state,
            0,
            input.as_ptr(),
            output.as_ptr(),
            0,
            rows,
        )
        .unwrap();
        stream.sync().unwrap();
        let got = tenyak_cuda::testutil::download(&output, rows * hidden);
        let want = raw_bf16(&golden, &format!("{pref}.mixer.out"));
        let pre = relative_l2(&got, &want);
        assert!(pre.is_finite());
        worst_pre = worst_pre.max(pre);
        let mut dec: f64 = 0.0;
        for call in 1..8usize {
            let raw_in = golden
                .raw(&format!("call{call}.block{block_index}.mixer.in.normed_hidden_states"))
                .unwrap();
            assert_eq!(raw_in.len(), hidden * 2);
            input.copy_from_host(raw_in).unwrap();
            let pos = rows + call - 1;
            positions.copy_from_host(&[pos as i32]).unwrap();
            ws.decode(
                &stream,
                &lt,
                &w,
                state,
                input.as_ptr(),
                output.as_ptr(),
                1,
                slots.as_ptr().cast(),
                positions.as_ptr().cast(),
                pos + 1,
            )
            .unwrap();
            stream.sync().unwrap();
            let got = tenyak_cuda::testutil::download(&output, hidden);
            let want = raw_bf16(
                &golden,
                &format!("call{call}.block{block_index}.mixer.out"),
            );
            let err = relative_l2(&got, &want);
            assert!(err.is_finite());
            dec = dec.max(err);
            if block_index == 17 && (call == 1 || err >= dec) {
                let decode_attn = tenyak_cuda::testutil::download(&ws.attn, 4096);
                let q = tenyak_cuda::testutil::download(&ws.q, 4096);
                let cache = device_bytes(state.kv, (pos + 1) * plan.kv_row);
                let mut selected = vec![0; cfg.index_topk];
                ws.selected.copy_to_host(&mut selected).unwrap();
                let (exact, fork_rule) = attention_references(&q, &cache, &selected);
                ws.finish_prefill(&stream, &lt, &w, state, 0, ws.selected.as_ptr().cast(), 1, output.as_ptr()).unwrap();
                stream.sync().unwrap();
                let prefill_attn = tenyak_cuda::testutil::download(&ws.attn, 4096);
                let pre_mixer = tenyak_cuda::testutil::download(&output, hidden);
                let paths = relative_l2(&decode_attn, &prefill_attn);
                let dec_math = relative_l2(&decode_attn, &exact);
                let pre_math = relative_l2(&prefill_attn, &exact);
                let fork_math = relative_l2(&fork_rule, &exact);
                let pre_ref = relative_l2(&pre_mixer, &want);
                println!("text600 sparse block 17 call{call} identical Q/K/V: attention decode/prefill {paths:.3e}, relative to f64 decode {dec_math:.3e}, prefill {pre_math:.3e}, fork rounding {fork_math:.3e}; mixer vs fork decode {err:.3e}, prefill {pre_ref:.3e}");
                ok &= paths <= 5e-3 && dec_math <= 5e-3 && pre_math <= 5e-3;
            }
        }
        worst_dec = worst_dec.max(dec);
        println!(
            "text600 sparse block {block_index:2}: prefill mixer_out rel L2 {pre:.3e}, decode max rel L2 {dec:.3e}"
        );
        if pre > REAL_PREFILL_BOUND || dec > REAL_DECODE_BOUND {
            ok = false;
        }
        sparse_index += 1;
    }
    let ok_pre = worst_pre <= REAL_PREFILL_BOUND && worst_pre.is_finite();
    let ok_dec = worst_dec <= REAL_DECODE_BOUND && worst_dec.is_finite();
    ok &= ok_pre && ok_dec;
    println!(
        "NemoChonk sparse text600 {}: {} (worst mixer_out rel L2 prefill {worst_pre:.3e} <= {REAL_PREFILL_BOUND:.1e}, decode {worst_dec:.3e} <= {REAL_DECODE_BOUND:.1e})",
        dir.display(),
        if ok { "PASS" } else { "FAIL" }
    );

    // 6000-row block3 block: chunked prefill against all-row fork captures and
    // the saved CPU selection reference.
    let long = dir.join("text6000.safetensors");
    if long.is_file() {
        let g6 = Golden::open(&long).expect("text6000 capture");
        let in6 = g6
            .shape("call0.block3.mixer.in.normed_hidden_states")
            .unwrap();
        if in6[0] == 6000 {
            let ref_path = dir.join("text6000_block3_ref.safetensors");
            let reference = Golden::open(&ref_path)
                .unwrap_or_else(|e| panic!("missing {}: {e}", ref_path.display()));
            let ref_sel = reference.i32s("selected_positions").unwrap();
            let ref_cut = reference.f32s("cut_scores").unwrap();
            let raw_in = g6
                .raw("call0.block3.mixer.in.normed_hidden_states")
                .unwrap();
            let raw_out = g6.raw("call0.block3.mixer.out").unwrap();
            assert_eq!(raw_in.len(), 6000 * hidden * 2);
            assert_eq!(raw_out.len(), 6000 * hidden * 2);
            let chunk = 1024usize;
            let topk = cfg.index_topk;
            let long_stream = Stream::new().unwrap();
            let long_lt = Lt::new(32).unwrap();
            let long_plan = StatePlan::with_granularity(
                cfg,
                1,
                6000,
                false,
                tenyak_cuda::kernels::KvDtype::Fp8,
                1,
            )
            .unwrap();
            let long_pool = StatePool::build(cfg, &long_plan).unwrap();
            let long_ws =
                SparseWorkspace::new(chunk, hidden, 6000, topk, 256 << 20).unwrap();
            let sparse_index = cfg
                .blocks
                .iter()
                .filter(|b| b.mixer == NemoMixer::Sparse)
                .position(|b| b.sublayer == cfg.blocks[3].sublayer)
                .unwrap();
            let w = SparseWeights::resolve(store, cfg.blocks[3].sublayer, cfg).unwrap();
            let state = long_pool.sparse_layer(sparse_index);
            let chunk_in = DeviceBuf::new(chunk * hidden * 2).unwrap();
            let chunk_out = DeviceBuf::new(chunk * hidden * 2).unwrap();
            let mut err_past = 0f64;
            let mut norm_past = 0f64;
            let mut err_all = 0f64;
            let mut norm_all = 0f64;
            let mut sel_mismatch_rows = 0usize;
            let mut sel_mismatch_entries = 0usize;
            let mut worst_tie_gap: f64 = 0.0;
            let mut tie_bad = 0usize;
            for start in (0..6000).step_by(chunk) {
                let len = (6000 - start).min(chunk);
                let in_slice = &raw_in[start * hidden * 2..(start + len) * hidden * 2];
                chunk_in.copy_from_host(in_slice).unwrap();
                long_ws
                    .prefill(
                        &long_stream,
                        &long_lt,
                        &w,
                        state,
                        0,
                        chunk_in.as_ptr(),
                        chunk_out.as_ptr(),
                        start,
                        len,
                    )
                    .unwrap();
                long_stream.sync().unwrap();
                let got_bits = download_bf16_bits(&chunk_out, len * hidden);
                let got: Vec<f32> = got_bits.iter().map(|&b| bf16_to_f32(b)).collect();
                let want_raw = &raw_out[start * hidden * 2..(start + len) * hidden * 2];
                let want: Vec<f32> = bf16_bits_to_f32(want_raw);
                for r in 0..len {
                    let t = start + r;
                    for c in 0..hidden {
                        let d = f64::from(got[r * hidden + c]) - f64::from(want[r * hidden + c]);
                        let w2 = f64::from(want[r * hidden + c]);
                        err_all += d * d;
                        norm_all += w2 * w2;
                        if t >= 2048 {
                            err_past += d * d;
                            norm_past += w2 * w2;
                        }
                    }
                }
                let mut sel = vec![0i32; len * topk];
                long_ws.selected.copy_to_host(&mut sel).unwrap();
                let mut scores = vec![0f32; len * 6000];
                long_ws.scores.copy_to_host(&mut scores).unwrap();
                for r in 0..len {
                    let t = start + r;
                    let ours = &sel[r * topk..(r + 1) * topk];
                    let theirs = &ref_sel[t * topk..(t + 1) * topk];
                    if ours == theirs {
                        continue;
                    }
                    sel_mismatch_rows += 1;
                    if t < topk {
                        tie_bad += 1;
                        continue;
                    }
                    let mut i = 0usize;
                    let mut j = 0usize;
                    let mut sym = Vec::new();
                    while i < topk || j < topk {
                        let a = if i < topk { ours[i] } else { i32::MAX };
                        let b = if j < topk { theirs[j] } else { i32::MAX };
                        if a == b {
                            i += 1;
                            j += 1;
                        } else if a < b {
                            sym.push(a);
                            i += 1;
                        } else {
                            sym.push(b);
                            j += 1;
                        }
                    }
                    sel_mismatch_entries += sym.len();
                    let row = &scores[r * 6000..(r + 1) * 6000];
                    let cut = ref_cut[t];
                    let mut row_max = 0f32;
                    for p in 0..=t {
                        row_max = row_max.max(row[p].abs());
                    }
                    let tol = 1e-5 * (row_max as f64).max(1e-3);
                    for &p in &sym {
                        let gap = (f64::from(row[p as usize]) - f64::from(cut)).abs();
                        worst_tie_gap = worst_tie_gap.max(gap / (row_max as f64).max(1e-3));
                        if !(gap <= tol) {
                            tie_bad += 1;
                        }
                    }
                }
            }
            let past_err = if norm_past > 0.0 {
                (err_past / norm_past).sqrt()
            } else {
                err_past.sqrt()
            };
            let all_err = if norm_all > 0.0 {
                (err_all / norm_all).sqrt()
            } else {
                err_all.sqrt()
            };
            let mix_ok = past_err.is_finite() && past_err <= 1e-2;
            let sel_ok = tie_bad == 0;
            println!(
                "text6000 block3: mixer_out rel L2 all {all_err:.3e}, past row 2048 {past_err:.3e} <= 1.0e-2 {}; selected rows differing {sel_mismatch_rows}, entries {sel_mismatch_entries}, worst tie gap {worst_tie_gap:.3e}, tie failures {tie_bad} {}",
                if mix_ok { "PASS" } else { "FAIL" },
                if sel_ok { "PASS" } else { "FAIL" }
            );
            ok &= mix_ok && sel_ok;
        }
    }
    let _ = out_ids;
    ok
}

pub(in crate::checkkit::driver) fn run_real(
    cfg: &C,
    store: &ModelStore,
    dir: &std::path::Path,
) -> bool {
    let mut ok = check_real_capture(cfg, store, dir);
    if dir.file_name().and_then(|s| s.to_str()) == Some("real") {
        if let Some(parent) = dir.parent() {
            let sibling = parent.join("real2");
            if sibling.join("text600.safetensors").is_file() {
                ok &= check_real_capture(cfg, store, &sibling);
            }
        }
    }
    ok
}

fn nemo_sortable_key(f: f32) -> u32 {
    let b = f.to_bits();
    if f == 0.0 {
        0x8000_0000
    } else if b & 0x8000_0000 != 0 {
        !b
    } else {
        b | 0x8000_0000
    }
}

/// Long-context exact selection against a CPU brute-force reference, with
/// duplicate levels, forced threshold ties, and an all-equal row (which drives
/// both the tile-tie and candidate-tie ordered paths at 100k / 1M positions).
fn check_synthetic_selection(cfg: &C) -> bool {
    const MAX_LEN: usize = 1_048_576;
    const TOPK: usize = 2048;
    let vis = [100_000usize, MAX_LEN, MAX_LEN, MAX_LEN];
    let rows = vis.len();
    let mut scores = vec![0f32; rows * MAX_LEN];
    let mut seed = 0x1234_5678u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for p in 0..vis[0] {
        scores[p] = ((next() & 255) as f32) * 0.0625 - 8.0;
    }
    for r in [1usize, 3] {
        let base = r * MAX_LEN;
        for p in 0..MAX_LEN {
            let u = next();
            let frac = ((u >> 8) as f32) * (2.0 / 16_777_216.0) - 1.0;
            scores[base + p] = frac;
        }
    }
    for p in (0..MAX_LEN).step_by(400) {
        scores[MAX_LEN + p] = 3.0;
    }
    let base = 2 * MAX_LEN;
    for p in 0..MAX_LEN {
        scores[base + p] = 1.0;
    }
    let ntile_max = MAX_LEN.div_ceil(8);
    let mut tmax = vec![0u32; rows * ntile_max];
    for r in 0..rows {
        let n_tiles = vis[r].div_ceil(8);
        for t in 0..n_tiles {
            let lo = t * 8;
            let hi = (lo + 8).min(vis[r]);
            let mut key = 0u32;
            for p in lo..hi {
                key = key.max(nemo_sortable_key(scores[r * MAX_LEN + p]));
            }
            tmax[r * ntile_max + t] = key;
        }
    }
    let ws = SparseWorkspace::new(rows, cfg.hidden, MAX_LEN, TOPK, 64 << 20).unwrap();
    ws.scores.copy_from_host(&scores).unwrap();
    ws.tmax.copy_from_host(&tmax).unwrap();
    let positions: Vec<i32> = vis.iter().map(|&v| (v - 1) as i32).collect();
    ws.positions.copy_from_host(&positions).unwrap();
    let stream = Stream::new().unwrap();
    tenyak_cuda::nemochonk::select_rows(
        &stream,
        ws.scores.as_ptr().cast(),
        ws.tmax.as_ptr().cast(),
        ws.positions.as_ptr().cast(),
        ws.selected.as_ptr().cast(),
        rows,
        MAX_LEN,
        ntile_max,
        TOPK,
        TOPK,
        crate::arch::nemochonk::sparse::DECODE_TILE,
    )
    .unwrap();
    stream.sync().unwrap();
    let mut got = vec![0i32; rows * TOPK];
    ws.selected.copy_to_host(&mut got).unwrap();
    let mut bad = 0usize;
    for r in 0..rows {
        let n = vis[r];
        let srow = &scores[r * MAX_LEN..r * MAX_LEN + n];
        let mut idx: Vec<u32> = (0..n as u32).collect();
        idx.select_nth_unstable_by(TOPK - 1, |&a, &b| {
            srow[b as usize]
                .total_cmp(&srow[a as usize])
                .then_with(|| a.cmp(&b))
        });
        let mut want: Vec<i32> = idx[..TOPK].iter().map(|&p| p as i32).collect();
        want.sort_unstable();
        let ours = &got[r * TOPK..(r + 1) * TOPK];
        if ours != want.as_slice() {
            bad += 1;
            let diff = ours.iter().zip(&want).filter(|(a, b)| a != b).count();
            println!("  synthetic selection row {r} (vis {n}): {diff} entries differ");
        }
    }
    let ok = bad == 0;
    println!(
        "NemoChonk sparse synthetic 100k/1M selection (ties/duplicates): rows {rows}, mismatched rows {bad}: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

pub(in crate::checkkit::driver) fn run_tiny(
    cfg: &C,
    store: &ModelStore,
    dir: &std::path::Path,
) -> bool {
    let rows = 256usize;
    let max_len = rows + 16;
    let (stream, lt, plan, pool, ws, weights) = setup(cfg, store, rows, max_len, 1);
    let golden = Golden::open(&dir.join("forward.safetensors")).unwrap();
    let decode = Golden::open(&dir.join("decode.safetensors")).unwrap();
    let mut ok = true;
    ok &= check_synthetic_selection(cfg);
    let mut sparse_index = 0usize;
    let last_index = weights.len() - 1;
    for (block_index, block) in cfg.blocks.iter().enumerate() {
        if block.mixer != NemoMixer::Sparse {
            continue;
        }
        let w = &weights[sparse_index];
        ok &= check_block(
            cfg,
            &golden,
            &decode,
            sparse_index,
            block_index,
            w,
            &plan,
            &pool,
            &ws,
            &stream,
            &lt,
            sparse_index == last_index,
        );
        sparse_index += 1;
    }
    let first_sparse = cfg
        .blocks
        .iter()
        .position(|b| b.mixer == NemoMixer::Sparse)
        .unwrap();
    let w0 = &weights[0];
    ok &= paged_check(cfg, &golden, first_sparse, w0, &ws);
    ok &= bf16_check(cfg, &golden, first_sparse, w0, &ws);
    ok &= decode_invariance(cfg, &golden, &decode, first_sparse, w0, &ws);
    println!("NemoChonk sparse tiny checks: {}", if ok { "PASS" } else { "FAIL" });
    ok
}
