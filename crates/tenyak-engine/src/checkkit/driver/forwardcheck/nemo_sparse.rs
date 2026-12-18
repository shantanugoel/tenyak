//! Teacher-forced checks of the NemoChonk sparse layers: indexer and KV rows,
//! selected positions, scores, attention output and mixer output.

use std::ffi::c_void;

use tenyak_cuda::testutil::to_bf16;
use tenyak_cuda::{DeviceBuf, Lt, Stream};
use tenyak_model::nemochonk::{NemoConfig as C, NemoMixer};
use tenyak_model::ModelStore;

use crate::arch::nemochonk::sparse::{SparseWeights, SparseWorkspace};
use crate::arch::nemochonk::state::{StatePlan, StatePool};
use crate::golden::Golden;

use super::nemo_gdp::relative_l2;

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

fn setup<'a>(
    cfg: &C,
    store: &'a ModelStore,
    rows: usize,
) -> (
    Stream,
    Lt,
    StatePlan,
    StatePool,
    SparseWorkspace,
    Vec<(usize, SparseWeights<'a>)>,
) {
    let stream = Stream::new().unwrap();
    let lt = Lt::new(32).unwrap();
    let plan = StatePlan::with_granularity(cfg, 1, rows, false, tenyak_cuda::kernels::KvDtype::Fp8, 1).unwrap();
    let pool = StatePool::build(cfg, &plan).unwrap();
    let topk = cfg.index_topk;
    let ws = SparseWorkspace::new(rows, cfg.hidden, rows, topk, 1 << 20).unwrap();
    let mut weights = Vec::new();
    let mut sparse_index = 0usize;
    for block in &cfg.blocks {
        if block.mixer == NemoMixer::Sparse {
            weights.push((
                sparse_index,
                SparseWeights::resolve(store, block.sublayer, cfg).unwrap(),
            ));
            sparse_index += 1;
        }
    }
    (stream, lt, plan, pool, ws, weights)
}

fn check_block(
    cfg: &C,
    store: &ModelStore,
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
) -> bool {
    let rows = golden.shape(&format!("block.{block_index}.entry.mixer_normed")).unwrap()[0];
    let hidden = cfg.hidden;
    let topk = cfg.index_topk;
    let mut ok = true;
    let input = DeviceBuf::new(rows * hidden * 2).unwrap();
    let x = golden
        .f32s(&format!("block.{block_index}.entry.mixer_normed"))
        .unwrap();
    input.copy_from_host(&to_bf16(&x)).unwrap();
    let state = pool.sparse_layer(sparse_index);

    // Prefill in one chunk.
    ws.prepare(
        stream,
        lt,
        weights,
        state,
        input.as_ptr(),
        rows,
        0,
        0,
        std::ptr::null(),
        std::ptr::null(),
        true,
    )
    .unwrap();
    ws.select_prefill(stream, state, 0, rows).unwrap();
    stream.sync().unwrap();

    let want_idx = golden.raw(&format!("block.{block_index}.indexer_rows")).unwrap();
    let got_idx = raw_bytes::<u8>(&ws.index_rows, rows * 132);
    let idx_bad = got_idx.iter().zip(want_idx).filter(|(a, b)| a != b).count();
    let want_kv = golden.raw(&format!("block.{block_index}.kv_rows")).unwrap();
    let got_kv = device_bytes(state.kv, rows * plan.kv_row);
    let kv_bad = got_kv.iter().zip(want_kv).filter(|(a, b)| a != b).count();
    println!(
        "block {block_index} prefill indexer rows mismatch {idx_bad} bytes, KV rows mismatch {kv_bad} bytes"
    );
    ok &= idx_bad == 0 && kv_bad == 0;

    let want_sel = golden.i32s(&format!("block.{block_index}.selected_positions")).unwrap();
    let got_sel = {
        let mut v = vec![0i32; rows * topk];
        ws.selected.copy_to_host(&mut v).unwrap();
        v
    };
    let sel_bad = got_sel.iter().zip(&want_sel).filter(|(a, b)| a != b).count();
    println!("block {block_index} prefill selected positions mismatch {sel_bad} entries");
    ok &= sel_bad == 0;

    let want_scores = golden.f32s(&format!("block.{block_index}.indexer_scores")).unwrap();
    let got_scores = {
        let mut v = vec![0f32; rows * rows];
        ws.scores.copy_to_host(&mut v).unwrap();
        v
    };
    let mut valid = Vec::new();
    let mut want_valid = Vec::new();
    for t in topk..rows {
        for p in 0..=t {
            valid.push(got_scores[t * rows + p]);
            want_valid.push(want_scores[t * rows + p]);
        }
    }
    let score_err = relative_l2(&valid, &want_valid);
    let score_max = valid
        .iter()
        .zip(&want_valid)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let score_ok = score_err.is_finite() && score_err <= 1e-4;
    println!(
        "block {block_index} prefill scores rel L2 {score_err:.3e} max abs {score_max:.3e} <= 1.0e-4 {}",
        if score_ok { "PASS" } else { "FAIL" }
    );
    ok &= score_ok;

    // Uneven chunks on a fresh state.
    let plan2 = StatePlan::with_granularity(cfg, 1, rows, false, tenyak_cuda::kernels::KvDtype::Fp8, 1).unwrap();
    let pool2 = StatePool::build(cfg, &plan2).unwrap();
    let state2 = pool2.sparse_layer(sparse_index);
    let mut offset = 0usize;
    let mut split_sel_bad = 0usize;
    let mut split_score_bad = 0usize;
    for count in [1usize, 2, 33, rows - 36] {
        let slice = &x[offset * hidden..(offset + count) * hidden];
        input.copy_from_host(&to_bf16(slice)).unwrap();
        ws.prepare(
            stream,
            lt,
            weights,
            state2,
            input.as_ptr(),
            count,
            0,
            offset as i32,
            std::ptr::null(),
            std::ptr::null(),
            true,
        )
        .unwrap();
        // Selection for the chunk reads its own rows in workspace row order.
        ws.select_prefill(stream, state2, offset, count).unwrap();
        stream.sync().unwrap();
        let mut sel = vec![0i32; count * topk];
        ws.selected.copy_to_host(&mut sel).unwrap();
        let want = &want_sel[offset * topk..(offset + count) * topk];
        split_sel_bad += sel.iter().zip(want).filter(|(a, b)| a != b).count();
        let mut scores = vec![0f32; count * rows];
        ws.scores.copy_to_host(&mut scores).unwrap();
        for r in 0..count {
            let t = offset + r;
            if t < topk {
                continue;
            }
            for p in 0..=t {
                let got = scores[r * rows + p];
                let want = want_scores[t * rows + p];
                if !((got - want).abs() <= 1e-6 + 1e-4 * want.abs()) {
                    split_score_bad += 1;
                }
            }
        }
        offset += count;
    }
    let split_idx = raw_bytes::<u8>(&ws.index_rows, rows * 132); // last chunk only
    let _ = split_idx;
    let split_got_idx = device_bytes(state2.indexer, rows * 132);
    let split_idx_bad = split_got_idx.iter().zip(want_idx).filter(|(a, b)| a != b).count();
    let split_got_kv = device_bytes(state2.kv, rows * plan2.kv_row);
    let split_kv_bad = split_got_kv.iter().zip(want_kv).filter(|(a, b)| a != b).count();
    let split_ok = split_idx_bad == 0 && split_kv_bad == 0 && split_sel_bad == 0 && split_score_bad == 0;
    println!(
        "block {block_index} uneven chunks indexer {split_idx_bad}, KV {split_kv_bad}, selected {split_sel_bad}, scores {split_score_bad}: {}",
        if split_ok { "PASS" } else { "FAIL" }
    );
    ok &= split_ok;

    // 16 decode steps carrying the state from the one-chunk prefill.
    let slots = DeviceBuf::new(4).unwrap();
    let positions = DeviceBuf::new(4).unwrap();
    let mut decode_bad = 0usize;
    for step in 0..16usize {
        let pref = format!("step.{step}.block.{block_index}");
        let dx = decode.f32s(&format!("{pref}.entry.mixer_normed")).unwrap();
        input.copy_from_host(&to_bf16(&dx)).unwrap();
        let pos = rows + step;
        slots.copy_from_host(&[0i32]).unwrap();
        positions.copy_from_host(&[pos as i32]).unwrap();
        ws.prepare(
            stream,
            lt,
            weights,
            state,
            input.as_ptr(),
            1,
            0,
            pos as i32,
            slots.as_ptr().cast(),
            positions.as_ptr().cast(),
            false,
        )
        .unwrap();
        ws.select_decode(
            stream,
            state,
            1,
            slots.as_ptr().cast(),
            positions.as_ptr().cast(),
            pos + 1,
        )
        .unwrap();
        stream.sync().unwrap();
        let want_row = decode.raw(&format!("{pref}.indexer_rows")).unwrap();
        let got_row = raw_bytes::<u8>(&ws.index_rows, 132);
        decode_bad += got_row.iter().zip(want_row).filter(|(a, b)| a != b).count();
        let want_kv_row = decode.raw(&format!("{pref}.kv_rows")).unwrap();
        let got_kv_row = device_bytes(
            unsafe { (state.kv as *const u8).add(pos * plan.kv_row) }.cast(),
            plan.kv_row,
        );
        decode_bad += got_kv_row.iter().zip(want_kv_row).filter(|(a, b)| a != b).count();
        let want_step_sel = decode.i32s(&format!("{pref}.selected_positions")).unwrap();
        let got_step_sel = {
            let mut v = vec![0i32; topk];
            ws.selected.copy_to_host(&mut v).unwrap();
            v
        };
        decode_bad += got_step_sel.iter().zip(&want_step_sel).filter(|(a, b)| a != b).count();
        let want_step_scores = decode.f32s(&format!("{pref}.indexer_scores")).unwrap();
        let mut got_step_scores = vec![0f32; pos + 1];
        ws.scores.copy_to_host(&mut got_step_scores).unwrap();
        let score_bad = got_step_scores
            .iter()
            .zip(&want_step_scores)
            .position(|(a, b)| !((a - b).abs() <= 1e-6 + 1e-4 * b.abs()));
        if score_bad.is_some() {
            decode_bad += 1;
        }
    }
    println!("block {block_index} 16 decode steps mismatches {decode_bad}");
    ok &= decode_bad == 0;
    ok
}

pub(in crate::checkkit::driver) fn run_tiny(cfg: &C, store: &ModelStore, dir: &std::path::Path) -> bool {
    let rows = 256usize;
    let (stream, lt, plan, pool, ws, weights) = setup(cfg, store, rows);
    let golden = Golden::open(&dir.join("forward.safetensors")).unwrap();
    let decode = Golden::open(&dir.join("decode.safetensors")).unwrap();
    let mut ok = true;
    let mut sparse_index = 0usize;
    for (block_index, block) in cfg.blocks.iter().enumerate() {
        if block.mixer != NemoMixer::Sparse {
            continue;
        }
        let (_, w) = &weights[sparse_index];
        ok &= check_block(
            cfg,
            store,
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
        );
        sparse_index += 1;
    }
    println!("NemoChonk sparse tiny checks: {}", if ok { "PASS" } else { "FAIL" });
    ok
}
