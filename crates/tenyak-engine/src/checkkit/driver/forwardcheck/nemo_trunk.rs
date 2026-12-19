//! End-to-end teacher-forced and slot-isolation checks for the NemoChonk trunk.

use std::{collections::HashMap, ffi::c_void, path::Path};

use crate::{checkkit, golden::Golden, Engine, ModelRunner};
use tenyak_cuda::{bf16_to_f32, testutil::to_bf16};
use tenyak_model::nemochonk::{NemoConfig, NemoFfn, NemoMixer};

use super::nemo_gdp::relative_l2;

fn tokens(golden: &Golden, name: &str) -> Vec<u32> {
    golden
        .ints(name)
        .unwrap()
        .into_iter()
        .map(|v| u32::try_from(v).unwrap())
        .collect()
}

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.iter()
        .map(|v| v.to_bits())
        .eq(b.iter().map(|v| v.to_bits()))
}

pub(super) fn tiny(cfg: &NemoConfig, model: &Path, dir: &Path) -> bool {
    let prefill = Golden::open(&dir.join("forward.safetensors")).unwrap();
    let decode = Golden::open(&dir.join("decode.safetensors")).unwrap();
    let ids = tokens(&prefill, "input_ids");
    let mut engine = checkkit::build(checkkit::options(
        model,
        ids.len(),
        5,
        ids.len() + 17,
        ids.len(),
    ))
    .unwrap();
    let slot = engine.new_sequence().unwrap();
    engine.set_capture(true);
    let mut ok = true;
    let mut last = Vec::new();
    for step in 0..=16 {
        let (want, prefix, tokens) = if step == 0 {
            (&prefill, String::new(), ids.clone())
        } else {
            let prefix = format!("step.{}.", step - 1);
            let tok = tokens(&decode, &format!("{prefix}input_token"));
            (&decode, prefix, tok)
        };
        let out = engine.forward(slot, &tokens).unwrap();
        if step == 0 {
            last = out[out.len() - cfg.vocab..].to_vec();
        }
        let (captures, selected) = engine.take_captures();
        let mut worst: f64 = 0.0;
        for (name, got) in captures {
            let key = format!("{prefix}{name}");
            let oracle = want.f32s(&key).unwrap_or_else(|e| panic!("{key}: {e}"));
            let error = relative_l2(&got, &oracle);
            assert!(error.is_finite());
            worst = worst.max(error);
            println!("NemoChonk trunk {key}: rel L2 {error:.3e}");
        }
        for (name, got) in selected {
            let oracle = want.ints(&format!("{prefix}{name}")).unwrap();
            let matches = got == oracle;
            println!("NemoChonk trunk {prefix}{name}: exact {matches}");
        }
        let want_greedy = want.ints(&format!("{prefix}greedy_tokens")).unwrap();
        let greedy = out
            .chunks_exact(cfg.vocab)
            .zip(&want_greedy)
            .filter(|(row, gold)| u32::try_from(**gold).unwrap() == crate::pick::argmax(row))
            .count();
        println!(
            "NemoChonk trunk {prefix}logits: max capture rel L2 {worst:.3e}, greedy {greedy}/{}",
            want_greedy.len()
        );
    }
    engine.free_sequence(slot);
    for split in [&[17, 83, ids.len()][..], &[1][..]] {
        ok &= chunkcheck(&mut engine, cfg, &ids, split, &last);
    }
    ok &= oracle_replay(cfg, &mut engine, &prefill, &decode, &ids);
    engine.set_capture(false);

    let slots: Vec<_> = (0..5).map(|_| engine.new_sequence().unwrap()).collect();
    // Start with mixed parity to exercise both recurrent state banks in one launch.
    for (i, &slot) in slots.iter().enumerate() {
        let prefix = if i == 0 || i == 3 {
            &ids[..ids.len() - 1]
        } else {
            &ids[i..]
        };
        engine.forward(slot, prefix).unwrap();
    }
    let mut exact = true;
    let graph_base = engine.graph_stats();
    for step in 0..16 {
        let tok = ids[step + 1];
        let solo = engine.forward(slots[0], &[tok]).unwrap();
        let route = if step % 2 == 0 {
            [slots[2], slots[1], slots[3], slots[4]]
        } else {
            [slots[3], slots[2], slots[4], slots[1]]
        };
        let target = route.iter().position(|&s| s == slots[3]).unwrap();
        let mut batch = [ids[step + 4], ids[step + 5], ids[step + 6], ids[step + 7]];
        batch[target] = tok;
        let packed = engine.forward_batch(&batch, &route).unwrap();
        exact &= same_bits(&solo, &packed[target * cfg.vocab..(target + 1) * cfg.vocab]);
    }
    let graphs = engine.graph_stats().since(&graph_base);
    println!("NemoChonk trunk solo vs permuted four-slot decode bit-exact: {exact}, {graphs}");
    ok &= exact;
    println!(
        "NemoChonk whole tiny forwardcheck: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

// The replay feeds every block the oracle's own input streams and runs the
// runner's full block wiring.  Each block composes the operator checks that
// bound its pieces: two wide-residual reads and the mixer write (4e-3 each,
// nemo_residual.rs), the mixer itself (6e-3 for GDP, nemo_gdp.rs; 1/128 for
// sparse, nemo_sparse.rs), the FFN read and write (4e-3 each), and the dense /
// shared FFN or routed experts' output (1/128 in nemo_ffn.rs; the MoE sum of
// two independent 1/128 terms is bounded by twice that).
// Sum = 4e-3 + 6e-3 + 4e-3 + 4e-3 + 4e-3 + 4e-3 + 2/128 = 4.1625e-2, rounded
// up to 4.5e-2.  The final readout (4e-3) plus the head's f32 dot (1e-5) gives
// 4.01e-3, rounded up to 5e-3 for logits; the readout itself keeps 4e-3.
const BLOCK_STREAM_BOUND: f64 = 4.5e-2;
const FINAL_HIDDEN_BOUND: f64 = 4.0e-3;
const FINAL_LOGITS_BOUND: f64 = 5.0e-3;

fn oracle_block_input(
    g: &Golden,
    prefix: &str,
    cfg: &NemoConfig,
    block: usize,
    rows: usize,
) -> Vec<u16> {
    let h = cfg.hidden;
    if block == 0 {
        let embed = g.f32s(&format!("{prefix}embedding")).unwrap();
        assert_eq!(embed.len(), rows * h);
        let bits = to_bf16(&embed);
        let mut out = Vec::with_capacity(rows * 3 * h);
        for r in 0..rows {
            for _ in 0..3 {
                out.extend_from_slice(&bits[r * h..(r + 1) * h]);
            }
        }
        out
    } else {
        let prev = &cfg.blocks[block - 1];
        let kind = if prev.ffn.is_some() {
            "streams_after_ffn"
        } else {
            "streams_after_mixer"
        };
        let v = g
            .f32s(&format!("{prefix}block.{}.{kind}", block - 1))
            .unwrap();
        assert_eq!(v.len(), rows * 3 * h);
        to_bf16(&v)
    }
}

fn mixer_bank(cfg: &NemoConfig, block: usize) -> usize {
    let mixer = cfg.blocks[block].mixer;
    cfg.blocks[..block]
        .iter()
        .filter(|b| b.mixer == mixer)
        .count()
}

/// Exact selected positions, except that positions whose oracle score is tied
/// with the cut (within the fork's rounding tolerance) may swap, as SPEC.md says.
fn selected_ok(
    cfg: &NemoConfig,
    rows: usize,
    prefill: bool,
    width: usize,
    scores: &[f32],
    want: &[i32],
    got: &[i32],
) -> (bool, usize, usize) {
    let topk = cfg.index_topk;
    assert_eq!(want.len(), rows * topk);
    assert_eq!(got.len(), rows * topk);
    let mut tie_diffs = 0usize;
    let mut bad_rows = 0usize;
    for r in 0..rows {
        let w = &want[r * topk..(r + 1) * topk];
        let g = &got[r * topk..(r + 1) * topk];
        if w == g {
            continue;
        }
        let vis = if prefill { r + 1 } else { width };
        if vis <= topk {
            bad_rows += 1;
            continue;
        }
        let mut ok = true;
        let mut w_seen = vec![false; vis];
        let mut g_seen = vec![false; vis];
        for &p in w {
            if p < 0 || p as usize >= vis || w_seen[p as usize] {
                ok = false;
                break;
            }
            w_seen[p as usize] = true;
        }
        if ok {
            for &p in g {
                if p < 0 || p as usize >= vis || g_seen[p as usize] {
                    ok = false;
                    break;
                }
                g_seen[p as usize] = true;
            }
        }
        if !ok {
            bad_rows += 1;
            continue;
        }
        let row = &scores[r * width..r * width + vis];
        let mut row_max = 0f64;
        for &s in row {
            let s = f64::from(s);
            if !s.is_finite() {
                ok = false;
                break;
            }
            row_max = row_max.max(s.abs());
        }
        if !ok {
            bad_rows += 1;
            continue;
        }
        let cut = w
            .iter()
            .map(|&p| f64::from(scores[r * width + p as usize]))
            .fold(f64::INFINITY, f64::min);
        let tol = 1e-5 * row_max.max(1e-3);
        for p in 0..vis {
            if w_seen[p] != g_seen[p] {
                let s = f64::from(row[p]);
                if (s - cut).abs() > tol {
                    ok = false;
                    break;
                }
                tie_diffs += 1;
            }
        }
        if !ok {
            bad_rows += 1;
        }
    }
    (bad_rows == 0, tie_diffs, bad_rows)
}

fn oracle_replay(
    cfg: &NemoConfig,
    engine: &mut Engine,
    prefill: &Golden,
    decode: &Golden,
    ids: &[u32],
) -> bool {
    let prompt_len = ids.len();
    let slot = engine.new_sequence().unwrap();
    let mut ok = true;
    let mut worst_blocks = vec![0f64; cfg.blocks.len()];
    let mut bad_blocks = vec![0usize; cfg.blocks.len()];
    let (mut sel_rows, mut tie_diffs, mut sel_bad) = (0usize, 0usize, 0usize);
    let (mut worst_hidden, mut worst_logits, mut greedy_bad, mut greedy_rows) =
        (0f64, 0f64, 0usize, 0usize);
    for step in 0..=16usize {
        let (g, prefix, rows, pos, is_prefill) = if step == 0 {
            (prefill, String::new(), prompt_len, 0usize, true)
        } else {
            (
                decode,
                format!("step.{}.", step - 1),
                1usize,
                prompt_len + step - 1,
                false,
            )
        };
        for i in 0..cfg.blocks.len() {
                let input = oracle_block_input(g, &prefix, cfg, i, rows);
            let bank = mixer_bank(cfg, i);
            nemo(engine).state.set_live_bank(slot, step % 2);
            let res = {
                let runner = nemo(engine);
                runner
                    .replay_block(&engine.rt, i, bank, slot, pos, &input, is_prefill, false)
                    .unwrap()
            };
            let mid_want = g
                .f32s(&format!("{prefix}block.{i}.streams_after_mixer"))
                .unwrap();
            let check = |got: &[f32], want: &[f32]| -> (f64, bool) {
                let err = relative_l2(got, want);
                let finite = got.iter().all(|v| v.is_finite()) && err.is_finite();
                (err, finite)
            };
            let (e_mid, f_mid) = check(&res.streams_after_mixer, &mid_want);
            worst_blocks[i] = worst_blocks[i].max(e_mid);
            if !f_mid || e_mid > BLOCK_STREAM_BOUND {
                bad_blocks[i] += 1;
                ok = false;
                println!(
                    "NemoChonk tiny replay {prefix}block {i} streams_after_mixer rel L2 {e_mid:.3e} > {BLOCK_STREAM_BOUND:.1e} (finite {f_mid})"
                );
            }
            if let Some(after) = res.streams_after_ffn {
                let want = g
                    .f32s(&format!("{prefix}block.{i}.streams_after_ffn"))
                    .unwrap();
                let (e, f) = check(&after, &want);
                worst_blocks[i] = worst_blocks[i].max(e);
                if !f || e > BLOCK_STREAM_BOUND {
                    bad_blocks[i] += 1;
                    ok = false;
                    println!(
                        "NemoChonk tiny replay {prefix}block {i} streams_after_ffn rel L2 {e:.3e} > {BLOCK_STREAM_BOUND:.1e} (finite {f})"
                    );
                }
            }
            if cfg.blocks[i].mixer == NemoMixer::Sparse {
                let got_sel = res.selected.unwrap();
                let want_sel = g
                    .i32s(&format!("{prefix}block.{i}.selected_positions"))
                    .unwrap();
                let key = format!("{prefix}block.{i}.indexer_scores");
                let scores = g.f32s(&key).unwrap();
                let width = g.shape(&key).unwrap()[1];
                let (good, ties, bad) = selected_ok(
                    cfg,
                    rows,
                    is_prefill,
                    width,
                    &scores,
                    &want_sel,
                    &got_sel,
                );
                sel_rows += rows;
                tie_diffs += ties;
                sel_bad += bad;
                if !good {
                    ok = false;
                    println!(
                        "NemoChonk tiny replay {prefix}block {i} selected positions: {bad} rows differ away from the cut"
                    );
                }
            }
        }
        let last = cfg.blocks.len() - 1;
        let kind = if cfg.blocks[last].ffn.is_some() {
            "streams_after_ffn"
        } else {
            "streams_after_mixer"
        };
        let last_streams = to_bf16(
            &g.f32s(&format!("{prefix}block.{last}.{kind}"))
                .unwrap(),
        );
        let (hidden, logits) = {
            let runner = nemo(engine);
            runner.replay_tail(&engine.rt, &last_streams, rows).unwrap()
        };
        let want_h = g.f32s(&format!("{prefix}final_hidden")).unwrap();
        let want_l = g.f32s(&format!("{prefix}logits")).unwrap();
        let eh = relative_l2(&hidden, &want_h);
        let el = relative_l2(&logits, &want_l);
        let fh = hidden.iter().all(|v| v.is_finite()) && eh.is_finite();
        let fl = logits.iter().all(|v| v.is_finite()) && el.is_finite();
        worst_hidden = worst_hidden.max(eh);
        worst_logits = worst_logits.max(el);
        if !fh || eh > FINAL_HIDDEN_BOUND {
            ok = false;
            println!(
                "NemoChonk tiny replay {prefix}final_hidden rel L2 {eh:.3e} > {FINAL_HIDDEN_BOUND:.1e}"
            );
        }
        if !fl || el > FINAL_LOGITS_BOUND {
            ok = false;
            println!(
                "NemoChonk tiny replay {prefix}logits rel L2 {el:.3e} > {FINAL_LOGITS_BOUND:.1e}"
            );
        }
        let want_greedy = g.ints(&format!("{prefix}greedy_tokens")).unwrap();
        assert_eq!(want_greedy.len(), rows);
        for (r, row) in logits.chunks_exact(cfg.vocab).enumerate() {
            greedy_rows += 1;
            let want = u32::try_from(want_greedy[r]).unwrap();
            if crate::pick::argmax(row) != want {
                greedy_bad += 1;
                ok = false;
                println!(
                    "NemoChonk tiny replay {prefix}row {r} greedy {} != {want}",
                    crate::pick::argmax(row)
                );
            }
        }
    }
    engine.free_sequence(slot);
    for (i, &worst) in worst_blocks.iter().enumerate() {
        let pass = bad_blocks[i] == 0;
        ok &= pass;
        println!(
            "NemoChonk tiny replay block {i}: max output streams rel L2 {worst:.3e} <= {BLOCK_STREAM_BOUND:.1e} {}",
            if pass { "PASS" } else { "FAIL" }
        );
    }
    println!(
        "NemoChonk tiny replay selected positions: {sel_rows} rows checked, {tie_diffs} tie entries allowed, {sel_bad} bad rows: {}",
        if sel_bad == 0 { "PASS" } else { "FAIL" }
    );
    println!(
        "NemoChonk tiny replay final readout/head: hidden max rel L2 {worst_hidden:.3e} <= {FINAL_HIDDEN_BOUND:.1e}, logits {worst_logits:.3e} <= {FINAL_LOGITS_BOUND:.1e}, greedy {}/{} exact: {}",
        greedy_rows - greedy_bad,
        greedy_rows,
        if greedy_bad == 0 && worst_hidden <= FINAL_HIDDEN_BOUND && worst_logits <= FINAL_LOGITS_BOUND {
            "PASS"
        } else {
            "FAIL"
        }
    );

    // Negative control: the same replay of one MoE block with the router and
    // experts fed the post-mixer read instead of the block-entry shortcut read.
    let m = cfg
        .blocks
        .iter()
        .position(|b| b.ffn == Some(NemoFfn::Moe))
        .unwrap();
    let input = oracle_block_input(prefill, "", cfg, m, prompt_len);
    let bank = mixer_bank(cfg, m);
    let neg_slot = engine.new_sequence().unwrap();
    let bad = {
        let runner = nemo(engine);
        runner
            .replay_block(&engine.rt, m, bank, neg_slot, 0, &input, true, true)
            .unwrap()
    };
    let want = prefill
        .f32s(&format!("block.{m}.streams_after_ffn"))
        .unwrap();
    let got = bad.streams_after_ffn.unwrap();
    let delta = relative_l2(&got, &want);
    let finite = got.iter().all(|v| v.is_finite());
    let found = finite && delta.is_finite() && delta > BLOCK_STREAM_BOUND;
    engine.free_sequence(neg_slot);
    println!(
        "NemoChonk tiny replay negative control (block {m} router/experts fed post-mixer read): rel L2 {delta:.3e} > {BLOCK_STREAM_BOUND:.1e}: {}",
        if found { "DETECTED" } else { "MISSED" }
    );
    ok &= found;
    ok
}

fn read_device<T: Copy + Default>(ptr: *const c_void, count: usize) -> Vec<T> {
    let mut out = vec![T::default(); count];
    let rc = unsafe {
        tenyak_cuda::device_to_host(out.as_mut_ptr().cast(), ptr, count * size_of::<T>())
    };
    assert_eq!(rc, 0);
    out
}

fn nemo(engine: &Engine) -> &crate::arch::nemochonk::runner::NemoRunner {
    let ModelRunner::Nemo(runner) = &engine.runner else {
        unreachable!()
    };
    runner
}

fn chunkcheck(
    engine: &mut Engine,
    cfg: &NemoConfig,
    ids: &[u32],
    split: &[usize],
    last: &[f32],
) -> bool {
    let live = engine.new_sequence().unwrap();
    let scratch = engine.new_sequence().unwrap();
    let mut captured: HashMap<String, Vec<f32>> = HashMap::new();
    let mut offset = 0;
    for count in split.iter().copied().cycle() {
        let end = (offset + count).min(ids.len());
        let logits = engine.forward(live, &ids[offset..end]).unwrap();
        for (name, v) in engine.take_captures().0 {
            if name.ends_with(".entry.mixer_normed") || name.ends_with(".mixer_out") {
                captured.entry(name).or_default().extend(v);
            }
        }
        offset = end;
        if offset == ids.len() {
            let error = relative_l2(&logits[logits.len() - cfg.vocab..], last);
            println!("NemoChonk free-running {split:?} vs whole final logits rel L2 {error:.3e}");
            break;
        }
    }
    let runner = nemo(engine);
    let state = &runner.state;
    let (mut gdp, mut sparse) = (0, 0);
    // BF16 stores in the GDP recurrence and sparse softmax can differ at the
    // rounding boundary. The operator checks put those changes under 7e-4
    // on this fixture, including the final state. Allow 2e-3 relative L2.
    const BOUND: f64 = 2e-3;
    let mut ok = true;
    for (i, block) in cfg.blocks.iter().enumerate() {
        let bank = match block.mixer {
            NemoMixer::Gdp => {
                let i = gdp;
                gdp += 1;
                i
            }
            NemoMixer::Sparse => {
                let i = sparse;
                sparse += 1;
                i
            }
        };
        let input = to_bf16(&captured[&format!("block.{i}.entry.mixer_normed")]);
        let expected = &captured[&format!("block.{i}.mixer_out")];
        state.set_live_bank(scratch, 0);
        let whole = runner
            .replay_mixer(&engine.rt, i, bank, scratch, 0, &input, true)
            .unwrap();
        let error = relative_l2(&whole, expected);
        let state_ok = match block.mixer {
            NemoMixer::Gdp => {
                let live_bank = state.live_bank(live);
                let rec = |slot| {
                    read_device::<f32>(if slot == live {
                        state.gdp_bank(bank, slot, live_bank)
                    } else {
                        state.gdp_bank(bank, slot, 1)
                    }, NemoConfig::GDP_STATE_BYTES / 4)
                };
                let hist = |slot| {
                    engine.rt.download_bf16(
                        if slot == live {
                            state.conv_bank(bank, slot, live_bank)
                        } else {
                            state.conv_bank(bank, slot, 1)
                        },
                        NemoConfig::CONV_STATE_BYTES / 2,
                    )
                };
                let rec_error = relative_l2(&rec(live), &rec(scratch));
                let hist_error = relative_l2(&hist(live), &hist(scratch));
                println!("  block {i} GDP state rel L2 {rec_error:.3e}, conv history rel L2 {hist_error:.3e}");
                rec_error <= BOUND && hist_error <= BOUND
            }
            NemoMixer::Sparse => {
                let a = state.sparse_state(bank, live);
                let b = state.sparse_state(bank, scratch);
                let equal = |x, y, stride| {
                    read_device::<u8>(x, ids.len() * stride)
                        == read_device::<u8>(y, ids.len() * stride)
                };
                let kv_ok = if a.kv.is_null() {
                    equal(a.k, b.k, a.kv_row) && equal(a.v, b.v, a.kv_row)
                } else {
                    equal(a.kv, b.kv, a.kv_row)
                };
                let idx_ok = equal(a.indexer, b.indexer, a.index_row);
                println!("  block {i} KV exact {kv_ok}, indexer exact {idx_ok}");
                kv_ok && idx_ok
            }
        };
        let pass = error <= BOUND && state_ok;
        println!("NemoChonk teacher-forced {split:?} block {i}: output rel L2 {error:.3e} <= {BOUND:.1e}, state {state_ok}: {}", if pass { "PASS" } else { "FAIL" });
        ok &= pass;
    }
    if split.len() > 1 {
        ok &= chunk_controls(engine, cfg, scratch, &captured, BOUND);
    }
    engine.free_sequence(live);
    engine.free_sequence(scratch);
    ok
}

fn chunk_controls(
    engine: &Engine,
    cfg: &NemoConfig,
    slot: usize,
    captured: &HashMap<String, Vec<f32>>,
    bound: f64,
) -> bool {
    let runner = nemo(engine);
    let state = &runner.state;
    let sparse = cfg.attention_layers().next().unwrap();
    let gdp = cfg
        .blocks
        .iter()
        .position(|b| b.mixer == NemoMixer::Gdp)
        .unwrap();
    let width = cfg.hidden;
    let rt = &engine.rt;
    let zero = |p, n| tenyak_cuda::memset(p, 0, n).unwrap();
    let copy = |dst, src, n| tenyak_cuda::memcpy_async(dst, src, n, tenyak_cuda::MEMCPY_DEVICE_TO_DEVICE, &rt.stream).unwrap();
    let mut ok = true;
    for (i, fault) in [
        (gdp, "lost conv history"),
        (gdp, "wrong GDP bank"),
        (sparse, "KV row one position late"),
    ] {
        let input = to_bf16(&captured[&format!("block.{i}.entry.mixer_normed")]);
        let boundary = 17;
        let rows = 64;
        let prefix = &input[..boundary * width];
        let tail = &input[boundary * width..rows * width];
        let reset = || {
            if i == gdp {
                for bank in 0..2 {
                    zero(state.conv_bank(0, slot, bank), NemoConfig::CONV_STATE_BYTES);
                    zero(state.gdp_bank(0, slot, bank), NemoConfig::GDP_STATE_BYTES);
                }
                state.set_live_bank(slot, 0);
            }
        };
        let run_prefix = || {
            runner
                .replay_mixer(rt, i, 0, slot, 0, prefix, true)
                .unwrap();
            if i == gdp {
                state.set_live_bank(slot, 1);
            }
        };
        reset();
        run_prefix();
        let want = runner
            .replay_mixer(rt, i, 0, slot, boundary, tail, true)
            .unwrap();
        reset();
        run_prefix();
        match fault {
            "lost conv history" => zero(state.conv_bank(0, slot, 1), NemoConfig::CONV_STATE_BYTES),
            "wrong GDP bank" => copy(
                state.gdp_bank(0, slot, 1),
                state.gdp_bank(0, slot, 0),
                NemoConfig::GDP_STATE_BYTES,
            ),
            _ => {
                let k = state.sparse_state(0, slot);
                for bank in [k.kv, k.k, k.v].into_iter().filter(|p| !p.is_null()) {
                    let prev = bank.wrapping_byte_add((boundary - 1) * k.kv_row);
                    copy(bank.wrapping_byte_add(boundary * k.kv_row), prev, k.kv_row);
                    tenyak_cuda::memset_async(prev, 0, k.kv_row, &rt.stream).unwrap();
                }
            }
        }
        let bad = runner
            .replay_mixer(rt, i, 0, slot, boundary, tail, true)
            .unwrap();
        let delta = relative_l2(&bad, &want);
        let found = delta.is_finite() && delta > 4.0 * bound;
        println!(
            "NemoChonk chunk negative control {fault}: rel L2 {delta:.3e} > {:.1e}: {}",
            4.0 * bound,
            if found { "DETECTED" } else { "MISSED" }
        );
        ok &= found;
    }
    ok
}

fn raw_bf16(g: &Golden, name: &str) -> Vec<f32> {
    g.raw(name)
        .unwrap()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|b| bf16_to_f32(u16::from_le_bytes(*b)))
        .collect()
}

pub(super) fn real(cfg: &NemoConfig, model: &Path, dir: &Path) -> bool {
    let sibling = dir.parent().unwrap().join(if dir.ends_with("real2") {
        "real"
    } else {
        "real2"
    });
    let mut engine = checkkit::build(checkkit::options(model, 8192, 1, 6000, 1)).unwrap();
    engine.set_capture(true);
    let crate::ModelRunner::Nemo(runner) = &mut engine.runner else {
        unreachable!()
    };
    runner.capture_stream_tail = true;
    let mut ok = true;
    for prompt in ["text600", "text6000"] {
        let ids: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join(format!("{prompt}.json"))).unwrap())
                .unwrap();
        let ids: Vec<u32> = ids["prompt_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_u64().unwrap() as u32)
            .collect();
        let a = Golden::open(&dir.join(format!("{prompt}.safetensors"))).unwrap();
        let b = Golden::open(&sibling.join(format!("{prompt}.safetensors"))).unwrap();
        let slot = engine.new_sequence().unwrap();
        let logits = engine.forward(slot, &ids).unwrap();
        let (capture, _) = engine.take_captures();
        engine.free_sequence(slot);
        let mut cases: Vec<(String, f64, f64, f64)> = Vec::new();
        for (i, block) in cfg.blocks.iter().enumerate() {
            let kind = if block.ffn.is_none() { "mixer" } else { "ffn" };
            let name = format!("block.{i}.streams_after_{kind}");
            let (k, values) = capture
                .iter()
                .find(|(key, _)| key == &name)
                .expect("block streams");
            let key = format!("call0.block{i}.out.0");
            let x = raw_bf16(&a, &key);
            let y = raw_bf16(&b, &key);
            let width = cfg.hidden * NemoConfig::STREAMS;
            let tail = |v: &[f32]| v[v.len() - width..].to_vec();
            let got = tail(values);
            let x = tail(&x);
            let y = tail(&y);
            cases.push((
                k.to_string(),
                relative_l2(&got, &x),
                relative_l2(&got, &y),
                relative_l2(&x, &y),
            ));
        }
        let x = a.f32s("call0.logits").unwrap();
        let y = b.f32s("call0.logits").unwrap();
        cases.push((
            "logits".to_string(),
            relative_l2(&logits, &x),
            relative_l2(&logits, &y),
            relative_l2(&x, &y),
        ));
        // A and B are two runs of the same fork, so A/B is the reference's own
        // spread; our known FP8 expert inputs add to it.  Require our closer of
        // the two to be within 2x the prompt's largest A/B value for every
        // block and for the logits.
        let max_ab = cases
            .iter()
            .map(|&(_, _, _, ab)| ab)
            .filter(|ab| ab.is_finite())
            .fold(0f64, f64::max);
        let limit = 2.0 * max_ab;
        let all_finite = cases
            .iter()
            .all(|&(_, da, db, ab)| da.is_finite() && db.is_finite() && ab.is_finite());
        for (k, da, db, ab) in &cases {
            let pass = da.min(*db) <= limit;
            ok &= pass && all_finite;
            println!(
                "NemoChonk {prompt} {k:27} last row rel L2 ours/A {da:.3e} ours/B {db:.3e} A/B {ab:.3e} min/2AB {}",
                if pass { "PASS" } else { "FAIL" }
            );
        }
        println!(
            "NemoChonk {prompt} ratio bound: max A/B {max_ab:.3e}, 2x {limit:.3e}, all finite {all_finite}: {}",
            if all_finite && cases.iter().all(|&(_, da, db, _)| da.min(db) <= limit) {
                "PASS"
            } else {
                "FAIL"
            }
        );
    }
    ok
}
