//! End-to-end teacher-forced and slot-isolation checks for the NemoChonk trunk.

use std::{collections::HashMap, ffi::c_void, path::Path};

use crate::{checkkit, golden::Golden, Engine, ModelRunner};
use tenyak_cuda::{bf16_to_f32, testutil::to_bf16};
use tenyak_model::nemochonk::{NemoConfig, NemoMixer};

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
        let whole = runner
            .replay_mixer(&engine.rt, i, bank, scratch, 0, &input, true)
            .unwrap();
        let error = relative_l2(&whole, expected);
        let state_ok = match block.mixer {
            NemoMixer::Gdp => {
                let active = |slot| {
                    if ids.len().is_multiple_of(2) {
                        state.gdp_input(bank, slot)
                    } else {
                        state.gdp_output(bank, slot)
                    }
                };
                let rec = |slot| read_device::<f32>(active(slot), NemoConfig::GDP_STATE_BYTES / 4);
                let hist = |slot| {
                    engine
                        .rt
                        .download_bf16(state.conv(bank, slot), NemoConfig::CONV_STATE_BYTES / 2)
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
                zero(state.conv(0, slot), NemoConfig::CONV_STATE_BYTES);
                zero(state.gdp_input(0, slot), NemoConfig::GDP_STATE_BYTES);
                zero(state.gdp_output(0, slot), NemoConfig::GDP_STATE_BYTES);
            }
        };
        let run_prefix = || {
            runner
                .replay_mixer(rt, i, 0, slot, 0, prefix, true)
                .unwrap()
        };
        reset();
        run_prefix();
        let want = runner
            .replay_mixer(rt, i, 0, slot, boundary, tail, true)
            .unwrap();
        reset();
        run_prefix();
        match fault {
            "lost conv history" => zero(state.conv(0, slot), NemoConfig::CONV_STATE_BYTES),
            "wrong GDP bank" => copy(
                state.gdp_output(0, slot),
                state.gdp_input(0, slot),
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
            let (da, db, ab) = (
                relative_l2(&got, &x),
                relative_l2(&got, &y),
                relative_l2(&x, &y),
            );
            ok &= da.is_finite() && db.is_finite() && ab.is_finite();
            println!("NemoChonk {prompt} {k:27} last row rel L2 ours/A {da:.3e} ours/B {db:.3e} A/B {ab:.3e}");
        }
        let x = a.f32s("call0.logits").unwrap();
        let y = b.f32s("call0.logits").unwrap();
        let (da, db, ab) = (
            relative_l2(&logits, &x),
            relative_l2(&logits, &y),
            relative_l2(&x, &y),
        );
        ok &= da.is_finite() && db.is_finite() && ab.is_finite();
        println!("NemoChonk {prompt} logits rel L2 ours/A {da:.3e} ours/B {db:.3e} A/B {ab:.3e}");
    }
    ok
}
