//! End-to-end teacher-forced and slot-isolation checks for the NemoChonk trunk.

use std::path::Path;

use crate::{checkkit, golden::Golden};
use tenyak_cuda::bf16_to_f32;
use tenyak_model::nemochonk::NemoConfig;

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
            ok &= matches;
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
        ok &= worst <= 0.04 && greedy == want_greedy.len();
    }
    engine.free_sequence(slot);
    engine.set_capture(false);
    for split in [&[17, 83, ids.len()][..], &[1][..]] {
        let slot = engine.new_sequence().unwrap();
        let mut start = 0;
        let mut sizes = split.iter().copied().cycle();
        let mut final_rows = Vec::new();
        while start < ids.len() {
            let end = (start + sizes.next().unwrap()).min(ids.len());
            final_rows = engine.forward(slot, &ids[start..end]).unwrap();
            start = end;
        }
        engine.free_sequence(slot);
        let error = relative_l2(&final_rows[final_rows.len() - cfg.vocab..], &last);
        ok &= error <= 0.02;
        println!(
            "NemoChonk trunk prefill {split:?} vs whole final logits rel L2 {error:.3e} <= 2.0e-2"
        );
    }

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
