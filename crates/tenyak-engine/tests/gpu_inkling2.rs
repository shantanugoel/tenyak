//! The tiny-Inkling GPU tests (the tracked `tools/oracle/tiny-inkling2`
//! checkpoint): DSpark against its oracle, the decode wraparound / prefix-graph
//! path, and the fp8 KV cache.  Run by the gate's `fast` stage under its lease;
//! a missing fixture fails.  The real-checkpoint cases are in `gpu_inkling2_real.rs`.

mod common;

use common::{repo_root, require, verify_dspark_case, GPU_TEST_LOCK};
use tenyak_engine::{Engine, EngineOptions, KvDtype};
use tenyak_model::ModelArch;

fn build(model_dir: &std::path::Path, kv_pool: Option<usize>, dtype: KvDtype) -> Result<Engine, String> {
    Engine::build(&EngineOptions::new(model_dir, 128, 3, 1200, 16).kv_pool(kv_pool).kv_dtype(dtype).resolve()?)
}

#[test]
fn gpu_dspark_matches_oracle_tiny() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let tiny_model = repo_root().join("tools/oracle/tiny-inkling2");
    let tiny_ref = repo_root().join("tools/oracle/goldens/tiny-dspark/dspark_ref.safetensors");
    require(&tiny_model);
    require(&tiny_ref);
    verify_dspark_case(&tiny_model, &tiny_ref, "tiny-inkling2");
}

#[test]
fn gpu_tiny_inkling2_decode_wraparound_logscale_prefix_graph() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let model_dir = repo_root().join("tools/oracle/tiny-inkling2");
    require(&model_dir);
    let mut engine = build(&model_dir, None, KvDtype::Bf16).expect("tiny engine");
    assert_eq!(engine.arch(), ModelArch::Inkling2Loop);
    let v = engine.unpadded_vocab_size();
    assert_eq!(v, 320);

    // Build deterministic 1120 tokens in [0..v).
    let ids: Vec<u32> = (0..1120).map(|i| ((i * 73 + 19) % v) as u32).collect();

    // 1. Long prefill (> 1056 tokens) + multi-step decode exercising SWA ring wraparound
    //    (W = 32, ring_cap = 64), log-scaling (floor = 16), and CUDA graph capture/replay.
    let slot_a = engine.new_sequence().expect("slot_a");
    for chunk in ids[..1100].chunks(100) {
        let lg = engine.forward(slot_a, chunk).expect("chunk prefill");
        assert!(lg.iter().all(|x| x.is_finite()), "non-finite chunk logits");
    }
    assert_eq!(engine.seq_len(slot_a), 1100);
    for &tok in &ids[1100..1110] {
        let lg = engine.forward(slot_a, &[tok]).expect("decode step");
        assert_eq!(lg.len(), v);
        assert!(lg.iter().all(|x| x.is_finite()), "non-finite decode logits");
    }
    assert!(
        engine.graph_count() >= 1,
        "expected CUDA graph capture for T=1 decode"
    );
    engine.free_sequence(slot_a);

    // 2. Single-shot vs chunked prefill across ring_cap=64 wraparound (0..80, W=32, log floor=16).
    engine.set_capture(true);
    let slot_b = engine.new_sequence().expect("slot_b");
    let lg_single = engine.forward(slot_b, &ids[..80]).expect("single 80");
    let (cap_single, _) = engine.take_captures();

    let slot_c = engine.new_sequence().expect("slot_c");
    engine.forward(slot_c, &ids[..50]).expect("chunk 50");
    let _ = engine.take_captures();
    let lg_chunk = engine.forward(slot_c, &ids[50..80]).expect("chunk 30");
    let (cap_chunk, _) = engine.take_captures();
    engine.set_capture(false);

    // Verify attention & short-conv across the chunked SWA ring wraparound match single-shot:
    // v0 (SWA ring) and v1 (global + dynamic sconv + log-scale) stay < 1e-3 before cuBLASLt/W4A4
    // chunking noise causes discrete fouroversix_mae flips in deeper visits.
    for (name, c30) in &cap_chunk {
        let check = name == "v0.attn_in"
            || name == "v0.attn_out"
            || name == "v0.post_attn_sconv"
            || name == "v1.attn_out"
            || name == "v1.post_attn_sconv";
        if !check {
            continue;
        }
        let c80 = &cap_single
            .iter()
            .find(|(n, _)| n == name)
            .expect("single cap")
            .1;
        let w = c30.len() / 30;
        let s80 = &c80[50 * w..];
        let d = s80
            .iter()
            .zip(c30)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        if name.starts_with("v0.") {
            assert!(d < 1e-3, "wraparound {name} max_diff={d}");
        } else {
            // v1 is downstream of v0's NVFP4 MoE, where cuBLASLt chunking noise
            // can trigger a discrete fouroversix_mae scale flip in v0.moe_out.
            assert!(d < 5e-2, "wraparound {name} max_diff={d}");
        }
    }
    assert!(lg_single.iter().all(|x| x.is_finite()));
    assert!(lg_chunk.iter().all(|x| x.is_finite()));

    // 3. Test copy_prefix + copy_running (state fork) and verify identical next decode logits.
    let slot_d = engine.new_sequence().expect("slot_d");
    engine
        .copy_prefix(slot_c, slot_d, 80, 0)
        .expect("copy_prefix");
    engine.copy_running(slot_c, slot_d).expect("copy_running");
    engine.set_seq_len(slot_d, 80);
    let lg_c = engine.forward(slot_c, &[ids[80]]).expect("decode c");
    let lg_d = engine.forward(slot_d, &[ids[80]]).expect("decode d");
    let fork_diff = lg_c
        .iter()
        .zip(&lg_d)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert_eq!(
        fork_diff, 0.0,
        "forked state decode differed by {fork_diff}"
    );
}

/// Issue #62: the fp8 global KV cache end to end on the tiny model (hd 64, 2 kv heads:
/// 144-byte rows with 8 padding bytes).  Plumbing, not numerics (kvqcheck's Inkling arm
/// holds the kernels bit for bit): prefill across the SWA ring's wraparound and decode
/// under graphs stay finite, a forked slot decodes bit-identically, a pooled (paged)
/// cache gives the same logits as the dense one, the fp8 path really ran (the bf16
/// engine's logits differ), and NVFP4 is refused before any weight is opened.
#[test]
fn gpu_tiny_inkling2_fp8_kv() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let model_dir = repo_root().join("tools/oracle/tiny-inkling2");
    require(&model_dir);
    let err = match build(&model_dir, None, KvDtype::Nvfp4) {
        Ok(_) => panic!("nvfp4 KV must be refused for Inkling2"),
        Err(e) => e,
    };
    assert!(err.contains("bf16 and fp8"), "unexpected refusal: {err}");

    let ids: Vec<u32> = (0..1120).map(|i| ((i * 73 + 19) % 320) as u32).collect();
    // prefill 1100 tokens in chunks of 100 (ring wraparound), decode 10, fork, decode once more
    // on both: (last decode logits, the fork's logits, graphs captured)
    let drive = |kv_cache: Option<usize>, dtype: KvDtype| -> (Vec<f32>, Vec<f32>, usize) {
        let mut engine = build(&model_dir, kv_cache, dtype)
            .unwrap_or_else(|e| panic!("tiny engine ({}): {e}", dtype.name()));
        let slot = engine.new_sequence().expect("slot");
        for chunk in ids[..1100].chunks(100) {
            let lg = engine.forward(slot, chunk).expect("chunk prefill");
            assert!(lg.iter().all(|x| x.is_finite()), "non-finite prefill logits ({})", dtype.name());
        }
        let mut last = Vec::new();
        for &tok in &ids[1100..1110] {
            last = engine.forward(slot, &[tok]).expect("decode step");
            assert!(last.iter().all(|x| x.is_finite()), "non-finite decode logits ({})", dtype.name());
        }
        let graphs = engine.graph_count();
        let fork = engine.new_sequence().expect("fork slot");
        engine.copy_prefix(slot, fork, 1110, 0).expect("copy_prefix");
        engine.copy_running(slot, fork).expect("copy_running");
        engine.set_seq_len(fork, 1110);
        let a = engine.forward(slot, &[ids[1110]]).expect("decode on the original");
        let b = engine.forward(fork, &[ids[1110]]).expect("decode on the fork");
        assert_eq!(a, b, "a forked {} slot decodes differently", dtype.name());
        (last, a, graphs)
    };
    let (fp8_last, fp8_fork, graphs) = drive(None, KvDtype::Fp8);
    assert!(graphs >= 1, "expected CUDA graph capture for T=1 decode under fp8");
    let (paged_last, paged_fork, _) = drive(Some(64 << 20), KvDtype::Fp8);
    assert_eq!(fp8_last, paged_last, "a pooled fp8 cache gives other logits than a dense one");
    assert_eq!(fp8_fork, paged_fork, "a pooled fp8 cache gives other fork logits than a dense one");
    let (bf16_last, _, _) = drive(None, KvDtype::Bf16);
    assert_ne!(fp8_last, bf16_last, "fp8 and bf16 KV gave identical logits: the fp8 path did not run");
}
