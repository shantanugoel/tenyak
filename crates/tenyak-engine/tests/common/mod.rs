//! Shared by the GPU integration targets (`tests/gpu_*.rs`): the lock that
//! serialises them, the fixture guard, and the DSpark-vs-oracle comparison.
//! Every including target compiles all of it, hence the module-wide allow.
#![allow(dead_code)]

use std::os::raw::c_void;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use tenyak_cuda::{
    bf16_to_f32, f32_to_bf16, memcpy_async, memset, DeviceBuf, Stream, MEMCPY_HOST_TO_DEVICE,
};
use tenyak_engine::arch::inkling2::dspark::DsparkDrafter;
use tenyak_engine::golden::Golden;
use tenyak_model::{ModelConfig, ModelStore, StoreOptions, StorePolicy};

/// One GPU test at a time: the engine's tests share the device with each other
/// (and with whatever else holds a lease).
pub static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// A missing fixture fails the test.  Nothing in a GPU target may return early.
pub fn require(path: &Path) {
    assert!(
        path.exists(),
        "missing fixture {}: see tools/oracle/README.md and docs/DEVELOPING.md (\"Where data lives\")",
        path.display()
    );
}

pub fn compare_metrics(got: &[f32], want: &[f32]) -> (f64, f64, f32) {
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

pub fn verify_dspark_case(model_dir: &Path, ref_path: &Path, label: &str) {
    let mcfg = ModelConfig::from_dir(model_dir).expect("model config");
    let text_cfg = mcfg.as_inkling2().expect("inkling2 text config");
    let mtp_cfg = mcfg.mtp.as_ref().expect("inkling2 mtp config");

    let policy = StorePolicy::from_config(&mcfg, true);
    let store = Arc::new(
        ModelStore::open_with_policy(model_dir, policy, StoreOptions { include_mtp: true })
            .expect("open store with mtp"),
    );

    let g = Golden::open(ref_path).expect("open dspark_ref.safetensors");
    let taps_f32 = g.f32s("taps").expect("taps");
    let anchor_tok = g.ints("anchor_token").expect("anchor_token")[0] as u32;
    let anchor_pos = g.ints("anchor_pos").expect("anchor_pos")[0] as usize;
    let want_tokens: Vec<u32> = g
        .ints("draft_tokens")
        .expect("draft_tokens")
        .into_iter()
        .map(|x| x as u32)
        .collect();
    let want_logits = g.f32s("step_logits").expect("step_logits");

    let ntaps = mtp_cfg.target_layer_ids.len();
    let h = mtp_cfg.hidden_size;
    let t_len = taps_f32.len() / (ntaps * h);
    assert_eq!(taps_f32.len(), t_len * ntaps * h);

    let stream = Stream::new().expect("stream");
    let mut drafter = DsparkDrafter::load(
        store,
        text_cfg,
        mtp_cfg,
        1,
        t_len + 64,
        t_len.max(64),
        false,
        tenyak_cuda::kernels::KvDtype::Bf16,
        &stream,
    )
    .expect("load DsparkDrafter");

    let taps_bf16: Vec<u16> = taps_f32.iter().map(|&v| f32_to_bf16(v)).collect();
    memcpy_async(
        drafter.tap_buf(),
        taps_bf16.as_ptr() as *const c_void,
        taps_bf16.len() * 2,
        MEMCPY_HOST_TO_DEVICE,
        &stream,
    )
    .expect("upload taps");

    let pos_host: Vec<i32> = (0..t_len as i32).collect();
    let slot_host = vec![0i32; t_len];
    let pos_dev = DeviceBuf::new(t_len * 4).expect("pos_dev");
    let slot_dev = DeviceBuf::new(t_len * 4).expect("slot_dev");
    pos_dev.copy_from_host(&pos_host).expect("pos h2d");
    slot_dev.copy_from_host(&slot_host).expect("slot h2d");

    drafter
        .ingest_taps(
            &stream,
            t_len,
            pos_dev.as_ptr() as *const i32,
            slot_dev.as_ptr() as *const i32,
            &[(0, t_len - 1)],
        )
        .expect("ingest_taps");
    stream.sync().expect("sync ingest");

    let gamma = drafter.gamma();
    assert_eq!(want_tokens.len(), gamma);
    let (got_tokens, got_logits) = drafter
        .draft_with_logits(&stream, 0, anchor_tok, anchor_pos, gamma)
        .expect("draft_with_logits");

    let (cos, rel_l2, max_abs) = compare_metrics(&got_logits, &want_logits);
    let want_frnn = g.f32s("f_rnn").expect("f_rnn");
    let mut frnn_bits = vec![0u16; h];
    drafter
        .f_rnn_for_test()
        .copy_to_host(&mut frnn_bits)
        .expect("f_rnn d2h");
    let got_frnn: Vec<f32> = frnn_bits.into_iter().map(bf16_to_f32).collect();
    let (f_cos, f_rel, f_max) = compare_metrics(&got_frnn, &want_frnn);
    eprintln!(
        "[{label}] dspark vs oracle: tokens={got_tokens:?} (want={want_tokens:?}), step_logits cos={cos:.6}, rel_l2={rel_l2:.6}, max_abs={max_abs:.6} | f_rnn cos={f_cos:.6}, rel_l2={f_rel:.6}, max_abs={f_max:.6}"
    );
    assert_eq!(got_tokens, want_tokens, "[{label}] draft_tokens mismatch");
    assert!(cos > 0.999, "[{label}] step_logits cos={cos}");
    assert!(rel_l2 < 0.03, "[{label}] step_logits rel_l2={rel_l2}");

    // Negative control 1: wrong anchor token must diverge.
    let wrong_anchor = (anchor_tok + 1) % (text_cfg.unpadded_vocab_size() as u32);
    let (bad_toks_anchor, bad_logits_anchor) = drafter
        .draft_with_logits(&stream, 0, wrong_anchor, anchor_pos, gamma)
        .expect("draft wrong anchor");
    let (bad_cos_a, bad_rel_a, _) = compare_metrics(&bad_logits_anchor, &want_logits);
    eprintln!(
        "[{label}] neg control (wrong anchor {wrong_anchor}): tokens={bad_toks_anchor:?}, cos={bad_cos_a:.6}, rel_l2={bad_rel_a:.6}"
    );
    assert!(
        bad_toks_anchor != want_tokens || bad_rel_a > 0.05,
        "[{label}] wrong anchor negative control did not diverge"
    );

    // Negative control 2: corrupted f_rnn must diverge.
    memset(drafter.f_rnn_for_test().as_ptr(), 0x42, h * 2).expect("corrupt f_rnn");
    let (bad_toks_frnn, bad_logits_frnn) = drafter
        .draft_with_logits(&stream, 0, anchor_tok, anchor_pos, gamma)
        .expect("draft corrupt f_rnn");
    let (bad_cos_f, bad_rel_f, _) = compare_metrics(&bad_logits_frnn, &want_logits);
    eprintln!(
        "[{label}] neg control (corrupt f_rnn): tokens={bad_toks_frnn:?}, cos={bad_cos_f:.6}, rel_l2={bad_rel_f:.6}"
    );
    assert!(
        bad_toks_frnn != want_tokens || bad_rel_f > 0.05,
        "[{label}] corrupt f_rnn negative control did not diverge"
    );
}
