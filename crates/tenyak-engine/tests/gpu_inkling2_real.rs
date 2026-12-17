//! The real-checkpoint GPU tests (`models/inkling-2-mini` and its oracle
//! goldens): DSpark and the vision tower against their references.  Run by the
//! gate's `inkling` stage under its lease, since the checkpoint is optional; a
//! missing fixture fails.  The tiny cases are in `gpu_inkling2.rs`.

mod common;

use std::path::Path;
use std::sync::Arc;

use common::{compare_metrics, repo_root, require, verify_dspark_case, GPU_TEST_LOCK};
use tenyak_cuda::{bf16_to_f32, DeviceBuf, Stream};
use tenyak_engine::runner::ImageInput;
use tenyak_engine::arch::inkling2::vision_inkling2::Inkling2VisionTower;
use tenyak_model::{ModelConfig, ModelStore, StoreOptions, StorePolicy, VisionArchConfig};

fn read_f32_bin(path: &Path) -> Vec<f32> {
    let bytes = std::fs::read(path).expect("read f32 bin");
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn read_i64_bin(path: &Path) -> Vec<i64> {
    let bytes = std::fs::read(path).expect("read i64 bin");
    assert_eq!(bytes.len() % 8, 0);
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| i64::from_le_bytes(*c))
        .collect()
}

#[test]
fn gpu_dspark_matches_oracle_real() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let real_model = repo_root().join("models/inkling-2-mini");
    let real_ref = repo_root().join("refdata/oracle/inkling2/dspark-real/dspark_ref.safetensors");
    require(&real_model);
    require(&real_ref);
    verify_dspark_case(&real_model, &real_ref, "inkling-2-mini");
}

#[test]
fn gpu_inkling2_vision_matches_oracle() {
    let _gpu_guard = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let model_dir = repo_root().join("models/inkling-2-mini");
    let oracle_dir = repo_root().join("refdata/oracle/inkling2/real-mm-fp32-w4a4");
    require(&model_dir);
    require(&oracle_dir);

    let mcfg = ModelConfig::from_dir(&model_dir).expect("load model config");
    let vcfg = match &mcfg.vision {
        Some(VisionArchConfig::Inkling2(v)) => v.clone(),
        other => panic!("expected Inkling2 vision config, got {other:?}"),
    };

    let pixel_values = read_f32_bin(&oracle_dir.join("pixel_values.bin"));
    let grid_raw = read_i64_bin(&oracle_dir.join("image_grid_thw.bin"));
    assert_eq!(grid_raw.len(), 3);
    let grid = [grid_raw[0] as u32, grid_raw[1] as u32, grid_raw[2] as u32];
    let want = read_f32_bin(&oracle_dir.join("vision_out.bin"));

    let policy = StorePolicy::from_config(&mcfg, false);
    let store = Arc::new(
        ModelStore::open_prefixed_with_policy(
            &model_dir,
            "model.visual.",
            policy,
            StoreOptions { include_mtp: false },
        )
        .expect("open vision store"),
    );

    let n_tokens = (grid[0] * grid[1] * grid[2]) as usize;
    let mut tower =
        Inkling2VisionTower::load(store, &vcfg, n_tokens).expect("load inkling2 vision tower");
    let stream = Stream::new().expect("create cuda stream");

    let images = vec![ImageInput { pixel_values, grid }];
    let got = tower.encode(&stream, &images).expect("encode");
    let (cos, rel_l2, max_abs) = compare_metrics(&got, &want);
    eprintln!(
        "inkling2 vision vs oracle: cos={cos:.6}, rel_l2={rel_l2:.6}, max_abs={max_abs:.6}"
    );
    assert!(cos > 0.999, "cosine similarity too low: {cos}");
    assert!(rel_l2 < 0.03, "relative L2 error too high: {rel_l2}");

    // encode_into must match encode bit-for-bit.
    let mut dev_out =
        DeviceBuf::new(n_tokens * tower.text_hidden_size() * 2).expect("alloc dev_out");
    let written = tower
        .encode_into(&stream, &images, &mut dev_out)
        .expect("encode_into");
    assert_eq!(written, n_tokens);
    let mut bits = vec![0u16; n_tokens * tower.text_hidden_size()];
    dev_out.copy_to_host(&mut bits).expect("copy dev_out");
    let got_into: Vec<f32> = bits.into_iter().map(bf16_to_f32).collect();
    assert_eq!(got, got_into);

    // Negative control: SiLU instead of GELU must diverge strongly.
    tower.set_wrong_act_for_test(true);
    let bad = tower.encode(&stream, &images).expect("encode wrong act");
    let (bad_cos, bad_rel_l2, _) = compare_metrics(&bad, &want);
    eprintln!(
        "inkling2 vision negative control (SiLU): cos={bad_cos:.6}, rel_l2={bad_rel_l2:.6}"
    );
    assert!(
        bad_rel_l2 > 0.1 || bad_cos < 0.99,
        "negative control failed to diverge: cos={bad_cos}, rel_l2={bad_rel_l2}"
    );
}
