//! The real Inkling-2-Mini checkpoint's store: the main tensors, the external
//! `mtp.safetensors` companion and the NVFP4 / MXFP8 companions.
//!
//! It needs the checkpoint's weights (19.5 GB + 636 MB, mmapped, nothing is
//! read into memory), so it is a standalone target the gate's `inkling` stage
//! runs rather than a `--lib` test.  A missing file fails the test: discovery
//! takes what it finds, and an absent index or MTP file is not an error there.

use std::path::{Path, PathBuf};

use tenyak_model::{Dtype, ModelConfig, ModelStore, StoreOptions, StorePolicy};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn require(path: &Path) {
    assert!(
        path.is_file(),
        "missing fixture {}: see docs/DEVELOPING.md (\"Where data lives\")",
        path.display()
    );
}

#[test]
fn open_with_policy_real_inkling2_mini() {
    let dir = repo_root().join("models/inkling-2-mini");
    for f in [
        "config.json",
        "hf_quant_config.json",
        "model.safetensors.index.json",
        "model-00001-of-00001.safetensors",
        "mtp.safetensors",
    ] {
        require(&dir.join(f));
    }
    let cfg = ModelConfig::from_dir(&dir).expect("config");
    let policy = StorePolicy::from_config(&cfg, true);
    let store = ModelStore::open_with_policy(&dir, policy, StoreOptions { include_mtp: true })
        .expect("open models/inkling-2-mini");

    // 1244 main tensors + 54 mtp.* tensors
    assert_eq!(store.infos.len(), 1244 + 54);
    assert!(store.ngram.is_none());
    assert_eq!(
        store.infos.iter().filter(|i| store.is_companion(i.id)).count(),
        128
    );

    let embed = store.require("model.llm.embed.weight").unwrap();
    assert_eq!(embed.dtype, Dtype::BF16);
    assert_eq!(embed.shape, vec![201_024, 2304]);

    let l0_w13 = store
        .require("model.llm.layers.0.mlp.experts.w13_weight")
        .unwrap();
    assert_eq!(l0_w13.dtype, Dtype::U8);
    assert_eq!(l0_w13.shape, vec![128, 2304, 1152]);
    assert!(store.companions(l0_w13.id).iter().all(Option::is_some));

    let l20_w13 = store
        .require("model.llm.layers.20.mlp.experts.w13_weight")
        .unwrap();
    assert_eq!(l20_w13.dtype, Dtype::F8E4M3);
    assert_eq!(l20_w13.shape, vec![128, 2304, 2304]);
    let l20_s = store
        .require("model.llm.layers.20.mlp.experts.w13_weight_scale")
        .unwrap();
    assert_eq!(l20_s.dtype, Dtype::U8);
    assert_eq!(l20_s.shape, vec![128, 2304, 72]);
    assert_eq!(store.companions(l20_w13.id), [Some(l20_s.id), None, None]);

    let mtp_fuse = store.require("mtp.fuse_weight").unwrap();
    assert_eq!(mtp_fuse.dtype, Dtype::BF16);
    let mtp_markov = store.require("mtp.markov_head.markov_w1.weight").unwrap();
    assert_eq!(mtp_markov.dtype, Dtype::BF16);
    assert_eq!(mtp_markov.shape, vec![201_024, 256]);
}
