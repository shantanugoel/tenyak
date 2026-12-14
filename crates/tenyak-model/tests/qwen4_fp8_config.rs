//! The FP8 checkpoint's config: `QuantScheme::Fp8Block128`, and the KV /
//! state sizes the text config derives.
//!
//! It needs `models/qwen4-35b-a3b-fp8`, an optional checkpoint, so it is a
//! standalone target the gate's `fp8` stage runs rather than a `--lib` test.  A
//! missing file fails the test.

use std::path::{Path, PathBuf};

use tenyak_model::{ModelArch, ModelConfig, QuantScheme};

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

#[test]
fn loads_qwen4_fp8_config() {
    let rel = "models/qwen4-35b-a3b-fp8";
    let dir = repo_root().join(rel);
    let path = dir.join("config.json");
    assert!(
        path.is_file(),
        "missing fixture {}: see docs/DEVELOPING.md (\"Where data lives\")",
        path.display()
    );
    let c = ModelConfig::from_dir(&dir).unwrap_or_else(|e| panic!("{rel}: {e}"));
    assert_eq!(c.common.arch, ModelArch::Qwen4Moe);
    assert_eq!(c.quant, QuantScheme::Fp8Block128);
    let tc = c.as_qwen4().unwrap();
    assert_eq!(c.kv_bytes_per_token(), tc.kv_bytes_per_token());
    assert_eq!(c.state_bytes_per_seq(), tc.state_bytes_per_seq());
}
