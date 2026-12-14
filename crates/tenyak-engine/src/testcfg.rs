//! The model configs the CPU-only `--lib` tests plan with.  Never skipped: a
//! missing file is a failure, not a pass (`models/` is not needed).

use std::path::{Path, PathBuf};

use tenyak_model::{ArchConfig, ModelConfig, TextConfig};

fn text(dir: PathBuf) -> TextConfig {
    match ModelConfig::from_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())).arch {
        ArchConfig::Qwen4Moe(tc) => *tc,
        _ => panic!("{} is not a Qwen4 config", dir.display()),
    }
}

/// Qwen4-35B-A3B: the BF16 checkpoint's `config.json`, checked in under
/// `testdata/` (the FP8 checkpoint's `text_config` is identical; it adds only
/// a top-level `quantization_config`).
pub(crate) fn real() -> TextConfig {
    text(Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/qwen4-35b-a3b"))
}

/// The tracked tiny oracle models.
pub(crate) fn tiny() -> Vec<(&'static str, TextConfig)> {
    ["tiny-model", "tiny-model-mtp", "tiny-model-stacked"]
        .into_iter()
        .map(|n| (n, text(Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/oracle").join(n))))
        .collect()
}

/// The tiny models and the real one.
pub(crate) fn all() -> Vec<(&'static str, TextConfig)> {
    let mut v = tiny();
    v.push(("qwen4-35b-a3b", real()));
    v
}
