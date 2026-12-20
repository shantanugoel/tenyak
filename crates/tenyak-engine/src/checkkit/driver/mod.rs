//! Architecture-specific drivers selected before running a check.

use std::path::{Path, PathBuf};

use tenyak_model::{ModelArch, ModelConfig};

pub mod forwardcheck;
pub mod mmcheck;
pub mod visioncheck;

type Forward = fn(&ModelConfig, &Path, &Path, Option<PathBuf>, PathBuf);
type Multimodal = fn(&Path, &Path, &ModelConfig, &[String]);
type Vision = fn(&ModelConfig, &visioncheck::Args);
type VerifyWindow = fn(&ModelConfig) -> Option<usize>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphExpectation {
    Miss,
    Capture,
    Hit,
    /// The call is on the model's ungraphable prefill path: one eager step.
    Ungraphable,
}

pub struct GraphCheck {
    pub name: &'static str,
    pub row_boundary: &'static [GraphExpectation],
    pub group_boundary: &'static [GraphExpectation],
    pub long_boundary: &'static [GraphExpectation],
    /// Calls with more rows than this take the ungraphable path (`None`: every
    /// row count is graphable).
    pub decode_window: Option<usize>,
    pub verdict: &'static str,
}

/// An absent entry means that the architecture cannot run that check.
pub struct Driver {
    forward: Option<Forward>,
    multimodal: Option<Multimodal>,
    vision: Option<Vision>,
    pub graph: Option<&'static GraphCheck>,
    pub verify_window: Option<VerifyWindow>,
}

fn driver(arch: ModelArch) -> &'static Driver {
    use GraphExpectation::{Capture, Hit, Miss, Ungraphable};

    match arch {
        ModelArch::NemoChonk => &Driver {
            forward: Some(forwardcheck::run_nemochonk),
            multimodal: None,
            vision: Some(visioncheck::run_nemo),
            graph: Some(&GraphCheck {
                name: "nemochonk",
                row_boundary: &[Ungraphable, Ungraphable, Ungraphable, Ungraphable, Ungraphable],
                group_boundary: &[Miss, Capture, Miss, Capture],
                long_boundary: &[Ungraphable, Ungraphable, Ungraphable, Ungraphable, Ungraphable],
                decode_window: Some(crate::ROW_INVARIANT_MAX_T),
                verdict: "new key per group count in the decode window, longer calls ungraphable, as expected",
            }),
            verify_window: Some(|_| None),
        },
        ModelArch::Qwen4Moe => &Driver {
            forward: Some(forwardcheck::run_qwen4),
            multimodal: Some(mmcheck::run_qwen4),
            vision: Some(visioncheck::run_qwen4),
            graph: Some(&GraphCheck {
                name: "qwen4",
                row_boundary: &[Miss, Capture, Miss, Capture, Hit],
                group_boundary: &[Miss, Capture, Miss, Capture],
                long_boundary: &[Miss, Capture, Miss, Capture, Hit],
                decode_window: None,
                verdict: "new key at 16->17 rows and 4->2 groups, as expected",
            }),
            verify_window: Some(|_| None),
        },
        ModelArch::Inkling2Loop => &Driver {
            forward: Some(forwardcheck::run_inkling2),
            multimodal: Some(mmcheck::run_inkling2),
            vision: Some(visioncheck::run_inkling2),
            graph: Some(&GraphCheck {
                name: "inkling2",
                row_boundary: &[Miss, Capture, Hit, Hit, Hit],
                group_boundary: &[Miss, Capture, Hit, Hit],
                long_boundary: &[Miss, Capture, Hit, Hit, Hit],
                decode_window: None,
                verdict: "one key across both, as expected",
            }),
            // The trunk keeps the SWA ring. Its window determines when the ring wraps.
            verify_window: Some(|cfg| cfg.as_inkling2().map(|tc| tc.sliding_window_size)),
        },
    }
}

pub fn model_config(dir: &Path) -> ModelConfig {
    ModelConfig::from_dir(dir).unwrap_or_else(|e| super::exit_usage(e))
}

pub fn refuse(check: &str, why: &str) -> ! {
    eprintln!("{check}: {why}");
    std::process::exit(1);
}

pub fn require<T>(cfg: &ModelConfig, check: &str, select: impl FnOnce(&Driver) -> Option<T>) -> T {
    select(driver(cfg.common.arch)).unwrap_or_else(|| {
        refuse(check, &format!("{} checkpoints do not support this operation", cfg.caps().name))
    })
}

pub fn require_vision<T>(cfg: &ModelConfig, check: &str, select: impl FnOnce(&Driver) -> Option<T>) -> T {
    if !cfg.caps().vision {
        refuse(check, &format!("{} checkpoint has no vision support", cfg.caps().name));
    }
    require(cfg, check, select)
}
