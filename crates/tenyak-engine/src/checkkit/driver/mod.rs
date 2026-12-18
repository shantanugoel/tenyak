//! Check and image processor drivers selected once, before running a check or
//! starting the HTTP server's media path.

use std::path::{Path, PathBuf};

use tenyak_model::{ModelArch, ModelConfig};

use crate::arch::inkling2::imageproc_inkling2::{ImageProcessor, Inkling2ImageProcConfig};
use crate::arch::nemochonk_imgproc::NemoChonkImageProcConfig;
use crate::imageproc::ImageProcConfig;

pub mod forwardcheck;
pub mod mmcheck;
pub mod visioncheck;

type Forward = fn(&ModelConfig, &Path, &Path, Option<PathBuf>, PathBuf);
type Multimodal = fn(&Path, &Path, &ModelConfig, &[String]);
type Vision = fn(&ModelConfig, &visioncheck::Args);
type VerifyWindow = fn(&ModelConfig) -> Option<usize>;
type LoadImageProcessor = fn(&Path, usize) -> Result<(ImageProcessor, String), String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GraphExpectation {
    Miss,
    Capture,
    Hit,
}

pub struct GraphCheck {
    pub name: &'static str,
    pub row_boundary: &'static [GraphExpectation],
    pub group_boundary: &'static [GraphExpectation],
    pub long_boundary: &'static [GraphExpectation],
    pub verdict: &'static str,
}

/// An absent entry means that the architecture cannot run that check.
pub struct Driver {
    forward: Option<Forward>,
    multimodal: Option<Multimodal>,
    vision: Option<Vision>,
    pub graph: Option<&'static GraphCheck>,
    pub verify_window: Option<VerifyWindow>,
    pub image_processor: Option<LoadImageProcessor>,
}

fn driver(arch: ModelArch) -> &'static Driver {
    use GraphExpectation::{Capture, Hit, Miss};

    match arch {
        ModelArch::NemoChonk => &Driver {
            forward: None,
            multimodal: None,
            vision: None,
            graph: None,
            verify_window: None,
            image_processor: Some(nemochonk_image_processor),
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
                verdict: "new key at 16->17 rows and 4->2 groups, as expected",
            }),
            verify_window: Some(|_| None),
            image_processor: Some(qwen4_image_processor),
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
                verdict: "one key across both, as expected",
            }),
            // The trunk keeps the SWA ring. Its window determines when the ring wraps.
            verify_window: Some(|cfg| cfg.as_inkling2().map(|tc| tc.sliding_window_size)),
            image_processor: Some(inkling2_image_processor),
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

fn qwen4_image_processor(dir: &Path, max_patches: usize) -> Result<(ImageProcessor, String), String> {
    let cfg = ImageProcConfig::from_model_dir(dir, max_patches)?;
    let desc = format!("PNG/JPEG, {}..{} pixels, patch {}", cfg.min_pixels, cfg.max_pixels, cfg.patch_size);
    Ok((ImageProcessor::Qwen4(cfg), desc))
}

fn nemochonk_image_processor(dir: &Path, max_patches: usize) -> Result<(ImageProcessor, String), String> {
    let cfg = NemoChonkImageProcConfig::from_model_dir(dir, max_patches)?;
    let desc = format!(
        "PNG/JPEG, OpenCV INTER_AREA, patch {} (merge {}), max side {}",
        cfg.patch_size, cfg.spatial_merge_size, cfg.max_image_size
    );
    Ok((ImageProcessor::NemoChonk(cfg), desc))
}

fn inkling2_image_processor(dir: &Path, max_patches: usize) -> Result<(ImageProcessor, String), String> {
    let cfg = Inkling2ImageProcConfig::from_model_dir(dir, max_patches)?;
    let desc = format!(
        "PNG/JPEG, patch {}x{} ({} merged)",
        cfg.native_patch_size,
        cfg.adapter_merge_size,
        cfg.patch_size()
    );
    Ok((ImageProcessor::Inkling2(cfg), desc))
}
