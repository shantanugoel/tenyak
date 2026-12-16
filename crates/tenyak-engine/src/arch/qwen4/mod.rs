//! Qwen4: the runner, the MTP head and the DFlash2 drafter. Its forward pass,
//! `Qwen4Weights`, `Qwen4Workspace` and `Qwen4StatePool` still live at the crate root (#124).

pub mod dflash;
pub mod mtp;
pub mod runner;
