//! Qwen4: the runner, the MTP head and the DFlash2 drafter. Its forward pass,
//! `Weights`, `Workspace` and `StatePool` still live at the crate root (#124, #125).

pub mod dflash;
pub mod mtp;
pub mod runner;
