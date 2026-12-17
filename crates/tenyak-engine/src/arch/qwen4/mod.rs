//! Qwen4: the runner, the MTP head and the DFlash2 drafter. Its forward pass
//! stays at the crate root; its Qwen4-only types carry the `Qwen4` prefix.

pub mod dflash;
pub mod mtp;
pub mod runner;
pub(crate) mod verify;
