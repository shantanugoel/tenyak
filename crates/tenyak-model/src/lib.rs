//! tenyak-model: Qwen4 config, safetensors mmap store and weight residency.

pub mod config;
pub mod layout;
pub mod ngram;
pub mod ple;
pub mod safetensors;
pub mod store;

pub use config::{Config, QuantConfig, TextConfig, VisionConfig, FP8_BLOCK};
pub use ple::NgramHasher;
pub use safetensors::Dtype;
pub use store::{ModelStore, NgramTable, Piece, TensorInfo};

/// Whether the MTP head should be built and its weights promoted.
///
/// With the DFlash2 drafter (`TENYAK_DFLASH`) every scheduler path that could
/// use the head gates on `!dflash.is_some()`, so the head is dead weight: its
/// weights (1.60 GiB), its KV rows (1.35 GiB at 4 x 172032), its workspace
/// (0.56 GiB) and a 363 MiB `reset_slot` memset on every new sequence, all for
/// nothing.  `TENYAK_MTP=1` forces it on (the A/B control); `TENYAK_MTP=0`
/// forces it off even without a drafter.
///
/// Every caller enables DFlash2 through `Engine::enable_dflash_from_env`,
/// which reads the same variable, so deciding here matches how the drafter is
/// actually turned on.  `var`, not `var_os`: `enable_dflash_from_env` reads it
/// with `var` and treats a non-UTF-8 value as unset, so `var_os` here would
/// skip the head while no drafter is enabled.
pub fn mtp_head_wanted() -> bool {
    match std::env::var("TENYAK_MTP") {
        Ok(v) if v == "1" || v.eq_ignore_ascii_case("true") => true,
        Ok(v) if v == "0" || v.eq_ignore_ascii_case("false") => false,
        _ => std::env::var("TENYAK_DFLASH").is_err(),
    }
}
