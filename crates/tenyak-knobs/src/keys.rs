//! The key table of the two namespaces (#108): every entry `TENYAK_DEBUG` and
//! `TENYAK_CHECK` accept, its value form, its deprecated spelling and its
//! owner.  `ns.rs` parses and resolves against it, `render.rs` prints it into
//! `docs/CONFIG.md`, and `table.rs` keeps one registry row per deprecated name
//! until [`ALIAS_EXPIRY`].
//!
//! Sorted by `(ns, key)`; `validate_keys` checks that, and everything else a
//! row must satisfy.  A key is never secret: a namespace entry is ordinary
//! configuration, and an *invalid* one is never printed (`ns.rs`).

use crate::{Expiry, Owner};

/// Which namespace a key belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Ns {
    Debug,
    Check,
}

impl Ns {
    /// The environment variable that carries the namespace.
    pub const fn env(self) -> &'static str {
        match self {
            Ns::Debug => concat!("TENYAK_", "DEBUG"),
            Ns::Check => concat!("TENYAK_", "CHECK"),
        }
    }

    /// Both namespaces, in table order.
    pub const ALL: [Ns; 2] = [Ns::Debug, Ns::Check];
}

/// How an entry's value is read.  Every variant validates at start-up, so a
/// reader only ever sees a value of the right shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Value {
    /// No value at all; a value is an error.
    Flag,
    /// Plain decimal digits, no sign, inside `min..=max` (always inside `i32`,
    /// so the C readers' `atoi` reads the same number).
    Int { min: i64, max: i64 },
    /// `0`, or plain decimal digits, no sign, inside `min..=max` (always inside
    /// `i32`; a leading zero is refused).
    ZeroOr { min: i64, max: i64 },
    /// A bit mask: decimal without a leading zero (`0` itself is fine) or
    /// `0x` / `0X` hex, at most `0x7fffffff`, so C's `strtol(.., 0)` reads the
    /// same number.  A leading-zero decimal is refused: `strtol` reads it as
    /// octal.
    Mask,
    /// A non-empty path (the entry separator `,` cannot appear in it).
    Path,
    /// `+`-separated names, each non-empty (no capture name holds `+` or `,`).
    Names,
    /// One of `values`; a bare entry is allowed only when `bare_ok` is set and
    /// then reads as `""`.
    Enum { values: &'static [&'static str], bare_ok: bool },
}

/// How the deprecated spelling of a key is read, exactly as the old reader did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Legacy {
    /// Set at all (`var_os`) -> on.
    Presence,
    /// Exactly this text -> on; anything else is off.
    Eq(&'static str),
    /// C's `atoi(e) > 0`: skip leading whitespace, an optional sign and the
    /// leading digits; on iff that number is positive.
    AtoiPos,
    /// The text, as the old reader parsed it.
    Raw,
    /// Legacy text -> the key's value; anything else is unset.
    Map(&'static [(&'static str, &'static str)]),
}

/// The deprecated spelling of a key, and how it reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Alias {
    pub env: &'static str,
    pub read: Legacy,
}

/// The stable variable whose `force` / `zero-trailer` values are deprecated
/// spellings of two keys: its aliases fire on their literal only, and the row
/// has no expiry of its own (see `validate_expiry`).
pub const VALUE_ALIAS_ENV: &str = "TENYAK_CODED";

/// One key of one namespace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    pub ns: Ns,
    pub key: &'static str,
    pub value: Value,
    /// One line: what it does, with the operational qualifications.
    pub doc: &'static str,
    pub owner: Owner,
    pub affects_numerics: bool,
    /// The deprecated spelling, until [`ALIAS_EXPIRY`].
    pub alias: Option<Alias>,
    /// The issue that decides this key's disposition.
    pub tracking: &'static str,
}

impl Key {
    /// How the key is written in a namespace: `trace`, `max-layers=N`, ...
    /// A key whose bare form is allowed is spelled bare.
    pub fn form(&self) -> String {
        match self.value {
            Value::Flag => self.key.to_string(),
            Value::Int { .. } | Value::ZeroOr { .. } => format!("{}=N", self.key),
            Value::Mask => format!("{}=MASK", self.key),
            Value::Path => format!("{}=PATH", self.key),
            Value::Names => format!("{}=a+b", self.key),
            Value::Enum { values, bare_ok } => {
                if bare_ok {
                    self.key.to_string()
                } else {
                    format!("{}={}", self.key, values.join("|"))
                }
            }
        }
    }

    /// What a missing or malformed value says.  It names the key only, never
    /// the text the caller wrote.
    pub fn needs(&self) -> String {
        match self.value {
            Value::Flag => format!("{} takes no value", self.key),
            Value::Int { min, max } => {
                if max >= i32::MAX as i64 {
                    format!("{} needs an integer >= {min}, without a leading zero", self.key)
                } else {
                    format!("{} needs an integer {min}..={max}, without a leading zero", self.key)
                }
            }
            Value::ZeroOr { min, max } => {
                if max >= i32::MAX as i64 {
                    format!("{} needs 0 or an integer >= {min}, without a leading zero", self.key)
                } else {
                    format!("{} needs 0 or an integer {min}..={max}, without a leading zero", self.key)
                }
            }
            Value::Mask => format!(
                "{} needs a mask: decimal digits or 0x hex (at most 8 digits), at most 0x7fffffff",
                self.key
            ),
            Value::Path => format!("{} needs a path", self.key),
            Value::Names => format!("{} needs a +-separated list of names", self.key),
            Value::Enum { values, bare_ok } => {
                let mut s = format!("{} needs one of: {}", self.key, values.join(", "));
                if bare_ok {
                    s.push_str(" (or no value)");
                }
                s
            }
        }
    }
}

/// The release in which every deprecated spelling must be gone: the 29
/// registry rows and the two `TENYAK_CODED` value aliases alike.
pub const ALIAS_EXPIRY: Expiry = Expiry::Release(0, 11, 0);

/// Pairs of keys that cannot both be set: no silent precedence anywhere.
pub static CONFLICTS: &[(&str, &str)] = &[("nopdl", "pdl"), ("coded-force", "coded-zero-trailer")];

/// The key `name` of `ns`, if it is registered.
pub fn find(ns: Ns, name: &str) -> Option<&'static Key> {
    KEYS.iter().find(|k| k.ns == ns && k.key == name)
}

const fn flag(ns: Ns, key: &'static str, doc: &'static str, owner: Owner, alias: Option<Alias>) -> Key {
    Key { ns, key, value: Value::Flag, doc, owner, affects_numerics: false, alias, tracking: "#108" }
}

const fn int(
    ns: Ns,
    key: &'static str,
    min: i64,
    max: i64,
    doc: &'static str,
    owner: Owner,
    numerics: bool,
    alias: Option<Alias>,
) -> Key {
    Key { ns, key, value: Value::Int { min, max }, doc, owner, affects_numerics: numerics, alias, tracking: "#108" }
}

const fn path(ns: Ns, key: &'static str, doc: &'static str, owner: Owner, numerics: bool, alias: Option<Alias>) -> Key {
    Key { ns, key, value: Value::Path, doc, owner, affects_numerics: numerics, alias, tracking: "#108" }
}

const I32: i64 = i32::MAX as i64;

macro_rules! alias {
    ($env:expr, $read:expr) => {
        Some(Alias { env: $env, read: $read })
    };
}

/// Every key, sorted by `(ns, key)`.
pub static KEYS: &[Key] = &[
    // ---- TENYAK_DEBUG ----------------------------------------------------
    Key {
        ns: Ns::Debug,
        key: "cap-only",
        value: Value::Names,
        doc: "capture mode only: keep just the named captures (`a+b`, exact names), so a long sequence can dump a few tensors without syncing and downloading every stage",
        owner: Owner::EngineCore,
        affects_numerics: false,
        alias: alias!("TENYAK_CAP_ONLY", Legacy::Raw),
        tracking: "#108",
    },
    path(Ns::Debug, "dump-dir",
        "`forwardcheck` and `visioncheck` write every capture as a raw little-endian file into this directory",
        Owner::EngineCore, false, alias!("TENYAK_DUMP_DIR", Legacy::Raw)),
    flag(Ns::Debug, "gpuprof",
        "sync at stage boundaries and report real GPU time (attribution only, never headline numbers)",
        Owner::EngineCore, alias!("TENYAK_GPUPROF", Legacy::Presence)),
    flag(Ns::Debug, "grammar-trace",
        "log each constrained request's mask counts and times",
        Owner::Serve, alias!("TENYAK_GRAMMAR_TRACE", Legacy::Eq("1"))),
    flag(Ns::Debug, "inv-trace",
        "`schedcheck` prints the scheduler's shape after every step",
        Owner::EngineScheduler, alias!("TENYAK_INV_TRACE", Legacy::Presence)),
    flag(Ns::Debug, "load-trace",
        "print the time of each engine-load stage (`[load]` lines; `tools/gate` reads them to tell a mapped weight holder from a cold load)",
        Owner::EngineCore, alias!("TENYAK_LOAD_TRACE", Legacy::Eq("1"))),
    Key {
        ns: Ns::Debug,
        key: "mem-ledger",
        value: Value::Flag,
        doc: "runtime memory ledger: bracket allocations and marks with `cudaMemGetInfo` and print the component table at steady and shutdown",
        owner: Owner::EngineMem,
        affects_numerics: false,
        alias: None,
        tracking: "#114",
    },
    flag(Ns::Debug, "mrope-trace",
        "log where image rows land",
        Owner::EngineCore, alias!("TENYAK_MROPE_TRACE", Legacy::Presence)),
    flag(Ns::Debug, "mtp-debug",
        "`mtpcheck` prints the MTP head's per-row draft diagnostics",
        Owner::EngineQwen4, alias!("TENYAK_MTP_DEBUG", Legacy::Presence)),
    flag(Ns::Debug, "nopdl",
        "launch every kernel normally, without programmatic dependent launch (the same as `pdl=0`)",
        Owner::CudaShim, None),
    Key {
        ns: Ns::Debug,
        key: "pdl",
        value: Value::Mask,
        doc: "programmatic dependent launch (for attribution). A bit mask: `0` = off, `1` = every kernel file, otherwise the OR of the per-file `PDL_GROUP` bits",
        owner: Owner::CudaShim,
        affects_numerics: false,
        alias: alias!("TENYAK_PDL", Legacy::Raw),
        tracking: "#108",
    },
    flag(Ns::Debug, "profile",
        "host-side stage profile: it never syncs, so the host returns long before the GPU finishes",
        Owner::EngineCore, alias!("TENYAK_PROFILE", Legacy::Presence)),
    flag(Ns::Debug, "qsa-tc-stats",
        "print the tensor-core attention's tile-union statistics per call",
        Owner::CudaQsa, alias!("TENYAK_QSA_TC_STATS", Legacy::Presence)),
    flag(Ns::Debug, "qsa-timing",
        "cudaEvent split of the indexer into pool, score and select; it synchronises, so at decode it needs `TENYAK_CHECK=graph-max-t=0`",
        Owner::CudaQsa, alias!("TENYAK_QSA_TIMING", Legacy::AtoiPos)),
    flag(Ns::Debug, "slice-log",
        "log every sliced expert promotion",
        Owner::ModelStore, alias!("TENYAK_SLICE_LOG", Legacy::Presence)),
    flag(Ns::Debug, "spec-trace",
        "log every speculative step's plan and acceptance",
        Owner::EngineScheduler, alias!("TENYAK_SPEC_TRACE", Legacy::Eq("1"))),
    flag(Ns::Debug, "trace",
        "capture and download a tensor at every stage of the forward (the trace path syncs; `TENYAK_DEBUG=profile` does not)",
        Owner::EngineCore, alias!("TENYAK_TRACE", Legacy::Presence)),
    // ---- TENYAK_CHECK ----------------------------------------------------
    Key {
        ns: Ns::Check,
        key: "coded-force",
        value: Value::Flag,
        doc: "pack the coded weight copy synchronously right after the first forward and lift the shape and byte thresholds, so the tiny test models are coded (the escape and raw-block rule still applies; tests)",
        owner: Owner::EngineMem,
        affects_numerics: true,
        alias: alias!(VALUE_ALIAS_ENV, Legacy::Eq("force")),
        tracking: "#108",
    },
    Key {
        ns: Ns::Check,
        key: "coded-zero-trailer",
        value: Value::Flag,
        doc: "`coded-force` with the escape trailers zeroed (negative control: must diverge)",
        owner: Owner::EngineMem,
        affects_numerics: true,
        alias: alias!(VALUE_ALIAS_ENV, Legacy::Eq("zero-trailer")),
        tracking: "#108",
    },
    Key {
        ns: Ns::Check,
        key: "graph-max-t",
        value: Value::Int { min: 0, max: I32 },
        doc: "largest row count replayed as a CUDA graph (default 64); `0` disables capture and replay and also lets the QSA self-checks and exact check run, which are skipped under graph capture (set `TENYAK_CHECK=graph-max-t=0` for a decode)",
        owner: Owner::EngineCore,
        affects_numerics: false,
        alias: alias!("TENYAK_GRAPH_MAX_T", Legacy::Raw),
        tracking: "#107",
    },
    Key {
        ns: Ns::Check,
        key: "kv-mem-available-kib",
        value: Value::Int { min: 0, max: I32 },
        doc: "pooled KV growth guard override: treat MemAvailable as N KiB (as /proc/meminfo reports it); 0..=i32::MAX KiB",
        owner: Owner::EngineMem,
        affects_numerics: false,
        alias: None,
        tracking: "#185",
    },
    int(Ns::Check, "max-layers", 0, I32,
        "run only N layers (forward then returns **empty logits**); `schedcheck` also takes its presence as a dry run",
        Owner::EngineCore, true, alias!("TENYAK_MAX_LAYERS", Legacy::Raw)),
    Key {
        ns: Ns::Check,
        key: "moe-zero",
        value: Value::Flag,
        doc: "roll the MoE's workspace descriptors without a prior shape (an invalid negative control: it leaves stale descriptors, so it is not a reference path)",
        owner: Owner::EngineCore,
        affects_numerics: true,
        alias: alias!("TENYAK_MOE_ZERO", Legacy::Eq("force")),
        tracking: "#108",
    },
    Key {
        ns: Ns::Check,
        key: "moed-max-t",
        value: Value::ZeroOr { min: 16, max: I32 },
        doc: "Inkling-2-Mini runs its expert GEMMs for up to N rows per forward with the memory-bound decode kernels (`k_moed_*`) instead of the tensor-core GEMM (#66). `0` restores the tensor-core path. 16 = `SPEC_MAX_ROWS`, so plain decode and every speculative verify batch take the same kernels and speculation stays bit-identical to plain decoding. Values 1..15 are refused at start-up (a verify batch would run on a different kernel than plain decode); any forward of up to N rows takes them, a short prompt or the last chunk of a prefill included; values above 16 are for checks (`forwardcheck` at 32). The two paths differ in rounding (the decode kernels sum in f32 per row; the GEMM accumulates in its MMA order), not in format: the gate's `decode experts` rows bound the end-to-end difference",
        owner: Owner::EngineInkling2,
        affects_numerics: true,
        alias: alias!("TENYAK_INKLING_MOED_MAX_T", Legacy::Raw),
        tracking: "#107",
    },
    int(Ns::Check, "mrope-pool", 1, I32,
        "start the image rotary pool at N rows (exercises growth)",
        Owner::EngineCore, false, alias!("TENYAK_MROPE_POOL", Legacy::Raw)),
    Key {
        ns: Ns::Check,
        key: "poison",
        value: Value::Int { min: 0, max: 255 },
        doc: "fill every fresh device allocation with this byte (debug: an uninitialised read then shows up as a fixed pattern, e.g. 255 -> NaN)",
        owner: Owner::CudaShim,
        affects_numerics: true,
        alias: alias!("TENYAK_POISON", Legacy::Raw),
        tracking: "#108",
    },
    int(Ns::Check, "qsa-attn-selfcheck", 1, I32,
        "TC attention vs the FMA `k_qsa_attn`: for N calls, also run the FMA kernel on a copy of `q` (the call is in place) and report how far the tensor-core output is from it",
        Owner::CudaQsa, false, alias!("TENYAK_QSA_ATTN_SELFCHECK", Legacy::Raw)),
    int(Ns::Check, "qsa-exactcheck", 1, I32,
        "the first N indexer calls (whose largest position is `>= qsa-exactcheck-min-pos`, default 0) also run the pre-batching scorer launch and the legacy `k_qsa_select`, and compare `out_idx` byte for byte with what the production path wrote, plus the production scores (and tile maxima) of the last row batch. One line per call: `path=legacy|multiblock|tilemax batches=B: out_idx IDENTICAL, last-batch scores BIT-IDENTICAL (binding rows, n_eq>need rows, v==0 rows, ...)`. It synchronises and allocates `T x max_groups x 4 + T x idx_width x 4` B (a score matrix for the legacy scorer and an index matrix: the production path reuses `qsa_ws`): at 512k use `--chunk 4096`. Skipped under graph capture (`TENYAK_CHECK=graph-max-t=0`)",
        Owner::CudaQsa, false, alias!("TENYAK_QSA_EXACTCHECK", Legacy::Raw)),
    int(Ns::Check, "qsa-exactcheck-min-pos", 0, I32,
        "the smallest row position `qsa-exactcheck` checks",
        Owner::CudaQsa, false, alias!("TENYAK_QSA_EXACTCHECK_MIN_POS", Legacy::Raw)),
    path(Ns::Check, "qsa-idx",
        "inject this indexer-selection file into the run (a check's A/B of the QSA index)",
        Owner::EngineQwen4, true, alias!("TENYAK_QSA_IDX", Legacy::Raw)),
    path(Ns::Check, "qsa-idx-dir",
        "inject the indexer-selection files of this directory into the run",
        Owner::EngineQwen4, true, alias!("TENYAK_QSA_IDX_DIR", Legacy::Raw)),
    Key {
        ns: Ns::Check,
        key: "qsa-score-ws-mib",
        value: Value::Int { min: 1, max: I32 },
        doc: "the indexer scores T rows in batches that fit this many MiB of score (and tile-max) buffer (default 512), a multiple of 64 rows; `qsa_ws` is sized with it",
        owner: Owner::CudaQsa,
        affects_numerics: true,
        alias: alias!("TENYAK_QSA_SCORE_WS_MIB", Legacy::Raw),
        tracking: "#107",
    },
    Key {
        ns: Ns::Check,
        key: "qsa-select",
        value: Value::Enum { values: &["auto", "legacy", "force", "bsearch"], bare_ok: false },
        doc: "`auto`: multi-block select for T <= 32 rows (decode, verify) from `TENYAK_QSA_MB_MIN_GROUPS` groups, tile-max select for T >= 64 rows (every setting row-batches T >= 64: see `qsa-score-ws-mib`) from `TENYAK_QSA_TM_MIN_GROUPS` groups, the one-block-per-row `k_qsa_select` otherwise; `legacy`: that kernel everywhere (the oracle); `force`: the new selects at any size (tests, the tiny model); `bsearch`: the 32-pass threshold search (lowest-index ties). Every setting except `bsearch` produces the same `out_idx` bit for bit",
        owner: Owner::CudaQsa,
        affects_numerics: true,
        alias: alias!("TENYAK_QSA_SELECT", Legacy::Raw),
        tracking: "#107",
    },
    int(Ns::Check, "qsa-selfcheck", 1, I32,
        "indexer scores vs the legacy FMA scorer `k_qsa_score` (the tiled / mma scorers at T >= 32, the decode scorer at T < 32), and selections vs the **lowest-index** `bsearch` select (so rows with more ties at the threshold than slots to fill differ by design; differing rows get an fp64 exact top-k). Not a bit-exact oracle for the select: use `TENYAK_CHECK=qsa-exactcheck`. Skipped under graph capture, so set `TENYAK_CHECK=graph-max-t=0` for a decode",
        Owner::CudaQsa, false, alias!("TENYAK_QSA_SELFCHECK", Legacy::Raw)),
    int(Ns::Check, "qsa-tc-selfcheck", 1, I32,
        "TC attention, compacted vs uncompacted: for N calls, rerun with the identity entry list (the unpacked kernel) and report how far the packed output is",
        Owner::CudaQsa, false, alias!("TENYAK_QSA_TC_SELFCHECK", Legacy::Raw)),
    Key {
        ns: Ns::Check,
        key: "reset-poison",
        value: Value::Enum { values: &["all"], bare_ok: true },
        doc: "a slot reset fills KV rows and pooled keys (bare) or every state buffer (`all`) with NaN; output must not change with the bare key",
        owner: Owner::EngineCore,
        affects_numerics: true,
        alias: alias!("TENYAK_RESET_POISON", Legacy::Map(&[("1", ""), ("all", "all")])),
        tracking: "#108",
    },
    path(Ns::Check, "router-dir",
        "inject the router-weight files of this directory into the run (a check's A/B of the MoE router)",
        Owner::EngineCore, true, alias!("TENYAK_ROUTER_DIR", Legacy::Raw)),
    flag(Ns::Check, "tokcache-check",
        "encode every chat segment again and compare with the token cache; a difference logs `token cache MISMATCH` and uses the fresh ids",
        Owner::Tokenizer, alias!("TENYAK_TOKCACHE_CHECK", Legacy::Eq("1"))),
];
