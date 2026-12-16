//! The registry: one row per `TENYAK_*` name, sorted by name (byte order).
//!
//! `tools/test_knob_policy.py`, `docs/CONFIG.md` and `tools/knob-policy.json`
//! are all projections of this file; `registry_complete` (in `tests.rs`) fails
//! when a name appears in `crates/`, `kernels/`, `tools/` or `bench/models.toml`
//! without a row here.
//!
//! Column meanings are in `lib.rs`.  Two conventions worth stating once:
//!
//! * `affects_numerics` is true for every knob that selects a different
//!   kernel, algorithm, rounding, format, summation order or launch geometry
//!   for a value that feeds arithmetic, and false for one that only traces,
//!   logs, profiles, caches, schedules, budgets memory or changes which
//!   *verified* draft is proposed.  Where the reader's own comment says the two
//!   paths are bit-identical, the row is false and repeats that.
//! * A row's `doc` keeps the operational qualifications the hand-written
//!   `docs/CONFIG.md` carried, so the generated reference loses nothing.

use crate::{Class, Expiry, Gate, Kind, Knob, Owner, Rule, Scope, Source, REDACTED};

const V010: Expiry = Expiry::Release(0, 10, 0);
const STABLE: Expiry = Expiry::Stable;

/// `var() != Ok("0")`: on unless the text is exactly `0`.
const UNLESS_0: Rule = Rule::Ne(&["0"]);
/// The same `v != "0"` read, for a switch that is **off** when unset
/// (`map_or(false, ..)`): `0` is the default, anything else an override.
const OFF_UNLESS_NONZERO: Rule = Rule::Default(&["0"]);
/// `e[0] == '0'` in the kernels: off when the text starts with `0`, on (the
/// default) otherwise.  A leading-zero spelling of the default number is off.
const UNLESS_0_PREFIX: Rule = Rule::NePrefix(&["0"]);
/// `var() == "1"`: off unless the text is exactly `1`.
const ONLY_1: Rule = Rule::Eq(&["1"]);

macro_rules! knob {
    ($name:literal, $kind:ident, $default:expr, $rule:expr, $class:ident, $scope:ident, $owner:ident,
     $expires:expr, $doc:literal $(, $field:ident = $val:expr)* $(,)?) => {
        Knob {
            name: $name,
            kind: Kind::$kind,
            default: $default,
            rule: $rule,
            class: Class::$class,
            scope: Scope::$scope,
            owner: Owner::$owner,
            expires: $expires,
            doc: $doc,
            $($field: $val,)*
            ..DEFAULTS
        }
    };
}

/// What every row starts from; a declaration overrides what it names.
const DEFAULTS: Knob = Knob {
    name: "",
    kind: Kind::Text,
    default: "",
    rule: Rule::Any,
    class: Class::Config,
    scope: Scope::Engine,
    source: Source::Env,
    doc: "",
    values: "",
    owner: Owner::EngineCore,
    expires: Expiry::Stable,
    affects_numerics: false,
    secret: false,
    experimental: false,
    gate: Gate::None,
    tracking: "",
};

pub static KNOBS: &[Knob] = &[
    knob!("TENYAK_API_KEY", Text, REDACTED, Rule::Path, Config, Engine, Serve, STABLE,
        "require `Authorization: Bearer KEY` (or `x-api-key`) on every request except `/health` and `/metrics`; `--api-key` wins over it, and an empty value is ignored (no key is the default)",
        values = "unset, or a non-empty key", secret = true),
    knob!("TENYAK_CACHE_DIR", Path, "$XDG_CACHE_HOME/tenyak, else ~/.cache/tenyak", Rule::Path, Config, Engine,
        EngineInkling2, STABLE,
        "where the DSpark drafter's folded head is cached on disk (`TENYAK_DSPARK_FOLD_CACHE=0` turns the cache off); it saves ~1.3 s of every Inkling start"),
    knob!("TENYAK_CHECK", List, "unset", Rule::Path, Check, Check, EngineCore, STABLE,
        "self-checks and fault injection: comma-separated `key` / `key=value` entries (see *TENYAK_CHECK keys*); an unknown key, a bad value or a conflict stops the process at start-up",
        values = "key or key=value entries", affects_numerics = true),
    knob!("TENYAK_CODED", Enum, "1", Rule::Enum { same: &["1"], values: &["0", "off", "false", "1"] },
        Config, Engine, EngineMem, STABLE,
        "lossless 12-bit coded copy of the dense BF16 decode weights (`lm_head`, GDN `in_proj_qkv`/`in_proj_z`/`out_proj`, QSA `q_proj`/`o_proj`, PLE key/value, MTP and DFlash heads) and of the hyper-connection `input_mix_weight_down` / `_up` of every layer and the final mixer (read by the decode-sized HC kernels, T ≤ 16; held to a 4 % raw-block rule instead of the 1 % of the GEMM matrices): `0` off; `1` pack after the first forward on a side stream and use it for decode GEMMs with M ≤ 16 (≤ 8 on the KS=2 shapes), and only for matrices whose coded rows are smaller than raw (K split × blocks × 1,552 B < 2K; a block holds 1,024 weights and the K split follows the row count, so e.g. K = 2,304 grows and stays raw). Coding turns itself off, logged once as `[coded] off for this run: requested=... effective=raw reason=...`, when the slab would cut the expert warm budget below the weights or leave the itemised plan with less than the 8 GiB optional floor of live MemAvailable; its hyper-connection part goes first and alone, logged as `[coded] hc off for this run: requested=... effective=dense reason=...` with the dense copy still on, when it would leave less than the 9 GiB live HC floor (8 GiB plus 1 GiB drift for what still falls after the pack starts; the largest measured warm-to-min drop is 0.43 GiB); the late packing check rechecks the retained plan with the same floors and updates `[memory] effective_peak_bytes=N`; MTP-head weights the store does not warm (DFlash2, `--drafter off`) get no coded copy. The raw weights stay resident, prefill and M > 16 read them, and every output is bit-identical to the BF16 path. Costs about 0.76 × the dense bytes of extra resident memory (2.80 GiB dense + 0.68 GiB hyper-connection on Qwen4 with the MTP head, ≈ 2.76 + 0.66 GiB when the drafter is DFlash2; the slab is taken out of the expert warm budget)",
        values = "0 | off | false | 1", affects_numerics = true),
    knob!("TENYAK_COLD_INNER", Switch, "0", ONLY_1, Internal, Launcher, ToolsGate, STABLE,
        "`tools/coldboot` and `tools/coldboot-repeat` re-exec themselves under `tools/gpu --exclusive` with this set: it marks the inner run",
        values = "1"),
    knob!("TENYAK_CUDA_BLOCK", Switch, "off", Rule::Int { default: 0 }, Config, Engine, CudaShim, STABLE,
        "blocking stream sync instead of spin: ~2% slower, and it must be set before the CUDA context exists",
        values = "0 (spin, the default) or any non-zero integer"),
    knob!("TENYAK_DEBUG", List, "unset", Rule::Path, Debug, Engine, EngineCore, STABLE,
        "debug, trace and profile switches: comma-separated `key` / `key=value` entries (see *TENYAK_DEBUG keys*); an unknown key, a bad value or a conflict stops the process at start-up",
        values = "key or key=value entries"),
    knob!("TENYAK_DECODE_STEPS", Integer, "2", Rule::Int { default: 2 }, Config, Engine, EngineScheduler, STABLE,
        "steps of the decoding requests alone between steps that carry prefill rows, while both kinds are live; `0` puts the decoders back into the prefill steps (one token per ~0.4 s step). Higher favours decode over time to first token",
        values = "0..64"),
    knob!("TENYAK_DFLASH_BLOCK", Integer, "8", Rule::Int { default: 8 }, Threshold, Engine, EngineQwen4, V010,
        "DFlash2 block length (drafts up to block − 1), 2..8; a value outside 2..=8, or above the engine's logits rows, is refused at start-up",
        values = "2..=8", tracking = "#109"),
    knob!("TENYAK_DFLASH_FP8", Switch, "off", ONLY_1, Config, Engine, EngineQwen4, V010,
        "FP8 DFlash2 drafter and draft `lm_head` slice: 8.0% faster at 1 stream, acceptance unchanged, still exact",
        values = "1", experimental = true, tracking = "#110"),
    knob!("TENYAK_DF_TAU", Float, "0.3", Rule::Float { default: 0.3 }, Swept, Engine, EngineScheduler, STABLE,
        "verify a DFlash2 draft while its confidence product stays ≥ this; 0 verifies the whole block",
        values = "0..1"),
    knob!("TENYAK_DSPARK_FOLD_CACHE", Switch, "on", UNLESS_0, Config, Engine, EngineInkling2, STABLE,
        "don't cache the DSpark drafter's folded head on disk (`$TENYAK_CACHE_DIR`, else `$XDG_CACHE_HOME/tenyak`, else `~/.cache/tenyak`); it saves ~1.3 s of every Inkling start",
        values = "0 (off) or anything else (on)"),
    knob!("TENYAK_DSPARK_TAU", Float, "0.25", Rule::Float { default: 0.25 }, Swept, Engine, EngineScheduler, STABLE,
        "the same cut-off for Inkling-2-Mini's DSpark drafter",
        values = "0..1"),
    knob!("TENYAK_DSPARK_VOCAB", Integer, "unset (the whole vocabulary)", Rule::Any, Threshold, Engine, EngineInkling2, V010,
        "how many token ids the DSpark drafter's draft considers (an optional override; the verify still scores the full vocabulary)",
        values = "1..=the unpadded vocabulary", tracking = "#109"),
    knob!("TENYAK_GATE_INNER", Switch, "0", ONLY_1, Internal, Launcher, ToolsGate, STABLE,
        "set by `tools/gate` when it re-execs itself under `tools/gpu --exclusive`: the inner gate runs with the lease descriptors it was handed",
        values = "1"),
    knob!("TENYAK_GDN_CHUNK", Integer, "32", Rule::Int { default: 32 }, Threshold, Engine, CudaGdn, V010,
        "rows per DeltaNet chunk; 64 → 32 adopted (`docs/research/README.md`), the workspace is still sized for 64, and anything that is not a multiple of 4 in 4..=64 reads as 32",
        values = "a multiple of 4, 4..=64", affects_numerics = true, tracking = "#109"),
    knob!("TENYAK_GPU_LEASE", Switch, "1", Rule::Eq(&["0"]), Internal, Launcher, ToolsGate, STABLE,
        "`tools/gpu` hands its lease descriptors to the gate; `0` bypasses the lease (debugging only)",
        values = "0"),
    knob!("TENYAK_HC_FUSED", Switch, "on", UNLESS_0, Threshold, Engine, CudaHc, V010,
        "`0` restores the unfused hyper-connection path (whose `normed` / `mix_w` captures are useful when bisecting against upstream); the unfused path rounds differently",
        values = "0 (off) or anything else (on)", affects_numerics = true, tracking = "#109"),
    knob!("TENYAK_HC_FUSED_MIN_T", Integer, "512", Rule::Int { default: 512 }, Threshold, Engine, CudaHc, V010,
        "smallest T on the fused hyper-connection kernels (`TENYAK_HC_FUSED=0` disables them)",
        affects_numerics = true, tracking = "#109"),
    knob!("TENYAK_HOLD", Switch, "on", UNLESS_0, Config, Engine, ModelStore, STABLE,
        "ignore a running `tenyak-hold` (no weight-holder IPC)",
        values = "0 (off) or anything else (on)", gate = Gate::Dropped),
    knob!("TENYAK_KERNEL_DIR", Path, "this checkout's `kernels/`", Rule::Any, Build, Build, CudaBuild, STABLE,
        "read the kernels from another directory (a frozen snapshot)",
        affects_numerics = true, gate = Gate::OwnKernels),
    knob!("TENYAK_KERNEL_FILES", List, "every `.cu` in the kernel directory", Rule::Any, Build, Build, CudaBuild, STABLE,
        "pin a subset; an entry ending in `*` is a prefix (`tenyak_skinny*` = the dispatcher and its 8 shards; a list naming `tenyak_skinny.cu` alone fails at link time, as does one that omits a file another calls)",
        values = "a comma separated list of file names or prefixes", affects_numerics = true),
    knob!("TENYAK_KVQ_FAULT", Integer, "0", Rule::Any, Build, Build, CudaBuild, STABLE,
        "compile-time fault injection for the KV quantiser's end-to-end quality gate: build with `-DTENYAK_KVQ_FAULT=n` (`1`, `2` and `3` each corrupt the scale or the split differently); it is not an environment variable",
        values = "0 (off), 1, 2, 3", source = Source::Define, affects_numerics = true),
    knob!("TENYAK_LOGITS_THREADS", Integer, "1", Rule::Int { default: 1 }, Threshold, Engine, EngineCore, V010,
        "threads widening the bf16 logits staging to f32",
        values = ">= 1", tracking = "#109"),
    knob!("TENYAK_LOOKUP", Switch, "off", OFF_UNLESS_NONZERO, Config, Engine, EngineScheduler, V010,
        "prompt lookup (#61): a per-request 4-gram index over the prompt and the output proposes up to `TENYAK_LOOKUP_K` tokens that the 16-row verify checks next to (or instead of) the drafter's. Exact: the request's own pick decides. Opt-in: +16% on a Rust edit, +7% on a Python edit, 0 to +1% on a file rewrite, −4% on a unified diff, ±0 on prose and code chat (see `docs/research/README.md`). Qwen4 only",
        values = "0 (off) or anything else (on)", experimental = true, tracking = "#61"),
    knob!("TENYAK_LOOKUP_K", Integer, "15", Rule::Int { default: 15 }, Threshold, Engine, EngineScheduler, V010,
        "longest lookup draft (1..15; a draft wider than 7 needs the page of KV it would write: with `--kv-cache-gb` it is trimmed to 7 otherwise)",
        values = "1..15 (clamped)", tracking = "#109"),
    knob!("TENYAK_LOOKUP_MIN", Integer, "6", Rule::Int { default: 6 }, Threshold, Engine, EngineScheduler, V010,
        "shortest match (tokens) that may propose; never below the 4-gram floor",
        values = ">= 4 (clamped)", tracking = "#109"),
    knob!("TENYAK_LT_CACHE", Path, "automatic (`$XDG_CACHE_HOME/tenyak`, else `~/.cache/tenyak`)", Rule::Any, Numerics, Engine,
        CudaShim, STABLE,
        "the cuBLASLt plan cache: `off` disables it, a path overrides where the persisted picks live (per GPU and cuBLASLt version), so results are reproducible on a machine",
        values = "off, or a path", affects_numerics = true),
    knob!("TENYAK_LT_TUNE", Switch, "on", UNLESS_0_PREFIX, Numerics, Engine, CudaShim, STABLE,
        "cuBLASLt autotuning: `0` takes the heuristic's first candidate, because a timed pick can differ from process to process and with it the fp32 summation order",
        values = "a text starting with `0` (off) or anything else (on)", affects_numerics = true),
    knob!("TENYAK_MOE_PIPE_BM", Integer, "128", Rule::Any, Internal, Engine, CudaMoe, STABLE,
        "the pipelined MoE tile height this knob used to A/B (issue #29). `k_moe_gemm_pipe` hardcodes `#define TP_BM 128`, so a smaller tile only changed the sort and the tile count while the kernel still walked 128-row blocks; there is no way to honour a smaller tile without templating the kernel, so the knob is gone rather than left as a footgun. This also invalidates #29's \"BM=64 is 12.4% slower\": that A/B ran through this path",
        values = "none: the reader was removed", source = Source::Historical),
    knob!("TENYAK_MTP_DRAFT_VOCAB", Integer, "per request", Rule::Any, Threshold, Engine, EngineQwen4, V010,
        "force the draft `lm_head` column count (the scheduler picks it per request otherwise); the verify still scores the full vocabulary",
        values = "1..=the vocabulary", tracking = "#109"),
    knob!("TENYAK_NGRAM_MIN_ROWS_PER_THREAD", Integer, "64", Rule::Int { default: 64 }, Threshold, Engine, ModelStore, V010,
        "rows per thread before the gather fans out (8 for a table that does not fit in page cache); never below 1",
        values = ">= 1", tracking = "#109"),
    knob!("TENYAK_NGRAM_THREADS", Integer, "8", Rule::Int { default: 8 }, Threshold, Engine, ModelStore, V010,
        "n-gram gather threads; a value below 1 reads as 8",
        values = ">= 1", tracking = "#109"),
    knob!("TENYAK_NVCC_CACHE", Path, "`target/tenyak-nvcc-cache`", Rule::Any, Build, Build, CudaBuild, STABLE,
        "cache directory for the content-addressed nvcc objects (shared by every profile of that target dir; `rm -rf` it to clear, a full kernel set is ~12 MB)"),
    knob!("TENYAK_NVCC_FLAGS", Text, "none", Rule::Any, Build, Build, CudaBuild, STABLE,
        "extra nvcc arguments (space separated), e.g. `-DSK_UNROLL=4` (part of the cache key)",
        affects_numerics = true),
    knob!("TENYAK_NVCC_JOBS", Integer, "one per core", Rule::Any, Build, Build, CudaBuild, STABLE,
        "parallel nvcc runs",
        values = ">= 1"),
    knob!("TENYAK_QSA_MB_MIN_GROUPS", Integer, "8192", Rule::Int { default: 8192 }, Threshold, Engine, CudaQsa, V010,
        "smallest `max_groups` (32k context) that takes the multi-block select; every setting except `bsearch` produces the same `out_idx` bit for bit",
        values = "> 0", tracking = "#109"),
    knob!("TENYAK_QSA_MB_SLICE", Integer, "4096", Rule::Int { default: 4096 }, Threshold, Engine, CudaQsa, V010,
        "groups per multi-block slice; blocks per row = ceil(max_groups / slice), at most 64 and `256 / T`",
        values = "> 0", tracking = "#109"),
    knob!("TENYAK_QSA_MMA_CHUNK", Integer, "~512 blocks (auto)", Rule::Int { default: -1 }, Threshold, Engine, CudaQsa, V010,
        "group split of the tensor-core scorer; unset sizes it from the shape",
        values = "> 0 (unset = automatic)", affects_numerics = true, tracking = "#109"),
    knob!("TENYAK_QSA_SCORE_GPB", Integer, "64", Rule::Int { default: 64 }, Threshold, Engine, CudaQsa, V010,
        "fewest groups per block of the legacy CUDA-core `k_qsa_score` launch: the fallback for shapes without a decode or tiled instance, and the `TENYAK_CHECK=qsa-selfcheck` reference. The decode scorer (T < 32) sizes its grid from its own occupancy and ignores it; the tiled and tensor-core scorers chunk by themselves. It was 512, which at decode left a 2048-group (8k-token) scan on 5 of 48 SMs",
        values = "> 0", affects_numerics = true, tracking = "#109"),
    knob!("TENYAK_QSA_TM_MIN_GROUPS", Integer, "8192", Rule::Int { default: 8192 }, Threshold, Engine, CudaQsa, V010,
        "smallest `max_groups` that takes the tile-max select; every setting except `bsearch` produces the same `out_idx` bit for bit",
        values = "> 0", tracking = "#109"),
    knob!("TENYAK_SKINNY_BIG_W", Integer, "4", Rule::Int { default: 4 }, Threshold, Engine, CudaSkinny, V010,
        "the skinny GEMM's wide tiling; the coded kernel has one tiling and refuses any other value",
        values = "4", affects_numerics = true, tracking = "#109"),
    knob!("TENYAK_SKIP_MEMGUARD", Switch, "off", ONLY_1, Config, Engine, EngineMem, STABLE,
        "skip the live startup check that refuses a configuration (Qwen4 or Inkling) whose itemised required peak plus the calibrated 3.5625 GiB (3648 MiB, #114) startup allowance does not fit `MemAvailable`, and the live comparisons for a prefix cache's mandatory snapshots/ring and optional choices; structural validation and total/warmer constraints still apply",
        values = "1"),
    knob!("TENYAK_SLICED", Switch, "on", UNLESS_0, Config, Engine, ModelStore, STABLE,
        "`0` promotes stacked expert tensors whole instead of per expert (needs staged promotion and the CUDA virtual memory API)",
        values = "0 (off) or anything else (on)"),
    knob!("TENYAK_SPEC_CALIB", Float, "1", Rule::Float { default: 1.0 }, Swept, Engine, EngineScheduler, STABLE,
        "scales a draft's predicted acceptance before the multi-stream planner weighs it",
        values = ">= 0"),
    knob!("TENYAK_SPEC_COST", Pair, "22.9,1.08 (Qwen4) / 18.0,1.1 (Inkling-2-Mini)", Rule::Any, Swept, Engine,
        EngineScheduler, STABLE,
        "the multi-stream planner's step cost model in milliseconds, `A + B * E[distinct experts per layer]`; the default is per model, so a value is only the default when it equals that model's own pair",
        values = "A,B"),
    knob!("TENYAK_SPEC_MTP_K", Integer, "2 at ≤ 2 streams, else 1", Rule::Any, Swept, Engine, EngineScheduler, STABLE,
        "MTP drafts per stream in a multi-stream step (the default depends on the stream count, so any value is an override)",
        values = "1..7 (clamped)"),
    knob!("TENYAK_SPEC_MULTI", Switch, "on", UNLESS_0, Config, Engine, EngineScheduler, STABLE,
        "speculate only when one request is decoding",
        values = "0 (off) or anything else (on)"),
    knob!("TENYAK_SPEC_ROWS", Integer, "16", Rule::Int { default: 16 }, Swept, Engine, EngineScheduler, STABLE,
        "cap on one multi-stream verify's rows (16 = `ROW_INVARIANT_MAX_T`, the row-invariant maximum); a larger value is clamped to 16",
        values = "1..16"),
    knob!("TENYAK_TOKCACHE_MB", Integer, "64", Rule::Int { default: 64 }, Config, Engine, Serve, STABLE,
        "`tenyak-serve` keeps the token ids of chat segments already encoded (text plus ids, cleared when full), so a later turn encodes only what is new: ~20 ms → under 1 ms at 64k tokens; `0` turns it off",
        values = ">= 0"),
    knob!("TENYAK_WARM", Integer, "1", Rule::Int { default: 1 }, Config, Engine, EngineMem, STABLE,
        "cold start: `0` promote on demand, `1` promote in the background, `2` prefault everything (a control, expected to lose)",
        values = "0 | 1 | 2 (anything else is `2`)"),
    knob!("TENYAK_WARM_THREADS", Integer, "16", Rule::Int { default: 16 }, Threshold, Engine, EngineMem, V010,
        "threads of the weight warmer (`tools/coldboot-repeat` sweeps 12)",
        values = ">= 1", tracking = "#109"),
    knob!("TENYAK_WARM_WINDOW", Integer, "24", Rule::Int { default: 24 }, Threshold, Engine, EngineMem, V010,
        "read-ahead window of the weight warmer; staged promotion has none, so it has no effect (`tools/coldboot-repeat` sweeps 48)",
        values = ">= 1", tracking = "#109"),
];
