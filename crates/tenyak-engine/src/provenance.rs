//! Benchmark provenance and metrics JSON: what `ctxbench`, `multibench` and `nllcheck` write
//! when they are given `--json PATH` (issue #93).  Stdout is unchanged, and without the flag
//! nothing is written, sampled, probed or spawned.
//!
//! This module is the schema's single owner.  The object (`schema_version` 1):
//!
//! ```text
//! { "schema_version": 1, "tool": "ctxbench|multibench|nllcheck", "started_unix_s": int,
//!   "provenance": { "git_sha": str|null, "dirty": bool|null,
//!                   "kernel_id": "64 hex", "numerics_epoch": int, "lt_table_hash": "64 hex",
//!                   "model_fingerprint": "64 hex", "knobs": {name: str},
//!                   "coded": {"phase": str, "matrices": int, "ready_s": num|null},
//!                   "mem_available_start_gib": num|null, "mem_available_min_gib": num|null,
//!                   "gpu_clock_mhz": int|null, "mem_clock_mhz": int|null,
//!                   "cublaslt_version": int, "kv_dtype": str, "holder_mapped": bool,
//!                   "engine": { ... } },
//!   "metrics": { ...per tool... } }
//! ```
//!
//! **Provenance keys.**
//!
//! * `git_sha`, `dirty` — the build stamp (`crates/tenyak-engine/build.rs`), empty meaning
//!   unknown, i.e. `null`.  `dirty` means *tracked build inputs* differ from `git_sha`; the
//!   list is [`BUILD_INPUTS`] (`crates`, `kernels`, `tools/sasscmp`, `Cargo.toml`,
//!   `Cargo.lock`), which `build.rs` includes from the same file, so the stamp and the test
//!   that checks it cannot drift apart.  It is narrower than the gate's whole-tree flag
//!   (`tools/gate`), on purpose, so that editing a doc or another tool neither rebuilds the
//!   engine nor reports a stale bit.
//! * `kernel_id`, `numerics_epoch`, `lt_table_hash` — [`identity`], never `null`: the same
//!   values the prefix store's build identity is built from.  `kernel_id` is
//!   `tenyak_cuda::KERNEL_ID`, the digest of every kernel's canonical SASS (equal for two
//!   builds exactly when `tools/sasscmp` reports IDENTICAL for their objects);
//!   `numerics_epoch` is [`crate::NUMERICS_EPOCH`]; `lt_table_hash` is the head of the
//!   cuBLASLt pick chain, read at the end of the run, after the last timer, so it covers every
//!   pick any measured pass could have used.  Equal hashes mean identical *ordered* picks for
//!   every shape either run touched; a run that tuned extra shapes differs, which errs on the
//!   conservative side.
//! * `model_fingerprint` — [`Engine::prefix_fingerprint`] as 64 lowercase hex digits: the
//!   checkpoint, the per-layer weight format, the KV format and per-slot snapshot geometry and
//!   the active drafter, i.e. the model, not the build.  The geometry it hashes is per token and
//!   per snapshot piece, so it does not move with `--len` or `--slots`; it does move with the KV
//!   dtype and with the drafter.
//! * `knobs` — `knobs::resolved()`: registered, runtime-scoped, non-default, non-secret values
//!   as strings, sorted by name.  A secret is simply absent, name and value alike.
//! * `coded` — the end-of-run [`BenchState`], read fresh after every wait: `phase` is
//!   `none`/`off`/`pending`/`packing`/`ready`, `matrices` is 0 and `ready_s` `null` when the
//!   coded copy is unavailable.
//! * `mem_available_start_gib` — one `MemAvailable` read before the model loads, in GiB;
//!   `null` when that read fails.
//! * `mem_available_min_gib` — the **sampled minimum, 100 ms**, of `MemAvailable` in GiB over
//!   every successful read of the run, the start read included.  `null` when the sampler
//!   thread could not be spawned or no read succeeded; one failed read skips its sample, never
//!   erases an earlier valid one and is never recorded as 0.
//! * `gpu_clock_mhz`, `mem_clock_mhz` — end-of-run NVML snapshots, never averages.  `null`
//!   where NVML is unavailable, the device count is not 1, or the domain is unsupported (the
//!   memory domain on GB10, for one).
//! * `cublaslt_version` — [`cublaslt_version`], `cublasLtGetVersion()`.
//! * `kv_dtype` — `Engine::kv_dtype().name()`; `holder_mapped` — a weight holder's arena is
//!   mapped into this process.
//! * `engine` — [`crate::EngineSpec::to_provenance_json`]: what the engine was asked to be
//!   (architecture, sizes, KV format and pool, which drafters, draft length, the engine's
//!   check values, warm settings and planned start-up attachments).  It never holds a path;
//!   `model_fingerprint` identifies the model.  Absent from files older than the key.
//!
//! **Never serialized:** the knob observation, the banner, the environment, argv, user paths,
//! logs, prompt or reference text, or per-token data.
//!
//! **Metrics** are what the run already prints, under stable keys, unrounded (counts are
//! integers, floats keep their full value; a non-finite one is `null`):
//!
//! * `ctxbench`: `slots, len, chunk, decode, repeat, warm_first, wait_resident, load_s,
//!   state_gib, workspace_gib`, nullable `warm_first_s` / `warm_first_resident_gib`,
//!   nullable `resident_s` / `resident_gib`, and `passes[]` in pass order — `pass` (1-based),
//!   `steady`, nullable `barrier_s`, `chunks[] {done, n, ms, tps}`, `prefill_s`,
//!   `prefill_tps`, `prefill_ms_per_token`, `first_chunk_ms`, `last_chunk_ms`, `chunk_growth`,
//!   nullable `coded_wait_s` / `coded_matrices` / `coded_ready_s`, `decode_s`,
//!   `decode_ms_per_step`, `decode_tps`, `decode_ms_per_token`, `state {prefill, decode,
//!   after}`, `graphs`, nullable `promotion {tensors, malloc_s, copy_s, drop_s, total_s, gib,
//!   gb_per_s}` (null when nothing was promoted) and nullable `profile {decode, prefill}`,
//!   each `{calls, wall_s, total_s, stages: {name: s}}` (null unless `TENYAK_DEBUG=profile` is on).
//! * `multibench`: `prompt_tokens[], decode, repeat, slots, max_len, budget`, nullable
//!   `kv_cache_bytes`, `spec_k`, nullable `drafter`, `readahead_dropped`, nullable `cmp[]`
//!   `{request, len, ref_len, matched, identical, first_diff}` (`matched` counts the leading
//!   tokens that agree: the first differing index, or the compared length; `identical` needs
//!   equal tokens *and* the same length, so a truncated or extended run is not identical;
//!   `first_diff` is that index or `null`), nullable `summary {cold_tps,
//!   steady_mean_tps, steady_min_tps, steady_max_tps}`, and `passes[]` — `pass`, `steady`,
//!   nullable `barrier_s`, `prefill_first_ms`, `decode_tokens`, `decode_ms`, `decode_tps`,
//!   `steps`, `spec_steps`, `drafts`, `accepted`, `state {before, after}`, `graphs`, nullable
//!   `lookup {drafts, tokens, accepted}` and `spec_timing {verify_ms, rollback_ms, rollbacks,
//!   sync_ms, draft_ms, step_ms}`, `kv` (`{kind: "dense", state_gib, live_peak}` or
//!   `{kind: "pooled", used_peak_gib, budget_gib, state_gib, total_peak_gib, live_peak,
//!   grows, map_ms, releases, preemptions, evictions, unfit}`) and `matches_pass1` (null on
//!   pass 1).
//! * `multibench --mixed` (#105): `mixed {agents, decode, long_len, long_after, long_decode,
//!   repeat, budget, prefill_chunk, overlap, alone, whole, agents_ttft_ms, long_ttft_ms,
//!   queue_max_ms, min_avail_gib, verdict}` — all four of `overlap` / `alone` / `whole` /
//!   `agents_ttft_ms` are `{n, p50_ms, p95_ms, p99_ms, mean_ms}` (null when the window holds
//!   no interval), `long_ttft_ms` is the median over the timed passes,
//!   `queue_max_ms` the largest queue time and `min_avail_gib` the 100 ms host minimum
//!   across them; `verdict` is `"identical"` (a failed run never writes the file).
//! * `multibench --trace` (#105): `trace {turns, agents, slots, repeat, budget,
//!   prefill_chunk, ttft_ms, itl_ms, queue_ms, min_avail_gib}`, the three pooled samples in
//!   the same `{n, p50_ms, p95_ms, p99_ms, mean_ms}` shape.
//! * `nllcheck`: `positions, chunk, decode, mean_nll, ppl, kld_k, kld_stride,
//!   kld_tail_stride`, nullable `kld_reference {positions, mean_captured_mass}`, nullable
//!   `kld` and `tail_kld` (`{positions, mean, p99, mean_captured_mass}`), nullable
//!   `comparison {agree, compared, mean_nll, ref_mean_nll, mean_dnll, mean_abs_dnll,
//!   max_abs_dnll}` and nullable `tail_comparison {agree, compared, mean_dnll,
//!   mean_abs_dnll}`.
//!
//! **Consumers.**  Read the file only after exit 0 and use a fresh path per run: a failed run
//! never reaches [`Run::finish`], so an older file at `PATH` survives it untouched.  Compare
//! steady passes (`passes[].steady`), not the cold one.

use std::ffi::{CStr, OsString};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde_json::{Map, Value};

use crate::benchstate::{self, BenchState};
use crate::memguard;
use crate::runner::GraphStats;
use crate::Engine;

/// The schema version every writer emits.
pub const SCHEMA_VERSION: u64 = 1;

/// How often the memory sampler reads `MemAvailable`.
const SAMPLE: Duration = Duration::from_millis(100);

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

extern "C" {
    /// cuBLASLt's own version (`size_t`); the shim already reads it for its cache name.
    fn cublasLtGetVersion() -> usize;
}

#[path = "build_inputs.rs"]
mod build_inputs;

/// The tracked paths `dirty` is scoped to: `crates`, `kernels`, `tools/sasscmp`,
/// `Cargo.toml` and `Cargo.lock`.  `build.rs` includes the same file, so the stamp and the
/// provenance test read one list.
pub use build_inputs::BUILD_INPUTS;

/// `cublasLtGetVersion()`, the one reader of that symbol in the engine (#99 reuses this).
pub fn cublaslt_version() -> usize {
    // SAFETY: a pure library query with no handle, no device and no allocation.
    unsafe { cublasLtGetVersion() }
}

// ---- the --json argument ------------------------------------------------

/// One of a bin's other path arguments, for the collision check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathArg<'a> {
    /// A file the bin reads or writes: the JSON path may not equal it.
    File(&'a str),
    /// A directory the bin writes into: the JSON path may not equal it or sit inside it.
    Dir(&'a str),
}

/// Parse one `--json PATH` out of `args`.
///
/// Pure: it starts nothing and writes nothing.  `Ok(None)` when the flag is absent, so a bin
/// without it constructs no [`Run`] at all.  A duplicate flag, a missing, empty or `--`-shaped
/// value, or a path that collides with one of `others` is an `Err` for the caller to refuse
/// with `benchstate::fail` (exit 2), before any model work.
pub fn parse_json_arg(args: &[String], others: &[PathArg<'_>]) -> Result<Option<PathBuf>, String> {
    let mut found: Option<&str> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] != "--json" {
            i += 1;
            continue;
        }
        let value = args.get(i + 1).ok_or("--json: missing PATH")?;
        if found.is_some() {
            return Err("--json: given twice".to_string());
        }
        if value.is_empty() {
            return Err("--json: empty PATH".to_string());
        }
        if value.starts_with("--") {
            return Err(format!("--json: {value}: expected a PATH, not another flag"));
        }
        found = Some(value.as_str());
        i += 2;
    }
    let Some(value) = found else { return Ok(None) };
    let json = normalize(Path::new(value));
    for other in others {
        match other {
            PathArg::File(p) => {
                if json == normalize(Path::new(p)) {
                    return Err(format!("--json: {value}: the same file as {p}"));
                }
            }
            PathArg::Dir(p) => {
                let dir = normalize(Path::new(p));
                if json == dir || json.starts_with(&dir) {
                    return Err(format!("--json: {value}: inside {p}"));
                }
            }
        }
    }
    Ok(Some(PathBuf::from(value)))
}

/// The path two arguments name, as absolute as the filesystem allows: against the cwd, with
/// `.` (and a `..` that a normal component precedes) folded away, then the deepest existing
/// ancestor canonicalized and the rest appended.  So `./tmp/out` and `tmp/out/run.json`
/// compare correctly even before `tmp/out` exists.
fn normalize(p: &Path) -> PathBuf {
    let abs = if p.is_absolute() {
        p.to_path_buf()
    } else {
        std::env::current_dir().map(|c| c.join(p)).unwrap_or_else(|_| p.to_path_buf())
    };
    let mut clean = PathBuf::new();
    for c in abs.components() {
        match c {
            Component::CurDir => {}
            Component::ParentDir => match clean.components().next_back() {
                Some(Component::Normal(_)) => {
                    clean.pop();
                }
                _ => clean.push(c.as_os_str()),
            },
            other => clean.push(other.as_os_str()),
        }
    }
    let mut rest: Vec<OsString> = Vec::new();
    let mut cur = clean.clone();
    loop {
        if let Ok(c) = std::fs::canonicalize(&cur) {
            let mut out = c;
            for r in rest.iter().rev() {
                out.push(r);
            }
            return out;
        }
        let Some(name) = cur.file_name().map(|n| n.to_os_string()) else { return clean };
        rest.push(name);
        cur.pop();
        if cur.as_os_str().is_empty() {
            return clean;
        }
    }
}

// ---- the run ------------------------------------------------------------

/// One `--json` run: the recorder, from before the model loads until [`Run::finish`].
///
/// The sampler is a host-only thread that never touches the `Engine` or CUDA; the bin keeps
/// every measured value typed until the last timer has stopped and passes it to
/// [`Run::finish`] as `metrics`.
pub struct Run {
    tool: &'static str,
    path: PathBuf,
    started_unix_s: u64,
    mem_start: Option<u64>,
    mem_min: Arc<Mutex<Option<u64>>>,
    spawned: bool,
    stop: Option<mpsc::Sender<()>>,
    sampler: Option<std::thread::JoinHandle<()>>,
}

impl Run {
    /// Start recording for `tool` into `path`.  Call it before the load timer, and only when
    /// the flag was given.
    pub fn start(tool: &'static str, path: PathBuf) -> Run {
        let started_unix_s = SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let mem_start = memguard::mem_available();
        let mem_min = Arc::new(Mutex::new(mem_start));
        let (stop, sampler) = spawn_sampler(Arc::clone(&mem_min), memguard::mem_available);
        Run {
            tool,
            path,
            started_unix_s,
            mem_start,
            mem_min,
            spawned: sampler.is_some(),
            stop,
            sampler,
        }
    }

    fn sample(&self) {
        if let Some(b) = memguard::mem_available() {
            let mut min = self.mem_min.lock().expect("memory minimum");
            *min = Some(min.map_or(b, |m| m.min(b)));
        }
    }

    fn stop(&mut self) {
        // dropping the sender disconnects the receiver, which also ends the thread
        self.stop.take();
        if let Some(h) = self.sampler.take() {
            let _ = h.join();
        }
    }

    /// Write the file.  Call it after every check, wait, comparison and `--save` write, while
    /// the engine is still alive: `last` is the fresh end-of-run [`BenchState`] the bin reads
    /// right before this call, and `metrics` is what the run printed.
    ///
    /// A write failure is a failure of the run (`benchstate::fail`, exit 2), after the text
    /// output, so no success is implied.  An aborted run never gets here.
    pub fn finish(mut self, engine: &Engine, last: &BenchState, metrics: Value) {
        self.sample();
        self.stop();
        // every timer has stopped: the clocks are an end-of-run snapshot, read once
        let (gpu_clock_mhz, mem_clock_mhz) = clocks();
        let stamp = Stamp {
            tool: self.tool,
            started_unix_s: self.started_unix_s,
            // read at the end of the run, with the engine alive
            identity: identity(engine),
            model_fingerprint: engine.prefix_fingerprint(),
            knobs: knobs::resolved(),
            coded: *last,
            mem_available_start_gib: self.mem_start.map(memguard::gib),
            mem_available_min_gib: if self.spawned { self.min_gib() } else { None },
            gpu_clock_mhz,
            mem_clock_mhz,
            cublaslt_version: cublaslt_version(),
            kv_dtype: engine.kv_dtype().name(),
            holder_mapped: engine.store().is_imported(),
            engine: engine.spec().to_provenance_json(),
            metrics,
        };
        let text = match serde_json::to_string_pretty(&build(stamp)) {
            Ok(t) => format!("{t}\n"),
            Err(e) => benchstate::fail(&format!("{}: --json: {e}", self.tool)),
        };
        if let Err(e) = write_atomic(&self.path, &text) {
            benchstate::fail(&format!("{}: --json: {e}", self.tool));
        }
    }

    fn min_gib(&self) -> Option<f64> {
        self.mem_min.lock().expect("memory minimum").map(memguard::gib)
    }
}

impl Drop for Run {
    fn drop(&mut self) {
        self.stop();
    }
}

/// The sampler: one read every [`SAMPLE`], the running minimum over the successful ones.
fn spawn_sampler(
    min: Arc<Mutex<Option<u64>>>,
    probe: impl Fn() -> Option<u64> + Send + 'static,
) -> (Option<mpsc::Sender<()>>, Option<std::thread::JoinHandle<()>>) {
    let (tx, rx) = mpsc::channel::<()>();
    let handle = std::thread::Builder::new()
        .name("provenance-mem".to_string())
        .spawn(move || loop {
            match rx.recv_timeout(SAMPLE) {
                Ok(()) | Err(RecvTimeoutError::Disconnected) => break,
                Err(RecvTimeoutError::Timeout) => {
                    if let Some(b) = probe() {
                        let mut g = min.lock().expect("memory minimum");
                        *g = Some(g.map_or(b, |m| m.min(b)));
                    }
                }
            }
        })
        .ok();
    (Some(tx), handle)
}

// ---- identity and the environment ---------------------------------------

/// The build identity: `kernel_id`, `numerics_epoch` and `lt_table_hash`, each read from the
/// symbol the prefix store's build identity reads, never recomputed.  `lt_table_hash` is taken
/// here, in [`Run::finish`] after the last timer, so it covers every pick a measured pass could
/// have used.
pub fn identity(_engine: &Engine) -> Map<String, Value> {
    let mut m = Map::new();
    m.insert("kernel_id".to_string(), Value::from(tenyak_cuda::kernel_id_hex()));
    m.insert("numerics_epoch".to_string(), Value::from(crate::NUMERICS_EPOCH));
    m.insert("lt_table_hash".to_string(), Value::from(crate::fingerprint::lt_table_hash()));
    m
}

/// `(SM MHz, memory MHz)` as NVML reports them at this instant, or `None` per domain.
///
/// No link-time dependency and no subprocess: `libnvidia-ml.so.1` is opened, used and closed
/// here, and every failure (no library, no symbol, init refused, a device count other than
/// one, an unsupported domain) is `None`, never an error.
pub fn clocks() -> (Option<u32>, Option<u32>) {
    clocks_from(c"libnvidia-ml.so.1")
}

fn clocks_from(lib: &CStr) -> (Option<u32>, Option<u32>) {
    use std::os::raw::{c_int, c_uint, c_void};

    const NVML_SUCCESS: c_int = 0;
    const NVML_CLOCK_SM: c_int = 1;
    const NVML_CLOCK_MEM: c_int = 2;

    // SAFETY: every pointer is checked before use, every function pointer comes from `dlsym`
    // on the library just opened, and `nvmlShutdown` / `dlclose` run on every path after a
    // successful init / open.
    unsafe {
        let handle = libc::dlopen(lib.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
        if handle.is_null() {
            return (None, None);
        }
        let sym = |name: &CStr| -> Option<*mut c_void> {
            let p = libc::dlsym(handle, name.as_ptr());
            (!p.is_null()).then_some(p)
        };
        let (init, count, by_index, clock, shutdown) = (
            sym(c"nvmlInit_v2"),
            sym(c"nvmlDeviceGetCount_v2"),
            sym(c"nvmlDeviceGetHandleByIndex_v2"),
            sym(c"nvmlDeviceGetClockInfo"),
            sym(c"nvmlShutdown"),
        );
        let (Some(init), Some(count), Some(by_index), Some(clock), Some(shutdown)) =
            (init, count, by_index, clock, shutdown)
        else {
            libc::dlclose(handle);
            return (None, None);
        };
        let init: unsafe extern "C" fn() -> c_int = std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> c_int>(init);
        let count: unsafe extern "C" fn(*mut c_uint) -> c_int =
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_uint) -> c_int>(count);
        let by_index: unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int =
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int>(by_index);
        let clock: unsafe extern "C" fn(*mut c_void, c_int, *mut c_uint) -> c_int = std::mem::transmute::<
            *mut c_void,
            unsafe extern "C" fn(*mut c_void, c_int, *mut c_uint) -> c_int,
        >(clock);
        let shutdown: unsafe extern "C" fn() -> c_int =
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> c_int>(shutdown);

        if init() != NVML_SUCCESS {
            libc::dlclose(handle);
            return (None, None);
        }
        let mut devices: c_uint = 0;
        if count(&mut devices) != NVML_SUCCESS || devices != 1 {
            shutdown();
            libc::dlclose(handle);
            return (None, None);
        }
        let mut device: *mut c_void = std::ptr::null_mut();
        if by_index(0, &mut device) != NVML_SUCCESS || device.is_null() {
            shutdown();
            libc::dlclose(handle);
            return (None, None);
        }
        let read = |domain: c_int| -> Option<u32> {
            let mut mhz: c_uint = 0;
            (clock(device, domain, &mut mhz) == NVML_SUCCESS).then_some(mhz as u32)
        };
        let out = (read(NVML_CLOCK_SM), read(NVML_CLOCK_MEM));
        shutdown();
        libc::dlclose(handle);
        out
    }
}

// ---- projections --------------------------------------------------------

/// `num` for a measured value: `null` when it is not finite, the full value otherwise.
pub fn num(x: f64) -> Value {
    if x.is_finite() {
        Value::from(x)
    } else {
        Value::Null
    }
}

/// A 32-byte digest as 64 lowercase hex digits.
pub fn hex(d: [u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// A [`BenchState`] as the seven fields the `state` lines print.
pub fn state(s: &BenchState) -> Value {
    serde_json::json!({
        "resident": s.resident,
        "warming": s.warming,
        "resident_gib": num(s.resident_gib),
        "coded": benchstate::phase_name(s.coded),
        "coded_matrices": s.coded_matrices,
        "coded_ready_s": s.coded_ready_s.map_or(Value::Null, num),
        "graphs": s.graphs,
    })
}

/// The end-of-run coded-copy summary: the phase, the matrices and when it became ready.
pub fn coded(s: &BenchState) -> Value {
    serde_json::json!({
        "phase": benchstate::phase_name(s.coded),
        "matrices": s.coded_matrices,
        "ready_s": s.coded_ready_s.map_or(Value::Null, num),
    })
}

/// One pass's CUDA-graph counters (`GraphStats::since` delta), the passes they add up to and
/// whether they explain the cache's graph count.  An inconsistency is data, never a failure.
pub fn graphs(d: &GraphStats, before: usize, after: usize) -> Value {
    serde_json::json!({
        "hits": d.hits,
        "captures": d.captures,
        "capture_failures": d.capture_failures,
        "misses_eager": d.misses_eager,
        "eager_steps_ungraphable": d.eager_steps_ungraphable,
        "flushes": d.flushes,
        "evicted_entries": d.evicted_entries,
        "invalidated_entries": d.invalidated_entries,
        "steps": d.steps(),
        "consistent": d.explains(before, after),
    })
}

/// The resolved knobs as an object of name to string.
pub fn knobs_json(pairs: &[(&str, String)]) -> Value {
    let mut m = Map::new();
    for (name, value) in pairs {
        m.insert((*name).to_string(), Value::String(value.clone()));
    }
    Value::Object(m)
}

/// One `--cmp` row of `multibench`: counts only, never a token sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CmpRow {
    pub request: usize,
    /// this run's output length
    pub len: usize,
    /// the saved reference's length
    pub ref_len: usize,
    /// the leading tokens that agree: the first differing index, or the compared length
    pub matched: usize,
    /// every compared token equal *and* the same length
    pub identical: bool,
    /// the first differing token index, when the compared prefix has one
    pub first_diff: Option<usize>,
}

/// The `--cmp` row for one request: `reference` is the saved output, `candidate` this run's.
///
/// `identical` needs the same length as well as equal tokens: a candidate that stops early (or
/// runs longer) matches every compared token and is still not identical, which is what the text
/// prints (`identical over N tokens, lengths A vs B`, a line the gate's
/// `identical over \d+ tokens$` does not match).  `matched` counts the leading tokens that
/// agree, not the compared length.
pub fn cmp_row(request: usize, reference: &[u32], candidate: &[u32]) -> CmpRow {
    let m = reference.len().min(candidate.len());
    let diff = (0..m).find(|&j| reference[j] != candidate[j]);
    CmpRow {
        request,
        len: candidate.len(),
        ref_len: reference.len(),
        matched: diff.unwrap_or(m),
        identical: diff.is_none() && reference.len() == candidate.len(),
        first_diff: diff,
    }
}

/// Everything [`Run::finish`] reads from the process, typed until the object is built.
pub struct Stamp {
    pub tool: &'static str,
    pub started_unix_s: u64,
    /// [`identity`]'s three keys.
    pub identity: Map<String, Value>,
    pub model_fingerprint: [u8; 32],
    pub knobs: Vec<(&'static str, String)>,
    pub coded: BenchState,
    pub mem_available_start_gib: Option<f64>,
    pub mem_available_min_gib: Option<f64>,
    pub gpu_clock_mhz: Option<u32>,
    pub mem_clock_mhz: Option<u32>,
    pub cublaslt_version: usize,
    pub kv_dtype: &'static str,
    pub holder_mapped: bool,
    /// [`crate::EngineSpec::to_provenance_json`].
    pub engine: Value,
    pub metrics: Value,
}

/// The whole object, from a [`Stamp`].  Pure: the unit tests build one with a fake identity.
pub fn build(s: Stamp) -> Value {
    let mut provenance = s.identity;
    provenance.insert("git_sha".to_string(), git_sha().map_or(Value::Null, Value::String));
    provenance.insert("dirty".to_string(), git_dirty().map_or(Value::Null, Value::Bool));
    provenance.insert("model_fingerprint".to_string(), Value::String(hex(s.model_fingerprint)));
    provenance.insert("knobs".to_string(), knobs_json(&s.knobs));
    provenance.insert("coded".to_string(), coded(&s.coded));
    provenance.insert("mem_available_start_gib".to_string(), s.mem_available_start_gib.map_or(Value::Null, num));
    provenance.insert("mem_available_min_gib".to_string(), s.mem_available_min_gib.map_or(Value::Null, num));
    provenance.insert("gpu_clock_mhz".to_string(), s.gpu_clock_mhz.map_or(Value::Null, Value::from));
    provenance.insert("mem_clock_mhz".to_string(), s.mem_clock_mhz.map_or(Value::Null, Value::from));
    provenance.insert("cublaslt_version".to_string(), Value::from(s.cublaslt_version));
    provenance.insert("kv_dtype".to_string(), Value::String(s.kv_dtype.to_string()));
    provenance.insert("holder_mapped".to_string(), Value::Bool(s.holder_mapped));
    provenance.insert("engine".to_string(), s.engine);
    serde_json::json!({
        "schema_version": SCHEMA_VERSION,
        "tool": s.tool,
        "started_unix_s": s.started_unix_s,
        "provenance": Value::Object(provenance),
        "metrics": s.metrics,
    })
}

/// The build stamp's SHA, `None` when the build could not read one.
fn git_sha() -> Option<String> {
    let v = env!("BENCH_GIT_SHA");
    (!v.is_empty()).then(|| v.to_string())
}

/// The build stamp's dirty bit, `None` when the build could not answer.
fn git_dirty() -> Option<bool> {
    match env!("BENCH_GIT_DIRTY") {
        "1" => Some(true),
        "0" => Some(false),
        _ => None,
    }
}

// ---- the write ----------------------------------------------------------

/// Write `text` to `path` atomically: a sibling temp file created with `create_new`, synced,
/// then renamed into place.  The temp name appends `.tmp.<pid>.<seq>` to the path's own
/// `OsString` (`Path::with_extension` would replace `.json`), so parallel writers in one
/// process cannot collide.
///
/// The temp file is removed only when *this* call created it: a `create_new` that fails
/// because something already sits at the temp name leaves that file alone.
fn write_atomic(path: &Path, text: &str) -> Result<(), String> {
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(format!(".tmp.{}.{}", std::process::id(), TEMP_SEQ.fetch_add(1, Ordering::Relaxed)));
    let tmp = PathBuf::from(tmp);
    // `create_new` first, and outside the cleanup below: a pre-existing file at the temp name
    // is not ours to remove
    let mut f = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let written = f.write_all(text.as_bytes()).and_then(|()| f.sync_all());
    drop(f);
    let written = written.and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written.map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    fn args(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    fn scratch(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("tenyak-provenance-{}-{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("scratch dir");
        dir
    }

    fn entries(dir: &Path) -> Vec<String> {
        let mut v: Vec<String> = std::fs::read_dir(dir)
            .expect("read dir")
            .map(|e| e.expect("entry").file_name().to_string_lossy().into_owned())
            .collect();
        v.sort();
        v
    }

    #[test]
    fn json_arg_absent_present_and_malformed() {
        assert_eq!(parse_json_arg(&args(&["ctxbench", "M", "--len", "8"]), &[]), Ok(None));
        assert_eq!(
            parse_json_arg(&args(&["ctxbench", "M", "--json", "out.json"]), &[]),
            Ok(Some(PathBuf::from("out.json")))
        );
        // the flag's value is never re-read as a flag, wherever it sits
        assert_eq!(
            parse_json_arg(&args(&["ctxbench", "--json", "out.json", "M"]), &[]),
            Ok(Some(PathBuf::from("out.json")))
        );
        assert_eq!(parse_json_arg(&args(&["--json", "a.json", "--json", "b.json"]), &[]).unwrap_err(), "--json: given twice");
        assert_eq!(parse_json_arg(&args(&["ctxbench", "--json"]), &[]).unwrap_err(), "--json: missing PATH");
        assert_eq!(parse_json_arg(&args(&["ctxbench", "--json", ""]), &[]).unwrap_err(), "--json: empty PATH");
        assert_eq!(
            parse_json_arg(&args(&["ctxbench", "--json", "--decode", "8"]), &[]).unwrap_err(),
            "--json: --decode: expected a PATH, not another flag"
        );
    }

    #[test]
    fn json_arg_refuses_a_collision() {
        let dir = scratch("collide");
        let save = dir.join("save");
        std::fs::create_dir_all(&save).expect("save dir");
        let file = dir.join("prompt.ids");
        std::fs::write(&file, "1 2 3").expect("prompt");
        let save_s = save.to_string_lossy().into_owned();
        let file_s = file.to_string_lossy().into_owned();
        // the same file, and a file inside a directory argument
        for (json, other, want) in [
            (file.clone(), PathArg::File(&file_s), "the same file as"),
            (save.join("run.json"), PathArg::Dir(&save_s), "inside"),
            (save.clone(), PathArg::Dir(&save_s), "inside"),
        ] {
            let e = parse_json_arg(&args(&["--json", &json.to_string_lossy()]), &[other]).unwrap_err();
            assert!(e.contains(want), "{e}");
        }
        // a sibling of the directory, and the directory spelled differently, are fine
        let ok = save.join("..").join("run.json");
        assert!(parse_json_arg(&args(&["--json", &ok.to_string_lossy()]), &[PathArg::Dir(&save_s)]).is_ok());
        let dotted = dir.join(".").join("save").join("..").join("run.json");
        assert!(parse_json_arg(&args(&["--json", &dotted.to_string_lossy()]), &[PathArg::Dir(&save_s)]).is_ok());
        // a directory that does not exist yet still collides with its own children
        let fresh = dir.join("fresh");
        let fresh_s = fresh.to_string_lossy().into_owned();
        let e = parse_json_arg(&args(&["--json", &fresh.join("run.json").to_string_lossy()]), &[PathArg::Dir(&fresh_s)])
            .unwrap_err();
        assert!(e.contains("inside"), "{e}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_write_replaces_and_leaves_no_temp() {
        let dir = scratch("write");
        let path = dir.join("run.json");
        write_atomic(&path, "{\"a\":1}\n").expect("write");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\"a\":1}\n");
        write_atomic(&path, "{\"a\":2}\n").expect("rewrite");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "{\"a\":2}\n");
        assert_eq!(entries(&dir), vec!["run.json".to_string()]);
        // the temp name keeps the `.json` suffix rather than replacing it
        let mut want = path.as_os_str().to_os_string();
        want.push(format!(".tmp.{}.0", std::process::id()));
        assert_eq!(PathBuf::from(want).file_name(), Some(OsStr::new(&format!("run.json.tmp.{}.0", std::process::id()))));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_write_fails_where_it_cannot_create() {
        // the parent is a regular file, not a directory
        let dir = scratch("nodir");
        let parent = dir.join("not-a-dir");
        std::fs::write(&parent, "kept").expect("parent");
        let e = write_atomic(&parent.join("run.json"), "x").unwrap_err();
        assert!(e.contains("run.json"), "{e}");
        assert_eq!(std::fs::read_to_string(&parent).unwrap(), "kept");
        assert_eq!(entries(&dir), vec!["not-a-dir".to_string()]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_write_removes_its_temp_when_the_rename_fails() {
        // the target is a directory, so the rename fails after the temp file exists
        let dir = scratch("rename");
        let path = dir.join("run.json");
        std::fs::create_dir_all(&path).expect("target dir");
        std::fs::write(path.join("kept"), "kept").expect("kept");
        assert!(write_atomic(&path, "x").is_err());
        assert_eq!(entries(&dir), vec!["run.json".to_string()]);
        assert_eq!(std::fs::read_to_string(path.join("kept")).unwrap(), "kept");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn atomic_write_keeps_the_old_file_when_the_temp_name_is_taken() {
        // root ignores directory permissions, so take every temp name this process can pick
        // next instead: `create_new` then fails, and neither the older file nor the file that
        // already sat at the temp name (not ours) may be touched
        let dir = scratch("kept");
        let path = dir.join("run.json");
        std::fs::write(&path, "older").expect("older");
        let base = TEMP_SEQ.load(Ordering::Relaxed);
        let mut blocked = Vec::new();
        for seq in base..base + 64 {
            let mut name = path.as_os_str().to_os_string();
            name.push(format!(".tmp.{}.{seq}", std::process::id()));
            let p = PathBuf::from(name);
            std::fs::write(&p, "not ours").expect("block");
            blocked.push(p);
        }
        let e = write_atomic(&path, "newer").unwrap_err();
        assert!(e.contains("run.json"), "{e}");
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "older");
        for p in &blocked {
            assert_eq!(std::fs::read_to_string(p).unwrap(), "not ours", "{} must survive", p.display());
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn num_is_null_for_a_non_finite_value() {
        assert_eq!(num(1.5), Value::from(1.5));
        assert_eq!(num(0.0), Value::from(0.0));
        assert_eq!(num(f64::NAN), Value::Null);
        assert_eq!(num(f64::INFINITY), Value::Null);
        assert_eq!(num(f64::NEG_INFINITY), Value::Null);
    }

    #[test]
    fn fingerprint_is_64_lowercase_hex_digits() {
        let d = [0x0fu8; 32];
        let h = hex(d);
        assert_eq!(h.len(), 64);
        assert!(h.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)), "{h}");
        assert_eq!(h, "0f".repeat(32));
        let mut mixed = [0u8; 32];
        mixed[0] = 0xab;
        mixed[31] = 0x01;
        assert_eq!(hex(mixed), format!("ab{}01", "00".repeat(30)));
    }

    fn sample_state() -> BenchState {
        BenchState {
            resident: true,
            warming: false,
            resident_gib: 67.7,
            coded: crate::coded::CodedPhase::Ready,
            coded_matrices: 157,
            coded_ready_s: Some(4.5),
            graphs: 12,
        }
    }

    #[test]
    fn state_and_coded_key_sets() {
        let s = sample_state();
        let v = state(&s);
        let keys: Vec<&str> = v.as_object().unwrap().keys().map(|k| k.as_str()).collect();
        assert_eq!(
            keys,
            ["resident", "warming", "resident_gib", "coded", "coded_matrices", "coded_ready_s", "graphs"]
        );
        assert_eq!(v["coded"], Value::from("ready"));
        assert_eq!(v["coded_matrices"], Value::from(157));
        assert_eq!(v["coded_ready_s"], Value::from(4.5));
        assert_eq!(v["graphs"], Value::from(12));
        let c = coded(&s);
        let keys: Vec<&str> = c.as_object().unwrap().keys().map(|k| k.as_str()).collect();
        assert_eq!(keys, ["phase", "matrices", "ready_s"]);
        let none = BenchState {
            coded: crate::coded::CodedPhase::Absent,
            coded_matrices: 0,
            coded_ready_s: None,
            ..s
        };
        assert_eq!(coded(&none), serde_json::json!({"phase": "none", "matrices": 0, "ready_s": null}));
        assert_eq!(state(&none)["coded_ready_s"], Value::Null);
    }

    #[test]
    fn graphs_key_set_and_consistency() {
        let base = GraphStats { hits: 10, captures: 4, ..GraphStats::default() };
        let now = GraphStats {
            hits: 40,
            captures: 9,
            capture_failures: 1,
            misses_eager: 2,
            eager_steps_ungraphable: 3,
            flushes: 1,
            evicted_entries: 2,
            invalidated_entries: 1,
        };
        let d = now.since(&base);
        let v = graphs(&d, 12, 18);
        let keys: Vec<&str> = v.as_object().unwrap().keys().map(|k| k.as_str()).collect();
        assert_eq!(
            keys,
            [
                "hits",
                "captures",
                "capture_failures",
                "misses_eager",
                "eager_steps_ungraphable",
                "flushes",
                "evicted_entries",
                "invalidated_entries",
                "steps",
                "consistent"
            ]
        );
        assert_eq!(v["hits"], Value::from(30));
        assert_eq!(v["captures"], Value::from(5));
        assert_eq!(v["steps"], Value::from(30 + 5 + 1 + 2 + 3));
        // 12 + 5 captured - 2 evicted - 1 invalidated == 14, not 18: data, not a failure
        assert_eq!(v["consistent"], Value::Bool(false));
        assert_eq!(graphs(&d, 12, 14)["consistent"], Value::Bool(true));
    }

    #[test]
    fn knobs_json_maps_names_to_strings() {
        let v = knobs_json(&[("A", "1".to_string()), ("B", "two".to_string())]);
        assert_eq!(v, serde_json::json!({"A": "1", "B": "two"}));
        assert_eq!(knobs_json(&[]), serde_json::json!({}));
    }

    #[test]
    fn cmp_row_identical_needs_the_same_length() {
        assert_eq!(
            cmp_row(0, &[1, 2, 3], &[1, 2, 3]),
            CmpRow { request: 0, len: 3, ref_len: 3, matched: 3, identical: true, first_diff: None }
        );
        // a candidate that stops early matches every compared token and is still not identical
        assert_eq!(
            cmp_row(1, &[1, 2, 3, 4], &[1, 2, 3]),
            CmpRow { request: 1, len: 3, ref_len: 4, matched: 3, identical: false, first_diff: None }
        );
        // ... and one that runs longer
        assert_eq!(
            cmp_row(2, &[1, 2], &[1, 2, 3]),
            CmpRow { request: 2, len: 3, ref_len: 2, matched: 2, identical: false, first_diff: None }
        );
        // nothing to compare: equal only when both sides are empty
        assert!(cmp_row(3, &[], &[]).identical);
        assert!(!cmp_row(4, &[], &[1]).identical);
    }

    #[test]
    fn cmp_row_counts_the_matching_prefix() {
        // a token diff at position j: `matched` is j, not the compared length
        assert_eq!(
            cmp_row(0, &[1, 2, 3, 4], &[1, 2, 9, 4]),
            CmpRow { request: 0, len: 4, ref_len: 4, matched: 2, identical: false, first_diff: Some(2) }
        );
        // a diff at the very first token
        assert_eq!(
            cmp_row(1, &[1, 2], &[9, 2]),
            CmpRow { request: 1, len: 2, ref_len: 2, matched: 0, identical: false, first_diff: Some(0) }
        );
        // a diff past the shorter side is never compared
        let short = cmp_row(2, &[1, 2, 3], &[1, 2]);
        assert_eq!((short.matched, short.first_diff, short.identical), (2, None, false));
    }

    #[test]
    fn sampler_keeps_the_minimum_and_stops_promptly() {
        let min = Arc::new(Mutex::new(Some(100u64)));
        let n = Arc::new(AtomicU64::new(0));
        let seen = Arc::clone(&n);
        let (tx, handle) = spawn_sampler(Arc::clone(&min), move || {
            let i = seen.fetch_add(1, Ordering::Relaxed);
            // the start sample is 100; every tick after the first reads 70
            Some(100 - 30 * i.min(1))
        });
        std::thread::sleep(Duration::from_millis(260));
        let t = std::time::Instant::now();
        drop(tx);
        handle.expect("sampler thread").join().expect("join");
        assert!(t.elapsed() < Duration::from_millis(200), "{:?}", t.elapsed());
        assert!(n.load(Ordering::Relaxed) >= 2, "the sampler must have ticked");
        assert_eq!(*min.lock().unwrap(), Some(70));
    }

    #[test]
    fn sampler_without_a_successful_read_is_null() {
        let min = Arc::new(Mutex::new(None));
        let (tx, handle) = spawn_sampler(Arc::clone(&min), || None);
        std::thread::sleep(Duration::from_millis(250));
        drop(tx);
        handle.expect("sampler thread").join().expect("join");
        assert_eq!(*min.lock().unwrap(), None);
    }

    #[test]
    fn nvml_is_absent_for_a_bogus_library() {
        assert_eq!(clocks_from(c"libnvidia-ml-does-not-exist.so.1"), (None, None));
        assert_eq!(clocks_from(c""), (None, None));
    }

    #[test]
    fn cublaslt_reports_a_version() {
        assert!(cublaslt_version() > 0);
    }

    fn stamp(identity: Map<String, Value>, knobs: Vec<(&'static str, String)>) -> Stamp {
        Stamp {
            tool: "ctxbench",
            started_unix_s: 1_700_000_000,
            identity,
            model_fingerprint: [0x11; 32],
            knobs,
            coded: sample_state(),
            mem_available_start_gib: Some(110.5),
            mem_available_min_gib: Some(8.25),
            gpu_clock_mhz: Some(2400),
            mem_clock_mhz: None,
            cublaslt_version: 130_100,
            kv_dtype: "bf16",
            holder_mapped: false,
            engine: serde_json::json!({"arch": "Qwen4Moe"}),
            metrics: serde_json::json!({"passes": []}),
        }
    }

    #[test]
    fn build_has_the_schema_keys_and_types() {
        let v = build(stamp(sample_identity(), vec![("TENYAK_SPEC_MTP_K", "1".to_string())]));
        assert_eq!(v["schema_version"], Value::from(1));
        assert_eq!(v["tool"], Value::from("ctxbench"));
        assert_eq!(v["started_unix_s"], Value::from(1_700_000_000u64));
        let p = v["provenance"].as_object().expect("provenance");
        let mut keys: Vec<&str> = p.keys().map(|k| k.as_str()).collect();
        keys.sort_unstable();
        let mut want = vec![
            "git_sha",
            "dirty",
            "kernel_id",
            "numerics_epoch",
            "lt_table_hash",
            "model_fingerprint",
            "knobs",
            "coded",
            "mem_available_start_gib",
            "mem_available_min_gib",
            "gpu_clock_mhz",
            "mem_clock_mhz",
            "cublaslt_version",
            "kv_dtype",
            "holder_mapped",
            "engine",
        ];
        want.sort_unstable();
        assert_eq!(keys, want);
        assert_eq!(p["kernel_id"], Value::from("aa".repeat(32)));
        assert_eq!(p["numerics_epoch"], Value::from(3));
        assert_eq!(p["lt_table_hash"], Value::from("bb".repeat(32)));
        assert_eq!(p["model_fingerprint"], Value::from("11".repeat(32)));
        assert_eq!(p["knobs"], serde_json::json!({"TENYAK_SPEC_MTP_K": "1"}));
        assert_eq!(p["coded"], serde_json::json!({"phase": "ready", "matrices": 157, "ready_s": 4.5}));
        assert_eq!(p["mem_available_start_gib"], Value::from(110.5));
        assert_eq!(p["mem_available_min_gib"], Value::from(8.25));
        assert_eq!(p["gpu_clock_mhz"], Value::from(2400));
        assert_eq!(p["mem_clock_mhz"], Value::Null);
        assert_eq!(p["cublaslt_version"], Value::from(130_100));
        assert_eq!(p["kv_dtype"], Value::from("bf16"));
        assert_eq!(p["holder_mapped"], Value::Bool(false));
        assert_eq!(p["engine"], serde_json::json!({"arch": "Qwen4Moe"}));
        assert_eq!(v["metrics"], serde_json::json!({"passes": []}));
    }

    /// A filled identity, the shape [`identity`] returns.  The live values are checked by
    /// `tools/test_provenance.py` against the captures (and against the build's `kernel_id` in
    /// the test report): they need the shim's pick table, which no CPU-only test may read.
    fn sample_identity() -> Map<String, Value> {
        let mut m = Map::new();
        m.insert("kernel_id".to_string(), Value::from("aa".repeat(32)));
        m.insert("numerics_epoch".to_string(), Value::from(3));
        m.insert("lt_table_hash".to_string(), Value::from("bb".repeat(32)));
        m
    }

    /// The mandatory negative control: a secret's value, a secret's name and an unknown
    /// secret-shaped name must not reach the file, while a real knob must.
    #[test]
    fn no_secret_reaches_the_object() {
        use std::ffi::OsString;
        // the names are assembled from fragments: the registry's completeness test scans
        // `crates/` for `TENYAK_[A-Z0-9_]+` tokens, and this file is part of that tree
        let api_key: OsString = concat!("TENYAK", "_API_KEY").into();
        let unknown: OsString = concat!("TENYAK", "_FOO_TOKEN").into();
        let spec_k: OsString = concat!("TENYAK", "_SPEC_MTP_K").into();
        let pairs = vec![
            (api_key, OsString::from("tenyak-key-canary-93")),
            (unknown, OsString::from("tenyak-unknown-canary-93")),
            (spec_k, OsString::from("1")),
        ];
        let obs = knobs::classify(&pairs);
        assert_eq!(obs.secrets, 1, "the API key is a registered secret");
        let v = build(stamp(sample_identity(), obs.resolved()));
        let text = serde_json::to_string(&v).expect("serialize");
        for forbidden in ["canary", "API_KEY", "FOO_TOKEN", "redacted"] {
            assert!(!text.contains(forbidden), "{forbidden} is in {text}");
        }
        assert!(text.contains("\"TENYAK_SPEC_MTP_K\":\"1\""), "{text}");
    }

    /// Benchmark JSON gets pasted into issues: the engine block of a spec whose model,
    /// drafter and prefix store all have paths holds none of them.
    #[test]
    fn engine_block_holds_no_path() {
        // an absolute model directory, as a user's would be
        let model = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/oracle/tiny-model-mtp");
        let spec = crate::EngineOptions::serving(&model, 2, 512, 64)
            .drafter(crate::DrafterPlan::dflash2_with_head("/home/user/dflash2"))
            .startup(crate::PlannedStartup {
                vision_max_patches: None,
                prefix: Some(crate::prefix::PrefixConfig {
                    store_dir: Some("/home/user/store".into()),
                    ..Default::default()
                }),
            })
            .resolve()
            .expect("spec");
        let mut s = stamp(sample_identity(), Vec::new());
        s.engine = spec.to_provenance_json();
        let v = build(s);
        assert_eq!(v["provenance"]["engine"]["drafter"], serde_json::json!({"head": true, "dflash2": true}));
        fn strings<'a>(v: &'a Value, out: &mut Vec<&'a str>) {
            match v {
                Value::String(s) => out.push(s),
                Value::Array(a) => a.iter().for_each(|v| strings(v, out)),
                Value::Object(o) => o.values().for_each(|v| strings(v, out)),
                _ => {}
            }
        }
        let mut all = Vec::new();
        strings(&v["provenance"]["engine"], &mut all);
        assert!(!all.is_empty() && all.iter().all(|s| !s.contains('/')), "{all:?}");
        assert!(!serde_json::to_string(&v).expect("serialize").contains("/home/"));
    }

    /// The stamp must be what Git says now; when Git cannot answer, the stamp must be empty
    /// (and is then `null` in the object).
    #[test]
    fn build_stamp_matches_the_checkout() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        // the same three variables `build.rs` drops, so an inherited override cannot make the
        // test answer for another checkout
        let git = |args: &[&str]| {
            std::process::Command::new("git")
                .arg("-C")
                .arg(&root)
                .args(args)
                .env_remove("GIT_DIR")
                .env_remove("GIT_WORK_TREE")
                .env_remove("GIT_COMMON_DIR")
                .output()
        };
        let out = git(&["rev-parse", "--verify", "HEAD"]);
        let mut status_args =
            vec!["--no-optional-locks", "status", "--porcelain", "--untracked-files=no", "--"];
        status_args.extend_from_slice(&BUILD_INPUTS);
        let status = git(&status_args);
        let toplevel = git(&["rev-parse", "--show-toplevel"]);
        let usable = matches!((&toplevel, &out, &status), (Ok(t), Ok(o), Ok(s))
            if t.status.success()
                && std::fs::canonicalize(String::from_utf8_lossy(&t.stdout).trim()).ok()
                    == std::fs::canonicalize(&root).ok()
                && o.status.success()
                && s.status.success());
        if !usable {
            assert_eq!(git_sha(), None, "no usable Git: the stamp must be empty");
            assert_eq!(git_dirty(), None, "no usable Git: the stamp must be empty");
            let v = build(stamp(sample_identity(), vec![]));
            assert_eq!(v["provenance"]["git_sha"], Value::Null);
            assert_eq!(v["provenance"]["dirty"], Value::Null);
            return;
        }
        let head = String::from_utf8_lossy(&out.as_ref().expect("rev-parse").stdout).trim().to_string();
        assert_eq!(git_sha().as_deref(), Some(head.as_str()));
        let dirty = !status.as_ref().expect("status").stdout.is_empty();
        assert_eq!(git_dirty(), Some(dirty));
        let v = build(stamp(sample_identity(), vec![]));
        assert_eq!(v["provenance"]["git_sha"], Value::from(head));
        assert_eq!(v["provenance"]["dirty"], Value::Bool(dirty));
    }
}
