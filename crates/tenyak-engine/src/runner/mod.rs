//! Model-agnostic GPU runtime infrastructure and architecture runner dispatch.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::os::raw::c_void;
use std::rc::Rc;
use std::sync::Arc;

use tenyak_cuda::bufspec::{
    check_drift, BufAllocError, BufBacking, BufCursor, BufObservation, BufRow, BufTable,
};
use knobs::Ns;
use tenyak_cuda::kernels::KvDtype;
use tenyak_cuda::{DeviceBuf, GraphExec, Lt, PinnedBuf, Stream};
use tenyak_model::{CommonTextConfig, ModelArch, ModelConfig, ModelStore};

use crate::kvpool::KvStats;
use crate::mtp::SpecTiming;
use crate::prefix::{CopyFault, RestoreFault};
use crate::prefixstore::Part;
use crate::profile::{Profile, Stage};
use crate::spec::DrafterCaps;
use crate::state::KvBank;
use crate::vision::Grid;

pub use crate::arch::inkling2::runner as inkling2;
pub use crate::arch::qwen4::runner as qwen4;
pub use inkling2::Inkling2Runner;
pub use qwen4::Qwen4Runner;

/// Rows of logits per `lm_head` GEMM in [`crate::Engine::logits_of_rows`].
///
/// Each GEMM reads the whole 1 GB head, so the chunk is large enough that the
/// read is amortised (256 rows: ~4 ms of the head per 256 rows) and small
/// enough to keep the buffers modest (124 MB of bf16 logits).
pub const EXTRA_LOGITS_ROWS: usize = 256;

pub(crate) struct ExtraLogits {
    /// bf16 `[EXTRA_LOGITS_ROWS, hidden]`, the gathered rows.
    pub input: DeviceBuf,
    /// i32 `[EXTRA_LOGITS_ROWS]`.
    pub idx: DeviceBuf,
    /// bf16 `[EXTRA_LOGITS_ROWS, vocab]`.
    pub out: DeviceBuf,
}

/// One sequence's run of rows inside a batched call.
///
/// A batched call lays its tokens out as `[group 0 rows][group 1 rows]...`, and
/// every group belongs to exactly one slot.  `start` is the group's first row
/// and `len` its row count, so `start..start + len` is the group's slice of every
/// per-token buffer.
#[derive(Clone, Copy, Debug)]
pub struct Group {
    pub slot: usize,
    pub start: usize,
    pub len: usize,
}

/// What a captured device pass depends on besides device memory: every kernel
/// argument and launch shape is a function of these (token ids, positions,
/// slots, row indices and group starts are uploaded to fixed device buffers
/// before the launch). The audit of both `device_pass` bodies and their helpers
/// found only the group count and Qwen4's recurrent-vs-chunked DeltaNet branch
/// derived from the individual group lengths; per-group lengths themselves are
/// device inputs.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct GraphKey {
    pub t: usize,
    /// Number of sequence groups in the batch (Qwen4 `groups.len()`; Inkling2
    /// does not pass groups to `device_pass` and keys 0).
    pub ngroups: usize,
    /// Whether any group needs Qwen4's chunked DeltaNet kernel (a segment longer
    /// than [`crate::ROW_INVARIANT_MAX_T`]); always false on Inkling2.
    pub gdn_chunked: bool,
    pub nrows: usize,
    /// Whether the pass records its stateful inputs (a speculative verify).
    pub rec: bool,
    /// Whether the rotary rows come from `rope_pos` (M-RoPE after an image)
    /// rather than the positions: the kernels are given a different pointer.
    pub mrope: bool,
}

/// What the CUDA-graph cache has done since the engine was built.  Host-side
/// integer counters, bumped at the cache's existing branch points; never reset.
/// Every target-model device pass counts in exactly one of the first five
/// (drafter passes are never graphed and are not counted).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphStats {
    /// A cached graph was replayed.
    pub hits: u64,
    /// The pass was captured into a new graph, then replayed.
    pub captures: u64,
    /// Capture was attempted and failed: the pass ran eagerly and its key is not tried again.
    pub capture_failures: u64,
    /// Graphable but not cached: a first sighting, capture deferred (weights warming / not
    /// resident / coded copy not settled), or a key whose capture failed.  Ran eagerly.
    pub misses_eager: u64,
    /// Not graphable (more rows than `TENYAK_CHECK=graph-max-t`, images, trace / capture / GPU-profile
    /// modes, truncated layers, injection).  Ran eagerly.
    pub eager_steps_ungraphable: u64,
    /// Whole-cache flushes at the 64-graph limit, and the graphs they dropped.
    pub flushes: u64,
    pub evicted_entries: u64,
    /// Graphs dropped because a buffer they address was reallocated or the config changed.
    pub invalidated_entries: u64,
}

impl GraphStats {
    /// Device passes counted (the first five fields).
    pub fn steps(&self) -> u64 {
        self.hits
            + self.captures
            + self.capture_failures
            + self.misses_eager
            + self.eager_steps_ungraphable
    }

    /// Field-wise `self - base` (saturating), for one pass of a benchmark.
    pub fn since(&self, base: &GraphStats) -> GraphStats {
        let sub = |a: u64, b: u64| a.saturating_sub(b);
        GraphStats {
            hits: sub(self.hits, base.hits),
            captures: sub(self.captures, base.captures),
            capture_failures: sub(self.capture_failures, base.capture_failures),
            misses_eager: sub(self.misses_eager, base.misses_eager),
            eager_steps_ungraphable: sub(self.eager_steps_ungraphable, base.eager_steps_ungraphable),
            flushes: sub(self.flushes, base.flushes),
            evicted_entries: sub(self.evicted_entries, base.evicted_entries),
            invalidated_entries: sub(self.invalidated_entries, base.invalidated_entries),
        }
    }

    /// Whether graphs held went from `before` to `after` as these counts say:
    /// `after == before + captures - evicted_entries - invalidated_entries`.
    pub fn explains(&self, before: usize, after: usize) -> bool {
        let held = before as i128 + self.captures as i128
            - self.evicted_entries as i128
            - self.invalidated_entries as i128;
        held == after as i128
    }
}

impl std::fmt::Display for GraphStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "hit {}, capture {}, capture_failed {}, eager_miss {}, ungraphable {} ({} passes); \
             flushes {} (evicted {}), invalidated {}",
            self.hits,
            self.captures,
            self.capture_failures,
            self.misses_eager,
            self.eager_steps_ungraphable,
            self.steps(),
            self.flushes,
            self.evicted_entries,
            self.invalidated_entries
        )
    }
}

/// One image in a sequence, for M-RoPE: its placeholder rows `start..end`
/// have their own rotary rows, and every text row after it sits at
/// `row + delta_after` (upstream's `get_rope_index`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MropeSpan {
    pub start: usize,
    pub end: usize,
    pub delta_after: i64,
    /// where this image's rows sit in the rotary table's image pool
    pub off: usize,
}

/// How much of a slot's state [`crate::Engine::claim_sequence`] clears.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotReset {
    /// Everything, as [`crate::Engine::new_sequence`] does.
    All,
    /// Only what is not addressed by position (see
    /// [`crate::state::Qwen4StatePool::reset_slot_state`]).
    State,
    /// Nothing: the slot resumes where it was (a prefix-cache hit).
    Keep,
}

/// One image handed to a forward call.
#[derive(Debug, Clone)]
pub struct ImageInput {
    pub pixel_values: Vec<f32>,
    pub grid: Grid,
}

/// Architecture-specific speculative draft vocabulary truncation policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftVocabPolicy {
    /// Narrow draft vocab prefix size when high-token share is below threshold
    /// (`0` disables prefix truncation and always uses `unpadded_vocab`).
    pub draft_prefix: usize,
    /// Token IDs `>= special_first` are excluded from high-token share tracking.
    pub special_first: u32,
    /// Unpadded output vocabulary size for the model.
    pub unpadded_vocab: usize,
}

/// Encode a slice of `u32` values into little-endian bytes.
pub fn encode_u32_slice(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Decode little-endian bytes written by [`encode_u32_slice`].
/// Ignores any trailing bytes that do not form a complete `u32`.
pub fn decode_u32_slice(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect()
}

/// Model-agnostic GPU infrastructure, caches, profiling, and scheduler state
/// shared across all model architectures.
pub struct Runtime {
    pub common_cfg: CommonTextConfig,
    pub model_cfg: ModelConfig,
    pub store: Arc<ModelStore>,
    pub stream: Stream,
    pub lt: Rc<Lt>,
    pub(crate) graphs: HashMap<GraphKey, GraphExec>,
    pub(crate) graph_seen: HashMap<GraphKey, u32>,
    pub(crate) graph_failed: HashSet<GraphKey>,
    pub(crate) graph_max_t: usize,
    /// What the graph cache has done since the engine was built (never reset).
    pub(crate) graph_stats: GraphStats,
    pub(crate) logits_stage: PinnedBuf,
    pub(crate) extra_logits: Option<ExtraLogits>,
    pub(crate) kv_budget: Option<usize>,
    /// Last live `MemAvailable` reading for the pooled-KV guard (#185); None
    /// when off (dense layout or a direct caller that never refreshed).
    pub(crate) kv_live: Option<u64>,
    /// Verification only: pin the reading set by `set_kv_live_for_test` so
    /// `refresh_kv_live` leaves it alone.
    pub(crate) kv_live_pinned: bool,
    pub(crate) kv_budget_shrunk: bool,
    pub(crate) kv_stats: KvStats,
    pub(crate) kv_ahead: Vec<usize>,
    pub(crate) snap_buf: Option<DeviceBuf>,
    pub(crate) snap_seg: usize,
    pub prof: Option<Arc<Profile>>,
    pub(crate) gpuprof: bool,
    pub(crate) cursor: RefCell<std::time::Instant>,
    pub kv_dtype: KvDtype,
    pub(crate) trace: bool,
    pub(crate) capture: bool,
    pub(crate) captures: RefCell<Vec<(String, Vec<f32>)>>,
    pub(crate) captures_i: RefCell<Vec<(String, Vec<i64>)>>,
    pub(crate) cap_slot: usize,
    pub(crate) copy_fault: Cell<CopyFault>,
    pub(crate) copy_fault_calls: Cell<u32>,
    pub(crate) restore_fault: Cell<RestoreFault>,
    pub(crate) restore_fault_calls: Cell<u32>,
    pub(crate) spec_timing: Option<SpecTiming>,
    pub(crate) recording: bool,
    pub spec_settle: bool,
    pub last_rows: Vec<usize>,
    pub last_off: Vec<usize>,
    /// The one pure memory plan this engine was built from and rechecks
    /// (issue #113).
    pub(crate) memory_plan: crate::memplan::MemoryPlan,
    /// What the engine was built from ([`crate::Engine::spec`]).
    pub(crate) spec: crate::options::EngineSpec,
}

impl Drop for Runtime {
    /// Ensure all device work on the runtime stream is quiescent before
    /// tearing down VMM-backed state pools, and stop background promoters so
    /// the store is freed with the engine instead of after warm-up finishes.
    fn drop(&mut self) {
        let _ = self.stream.sync();
        self.store.stop_warmers();
    }
}

/// Capture mode only: `TENYAK_DEBUG=cap-only=a+b` keeps just the named captures
/// (exact names), so a long sequence can dump a few tensors without syncing
/// and downloading every stage.
pub(crate) fn cap_wanted(name: &str) -> bool {
    static ONLY: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    match ONLY.get_or_init(|| knobs::ns::list(Ns::Debug, "cap-only")) {
        Some(list) => list.iter().any(|n| n == name),
        None => true,
    }
}

pub(crate) fn logits_threads() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("TENYAK_LOGITS_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
    })
}

impl Runtime {
    /// Start a profile, or `None` when `TENYAK_DEBUG=profile` is not set.
    pub(crate) fn profile_from_env() -> Option<Arc<Profile>> {
        knobs::ns::flag(Ns::Debug, "profile").then(|| Arc::new(Profile::default()))
    }

    pub(crate) fn prof(&self, stage: Stage, dt: std::time::Duration) {
        if let Some(p) = &self.prof {
            p.add(stage, dt);
        }
    }

    pub(crate) fn gmark(&self, stage: Stage) {
        if !self.gpuprof {
            return;
        }
        let _ = self.stream.sync();
        let mut cur = self.cursor.borrow_mut();
        let now = std::time::Instant::now();
        self.prof(stage, now.duration_since(*cur));
        *cur = now;
    }

    pub(crate) fn mark(&self, what: &str, t0: &std::time::Instant) {
        if self.trace {
            let _ = self.stream.sync();
            eprintln!("  [{what}] {:.2?}", t0.elapsed());
        }
    }

    pub(crate) fn cap(&self, name: &str, p: *mut c_void, n: usize) {
        if !self.capture || !cap_wanted(name) {
            return;
        }
        self.stream.sync().expect("capture sync");
        let bytes = n * 2;
        let mut raw = vec![0u16; n];
        let rc = unsafe { tenyak_cuda::device_to_host(raw.as_mut_ptr() as *mut c_void, p, bytes) };
        if rc != 0 {
            panic!("capture d2h {name}: cuda {rc}");
        }
        let v: Vec<f32> = raw
            .into_iter()
            .map(tenyak_cuda::bf16_to_f32)
            .collect();
        self.captures
            .borrow_mut()
            .push((name.to_string(), v));
    }

    pub(crate) fn download_bf16(&self, p: *mut c_void, n: usize) -> Vec<f32> {
        self.stream.sync().expect("capture sync");
        let mut raw = vec![0u16; n];
        let rc =
            unsafe { tenyak_cuda::device_to_host(raw.as_mut_ptr() as *mut c_void, p, n * 2) };
        if rc != 0 {
            panic!("d2h: cuda {rc}");
        }
        raw.into_iter()
            .map(tenyak_cuda::bf16_to_f32)
            .collect()
    }

    pub(crate) fn cap_f32(&self, name: &str, p: *mut c_void, n: usize) {
        if !self.capture || !cap_wanted(name) {
            return;
        }
        self.stream.sync().expect("capture sync");
        let mut v = vec![0f32; n];
        let rc = unsafe { tenyak_cuda::device_to_host(v.as_mut_ptr() as *mut c_void, p, n * 4) };
        if rc != 0 {
            panic!("capture d2h {name}: cuda {rc}");
        }
        self.captures.borrow_mut().push((name.to_string(), v));
    }

    pub(crate) fn cap_i32(&self, name: &str, p: *mut c_void, n: usize) {
        if !self.capture || !cap_wanted(name) {
            return;
        }
        self.stream.sync().expect("capture sync");
        let mut raw = vec![0i32; n];
        let rc =
            unsafe { tenyak_cuda::device_to_host(raw.as_mut_ptr() as *mut c_void, p, n * 4) };
        if rc != 0 {
            panic!("capture d2h {name}: cuda {rc}");
        }
        self.captures_i
            .borrow_mut()
            .push((name.to_string(), raw.into_iter().map(|x| x as i64).collect()));
    }

    /// Copy `need` bf16 values from device pointer `src` through the reusable
    /// pinned host staging buffer and widen them to `Vec<f32>`.
    pub(crate) fn download_bf16_logits_ptr(
        &mut self,
        src: *const c_void,
        need: usize,
        label: &'static str,
    ) -> Result<Vec<f32>, String> {
        if self.logits_stage.bytes() < need * 2 {
            self.logits_stage = grow_logits_stage(need * 2)?;
        }
        let bits = unsafe { self.logits_stage.host_slice_mut::<u16>(need) };
        let rc = unsafe {
            tenyak_cuda::device_to_host(bits.as_mut_ptr() as *mut c_void, src, need * 2)
        };
        if rc != 0 {
            return Err(format!("{label}: cuda {rc}"));
        }

        let mut out = vec![0f32; need];
        let threads = logits_threads().min(need / 65536).max(1);
        if threads <= 1 {
            for (o, b) in out.iter_mut().zip(bits.iter()) {
                *o = tenyak_cuda::bf16_to_f32(*b);
            }
        } else {
            let per = need.div_ceil(threads);
            std::thread::scope(|scope| {
                let mut rest_out = &mut out[..];
                let mut rest_bits = &bits[..];
                while !rest_out.is_empty() {
                    let n = per.min(rest_out.len());
                    let (o_head, o_tail) = rest_out.split_at_mut(n);
                    let (b_head, b_tail) = rest_bits.split_at(n);
                    rest_out = o_tail;
                    rest_bits = b_tail;
                    scope.spawn(move || {
                        for (o, b) in o_head.iter_mut().zip(b_head.iter()) {
                            *o = tenyak_cuda::bf16_to_f32(*b);
                        }
                    });
                }
            });
        }
        Ok(out)
    }

    /// Copy `need` fp32 values from device pointer `src` through the reusable
    /// pinned host staging buffer into `Vec<f32>`.
    pub(crate) fn download_f32_logits_ptr(
        &mut self,
        src: *const c_void,
        need: usize,
        label: &'static str,
    ) -> Result<Vec<f32>, String> {
        let bytes = need * 4;
        if self.logits_stage.bytes() < bytes {
            self.logits_stage = grow_logits_stage(bytes)?;
        }
        let staged = unsafe { self.logits_stage.host_slice_mut::<f32>(need) };
        let rc = unsafe {
            tenyak_cuda::device_to_host(staged.as_mut_ptr() as *mut c_void, src, bytes)
        };
        if rc != 0 {
            return Err(format!("{label}: cuda {rc}"));
        }
        Ok(staged.to_vec())
    }

    /// Make room for one more graph: at the 64-graph limit the whole cache is flushed
    /// (the policy #111 / #115 own changing).
    pub(crate) fn graph_make_room(&mut self) {
        if self.graphs.len() >= 64 {
            self.graph_stats.flushes += 1;
            self.graph_stats.evicted_entries += self.graphs.len() as u64;
            self.graphs.clear();
        }
    }

    /// Drop every graph: the config changed, or a buffer they address was reallocated.
    pub(crate) fn drop_graphs(&mut self) {
        self.graph_stats.invalidated_entries += self.graphs.len() as u64;
        self.graphs.clear();
    }

    /// Drop the graphs that record their stateful inputs: the buffer they write into is gone.
    pub(crate) fn drop_recording_graphs(&mut self) {
        let n = self.graphs.len();
        self.graphs.retain(|k, _| !k.rec);
        self.graph_stats.invalidated_entries += (n - self.graphs.len()) as u64;
    }

    /// Make sure `snap_buf` holds `n` per-sequence snapshots.
    pub(crate) fn ensure_snap_segments(&mut self, n: usize) -> Result<(), String> {
        if self.snap_seg == 0 {
            return Ok(());
        }
        let want = n.max(1) * self.snap_seg;
        if self.snap_buf.as_ref().is_some_and(|b| b.bytes() >= want) {
            return Ok(());
        }
        // recording graphs captured with the old buffer would write into freed memory
        self.drop_recording_graphs();
        self.stream.sync().map_err(|e| format!("sync: {e}"))?;
        self.snap_buf = Some(grow_snap_buf(want)?);
        Ok(())
    }

    pub(crate) fn ensure_extra_logits(&mut self, h: usize, vocab: usize) -> Result<&ExtraLogits, String> {
        if self.extra_logits.is_none() {
            let table = prompt_logits_specs(h, vocab);
            let mut cur = table.cursor().map_err(|e| e.to_string())?;
            let input = alloc_row(&mut cur, "input", "prompt logits input")?;
            let idx = alloc_row(&mut cur, "idx", "prompt logits rows")?;
            let out = alloc_row(&mut cur, "out", "prompt logits")?;
            cur.finish().map_err(|e| e.to_string())?;
            let observed = [
                BufObservation::root("input", None, BufBacking::Device, input.bytes(), input.as_ptr()),
                BufObservation::root("idx", None, BufBacking::Device, idx.bytes(), idx.as_ptr()),
                BufObservation::root("out", None, BufBacking::Device, out.bytes(), out.as_ptr()),
            ];
            check_drift("qwen4 prompt logits", table.rows(), &observed)
                .map_err(|e| e.to_string())?;
            self.extra_logits = Some(ExtraLogits { input, idx, out });
        }
        Ok(self.extra_logits.as_ref().expect("allocated above"))
    }
}

/// Allocate the next device row, keeping the owner's error context.
fn alloc_row(cur: &mut BufCursor<'_>, name: &'static str, what: &str) -> Result<DeviceBuf, String> {
    cur.alloc_device(name, None).map_err(|e| match e {
        BufAllocError::Cuda { row, code } => {
            format!("alloc {what} ({} bytes): {code}", row.spec.bytes)
        }
        other => other.to_string(),
    })
}

/// The one row the pinned logits staging buffer is grown from (it starts at
/// 4096 bytes and grows to whatever a 2- or 4-byte element row needs).
pub(crate) fn logits_stage_specs(bytes: usize) -> BufTable {
    BufTable::from_rows("logits staging", [BufRow::pinned("logits_stage", bytes)])
}

pub(crate) fn grow_logits_stage(bytes: usize) -> Result<PinnedBuf, String> {
    let _scope = tenyak_cuda::memledger::scope("logits staging");
    let table = logits_stage_specs(bytes);
    let mut cur = table.cursor().map_err(|e| e.to_string())?;
    let buf = cur.alloc_pinned("logits_stage", None).map_err(|e| match e {
        BufAllocError::Cuda { row, code } => {
            format!("logits staging: {code} ({} bytes)", row.spec.bytes)
        }
        other => other.to_string(),
    })?;
    cur.finish().map_err(|e| e.to_string())?;
    Ok(buf)
}

/// The one row the rollback snapshot buffer is allocated from: one segment at
/// build, `max(n, 1)` segments at every growth.
pub(crate) fn snap_buf_specs(bytes: usize) -> BufTable {
    BufTable::from_rows("rollback snapshot", [BufRow::device("snap_buf", bytes)])
}

pub(crate) fn grow_snap_buf(bytes: usize) -> Result<DeviceBuf, String> {
    let _scope = tenyak_cuda::memledger::scope("rollback snapshot");
    let table = snap_buf_specs(bytes);
    let mut cur = table.cursor().map_err(|e| e.to_string())?;
    let buf = cur.alloc_device("snap_buf", None).map_err(|e| match e {
        BufAllocError::Cuda { row, code } => {
            format!("snapshot buffer: {code} ({} bytes)", row.spec.bytes)
        }
        other => other.to_string(),
    })?;
    cur.finish().map_err(|e| e.to_string())?;
    Ok(buf)
}

/// The three lazily allocated prompt-logits buffers of one Qwen4 runtime:
/// a bf16 input, the i32 row index and the bf16 output.
pub(crate) fn prompt_logits_specs(h: usize, vocab: usize) -> BufTable {
    BufTable::from_rows(
        "qwen4 prompt logits",
        [
            BufRow::device("input", EXTRA_LOGITS_ROWS * h * 2),
            BufRow::device("idx", EXTRA_LOGITS_ROWS * 4),
            BufRow::device("out", EXTRA_LOGITS_ROWS * vocab * 2),
        ],
    )
}

/// Architecture-specific model runner.
pub enum ModelRunner {
    Qwen4(Box<Qwen4Runner>),
    Inkling2(Box<Inkling2Runner>),
}

impl ModelRunner {
    pub fn arch(&self) -> ModelArch {
        match self {
            Self::Qwen4(_) => ModelArch::Qwen4Moe,
            Self::Inkling2(_) => ModelArch::Inkling2Loop,
        }
    }

    pub fn slots(&self) -> usize {
        match self {
            Self::Qwen4(q) => q.state.slots,
            Self::Inkling2(i) => i.state.slots,
        }
    }

    pub fn max_len(&self) -> usize {
        match self {
            Self::Qwen4(q) => q.state.max_len,
            Self::Inkling2(i) => i.state.max_len,
        }
    }

    pub fn max_tokens(&self) -> usize {
        match self {
            Self::Qwen4(q) => q.ws.max_tokens,
            Self::Inkling2(i) => i.ws.max_tokens,
        }
    }

    pub fn logits_rows(&self) -> usize {
        match self {
            Self::Qwen4(q) => q.ws.logits_rows,
            Self::Inkling2(i) => i.ws.logits_rows,
        }
    }

    pub fn seq_len(&self, slot: usize) -> usize {
        match self {
            Self::Qwen4(q) => q.state.seq_len[slot],
            Self::Inkling2(i) => i.state.seq_len[slot],
        }
    }

    pub fn set_seq_len(&mut self, slot: usize, len: usize) {
        match self {
            Self::Qwen4(q) => q.state.seq_len[slot] = len,
            Self::Inkling2(i) => i.state.seq_len[slot] = len,
        }
    }

    pub fn is_slot_in_use(&self, slot: usize) -> bool {
        match self {
            Self::Qwen4(q) => q.state.in_use[slot],
            Self::Inkling2(i) => i.state.in_use[slot],
        }
    }

    pub(crate) fn set_slot_in_use_for_test(&mut self, slot: usize, in_use: bool) -> Option<bool> {
        match self {
            Self::Qwen4(q) => q.state.in_use.get_mut(slot).map(|u| std::mem::replace(u, in_use)),
            Self::Inkling2(i) => i.state.in_use.get_mut(slot).map(|u| std::mem::replace(u, in_use)),
        }
    }

    pub(crate) fn seq_len_mut(&mut self) -> &mut Vec<usize> {
        match self {
            Self::Qwen4(q) => &mut q.state.seq_len,
            Self::Inkling2(i) => &mut i.state.seq_len,
        }
    }

    pub(crate) fn check_state_lengths(&self) -> Result<(), String> {
        match self {
            Self::Qwen4(q) => {
                let slots = q.state.slots;
                if q.state.in_use.len() != slots
                    || q.state.seq_len.len() != slots
                    || q.state.ngram_ctx.len() != slots
                {
                    return Err(format!(
                        "kvpool/slot-vectors: slot vectors have lengths ({}, {}, {}), expected {slots}",
                        q.state.in_use.len(),
                        q.state.seq_len.len(),
                        q.state.ngram_ctx.len(),
                    ));
                }
                Ok(())
            }
            Self::Inkling2(i) => {
                let slots = i.state.slots;
                if i.state.in_use.len() != slots || i.state.seq_len.len() != slots {
                    return Err(format!(
                        "kvpool/slot-vectors: slot vectors have lengths ({}, {}), expected {slots}",
                        i.state.in_use.len(),
                        i.state.seq_len.len(),
                    ));
                }
                Ok(())
            }
        }
    }

    pub fn is_paged(&self) -> bool {
        match self {
            Self::Qwen4(q) => q.state.paged,
            Self::Inkling2(i) => i.state.paged,
        }
    }

    pub(crate) fn kv_banks_with<R>(&self, f: impl FnOnce(&[&KvBank]) -> R) -> R {
        match self {
            Self::Qwen4(q) => match q.drafter.qsa_bank() {
                Some(h) => f(&[&q.state.qsa, h]),
                None => f(&[&q.state.qsa]),
            },
            Self::Inkling2(i) => match i.dspark.as_ref().and_then(|d| d.full_kv()) {
                Some(fk) => f(&[&i.state.global_kv, fk]),
                None => f(&[&i.state.global_kv]),
            },
        }
    }

    pub fn kv_rows(&self, slot: usize) -> usize {
        self.kv_banks_with(|banks| {
            banks
                .iter()
                .map(|b| b.kv_rows(slot))
                .min()
                .unwrap_or_else(|| self.max_len())
        })
    }

    pub fn kv_remap_for_test(&self, qi: usize, slot: usize, row: usize) -> Result<(), String> {
        match self {
            Self::Qwen4(q) => q.state.kv_remap_for_test(qi, slot, row),
            Self::Inkling2(i) => i.state.global_kv.kv_remap_for_test(qi, slot, row),
        }
    }

    pub fn state_device_bytes(&self) -> usize {
        match self {
            Self::Qwen4(q) => q.state.device_bytes(),
            Self::Inkling2(i) => i.state.device_bytes(),
        }
    }

    pub fn ws_device_bytes(&self) -> usize {
        match self {
            Self::Qwen4(q) => q.ws.device_bytes(),
            Self::Inkling2(i) => {
                i.ws.device_bytes() + i.dspark.as_ref().map_or(0, |d| d.ws_device_bytes())
            }
        }
    }

    pub fn per_slot_bytes(&self) -> (usize, usize) {
        match self {
            Self::Qwen4(q) => q.state.per_slot_bytes(),
            Self::Inkling2(i) => {
                let (mut fixed, mut per_tok) = i.state.per_slot_bytes();
                if let Some(ds) = &i.dspark {
                    let (df, dt) = ds.per_slot_bytes();
                    fixed += df;
                    per_tok += dt;
                }
                (fixed, per_tok)
            }
        }
    }

    pub fn step_cost(&self, rows: usize) -> f64 {
        match self {
            Self::Qwen4(q) => q.step_cost(rows),
            Self::Inkling2(i) => i.step_cost(rows),
        }
    }

    pub fn draft_vocab_policy(&self) -> DraftVocabPolicy {
        match self {
            Self::Qwen4(q) => q.draft_vocab_policy(),
            Self::Inkling2(i) => i.draft_vocab_policy(),
        }
    }

    pub fn drafter_caps(&self) -> DrafterCaps {
        match self {
            Self::Qwen4(q) => q.drafter.caps(q.ws.logits_rows),
            Self::Inkling2(i) => match &i.dspark {
                Some(ds) => DrafterCaps {
                    name: "dspark",
                    max_k: ds.gamma().min(i.ws.logits_rows.saturating_sub(1)),
                    needs_post_sync: false,
                    has_kv_bank: ds.full_kv().is_some(),
                },
                None => crate::spec::Drafter::None.caps(i.ws.logits_rows),
            },
        }
    }

    pub fn drafter_multi_k_cap(&self, n: usize, spec_k: usize) -> usize {
        match self {
            Self::Qwen4(q) => q.drafter.multi_k_cap(n, spec_k),
            Self::Inkling2(i) => {
                if i.dspark.is_some() {
                    spec_k
                } else {
                    0
                }
            }
        }
    }

    pub fn drafter_state_device_bytes(&self) -> usize {
        match self {
            Self::Qwen4(q) => q.drafter.state_device_bytes(),
            Self::Inkling2(i) => i.dspark.as_ref().map_or(0, |d| d.state_device_bytes()),
        }
    }

    pub fn has_vision(&self) -> bool {
        match self {
            Self::Qwen4(q) => q.vision.is_some(),
            Self::Inkling2(i) => i.vision.is_some(),
        }
    }

    pub fn is_vision_placeholder(&self, tok: u32) -> bool {
        match self {
            Self::Qwen4(q) => {
                q.image_token_id == Some(tok as u64) || q.video_token_id == Some(tok as u64)
            }
            Self::Inkling2(i) => i.image_token_id == Some(tok as u64),
        }
    }

    pub fn video_token_id(&self) -> Option<u64> {
        match self {
            Self::Qwen4(q) => q.video_token_id,
            Self::Inkling2(_) => None,
        }
    }

    pub fn image_token_id(&self) -> Option<u64> {
        match self {
            Self::Qwen4(q) => q.image_token_id,
            Self::Inkling2(i) => i.image_token_id,
        }
    }

    pub fn prefix_fingerprint(&self, rt: &Runtime) -> [u8; 32] {
        match self {
            Self::Qwen4(q) => q.prefix_fingerprint(rt),
            Self::Inkling2(i) => i.prefix_fingerprint(rt),
        }
    }

    pub fn capture_point_meta(&self, slot: usize) -> Vec<u8> {
        match self {
            Self::Qwen4(q) => q.capture_point_meta(slot),
            Self::Inkling2(_) => Vec::new(),
        }
    }

    pub fn restore_point_meta(&mut self, slot: usize, meta: &[u8]) {
        match self {
            Self::Qwen4(q) => q.restore_point_meta(slot, meta),
            Self::Inkling2(_) => {}
        }
    }

    pub fn prefix_snapshot_bytes(&self) -> usize {
        if self.slots() == 0 {
            0
        } else {
            self.prefix_pieces(0).iter().map(|p| p.1).sum()
        }
    }

    pub(crate) fn prefix_pieces(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        match self {
            Self::Qwen4(q) => q.prefix_pieces(slot),
            Self::Inkling2(i) => i.prefix_pieces(slot),
        }
    }

    pub fn prefix_kv_token_bytes(&self) -> usize {
        match self {
            Self::Qwen4(q) => q.prefix_kv_token_bytes(),
            Self::Inkling2(i) => i.prefix_kv_token_bytes(),
        }
    }

    pub(crate) fn prefix_store_ranges(
        &self,
        slot: usize,
        r: usize,
        head_rows: usize,
    ) -> Vec<(*mut c_void, usize, Part)> {
        match self {
            Self::Qwen4(q) => q.prefix_store_ranges(slot, r, head_rows),
            Self::Inkling2(i) => i.prefix_store_ranges(slot, r),
        }
    }

    pub fn has_mrope(&self, slot: usize) -> bool {
        match self {
            Self::Qwen4(q) => !q.mrope_spans[slot].is_empty(),
            Self::Inkling2(_) => false,
        }
    }

    pub fn clear_mrope(&mut self, slot: usize) {
        match self {
            Self::Qwen4(q) => q.mrope_spans[slot].clear(),
            Self::Inkling2(_) => {}
        }
    }

    pub fn retain_mrope(&mut self, slot: usize, pos: usize) {
        match self {
            Self::Qwen4(q) => q.mrope_spans[slot].retain(|sp| sp.end <= pos),
            Self::Inkling2(_) => {}
        }
    }

    pub fn prefix_skip_recurrent_pieces(&self) -> usize {
        match self {
            Self::Qwen4(q) => q.state.n_linear,
            Self::Inkling2(i) => {
                i.state.num_swa_visits * 4
                    + i.state.num_global_visits * 2
                    + i.state.num_visits * 2
            }
        }
    }

    pub(crate) fn prefix_copy_ranges(
        &self,
        src: usize,
        dst: usize,
        r: usize,
        head_rows: usize,
        kv_copy: bool,
        idx_copy: bool,
        head_copy: bool,
    ) -> Vec<(*mut c_void, *mut c_void, usize, bool)> {
        match self {
            Self::Qwen4(q) => {
                let mut ranges = Vec::new();
                let kv = q
                    .state
                    .positional(src, r, false)
                    .into_iter()
                    .zip(q.state.positional(dst, r, false));
                ranges.extend(kv.map(|(s, d)| (d.0, s.0, s.1, kv_copy)));
                let idx = q
                    .state
                    .pooled_keys(src, r)
                    .into_iter()
                    .zip(q.state.pooled_keys(dst, r));
                ranges.extend(idx.map(|(s, d)| (d.0, s.0, s.1, idx_copy)));
                if let Some(bank) = q.drafter.qsa_bank() {
                    let h = bank
                        .positional(src, head_rows, true, true)
                        .into_iter()
                        .zip(bank.positional(dst, head_rows, true, true));
                    ranges.extend(h.map(|(s, d)| (d.0, s.0, s.1, head_copy)));
                }
                ranges
            }
            Self::Inkling2(i) => {
                let mut ranges: Vec<_> = i
                    .state
                    .positional_ranges(src, r)
                    .into_iter()
                    .zip(i.state.positional_ranges(dst, r))
                    .map(|(s, d)| (d.0, s.0, s.1, kv_copy))
                    .collect();
                if let Some(fk) = i.dspark.as_ref().and_then(|d| d.full_kv()) {
                    ranges.extend(
                        fk.positional(src, r, true, false)
                            .into_iter()
                            .zip(fk.positional(dst, r, true, false))
                            .map(|(s, d)| (d.0, s.0, s.1, kv_copy)),
                    );
                }
                ranges
            }
        }
    }

    pub(crate) fn prefix_digest_parts(
        &self,
        slot: usize,
        len: usize,
    ) -> Vec<(&'static str, Vec<(*mut c_void, usize)>)> {
        match self {
            Self::Qwen4(q) => {
                let mut parts: Vec<(&'static str, Vec<(*mut c_void, usize)>)> = vec![
                    ("trunk kv", q.state.positional(slot, len, false)),
                    ("trunk pooled keys", q.state.pooled_keys(slot, len)),
                ];
                if let Some(bank) = q.drafter.qsa_bank() {
                    let h = q.drafter.head_rows(slot).min(len);
                    parts.push(("head kv", bank.positional(slot, h, true, false)));
                    parts.push(("head pooled keys", bank.positional(slot, h, false, true)));
                }
                parts.push(("running", q.state.pieces(slot)));
                // the drafter's own: the MTP head's indexer bookkeeping (live tail
                // entries only) and last row, or the DFlash2 ring
                parts.extend(q.drafter.digest_parts(slot));
                parts
            }
            Self::Inkling2(i) => {
                let mut kv = i.state.positional_ranges(slot, len);
                if let Some(fk) = i.dspark.as_ref().and_then(|d| d.full_kv()) {
                    kv.extend(fk.positional(slot, len, true, false));
                }
                vec![
                    ("trunk kv", kv),
                    ("running", i.prefix_pieces(slot)),
                ]
            }
        }
    }

    pub fn head_rows(&self, slot: usize) -> usize {
        match self {
            Self::Qwen4(q) => q.drafter.head_rows(slot),
            Self::Inkling2(_) => 0,
        }
    }

    pub fn set_head_rows(&mut self, slot: usize, rows: usize) {
        match self {
            Self::Qwen4(q) => q.drafter.set_head_rows(slot, rows),
            Self::Inkling2(_) => {}
        }
    }

    pub fn copy_slot_meta(&mut self, src: usize, dst: usize) {
        match self {
            Self::Qwen4(q) => q.drafter.copy_slot_meta(src, dst),
            Self::Inkling2(_) => {}
        }
    }
}

#[cfg(test)]
mod graph_stats_tests {
    use super::{GraphKey, GraphStats};
    use std::collections::HashSet;

    fn st(hits: u64, captures: u64, failures: u64, misses: u64, ungraphable: u64) -> GraphStats {
        GraphStats {
            hits,
            captures,
            capture_failures: failures,
            misses_eager: misses,
            eager_steps_ungraphable: ungraphable,
            flushes: 0,
            evicted_entries: 0,
            invalidated_entries: 0,
        }
    }

    fn gkey(
        t: usize,
        ngroups: usize,
        gdn_chunked: bool,
        nrows: usize,
        rec: bool,
        mrope: bool,
    ) -> GraphKey {
        GraphKey { t, ngroups, gdn_chunked, nrows, rec, mrope }
    }

    #[test]
    fn graph_key_keeps_only_the_audited_group_fields() {
        let base = gkey(20, 4, false, 20, false, false);
        // groups of 16,2,1,1 and 5,5,5,5 (or any redistribution) share one class
        assert_eq!(base, gkey(20, 4, false, 20, false, false));
        // changing the group count at a fixed total and row count is a different key
        assert_ne!(base, gkey(20, 2, false, 20, false, false));
        assert_ne!(gkey(16, 4, false, 16, false, false), gkey(16, 2, false, 16, false, false));
        // 16 vs 17 rows in a group at fixed total: only the GDN branch bit moves
        assert_ne!(base, gkey(20, 4, true, 20, false, false));
        assert_eq!(gkey(32, 4, true, 32, false, false), gkey(32, 4, true, 32, false, false));
        // every retained dimension participates in equality
        for other in [
            gkey(21, 4, false, 20, false, false),
            gkey(20, 5, false, 20, false, false),
            gkey(20, 4, true, 20, false, false),
            gkey(20, 4, false, 19, false, false),
            gkey(20, 4, false, 20, true, false),
            gkey(20, 4, false, 20, false, true),
        ] {
            assert_ne!(base, other);
        }
        // equal keys collide in the cache map, unequal ones do not
        let keys: HashSet<GraphKey> = [
            base.clone(),
            gkey(20, 4, false, 20, false, false),
            gkey(20, 4, true, 20, false, false),
            gkey(20, 2, false, 20, false, false),
        ]
        .into_iter()
        .collect();
        assert_eq!(keys.len(), 3);
    }

    #[test]
    fn steps_sums_exactly_the_five_pass_fields() {
        let s = st(1, 2, 3, 4, 5);
        assert_eq!(s.steps(), 15);
        // the three cache-event fields are not passes
        let cache = GraphStats { flushes: 7, evicted_entries: 8, invalidated_entries: 9, ..s };
        assert_eq!(cache.steps(), 15);
        assert_eq!(GraphStats::default().steps(), 0);
    }

    #[test]
    fn since_is_field_wise_and_saturating() {
        let base = st(10, 5, 1, 2, 3);
        let now = GraphStats {
            hits: 110,
            captures: 12,
            capture_failures: 1,
            misses_eager: 40,
            eager_steps_ungraphable: 82,
            flushes: 2,
            evicted_entries: 64,
            invalidated_entries: 3,
        };
        assert_eq!(
            now.since(&base),
            GraphStats {
                hits: 100,
                captures: 7,
                capture_failures: 0,
                misses_eager: 38,
                eager_steps_ungraphable: 79,
                flushes: 2,
                evicted_entries: 64,
                invalidated_entries: 3,
            }
        );
        // a base ahead of `self` (a counter that went backwards) clamps at 0, never wraps
        let back = base.since(&now);
        assert_eq!(back, GraphStats::default());
        assert_eq!(now.since(&now), GraphStats::default());
    }

    #[test]
    fn explains_is_the_conservation_law() {
        // steady: nothing captured, nothing dropped
        assert!(st(10, 0, 0, 0, 0).explains(12, 12));
        // two captures on a cache that held three
        assert!(st(0, 2, 0, 0, 0).explains(3, 5));
        // a whole-cache flush at the 64 limit: 64 evicted on one flush
        let flushed = GraphStats { captures: 3, flushes: 1, evicted_entries: 64, ..GraphStats::default() };
        assert!(flushed.explains(64, 3));
        // an invalidation (a buffer they address was reallocated)
        let invalidated = GraphStats { captures: 1, invalidated_entries: 4, ..GraphStats::default() };
        assert!(invalidated.explains(4, 1));
        // off by one either way is not explained
        assert!(!flushed.explains(64, 4));
        assert!(!flushed.explains(64, 2));
        assert!(!invalidated.explains(4, 0));
        // an emptied cache is explained by the drops alone
        assert!(GraphStats { invalidated_entries: 7, ..GraphStats::default() }.explains(7, 0));
        assert!(!GraphStats::default().explains(7, 0));
        // no overflow at the extremes
        let huge = GraphStats {
            captures: u64::MAX,
            evicted_entries: u64::MAX,
            ..GraphStats::default()
        };
        assert!(huge.explains(usize::MAX, usize::MAX));
        // ... and a drop past the top does not wrap into a plausible-looking answer
        let over = GraphStats { captures: u64::MAX, evicted_entries: 1, ..GraphStats::default() };
        assert!(!over.explains(0, usize::MAX));
    }

    #[test]
    fn display_is_exact() {
        let s = GraphStats {
            hits: 1,
            captures: 2,
            capture_failures: 3,
            misses_eager: 4,
            eager_steps_ungraphable: 5,
            flushes: 6,
            evicted_entries: 7,
            invalidated_entries: 8,
        };
        assert_eq!(
            s.to_string(),
            "hit 1, capture 2, capture_failed 3, eager_miss 4, ungraphable 5 (15 passes); flushes 6 (evicted 7), invalidated 8"
        );
    }
}

#[cfg(test)]
mod bufspec_c4_tests {
    //! CPU only: the runtime's regrowth requests.
    use super::*;

    /// The pinned logits staging starts at 4096 bytes and grows to whatever a
    /// 2- or 4-byte element row needs; it is host staging, not device payload.
    #[test]
    fn bufspec_logits_staging_row() {
        for bytes in [4096usize, 2 * 248320, 4 * 248320] {
            let ctx = format!("bytes={bytes}");
            let table = logits_stage_specs(bytes);
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(table.rows().len(), 1, "{ctx}");
            assert_eq!(table.rows()[0].backing, BufBacking::Pinned, "{ctx}");
            assert_eq!(table.total(BufBacking::Pinned).unwrap(), bytes, "{ctx}");
            assert_eq!(table.committed().unwrap(), 0, "{ctx}");
        }
    }

    /// The rollback snapshot buffer: one segment at build, `max(n, 1)`
    /// segments at every growth.
    #[test]
    fn bufspec_rollback_snapshot_row() {
        for bytes in [0usize, 256, 4 << 20] {
            let table = snap_buf_specs(bytes);
            table.validate().unwrap();
            assert_eq!(table.rows()[0].spec.bytes, bytes);
            assert_eq!(table.total(BufBacking::Device).unwrap(), bytes);
        }
    }

    /// The lazily allocated Qwen4 prompt logits.
    #[test]
    fn bufspec_qwen4_prompt_logits_table() {
        for (h, v) in [(64usize, 100usize), (2048, 248320)] {
            let ctx = format!("h={h} v={v}");
            let table = prompt_logits_specs(h, v);
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            let rows = table.rows();
            assert_eq!(rows.len(), 3, "{ctx}");
            assert_eq!(rows[0].spec.bytes, EXTRA_LOGITS_ROWS * h * 2, "{ctx}");
            assert_eq!(rows[1].spec.bytes, EXTRA_LOGITS_ROWS * 4, "{ctx}");
            assert_eq!(rows[2].spec.bytes, EXTRA_LOGITS_ROWS * v * 2, "{ctx}");
        }
    }
}
