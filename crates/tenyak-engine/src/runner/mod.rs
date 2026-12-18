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
use crate::spec::SpecTiming;
use crate::prefix::{CopyFault, RestoreFault};
use crate::prefixstore::Part;
use crate::profile::{Profile, Stage};
use crate::slots::{SlotState, SlotTable};
use crate::spec::{ActiveDrafter, DrafterCaps};
use crate::state::KvBank;
use crate::vision::Grid;

mod graph;

pub use graph::GraphStats;
pub(crate) use graph::{GraphKey, PassRun};

use crate::arch::inkling2::runner::Inkling2Runner;
use crate::arch::qwen3::runner::Qwen3Runner;
use crate::arch::qwen4::runner::Qwen4Runner;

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
    /// Which slots are free, live or kept (#123).
    pub(crate) slot_table: SlotTable,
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

        // converted on this thread: fanning the loop out was within noise (98199dc, #35)
        let mut out = vec![0f32; need];
        for (o, b) in out.iter_mut().zip(bits.iter()) {
            *o = tenyak_cuda::bf16_to_f32(*b);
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
    Qwen3(Box<Qwen3Runner>),
}

impl ModelRunner {
    pub fn arch(&self) -> ModelArch {
        match self {
            Self::Qwen4(_) => ModelArch::Qwen4Moe,
            Self::Inkling2(_) => ModelArch::Inkling2Loop,
            Self::Qwen3(_) => ModelArch::Qwen3Dense,
        }
    }

    pub fn slots(&self) -> usize {
        match self {
            Self::Qwen4(q) => q.state.slots,
            Self::Inkling2(i) => i.state.slots,
            Self::Qwen3(q) => q.state.slots,
        }
    }

    pub fn max_len(&self) -> usize {
        match self {
            Self::Qwen4(q) => q.state.max_len,
            Self::Inkling2(i) => i.state.max_len,
            Self::Qwen3(q) => q.state.max_len,
        }
    }

    pub fn max_tokens(&self) -> usize {
        match self {
            Self::Qwen4(q) => q.ws.max_tokens,
            Self::Inkling2(i) => i.ws.max_tokens,
            Self::Qwen3(q) => q.ws.max_tokens,
        }
    }

    pub fn logits_rows(&self) -> usize {
        match self {
            Self::Qwen4(q) => q.ws.logits_rows,
            Self::Inkling2(i) => i.ws.logits_rows,
            Self::Qwen3(q) => q.ws.logits_rows,
        }
    }

    pub fn seq_len(&self, slot: usize) -> usize {
        match self {
            Self::Qwen4(q) => q.state.seq_len[slot],
            Self::Inkling2(i) => i.state.seq_len[slot],
            Self::Qwen3(q) => q.state.seq_len[slot],
        }
    }

    pub fn set_seq_len(&mut self, slot: usize, len: usize) {
        match self {
            Self::Qwen4(q) => q.state.seq_len[slot] = len,
            Self::Inkling2(i) => i.state.seq_len[slot] = len,
            Self::Qwen3(q) => q.state.seq_len[slot] = len,
        }
    }

    pub(crate) fn seq_len_mut(&mut self) -> &mut Vec<usize> {
        match self {
            Self::Qwen4(q) => &mut q.state.seq_len,
            Self::Inkling2(i) => &mut i.state.seq_len,
            Self::Qwen3(q) => &mut q.state.seq_len,
        }
    }

    /// The pool's and the slot table's per-slot vectors all cover every slot.  `tracked` is
    /// the slot table's length.
    pub(crate) fn check_state_lengths(&self, tracked: usize) -> Result<(), String> {
        match self {
            Self::Qwen4(q) => {
                let slots = q.state.slots;
                if tracked != slots
                    || q.state.seq_len.len() != slots
                    || q.state.ngram_ctx.len() != slots
                {
                    return Err(format!(
                        "kvpool/slot-vectors: slot vectors have lengths ({}, {}, {}), expected {slots}",
                        tracked,
                        q.state.seq_len.len(),
                        q.state.ngram_ctx.len(),
                    ));
                }
                Ok(())
            }
            Self::Inkling2(i) => {
                let slots = i.state.slots;
                if tracked != slots || i.state.seq_len.len() != slots {
                    return Err(format!(
                        "kvpool/slot-vectors: slot vectors have lengths ({}, {}), expected {slots}",
                        tracked,
                        i.state.seq_len.len(),
                    ));
                }
                Ok(())
            }
            Self::Qwen3(q) => {
                let slots = q.state.slots;
                if tracked != slots || q.state.seq_len.len() != slots || q.state.ngram_ctx.len() != slots {
                    return Err(format!(
                        "kvpool/slot-vectors: slot vectors have lengths ({}, {}, {}), expected {slots}",
                        tracked,
                        q.state.seq_len.len(),
                        q.state.ngram_ctx.len(),
                    ));
                }
                Ok(())
            }
        }
    }

    pub(crate) fn drafter(&self) -> &ActiveDrafter {
        match self {
            Self::Qwen4(q) => &q.drafter,
            Self::Inkling2(i) => &i.drafter,
            Self::Qwen3(q) => &q.drafter,
        }
    }

    pub(crate) fn drafter_mut(&mut self) -> &mut ActiveDrafter {
        match self {
            Self::Qwen4(q) => &mut q.drafter,
            Self::Inkling2(i) => &mut i.drafter,
            Self::Qwen3(q) => &mut q.drafter,
        }
    }

    /// The per-slot state owners a slot transition drives: the state pool, then the drafter.
    pub(crate) fn slot_parts_mut(&mut self) -> (&mut dyn SlotState, &mut dyn SlotState) {
        match self {
            Self::Qwen4(q) => (&mut q.state, &mut q.drafter),
            Self::Inkling2(i) => (&mut i.state, &mut i.drafter),
            Self::Qwen3(q) => (&mut q.state, &mut q.drafter),
        }
    }

    pub fn is_paged(&self) -> bool {
        match self {
            Self::Qwen4(q) => q.state.paged,
            Self::Inkling2(i) => i.state.paged,
            Self::Qwen3(q) => q.state.paged,
        }
    }

    pub(crate) fn kv_banks_with<R>(&self, f: impl FnOnce(&[&KvBank]) -> R) -> R {
        match self {
            Self::Qwen4(q) => match q.drafter.kv_bank() {
                Some(h) => f(&[&q.state.qsa, h]),
                None => f(&[&q.state.qsa]),
            },
            Self::Inkling2(i) => match i.drafter.kv_bank() {
                Some(fk) => f(&[&i.state.global_kv, fk]),
                None => f(&[&i.state.global_kv]),
            },
            Self::Qwen3(q) => match q.drafter.kv_bank() {
                Some(h) => f(&[&q.state.qsa, h]),
                None => f(&[&q.state.qsa]),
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
            Self::Qwen3(q) => q.state.kv_remap_for_test(qi, slot, row),
        }
    }

    pub fn state_device_bytes(&self) -> usize {
        match self {
            Self::Qwen4(q) => q.state.device_bytes(),
            Self::Inkling2(i) => i.state.device_bytes(),
            Self::Qwen3(q) => q.state.device_bytes(),
        }
    }

    pub fn ws_device_bytes(&self) -> usize {
        match self {
            Self::Qwen4(q) => q.ws.device_bytes(),
            Self::Inkling2(i) => {
                i.ws.device_bytes() + i.drafter.get::<crate::arch::inkling2::dspark::DsparkDrafter>().map_or(0, |d| d.ws_device_bytes())
            }
            Self::Qwen3(q) => q.ws.device_bytes(),
        }
    }

    pub fn per_slot_bytes(&self) -> (usize, usize) {
        match self {
            Self::Qwen4(q) => q.state.per_slot_bytes(),
            Self::Inkling2(i) => {
                let (mut fixed, mut per_tok) = i.state.per_slot_bytes();
                if let Some(ds) = i.drafter.get::<crate::arch::inkling2::dspark::DsparkDrafter>() {
                    let (df, dt) = ds.per_slot_bytes();
                    fixed += df;
                    per_tok += dt;
                }
                (fixed, per_tok)
            }
            Self::Qwen3(q) => q.state.per_slot_bytes(),
        }
    }

    pub fn step_cost(&self, rows: usize) -> f64 {
        match self {
            Self::Qwen4(q) => q.step_cost(rows),
            Self::Inkling2(i) => i.step_cost(rows),
            Self::Qwen3(q) => q.step_cost(rows),
        }
    }

    pub fn draft_vocab_policy(&self) -> DraftVocabPolicy {
        match self {
            Self::Qwen4(q) => q.draft_vocab_policy(),
            Self::Inkling2(i) => i.draft_vocab_policy(),
            Self::Qwen3(q) => q.draft_vocab_policy(),
        }
    }

    pub fn drafter_caps(&self) -> DrafterCaps {
        let logits_rows = match self {
            Self::Qwen4(q) => q.ws.logits_rows,
            Self::Inkling2(i) => i.ws.logits_rows,
            Self::Qwen3(q) => q.ws.logits_rows,
        };
        self.drafter().caps(logits_rows)
    }

    pub fn drafter_multi_k_cap(&self, n: usize, spec_k: usize) -> usize {
        self.drafter().multi_k_cap(n, spec_k)
    }

    pub fn drafter_state_device_bytes(&self) -> usize {
        self.drafter().state_device_bytes()
    }

    pub fn has_vision(&self) -> bool {
        match self {
            Self::Qwen4(q) => q.vision.is_some(),
            Self::Inkling2(i) => i.vision.is_some(),
            Self::Qwen3(_) => false,
        }
    }

    pub fn is_vision_placeholder(&self, tok: u32) -> bool {
        match self {
            Self::Qwen4(q) => {
                q.image_token_id == Some(tok as u64) || q.video_token_id == Some(tok as u64)
            }
            Self::Inkling2(i) => i.image_token_id == Some(tok as u64),
            Self::Qwen3(_) => false,
        }
    }

    pub fn video_token_id(&self) -> Option<u64> {
        match self {
            Self::Qwen4(q) => q.video_token_id,
            Self::Inkling2(_) | Self::Qwen3(_) => None,
        }
    }

    pub fn image_token_id(&self) -> Option<u64> {
        match self {
            Self::Qwen4(q) => q.image_token_id,
            Self::Inkling2(i) => i.image_token_id,
            Self::Qwen3(_) => None,
        }
    }

    pub fn prefix_fingerprint(&self, rt: &Runtime) -> [u8; 32] {
        match self {
            Self::Qwen4(q) => q.prefix_fingerprint(rt),
            Self::Inkling2(i) => i.prefix_fingerprint(rt),
            Self::Qwen3(q) => q.prefix_fingerprint(rt),
        }
    }

    pub fn capture_point_meta(&self, slot: usize) -> Vec<u8> {
        match self {
            Self::Qwen4(q) => q.capture_point_meta(slot),
            Self::Inkling2(_) => Vec::new(),
            Self::Qwen3(q) => q.capture_point_meta(slot),
        }
    }

    pub fn restore_point_meta(&mut self, slot: usize, meta: &[u8]) {
        match self {
            Self::Qwen4(q) => q.restore_point_meta(slot, meta),
            Self::Inkling2(_) => {}
            Self::Qwen3(q) => q.restore_point_meta(slot, meta),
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
            Self::Qwen3(q) => q.prefix_pieces(slot),
        }
    }

    pub fn prefix_kv_token_bytes(&self) -> usize {
        match self {
            Self::Qwen4(q) => q.prefix_kv_token_bytes(),
            Self::Inkling2(i) => i.prefix_kv_token_bytes(),
            Self::Qwen3(q) => q.prefix_kv_token_bytes(),
        }
    }

    /// The trunk's ranges, then the drafter's aux banks'.
    pub(crate) fn prefix_store_ranges(
        &self,
        slot: usize,
        r: usize,
        aux_rows: usize,
    ) -> Vec<(*mut c_void, usize, Part)> {
        let mut v = match self {
            Self::Qwen4(q) => q.prefix_store_ranges(slot, r),
            Self::Inkling2(i) => i.prefix_store_ranges(slot, r),
            Self::Qwen3(q) => q.prefix_store_ranges(slot, r),
        };
        v.extend(aux_ranges(self.drafter(), slot, r, aux_rows));
        v
    }

    pub fn has_mrope(&self, slot: usize) -> bool {
        match self {
            Self::Qwen4(q) => !q.mrope_spans[slot].is_empty(),
            Self::Inkling2(_) | Self::Qwen3(_) => false,
        }
    }

    pub fn clear_mrope(&mut self, slot: usize) {
        match self {
            Self::Qwen4(q) => q.mrope_spans[slot].clear(),
            Self::Inkling2(_) | Self::Qwen3(_) => {}
        }
    }

    pub fn retain_mrope(&mut self, slot: usize, pos: usize) {
        match self {
            Self::Qwen4(q) => q.mrope_spans[slot].retain(|sp| sp.end <= pos),
            Self::Inkling2(_) | Self::Qwen3(_) => {}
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
            Self::Qwen3(q) => q.state.n_linear,
        }
    }

    pub(crate) fn prefix_copy_ranges(
        &self,
        src: usize,
        dst: usize,
        r: usize,
        aux_rows: usize,
        kv_copy: bool,
        idx_copy: bool,
        aux_copy: bool,
    ) -> Vec<(*mut c_void, *mut c_void, usize, bool)> {
        let mut ranges = match self {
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
                ranges
            }
            Self::Inkling2(i) => i
                .state
                .positional_ranges(src, r)
                .into_iter()
                .zip(i.state.positional_ranges(dst, r))
                .map(|(s, d)| (d.0, s.0, s.1, kv_copy))
                .collect(),
            Self::Qwen3(q) => {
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
                ranges
            }
        };
        for bank in self.drafter().prefix_banks() {
            let h = bank
                .ranges(src, r, aux_rows)
                .into_iter()
                .zip(bank.ranges(dst, r, aux_rows));
            ranges.extend(h.map(|(s, d)| (d.0, s.0, s.1, aux_copy)));
        }
        ranges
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
                parts.extend(aux_digest_parts(&q.drafter, slot, len));
                parts.push(("running", q.state.pieces(slot)));
                // the drafter's own: the MTP head's indexer bookkeeping (live tail
                // entries only) and last row, or the DFlash2 ring
                parts.extend(q.drafter.digest_parts(slot));
                parts
            }
            Self::Inkling2(i) => {
                let mut parts = vec![("trunk kv", i.state.positional_ranges(slot, len))];
                parts.extend(aux_digest_parts(&i.drafter, slot, len));
                parts.push(("running", i.prefix_pieces(slot)));
                parts
            }
            Self::Qwen3(q) => {
                let mut parts: Vec<(&'static str, Vec<(*mut c_void, usize)>)> = vec![
                    ("trunk kv", q.state.positional(slot, len, false)),
                    ("trunk pooled keys", q.state.pooled_keys(slot, len)),
                ];
                parts.extend(aux_digest_parts(&q.drafter, slot, len));
                parts.push(("running", q.state.pieces(slot)));
                parts
            }
        }
    }

    pub fn aux_rows(&self, slot: usize) -> usize {
        self.drafter().aux_rows(slot)
    }

    pub fn set_aux_rows(&mut self, slot: usize, rows: usize) {
        self.drafter_mut().set_aux_rows(slot, rows);
    }

    pub fn copy_slot_meta(&mut self, src: usize, dst: usize) {
        self.drafter_mut().copy_slot_meta(src, dst);
    }
}

/// The drafter's aux banks' ranges of `slot` next to `r` trunk rows.
pub(crate) fn aux_ranges(
    drafter: &ActiveDrafter,
    slot: usize,
    r: usize,
    aux_rows: usize,
) -> Vec<(*mut c_void, usize, Part)> {
    drafter
        .prefix_banks()
        .iter()
        .flat_map(|b| b.ranges(slot, r, aux_rows))
        .map(|(p, n)| (p, n, Part::Aux))
        .collect()
}

/// Each aux bank's rows, and its pooled keys when the store keeps them, as
/// digest parts of their own.
fn aux_digest_parts(
    drafter: &ActiveDrafter,
    slot: usize,
    len: usize,
) -> Vec<(&'static str, Vec<(*mut c_void, usize)>)> {
    let own = drafter.aux_rows(slot).min(len);
    let mut parts = Vec::new();
    for b in drafter.prefix_banks() {
        let n = b.rows.of(len, own);
        parts.push((b.id.kv_part_name(), b.bank.positional(slot, n, true, false)));
        if b.keys {
            parts.push((b.id.keys_part_name(), b.bank.positional(slot, n, false, true)));
        }
    }
    parts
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
