//! Weight store: `mmap`'d safetensors shards plus device residency.
//!
//! Tiers, per `docs/DESIGN.md` §3.1:
//!   * boot does nothing but `mmap` (and parse the tiny JSON headers), so the
//!     process is usable immediately;
//!   * a tensor is copied into device memory the first time it is needed, and
//!     a background warmer does the rest ahead of time;
//!   * the n-gram embedding table is **never** copied — it is 41 GB and each
//!     token touches 16 rows of 128 dims, so rows are gathered straight out of
//!     the page cache.
//!
//! We deliberately do not `cudaHostRegister` the shards: registration
//! page-locks the whole range, and shards mix expert weights with n-gram rows,
//! so registering would pin the very table we want the kernel to evict.
//!
//! ## The n-gram table is read randomly, and readahead destroys it
//!
//! Each token gathers 16 rows of 128 bf16 = 256 B, and those rows land at
//! uniformly random offsets across a 38 GiB table.  Every gather is therefore a
//! cold 4 KiB page fault with no locality at all.  The kernel's default
//! readahead reads a window around each fault, and on this access pattern that
//! window is pure waste.
//!
//! Measured on a 512k-token prefill before this was fixed: a 2048-token chunk
//! needs 2048 * 16 * 256 B = 8.4 MB of n-gram bytes, but the process read
//! ~1.7 GB from disk to serve it — about 200x amplification — at 271 MB/s.
//! That alone put prefill at ~6.3 s per 2048-token chunk (~320 tok/s) and made
//! it *rise* with context as the page cache filled.
//!
//! So the n-gram ranges are marked `MADV_RANDOM`, which disables readahead and
//! makes each fault read exactly the page it needs, and the gather itself runs
//! on several threads because the reads are latency- rather than
//! bandwidth-bound.

use std::collections::HashMap;
use crate::nemochonk::{NemoConfig, NemoInventory, layout::Conversion};
use std::fs::File;
use std::os::unix::io::IntoRawFd;
use std::os::raw::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use knobs::Ns;
use memmap2::{Mmap, MmapOptions};
use tenyak_cuda::bufspec::{BufAllocError, BufBacking, BufCursor, BufRow, BufTable};
use tenyak_cuda::{memcpy_async, DeviceBuf, PinnedBuf, Stream, VmmRange, MEMCPY_HOST_TO_DEVICE};

use crate::config::{ModelArch, ModelConfig, StoreCaps};
use crate::layout::LayoutAdapter;
use crate::ngram_table::{self, NgramTable};
use crate::safetensors::{Dtype, ShardHeader};
use crate::weight::{QuantFormat, WeightMatrix};

/// The one row a sliceable tensor's reservation is made from: the tensor's
/// whole bytes, already a multiple of the VMM granularity.
fn slice_reserve_specs(id: usize, nbytes: usize) -> BufTable {
    BufTable::from_rows("store slice reservation", [BufRow::reserve_at("slice", id, nbytes)])
}

/// The one row a promoted run's mapping is made from: `len` bytes at the run's
/// own offset inside its reservation.
fn slice_map_specs(e0: usize, len: usize) -> BufTable {
    BufTable::from_rows("store slice mapping", [BufRow::map_at("slice_map", e0, len)])
}

/// The one row a whole-tensor promotion is made from.
fn tensor_promotion_specs(id: usize, nbytes: usize) -> BufTable {
    BufTable::from_rows("store tensor promotion", [BufRow::device_at("tensor", id, nbytes)])
}

/// The two pinned staging buffers one promoting thread allocates on its first
/// staged copy.
fn thread_staging_specs() -> BufTable {
    let bytes = STAGE_BYTES + 2 * DIRECT_ALIGN;
    BufTable::from_rows(
        "store thread staging",
        [BufRow::pinned_at("stage", 0, bytes), BufRow::pinned_at("stage", 1, bytes)],
    )
}

/// The holder import's rows, in allocation order: the manifest-sized External
/// root, then one view per imported tensor (its id, its offset, its length).
fn holder_import_specs(arena_bytes: usize, views: &[(usize, usize, usize)]) -> BufTable {
    let mut rows = Vec::with_capacity(views.len() + 1);
    rows.push(BufRow::external("holder_arena", arena_bytes));
    for &(id, _off, n) in views {
        rows.push(BufRow::alias_at("tensor", BufBacking::External, id, "holder_arena", n));
    }
    BufTable::from_rows("holder import", rows)
}

/// The one row the holder's export arena is made from: big tensors first on
/// 2 MiB boundaries, the rest packed at 4 KiB, the whole rounded to 2 MiB.
fn holder_export_specs(bytes: usize) -> BufTable {
    BufTable::from_rows("holder export", [BufRow::device("holder_arena", bytes)])
}

/// The tensors a holder manifest must carry, with their offsets in the arena:
/// every tensor the store warms (the streamed n-gram table and the metadata
/// are not), each with the length the store has and inside the arena.  Pure.
fn holder_placement(
    infos: &[TensorInfo],
    policy: &StorePolicy,
    table: &HashMap<&str, (usize, usize)>,
    bytes: usize,
) -> Result<Vec<(usize, usize)>, String> {
    let mut place = Vec::new();
    for i in infos.iter().filter(|i| !policy.is_host_stream(&i.name)) {
        match table.get(i.name.as_str()) {
            Some(&(off, n)) if n == i.nbytes && off.checked_add(n).is_some_and(|end| end <= bytes) => {
                place.push((i.id, off))
            }
            _ => return Err(format!("the holder has no matching {}", i.name)),
        }
    }
    Ok(place)
}

/// The whole holder import, validated before anything is opened: the
/// manifest-sized External root, then every tensor's view inside it at its own
/// offset.  Returns the `(id, offset, bytes)` of each view to borrow.  Pure.
fn holder_import_plan(bytes: usize, views: &[(usize, usize, usize)]) -> Result<Vec<(usize, usize, usize)>, String> {
    let table = holder_import_specs(bytes, views);
    let mut cur = table.cursor().map_err(|e| e.to_string())?;
    let arena_bytes = cur.next_external("holder_arena", None).map_err(|e| e.to_string())?;
    let mut planned = Vec::with_capacity(views.len());
    for &(id, off, _n) in views {
        let row = cur
            .next_alias("tensor", Some(id), arena_bytes, off)
            .map_err(|e| e.to_string())?;
        planned.push((id, off, row.spec.bytes));
    }
    cur.finish().map_err(|e| e.to_string())?;
    Ok(planned)
}

/// Options controlling which tensors [`ModelStore`] warms and counts as resident.
#[derive(Debug, Clone, Copy)]
pub struct StoreOptions {
    /// Whether the checkpoint's drafter tensors (`mtp.*`, or NemoChonk's
    /// `mtp_*`) are warmed and counted toward [`ModelStore::all_resident`].
    pub include_mtp: bool,
}

impl Default for StoreOptions {
    fn default() -> Self {
        Self { include_mtp: true }
    }
}

/// Architecture-derived policy controlling host streaming, sliced promotion,
/// layout adaptation, and external safetensors files.
#[derive(Debug, Clone)]
pub struct StorePolicy {
    /// Tensor name prefixes/markers that stay host-resident and are streamed
    /// from the page cache rather than promoted to device memory.
    pub host_stream_prefixes: Vec<&'static str>,
    /// Tensor name markers eligible for per-expert VMM sliced promotion.
    pub sliceable_markers: Vec<&'static str>,
    /// Additional safetensors files in the checkpoint directory to mmap and
    /// expose as `(filename, tensor_name_prefix)`.
    pub extra_files: Vec<(String, String)>,
    /// Tensor name prefixes the background warmer skips: promoted on demand
    /// only (NemoChonk's vision tower, so text-only requests do not pay).
    pub lazy_markers: Vec<&'static str>,
    layout: LayoutAdapter,
    /// Parsed NemoChonk parameters, needed by [`LayoutAdapter::NemoChonk`].
    nemochonk: Option<NemoConfig>,
}

impl StorePolicy {
    /// Default policy matching Qwen4-35B-A3B checkpoints.
    pub fn qwen4_default() -> Self {
        Self::from_caps(ModelArch::Qwen4Moe.caps().store, true)
    }

    /// No layout adaptation and no streaming: every tensor in the directory as
    /// named (used by the vision checks on a vision-only checkpoint).
    pub fn identity() -> Self {
        Self {
            host_stream_prefixes: Vec::new(),
            sliceable_markers: Vec::new(),
            extra_files: Vec::new(),
            lazy_markers: Vec::new(),
            layout: LayoutAdapter::Identity,
            nemochonk: None,
        }
    }

    /// Derive a [`StorePolicy`] from a parsed [`ModelConfig`].
    pub fn from_config(cfg: &ModelConfig, include_mtp: bool) -> Self {
        let mut policy = Self::from_caps(cfg.caps().store, include_mtp);
        if let crate::ArchConfig::NemoChonk(nemo) = &cfg.arch {
            policy.nemochonk = Some((**nemo).clone());
            policy.lazy_markers = vec![
                "vision_encoder.",
                "patch_merger.",
                "pre_mm_projector_norm.",
                "vision_language_adapter.",
            ];
        }
        policy
    }

    fn from_caps(caps: StoreCaps, include_mtp: bool) -> Self {
        Self {
            host_stream_prefixes: caps.host_stream_prefixes.to_vec(),
            sliceable_markers: caps.sliceable_markers.to_vec(),
            lazy_markers: Vec::new(),
            layout: caps.layout,
            nemochonk: None,
            extra_files: caps
                .mtp_file
                .filter(|_| include_mtp)
                .map(|(file, prefix)| (file.to_owned(), prefix.to_owned()))
                .into_iter()
                .collect(),
        }
    }

    pub fn layout_adapter(&self) -> LayoutAdapter {
        self.layout
    }

    pub fn is_host_stream(&self, name: &str) -> bool {
        self.host_stream_prefixes
            .iter()
            .any(|p| name.contains(p))
    }

    pub fn is_sliceable(&self, name: &str) -> bool {
        self.sliceable_markers.iter().any(|m| name.contains(m))
    }

    pub fn is_lazy(&self, name: &str) -> bool {
        self.lazy_markers.iter().any(|m| name.starts_with(m))
    }
}

const COMPANION_SUFFIXES: [&str; 4] = [
    "_scale",
    "_amax",
    "_outer_scale_denominator",
    "_scale_inv",
];

fn is_companion_name(name: &str) -> bool {
    COMPANION_SUFFIXES.iter().any(|s| name.ends_with(s))
}

fn prefixes_overlap(a: &str, b: &str) -> bool {
    a.starts_with(b) || b.starts_with(a)
}

/// Whether a tensor belongs to the checkpoint's own drafter.
fn is_mtp_name(name: &str) -> bool {
    name.starts_with("mtp.") || name.starts_with("mtp_")
}

/// A byte range of one shard file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Piece {
    pub shard: usize,
    /// Absolute byte offset within the shard file.
    pub offset: usize,
    pub nbytes: usize,
}

#[derive(Debug)]
pub struct TensorInfo {
    pub id: usize,
    pub name: String,
    /// The first piece's shard and offset.  Only meaningful on its own for a
    /// tensor with one piece (see [`TensorInfo::is_contiguous`]).
    pub shard: usize,
    /// Absolute byte offset within the shard file.
    pub offset: usize,
    pub nbytes: usize,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
    /// Where the bytes live, in order.  One piece for a tensor stored as such;
    /// several for a logical tensor fused from per-expert tensors (see
    /// [`crate::layout`]).  Promotion concatenates them.
    pub pieces: Vec<Piece>,
}

impl TensorInfo {
    pub fn elems(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_ngram(&self) -> bool {
        self.name.contains("ngram_embedding")
    }
    pub fn is_expert(&self) -> bool {
        self.name.contains(".experts.")
    }
    /// One byte range in one shard (everything the checkpoint stores as a
    /// tensor; not a fused per-expert tensor).
    pub fn is_contiguous(&self) -> bool {
        self.pieces.len() == 1 && self.pieces[0].nbytes == self.nbytes
    }
}

/// A part of a byte range of a tensor that lies in one piece.
#[derive(Debug, Clone, Copy)]
struct Seg {
    shard: usize,
    /// absolute file offset
    file_off: usize,
    len: usize,
    /// offset from the start of the requested range
    rel: usize,
    /// the segment is a whole piece
    whole: bool,
}

pub struct Shard {
    pub path: PathBuf,
    pub mmap: Mmap,
    pub header: ShardHeader,
    /// Kept open so promotion can `posix_fadvise` the source range away.
    pub fd: std::os::unix::io::RawFd,
    /// The same file opened `O_DIRECT` (-1 if that failed), for promotion
    /// reads that bypass the page cache.
    pub dfd: std::os::unix::io::RawFd,
}

impl Drop for Shard {
    fn drop(&mut self) {
        if self.fd >= 0 {
            unsafe { libc::close(self.fd) };
        }
        if self.dfd >= 0 {
            unsafe { libc::close(self.dfd) };
        }
    }
}

/// A stacked expert tensor made resident one expert at a time.
///
/// Each layer's routed experts are one tensor (`[256, 1024, 2048]` for
/// gate_up, `[256, 2048, 512]` for down), so promoting by tensor made the first
/// token of an 8-token prompt wait for all 67.7 GiB.  Here the tensor's device
/// address range is reserved up front and each expert's 4 MiB / 2 MiB slice is
/// backed by its own physical allocation when first needed (the slices are
/// whole multiples of the 2 MiB mapping granularity).  The kernels index the
/// stacked tensor as before; the forward pass makes the experts a call routes
/// to resident before launching them (`ensure_slices`).
///
/// A slice is the unit of residency.  It is one expert when an expert is a
/// whole number of mapping granules (BF16: 4 MiB gate_up, 2 MiB down), and
/// `per` consecutive experts when an expert is smaller than a granule (FP8
/// down_proj is 1 MiB, so a slice is two experts).
/// Verification only: inject a failure into sliced expert promotion
/// (`ModelStore::promote_run`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PromoteFault {
    #[default]
    None,
    /// The n-th `promote_run` map after arming (1-based) fails; disarms itself.
    /// `MapNth(0)` never fires and is mapped to `None`.
    MapNth(u32),
    /// Every `promote_run` fails at its `VmmRange::map`, until re-armed.
    MapAlways,
    /// The n-th `promote_run` copy after arming (1-based) fails; disarms itself.
    /// `CopyNth(0)` never fires and is mapped to `None`.
    CopyNth(u32),
    /// Every `promote_run` fails at its `staged_copy_range`, until re-armed.
    CopyAlways,
    /// Every `staged_copy_range` fails *after* it has queued its real H2D
    /// DMAs on the staging streams and *before* its trailing sync, until
    /// re-armed.  `CopyNth`/`CopyAlways` short-circuit before
    /// `staged_copy_range` runs at all, so they never exercise the
    /// sync-on-error loop that makes the caller's `VmmRange::unmap` safe.
    CopyAfterQueue,
}

struct Sliced {
    range: VmmRange,
    slice_bytes: usize,
    /// experts per slice
    per: usize,
    /// per slice: 0 absent, 1 being promoted, 2 resident, 3 terminal failure
    state: Vec<AtomicU8>,
    nres: AtomicUsize,
    /// The first promotion failure of this tensor, returned verbatim to
    /// every waiter observing state 3.
    error: std::sync::Mutex<Option<String>>,
}

/// Whether `ModelStore::open` looks for a weight holder (`TENYAK_HOLD=0`
/// turns it off; the holder itself sets that before it opens the store).
fn holder_enabled() -> bool {
    std::env::var("TENYAK_HOLD").as_deref() != Ok("0")
}

/// Whether stacked expert tensors are promoted per expert
/// (`TENYAK_SLICED=0` promotes them whole).  Needs the CUDA virtual memory
/// API.
fn sliced_promotion() -> bool {
    static M: OnceLock<bool> = OnceLock::new();
    *M.get_or_init(|| {
        std::env::var("TENYAK_SLICED").as_deref() != Ok("0")
            && VmmRange::granularity() > 0
    })
}

/// Whether `info` is promoted one expert at a time with the given flags, and
/// if so its `(experts per slice, slice_bytes)`.  Pure: takes the VMM
/// granularity and the sliced-promotion decision instead of querying them.
pub fn slice_eligibility(
    info: &TensorInfo,
    is_companion: bool,
    policy: &StorePolicy,
    sliced_enabled: bool,
    granularity: usize,
) -> Option<(usize, usize)> {
    let n = info.shape.first().copied().unwrap_or(0);
    if !sliced_enabled
        || granularity == 0
        || !policy.is_sliceable(&info.name)
        || is_companion
        || info.shape.len() < 2
        || n <= 1
        || !info.nbytes.is_multiple_of(n)
    {
        return None;
    }
    let per_expert = info.nbytes / n;
    let per = if per_expert == 0 {
        0
    } else if per_expert.is_multiple_of(granularity) {
        1
    } else if granularity.is_multiple_of(per_expert) && n.is_multiple_of(granularity / per_expert) {
        granularity / per_expert
    } else {
        0
    };
    (per > 0 && n / per > 1).then_some((per, per_expert * per))
}

/// One row of the pure residency visitor: what promoting the warm weights
/// allocates, per store tensor.  Logical warmable bytes stay distinct from
/// the physical rows: a sliced tensor reserves its whole range (VA only) and
/// maps expert slices on demand; a holder-imported tensor is an already-paid
/// External root with one view per tensor; a companion is visited with its
/// matrix.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidencyRow {
    pub id: usize,
    pub name: String,
    pub backing: BufBacking,
    pub bytes: usize,
    /// Number of physical rows this entry stands for (a sliced tensor's max
    /// mapped slices, or 1).
    pub count: usize,
    pub current: bool,
}

/// What the residency visitor found.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResidencyTotals {
    /// Logical warmable bytes over the tensors visited (n-grams and an
    /// excluded head are not visited).
    pub logical_warmable: u64,
    /// Logical bytes already resident (holder or warming so far).
    pub resident: u64,
    /// Local device/pinned storage the process still owes.
    pub physical_local: u64,
    /// An imported External arena's bytes (already paid; counted once).
    pub external_bytes: u64,
}

/// The pure residency visitor (issue #113): for every warm tensor, call `f`
/// once per row.  No device, no environment, no VMM query and no payload
/// read.  `sliced_enabled` and `granularity` are passed in; `imported` is
/// true when a holder already mapped the weights (External, zero local
/// promotion), and `resident` marks tensors already resident (partial holder
/// or warming).  Companions are visited with their matrix once; `should_warm`
/// decides the head exclusion and streamed n-grams.
#[allow(clippy::too_many_arguments)]
pub fn visit_residency(
    infos: &[TensorInfo],
    companions: &[[Option<usize>; 3]],
    is_companion: &[bool],
    policy: &StorePolicy,
    include_mtp: bool,
    sliced_enabled: bool,
    granularity: usize,
    imported: bool,
    resident: &[bool],
    mut f: impl FnMut(ResidencyRow),
) -> ResidencyTotals {
    let mut t = ResidencyTotals::default();
    let should_warm = |i: &TensorInfo| -> bool {
        !policy.is_host_stream(&i.name)
            && !policy.is_lazy(&i.name)
            && (include_mtp || !is_mtp_name(&i.name))
    };
    for i in infos {
        if !should_warm(i) || is_companion[i.id] {
            continue;
        }
        // the tensor and its own companions (each companion belongs to one matrix)
        let mut ids = vec![i.id];
        for c in companions[i.id].into_iter().flatten() {
            if c < infos.len() && should_warm(&infos[c]) {
                ids.push(c);
            }
        }
        let logical: u64 = ids.iter().map(|&id| infos[id].nbytes as u64).sum();
        t.logical_warmable += logical;
        if imported {
            t.resident += logical;
            t.external_bytes += logical;
            for &id in &ids {
                f(ResidencyRow {
                    id,
                    name: infos[id].name.clone(),
                    backing: BufBacking::External,
                    bytes: infos[id].nbytes,
                    count: 1,
                    current: true,
                });
            }
            continue;
        }
        let slice = slice_eligibility(i, false, policy, sliced_enabled, granularity);
        for &id in &ids {
            let info = &infos[id];
            let bytes = info.nbytes;
            let is_res = resident.get(id).copied().unwrap_or(false);
            if is_res {
                t.resident += bytes as u64;
            } else {
                t.physical_local += bytes as u64;
            }
            let mut count = 1usize;
            let mut backing = BufBacking::Device;
            if id == i.id {
                if let Some((per, _)) = slice {
                    // the reserve is address space only; every slice mapped is
                    // physical memory, one row per slice up to full residency
                    f(ResidencyRow {
                        id,
                        name: info.name.clone(),
                        backing: BufBacking::Reserve,
                        bytes,
                        count: 1,
                        current: false,
                    });
                    let n = info.shape.first().copied().unwrap_or(0);
                    count = n / per;
                    backing = BufBacking::Map;
                }
            }
            let row_bytes = if backing == BufBacking::Map { bytes / count.max(1) } else { bytes };
            f(ResidencyRow {
                id,
                name: info.name.clone(),
                backing,
                bytes: row_bytes,
                count,
                current: is_res,
            });
        }
    }
    t
}

/// Decrements `prefetch_running` however an n-gram readahead thread exits.
struct PrefetchGuard(Arc<AtomicUsize>);
impl Drop for PrefetchGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Decrements `warm_running` however a promoter thread exits.
struct WarmGuard(Option<Arc<ModelStore>>);
impl Drop for WarmGuard {
    fn drop(&mut self) {
        if let Some(store) = self.0.take() {
            store.warm_running.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// The first local of every promoter thread, so it is dropped last: after
/// the thread's own reference to the store (the last one frees every device
/// buffer) and its pinned staging are gone, it tells the exit handler this
/// thread will make no more CUDA calls.
struct ExitGuard;
impl Drop for ExitGuard {
    fn drop(&mut self) {
        STAGE.with(|c| drop(c.borrow_mut().take()));
        WARM_THREADS.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Process exit while promoter threads are still copying: CUDA tears itself
/// down in an `atexit` handler, and a promoter inside a driver call at that
/// moment crashed the process (exit 139 after a passing forwardcheck).  This
/// handler is registered after CUDA initialises, so it runs first: it tells
/// the promoters to stop and waits (bounded) for them to leave.
static WARM_STOP: AtomicBool = AtomicBool::new(false);
static WARM_THREADS: AtomicUsize = AtomicUsize::new(0);
extern "C" fn stop_warmers_at_exit() {
    WARM_STOP.store(true, Ordering::Release);
    let t0 = std::time::Instant::now();
    while WARM_THREADS.load(Ordering::Acquire) > 0
        && t0.elapsed() < std::time::Duration::from_secs(5)
    {
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}
fn register_exit_stop() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| unsafe {
        libc::atexit(stop_warmers_at_exit);
    });
}

pub struct ModelStore {
    nemo_inventory: Option<NemoInventory>,
    conversions: HashMap<usize, Conversion>,
    pub dir: PathBuf,
    pub shards: Vec<Shard>,
    pub infos: Vec<TensorInfo>,
    pub index: HashMap<String, usize>,
    pub ngram: Option<NgramTable>,
    policy: StorePolicy,
    /// Per-tensor quantization companion ids `[scale, amax, denom]` promoted
    /// alongside the primary weight tensor.
    companions: Vec<[Option<usize>; 3]>,
    /// True for tensors that are companions of another weight tensor.
    is_companion: Vec<bool>,
    resident: Vec<OnceLock<DeviceBuf>>,
    /// Stacked expert tensors (`[E, ...]`) whose experts become resident one
    /// at a time; `None` for everything else.  Lazily initialized on first
    /// device/slicing access so CPU inspection never touches CUDA.  See [`Sliced`].
    sliced: OnceLock<Vec<Option<Sliced>>>,
    sliced_init: std::sync::Mutex<()>,
    /// Expert slices a forward pass is waiting for.  Promoter threads take
    /// these before their own background order, and the waiting thread works
    /// the queue too.
    urgent: std::sync::Mutex<std::collections::VecDeque<(usize, usize)>>,
    /// Set once every warmable tensor is fully resident.
    all_resident: AtomicBool,
    /// See [`ModelStore::release_expert_warmer`].
    expert_gate: AtomicBool,
    /// Forward passes currently waiting in `ensure_slices`.  Background
    /// promotion starts no new read while this is non-zero, so a waiting pass
    /// gets the whole disk instead of a share of it.
    urgent_waiters: AtomicUsize,
    /// Held while a tensor is being promoted, so a second thread asking for it
    /// waits for the first copy instead of reading the tensor again.
    promoting: Vec<std::sync::Mutex<()>>,
    stream: OnceLock<Stream>,
    stream_init: std::sync::Mutex<()>,
    pub warmed_bytes: AtomicU64,
    pub warmed_tensors: AtomicU64,
    /// Nanoseconds spent blocked in first-touch promotion.  A cold call spends
    /// tens of seconds here and nothing else, so it is worth separating from
    /// compute when profiling.
    promote_ns: AtomicU64,
    promote_malloc_ns: AtomicU64,
    promote_copy_ns: AtomicU64,
    promote_drop_ns: AtomicU64,
    /// Verification only: the armed [`PromoteFault`] as a tag
    /// (`0` unset, `1` `MapNth`, `2` `MapAlways`, `3` `CopyNth`, `4`
    /// `CopyAlways`, `5` `CopyAfterQueue`); see
    /// [`ModelStore::set_promote_fault_for_test`].
    promote_fault: AtomicU8,
    /// Verification only: how many more times the armed `Nth` fault fires.
    promote_fault_left: AtomicU32,
    /// Gate the warmer waits on before it starts promoting.
    ///
    /// Warming competes with the first forward for the same CUDA allocator and
    /// the same disk, and a short prompt needs only ~9 GiB of the 67.7 GiB: the
    /// dense path, 8 experts per layer, and lm_head.  With the warmer running
    /// from engine construction, an 8-token prompt still took 27.8 s to its
    /// first chunk, because its own allocations queued behind 1338 of the
    /// warmer's.  So the warmer waits until the first forward has returned and
    /// only then fills in the rest.
    warm_gate: Arc<AtomicBool>,
    /// Promoter threads that have not exited yet.  They issue `cudaMalloc` and
    /// legacy-stream copies, which would invalidate a graph capture on the
    /// engine's (blocking) stream, so the engine only captures once this is 0.
    warm_running: AtomicUsize,
    /// Set by `stop_warmers`.
    stop: AtomicBool,
    /// Ceiling on resident weight bytes, set by the engine from the device's
    /// total minus everything else it has already allocated.
    ///
    /// Without this the warmer happily promotes all 67.7 GiB into a pool that
    /// has already given 41.49 GiB to a 4 x 512k state pool, and the run dies
    /// with a `cudaMalloc: out of memory` from the warmer thread.  Measured:
    /// 4 x 512k allocated its state fine, then OOM'd in the warmer on layer 22.
    warm_budget: AtomicU64,
    /// Set once the warmer has given up for want of budget, so it logs once.
    warm_halted: AtomicBool,
    /// The weight holder's arena, when the weights were imported from one
    /// (see [`ModelStore::import_holder`]): every tensor is then resident from
    /// the start and nothing is read from disk but the n-gram table.
    imported: Option<tenyak_cuda::IpcImport>,
    /// Whether `mtp.*` tensors are warmed and counted toward `all_resident`.
    include_mtp: bool,
    /// Readahead threads of `prefault_ngram_rows_async` still running.  Its
    /// own `Arc`: a thread counts itself out after it has let go of the store.
    prefetch_running: Arc<AtomicUsize>,
    /// Hints dropped because too many were already running.
    prefetch_dropped: AtomicU64,
}

/// Per-thread staging for weight promotion: two pinned buffers, each with its
/// own non-blocking stream, so one chunk's host-to-device DMA overlaps the
/// `pread` of the next.
struct Stage {
    buf: [PinnedBuf; 2],
    streams: [Stream; 2],
    repack_buf: Option<DeviceBuf>,
}

const STAGE_BYTES: usize = 16 << 20;
/// Pieces of a fused tensor below this are packed into one staging DMA.
const PACK_MAX: usize = 1 << 20;

/// `pread` exactly `len` bytes at `off` into `dst`.
fn pread_exact(fd: i32, dst: *mut u8, len: usize, off: usize, name: &str) -> Result<(), String> {
    let mut got = 0usize;
    while got < len {
        let r = unsafe {
            libc::pread(fd, dst.add(got) as *mut c_void, len - got, (off + got) as libc::off_t)
        };
        if r <= 0 {
            return Err(format!(
                "read {name}: {}",
                if r == 0 {
                    "unexpected EOF".to_string()
                } else {
                    std::io::Error::last_os_error().to_string()
                }
            ));
        }
        got += r as usize;
    }
    Ok(())
}
/// O_DIRECT needs file offsets and lengths in whole blocks; the staging
/// buffers carry this much slack for the unaligned head and tail.
const DIRECT_ALIGN: usize = 4096;

thread_local! {
    static STAGE: std::cell::RefCell<Option<Stage>> = const { std::cell::RefCell::new(None) };
}

pub(crate) fn page_size() -> usize {
    let v = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if v <= 0 {
        4096
    } else {
        v as usize
    }
}

fn slice_log_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| knobs::ns::flag(Ns::Debug, "slice-log"))
}

impl ModelStore {
    /// Open the whole checkpoint: every shard is `mmap`'d and every tensor is
    /// indexed.  Nothing is copied to the device until [`Self::device_ptr`]
    /// asks for a tensor.
    pub fn open(dir: &Path) -> Result<Self, String> {
        Self::open_with_policy(dir, StorePolicy::qwen4_default(), StoreOptions::default())
    }

    /// Open the whole checkpoint with explicit residency options.
    pub fn open_with_options(dir: &Path, opts: StoreOptions) -> Result<Self, String> {
        Self::open_with_policy(dir, StorePolicy::qwen4_default(), opts)
    }

    /// Open the whole checkpoint with an explicit [`StorePolicy`] and [`StoreOptions`].
    pub fn open_with_policy(
        dir: &Path,
        policy: StorePolicy,
        opts: StoreOptions,
    ) -> Result<Self, String> {
        Self::open_impl(dir, None, policy, opts, true)
    }

    /// Open the checkpoint's index only, for a planner: like
    /// [`Self::open_with_options`], but a running `tenyak-hold` holder is not
    /// imported, so nothing touches the GPU (the import opens a CUDA IPC
    /// handle).  [`Self::is_imported`] is then always false.
    pub fn open_index(dir: &Path, opts: StoreOptions) -> Result<Self, String> {
        Self::open_index_with_policy(dir, StorePolicy::qwen4_default(), opts)
    }

    /// [`Self::open_index`] with the same config-derived [`StorePolicy`] the
    /// runtime opens with: no holder import, no promotion, no VMM query, no
    /// warm thread and no payload scan.  Inkling's separate `mtp.safetensors`
    /// is included when `policy` carries it and the file is present; a
    /// missing file is not an error here (the caller checks for
    /// `mtp.fuse_weight`).
    pub fn open_index_with_policy(
        dir: &Path,
        policy: StorePolicy,
        opts: StoreOptions,
    ) -> Result<Self, String> {
        Self::open_impl(dir, None, policy, opts, false)
    }

    /// Open only the tensors whose name starts with `prefix`.
    ///
    /// Shards that hold no such tensor are not opened at all, so a consumer
    /// that needs one module — the vision tower, say — never maps the other
    /// 100 GiB.  Tensors outside the prefix are not indexed and
    /// [`Self::require`] will not find them.
    pub fn open_prefixed(dir: &Path, prefix: &str) -> Result<Self, String> {
        Self::open_impl(
            dir,
            Some(prefix),
            StorePolicy::qwen4_default(),
            StoreOptions::default(),
            true,
        )
    }

    /// Open only tensors matching `prefix` with an explicit [`StorePolicy`].
    pub fn open_prefixed_with_policy(
        dir: &Path,
        prefix: &str,
        policy: StorePolicy,
        opts: StoreOptions,
    ) -> Result<Self, String> {
        Self::open_impl(dir, Some(prefix), policy, opts, true)
    }

    fn open_shard(path: &Path) -> Result<Shard, String> {
        let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mmap = unsafe { MmapOptions::new().map(&file) }
            .map_err(|e| format!("{}: {e}", path.display()))?;
        let header = ShardHeader::parse(&mmap).map_err(|e| format!("{}: {e}", path.display()))?;
        // A second descriptor for the same file: `posix_fadvise` works on
        // an fd, and the one `mmap` borrowed is owned by `Mmap`.
        let fd = std::fs::File::open(path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .into_raw_fd();
        let dfd = {
            use std::os::unix::ffi::OsStrExt;
            let c = std::ffi::CString::new(path.as_os_str().as_bytes()).unwrap();
            unsafe { libc::open(c.as_ptr(), libc::O_RDONLY | libc::O_DIRECT) }
        };
        Ok(Shard {
            path: path.to_path_buf(),
            mmap,
            header,
            fd,
            dfd,
        })
    }

    fn index_shard(
        shard_idx: usize,
        shard: &Shard,
        name_prefix: &str,
        filter_prefix: Option<&str>,
        infos: &mut Vec<TensorInfo>,
        index: &mut HashMap<String, usize>,
    ) -> Result<(), String> {
        let mut names: Vec<&String> = shard.header.tensors.keys().collect();
        names.sort();
        for raw_name in names {
            let full_name = if name_prefix.is_empty() || raw_name.starts_with(name_prefix) {
                raw_name.clone()
            } else {
                format!("{name_prefix}{raw_name}")
            };
            if let Some(p) = filter_prefix {
                if !full_name.starts_with(p) {
                    continue;
                }
            }
            if index.contains_key(&full_name) {
                return Err(format!(
                    "duplicate tensor {full_name} in {}",
                    shard.path.display()
                ));
            }
            let m = &shard.header.tensors[raw_name];
            let id = infos.len();
            let offset = shard.header.data_start + m.start;
            let nbytes = m.end - m.start;
            infos.push(TensorInfo {
                id,
                name: full_name.clone(),
                shard: shard_idx,
                offset,
                nbytes,
                shape: m.shape.clone(),
                dtype: m.dtype,
                pieces: vec![Piece {
                    shard: shard_idx,
                    offset,
                    nbytes,
                }],
            });
            index.insert(full_name, id);
        }
        Ok(())
    }

    fn discover_companions(
        infos: &[TensorInfo],
        index: &HashMap<String, usize>,
        policy: &StorePolicy,
    ) -> (Vec<[Option<usize>; 3]>, Vec<bool>) {
        let mut companions = vec![[None; 3]; infos.len()];
        let mut is_companion = vec![false; infos.len()];
        for i in infos {
            if policy.is_host_stream(&i.name) || is_companion_name(&i.name) {
                continue;
            }
            let scale = index
                .get(&format!("{}_scale", i.name))
                .or_else(|| index.get(&format!("{}_scale_inv", i.name)))
                .copied();
            let amax = index.get(&format!("{}_amax", i.name)).copied();
            let denom = index
                .get(&format!("{}_outer_scale_denominator", i.name))
                .copied();
            let entry = [scale, amax, denom];
            for cid in entry.into_iter().flatten() {
                is_companion[cid] = true;
            }
            companions[i.id] = entry;
        }
        (companions, is_companion)
    }

    fn open_impl(
        dir: &Path,
        prefix: Option<&str>,
        policy: StorePolicy,
        opts: StoreOptions,
        import_holder: bool,
    ) -> Result<Self, String> {
        let files = Self::discover(dir, prefix, &policy.extra_files)?;
        let mut shards = Vec::with_capacity(files.len() + policy.extra_files.len());
        let mut infos = Vec::new();
        let mut index = HashMap::new();

        for path in &files {
            let shard = Self::open_shard(path)?;
            let si = shards.len();
            Self::index_shard(si, &shard, "", prefix, &mut infos, &mut index)?;
            shards.push(shard);
        }

        for (filename, name_prefix) in &policy.extra_files {
            if let Some(p) = prefix {
                if !prefixes_overlap(name_prefix, p) {
                    continue;
                }
            }
            let path = dir.join(filename);
            if !path.exists() {
                continue;
            }
            let shard = Self::open_shard(&path)?;
            let si = shards.len();
            Self::index_shard(si, &shard, name_prefix, prefix, &mut infos, &mut index)?;
            shards.push(shard);
        }

        if let Some(p) = prefix {
            if infos.is_empty() {
                return Err(format!(
                    "no tensor in {} matches prefix {:?}",
                    dir.display(),
                    p
                ));
            }
        }

        let applied = policy
            .layout_adapter()
            .apply(&mut infos, &mut index, policy.nemochonk.as_ref())
            .map_err(|e| format!("{}: {e}", dir.display()))?;
        let (nemo_inventory, conversions) = (applied.nemo_inventory, applied.conversions);

        let (companions, is_companion) = Self::discover_companions(&infos, &index, &policy);
        let resident = (0..infos.len()).map(|_| OnceLock::new()).collect();
        register_exit_stop();
        let promoting = (0..infos.len())
            .map(|_| std::sync::Mutex::new(()))
            .collect();
        let ngram = if policy.host_stream_prefixes.is_empty() {
            None
        } else {
            NgramTable::discover(&infos, &index, &shards)?
        };

        let store = Self {
            nemo_inventory,
            conversions,
            dir: dir.to_path_buf(),
            shards,
            infos,
            index,
            ngram,
            policy,
            companions,
            is_companion,
            resident,
            sliced: OnceLock::new(),
            sliced_init: std::sync::Mutex::new(()),
            urgent: std::sync::Mutex::new(std::collections::VecDeque::new()),
            all_resident: AtomicBool::new(false),
            expert_gate: AtomicBool::new(true),
            urgent_waiters: AtomicUsize::new(0),
            promoting,
            stream: OnceLock::new(),
            stream_init: std::sync::Mutex::new(()),
            warmed_bytes: AtomicU64::new(0),
            warmed_tensors: AtomicU64::new(0),
            promote_ns: AtomicU64::new(0),
            promote_malloc_ns: AtomicU64::new(0),
            promote_copy_ns: AtomicU64::new(0),
            promote_drop_ns: AtomicU64::new(0),
            promote_fault: AtomicU8::new(0),
            promote_fault_left: AtomicU32::new(0),
            warm_gate: Arc::new(AtomicBool::new(false)),
            warm_running: AtomicUsize::new(0),
            stop: AtomicBool::new(false),
            warm_budget: AtomicU64::new(u64::MAX),
            warm_halted: AtomicBool::new(false),
            imported: None,
            include_mtp: opts.include_mtp,
            prefetch_running: Arc::default(),
            prefetch_dropped: AtomicU64::new(0),
        };
        if store.ngram.is_some() {
            ngram_table::mark_ngram_random(&store.infos, &store.shards);
        }
        let mut store = store;
        store.validate_nemochonk_tensors()?;
        if import_holder && holder_enabled() {
            match store.import_holder() {
                Ok(true) => {}
                Ok(false) => {}
                Err(e) => eprintln!("[store] weight holder not used: {e}"),
            }
        }
        Ok(store)
    }

    pub fn nemo_inventory(&self) -> Option<&NemoInventory> {
        self.nemo_inventory.as_ref()
    }

    /// Refuse a NemoChonk router bias the router kernel cannot represent: a
    /// non-finite fp32 value.  The scan reads the whole router-bias tables
    /// (56 KiB on the published checkpoint).  The expert E8M0 scale-code
    /// check (255 is NaN) is deliberately not done here: those tables are
    /// 2.62 GiB, so scanning them at load would slow boot measurably.
    fn validate_nemochonk_tensors(&self) -> Result<(), String> {
        if self.nemo_inventory.is_none() {
            return Ok(());
        }
        for info in &self.infos {
            if !info.name.ends_with(".router_biases") {
                continue;
            }
            for p in &info.pieces {
                let bytes = self.shards[p.shard]
                    .mmap
                    .get(p.offset..p.offset + p.nbytes)
                    .ok_or_else(|| format!("{}: source range exceeds shard", info.name))?;
                if bytes.len() % 4 != 0 {
                    return Err(format!("{}: router bias bytes are not fp32", info.name));
                }
                for c in bytes.as_chunks::<4>().0 {
                    if !f32::from_le_bytes(*c).is_finite() {
                        return Err(format!("{}: non-finite router bias", info.name));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn policy(&self) -> &StorePolicy {
        &self.policy
    }

    /// Companion tensor ids (`[scale, amax, denom]`) registered for `id`.
    pub fn companions(&self, id: usize) -> [Option<usize>; 3] {
        self.companions[id]
    }

    /// Whether `id` is a quantization companion tensor (`_scale`, `_amax`,
    /// `_outer_scale_denominator`, or `_scale_inv`).
    pub fn is_companion(&self, id: usize) -> bool {
        self.is_companion[id]
    }

    /// Build a [`WeightMatrix`] handle from a named tensor and its registered companions.
    pub fn weight_matrix(&self, name: &str) -> Result<WeightMatrix, String> {
        let info = self.require(name)?;
        let format = match info.dtype {
            Dtype::BF16 => QuantFormat::Bf16,
            Dtype::F32 => QuantFormat::F32,
            Dtype::F8E4M3 => {
                if let Some(scale) = self.tensor(&format!("{name}_scale_inv")).map(|t| t.id) {
                    QuantFormat::Fp8Block128 { scale }
                } else if let Some(scale) = self.tensor(&format!("{name}_scale")).map(|t| t.id) {
                    QuantFormat::Mxfp8 { scale }
                } else {
                    return Err(format!("{name}: F8E4M3 tensor missing _scale or _scale_inv"));
                }
            }
            Dtype::U8 if self.nemo_inventory.is_some() && info.is_expert() => {
                let [Some(scale), None, None] = self.companions[info.id] else {
                    return Err(format!("{name}: MXFP4 tensor missing weight_scale"));
                };
                QuantFormat::Mxfp4 { scale }
            }
            Dtype::U8 => {
                let [Some(scale), Some(amax), Some(denom)] = self.companions[info.id] else {
                    return Err(format!(
                        "{name}: U8 NVFP4 tensor missing companion (_scale/_amax/_outer_scale_denominator)"
                    ));
                };
                QuantFormat::Nvfp4 { scale, amax, denom }
            }
            d => return Err(format!("{name}: unsupported weight dtype {d:?}")),
        };
        Ok(WeightMatrix::new(info.id, format))
    }

    /// Promote a [`WeightMatrix`] and all of its companion tensors to device memory.
    pub fn ensure_weight_matrix(&self, wm: WeightMatrix) -> Result<(), String> {
        self.device_ptr(wm.data_id())?;
        for c in wm.companion_ids().into_iter().flatten() {
            self.device_ptr(c)?;
        }
        Ok(())
    }

    fn stream(&self) -> Result<&Stream, String> {
        if let Some(s) = self.stream.get() {
            return Ok(s);
        }
        let _g = self.stream_init.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = self.stream.get() {
            return Ok(s);
        }
        let s = Stream::new().map_err(|e| format!("cuda stream: {e}"))?;
        let _ = self.stream.set(s);
        Ok(self.stream.get().expect("just set"))
    }

    fn sliced(&self) -> Result<&Vec<Option<Sliced>>, String> {
        if let Some(v) = self.sliced.get() {
            return Ok(v);
        }
        let _g = self.sliced_init.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(v) = self.sliced.get() {
            return Ok(v);
        }
        let mut v = Vec::with_capacity(self.infos.len());
        if self.is_imported() {
            v.resize_with(self.infos.len(), || None);
        } else {
            // The CUDA context must exist before address space can be reserved.
            let _ = self.stream()?;
            let gran = VmmRange::granularity();
            let do_slice = sliced_promotion();
            for i in &self.infos {
                v.push(match slice_eligibility(i, self.is_companion[i.id], &self.policy, do_slice, gran) {
                    Some((per, slice_bytes)) => {
                        // the driver rounds a reservation to whole granules: an
                        // eligible tensor's bytes already are, and the row is checked against the
                        // range that comes back
                        debug_assert!(gran > 0 && i.nbytes.is_multiple_of(gran));
                        let table = slice_reserve_specs(i.id, i.nbytes);
                        let mut cur = table.cursor().map_err(|e| e.to_string())?;
                        let range = cur.alloc_reserve("slice", Some(i.id)).map_err(|e| match e {
                            BufAllocError::Cuda { row, code } => {
                                format!("reserve {}: cuda error {code} ({} bytes)", i.name, row.spec.bytes)
                            }
                            other => other.to_string(),
                        })?;
                        cur.finish().map_err(|e| e.to_string())?;
                        let nslices = i.shape.first().copied().unwrap_or(0) / per;
                        Some(Sliced {
                            range,
                            slice_bytes,
                            per,
                            state: (0..nslices).map(|_| AtomicU8::new(0)).collect(),
                            nres: AtomicUsize::new(0),
                            error: std::sync::Mutex::new(None),
                        })
                    }
                    None => None,
                });
            }
            self.expert_gate.store(!do_slice, Ordering::Release);
        }
        let _ = self.sliced.set(v);
        Ok(self.sliced.get().expect("just set"))
    }

    fn promote_companions(&self, id: usize) -> Result<(), String> {
        for c in self.companions[id].into_iter().flatten() {
            self.device_ptr(c)?;
        }
        Ok(())
    }

    // ------------------------------------------------------------ holder

    /// Where the holder for this model directory publishes its manifest.
    pub fn holder_manifest_path(dir: &Path) -> PathBuf {
        let canon = std::fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
        // FNV-1a of the canonical path: one holder per model directory
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in canon.to_string_lossy().as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        PathBuf::from(format!("/dev/shm/tenyak-hold-{h:016x}"))
    }

    /// Whether the weights came from a holder.
    pub fn is_imported(&self) -> bool {
        self.imported.is_some()
    }

    /// Map a running weight holder's arena and make every tensor resident from
    /// it.  `Ok(false)` when there is no live holder for this directory.
    ///
    /// The holder (`tenyak-hold`) copies every weight but the n-gram table
    /// into one device allocation and shares it through CUDA IPC, so an engine
    /// start costs the CUDA context and one `cudaIpcOpenMemHandle` instead of
    /// 67.7 GiB of disk reads: that is the warm boot.  The weights are
    /// read-only to every engine, so any number of them can share one arena.
    fn import_holder(&mut self) -> Result<bool, String> {
        let _scope = tenyak_cuda::memledger::scope("model weights");
        let path = Self::holder_manifest_path(&self.dir);
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Ok(false);
        };
        let mut lines = text.lines();
        if lines.next() != Some("tenyak-hold v2") {
            return Err(format!("{}: not a v2 manifest", path.display()));
        }
        let mut pid = 0i32;
        let mut handle = [0u8; 64];
        let mut bytes = 0usize;
        let mut table: HashMap<&str, (usize, usize)> = HashMap::new();
        for l in lines {
            let f: Vec<&str> = l.split(' ').collect();
            match f.as_slice() {
                ["pid", v] => pid = v.parse().map_err(|_| "bad pid")?,
                ["bytes", v] => bytes = v.parse().map_err(|_| "bad bytes")?,
                ["handle", v] => {
                    if v.len() != 128 {
                        return Err("bad handle".into());
                    }
                    for i in 0..64 {
                        handle[i] = u8::from_str_radix(&v[2 * i..2 * i + 2], 16)
                            .map_err(|_| "bad handle")?;
                    }
                }
                ["t", name, off, n] => {
                    let off: usize = off.parse().map_err(|_| "bad offset")?;
                    let n: usize = n.parse().map_err(|_| "bad size")?;
                    table.insert(name, (off, n));
                }
                _ => {}
            }
        }
        // a manifest outliving its holder (killed with -9) is stale
        if pid <= 0 || unsafe { libc::kill(pid, 0) } != 0 {
            return Ok(false);
        }
        let place = holder_placement(&self.infos, &self.policy, &table, bytes)?;
        // every row and every offset is validated before the mapping is opened
        // and before any tensor is marked resident: a failure half-way would
        // otherwise leave borrowed views of a closed arena behind
        let views: Vec<(usize, usize, usize)> =
            place.iter().map(|&(id, off)| (id, off, self.infos[id].nbytes)).collect();
        let planned = holder_import_plan(bytes, &views)?;
        let arena = tenyak_cuda::IpcImport::open(&handle)
            .map_err(|e| format!("cudaIpcOpenMemHandle: cuda error {e}"))?;
        tenyak_cuda::memledger::record_external(bytes);
        let base = arena.as_ptr() as *mut u8;
        for (id, off, n) in planned {
            let view = unsafe { DeviceBuf::borrowed(base.add(off) as *mut c_void, n) };
            let _ = self.resident[id].set(view);
            self.warmed_bytes.fetch_add(n as u64, Ordering::Relaxed);
            self.warmed_tensors.fetch_add(1, Ordering::Relaxed);
        }
        let _ = self
            .sliced
            .set((0..self.infos.len()).map(|_| None).collect());
        self.all_resident.store(true, Ordering::Release);
        self.expert_gate.store(true, Ordering::Release);
        self.imported = Some(arena);
        Ok(true)
    }

    /// The holder's side: copy every weight but the n-gram table into one
    /// device allocation (on `threads` reader threads), and publish its IPC
    /// handle and layout at [`ModelStore::holder_manifest_path`].  The caller
    /// keeps the returned arena alive for as long as engines may use it.
    pub fn export_holder(&self, threads: usize) -> Result<(DeviceBuf, PathBuf), String> {
        let _scope = tenyak_cuda::memledger::scope("model weights");
        // Tensors of 2 MiB and more start on a 2 MiB boundary, the GPU's large
        // page: packed at 4 KiB, every 4 MiB expert slice straddled three
        // pages instead of two, and the TLB misses of the scattered expert
        // reads made a decode step 8% slower (34.8 vs 32.0 ms).  The big
        // tensors go first; the small ones are packed after them.
        const BIG: usize = 2 << 20;
        const SMALL_ALIGN: usize = 4096;
        // Every warmable tensor, head included: the holder is shared and the
        // *client's* environment decides whether it reads the MTP head, so
        // filtering here would make a holder started for DFlash2
        // unusable by a client that reads the MTP head (the import hard-errors on a
        // missing tensor).  Holding 1.60 GiB more is the cheap side of that.
        let mut ids: Vec<usize> = self
            .infos
            .iter()
            .filter(|i| !self.policy.is_host_stream(&i.name))
            .map(|i| i.id)
            .collect();
        ids.sort_by_key(|&id| self.infos[id].nbytes < BIG);
        let mut offs = vec![0usize; self.infos.len()];
        let mut total = 0usize;
        for &id in &ids {
            let n = self.infos[id].nbytes;
            let a = if n >= BIG { BIG } else { SMALL_ALIGN };
            total = total.div_ceil(a) * a;
            offs[id] = total;
            total += n;
        }
        total = total.div_ceil(BIG) * BIG;
        let table = holder_export_specs(total.max(BIG));
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let arena = cur.alloc_device("holder_arena", None).map_err(|e| match e {
            BufAllocError::Cuda { row, code } => {
                format!("arena cudaMalloc: {code} ({} bytes)", row.spec.bytes)
            }
            other => other.to_string(),
        })?;
        cur.finish().map_err(|e| e.to_string())?;
        let base = arena.as_ptr() as usize;
        let next = AtomicUsize::new(0);
        let err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        std::thread::scope(|sc| {
            for _ in 0..threads.max(1) {
                sc.spawn(|| loop {
                    let k = next.fetch_add(1, Ordering::AcqRel);
                    if k >= ids.len() || err.lock().unwrap().is_some() {
                        break;
                    }
                    let id = ids[k];
                    let n = self.infos[id].nbytes;
                    let dst = (base + offs[id]) as *mut c_void;
                    if let Err(e) = self.staged_copy_range(id, 0, n, dst) {
                        *err.lock().unwrap() = Some(e);
                        break;
                    }
                    self.drop_source_range(id, 0, n);
                    self.warmed_bytes.fetch_add(n as u64, Ordering::Relaxed);
                });
            }
        });
        if let Some(e) = err.into_inner().unwrap() {
            return Err(e);
        }
        let handle = arena.ipc_handle().map_err(|e| format!("cudaIpcGetMemHandle: {e}"))?;
        let mut m = String::from("tenyak-hold v2\n");
        m += &format!("model {}\n", self.dir.display());
        m += &format!("pid {}\n", std::process::id());
        m += &format!("bytes {total}\n");
        m += "handle ";
        for b in handle {
            m += &format!("{b:02x}");
        }
        m += "\n";
        for &id in &ids {
            m += &format!("t {} {} {}\n", self.infos[id].name, offs[id], self.infos[id].nbytes);
        }
        let path = Self::holder_manifest_path(&self.dir);
        let tmp = path.with_extension("tmp");
        std::fs::write(&tmp, m).map_err(|e| format!("{}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, &path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok((arena, path))
    }

    fn discover(
        dir: &Path,
        prefix: Option<&str>,
        extra_files: &[(String, String)],
    ) -> Result<Vec<PathBuf>, String> {
        let has_matching_extra = |p: Option<&str>| {
            extra_files.iter().any(|(filename, name_prefix)| {
                p.is_none_or(|pref| prefixes_overlap(name_prefix, pref))
                    && dir.join(filename).exists()
            })
        };
        let stem = if crate::config::params_without_config(dir) {
            "consolidated"
        } else {
            "model"
        };
        let idx = dir.join(format!("{stem}.safetensors.index.json"));
        if idx.exists() {
            let s = std::fs::read_to_string(&idx).map_err(|e| format!("{}: {e}", idx.display()))?;
            let v: serde_json::Value =
                serde_json::from_str(&s).map_err(|e| format!("{}: {e}", idx.display()))?;
            let wm = v
                .get("weight_map")
                .and_then(|w| w.as_object())
                .ok_or_else(|| "index has no weight_map".to_string())?;
            let mut set: Vec<String> = wm
                .iter()
                .filter(|(name, _)| prefix.is_none_or(|p| name.starts_with(p)))
                .map(|(_, f)| f)
                .filter_map(|f| f.as_str().map(|s| s.to_string()))
                .collect();
            set.sort();
            set.dedup();
            let mut out = Vec::with_capacity(set.len());
            for f in set {
                let p = dir.join(&f);
                if !p.exists() {
                    return Err(format!("missing shard {}", p.display()));
                }
                out.push(p);
            }
            if out.is_empty() && !has_matching_extra(prefix) {
                return Err(format!(
                    "no shard in {} holds a tensor with prefix {:?}",
                    dir.display(),
                    prefix.unwrap_or("")
                ));
            }
            return Ok(out);
        }
        let single = dir.join(format!("{stem}.safetensors"));
        if single.exists() {
            return Ok(vec![single]);
        }
        if has_matching_extra(prefix) {
            return Ok(Vec::new());
        }
        Err(format!(
            "no {stem}.safetensors[.index.json] in {}",
            dir.display()
        ))
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&id| &self.infos[id])
    }

    pub fn require(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensor(name)
            .ok_or_else(|| format!("tensor not found: {name}"))
    }

    /// Raw bytes as they sit in the page cache.  Panics for a tensor fused
    /// from several pieces; [`ModelStore::host_copy`] handles both.
    pub fn host_bytes(&self, id: usize) -> &[u8] {
        let i = &self.infos[id];
        assert!(
            i.is_contiguous(),
            "{} is fused from {} pieces and has no contiguous host bytes",
            i.name,
            i.pieces.len()
        );
        &self.shards[i.shard].mmap[i.offset..i.offset + i.nbytes]
    }

    /// The tensor's bytes, concatenated from its pieces.
    pub fn host_copy(&self, id: usize) -> Vec<u8> {
        let i = &self.infos[id];
        assert!(!self.conversions.contains_key(&id), "{} requires conversion during promotion", i.name);
        let mut v = Vec::with_capacity(i.nbytes);
        for p in &i.pieces {
            v.extend_from_slice(&self.shards[p.shard].mmap[p.offset..p.offset + p.nbytes]);
        }
        v
    }

    pub fn is_resident(&self, id: usize) -> bool {
        match self.sliced.get().and_then(|v| v[id].as_ref()) {
            Some(sl) => sl.nres.load(Ordering::Acquire) == sl.state.len(),
            None => self.resident[id].get().is_some(),
        }
    }

    /// Whether `info` is promoted into device memory by the warmer and counted
    /// toward [`ModelStore::all_resident`].
    pub fn should_warm(&self, info: &TensorInfo) -> bool {
        !self.policy.is_host_stream(&info.name)
            && !self.policy.is_lazy(&info.name)
            && (self.include_mtp || !is_mtp_name(&info.name))
    }

    /// Whether every weight the engine will actually read is fully resident
    /// (so a forward pass will not have to stop for a promotion).
    pub fn all_resident(&self) -> bool {
        if self.all_resident.load(Ordering::Acquire) {
            return true;
        }
        let all = self
            .infos
            .iter()
            .filter(|i| self.should_warm(i))
            .all(|i| self.is_resident(i.id));
        if all {
            self.all_resident.store(true, Ordering::Release);
        }
        all
    }

    /// Whether tensor `id` is promoted one expert at a time.
    pub fn is_sliced(&self, id: usize) -> bool {
        self.sliced().map(|v| v[id].is_some()).unwrap_or(false)
    }

    /// Device address of tensor `id` without promoting it: for a sliced tensor
    /// the reserved range, whose experts may not be resident yet (see
    /// [`ModelStore::ensure_slices`]); anything else is promoted as by
    /// [`ModelStore::device_ptr`].
    pub fn base_ptr(&self, id: usize) -> Result<*mut c_void, String> {
        match &self.sliced()?[id] {
            Some(sl) => Ok(sl.range.as_ptr()),
            None => self.device_ptr(id),
        }
    }

    /// Make experts `which` of sliced tensor `id` resident, promoting the
    /// absent ones (with the promoter threads' help) and waiting for any that
    /// another thread is already promoting, along with any companion tensors.
    pub fn ensure_slices(&self, id: usize, which: &[usize]) -> Result<(), String> {
        let Some(sl) = &self.sliced()?[id] else {
            self.device_ptr(id)?;
            return Ok(());
        };
        if sl.per == 1 {
            self.ensure_units(id, which)?;
        } else {
            let mut units: Vec<usize> = which.iter().map(|&e| e / sl.per).collect();
            units.dedup();
            units.sort_unstable();
            units.dedup();
            self.ensure_units(id, &units)?;
        }
        self.promote_companions(id)?;
        Ok(())
    }

    /// [`ModelStore::ensure_slices`] in slice indices.
    fn ensure_units(&self, id: usize, which: &[usize]) -> Result<(), String> {
        let Some(sl) = &self.sliced()?[id] else {
            self.device_ptr(id)?;
            return Ok(());
        };
        if sl.nres.load(Ordering::Acquire) == sl.state.len() {
            return Ok(());
        }
        // Fail fast on any terminally failed slice BEFORE bumping
        // `urgent_waiters`, claiming other slices, or draining `urgent`.
        for &e in which {
            if sl.state[e].load(Ordering::Acquire) == 3 {
                return Err(self.slice_error(sl, id));
            }
        }
        let t0 = std::time::Instant::now();
        struct Waiting<'a>(&'a AtomicUsize);
        impl Drop for Waiting<'_> {
            fn drop(&mut self) {
                self.0.fetch_sub(1, Ordering::AcqRel);
            }
        }
        self.urgent_waiters.fetch_add(1, Ordering::AcqRel);
        let _waiting = Waiting(&self.urgent_waiters);
        let mut claimed = Vec::new();
        for &e in which {
            if sl.state[e]
                .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                claimed.push(e);
            }
        }
        if !claimed.is_empty() {
            let mut q = self.urgent.lock().unwrap_or_else(|e| e.into_inner());
            q.extend(claimed.iter().map(|&e| (id, e)));
        }
        // work the queue (ours and anyone else's) until it is empty, then wait
        // for slices other threads still have in flight.  Slices this call
        // claimed and pushed are deliberately left at state 1 on an early
        // return: resetting them to 0 would race a thread that already popped
        // them, and the next `ensure_units` or warmer drains `self.urgent`.
        while let Some((qid, e)) = self.pop_urgent() {
            self.promote_slice(qid, e)?;
        }
        for &e in which {
            loop {
                match sl.state[e].load(Ordering::Acquire) {
                    2 => break,
                    3 => return Err(self.slice_error(sl, id)),
                    _ => {
                        if let Some((qid, qe)) = self.pop_urgent() {
                            self.promote_slice(qid, qe)?;
                        } else {
                            std::thread::sleep(std::time::Duration::from_micros(20));
                        }
                    }
                }
            }
        }
        self.promote_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if slice_log_enabled() {
            eprintln!(
                "[slices] {} want {} claimed {} in {:.1} ms",
                self.infos[id].name,
                which.len(),
                claimed.len(),
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(())
    }

    fn pop_urgent(&self) -> Option<(usize, usize)> {
        self.urgent
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pop_front()
    }

    /// Verification only: inject a failure into sliced expert promotion
    /// ([`PromoteFault`]).  `MapNth(0)` and `CopyNth(0)` never fire and are
    /// mapped to `None`.
    #[doc(hidden)]
    pub fn set_promote_fault_for_test(&self, f: PromoteFault) {
        let (tag, left) = match f {
            PromoteFault::None => (0u8, 0u32),
            PromoteFault::MapNth(n) if n >= 1 => (1, n),
            PromoteFault::MapAlways => (2, 0),
            PromoteFault::CopyNth(n) if n >= 1 => (3, n),
            PromoteFault::CopyAlways => (4, 0),
            PromoteFault::CopyAfterQueue => (5, 0),
            // `Nth(0)` would fire on the first call: treat it as unset
            PromoteFault::MapNth(_) | PromoteFault::CopyNth(_) => (0, 0),
        };
        // Store `left` first with Release, then `tag` with Release: the fire
        // check's Acquire load on `tag` synchronises with both stores.
        self.promote_fault_left.store(left, Ordering::Release);
        self.promote_fault.store(tag, Ordering::Release);
    }

    /// Verification only (`storecheck --slice-fault`): bytes of a sliced
    /// tensor's range currently backed by physical memory.
    #[doc(hidden)]
    pub fn sliced_mapped_bytes(&self, id: usize) -> usize {
        self.sliced
            .get()
            .and_then(|v| v[id].as_ref())
            .map_or(0, |sl| sl.range.mapped_bytes())
    }

    /// Does the armed [`PromoteFault`] fire at this site?  `map` selects the
    /// `VmmRange::map` site; `!map` selects `staged_copy_range`.
    fn promote_fault_fires(&self, map: bool) -> bool {
        // Fast path: unset costs one Relaxed load and a predicted not-taken branch.
        if self.promote_fault.load(Ordering::Relaxed) == 0 {
            return false;
        }
        let (nth, always) = if map { (1u8, 2u8) } else { (3u8, 4u8) };
        let tag = self.promote_fault.load(Ordering::Acquire);
        if tag == always {
            return true;
        }
        if tag != nth {
            return false;
        }
        if self.promote_fault_left.load(Ordering::Acquire) == 0 {
            return false;
        }
        // `checked_sub` cannot wrap on underflow; `Ok(1)` is the n-th call.
        match self
            .promote_fault_left
            .try_update(Ordering::AcqRel, Ordering::Acquire, |v| v.checked_sub(1))
        {
            Ok(1) => {
                self.promote_fault.store(0, Ordering::Release);
                true
            }
            _ => false,
        }
    }

    /// Does the armed [`PromoteFault::CopyAfterQueue`] fire here?  This site
    /// lives *inside* `staged_copy_range`, after the real `memcpy_async` has
    /// been queued on a staging stream and before its trailing sync.
    fn promote_fault_fires_after_queue(&self) -> bool {
        self.promote_fault.load(Ordering::Acquire) == 5
    }

    /// Back expert `e` of sliced tensor `id` with device memory and copy it in.
    /// The caller has moved the slice's state from 0 to 1.
    fn promote_slice(&self, id: usize, e: usize) -> Result<(), String> {
        self.promote_run(id, e, e + 1)
    }

    /// Publish a terminal failure for slices `e0..e1` of `sl`.  Stores the
    /// first error message before publishing state `3` (`Ordering::Release`)
    /// so every waiter that Acquire-loads `3` observes the error.  Returns
    /// the formatted message verbatim (one tensor-name prefix, never two).
    ///
    /// The tensor is named exactly once: `detail` is prefixed with
    /// `"{op} {name} experts {e0}..{e1}: "` only when it does not already
    /// mention `name`.  A real `staged_copy_range` error is already
    /// `"H2D {name}: ..."` or `"read {name}: ..."`, so prefixing it again
    /// would print the name twice; an injected fault (`"injected map
    /// failure"`, ...) names nothing and is prefixed as before.
    fn fail_slices(&self, sl: &Sliced, op: &str, name: &str, e0: usize, e1: usize, detail: &str) -> String {
        let msg = if detail.contains(name) {
            format!("{op} experts {e0}..{e1}: {detail}")
        } else {
            format!("{op} {name} experts {e0}..{e1}: {detail}")
        };
        {
            let mut err = sl.error.lock().unwrap_or_else(|e| e.into_inner());
            if err.is_none() {
                *err = Some(msg.clone());
            }
        }
        for e in e0..e1 {
            sl.state[e].store(3, Ordering::Release);
        }
        msg
    }

    /// Return the stored terminal error message for `sl` verbatim (without
    /// re-prefixing the tensor name).
    fn slice_error(&self, sl: &Sliced, id: usize) -> String {
        sl.error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
            .unwrap_or_else(|| format!("{}: promotion failed", self.infos[id].name))
    }

    /// [`ModelStore::promote_slice`] for experts `e0..e1` at once: one mapping
    /// and one staged copy.  The VMM calls cost ~110 us per mapping and
    /// serialise across threads, so the background order maps runs; a forward
    /// pass's scattered experts go one at a time.
    fn promote_run(&self, id: usize, e0: usize, e1: usize) -> Result<(), String> {
        let _scope = tenyak_cuda::memledger::scope("model weights");
        let sl = self
            .sliced
            .get()
            .and_then(|v| v[id].as_ref())
            .expect("sliced tensor");
        let info = &self.infos[id];
        let off = e0 * sl.slice_bytes;
        let len = (e1 - e0) * sl.slice_bytes;
        let t0 = std::time::Instant::now();
        let table = slice_map_specs(e0, len);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let map_bytes = cur.next_map("slice_map", Some(e0)).map_err(|e| e.to_string())?;
        cur.finish().map_err(|e| e.to_string())?;
        let mapped: Result<(), String> = if self.promote_fault_fires(true) {
            Err("injected map failure".to_string())
        } else {
            sl.range.map(off, map_bytes).map_err(|rc| format!("cuda error {rc}"))
        };
        if let Err(msg) = mapped {
            // Nothing was mapped: no unmap, but the slices are terminally failed.
            return Err(self.fail_slices(sl, "map", &info.name, e0, e1, &msg));
        }
        let t_malloc = t0.elapsed();
        let t1 = std::time::Instant::now();
        let dst = unsafe { (sl.range.as_ptr() as *mut u8).add(off) } as *mut c_void;
        let copied = if self.promote_fault_fires(false) {
            Err("injected copy failure".to_string())
        } else {
            self.staged_copy_range(id, off, len, dst)
        };
        if let Err(e) = copied {
            // `staged_copy_range` synced both staging streams before returning
            // Err, so no DMA can still be writing to `[off, off + len)`.
            let msg = match sl.range.unmap(off, len) {
                Ok(()) => e,
                Err(rc) => format!("{e}; and unmapping the range failed: cuda error {rc}"),
            };
            return Err(self.fail_slices(sl, "copy", &info.name, e0, e1, &msg));
        }
        let t_copy = t1.elapsed();
        let t2 = std::time::Instant::now();
        self.drop_source_range(id, off, len);
        let t_drop = t2.elapsed();
        self.warmed_bytes.fetch_add(len as u64, Ordering::Relaxed);
        self.promote_malloc_ns
            .fetch_add(t_malloc.as_nanos() as u64, Ordering::Relaxed);
        self.promote_copy_ns
            .fetch_add(t_copy.as_nanos() as u64, Ordering::Relaxed);
        self.promote_drop_ns
            .fetch_add(t_drop.as_nanos() as u64, Ordering::Relaxed);
        for e in e0..e1 {
            sl.state[e].store(2, Ordering::Release);
        }
        let n = e1 - e0;
        if sl.nres.fetch_add(n, Ordering::AcqRel) + n == sl.state.len() {
            self.warmed_tensors.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    /// Let the background promoters start on expert weights.  Until this is
    /// called they promote dense tensors and then only serve forward passes'
    /// requests, so the first prompt's routed experts do not queue behind
    /// 60 GiB of experts it does not use.  The engine calls it once its first
    /// forward pass has returned.
    pub fn release_expert_warmer(&self) {
        self.expert_gate.store(true, Ordering::Release);
    }

    pub fn resident_bytes(&self) -> u64 {
        self.warmed_bytes.load(Ordering::Relaxed)
    }

    /// Device pointer for a tensor, copying it (and any registered companion
    /// tensors) into device memory on first use.
    pub fn device_ptr(&self, id: usize) -> Result<*mut c_void, String> {
        if let Some(sl) = &self.sliced()?[id] {
            if sl.nres.load(Ordering::Acquire) != sl.state.len() {
                let all: Vec<usize> = (0..sl.state.len()).collect();
                self.ensure_units(id, &all)?;
            }
            self.promote_companions(id)?;
            return Ok(sl.range.as_ptr());
        }
        if let Some(b) = self.resident[id].get() {
            self.promote_companions(id)?;
            return Ok(b.as_ptr());
        }
        {
            let _busy = self.promoting[id].lock().unwrap_or_else(|e| e.into_inner());
            if self.resident[id].get().is_none() {
                let buf = self.copy_to_device(id)?;
                // If another thread won the race, `set` returns our buffer and drops it.
                let _ = self.resident[id].set(buf);
            }
        }
        self.promote_companions(id)?;
        Ok(self.resident[id].get().expect("just set").as_ptr())
    }

    fn copy_to_device(&self, id: usize) -> Result<DeviceBuf, String> {
        let _scope = tenyak_cuda::memledger::scope("model weights");
        let t0 = std::time::Instant::now();
        let info = &self.infos[id];
        let table = tensor_promotion_specs(id, info.nbytes);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let buf = cur.alloc_device("tensor", Some(id)).map_err(|e| match e {
            BufAllocError::Cuda { row, code } => {
                format!("cudaMalloc: {code} ({} bytes)", row.spec.bytes)
            }
            other => other.to_string(),
        })?;
        cur.finish().map_err(|e| e.to_string())?;
        let t_malloc = t0.elapsed();
        let t1 = std::time::Instant::now();
        self.staged_copy_range(id, 0, info.nbytes, buf.as_ptr())?;
        let t_copy = t1.elapsed();
        let t2 = std::time::Instant::now();
        // The device copy is now authoritative; let the kernel reclaim the
        // page-cache pages so we do not pay for the weights twice.
        self.drop_source_range(id, 0, info.nbytes);
        let t_drop = t2.elapsed();
        self.warmed_bytes
            .fetch_add(info.nbytes as u64, Ordering::Relaxed);
        self.warmed_tensors.fetch_add(1, Ordering::Relaxed);
        self.promote_ns
            .fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.promote_malloc_ns
            .fetch_add(t_malloc.as_nanos() as u64, Ordering::Relaxed);
        self.promote_copy_ns
            .fetch_add(t_copy.as_nanos() as u64, Ordering::Relaxed);
        self.promote_drop_ns
            .fetch_add(t_drop.as_nanos() as u64, Ordering::Relaxed);
        Ok(buf)
    }

    /// The pieces of tensor `id` that bytes `off0..off0 + nbytes` cover, in
    /// order.  One segment for a contiguous tensor.
    fn segments(&self, id: usize, off0: usize, nbytes: usize) -> Vec<Seg> {
        let info = &self.infos[id];
        let mut out = Vec::new();
        let (lo, hi) = (off0, off0 + nbytes);
        let mut at = 0usize; // tensor offset of the current piece
        for p in &info.pieces {
            let (a, b) = (at.max(lo), (at + p.nbytes).min(hi));
            if a < b {
                out.push(Seg {
                    shard: p.shard,
                    file_off: p.offset + (a - at),
                    len: b - a,
                    rel: a - lo,
                    whole: a == at && b == at + p.nbytes,
                });
            }
            at += p.nbytes;
            if at >= hi {
                break;
            }
        }
        out
    }

    /// Fraction of a file range's pages in the page cache (`mincore` on the
    /// mapping).
    fn cached_fraction(&self, shard: usize, file_off: usize, nbytes: usize) -> f64 {
        let ps = page_size();
        let base = self.shards[shard].mmap.as_ptr() as usize;
        let start = (base + file_off) & !(ps - 1);
        let end = (base + file_off + nbytes + ps - 1) & !(ps - 1);
        let npages = (end - start) / ps;
        let mut v = vec![0u8; npages];
        let rc = unsafe { libc::mincore(start as *mut c_void, end - start, v.as_mut_ptr()) };
        if rc != 0 {
            return 0.0;
        }
        let cached = v.iter().filter(|b| **b & 1 != 0).count();
        cached as f64 / npages.max(1) as f64
    }

    /// Copy tensor `id` from its shard into `dst` through this thread's pinned
    /// staging buffers.
    ///
    /// The old path was one synchronous `cudaMemcpy` out of the mmap.  On a
    /// cold cache that faults every page in from disk *inside* the driver call,
    /// and with 12 promoter threads the faults serialised the other threads'
    /// `cudaMalloc`s behind it: 170 s of aggregate `cudaMalloc` time for 67.7
    /// GiB that the allocator otherwise hands out at ~27 GB/s (2.5 s).  Here the
    /// disk read is a plain `pread` with no CUDA call in flight, and the copy is
    /// an async DMA from pinned memory.
    ///
    /// A fused tensor (several pieces) is copied piece by piece; pieces under
    /// [`PACK_MAX`] (FP8 block scales are 256 B each) are packed into one
    /// staging buffer with buffered reads and moved in one DMA, instead of one
    /// read-widened `O_DIRECT` read and one DMA per piece.
    fn staged_copy_range(
        &self,
        id: usize,
        off0: usize,
        nbytes: usize,
        dst: *mut c_void,
    ) -> Result<(), String> {
        let _scope = tenyak_cuda::memledger::scope("store thread staging");
        let info = &self.infos[id];
        let conversion = self.conversions.get(&id).copied();
        let is_post_dma_repack = matches!(
            conversion,
            Some(Conversion::W2KMajorWeight { .. } | Conversion::W2KMajorScale { .. })
        );
        let segs = if conversion.is_none() || is_post_dma_repack {
            self.segments(id, off0, nbytes)
        } else {
            Vec::new()
        };
        STAGE.with(|cell| -> Result<(), String> {
            let mut st = cell.borrow_mut();
            if st.is_none() {
                let table = thread_staging_specs();
                let mut cur = table.cursor().map_err(|e| e.to_string())?;
                let mk = |cur: &mut BufCursor<'_>, i: usize| {
                    cur.alloc_pinned("stage", Some(i)).map_err(|e| match e {
                        BufAllocError::Cuda { row, code } => {
                            format!("staging buffer: {code} ({} bytes)", row.spec.bytes)
                        }
                        other => other.to_string(),
                    })
                };
                let b0 = mk(&mut cur, 0)?;
                let b1 = mk(&mut cur, 1)?;
                cur.finish().map_err(|e| e.to_string())?;
                let ms = || Stream::new_nonblocking().map_err(|e| format!("staging stream: {e}"));
                *st = Some(Stage {
                    buf: [b0, b1],
                    streams: [ms()?, ms()?],
                    repack_buf: None,
                });
            }
            let stage = st.as_mut().unwrap();
            let r = (|| -> Result<(), String> {
                if let Some(conversion) = conversion.filter(|_| !is_post_dma_repack) {
                    debug_assert_eq!((off0, nbytes), (0, info.nbytes));
                    self.stage_nemo_conversion(stage, info, conversion, dst)?;
                }
                let mut k = 0usize;
                // small pieces being packed: (buffer, bytes filled, rel of the first)
                let mut pack: Option<(usize, usize, usize)> = None;
                let flush = |pack: &mut Option<(usize, usize, usize)>| -> Result<(), String> {
                    if let Some((b, fill, rel)) = pack.take() {
                        let d = unsafe { (dst as *mut u8).add(rel) } as *mut c_void;
                        memcpy_async(
                            d,
                            stage.buf[b].host_ptr() as *const c_void,
                            fill,
                            MEMCPY_HOST_TO_DEVICE,
                            &stage.streams[b],
                        )
                        .map_err(|e| format!("H2D {}: {e}", info.name))?;
                    }
                    Ok(())
                };
                for seg in &segs {
                    if info.is_contiguous() || seg.len >= PACK_MAX {
                        flush(&mut pack)?;
                        self.stage_segment(stage, &mut k, seg, dst, &info.name)?;
                        continue;
                    }
                    if matches!(pack, Some((_, fill, _)) if fill + seg.len > STAGE_BYTES) {
                        flush(&mut pack)?;
                    }
                    if pack.is_none() {
                        let b = k & 1;
                        k += 1;
                        stage.streams[b]
                            .sync()
                            .map_err(|e| format!("staging sync: {e}"))?;
                        pack = Some((b, 0, seg.rel));
                    }
                    let (b, fill, _) = pack.as_mut().unwrap();
                    let host = unsafe { (stage.buf[*b].host_ptr() as *mut u8).add(*fill) };
                    pread_exact(self.shards[seg.shard].fd, host, seg.len, seg.file_off, &info.name)?;
                    *fill += seg.len;
                }
                flush(&mut pack)?;
                // Verification only (`PromoteFault::CopyAfterQueue`): fail with
                // the real H2D DMAs queued on the staging streams and before
                // the trailing sync below, so the sync-on-error loop under
                // `r.is_err()` -- the one that makes the caller's
                // `VmmRange::unmap` safe -- actually runs.
                if self.promote_fault_fires_after_queue() {
                    return Err("injected failure after queueing the copy".to_string());
                }
                for s in &stage.streams {
                    s.sync().map_err(|e| format!("staging sync: {e}"))?;
                }
                if let Some(conv) = conversion.filter(|_| is_post_dma_repack) {
                    self.repack_w2_kmajor_gpu(stage, conv, dst, nbytes, &info.name)?;
                }
                Ok(())
            })();
            if r.is_err() {
                // A failed copy must leave no DMA in flight: the caller may
                // unmap the destination range.  A sync failure is logged, never
                // returned, so the original copy error survives.
                for s in &stage.streams {
                    if let Err(e) = s.sync() {
                        eprintln!(
                            "[tenyak] staging sync after a failed copy of {}: {e}",
                            info.name
                        );
                    }
                }
            }
            r
        })
    }

    fn stage_nemo_conversion(
        &self,
        stage: &Stage,
        info: &TensorInfo,
        conversion: Conversion,
        dst: *mut c_void,
    ) -> Result<(), String> {
        let read = |p: Piece| self.shards[p.shard].mmap.get(p.offset..p.offset + p.nbytes)
            .ok_or_else(|| format!("{}: source range exceeds shard", info.name));
        let raw = read(info.pieces[0])?;
        for (chunk, off) in (0..info.nbytes).step_by(STAGE_BYTES).enumerate() {
            let len = STAGE_BYTES.min(info.nbytes - off);
            let b = chunk % 2;
            let stream = &stage.streams[b];
            stream.sync().map_err(|e| format!("staging sync: {e}"))?;
            let host = stage.buf[b].host_ptr() as *mut u8;
            let output = unsafe { std::slice::from_raw_parts_mut(host, len) };
            let result = match conversion {
                Conversion::Exponent => raw[off * 4..(off + len) * 4].as_chunks::<4>().0.iter()
                    .zip(output).try_for_each(|(scale, byte)| {
                        *byte = crate::nemochonk::layout::exponent(*scale)?;
                        Ok(())
                    }),
                Conversion::Fp8 { scale } => crate::nemochonk::layout::quantize(
                    &raw[off * 2..(off + len) * 2],
                    &read(scale)?[off / 8..(off + len) / 8],
                    output,
                ),
                Conversion::W2KMajorWeight { .. } | Conversion::W2KMajorScale { .. } => {
                    unreachable!("W2 K-major repack runs post-DMA on GPU")
                }
            };
            result.map_err(|e| format!("{}: {e}", info.name))?;
            let target = unsafe { dst.cast::<u8>().add(off).cast() };
            memcpy_async(target, host.cast(), len, MEMCPY_HOST_TO_DEVICE, stream)
                .map_err(|e| format!("H2D {}: {e}", info.name))?;
        }
        Ok(())
    }

    fn repack_w2_kmajor_gpu(
        &self,
        stage: &mut Stage,
        conv: Conversion,
        dst: *mut c_void,
        nbytes: usize,
        name: &str,
    ) -> Result<(), String> {
        let (n, k, is_weight) = match conv {
            Conversion::W2KMajorWeight { n, k } => (n, k, true),
            Conversion::W2KMajorScale { n, k } => (n, k, false),
            _ => return Ok(()),
        };
        let expert_bytes = if is_weight { n * (k / 2) } else { n * (k / 32) };
        if expert_bytes == 0 || !nbytes.is_multiple_of(expert_bytes) {
            return Err(format!(
                "{name}: repack byte count {nbytes} not divisible by expert_bytes {expert_bytes}"
            ));
        }
        let experts = nbytes / expert_bytes;
        if experts == 0 {
            return Ok(());
        }
        let chunk_e = experts.min(if is_weight { 8 } else { 64 });
        let need = chunk_e * expert_bytes;
        let need_alloc = stage.repack_buf.as_ref().is_none_or(|b| b.bytes() < need);
        if need_alloc {
            stage.repack_buf = None;
            stage.repack_buf = Some(
                DeviceBuf::new(need).map_err(|e| format!("{name}: repack scratch alloc: {e}"))?,
            );
        }
        let tmp = stage.repack_buf.as_ref().unwrap();
        let stream = &stage.streams[0];
        for e0 in (0..experts).step_by(chunk_e) {
            let cnt = (experts - e0).min(chunk_e);
            let bytes = cnt * expert_bytes;
            let ptr = unsafe { (dst as *mut u8).add(e0 * expert_bytes) as *mut c_void };
            let rc = if is_weight {
                tenyak_cuda::nemochonk::repack_w2_q(stream, ptr, tmp.as_ptr(), cnt, n, k)
            } else {
                tenyak_cuda::nemochonk::repack_w2_s(stream, ptr, tmp.as_ptr(), cnt, n, k)
            };
            rc.map_err(|e| format!("{name}: repack kernel: {e}"))?;
            memcpy_async(
                ptr,
                tmp.as_ptr(),
                bytes,
                tenyak_cuda::MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )
            .map_err(|e| format!("{name}: repack D2D: {e}"))?;
        }
        stream
            .sync()
            .map_err(|e| format!("{name}: repack sync: {e}"))?;
        Ok(())
    }

    /// One segment through the two staging buffers, `STAGE_BYTES` at a time:
    /// `O_DIRECT` unless its pages are mostly cached already (a warm boot) or
    /// the shard has no `O_DIRECT` descriptor.
    fn stage_segment(
        &self,
        stage: &Stage,
        k: &mut usize,
        seg: &Seg,
        dst: *mut c_void,
        name: &str,
    ) -> Result<(), String> {
        let shard = &self.shards[seg.shard];
        let cached = self.cached_fraction(seg.shard, seg.file_off, seg.len);
        let direct = shard.dfd >= 0 && cached < 0.5;
        let fd = if direct { shard.dfd } else { shard.fd };
        let mut off = 0usize;
        while off < seg.len {
            let len = STAGE_BYTES.min(seg.len - off);
            let b = *k & 1;
            // the DMA that last used this buffer must be done before refilling it
            stage.streams[b]
                .sync()
                .map_err(|e| format!("staging sync: {e}"))?;
            let host = stage.buf[b].host_ptr() as *mut u8;
            // the file range to read: exact when buffered, widened to whole
            // blocks when direct (the DMA then starts `head` bytes in)
            let want0 = seg.file_off + off;
            let (rd0, head, rdlen) = if direct {
                let a = want0 & !(DIRECT_ALIGN - 1);
                let e = (want0 + len + DIRECT_ALIGN - 1) & !(DIRECT_ALIGN - 1);
                (a, want0 - a, e - a)
            } else {
                (want0, 0, len)
            };
            let mut got = 0usize;
            while got < head + len {
                let r = unsafe {
                    libc::pread(
                        fd,
                        host.add(got) as *mut c_void,
                        rdlen - got,
                        (rd0 + got) as libc::off_t,
                    )
                };
                if r <= 0 {
                    return Err(format!(
                        "read {name}: {}",
                        if r == 0 {
                            "unexpected EOF".to_string()
                        } else {
                            std::io::Error::last_os_error().to_string()
                        }
                    ));
                }
                got += r as usize;
            }
            let d = unsafe { (dst as *mut u8).add(seg.rel + off) } as *mut c_void;
            let src = unsafe { host.add(head) } as *const c_void;
            memcpy_async(d, src, len, MEMCPY_HOST_TO_DEVICE, &stage.streams[b])
                .map_err(|e| format!("H2D {name}: {e}"))?;
            off += len;
            *k += 1;
        }
        Ok(())
    }

    /// Nanoseconds spent blocked in first-touch promotion so far.
    pub fn promote_ns(&self) -> u64 {
        self.promote_ns.load(Ordering::Relaxed)
    }

    /// The promotion split: `cudaMalloc`, the host-to-device copy (which is
    /// where a cold page-cache read actually happens), and the `MADV_DONTNEED`
    /// that releases the source pages.  A cold boot is almost entirely one of
    /// these three, and which one decides the fix.
    pub fn promote_breakdown(&self) -> (f64, f64, f64, u64) {
        (
            self.promote_malloc_ns.load(Ordering::Relaxed) as f64 / 1e9,
            self.promote_copy_ns.load(Ordering::Relaxed) as f64 / 1e9,
            self.promote_drop_ns.load(Ordering::Relaxed) as f64 / 1e9,
            self.warmed_tensors.load(Ordering::Relaxed),
        )
    }

    /// Release the source pages of a tensor that is now resident on the device.
    ///
    /// This must use `posix_fadvise`, not `madvise`.  On a *shared file*
    /// mapping `MADV_DONTNEED` only drops the page-table entries; the pages stay
    /// in the page cache.  Measured on this box with no engine running, 38.1 of
    /// 61.5 GiB of expert weights were still cached after a load that had
    /// `madvise`d every tensor away -- so during a cold load every later
    /// `cudaMalloc` has to reclaim pages that same load just read.  That is the
    /// most likely explanation for the ~3.6 GiB/s apparent commit rate, the
    /// ~203 s of aggregate `cudaMalloc` time, and the 19.9-41.2 s spread in cold
    /// boot.  `POSIX_FADV_DONTNEED` evicts clean pages from the page cache.
    ///
    /// On unified memory this matters twice over: a device copy plus its
    /// page-cache source double-counts against 121.6 GiB.
    ///
    /// For part of a tensor (one expert) only the pages wholly inside the range
    /// are dropped; a boundary page shared with a neighbouring expert stays.
    fn drop_source_range(&self, id: usize, off0: usize, nbytes: usize) {
        let ps = page_size();
        let segs = if let Some(
            conv @ (Conversion::Fp8 { .. } | Conversion::Exponent),
        ) = self.conversions.get(&id)
        {
            assert_eq!((off0, nbytes), (0, self.infos[id].nbytes));
            let mut pieces = self.infos[id].pieces.clone();
            if let Conversion::Fp8 { scale } = conv {
                pieces.push(*scale);
            }
            pieces.into_iter().map(|p| Seg {
                shard: p.shard, file_off: p.offset, len: p.nbytes, rel: 0, whole: true,
            }).collect()
        } else {
            self.segments(id, off0, nbytes)
        };
        for seg in segs {
            let shard = &self.shards[seg.shard];
            let (a, b) = (seg.file_off, seg.file_off + seg.len);
            let (start, end) = if seg.whole {
                (a & !(ps - 1), (b + ps - 1) & !(ps - 1))
            } else {
                ((a + ps - 1) & !(ps - 1), b & !(ps - 1))
            };
            if end <= start {
                continue;
            }
            unsafe {
                libc::posix_fadvise(
                    shard.fd,
                    start as libc::off_t,
                    (end - start) as libc::off_t,
                    libc::POSIX_FADV_DONTNEED,
                );
                // Also drop the mapping's page-table entries, which is what
                // MADV_DONTNEED is for; it is cheap and keeps the mapping honest.
                let base = shard.mmap.as_ptr() as usize;
                libc::madvise(
                    (base + start) as *mut c_void,
                    end - start,
                    libc::MADV_DONTNEED,
                );
            }
        }
    }

    /// Ids in the order the warmer should promote them: dense weights first
    /// (they are needed by every token), then experts, file-sequentially within
    /// each class. The n-gram table is excluded — it is never copied.
    ///
    /// The MTP head's weights are excluded too when the DFlash2 drafter is in
    /// use: nothing reads them (every scheduler path gates on
    /// `!dflash.is_some()`), so promoting them costs 1.60 GiB of resident
    /// memory for nothing.
    pub fn warm_order(&self) -> Vec<usize> {
        let mut ids: Vec<usize> = self
            .infos
            .iter()
            .filter(|i| self.should_warm(i))
            .map(|i| i.id)
            .collect();
        // Companion scales/amax/denom are named like experts but are small and
        // needed by every expert call, so they go with the dense weights.
        ids.sort_by_key(|&id| {
            let i = &self.infos[id];
            (
                (self.policy.is_sliceable(&i.name)
                    && !self.is_companion[id]
                    && i.nbytes >= 64 << 20) as u8,
                i.shard,
                i.offset,
            )
        });
        ids
    }

    /// The tensor index, for tools that need a tensor's shard and offset.
    pub fn infos(&self) -> &[TensorInfo] {
        &self.infos
    }

    /// The shards, each of which already holds an `O_DIRECT` descriptor in
    /// `dfd` (-1 when opening one failed).
    pub fn shards(&self) -> &[Shard] {
        &self.shards
    }

    /// Bytes the warmer will promote. Kept in step with [`ModelStore::warm_order`].
    pub fn warmable_bytes(&self) -> u64 {
        self.infos
            .iter()
            .filter(|i| self.should_warm(i))
            .map(|i| i.nbytes as u64)
            .sum()
    }

    pub fn ngram_bytes(&self) -> u64 {
        self.infos
            .iter()
            .filter(|i| self.policy.is_host_stream(&i.name))
            .map(|i| i.nbytes as u64)
            .sum()
    }

    fn warm_bytes_needed(&self, id: usize) -> usize {
        let mut total = if self.is_resident(id) {
            0
        } else {
            self.infos[id].nbytes
        };
        for c in self.companions[id].into_iter().flatten() {
            if !self.is_resident(c) {
                total += self.infos[c].nbytes;
            }
        }
        total
    }

    /// Cap the bytes the background warmer may make resident.
    ///
    /// The engine sets this to the device total minus the state pool, the
    /// workspace and a safety margin.  The warmer stops when it would exceed
    /// it; promotion on demand from the forward pass is unaffected, so a
    /// request that genuinely needs more than the budget still gets a real
    /// `cudaMalloc` error rather than a silently wrong answer.
    pub fn set_warm_budget(&self, bytes: u64) {
        self.warm_budget.store(bytes, Ordering::Relaxed);
    }

    /// Bytes the warmers will still promote before they finish or reach
    /// the warm budget: device memory a later allocation must leave room for
    /// on a cold boot (issue #55).
    pub fn pending_warm_bytes(&self) -> u64 {
        let budget = self.warm_budget.load(Ordering::Relaxed);
        self.warmable_bytes()
            .min(budget)
            .saturating_sub(self.warmed_bytes.load(Ordering::Relaxed))
    }

    /// Whether the warmer may promote `nbytes` more.
    fn warm_fits(&self, nbytes: usize) -> bool {
        let budget = self.warm_budget.load(Ordering::Relaxed);
        if budget == u64::MAX {
            return true;
        }
        if self.warmed_bytes.load(Ordering::Relaxed) + nbytes as u64 <= budget {
            return true;
        }
        if !self.warm_halted.swap(true, Ordering::AcqRel) {
            eprintln!(
                "[warmer] stopping: {} GiB resident of a {} GiB budget; \
                 promotion on demand still works",
                self.warmed_bytes.load(Ordering::Relaxed) as f64 / 1024.0 / 1024.0 / 1024.0,
                budget as f64 / 1024.0 / 1024.0 / 1024.0
            );
        }
        false
    }

    /// Open the gate the background warmer waits on.  Called once the first
    /// forward has returned, so a short prompt's first token is not queued
    /// behind 1338 of the warmer's allocations.
    pub fn release_warmer(&self) {
        self.warm_gate.store(true, Ordering::Release);
    }

    /// Process exit, or the owner asked the promoters to stop.
    pub(crate) fn stopping(&self) -> bool {
        WARM_STOP.load(Ordering::Acquire) || self.stop.load(Ordering::Acquire)
    }

    /// Stop every background promoter and wait for them to leave.  Promoters
    /// hold a reference to the store, so without this an owner that drops
    /// its engine mid-warm-up keeps the whole store (and its device memory)
    /// alive while the next one loads: servecheck on the real model built a
    /// second engine that way and ran out of memory.
    pub fn stop_warmers(&self) {
        self.stop.store(true, Ordering::Release);
        while self.warm_running.load(Ordering::Acquire) > 0
            || self.prefetch_running.load(Ordering::Acquire) > 0
        {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Whether a background promoter may still issue CUDA calls.
    pub fn warming(&self) -> bool {
        self.warm_running.load(Ordering::Acquire) > 0
    }

    /// Whether the warm budget stopped the warmer before every weight was resident.  The
    /// promoters that stay to serve urgent requests keep `warming()` true, so a caller that waits
    /// for residency must read this too: nothing will make the remaining weights resident.
    pub fn warm_halted(&self) -> bool {
        self.warm_halted.load(Ordering::Acquire)
    }

    fn wait_for_warm_gate(&self) {
        while !self.warm_gate.load(Ordering::Acquire) && !self.stopping() {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    /// Promote tensors in the background. Returns a handle; the thread exits
    /// when everything warmable is resident.
    pub fn spawn_warmer(self: &Arc<Self>) -> std::thread::JoinHandle<()> {
        if self.is_imported() {
            return std::thread::spawn(|| {});
        }
        let store = Arc::clone(self);
        self.warm_running.fetch_add(1, Ordering::AcqRel);
        WARM_THREADS.fetch_add(1, Ordering::AcqRel);
        std::thread::spawn(move || {
            let _exit = ExitGuard;
            let store = store;
            let _running = WarmGuard(Some(Arc::clone(&store)));
            store.wait_for_warm_gate();
            for id in store.warm_order() {
                if store.stopping() {
                    return;
                }
                if store.is_resident(id) {
                    continue;
                }
                if !store.warm_fits(store.warm_bytes_needed(id)) {
                    return;
                }
                if let Err(e) = store.device_ptr(id) {
                    eprintln!("[warmer] tensor {} failed: {e}", store.infos[id].name);
                }
            }
        })
    }

    /// Promote tensors in the background on `threads` threads.  `_prefetch` has no
    /// effect: staged promotion issues its own reads, so touching pages ahead of
    /// it would only read everything twice.
    ///
    /// Dense weights come first (see [`ModelStore::warm_order`]) so a short
    /// prompt's first token does not wait behind 60 GiB of experts it will not
    /// touch.
    pub fn spawn_warmer_with_prefetch(
        self: &Arc<Self>,
        threads: usize,
        _prefetch: usize,
    ) -> std::thread::JoinHandle<()> {
        if self.is_imported() {
            return std::thread::spawn(|| {});
        }
        let order = self.warm_order();
        let threads = threads.max(1);

        // Promoters.  A promotion reads its shard on the calling thread into
        // pinned staging (`O_DIRECT`, or buffered `pread` for a mostly cached
        // segment or a shard without it) and moves it with asynchronous DMAs, so
        // several promoters are what reads the disk at its parallel rate.
        let mut handles = Vec::new();
        let sliced_ok = self.nemo_inventory.is_none() && self.sliced().is_ok() && sliced_promotion();
        if sliced_ok {
            let sliced = self.sliced().expect("just initialized");
            // One shared work list: whole dense tensors, then sliced tensors
            // one expert at a time (in file order, so layer by layer).  A
            // worker takes the next item off a shared cursor, and before each
            // one serves whatever a forward pass is waiting for.
            const RUN: usize = 4; // experts per background mapping
            let mut items: Vec<(usize, usize)> = Vec::new(); // (id, first expert or usize::MAX)
            for &id in &order {
                match &sliced[id] {
                    Some(sl) => items.extend((0..sl.state.len()).step_by(RUN).map(|e| (id, e))),
                    None => items.push((id, usize::MAX)),
                }
            }
            let items = Arc::new(items);
            let cursor = Arc::new(AtomicUsize::new(0));
            // A few threads never take background experts: a decode step
            // during the warm-up asks for ~16 slices per layer, and with every
            // thread inside a background read it waited for one to finish.
            let urgent_only = if threads >= 8 { 4 } else { 0 };
            for k in 0..threads {
                let store = Arc::clone(self);
                let items = Arc::clone(&items);
                let cursor = Arc::clone(&cursor);
                self.warm_running.fetch_add(1, Ordering::AcqRel);
                WARM_THREADS.fetch_add(1, Ordering::AcqRel);
                handles.push(std::thread::spawn(move || {
                    let _exit = ExitGuard;
                    let store = store;
                    let _running = WarmGuard(Some(Arc::clone(&store)));
                    store.wait_for_warm_gate();
                    loop {
                        if store.stopping() {
                            return;
                        }
                        while let Some((id, e)) = store.pop_urgent() {
                            if let Err(err) = store.promote_slice(id, e) {
                                eprintln!(
                                    "[warmer] {} expert {e} failed: {err}",
                                    store.infos[id].name
                                );
                            }
                        }
                        // a forward pass is waiting: no new background read
                        if store.urgent_waiters.load(Ordering::Acquire) > 0 {
                            std::thread::sleep(std::time::Duration::from_micros(50));
                            continue;
                        }
                        // experts wait for the gate; urgent requests keep being served
                        let next = cursor.load(Ordering::Relaxed);
                        if let Some(&(_, e)) = items.get(next) {
                            if e != usize::MAX
                                && (k < urgent_only || !store.expert_gate.load(Ordering::Acquire))
                            {
                                std::thread::sleep(std::time::Duration::from_micros(50));
                                continue;
                            }
                        } else if k < urgent_only {
                            // background order done: stay while anything is
                            // still being promoted, then exit
                            if store.all_resident() {
                                return;
                            }
                            std::thread::sleep(std::time::Duration::from_micros(50));
                            continue;
                        }
                        let i = cursor.fetch_add(1, Ordering::Relaxed);
                        let Some(&(id, e)) = items.get(i) else { return };
                        if e == usize::MAX {
                            if store.is_resident(id) {
                                continue;
                            }
                            if !store.warm_fits(store.warm_bytes_needed(id)) {
                                return;
                            }
                            if let Err(err) = store.device_ptr(id) {
                                eprintln!("[warmer] tensor {} failed: {err}", store.infos[id].name);
                            }
                        } else {
                            let sl = store
                                .sliced
                                .get()
                                .and_then(|v| v[id].as_ref())
                                .expect("sliced");
                            let end = (e + RUN).min(sl.state.len());
                            if !store.warm_fits((end - e) * sl.slice_bytes) {
                                return;
                            }
                            // claim what is still absent and promote each
                            // contiguous claimed stretch with one mapping
                            let mut x = e;
                            while x < end {
                                if sl.state[x]
                                    .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                                    .is_err()
                                {
                                    x += 1;
                                    continue;
                                }
                                let mut y = x + 1;
                                while y < end
                                    && sl.state[y]
                                        .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                                        .is_ok()
                                {
                                    y += 1;
                                }
                                if let Err(err) = store.promote_run(id, x, y) {
                                    eprintln!(
                                        "[warmer] {} experts {x}..{y} failed: {err}",
                                        store.infos[id].name
                                    );
                                }
                                x = y;
                            }
                        }
                    }
                }));
            }
            return handles.swap_remove(0);
        }
        for k in 0..threads {
            let store = Arc::clone(self);
            let order = order.clone();
            self.warm_running.fetch_add(1, Ordering::AcqRel);
            WARM_THREADS.fetch_add(1, Ordering::AcqRel);
            handles.push(std::thread::spawn(move || {
                let _exit = ExitGuard;
                let store = store;
                let _running = WarmGuard(Some(Arc::clone(&store)));
                store.wait_for_warm_gate();
                for (i, &id) in order.iter().enumerate() {
                    if store.stopping() {
                        return;
                    }
                    if i % threads != k {
                        continue;
                    }
                    if store.is_resident(id) {
                        continue;
                    }
                    if !store.warm_fits(store.warm_bytes_needed(id)) {
                        return;
                    }
                    if let Err(e) = store.device_ptr(id) {
                        eprintln!("[warmer] tensor {} failed: {e}", store.infos[id].name);
                    }
                }
            }));
        }

        // The returned handle joins the first promoter only; the rest are
        // detached.  Every thread exits once `warm_order` is exhausted.
        handles.swap_remove(0)
    }

    /// Queue readahead for every warmable tensor, across `threads` threads, in
    /// [`ModelStore::warm_order`] order (dense weights first).
    ///
    /// **Prefer [`ModelStore::spawn_warmer_with_prefetch`].**  This fills the
    /// whole page cache with weights, which on a single-memory-pool box makes a
    /// cold load *slower*: the promoter's `cudaMalloc` has to evict each
    /// prefaulted page again.  Measured on a 64k cold start, an unbounded
    /// 16-thread prefault took 108.9 s to the first chunk against 82.6 s with no
    /// prefault at all.
    /// Kept because it is the right tool when the destination is not device
    /// memory, and as the control for that measurement.
    pub fn spawn_prefaulter(self: &Arc<Self>, threads: usize) -> Vec<std::thread::JoinHandle<()>> {
        if self.is_imported() {
            return Vec::new();
        }
        let order = self.warm_order();
        let threads = threads.max(1).min(order.len().max(1));
        let per = order.len().div_ceil(threads);
        (0..threads)
            .filter_map(|i| {
                let chunk: Vec<usize> = order[i * per..((i + 1) * per).min(order.len())].to_vec();
                if chunk.is_empty() {
                    return None;
                }
                let store = Arc::clone(self);
                Some(std::thread::spawn(move || {
                    for id in chunk {
                        if !store.is_resident(id) {
                            store.prefault(id);
                        }
                    }
                }))
            })
            .collect()
    }

    /// Copy one n-gram row into `dst`.  `dst` must be `row_bytes` long.
    pub fn gather_ngram_row(&self, row: usize, dst: &mut [u8]) -> Result<(), String> {
        ngram_table::gather_row(self, row, dst)
    }

    /// Gather many n-gram rows into `dst`, which must be `rows.len() *
    /// row_bytes` long.
    pub fn gather_ngram_rows(&self, rows: &[u32], dst: &mut [u8]) -> Result<(), String> {
        ngram_table::gather_rows(self, rows, dst)
    }

    /// Fault a tensor's pages into the page cache so a later copy to device
    /// memory reads from RAM instead of the disk.
    pub fn prefault(&self, id: usize) {
        let ps = page_size();
        for p in &self.infos[id].pieces {
            let bytes = &self.shards[p.shard].mmap[p.offset..p.offset + p.nbytes];
            let base = bytes.as_ptr();
            let mut off = 0usize;
            while off < bytes.len() {
                // SAFETY: `off < bytes.len()`, and reading the mapping is sound --
                // it is a read-only file mapping that outlives `self`.
                unsafe {
                    std::ptr::read_volatile(base.add(off));
                }
                off += ps;
            }
        }
    }

    /// Queue readahead for the pages holding `rows`.
    pub fn prefault_ngram_rows(&self, rows: &[u32]) {
        ngram_table::advise_rows(self, rows)
    }

    /// `prefault_ngram_rows` on a thread of its own, so the caller does not
    /// wait for the requests to be issued.  Never blocks: with two hints
    /// still running, this one is dropped and counted.  The thread owns a
    /// reference to the store, and `stop_warmers` waits for it.
    pub fn prefault_ngram_rows_async(self: &Arc<Self>, rows: Vec<u32>) {
        if rows.is_empty() || self.ngram.is_none() || self.stopping() {
            return;
        }
        let running = Arc::clone(&self.prefetch_running);
        if running.fetch_add(1, Ordering::AcqRel) >= 2 {
            running.fetch_sub(1, Ordering::AcqRel);
            self.prefetch_dropped.fetch_add(1, Ordering::Relaxed);
            return;
        }
        // `stop_warmers` may have run between the check above and the count
        if self.stopping() {
            running.fetch_sub(1, Ordering::AcqRel);
            return;
        }
        let store = Arc::clone(self);
        let guard_count = Arc::clone(&running);
        let spawned = std::thread::Builder::new()
            .name("tenyak-ngram".into())
            .spawn(move || {
                // declared first, so dropped last: the store reference goes
                // before the count `stop_warmers` waits on, even on a panic
                let _guard = PrefetchGuard(guard_count);
                let store = store;
                ngram_table::advise_rows(&store, &rows);
            });
        if spawned.is_err() {
            // the closure, and with it the guard, never ran
            running.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// Readahead hints `prefault_ngram_rows_async` has dropped.
    pub fn ngram_prefetch_dropped(&self) -> u64 {
        self.prefetch_dropped.load(Ordering::Relaxed)
    }

    pub fn total_bytes(&self) -> u64 {
        self.infos.iter().map(|i| i.nbytes as u64).sum()
    }

    pub fn total_params(&self) -> u64 {
        self.infos.iter().map(|i| i.elems() as u64).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "tenyak-model-store-{tag}-{}-{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) {
        let mut offset = 0usize;
        let mut header_map = serde_json::Map::new();
        let mut data = Vec::new();
        for &(name, dtype, shape, bytes) in tensors {
            let start = offset;
            let end = offset + bytes.len();
            offset = end;
            data.extend_from_slice(bytes);
            header_map.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, end],
                }),
            );
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
        let mut file = Vec::with_capacity(8 + header_bytes.len() + data.len());
        file.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file.extend_from_slice(&header_bytes);
        file.extend_from_slice(&data);
        std::fs::write(path, file).unwrap();
    }

    fn repo_root() -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    #[test]
    fn open_with_policy_tiny_inkling2_indexes_main_mtp_and_companions() {
        let dir = repo_root().join("tools/oracle/tiny-inkling2");
        let cfg = ModelConfig::from_dir(&dir).expect("config");

        let policy_with_mtp = StorePolicy::from_config(&cfg, true);
        let store = ModelStore::open_with_policy(
            &dir,
            policy_with_mtp,
            StoreOptions { include_mtp: true },
        )
        .expect("open tiny-inkling2");

        // 222 main tensors (6 layers: 6 sources fused into 2 each) + 39 mtp.*
        assert_eq!(store.infos.len(), 222 + 39);
        assert!(store.ngram.is_none());
        let qrg = store
            .require("model.llm.layers.0.attn.qrg_sink_w")
            .expect("fused qrg_sink_w");
        assert_eq!(qrg.dtype, Dtype::BF16);
        assert_eq!(qrg.shape, vec![580, 256]);
        let kv = store.require("model.llm.layers.0.attn.kv_w").expect("fused kv_w");
        assert_eq!(kv.dtype, Dtype::BF16);
        assert_eq!(kv.shape, vec![256, 256]);
        assert!(store.tensor("model.llm.layers.0.attn.wq_du.weight").is_none());

        // Verify external mtp.safetensors tensors under "mtp." prefix
        let fuse = store.require("mtp.fuse_weight").expect("mtp.fuse_weight");
        assert_eq!(fuse.dtype, Dtype::BF16);
        assert_eq!(fuse.shape, vec![3, 4]);
        let q = store
            .require("mtp.layers.0.self_attn.q_proj.weight")
            .expect("mtp q_proj");
        assert_eq!(q.dtype, Dtype::BF16);
        assert_eq!(q.shape, vec![256, 256]);
        let mw1 = store
            .require("mtp.markov_head.markov_w1.weight")
            .expect("mtp markov_w1");
        assert_eq!(mw1.dtype, Dtype::BF16);
        assert_eq!(mw1.shape, vec![384, 32]);

        // Verify NVFP4 companion registration on layer 0
        let w13_nvfp4 = store
            .require("model.llm.layers.0.mlp.experts.w13_weight")
            .expect("l0 w13");
        assert_eq!(w13_nvfp4.dtype, Dtype::U8);
        assert_eq!(w13_nvfp4.shape, vec![8, 256, 128]);
        let s0 = store
            .require("model.llm.layers.0.mlp.experts.w13_weight_scale")
            .unwrap();
        let a0 = store
            .require("model.llm.layers.0.mlp.experts.w13_weight_amax")
            .unwrap();
        let d0 = store
            .require("model.llm.layers.0.mlp.experts.w13_weight_outer_scale_denominator")
            .unwrap();
        assert_eq!(
            store.companions(w13_nvfp4.id),
            [Some(s0.id), Some(a0.id), Some(d0.id)]
        );
        assert!(store.is_companion(s0.id));
        assert!(store.is_companion(a0.id));
        assert!(store.is_companion(d0.id));
        let wm_nvfp4 = store
            .weight_matrix("model.llm.layers.0.mlp.experts.w13_weight")
            .unwrap();
        assert_eq!(
            wm_nvfp4.format,
            QuantFormat::Nvfp4 {
                scale: s0.id,
                amax: a0.id,
                denom: d0.id
            }
        );

        // Verify MXFP8 companion registration on layer 4
        let w2_mxfp8 = store
            .require("model.llm.layers.4.mlp.experts.w2_weight")
            .expect("l4 w2");
        assert_eq!(w2_mxfp8.dtype, Dtype::F8E4M3);
        assert_eq!(w2_mxfp8.shape, vec![8, 256, 128]);
        let s4 = store
            .require("model.llm.layers.4.mlp.experts.w2_weight_scale")
            .unwrap();
        assert_eq!(s4.dtype, Dtype::U8);
        assert_eq!(s4.shape, vec![8, 256, 4]);
        assert_eq!(store.companions(w2_mxfp8.id), [Some(s4.id), None, None]);
        assert!(store.is_companion(s4.id));
        let wm_mxfp8 = store
            .weight_matrix("model.llm.layers.4.mlp.experts.w2_weight")
            .unwrap();
        assert_eq!(wm_mxfp8.format, QuantFormat::Mxfp8 { scale: s4.id });

        // Standalone .scale parameters are NOT registered as companions
        let qclip = store.require("model.llm.layers.0.attn.q_l2_clip.scale").unwrap();
        assert!(!store.is_companion(qclip.id));

        // warm_order places companions before large expert matrices
        let order = store.warm_order();
        assert_eq!(order.len(), store.infos.len());

        // include_mtp = false omits mtp.safetensors
        let store_no_mtp = ModelStore::open_with_policy(
            &dir,
            StorePolicy::from_config(&cfg, false),
            StoreOptions { include_mtp: false },
        )
        .expect("open tiny-inkling2 without mtp");
        assert_eq!(store_no_mtp.infos.len(), 222);
        assert!(store_no_mtp.tensor("mtp.fuse_weight").is_none());

        // open_prefixed_with_policy("mtp.") opens only mtp.safetensors
        let store_mtp_only = ModelStore::open_prefixed_with_policy(
            &dir,
            "mtp.",
            StorePolicy::from_config(&cfg, true),
            StoreOptions { include_mtp: true },
        )
        .expect("open mtp-only");
        assert_eq!(store_mtp_only.infos.len(), 39);
        assert_eq!(store_mtp_only.shards.len(), 1);
    }

    #[test]
    fn policies_select_fusion_adapter_and_leave_qwen_untouched() {
        let q = StorePolicy::qwen4_default();
        assert_eq!(q.layout_adapter(), LayoutAdapter::FusePerExpert);

        let inkling_dir = repo_root().join("tools/oracle/tiny-inkling2");
        let cfg = ModelConfig::from_dir(&inkling_dir).expect("inkling config");
        let i = StorePolicy::from_config(&cfg, true);
        assert_eq!(i.layout_adapter(), LayoutAdapter::FuseInklingAttn);

        let qwen_dir = repo_root().join("tools/oracle/tiny-model-stacked");
        let qcfg = ModelConfig::from_dir(&qwen_dir).expect("qwen config");
        let qp = StorePolicy::from_config(&qcfg, true);
        assert_eq!(qp.layout_adapter(), LayoutAdapter::FusePerExpert);

        assert_eq!(ModelArch::NemoChonk.caps().store.layout, LayoutAdapter::NemoChonk);

        // Qwen's adapter does not touch Inkling attention projections.
        let mut infos = vec![TensorInfo {
            id: 0,
            name: "model.llm.layers.0.attn.wq_du.weight".into(),
            shard: 0,
            offset: 0,
            nbytes: 8,
            shape: vec![2, 2],
            dtype: Dtype::BF16,
            pieces: vec![Piece { shard: 0, offset: 0, nbytes: 8 }],
        }];
        let mut index = HashMap::new();
        assert!(qp.layout_adapter().apply(&mut infos, &mut index, None).unwrap().nemo_inventory.is_none());
        assert_eq!(infos.len(), 1);
        assert_eq!(infos[0].name, "model.llm.layers.0.attn.wq_du.weight");
    }

    #[test]
    fn open_with_policy_qwen4_checkpoints_and_synthetic_companions() {
        // Tiny stacked Qwen4 checkpoint
        let qwen_dir = repo_root().join("tools/oracle/tiny-model-stacked");
        let cfg = ModelConfig::from_dir(&qwen_dir).expect("tiny qwen4 config");
        let store = ModelStore::open_with_policy(
            &qwen_dir,
            StorePolicy::from_config(&cfg, true),
            StoreOptions { include_mtp: true },
        )
        .expect("open tiny-model-stacked");
        assert!(store.ngram.is_some());
        assert!(store.ngram_bytes() > 0);

        // Synthetic per-expert FP8 checkpoint: LayoutAdapter::FusePerExpert fuses
        // gate/up/down + scales and registers _scale_inv companions.
        let tmp = TempDir::new("fp8-fuse");
        let w = [1u8; 8];
        let s = [0u8; 4]; // 1 f32
        write_safetensors(
            &tmp.0.join("model.safetensors"),
            &[
                ("m.experts.0.gate_proj.weight", "F8_E4M3", &[2, 4], &w),
                ("m.experts.0.gate_proj.weight_scale_inv", "F32", &[1, 1], &s),
                ("m.experts.0.up_proj.weight", "F8_E4M3", &[2, 4], &w),
                ("m.experts.0.up_proj.weight_scale_inv", "F32", &[1, 1], &s),
                ("m.experts.0.down_proj.weight", "F8_E4M3", &[4, 2], &w),
                ("m.experts.0.down_proj.weight_scale_inv", "F32", &[1, 1], &s),
            ],
        );
        let s_fp8 = ModelStore::open_with_policy(
            &tmp.0,
            StorePolicy::qwen4_default(),
            StoreOptions::default(),
        )
        .expect("open synthetic fp8");
        let gu = s_fp8.require("m.experts.gate_up_proj").unwrap();
        let gu_s = s_fp8.require("m.experts.gate_up_proj_scale_inv").unwrap();
        assert_eq!(s_fp8.companions(gu.id), [Some(gu_s.id), None, None]);
        assert_eq!(
            s_fp8.weight_matrix("m.experts.gate_up_proj").unwrap().format,
            QuantFormat::Fp8Block128 { scale: gu_s.id }
        );
    }
}

#[cfg(test)]
mod bufspec_c6_tests {
    //! CPU only: the store's request tables.
    use super::*;

    /// One reservation per sliceable tensor, keyed by its id and sized by its
    /// own bytes (the driver rounds to whole granules; an eligible tensor is
    /// already a multiple of them).
    #[test]
    fn bufspec_store_slice_reserve_row() {
        for (id, nbytes) in [(0usize, 1usize << 20), (7, 64 << 20)] {
            let ctx = format!("id={id} nbytes={nbytes}");
            let table = slice_reserve_specs(id, nbytes);
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(table.rows().len(), 1, "{ctx}");
            assert_eq!(table.rows()[0].key(), ("slice", Some(id)), "{ctx}");
            assert_eq!(table.rows()[0].backing, BufBacking::Reserve, "{ctx}");
            assert_eq!(table.total(BufBacking::Reserve).unwrap(), nbytes, "{ctx}");
            // a reservation is virtual capacity, not committed payload
            assert_eq!(table.committed().unwrap(), 0, "{ctx}");
        }
    }

    /// One mapping per promoted run, keyed by the run's first expert.
    #[test]
    fn bufspec_store_slice_map_row() {
        for (e0, len) in [(0usize, 4096usize), (5, 3 << 20)] {
            let ctx = format!("e0={e0} len={len}");
            let table = slice_map_specs(e0, len);
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(table.rows()[0].key(), ("slice_map", Some(e0)), "{ctx}");
            assert_eq!(table.rows()[0].backing, BufBacking::Map, "{ctx}");
            assert_eq!(table.committed().unwrap(), len, "{ctx}");
        }
    }

    /// A whole-tensor promotion is one device row.
    #[test]
    fn bufspec_store_tensor_promotion_row() {
        for (id, nbytes) in [(3usize, 512usize), (11, 40 << 20)] {
            let ctx = format!("id={id}");
            let table = tensor_promotion_specs(id, nbytes);
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(table.rows()[0].key(), ("tensor", Some(id)), "{ctx}");
            assert_eq!(table.total(BufBacking::Device).unwrap(), nbytes, "{ctx}");
        }
    }

    /// Two pinned staging buffers per promoting thread, on its first staged copy.
    #[test]
    fn bufspec_store_thread_staging_rows() {
        let table = thread_staging_specs();
        table.validate().unwrap();
        let rows = table.rows();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].key(), ("stage", Some(0)));
        assert_eq!(rows[1].key(), ("stage", Some(1)));
        let want = STAGE_BYTES + 2 * DIRECT_ALIGN;
        assert_eq!(rows[0].spec.bytes, want);
        assert_eq!(rows[1].spec.bytes, want);
        assert_eq!(table.total(BufBacking::Pinned).unwrap(), 2 * want);
        // host staging, not device payload
        assert_eq!(table.committed().unwrap(), 0);
    }

    /// The holder import: the manifest-sized External root, then one view per
    /// imported tensor, each inside the root at its own offset.
    #[test]
    fn bufspec_store_holder_import_table() {
        let views = [(0usize, 0usize, 4096usize), (3, 4096, 1 << 20), (9, 4096 + (1 << 20), 512)];
        let arena = 4096 + (1 << 20) + 512;
        let table = holder_import_specs(arena, &views);
        table.validate().unwrap_or_else(|e| panic!("{e}"));
        let rows = table.rows();
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0].key(), ("holder_arena", None));
        assert_eq!(rows[0].backing, BufBacking::External);
        for (row, (id, _off, n)) in rows[1..].iter().zip(views) {
            assert_eq!(row.key(), ("tensor", Some(id)));
            assert_eq!(row.spec.alias_of, Some("holder_arena"));
            assert_eq!(row.spec.bytes, n);
        }
        // the views contribute nothing: the root's bytes already count
        assert_eq!(table.total(BufBacking::External).unwrap(), arena);
        assert_eq!(table.committed().unwrap(), 0);
        // a view that runs past the root is refused by the cursor
        let bad = holder_import_specs(4096, &[(0, 4096, 4096)]);
        let mut cur = bad.cursor().unwrap();
        assert_eq!(cur.next_external("holder_arena", None).unwrap(), 4096);
        assert!(cur.next_alias("tensor", Some(0), 4096, 4096).is_err());
    }

    /// The placement refuses a manifest that does not carry a tensor, carries
    /// it at another length, or places it outside (or overflowing) the arena.
    #[test]
    fn bufspec_store_holder_placement() {
        let policy = StorePolicy::qwen4_default();
        let info = |id: usize, name: &str, nbytes: usize| TensorInfo {
            id,
            name: name.to_string(),
            shard: 0,
            offset: 0,
            nbytes,
            shape: Vec::new(),
            dtype: Dtype::BF16,
            pieces: Vec::new(),
        };
        let infos = vec![info(0, "model.embed.weight", 4096), info(1, "model.layers.0.mlp.gate.weight", 1024)];
        let mut table: HashMap<&str, (usize, usize)> = HashMap::new();
        table.insert("model.embed.weight", (0, 4096));
        table.insert("model.layers.0.mlp.gate.weight", (4096, 1024));
        let place = holder_placement(&infos, &policy, &table, 4096 + 1024).unwrap();
        assert_eq!(place, vec![(0, 0), (1, 4096)]);
        let mut missing = table.clone();
        missing.remove("model.embed.weight");
        assert!(holder_placement(&infos, &policy, &missing, 4096 + 1024).is_err());
        let mut wrong = table.clone();
        wrong.insert("model.embed.weight", (0, 2048));
        assert!(holder_placement(&infos, &policy, &wrong, 4096 + 1024).is_err());
        let mut past = table.clone();
        past.insert("model.embed.weight", (4096, 4096));
        assert!(holder_placement(&infos, &policy, &past, 4096 + 1024).is_err());
        let mut over = table.clone();
        over.insert("model.embed.weight", (usize::MAX, 4096));
        assert!(holder_placement(&infos, &policy, &over, usize::MAX).is_err());
    }

    /// The import plan validates the whole table before anything is opened: a
    /// view past the arena, an overflowing offset and a duplicate id are all
    /// refused, and nothing is borrowed.
    #[test]
    fn bufspec_store_holder_import_plan() {
        let views = [(0usize, 0usize, 4096usize), (3, 4096, 1 << 20)];
        let planned = holder_import_plan(4096 + (1 << 20), &views).unwrap();
        assert_eq!(planned, vec![(0, 0, 4096), (3, 4096, 1 << 20)]);
        assert!(holder_import_plan(4096, &[(0, 4096, 4096)]).is_err());
        assert!(holder_import_plan(usize::MAX, &[(0, usize::MAX, 4096)]).is_err());
        assert!(holder_import_plan(1 << 20, &[(0, 0, 4096), (0, 4096, 4096)]).is_err());
        // a manifest with nothing to import still has its root row
        assert_eq!(holder_import_plan(4096, &[]).unwrap(), Vec::new());
    }

    /// The pure residency visitor: sliced eligibility takes the flags and
    /// granularity, visits whole promotions or Reserve + max mapped slices,
    /// includes companions once, excludes streamed n-grams and an excluded
    /// head, and keeps imported/partial-resident inputs local-free.
    #[test]
    fn residency_visitor_is_pure_and_complete() {
        let info = |id: usize, name: &str, shape: Vec<usize>, nbytes: usize| TensorInfo {
            id,
            name: name.to_string(),
            shard: 0,
            offset: 0,
            nbytes,
            shape,
            dtype: Dtype::BF16,
            pieces: Vec::new(),
        };
        // expert tensor: 4 experts, each 2 MiB -> whole-granule slices at 2 MiB
        let infos = vec![
            info(0, "model.layers.0.mlp.experts.w1", vec![4, 1024, 512], 4 * (2 << 20)),
            info(1, "model.layers.0.mlp.experts.w1_scale", vec![4, 1], 4),
            info(2, "ngram_embedding", vec![16, 2], 64),
            info(3, "mtp.layers.0.q", vec![2, 2], 8),
            info(4, "model.embed", vec![2, 2], 8),
        ];
        let companions = [[Some(1), None, None], [None; 3], [None; 3], [None; 3], [None; 3]];
        let is_companion = [false, true, false, false, false];
        let policy = StorePolicy::qwen4_default();
        // slicing enabled with a 2 MiB granularity
        assert_eq!(slice_eligibility(&infos[0], false, &policy, true, 2 << 20), Some((1, 2 << 20)));
        assert_eq!(slice_eligibility(&infos[0], true, &policy, true, 2 << 20), None);
        assert_eq!(slice_eligibility(&infos[0], false, &policy, false, 2 << 20), None);
        assert_eq!(slice_eligibility(&infos[0], false, &policy, true, 0), None);
        let mut rows = Vec::new();
        let t = visit_residency(
            &infos, &companions, &is_companion, &policy, false, true, 2 << 20, false,
            &[false; 5], |r| rows.push(r),
        );
        // warm tensors: 0 (+ companion 1) and 4; n-gram and excluded head skipped
        assert_eq!(t.logical_warmable, (4 * (2 << 20)) + 4 + 8);
        assert_eq!(t.resident, 0);
        assert_eq!(t.physical_local, (4 * (2 << 20)) + 4 + 8);
        assert_eq!(t.external_bytes, 0);
        // sliceable tensor: Reserve + 4 Map slices, then its companion, then whole promote
        assert_eq!(rows[0].backing, BufBacking::Reserve);
        assert_eq!(rows[0].bytes, 4 * (2 << 20));
        assert_eq!((rows[1].backing, rows[1].count, rows[1].bytes), (BufBacking::Map, 4, 2 << 20));
        assert_eq!((rows[2].name.as_str(), rows[2].backing), ("model.layers.0.mlp.experts.w1_scale", BufBacking::Device));
        assert_eq!((rows[3].name.as_str(), rows[3].backing, rows[3].bytes), ("model.embed", BufBacking::Device, 8));
        // include the head: the mtp tensor is visited once
        let t = visit_residency(
            &infos, &companions, &is_companion, &policy, true, true, 2 << 20, false,
            &[false; 5], |_| {},
        );
        assert_eq!(t.logical_warmable, (4 * (2 << 20)) + 4 + 64 - 64 + 8 + 8);
        // partial residency credits only the resident tensors
        let t = visit_residency(
            &infos, &companions, &is_companion, &policy, false, true, 2 << 20, false,
            &[true, false, false, false, false], |_| {},
        );
        assert_eq!(t.resident, 4 * (2 << 20));
        // imported holder: External only, zero local promotion
        let mut rows = Vec::new();
        let t = visit_residency(
            &infos, &companions, &is_companion, &policy, false, true, 2 << 20, true,
            &[false; 5], |r| rows.push(r),
        );
        assert_eq!((t.physical_local, t.resident), (0, t.logical_warmable));
        assert!(rows.iter().all(|r| r.backing == BufBacking::External));
        assert_eq!(rows.len(), 3);
    }

    /// The holder's export arena is one device row.
    #[test]
    fn bufspec_store_holder_export_row() {
        for bytes in [2usize << 20, 70 << 30] {
            let table = holder_export_specs(bytes);
            table.validate().unwrap();
            assert_eq!(table.rows()[0].key(), ("holder_arena", None));
            assert_eq!(table.total(BufBacking::Device).unwrap(), bytes);
        }
    }
}
