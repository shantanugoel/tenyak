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
use std::fs::File;
use std::os::unix::io::IntoRawFd;
use std::os::raw::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use memmap2::{Mmap, MmapOptions};
use tenyak_cuda::{memcpy_async, DeviceBuf, PinnedBuf, Stream, VmmRange, MEMCPY_HOST_TO_DEVICE};

use crate::mtp_head_wanted;
use crate::safetensors::{Dtype, ShardHeader};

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
        self.pieces.len() == 1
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

/// The sharded n-gram embedding table.
#[derive(Debug, Clone)]
pub struct NgramTable {
    /// Tensor ids of `shard_0 .. shard_{N-1}`, in order.
    pub tensor_ids: Vec<usize>,
    pub rows_per_shard: usize,
    pub total_rows: usize,
    pub dim: usize,
    /// Bytes of one *gathered* row, which is always bf16: what the engine
    /// stages and uploads.
    pub row_bytes: usize,
    /// Bytes of one row as stored (`row_bytes` for a bf16 table, `dim` for
    /// an FP8 one).
    pub src_row_bytes: usize,
    /// FP8 table: the bf16 value of every byte code, `bf16(f32(q) * scale)`
    /// with the table's per-tensor `weight_scale` (upstream's
    /// `FP8Embedding.forward`: `rows.to(scale.dtype) * scale`).
    pub decode: Option<std::sync::Arc<[u16; 256]>>,
}

impl NgramTable {
    /// (tensor id, byte offset inside that tensor) for a global row index.
    pub fn locate(&self, row: usize) -> (usize, usize) {
        let shard = row / self.rows_per_shard;
        let within = row % self.rows_per_shard;
        (self.tensor_ids[shard], within * self.src_row_bytes)
    }
}

/// fp32 -> bf16 bits, round to nearest even (NaN stays NaN).
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let b = x.to_bits();
    if x.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    let round = 0x7fff + ((b >> 16) & 1);
    (b.wrapping_add(round) >> 16) as u16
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
/// (`TENYAK_SLICED=0` promotes them whole).  Needs staged promotion and the
/// CUDA virtual memory API.
fn sliced_promotion() -> bool {
    static M: OnceLock<bool> = OnceLock::new();
    *M.get_or_init(|| {
        staged_promotion()
            && std::env::var("TENYAK_SLICED").as_deref() != Ok("0")
            && VmmRange::granularity() > 0
    })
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
    pub dir: PathBuf,
    pub shards: Vec<Shard>,
    pub infos: Vec<TensorInfo>,
    pub index: HashMap<String, usize>,
    pub ngram: Option<NgramTable>,
    resident: Vec<OnceLock<DeviceBuf>>,
    /// Stacked expert tensors (`[E, ...]`) whose experts become resident one
    /// at a time; `None` for everything else.  See [`Sliced`].
    sliced: Vec<Option<Sliced>>,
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
    stream: Stream,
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
}

/// Per-thread staging for weight promotion: two pinned buffers, each with its
/// own non-blocking stream, so one chunk's host-to-device DMA overlaps the
/// `pread` of the next.
struct Stage {
    buf: [PinnedBuf; 2],
    streams: [Stream; 2],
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

/// How promotion reads a tensor (`TENYAK_STAGED`):
///   `0`         one synchronous `cudaMemcpy` straight out of the mmap (old)
///   `buffered`  `pread` through the page cache into pinned staging
///   default     `O_DIRECT` reads into pinned staging, except for a tensor whose
///               pages are already mostly cached (a warm boot), which is read
///               buffered
#[derive(Clone, Copy, PartialEq)]
enum Staging {
    Off,
    Buffered,
    Direct,
}
fn staging() -> Staging {
    static M: OnceLock<Staging> = OnceLock::new();
    *M.get_or_init(|| match std::env::var("TENYAK_STAGED").as_deref() {
        Ok("0") => Staging::Off,
        Ok("buffered") => Staging::Buffered,
        _ => Staging::Direct,
    })
}
fn staged_promotion() -> bool {
    staging() != Staging::Off
}

fn page_size() -> usize {
    let v = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if v <= 0 {
        4096
    } else {
        v as usize
    }
}

/// How many threads a batched n-gram gather may use.
///
/// Overridable with `TENYAK_NGRAM_THREADS`; the default of 8 is the point where
/// `docs/DESIGN.md` §3.0 measured the gather stop improving (3.93 ms/token on
/// one thread, 0.71 ms/token on eight).
/// Whether the n-gram rows are read with `O_DIRECT` (no page cache).
/// `TENYAK_NGRAM_DIRECT=1` opts in; see [`ModelStore::gather_ngram_row`].
pub fn ngram_direct() -> bool {
    std::env::var("TENYAK_NGRAM_DIRECT").map(|v| v == "1" || v.eq_ignore_ascii_case("true")).unwrap_or(false)
}

/// A 512-byte aligned heap buffer, as `O_DIRECT` requires.
struct AlignedBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

impl AlignedBuf {
    fn new(bytes: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(bytes, 512).expect("layout");
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "aligned alloc");
        Self { ptr, layout }
    }
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr
    }
    fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
    }
}

impl Drop for AlignedBuf {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout) }
    }
}

pub fn ngram_gather_threads() -> usize {
    std::env::var("TENYAK_NGRAM_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(8)
}

impl ModelStore {
    /// Open the whole checkpoint: every shard is `mmap`'d and every tensor is
    /// indexed.  Nothing is copied to the device until [`Self::device_ptr`]
    /// asks for a tensor.
    pub fn open(dir: &Path) -> Result<Self, String> {
        Self::open_impl(dir, None)
    }

    /// Open only the tensors whose name starts with `prefix`.
    ///
    /// Shards that hold no such tensor are not opened at all, so a consumer
    /// that needs one module — the vision tower, say — never maps the other
    /// 100 GiB.  Tensors outside the prefix are not indexed and
    /// [`Self::require`] will not find them.
    pub fn open_prefixed(dir: &Path, prefix: &str) -> Result<Self, String> {
        Self::open_impl(dir, Some(prefix))
    }

    fn open_impl(dir: &Path, prefix: Option<&str>) -> Result<Self, String> {
        let files = Self::discover(dir, prefix)?;
        let mut shards = Vec::with_capacity(files.len());
        let mut infos = Vec::new();
        let mut index = HashMap::new();

        for (si, path) in files.iter().enumerate() {
            let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let mmap = unsafe { MmapOptions::new().map(&file) }
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let header = ShardHeader::parse(&mmap).map_err(|e| format!("{}: {e}", path.display()))?;
            let mut names: Vec<&String> = header.tensors.keys().collect();
            names.sort();
            for name in names {
                if let Some(p) = prefix {
                    if !name.starts_with(p) {
                        continue;
                    }
                }
                let m = &header.tensors[name];
                let id = infos.len();
                infos.push(TensorInfo {
                    id,
                    name: name.clone(),
                    shard: si,
                    offset: header.data_start + m.start,
                    nbytes: m.end - m.start,
                    shape: m.shape.clone(),
                    dtype: m.dtype,
                    pieces: vec![Piece {
                        shard: si,
                        offset: header.data_start + m.start,
                        nbytes: m.end - m.start,
                    }],
                });
                index.insert(name.clone(), id);
            }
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
            shards.push(Shard {
                path: path.clone(),
                mmap,
                header,
                fd,
                dfd,
            });
        }

        // per-expert checkpoints (e.g. the FP8 release) -> the stacked layout
        crate::layout::fuse_per_expert(&mut infos, &mut index)
            .map_err(|e| format!("{}: {e}", dir.display()))?;

        let resident = (0..infos.len()).map(|_| OnceLock::new()).collect();
        // the CUDA context must exist before address space can be reserved
        let stream = Stream::new().map_err(|e| format!("cuda stream: {e}"))?;
        register_exit_stop();
        let gran = VmmRange::granularity();
        let mut sliced = Vec::with_capacity(infos.len());
        for i in &infos {
            let n = i.shape.first().copied().unwrap_or(0);
            let per_expert = i.nbytes.checked_div(n).unwrap_or(0);
            // experts per slice: 1 if an expert is whole granules, else the
            // number of experts that make one granule
            let per = if gran == 0 || per_expert == 0 {
                0
            } else if per_expert % gran == 0 {
                1
            } else if gran.is_multiple_of(per_expert) && n.is_multiple_of(gran / per_expert) {
                gran / per_expert
            } else {
                0
            };
            let ok = sliced_promotion()
                && i.is_expert()
                && i.shape.len() >= 2
                && n > 1
                && i.nbytes % n == 0
                && per > 0
                && n / per > 1;
            sliced.push(if ok {
                let range = VmmRange::reserve(i.nbytes)
                    .map_err(|e| format!("reserve {}: cuda error {e}", i.name))?;
                Some(Sliced {
                    range,
                    slice_bytes: per_expert * per,
                    per,
                    state: (0..n / per).map(|_| AtomicU8::new(0)).collect(),
                    nres: AtomicUsize::new(0),
                    error: std::sync::Mutex::new(None),
                })
            } else {
                None
            });
        }
        let promoting = (0..infos.len())
            .map(|_| std::sync::Mutex::new(()))
            .collect();
        let ngram = Self::find_ngram_table(&infos, &index, &shards)?;

        let store = Self {
            dir: dir.to_path_buf(),
            shards,
            infos,
            index,
            ngram,
            resident,
            sliced,
            urgent: std::sync::Mutex::new(std::collections::VecDeque::new()),
            all_resident: AtomicBool::new(false),
            expert_gate: AtomicBool::new(!sliced_promotion()),
            urgent_waiters: AtomicUsize::new(0),
            promoting,
            stream,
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
        };
        store.mark_ngram_random();
        let mut store = store;
        if holder_enabled() {
            match store.import_holder() {
                Ok(true) => {}
                Ok(false) => {}
                Err(e) => eprintln!("[store] weight holder not used: {e}"),
            }
        }
        Ok(store)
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
        let path = Self::holder_manifest_path(&self.dir);
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Ok(false);
        };
        let mut lines = text.lines();
        if lines.next() != Some("tenyak-hold v1") {
            return Err(format!("{}: not a v1 manifest", path.display()));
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
        let mut place = Vec::new();
        for i in self.infos.iter().filter(|i| !i.is_ngram()) {
            match table.get(i.name.as_str()) {
                Some(&(off, n)) if n == i.nbytes && off + n <= bytes => place.push((i.id, off)),
                _ => return Err(format!("the holder has no matching {}", i.name)),
            }
        }
        let arena = tenyak_cuda::IpcImport::open(&handle)
            .map_err(|e| format!("cudaIpcOpenMemHandle: cuda error {e}"))?;
        let base = arena.as_ptr() as *mut u8;
        for (id, off) in place {
            let n = self.infos[id].nbytes;
            let view = unsafe { DeviceBuf::borrowed(base.add(off) as *mut c_void, n) };
            let _ = self.resident[id].set(view);
            // the reserved expert range is not needed: the arena holds them
            self.sliced[id] = None;
            self.warmed_bytes.fetch_add(n as u64, Ordering::Relaxed);
            self.warmed_tensors.fetch_add(1, Ordering::Relaxed);
        }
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
        // Tensors of 2 MiB and more start on a 2 MiB boundary, the GPU's large
        // page: packed at 4 KiB, every 4 MiB expert slice straddled three
        // pages instead of two, and the TLB misses of the scattered expert
        // reads made a decode step 8% slower (34.8 vs 32.0 ms).  The big
        // tensors go first; the small ones are packed after them.
        const BIG: usize = 2 << 20;
        const SMALL_ALIGN: usize = 4096;
        // Every warmable tensor, head included: the holder is shared and the
        // *client's* environment decides whether it reads the MTP head, so
        // filtering here would make a holder started with `TENYAK_DFLASH` set
        // unusable by a client with `TENYAK_MTP=1` (the import hard-errors on a
        // missing tensor).  Holding 1.60 GiB more is the cheap side of that.
        let mut ids: Vec<usize> = self
            .infos
            .iter()
            .filter(|i| !i.is_ngram())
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
        let arena = DeviceBuf::new(total.max(BIG)).map_err(|e| format!("arena cudaMalloc: {e}"))?;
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
        let mut m = String::from("tenyak-hold v1\n");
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

    /// Mark every n-gram tensor's pages `MADV_RANDOM` so the kernel stops
    /// reading a readahead window around each of the 16 random row gathers per
    /// token.  See the module docs for the measured cost of not doing this.
    ///
    /// The other tensors in the same shards are left alone: they are promoted
    /// to device memory in large sequential copies, where readahead helps.
    fn mark_ngram_random(&self) {
        let ps = page_size();
        // Per shard, the page ranges the n-gram tensors cover, merged so that
        // two tensors sharing a page do not produce overlapping advice calls.
        let mut per_shard: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
        for i in self.infos.iter().filter(|i| i.is_ngram()) {
            let base = self.shards[i.shard].mmap.as_ptr() as usize;
            let start = (base + i.offset) & !(ps - 1);
            let end = (base + i.offset + i.nbytes + ps - 1) & !(ps - 1);
            per_shard.entry(i.shard).or_default().push((start, end));
        }
        for ranges in per_shard.values_mut() {
            ranges.sort_unstable();
            let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
            for &(s, e) in ranges.iter() {
                match merged.last_mut() {
                    Some(last) if s <= last.1 => last.1 = last.1.max(e),
                    _ => merged.push((s, e)),
                }
            }
            for (s, e) in merged {
                unsafe {
                    libc::madvise(s as *mut c_void, e - s, libc::MADV_RANDOM);
                }
            }
        }
    }

    fn discover(dir: &Path, prefix: Option<&str>) -> Result<Vec<PathBuf>, String> {
        let idx = dir.join("model.safetensors.index.json");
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
            if out.is_empty() {
                return Err(format!(
                    "no shard in {} holds a tensor with prefix {:?}",
                    dir.display(),
                    prefix.unwrap_or("")
                ));
            }
            return Ok(out);
        }
        let single = dir.join("model.safetensors");
        if single.exists() {
            return Ok(vec![single]);
        }
        Err(format!(
            "no model.safetensors[.index.json] in {}",
            dir.display()
        ))
    }

    fn find_ngram_table(
        infos: &[TensorInfo],
        index: &HashMap<String, usize>,
        shards: &[Shard],
    ) -> Result<Option<NgramTable>, String> {
        // shard_0 .. shard_{N-1} under one ngram_embedding module
        let mut ids: Vec<(usize, usize)> = Vec::new();
        for (name, &id) in index {
            if let Some(rest) = name.split("ngram_embedding.shard_").nth(1) {
                if let Some(num) = rest.split('.').next().and_then(|s| s.parse::<usize>().ok()) {
                    ids.push((num, id));
                }
            }
        }
        if ids.is_empty() {
            return Ok(None);
        }
        ids.sort();
        let tensor_ids: Vec<usize> = ids.iter().map(|(_, id)| *id).collect();
        let first = &infos[tensor_ids[0]];
        let rows_per_shard = first.shape[0];
        let dim = first.shape[1];
        for &id in &tensor_ids {
            let i = &infos[id];
            if i.shape != first.shape || i.dtype != first.dtype {
                return Err(format!(
                    "{}: {:?} {:?} differs from {}'s {:?} {:?}",
                    i.name, i.shape, i.dtype, first.name, first.shape, first.dtype
                ));
            }
        }
        let decode = match first.dtype {
            Dtype::BF16 => None,
            Dtype::F8E4M3 => {
                // one per-tensor scale for every shard: `<module>.weight_scale`
                let module = &first.name[..first.name.find("shard_").unwrap()];
                let sname = format!("{module}weight_scale");
                let si = index
                    .get(&sname)
                    .map(|&id| &infos[id])
                    .ok_or_else(|| format!("FP8 n-gram table without {sname}"))?;
                let b = &shards[si.shard].mmap[si.offset..si.offset + si.nbytes];
                let scale = match (si.dtype, si.nbytes) {
                    (Dtype::BF16, 2) => f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16),
                    (Dtype::F32, 4) => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
                    _ => return Err(format!("{sname}: {:?} {:?}, expected one BF16 or F32", si.dtype, si.shape)),
                };
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(format!("{sname} = {scale}"));
                }
                let mut lut = [0u16; 256];
                for (c, v) in lut.iter_mut().enumerate() {
                    *v = f32_to_bf16_bits(tenyak_cuda::nvfp4::e4m3_to_f32(c as u8) * scale);
                }
                Some(Arc::new(lut))
            }
            d => return Err(format!("{}: n-gram table dtype {d:?} is not supported", first.name)),
        };
        Ok(Some(NgramTable {
            total_rows: rows_per_shard * tensor_ids.len(),
            tensor_ids,
            rows_per_shard,
            dim,
            row_bytes: dim * 2,
            src_row_bytes: dim * first.dtype.bytes(),
            decode,
        }))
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
        let mut v = Vec::with_capacity(i.nbytes);
        for p in &i.pieces {
            v.extend_from_slice(&self.shards[p.shard].mmap[p.offset..p.offset + p.nbytes]);
        }
        v
    }

    pub fn is_resident(&self, id: usize) -> bool {
        match &self.sliced[id] {
            Some(sl) => sl.nres.load(Ordering::Acquire) == sl.state.len(),
            None => self.resident[id].get().is_some(),
        }
    }

    /// Whether every weight the engine will actually read is fully resident
    /// (so a forward pass will not have to stop for a promotion).
    ///
    /// This must use the same predicate as [`ModelStore::warm_order`]: when the
    /// MTP head is skipped (`mtp_head_wanted`), its tensors are never promoted
    /// *and* never read, so counting them here would leave `all_resident` false
    /// forever -- which silently disables CUDA graph capture (`forward.rs:1385`)
    /// and spins `ctxbench`/`dflashbench` in their wait loop.
    pub fn all_resident(&self) -> bool {
        if self.all_resident.load(Ordering::Acquire) {
            return true;
        }
        let want_mtp = mtp_head_wanted();
        let all = self
            .infos
            .iter()
            .filter(|i| !i.is_ngram())
            .filter(|i| want_mtp || !i.name.starts_with("mtp."))
            .all(|i| self.is_resident(i.id));
        if all {
            self.all_resident.store(true, Ordering::Release);
        }
        all
    }

    /// Whether tensor `id` is promoted one expert at a time.
    pub fn is_sliced(&self, id: usize) -> bool {
        self.sliced[id].is_some()
    }

    /// Device address of tensor `id` without promoting it: for a sliced tensor
    /// the reserved range, whose experts may not be resident yet (see
    /// [`ModelStore::ensure_slices`]); anything else is promoted as by
    /// [`ModelStore::device_ptr`].
    pub fn base_ptr(&self, id: usize) -> Result<*mut c_void, String> {
        match &self.sliced[id] {
            Some(sl) => Ok(sl.range.as_ptr()),
            None => self.device_ptr(id),
        }
    }

    /// Make experts `which` of sliced tensor `id` resident, promoting the
    /// absent ones (with the promoter threads' help) and waiting for any that
    /// another thread is already promoting.
    pub fn ensure_slices(&self, id: usize, which: &[usize]) -> Result<(), String> {
        let Some(sl) = &self.sliced[id] else {
            self.device_ptr(id)?;
            return Ok(());
        };
        if sl.per == 1 {
            return self.ensure_units(id, which);
        }
        let mut units: Vec<usize> = which.iter().map(|&e| e / sl.per).collect();
        units.dedup();
        units.sort_unstable();
        units.dedup();
        self.ensure_units(id, &units)
    }

    /// [`ModelStore::ensure_slices`] in slice indices.
    fn ensure_units(&self, id: usize, which: &[usize]) -> Result<(), String> {
        let Some(sl) = &self.sliced[id] else {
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
        if std::env::var_os("TENYAK_SLICE_LOG").is_some() {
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
        self.sliced[id].as_ref().map_or(0, |sl| sl.range.mapped_bytes())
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
        let sl = self.sliced[id].as_ref().expect("sliced tensor");
        let info = &self.infos[id];
        let off = e0 * sl.slice_bytes;
        let len = (e1 - e0) * sl.slice_bytes;
        let t0 = std::time::Instant::now();
        let mapped: Result<(), String> = if self.promote_fault_fires(true) {
            Err("injected map failure".to_string())
        } else {
            sl.range.map(off, len).map_err(|rc| format!("cuda error {rc}"))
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

    /// Device pointer for a tensor, copying it into device memory on first use.
    pub fn device_ptr(&self, id: usize) -> Result<*mut c_void, String> {
        if let Some(sl) = &self.sliced[id] {
            if sl.nres.load(Ordering::Acquire) != sl.state.len() {
                let all: Vec<usize> = (0..sl.state.len()).collect();
                self.ensure_units(id, &all)?;
            }
            return Ok(sl.range.as_ptr());
        }
        if let Some(b) = self.resident[id].get() {
            return Ok(b.as_ptr());
        }
        let _busy = self.promoting[id].lock().unwrap_or_else(|e| e.into_inner());
        if let Some(b) = self.resident[id].get() {
            return Ok(b.as_ptr());
        }
        let buf = self.copy_to_device(id)?;
        // If another thread won the race, `set` returns our buffer and drops it.
        let _ = self.resident[id].set(buf);
        Ok(self.resident[id].get().expect("just set").as_ptr())
    }

    fn copy_to_device(&self, id: usize) -> Result<DeviceBuf, String> {
        let t0 = std::time::Instant::now();
        let info = &self.infos[id];
        let buf = DeviceBuf::new(info.nbytes).map_err(|e| format!("cudaMalloc: {e}"))?;
        let t_malloc = t0.elapsed();
        let t1 = std::time::Instant::now();
        if staged_promotion() {
            self.staged_copy_range(id, 0, info.nbytes, buf.as_ptr())?;
        } else {
            let r = if info.is_contiguous() {
                buf.copy_from_host(self.host_bytes(id))
            } else {
                buf.copy_from_host(&self.host_copy(id))
            };
            r.map_err(|e| format!("H2D {}: {e}", info.name))?;
            self.stream
                .sync()
                .map_err(|e| format!("stream sync: {e}"))?;
        }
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
        let info = &self.infos[id];
        let segs = self.segments(id, off0, nbytes);
        STAGE.with(|cell| -> Result<(), String> {
            let mut st = cell.borrow_mut();
            if st.is_none() {
                let mk = || {
                    PinnedBuf::new(STAGE_BYTES + 2 * DIRECT_ALIGN)
                        .map_err(|e| format!("staging buffer: {e}"))
                };
                let ms = || Stream::new_nonblocking().map_err(|e| format!("staging stream: {e}"));
                *st = Some(Stage {
                    buf: [mk()?, mk()?],
                    streams: [ms()?, ms()?],
                });
            }
            let stage = st.as_ref().unwrap();
            let r = (|| -> Result<(), String> {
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

    /// One segment through the two staging buffers, `STAGE_BYTES` at a time:
    /// `O_DIRECT` unless its pages are mostly cached already (a warm boot).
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
        let direct = staging() == Staging::Direct && shard.dfd >= 0 && cached < 0.5;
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
        for seg in self.segments(id, off0, nbytes) {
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
        let want_mtp = mtp_head_wanted();
        let mut ids: Vec<usize> = self
            .infos
            .iter()
            .filter(|i| !i.is_ngram())
            .filter(|i| want_mtp || !i.name.starts_with("mtp."))
            .map(|i| i.id)
            .collect();
        // FP8 block scales are named like experts but are small and needed by
        // every expert call, so they go with the dense weights
        ids.sort_by_key(|&id| {
            let i = &self.infos[id];
            ((i.is_expert() && i.nbytes >= 64 << 20) as u8, i.shard, i.offset)
        });
        ids
    }

    /// Bytes the warmer will promote: everything except the n-gram table, and
    /// except the MTP head's weights when the DFlash2 drafter makes them dead
    /// (`mtp_head_wanted`).  Kept in step with [`ModelStore::warm_order`].
    /// The tensor index, for tools that need a tensor's shard and offset
    /// (the n-gram table's `O_DIRECT` probe, `ngdirect`, uses it).
    pub fn infos(&self) -> &[TensorInfo] {
        &self.infos
    }

    /// The shards, each of which already holds an `O_DIRECT` descriptor in
    /// `dfd` (-1 when opening one failed).
    pub fn shards(&self) -> &[Shard] {
        &self.shards
    }

    pub fn warmable_bytes(&self) -> u64 {
        let want_mtp = mtp_head_wanted();
        self.infos
            .iter()
            .filter(|i| !i.is_ngram())
            .filter(|i| want_mtp || !i.name.starts_with("mtp."))
            .map(|i| i.nbytes as u64)
            .sum()
    }

    pub fn ngram_bytes(&self) -> u64 {
        self.infos
            .iter()
            .filter(|i| i.is_ngram())
            .map(|i| i.nbytes as u64)
            .sum()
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

    /// Whether the warmer may promote `nbytes` more.
    fn warm_fits(&self, nbytes: usize) -> bool {
        let budget = self.warm_budget.load(Ordering::Relaxed);
        if budget == u64::MAX {
            return true;
        }
        if self.warmed_bytes.load(Ordering::Relaxed) + nbytes as u64 <= budget {
            return true;
        }
        if !self.warm_halted.swap(true, Ordering::Relaxed) {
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
    fn stopping(&self) -> bool {
        WARM_STOP.load(Ordering::Acquire) || self.stop.load(Ordering::Acquire)
    }

    /// Stop every background promoter and wait for them to leave.  Promoters
    /// hold a reference to the store, so without this an owner that drops
    /// its engine mid-warm-up keeps the whole store (and its device memory)
    /// alive while the next one loads: servecheck on the real model built a
    /// second engine that way and ran out of memory.
    pub fn stop_warmers(&self) {
        self.stop.store(true, Ordering::Release);
        while self.warm_running.load(Ordering::Acquire) > 0 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Whether a background promoter may still issue CUDA calls.
    pub fn warming(&self) -> bool {
        self.warm_running.load(Ordering::Acquire) > 0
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
                if !store.warm_fits(store.infos[id].nbytes) {
                    return;
                }
                if let Err(e) = store.device_ptr(id) {
                    eprintln!("[warmer] tensor {} failed: {e}", store.infos[id].name);
                }
            }
        })
    }

    /// Promote tensors in the background, with a bounded look-ahead of
    /// `prefetch` tensors read ahead of the promoter on `threads` threads.
    ///
    /// This is the cold-start path, and the look-ahead bound is the whole
    /// point.  Reading *everything* ahead is worse than reading nothing: this
    /// box has one memory pool, so a prefaulted weight is a page-cache page
    /// that the promoter's `cudaMalloc` then has to evict to make room for the
    /// device copy.  Measured on a 64k cold start, an unbounded 16-thread
    /// prefault took 108.9 s to the first chunk against 82.6 s with no
    /// prefault at all -- filling the cache made the load slower, because every
    /// page was read twice.
    ///
    /// With the window bounded to a few tensors, the pages are still in cache
    /// when the promoter reaches them, and the transient double-counting stays
    /// at a few hundred MB instead of 67.7 GiB.
    ///
    /// Dense weights come first (see [`ModelStore::warm_order`]) so a short
    /// prompt's first token does not wait behind 60 GiB of experts it will not
    /// touch.
    pub fn spawn_warmer_with_prefetch(
        self: &Arc<Self>,
        threads: usize,
        prefetch: usize,
    ) -> std::thread::JoinHandle<()> {
        if self.is_imported() {
            return std::thread::spawn(|| {});
        }
        let order = self.warm_order();
        let threads = threads.max(1);
        let prefetch = prefetch.max(1);
        // Index of the tensor the promoters have reached; prefetchers stay
        // within `prefetch` of it and wait otherwise.
        let front = Arc::new(AtomicU64::new(0));
        let done = Arc::new(AtomicU64::new(0));

        // Promoters.  `copy_to_device` is a synchronous `cudaMemcpy` from a
        // file-backed mmap, so the cold page faults happen on the *calling*
        // thread: one promoter reads the disk at 0.89 GB/s, sixteen read it at
        // its real parallel rate.  Measured split of a cold 70.19 GiB load with
        // one promoter: H2D copy 84.99 s, cudaMalloc 19.47 s, MADV_DONTNEED
        // 0.39 s.
        let mut handles = Vec::new();
        if sliced_promotion() {
            // One shared work list: whole dense tensors, then sliced tensors
            // one expert at a time (in file order, so layer by layer).  A
            // worker takes the next item off a shared cursor, and before each
            // one serves whatever a forward pass is waiting for.
            const RUN: usize = 4; // experts per background mapping
            let mut items: Vec<(usize, usize)> = Vec::new(); // (id, first expert or usize::MAX)
            for &id in &order {
                match &self.sliced[id] {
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
                            if !store.warm_fits(store.infos[id].nbytes) {
                                return;
                            }
                            if let Err(err) = store.device_ptr(id) {
                                eprintln!("[warmer] tensor {} failed: {err}", store.infos[id].name);
                            }
                        } else {
                            let sl = store.sliced[id].as_ref().expect("sliced");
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
            let front = Arc::clone(&front);
            let done = Arc::clone(&done);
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
                    front.fetch_max(i as u64, Ordering::Relaxed);
                    if store.is_resident(id) {
                        continue;
                    }
                    if !store.warm_fits(store.infos[id].nbytes) {
                        return;
                    }
                    if let Err(e) = store.device_ptr(id) {
                        eprintln!("[warmer] tensor {} failed: {e}", store.infos[id].name);
                    }
                    done.fetch_add(1, Ordering::Relaxed);
                }
            }));
        }

        // Prefetchers: touch the pages of tensors a bounded distance ahead of
        // the promoters, so the copy finds them in RAM.  The bound is what keeps
        // the double-counted memory small; see the doc comment.
        //
        // Not with staged promotion: its promoters issue their own 16 MiB reads
        // (and O_DIRECT ones never look in the page cache), so page-at-a-time
        // touching would only read everything twice.
        let prefetchers = if staged_promotion() { 0 } else { threads };
        for k in 0..prefetchers {
            let store = Arc::clone(self);
            let front = Arc::clone(&front);
            let order = order.clone();
            std::thread::spawn(move || {
                store.wait_for_warm_gate();
                for (i, &id) in order.iter().enumerate() {
                    if i % threads != k {
                        continue;
                    }
                    while (i as u64).saturating_sub(front.load(Ordering::Relaxed))
                        > prefetch as u64
                    {
                        if store.stopping() {
                            return;
                        }
                        std::thread::sleep(std::time::Duration::from_micros(200));
                    }
                    if !store.is_resident(id) {
                        store.prefault(id);
                    }
                }
            });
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
    /// cold load *slower* -- see that function's docs for the measurement.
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
    ///
    /// By default the row comes out of the page cache (the `mmap`), so a cold
    /// row faults a 4 KiB page in and the box spends whatever the kernel
    /// decides on caching rows it may never read again.
    ///
    /// `TENYAK_NGRAM_DIRECT=1` reads with `O_DIRECT` instead, which populates no
    /// page cache at all.  Measured with `ngdirect` (`O_DIRECT` + `io_uring`,
    /// the whole batch in flight): 0.156-0.177 ms/call at 16 rows against the
    /// `pread` path's 0.154 ms cold and 0.014 ms warm.  So the latency cost is
    /// ~0.14 ms/token (0.4% of a 32 ms step) and the win is that the table stops
    /// competing for the 121.6 GiB pool -- at 4 x 172032 the working set is
    /// ~26.3 GiB against ~21.7 GiB free, so this is what frees it.
    pub fn gather_ngram_row(&self, row: usize, dst: &mut [u8]) -> Result<(), String> {
        let t = self
            .ngram
            .as_ref()
            .ok_or_else(|| "no n-gram table".to_string())?;
        if row >= t.total_rows {
            return Err(format!("n-gram row {row} out of range {}", t.total_rows));
        }
        let (tid, off) = t.locate(row);
        if ngram_direct() {
            return self.gather_ngram_row_direct(tid, off, t.src_row_bytes, &t.decode, dst);
        }
        let src = &self.host_bytes(tid)[off..off + t.src_row_bytes];
        match &t.decode {
            None => dst.copy_from_slice(src),
            Some(lut) => {
                for (d, &q) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
                    *d = lut[q as usize].to_le_bytes();
                }
            }
        }
        Ok(())
    }

    /// `gather_ngram_row` with `O_DIRECT`: read the row off NVMe without
    /// touching the page cache.  `O_DIRECT` needs a 512-byte aligned offset and
    /// length, so the row (256 B) is read as 512 B into an aligned staging
    /// buffer and the row's bytes copied out of it.
    fn gather_ngram_row_direct(
        &self,
        tid: usize,
        off: usize,
        src_row_bytes: usize,
        decode: &Option<Arc<[u16; 256]>>,
        dst: &mut [u8],
    ) -> Result<(), String> {
        // `O_DIRECT` needs a 512-byte aligned offset and length.  A row is 256 B
        // and the shard tensors are not 256-byte aligned, so a row can start up
        // to 511 bytes into a block and straddle it -- read two blocks and take
        // the row out of the middle.
        const ALIGN: usize = 512;
        const READ: usize = 2 * ALIGN;
        let info = &self.infos[tid];
        let fd = self.shards[info.shard].dfd;
        if fd < 0 {
            return Err(format!("shard {} has no O_DIRECT descriptor", info.shard));
        }
        let abs = info.offset as u64 + off as u64;
        let lo = (abs / ALIGN as u64) * ALIGN as u64;
        let skip = (abs - lo) as usize;
        debug_assert!(skip + src_row_bytes <= READ, "row {skip}+{src_row_bytes} exceeds the {READ}-byte read");
        let mut buf = AlignedBuf::new(READ);
        let n = unsafe {
            libc::pread(fd, buf.as_mut_ptr() as *mut libc::c_void, READ, lo as libc::off_t)
        };
        // A read at the end of a shard returns short; that is fine as long as it
        // covered the row.
        if n < (skip + src_row_bytes) as isize {
            return Err(format!(
                "n-gram O_DIRECT read at {lo}: {n} bytes, need {} ({})",
                skip + src_row_bytes,
                std::io::Error::last_os_error()
            ));
        }
        let src = &buf.as_slice()[skip..skip + src_row_bytes];
        match decode {
            None => dst.copy_from_slice(src),
            Some(lut) => {
                for (d, &q) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
                    *d = lut[q as usize].to_le_bytes();
                }
            }
        }
        Ok(())
    }

    /// Gather many n-gram rows into `dst`, which must be `rows.len() *
    /// row_bytes` long.
    ///
    /// Each row is a 256-byte read at a uniformly random offset in a 38 GiB
    /// table, so a cold gather is a 4 KiB page fault per row and the cost is
    /// read *latency*, not bandwidth: one thread can only keep one read in
    /// flight.  Splitting the rows across threads therefore scales almost
    /// linearly until the NVMe queue is saturated.  `docs/DESIGN.md` §3.0
    /// measured 3.93 ms/token on one thread against 0.71 ms/token on eight.
    ///
    /// A small batch is gathered serially: spawning threads to read a handful
    /// of rows costs more than the reads.
    pub fn gather_ngram_rows(&self, rows: &[u32], dst: &mut [u8]) -> Result<(), String> {
        let t = self
            .ngram
            .as_ref()
            .ok_or_else(|| "no n-gram table".to_string())?;
        let row_bytes = t.row_bytes;
        if dst.len() != rows.len() * row_bytes {
            return Err(format!(
                "gather_ngram_rows: {} rows need {} bytes, got {}",
                rows.len(),
                rows.len() * row_bytes,
                dst.len()
            ));
        }
        for &r in rows {
            if r as usize >= t.total_rows {
                return Err(format!("n-gram row {r} out of range {}", t.total_rows));
            }
        }

        // Threads to use: enough to saturate the NVMe queue, but not so many
        // that they fight the GPU's own threads for the 20 cores.
        //
        // The divisor stays at 64: a decode token's 16 rows then gather on one
        // thread.  Fanning out is only worth it when the rows are cold, and the
        // table is warm in normal operation -- measured at 1 stream, divisor 8
        // costs **2.5% of decode** (33.5 vs 32.5 ms/token) because spawning a
        // `thread::scope` for 16 rows costs more than the reads.  A cold table is
        // 1.38x faster with divisor 8, but a per-call coldness probe measured
        // worse than either (34.7 ms/token), so the simple rule wins.
        //
        // (An earlier comment here quoted 25.8x / 14.8x / 37.6x speedups from
        // `gathertiming`.  Those are retracted -- see docs/BENCH.md #34.)
        //
        // `TENYAK_NGRAM_MIN_ROWS_PER_THREAD` A/Bs it; set it to 8 for a workload
        // whose table genuinely does not fit in page cache.
        let per_thread = std::env::var("TENYAK_NGRAM_MIN_ROWS_PER_THREAD")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(64)
            .max(1);
        let threads = ngram_gather_threads().min(rows.len() / per_thread).max(1);
        if threads <= 1 {
            for (i, &r) in rows.iter().enumerate() {
                self.gather_ngram_row(r as usize, &mut dst[i * row_bytes..(i + 1) * row_bytes])?;
            }
            return Ok(());
        }

        let per = rows.len().div_ceil(threads);
        let err: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
        std::thread::scope(|scope| {
            let mut rest: &mut [u8] = dst;
            for chunk in rows.chunks(per) {
                let (head, tail) = rest.split_at_mut(chunk.len() * row_bytes);
                rest = tail;
                let err_ref = &err;
                scope.spawn(move || {
                    for (i, &r) in chunk.iter().enumerate() {
                        if let Err(e) = self
                            .gather_ngram_row(r as usize, &mut head[i * row_bytes..(i + 1) * row_bytes])
                        {
                            if let Ok(mut slot) = err_ref.lock() {
                                if slot.is_none() {
                                    *slot = Some(e);
                                }
                            }
                            return;
                        }
                    }
                });
            }
        });
        match err.into_inner() {
            Ok(Some(e)) => Err(e),
            _ => Ok(()),
        }
    }

    /// Fault a tensor's pages into the page cache so a later copy to device
    /// memory reads from RAM instead of the disk.
    ///
    /// This deliberately *touches* one byte per page rather than issuing
    /// `MADV_WILLNEED`.  Measured on a cold 67.7 GiB load, `MADV_WILLNEED` on
    /// eight threads moved the first-chunk time only from 100.1 s to 89.0 s,
    /// while the same disk reads 10.78 GB/s with sixteen threads doing real
    /// reads.  `MADV_WILLNEED` queues readahead that the kernel then throttles;
    /// a touch cannot be dropped, so it gets the disk's actual parallel
    /// bandwidth.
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
    ///
    /// This is what lets a long prefill overlap its n-gram disk reads with its
    /// GPU compute: the caller issues this for chunk *i+1* while chunk *i* is
    /// still running, so by the time the gather happens the pages are already
    /// in the page cache and the faults are minor instead of major.
    ///
    /// The rows are `MADV_RANDOM` (see the module docs), which suppresses the
    /// kernel's own speculative readahead but not an explicit `MADV_WILLNEED`,
    /// so this asks for exactly the pages that will be needed and nothing else.
    pub fn prefault_ngram_rows(&self, rows: &[u32]) {
        let Some(t) = self.ngram.as_ref() else { return };
        let ps = page_size();
        let threads = ngram_gather_threads().min(rows.len() / 256).max(1);
        let per = rows.len().div_ceil(threads);
        // Absolute address of each n-gram shard's first byte, indexed by the
        // shard number `NgramTable::locate` returns.
        let shard_base: Vec<usize> = t
            .tensor_ids
            .iter()
            .map(|&tid| {
                let i = &self.infos[tid];
                self.shards[i.shard].mmap.as_ptr() as usize + i.offset
            })
            .collect();
        std::thread::scope(|scope| {
            for chunk in rows.chunks(per) {
                let shard_base = &shard_base;
                scope.spawn(move || {
                    for &r in chunk {
                        let row = r as usize;
                        if row >= t.total_rows {
                            continue;
                        }
                        let at = shard_base[row / t.rows_per_shard]
                            + (row % t.rows_per_shard) * t.src_row_bytes;
                        let start = at & !(ps - 1);
                        unsafe {
                            libc::madvise(start as *mut c_void, ps, libc::MADV_WILLNEED);
                        }
                    }
                });
            }
        });
    }

    pub fn total_bytes(&self) -> u64 {
        self.infos.iter().map(|i| i.nbytes as u64).sum()
    }

    pub fn total_params(&self) -> u64 {
        self.infos.iter().map(|i| i.elems() as u64).sum()
    }
}
