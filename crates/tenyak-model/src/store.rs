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
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use memmap2::{Mmap, MmapOptions};
use tenyak_cuda::{memcpy_async, DeviceBuf, PinnedBuf, Stream, MEMCPY_HOST_TO_DEVICE};

use crate::safetensors::{Dtype, ShardHeader};

#[derive(Debug)]
pub struct TensorInfo {
    pub id: usize,
    pub name: String,
    pub shard: usize,
    /// Absolute byte offset within the shard file.
    pub offset: usize,
    pub nbytes: usize,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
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
    pub row_bytes: usize,
}

impl NgramTable {
    /// (tensor id, byte offset inside that tensor) for a global row index.
    pub fn locate(&self, row: usize) -> (usize, usize) {
        let shard = row / self.rows_per_shard;
        let within = row % self.rows_per_shard;
        (self.tensor_ids[shard], within * self.row_bytes)
    }
}

/// Decrements `warm_running` however a promoter thread exits.
struct WarmGuard(Arc<ModelStore>);
impl Drop for WarmGuard {
    fn drop(&mut self) {
        self.0.warm_running.fetch_sub(1, Ordering::AcqRel);
    }
}

pub struct ModelStore {
    pub dir: PathBuf,
    pub shards: Vec<Shard>,
    pub infos: Vec<TensorInfo>,
    pub index: HashMap<String, usize>,
    pub ngram: Option<NgramTable>,
    resident: Vec<OnceLock<DeviceBuf>>,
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
}

/// Per-thread staging for weight promotion: two pinned buffers, each with its
/// own non-blocking stream, so one chunk's host-to-device DMA overlaps the
/// `pread` of the next.
struct Stage {
    buf: [PinnedBuf; 2],
    streams: [Stream; 2],
}

const STAGE_BYTES: usize = 16 << 20;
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

        let resident = (0..infos.len()).map(|_| OnceLock::new()).collect();
        let promoting = (0..infos.len()).map(|_| std::sync::Mutex::new(())).collect();
        let ngram = Self::find_ngram_table(&infos, &index);

        let store = Self {
            dir: dir.to_path_buf(),
            shards,
            infos,
            index,
            ngram,
            resident,
            promoting,
            stream: Stream::new().map_err(|e| format!("cuda stream: {e}"))?,
            warmed_bytes: AtomicU64::new(0),
            warmed_tensors: AtomicU64::new(0),
            promote_ns: AtomicU64::new(0),
            promote_malloc_ns: AtomicU64::new(0),
            promote_copy_ns: AtomicU64::new(0),
            promote_drop_ns: AtomicU64::new(0),
            warm_gate: Arc::new(AtomicBool::new(false)),
            warm_running: AtomicUsize::new(0),
            warm_budget: AtomicU64::new(u64::MAX),
            warm_halted: AtomicBool::new(false),
        };
        store.mark_ngram_random();
        Ok(store)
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
                .filter(|(name, _)| prefix.map_or(true, |p| name.starts_with(p)))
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
    ) -> Option<NgramTable> {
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
            return None;
        }
        ids.sort();
        let tensor_ids: Vec<usize> = ids.iter().map(|(_, id)| *id).collect();
        let first = &infos[tensor_ids[0]];
        let rows_per_shard = first.shape[0];
        let dim = first.shape[1];
        Some(NgramTable {
            total_rows: rows_per_shard * tensor_ids.len(),
            tensor_ids,
            rows_per_shard,
            dim,
            row_bytes: dim * first.dtype.bytes(),
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&id| &self.infos[id])
    }

    pub fn require(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensor(name)
            .ok_or_else(|| format!("tensor not found: {name}"))
    }

    /// Raw bytes as they sit in the page cache.
    pub fn host_bytes(&self, id: usize) -> &[u8] {
        let i = &self.infos[id];
        &self.shards[i.shard].mmap[i.offset..i.offset + i.nbytes]
    }

    pub fn is_resident(&self, id: usize) -> bool {
        self.resident[id].get().is_some()
    }

    pub fn resident_bytes(&self) -> u64 {
        self.warmed_bytes.load(Ordering::Relaxed)
    }

    /// Device pointer for a tensor, copying it into device memory on first use.
    pub fn device_ptr(&self, id: usize) -> Result<*mut c_void, String> {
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
            self.staged_copy(id, &buf)?;
        } else {
            buf.copy_from_host(self.host_bytes(id))
                .map_err(|e| format!("H2D {}: {e}", info.name))?;
            self.stream
                .sync()
                .map_err(|e| format!("stream sync: {e}"))?;
        }
        let t_copy = t1.elapsed();
        let t2 = std::time::Instant::now();
        // The device copy is now authoritative; let the kernel reclaim the
        // page-cache pages so we do not pay for the weights twice.
        self.drop_source_pages(id);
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

    /// Fraction of tensor `id`'s pages in the page cache (`mincore` on the
    /// mapping).
    fn cached_fraction(&self, id: usize) -> f64 {
        let info = &self.infos[id];
        let ps = page_size();
        let base = self.shards[info.shard].mmap.as_ptr() as usize;
        let start = (base + info.offset) & !(ps - 1);
        let end = (base + info.offset + info.nbytes + ps - 1) & !(ps - 1);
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
    fn staged_copy(&self, id: usize, dst: &DeviceBuf) -> Result<(), String> {
        let info = &self.infos[id];
        let shard = &self.shards[info.shard];
        let cached = self.cached_fraction(id);
        let direct = staging() == Staging::Direct && shard.dfd >= 0 && cached < 0.5;
        let fd = if direct { shard.dfd } else { shard.fd };
        STAGE.with(|cell| -> Result<(), String> {
            let mut st = cell.borrow_mut();
            if st.is_none() {
                let mk = || PinnedBuf::new(STAGE_BYTES + 2 * DIRECT_ALIGN).map_err(|e| format!("staging buffer: {e}"));
                let ms = || Stream::new_nonblocking().map_err(|e| format!("staging stream: {e}"));
                *st = Some(Stage { buf: [mk()?, mk()?], streams: [ms()?, ms()?] });
            }
            let stage = st.as_ref().unwrap();
            let mut off = 0usize;
            let mut k = 0usize;
            while off < info.nbytes {
                let len = STAGE_BYTES.min(info.nbytes - off);
                let b = k & 1;
                // the DMA that last used this buffer must be done before refilling it
                stage.streams[b].sync().map_err(|e| format!("staging sync: {e}"))?;
                let host = stage.buf[b].host_ptr() as *mut u8;
                // the file range to read: exact when buffered, widened to whole
                // blocks when direct (the DMA then starts `head` bytes in)
                let want0 = info.offset + off;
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
                            "read {}: {}",
                            info.name,
                            if r == 0 { "unexpected EOF".to_string() } else { std::io::Error::last_os_error().to_string() }
                        ));
                    }
                    got += r as usize;
                }
                let d = unsafe { (dst.as_ptr() as *mut u8).add(off) } as *mut c_void;
                let src = unsafe { host.add(head) } as *const c_void;
                memcpy_async(d, src, len, MEMCPY_HOST_TO_DEVICE, &stage.streams[b])
                    .map_err(|e| format!("H2D {}: {e}", info.name))?;
                off += len;
                k += 1;
            }
            for s in &stage.streams {
                s.sync().map_err(|e| format!("staging sync: {e}"))?;
            }
            Ok(())
        })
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
    fn drop_source_pages(&self, id: usize) {
        let info = &self.infos[id];
        let ps = page_size();
        let shard = &self.shards[info.shard];
        let start = info.offset & !(ps - 1);
        let end = (info.offset + info.nbytes + ps - 1) & !(ps - 1);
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

    /// Ids in the order the warmer should promote them: dense weights first
    /// (they are needed by every token), then experts, file-sequentially within
    /// each class. The n-gram table is excluded — it is never copied.
    pub fn warm_order(&self) -> Vec<usize> {
        let mut ids: Vec<usize> = self
            .infos
            .iter()
            .filter(|i| !i.is_ngram())
            .map(|i| i.id)
            .collect();
        ids.sort_by_key(|&id| {
            let i = &self.infos[id];
            (i.is_expert() as u8, i.shard, i.offset)
        });
        ids
    }

    pub fn warmable_bytes(&self) -> u64 {
        self.infos
            .iter()
            .filter(|i| !i.is_ngram())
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

    /// Whether a background promoter may still issue CUDA calls.
    pub fn warming(&self) -> bool {
        self.warm_running.load(Ordering::Acquire) > 0
    }

    fn wait_for_warm_gate(&self) {
        while !self.warm_gate.load(Ordering::Acquire) {
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    /// Promote tensors in the background. Returns a handle; the thread exits
    /// when everything warmable is resident.
    pub fn spawn_warmer(self: &Arc<Self>) -> std::thread::JoinHandle<()> {
        let store = Arc::clone(self);
        self.warm_running.fetch_add(1, Ordering::AcqRel);
        std::thread::spawn(move || {
            let _running = WarmGuard(Arc::clone(&store));
            store.wait_for_warm_gate();
            for id in store.warm_order() {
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
        for k in 0..threads {
            let store = Arc::clone(self);
            let front = Arc::clone(&front);
            let done = Arc::clone(&done);
            let order = order.clone();
            self.warm_running.fetch_add(1, Ordering::AcqRel);
            handles.push(std::thread::spawn(move || {
                let _running = WarmGuard(Arc::clone(&store));
                store.wait_for_warm_gate();
                for (i, &id) in order.iter().enumerate() {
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

    /// Copy one n-gram row out of the page cache into `dst`.
    /// `dst` must be `row_bytes` long. Touching a cold row faults it in.
    pub fn gather_ngram_row(&self, row: usize, dst: &mut [u8]) -> Result<(), String> {
        let t = self
            .ngram
            .as_ref()
            .ok_or_else(|| "no n-gram table".to_string())?;
        if row >= t.total_rows {
            return Err(format!("n-gram row {row} out of range {}", t.total_rows));
        }
        let (tid, off) = t.locate(row);
        let src = self.host_bytes(tid);
        dst.copy_from_slice(&src[off..off + t.row_bytes]);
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
        let threads = ngram_gather_threads().min(rows.len() / 64).max(1);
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
        let _i = &self.infos[id];
        let ps = page_size();
        let bytes = self.host_bytes(id);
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
                            + (row % t.rows_per_shard) * t.row_bytes;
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
