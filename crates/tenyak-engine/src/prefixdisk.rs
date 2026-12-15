//! O_DIRECT disk spill tier for the prefix store (issue #41).
//!
//! Keeps thousands of conversations warm on NVMe without touching the OS page
//! cache (which the n-gram embedding table relies on — every GiB pushed through
//! buffered I/O evicts n-gram pages at +0.103 ms/token permanently).
//!
//! # Layout (one file per entry: `entry-<uid:016x>.tpx`)
//!
//! Every region is 4 KiB-aligned (`DIRECT_ALIGN = 4096`) and padded with zeros:
//!
//! ```text
//! [0 .. header_region_bytes)    Header (magic + fingerprint + metadata + chunk checksums),
//!                               written and fsync'd LAST so any torn write is caught.
//! [range_0.file_offset ..)      Positional range 0 (Engine::store_ranges order), 4 KiB-aligned
//! ...
//! [range_{R-1}.file_offset ..)  Positional range R-1
//! [point_0.state_offset ..)     Running-state snapshot for point 0, 4 KiB-aligned
//! ...
//! [point_{P-1}.state_offset ..) Running-state snapshot for point P-1
//! ```
//!
//! Each range and each point state is checksummed with FNV-1a in 256 KiB
//! (`CHECKSUM_CHUNK`) blocks.  Restoring a shallower point `pos < len` reads
//! only the touched prefix of each range (up to the end of its last touched
//! chunk) and only the selected point's state, verifying every byte read before
//! committing it to the slot.
//!
//! # Concurrency and ordering
//!
//! * A fixed `PinnedRing` of `4 × slot_bytes` (256 MiB in production; 16 MiB
//!   when `budget < 512 MiB` for tiny-model checks) is shared by the single
//!   background writer thread and the 2–3 parallel restore reader threads.
//! * **Two-tier spill (from L1 RAM arena):** `Store` records a CUDA `Event` on
//!   `engine.stream` and pins the L1 entry's blocks until the writer thread
//!   reports completion.  The writer thread runs `copy_stream.wait_event(&ev)`,
//!   copies extents D2H into a `PinnedBuf`, syncs the chunk event, computes
//!   FNV-1a checksums on CPU, `pwrite`s `O_DIRECT`, and finally writes +
//!   `fsync`s the header at offset 0.  `engine.stream` never stalls.
//! * **Direct spill (L1 = 0 GiB, from a slot):** D2H is enqueued directly on
//!   `engine.stream` into `PinnedRing` slots with a CUDA `Event` per chunk, so
//!   any later forward overwriting the slot is stream-ordered after the D2H.
//! * **Restore:** 2–3 scoped reader threads `pread` `O_DIRECT` into
//!   `PinnedRing`, verify every chunk checksum on CPU, and hand verified
//!   buffers to the engine thread for H2D on `engine.stream`.
//! * **No buffered fallback:** every open passes `O_DIRECT`; every pointer,
//!   offset and length is checked for 4 KiB alignment before the syscall.

use std::collections::VecDeque;
use std::ffi::CString;
use std::fs;
use std::os::raw::c_void;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::RawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{SystemTime, UNIX_EPOCH};

use tenyak_cuda::{memcpy_async, Event, PinnedBuf, Stream, MEMCPY_DEVICE_TO_HOST, MEMCPY_HOST_TO_DEVICE};

use crate::fingerprint::{path_knob_names, with_build_identity, BuildIdentity, LtChain};
use crate::forward::Engine;
use crate::prefix::{CachePoint, IdentityTweak};
use crate::prefixstore::{Part, Restored};

/// Required alignment for `O_DIRECT` buffers, file offsets, and transfer sizes.
pub const DIRECT_ALIGN: usize = 4096;

/// Staging ring depth (`4 × 64 MiB = 256 MiB` in production).
pub const RING_SLOTS: usize = 4;

/// Production staging slot size (64 MiB).
pub const RING_SLOT_BYTES: usize = 64 << 20;

/// Compact staging slot size for small test budgets (< 512 MiB).
const SMALL_RING_SLOT_BYTES: usize = 4 << 20;

/// Checksum granularity (256 KiB = 64 × 4 KiB pages).
pub const CHECKSUM_CHUNK: usize = 256 << 10;

/// Parallel `O_DIRECT` reader threads on restore (matches #41's 2–3 thread design).
pub const READ_THREADS: usize = 3;

/// Default TTL for on-disk entries: 7 days.
pub const DEFAULT_TTL_SECS: u64 = 7 * 24 * 3600;

/// Default disk tier budget when `--prefix-store-dir` is set without `--prefix-store-gb`: 64 GiB.
pub const DEFAULT_DISK_BYTES: u64 = 64u64 << 30;

const MAGIC: [u8; 8] = *b"TYPFX001";
pub(crate) const FORMAT_VERSION: u32 = 3;
const FIXED_HEADER_LEN: usize = 224;
const CHECKSUM_FIELD_OFF: usize = 216;
/// A v2 header's `fingerprint` field: #98's model digest.
const V2_FINGERPRINT_OFF: usize = 24;
const V2_FINGERPRINT_END: usize = 56;
/// The directory lock every open tier holds (shared) and a prune takes
/// exclusively.  It is not an `entry-*.tpx`, so the scan ignores it, and it is
/// never unlinked.
const LOCK_FILE: &str = ".tenyak-prefix-store.lock";

/// Statistics for the disk spill tier.
#[derive(Clone, Copy, Debug, Default)]
pub struct DiskStats {
    pub enabled: bool,
    pub used_bytes: u64,
    pub budget_bytes: u64,
    pub entries: u64,
    pub points: u64,
    pub writes: u64,
    pub hits: u64,
    pub hit_tokens: u64,
    pub evictions: u64,
    pub expired: u64,
    pub corrupt: u64,
    pub skipped: u64,
    pub fingerprint_mismatches: u64,
    /// Entries of this model written by another build or numerics: kept on
    /// disk, never indexed, outside `budget_bytes`.
    pub stale: u64,
    pub stale_bytes: u64,
    /// Stale entries `--prefix-store-prune` unlinked.
    pub pruned: u64,
    pub pruned_bytes: u64,
}

/// How `DiskTier::new` opens a directory.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct DiskOpts {
    /// Restore entries of other kernels and epochs, and tag what this process
    /// writes so no normal run ever restores it.
    pub trust_build: bool,
    /// Delete this model's stale entries, under the exclusive directory lock.
    pub prune: bool,
    /// A check control: open as if this were another build.
    pub tweak: Option<IdentityTweak>,
}

/// One positional range stored on disk.
#[derive(Clone, Debug)]
pub(crate) struct DiskRange {
    pub file_offset: u64,
    pub exact_len: u64,
    pub padded_len: u64,
    pub chunk_checksums: Vec<u64>,
}

/// One resume point stored on disk.
#[derive(Clone, Debug)]
pub(crate) struct DiskPoint {
    pub pos: usize,
    pub kind: CachePoint,
    pub mtp_rows: usize,
    pub head_next: Option<u32>,
    pub point_meta: Vec<u8>,
    pub stamp: u64,
    pub state_offset: u64,
    pub state_len: u64,
    pub state_padded: u64,
    pub chunk_checksums: Vec<u64>,
}

/// Metadata kept in host RAM for one valid on-disk entry.
#[derive(Clone, Debug)]
pub(crate) struct DiskEntry {
    pub uid: u64,
    pub path: PathBuf,
    pub file_bytes: u64,
    pub created_unix: u64,
    pub stamp: u64,
    pub tokens: Vec<u32>,
    pub calls: Vec<usize>,
    pub head_rows: usize,
    pub snap_bytes: usize,
    pub ranges: Vec<DiskRange>,
    pub points: Vec<DiskPoint>,
}

/// Outcome of a restore attempt from disk.
#[derive(Debug)]
pub(crate) enum RestoreError {
    /// Entry was torn, corrupted, mismatched, expired, or vanished on disk.
    /// Already removed from the disk index and unlinked; caller may fall back
    /// cleanly to cold prefill.
    Corrupt(String),
    /// Device/CUDA error (non-recoverable for this step).
    Fatal(String),
}

/// A device pointer + byte length pair representing a contiguous device slice.
/// `Send` wrapper for device pointers whose lifetime is pinned by the caller
/// until the spill completion message returns.
#[derive(Clone, Copy)]
pub(crate) struct DevSlice {
    pub ptr: usize,
    pub len: usize,
}

/// Point metadata + device extents for an asynchronous spill from L1 RAM.
pub(crate) struct SpillPointDesc {
    pub pos: usize,
    pub kind: CachePoint,
    pub mtp_rows: usize,
    pub head_next: Option<u32>,
    pub point_meta: Vec<u8>,
    pub stamp: u64,
    pub extents: Vec<DevSlice>,
}

/// An asynchronous L1 -> L2 spill job executed by the background writer thread.
pub(crate) struct ExtentsSpillJob {
    pub uid: u64,
    pub tokens: Vec<u32>,
    pub calls: Vec<usize>,
    pub head_rows: usize,
    pub snap_bytes: usize,
    pub sizes: Vec<usize>,
    pub stamp: u64,
    /// Per-range device extents in `Engine::store_ranges` order.
    pub ranges: Vec<Vec<DevSlice>>,
    pub points: Vec<SpillPointDesc>,
    /// Recorded on `engine.stream` right after the L1 D2D writes finished.
    pub ready_event: Event,
    /// The pick chain's head when the spill was queued (#99).
    pub lt_count: u64,
    pub lt_chain: [u8; 32],
}

/// Point metadata + device slices for a direct slot -> L2 spill (L1 = 0 mode).
pub(crate) struct DirectPointDesc {
    pub pos: usize,
    pub kind: CachePoint,
    pub mtp_rows: usize,
    pub head_next: Option<u32>,
    pub point_meta: Vec<u8>,
    pub stamp: u64,
    pub pieces: Vec<DevSlice>,
}

/// Notification returned from the writer thread once a spill finishes.
pub(crate) struct SpillFinished {
    pub uid: u64,
    pub result: Result<DiskEntry, String>,
}

// ------------------------------------------------------------------ alignment & hashing

#[inline]
pub const fn align_up(n: usize, align: usize) -> usize {
    (n + align - 1) & !(align - 1)
}

#[inline]
pub const fn align_up_u64(n: u64, align: u64) -> u64 {
    (n + align - 1) & !(align - 1)
}

const FNV_OFFSET: u64 = 0xcbf29ce484222325;
const FNV_PRIME: u64 = 0x100000001b3;

/// Fast 4-lane word-striped FNV-1a (processes 32 bytes/iter as 4 independent
/// u64 FNV-1a lanes, then folds the lanes and any trailing bytes). Saturates
/// host memory bandwidth instead of stalling on a 1-byte serial mul chain,
/// while remaining sensitive to every single-bit flip at every byte offset.
#[inline]
fn fnv1a_bytes(data: &[u8]) -> u64 {
    let mut h0 = FNV_OFFSET ^ 0x9e3779b97f4a7c15;
    let mut h1 = FNV_OFFSET ^ 0xbf58476d1ce4e5b9;
    let mut h2 = FNV_OFFSET ^ 0x94d049bb133111eb;
    let mut h3 = FNV_OFFSET;

    let (chunks, rem) = data.as_chunks::<32>();
    for c in chunks {
        let w0 = u64::from_le_bytes(c[0..8].try_into().unwrap());
        let w1 = u64::from_le_bytes(c[8..16].try_into().unwrap());
        let w2 = u64::from_le_bytes(c[16..24].try_into().unwrap());
        let w3 = u64::from_le_bytes(c[24..32].try_into().unwrap());
        h0 = (h0 ^ w0).wrapping_mul(FNV_PRIME);
        h1 = (h1 ^ w1).wrapping_mul(FNV_PRIME);
        h2 = (h2 ^ w2).wrapping_mul(FNV_PRIME);
        h3 = (h3 ^ w3).wrapping_mul(FNV_PRIME);
    }
    let mut h = FNV_OFFSET;
    for lane in [h0, h1, h2, h3] {
        h = (h ^ lane).wrapping_mul(FNV_PRIME);
    }
    for &b in rem {
        h = (h ^ b as u64).wrapping_mul(FNV_PRIME);
    }
    h = (h ^ data.len() as u64).wrapping_mul(FNV_PRIME);
    h
}

/// Compute chunk checksums (FNV-1a per `CHECKSUM_CHUNK`) over a padded buffer.
fn hash_chunks(buf: &[u8]) -> Vec<u64> {
    if buf.is_empty() {
        return Vec::new();
    }
    buf.chunks(CHECKSUM_CHUNK).map(fnv1a_bytes).collect()
}
fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Compute a 256-bit fingerprint identifying the exact model checkpoint,
/// weight format, KV dtype/layout, and active drafter state: the model digest
/// `M` every entry's identity is built on.
pub(crate) fn model_digest(engine: &Engine) -> [u8; 32] {
    engine.prefix_fingerprint()
}

// ------------------------------------------------------------------ identity (#99)

/// What an entry's header says about who wrote it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct HeaderIdent {
    /// `Engine::prefix_fingerprint()`: the model, KV geometry and drafter.
    pub model_fp: [u8; 32],
    /// `with_build_identity(M, id, trust)` of the writing process.
    pub fingerprint: [u8; 32],
    /// `with_build_identity(M, id, true)`.
    pub trust_fp: [u8; 32],
    /// How many cuBLASLt picks the writer held at spill time, and their chain.
    pub lt_count: u64,
    pub lt_chain: [u8; 32],
}

/// This process's identity, built once in [`DiskTier::new`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StoreIdentity {
    pub model: [u8; 32],
    /// `with_build_identity(M, id, false)`.
    pub full: [u8; 32],
    /// `with_build_identity(M, id, true)`.
    pub trusted: [u8; 32],
    pub trust: bool,
}

/// The static parts the writer thread needs.  A trust-mode process writes
/// `trusted` in `fingerprint`, so no normal run -- the same build's included --
/// ever restores what it wrote.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WriterIdentity {
    fingerprint: [u8; 32],
    model_fp: [u8; 32],
    trust_fp: [u8; 32],
}

/// What a reader may do with an entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Reusable.
    Ours,
    /// Another model, KV format or drafter (or a layout this build cannot
    /// read): kept, never indexed, never pruned.
    Foreign,
    /// This model's, but from another build, numerics or pick table: kept,
    /// never indexed, never restored; only `--prefix-store-prune` deletes it.
    Stale,
}

/// The whole identity decision, pure (CPU unit-testable).
pub(crate) fn verdict(h: &HeaderIdent, me: &StoreIdentity, lt: &LtChain) -> Verdict {
    if h.model_fp != me.model {
        return Verdict::Foreign;
    }
    if if me.trust { h.trust_fp != me.trusted } else { h.fingerprint != me.full } {
        return Verdict::Stale;
    }
    if !lt.matches(h.lt_count, &h.lt_chain) {
        return Verdict::Stale;
    }
    Verdict::Ours
}

/// Why a header cannot be decoded as this build's layout.
#[derive(Debug)]
pub(crate) enum HeaderErr {
    Corrupt(String),
    /// An older layout.  `v2_model` is #98's model digest (bytes 24..56) when
    /// the file is a v2 one: equal to this model means stale, anything else
    /// means another model's entry.
    Older { ver: u32, v2_model: Option<[u8; 32]>, file_bytes: u64 },
    /// A layout from the future: kept, never pruned.
    Newer(u32),
}

/// An older layout is this model's own pre-#99 entry (stale) when its v2
/// fingerprint is the model digest; anything else is another model's.
fn older_is_stale(v2_model: Option<[u8; 32]>, me: &StoreIdentity) -> bool {
    v2_model == Some(me.model)
}

/// `flock(2)`, retrying on `EINTR`.
fn flock(file: &fs::File, op: libc::c_int) -> std::io::Result<()> {
    use std::os::unix::io::AsRawFd;
    loop {
        if unsafe { libc::flock(file.as_raw_fd(), op) } == 0 {
            return Ok(());
        }
        let err = std::io::Error::last_os_error();
        if err.kind() != std::io::ErrorKind::Interrupted {
            return Err(err);
        }
    }
}

/// `DIR/.tenyak-prefix-store.lock`: `O_RDWR | O_CREAT` (Rust adds
/// `O_CLOEXEC`), 0 bytes, never read and never unlinked.
fn open_dir_lock(dir: &Path) -> Result<fs::File, String> {
    let p = dir.join(LOCK_FILE);
    fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false) // an existing lock file is opened as it is, never emptied
        .open(&p)
        .map_err(|e| format!("prefix disk: open {}: {e}", p.display()))
}

// ------------------------------------------------------------------ strict O_DIRECT I/O

struct DirectFd(RawFd);

impl DirectFd {
    fn open_write(path: &Path) -> Result<Self, String> {
        let c = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| format!("prefix disk: invalid path {:?}", path))?;
        let flags = libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC | libc::O_DIRECT;
        let fd = unsafe { libc::open(c.as_ptr(), flags, 0o644) };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            return Err(format!("prefix disk: open(O_WRONLY|O_DIRECT) {}: {err}", path.display()));
        }
        Ok(Self(fd))
    }

    fn open_read(path: &Path) -> Result<Self, std::io::Error> {
        let c = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid path"))?;
        let flags = libc::O_RDONLY | libc::O_DIRECT;
        let fd = unsafe { libc::open(c.as_ptr(), flags) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self(fd))
    }

    fn raw(&self) -> RawFd {
        self.0
    }

    fn file_len(&self) -> Result<u64, std::io::Error> {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::fstat(self.0, &mut st) };
        if rc < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(st.st_size.max(0) as u64)
    }

    fn fdatasync(&self) -> Result<(), String> {
        let rc = unsafe { libc::fdatasync(self.0) };
        if rc < 0 {
            return Err(format!("prefix disk: fdatasync: {}", std::io::Error::last_os_error()));
        }
        Ok(())
    }

    fn fsync(&self) -> Result<(), String> {
        let rc = unsafe { libc::fsync(self.0) };
        if rc < 0 {
            return Err(format!("prefix disk: fsync: {}", std::io::Error::last_os_error()));
        }
        Ok(())
    }
}

impl Drop for DirectFd {
    fn drop(&mut self) {
        unsafe { libc::close(self.0) };
    }
}

fn check_direct_alignment(ptr: *const u8, len: usize, offset: u64) -> Result<(), String> {
    if !(ptr as usize).is_multiple_of(DIRECT_ALIGN) {
        return Err(format!(
            "prefix disk: O_DIRECT buffer {:p} is not {DIRECT_ALIGN}-byte aligned",
            ptr
        ));
    }
    if !len.is_multiple_of(DIRECT_ALIGN) {
        return Err(format!(
            "prefix disk: O_DIRECT length {len} is not a multiple of {DIRECT_ALIGN}"
        ));
    }
    if !(offset as usize).is_multiple_of(DIRECT_ALIGN) {
        return Err(format!(
            "prefix disk: O_DIRECT offset {offset} is not a multiple of {DIRECT_ALIGN}"
        ));
    }
    Ok(())
}

fn pwrite_all_direct(fd: RawFd, buf: *const u8, len: usize, offset: u64) -> Result<(), String> {
    check_direct_alignment(buf, len, offset)?;
    let mut done = 0usize;
    while done < len {
        let n = unsafe {
            libc::pwrite(
                fd,
                buf.add(done) as *const c_void,
                len - done,
                (offset + done as u64) as libc::off_t,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(format!("prefix disk: pwrite(O_DIRECT) at {}: {err}", offset + done as u64));
        }
        if n == 0 {
            return Err("prefix disk: pwrite(O_DIRECT) returned 0".into());
        }
        done += n as usize;
    }
    Ok(())
}

fn pread_all_direct(fd: RawFd, buf: *mut u8, len: usize, offset: u64) -> Result<(), String> {
    check_direct_alignment(buf as *const u8, len, offset)?;
    let mut done = 0usize;
    while done < len {
        let n = unsafe {
            libc::pread(
                fd,
                buf.add(done) as *mut c_void,
                len - done,
                (offset + done as u64) as libc::off_t,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(format!("prefix disk: pread(O_DIRECT) at {}: {err}", offset + done as u64));
        }
        if n == 0 {
            return Err(format!(
                "prefix disk: unexpected EOF reading {len} bytes at {offset} (got {done})"
            ));
        }
        done += n as usize;
    }
    Ok(())
}

// ------------------------------------------------------------------ pinned staging ring

struct PinnedRing {
    slots: Vec<PinnedBuf>,
    slot_bytes: usize,
    free: Mutex<VecDeque<usize>>,
    cv: Condvar,
}

impl PinnedRing {
    /// The rows [`Self::new`] allocates, in allocation order: one aligned
    /// pinned staging slot per ring position.
    fn specs(count: usize, slot_bytes: usize) -> tenyak_cuda::bufspec::BufTable {
        let rows: Vec<tenyak_cuda::bufspec::BufRow> = (0..count)
            .map(|i| tenyak_cuda::bufspec::BufRow::pinned_at("staging", i, slot_bytes))
            .collect();
        tenyak_cuda::bufspec::BufTable::from_rows("prefix disk ring", rows)
    }

    fn new(count: usize, slot_bytes: usize) -> Result<Arc<Self>, String> {
        if !slot_bytes.is_multiple_of(DIRECT_ALIGN) || !slot_bytes.is_multiple_of(CHECKSUM_CHUNK) {
            return Err(format!("prefix disk: ring slot size {slot_bytes} must be aligned to {CHECKSUM_CHUNK}"));
        }
        let table = Self::specs(count, slot_bytes);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let mut slots = Vec::with_capacity(count);
        for i in 0..count {
            let buf = cur.alloc_pinned("staging", Some(i)).map_err(|e| match e {
                tenyak_cuda::bufspec::BufAllocError::Cuda { row, code } => format!(
                    "prefix disk: pinned staging slot {i} ({} B): cuda {code}",
                    row.spec.bytes
                ),
                other => other.to_string(),
            })?;
            if !(buf.host_ptr() as usize).is_multiple_of(DIRECT_ALIGN) {
                return Err(format!(
                    "prefix disk: pinned staging slot {i} ({:p}) is not {DIRECT_ALIGN}-byte aligned",
                    buf.host_ptr()
                ));
            }
            slots.push(buf);
        }
        cur.finish().map_err(|e| e.to_string())?;
        // the observations come from the live slots alone: a slot the table
        // does not know about is drift, not a truncated zip (a pinned buffer
        // always owns its bytes)
        let observed: Vec<tenyak_cuda::bufspec::BufObservation> = slots
            .iter()
            .enumerate()
            .map(|(i, buf)| {
                tenyak_cuda::bufspec::observe(
                    "staging",
                    Some(i),
                    tenyak_cuda::bufspec::BufBacking::Pinned,
                    buf.bytes(),
                    buf.host_ptr() as *mut std::os::raw::c_void,
                    true,
                    None,
                )
            })
            .collect();
        tenyak_cuda::bufspec::check_drift("prefix disk ring", table.rows(), &observed)
            .map_err(|e| e.to_string())?;
        Ok(Arc::new(Self {
            slots,
            slot_bytes,
            free: Mutex::new((0..count).collect()),
            cv: Condvar::new(),
        }))
    }

    fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    fn try_acquire(self: &Arc<Self>) -> Option<RingGuard> {
        let mut free = self.free.lock().unwrap();
        free.pop_front().map(|idx| RingGuard { ring: self.clone(), idx })
    }

    fn acquire(self: &Arc<Self>) -> RingGuard {
        let mut free = self.free.lock().unwrap();
        loop {
            if let Some(idx) = free.pop_front() {
                return RingGuard { ring: self.clone(), idx };
            }
            free = self.cv.wait(free).unwrap();
        }
    }
}

struct RingGuard {
    ring: Arc<PinnedRing>,
    idx: usize,
}

impl RingGuard {
    fn host_ptr(&self) -> *mut u8 {
        self.ring.slots[self.idx].host_ptr() as *mut u8
    }

    fn as_slice(&self, len: usize) -> &[u8] {
        debug_assert!(len <= self.ring.slot_bytes);
        unsafe { std::slice::from_raw_parts(self.host_ptr() as *const u8, len) }
    }

    fn as_slice_mut(&mut self, len: usize) -> &mut [u8] {
        debug_assert!(len <= self.ring.slot_bytes);
        unsafe { std::slice::from_raw_parts_mut(self.host_ptr(), len) }
    }
}

impl Drop for RingGuard {
    fn drop(&mut self) {
        let mut free = self.ring.free.lock().unwrap();
        free.push_back(self.idx);
        self.ring.cv.notify_one();
    }
}

// ------------------------------------------------------------------ binary header codec

fn kind_to_u8(k: CachePoint) -> u8 {
    match k {
        CachePoint::LiveEnd => 0,
        CachePoint::PromptEnd => 1,
        CachePoint::PromptTail => 2,
        CachePoint::Message => 3,
        CachePoint::Reply => 4,
    }
}

fn kind_from_u8(v: u8) -> Result<CachePoint, String> {
    match v {
        0 => Ok(CachePoint::LiveEnd),
        1 => Ok(CachePoint::PromptEnd),
        2 => Ok(CachePoint::PromptTail),
        3 => Ok(CachePoint::Message),
        4 => Ok(CachePoint::Reply),
        other => Err(format!("prefix disk: invalid CachePoint tag {other}")),
    }
}

struct HeaderLayout {
    header_region_bytes: u64,
    ranges: Vec<DiskRange>,
    points: Vec<DiskPoint>,
    total_file_bytes: u64,
}

#[allow(clippy::too_many_arguments)]
fn compute_layout(
    tokens_len: usize,
    calls_len: usize,
    sizes: &[usize],
    snap_bytes: usize,
    points_meta: &[(usize, CachePoint, usize, Option<u32>, &[u8], u64)],
) -> HeaderLayout {
    // Compute exact header byte size up front so payload offsets are fixed before writing.
    let mut hdr_len = FIXED_HEADER_LEN;
    hdr_len += tokens_len * 4;
    hdr_len += calls_len * 8;
    let mut range_nchunks = Vec::with_capacity(sizes.len());
    for &sz in sizes {
        let padded = align_up(sz, DIRECT_ALIGN);
        let nchunks = padded.div_ceil(CHECKSUM_CHUNK);
        range_nchunks.push(nchunks);
        // file_offset(8) + exact_len(8) + padded_len(8) + n_chunks(4) + n_chunks * 8
        hdr_len += 28 + nchunks * 8;
    }
    let state_padded = align_up(snap_bytes, DIRECT_ALIGN);
    let state_nchunks = state_padded.div_ceil(CHECKSUM_CHUNK);
    for p in points_meta {
        // pos(8)+kind(1)+pad(3)+head_next(4)+mtp_rows(8)+stamp(8)+meta_len(4)+meta_bytes
        // +state_offset(8)+state_len(8)+state_padded(8)+n_chunks(4)+state_nchunks*8
        hdr_len += 64 + p.4.len() + state_nchunks * 8;
    }

    let header_region_bytes = align_up_u64(hdr_len as u64, DIRECT_ALIGN as u64);
    let mut cur = header_region_bytes;
    let mut ranges = Vec::with_capacity(sizes.len());
    for (&sz, &nc) in sizes.iter().zip(&range_nchunks) {
        let padded = align_up_u64(sz as u64, DIRECT_ALIGN as u64);
        ranges.push(DiskRange {
            file_offset: cur,
            exact_len: sz as u64,
            padded_len: padded,
            chunk_checksums: vec![0u64; nc],
        });
        cur += padded;
    }
    let mut points = Vec::with_capacity(points_meta.len());
    for &(pos, kind, mtp_rows, head_next, point_meta, stamp) in points_meta {
        points.push(DiskPoint {
            pos,
            kind,
            mtp_rows,
            head_next,
            point_meta: point_meta.to_vec(),
            stamp,
            state_offset: cur,
            state_len: snap_bytes as u64,
            state_padded: state_padded as u64,
            chunk_checksums: vec![0u64; state_nchunks],
        });
        cur += state_padded as u64;
    }

    HeaderLayout {
        header_region_bytes,
        ranges,
        points,
        total_file_bytes: cur,
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_header(
    ident: &WriterIdentity,
    lt_count: u64,
    lt_chain: &[u8; 32],
    uid: u64,
    created_unix: u64,
    head_rows: usize,
    snap_bytes: usize,
    total_file_bytes: u64,
    header_region_bytes: u64,
    tokens: &[u32],
    calls: &[usize],
    ranges: &[DiskRange],
    points: &[DiskPoint],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(header_region_bytes as usize);
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // header_bytes patched below
    out.extend_from_slice(&header_region_bytes.to_le_bytes());
    out.extend_from_slice(&ident.fingerprint);
    out.extend_from_slice(&ident.model_fp);
    out.extend_from_slice(&ident.trust_fp);
    out.extend_from_slice(&lt_count.to_le_bytes());
    out.extend_from_slice(lt_chain);
    out.extend_from_slice(&uid.to_le_bytes());
    out.extend_from_slice(&created_unix.to_le_bytes());
    out.extend_from_slice(&(head_rows as u64).to_le_bytes());
    out.extend_from_slice(&(snap_bytes as u64).to_le_bytes());
    out.extend_from_slice(&total_file_bytes.to_le_bytes());
    out.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    out.extend_from_slice(&(calls.len() as u32).to_le_bytes());
    out.extend_from_slice(&(ranges.len() as u32).to_le_bytes());
    out.extend_from_slice(&(points.len() as u32).to_le_bytes());
    debug_assert_eq!(out.len(), CHECKSUM_FIELD_OFF);
    out.extend_from_slice(&0u64.to_le_bytes()); // header_checksum patched below
    debug_assert_eq!(out.len(), FIXED_HEADER_LEN);

    for &t in tokens {
        out.extend_from_slice(&t.to_le_bytes());
    }
    for &c in calls {
        out.extend_from_slice(&(c as u64).to_le_bytes());
    }
    for r in ranges {
        out.extend_from_slice(&r.file_offset.to_le_bytes());
        out.extend_from_slice(&r.exact_len.to_le_bytes());
        out.extend_from_slice(&r.padded_len.to_le_bytes());
        out.extend_from_slice(&(r.chunk_checksums.len() as u32).to_le_bytes());
        for &ck in &r.chunk_checksums {
            out.extend_from_slice(&ck.to_le_bytes());
        }
    }
    for p in points {
        out.extend_from_slice(&(p.pos as u64).to_le_bytes());
        out.push(kind_to_u8(p.kind));
        out.extend_from_slice(&[0u8; 3]);
        out.extend_from_slice(&p.head_next.unwrap_or(u32::MAX).to_le_bytes());
        out.extend_from_slice(&(p.mtp_rows as u64).to_le_bytes());
        out.extend_from_slice(&p.stamp.to_le_bytes());
        out.extend_from_slice(&(p.point_meta.len() as u32).to_le_bytes());
        out.extend_from_slice(&p.point_meta);
        out.extend_from_slice(&p.state_offset.to_le_bytes());
        out.extend_from_slice(&p.state_len.to_le_bytes());
        out.extend_from_slice(&p.state_padded.to_le_bytes());
        out.extend_from_slice(&(p.chunk_checksums.len() as u32).to_le_bytes());
        for &ck in &p.chunk_checksums {
            out.extend_from_slice(&ck.to_le_bytes());
        }
    }

    let hdr_bytes = out.len() as u32;
    out[12..16].copy_from_slice(&hdr_bytes.to_le_bytes());
    let csum = header_checksum(&out);
    out[CHECKSUM_FIELD_OFF..CHECKSUM_FIELD_OFF + 8].copy_from_slice(&csum.to_le_bytes());
    debug_assert_eq!(align_up(out.len(), DIRECT_ALIGN), header_region_bytes as usize);
    out.resize(header_region_bytes as usize, 0);
    out
}

fn header_checksum(hdr: &[u8]) -> u64 {
    let mut copy = hdr.to_vec();
    copy[CHECKSUM_FIELD_OFF..CHECKSUM_FIELD_OFF + 8].fill(0);
    fnv1a_bytes(&copy)
}

struct DecodedHeader {
    ident: HeaderIdent,
    entry: DiskEntry,
}

fn read_u32(buf: &[u8], off: &mut usize) -> Result<u32, String> {
    if *off + 4 > buf.len() {
        return Err("prefix disk: truncated header (u32)".into());
    }
    let v = u32::from_le_bytes(buf[*off..*off + 4].try_into().unwrap());
    *off += 4;
    Ok(v)
}

fn read_u64(buf: &[u8], off: &mut usize) -> Result<u64, String> {
    if *off + 8 > buf.len() {
        return Err("prefix disk: truncated header (u64)".into());
    }
    let v = u64::from_le_bytes(buf[*off..*off + 8].try_into().unwrap());
    *off += 8;
    Ok(v)
}

fn decode_header(buf: &[u8], path: PathBuf, actual_file_len: u64) -> Result<DecodedHeader, HeaderErr> {
    // The version comes first, before any length field: a layout that moved
    // `header_region_bytes` must be recognised as newer, never as corrupt.
    if buf.len() < 24 {
        return Err(HeaderErr::Corrupt("prefix disk: header buffer too small".into()));
    }
    if buf[0..8] != MAGIC {
        return Err(HeaderErr::Corrupt("prefix disk: bad magic (torn or foreign file)".into()));
    }
    let ver = u32::from_le_bytes(buf[8..12].try_into().unwrap());
    if ver == 0 {
        return Err(HeaderErr::Corrupt("prefix disk: format version 0".into()));
    }
    if ver < FORMAT_VERSION {
        let v2_model = if ver == 2 {
            if buf.len() < V2_FINGERPRINT_END {
                return Err(HeaderErr::Corrupt("prefix disk: truncated v2 header".into()));
            }
            let mut m = [0u8; 32];
            m.copy_from_slice(&buf[V2_FINGERPRINT_OFF..V2_FINGERPRINT_END]);
            Some(m)
        } else {
            None
        };
        return Err(HeaderErr::Older { ver, v2_model, file_bytes: actual_file_len });
    }
    if ver > FORMAT_VERSION {
        return Err(HeaderErr::Newer(ver));
    }
    decode_v3(buf, path, actual_file_len).map_err(HeaderErr::Corrupt)
}

fn decode_v3(buf: &[u8], path: PathBuf, actual_file_len: u64) -> Result<DecodedHeader, String> {
    if buf.len() < FIXED_HEADER_LEN {
        return Err("prefix disk: header buffer too small".into());
    }
    let mut off = 12;
    let header_bytes = read_u32(buf, &mut off)? as usize;
    let header_region_bytes = read_u64(buf, &mut off)?;
    if header_bytes < FIXED_HEADER_LEN
        || header_bytes > buf.len()
        || align_up_u64(header_bytes as u64, DIRECT_ALIGN as u64) != header_region_bytes
    {
        return Err(format!(
            "prefix disk: invalid header length {header_bytes} (region {header_region_bytes})"
        ));
    }
    let mut ident = HeaderIdent {
        model_fp: [0u8; 32],
        fingerprint: [0u8; 32],
        trust_fp: [0u8; 32],
        lt_count: 0,
        lt_chain: [0u8; 32],
    };
    ident.fingerprint.copy_from_slice(&buf[off..off + 32]);
    off += 32;
    ident.model_fp.copy_from_slice(&buf[off..off + 32]);
    off += 32;
    ident.trust_fp.copy_from_slice(&buf[off..off + 32]);
    off += 32;
    ident.lt_count = read_u64(buf, &mut off)?;
    ident.lt_chain.copy_from_slice(&buf[off..off + 32]);
    off += 32;
    let uid = read_u64(buf, &mut off)?;
    let created_unix = read_u64(buf, &mut off)?;
    let head_rows = read_u64(buf, &mut off)? as usize;
    let snap_bytes = read_u64(buf, &mut off)? as usize;
    let total_file_bytes = read_u64(buf, &mut off)?;
    let n_tokens = read_u32(buf, &mut off)? as usize;
    let n_calls = read_u32(buf, &mut off)? as usize;
    let n_ranges = read_u32(buf, &mut off)? as usize;
    let n_points = read_u32(buf, &mut off)? as usize;
    let stored_csum = read_u64(buf, &mut off)?;
    debug_assert_eq!(off, FIXED_HEADER_LEN);

    // Verify header checksum with checksum field zeroed.
    let h = header_checksum(&buf[..header_bytes]);
    if h != stored_csum {
        return Err(format!("prefix disk: header checksum mismatch (got {h:#x}, expected {stored_csum:#x})"));
    }
    if actual_file_len != total_file_bytes {
        return Err(format!(
            "prefix disk: file size {actual_file_len} != header total_file_bytes {total_file_bytes}"
        ));
    }

    let hdr = &buf[..header_bytes];
    let mut tokens = Vec::with_capacity(n_tokens);
    for _ in 0..n_tokens {
        tokens.push(read_u32(hdr, &mut off)?);
    }
    let mut calls = Vec::with_capacity(n_calls);
    for _ in 0..n_calls {
        calls.push(read_u64(hdr, &mut off)? as usize);
    }
    let mut ranges = Vec::with_capacity(n_ranges);
    for _ in 0..n_ranges {
        let file_offset = read_u64(hdr, &mut off)?;
        let exact_len = read_u64(hdr, &mut off)?;
        let padded_len = read_u64(hdr, &mut off)?;
        let nc = read_u32(hdr, &mut off)? as usize;
        if !(file_offset as usize).is_multiple_of(DIRECT_ALIGN)
            || !(padded_len as usize).is_multiple_of(DIRECT_ALIGN)
            || padded_len != align_up_u64(exact_len, DIRECT_ALIGN as u64)
            || file_offset < header_region_bytes
            || file_offset.checked_add(padded_len).is_none_or(|e| e > total_file_bytes)
            || nc != (padded_len as usize).div_ceil(CHECKSUM_CHUNK)
        {
            return Err("prefix disk: malformed range extent in header".into());
        }
        let mut cks = Vec::with_capacity(nc);
        for _ in 0..nc {
            cks.push(read_u64(hdr, &mut off)?);
        }
        ranges.push(DiskRange { file_offset, exact_len, padded_len, chunk_checksums: cks });
    }
    let mut points = Vec::with_capacity(n_points);
    for _ in 0..n_points {
        let pos = read_u64(hdr, &mut off)? as usize;
        if off + 4 > hdr.len() {
            return Err("prefix disk: truncated point tag".into());
        }
        let kind = kind_from_u8(hdr[off])?;
        off += 4;
        let hn_raw = read_u32(hdr, &mut off)?;
        let head_next = if hn_raw == u32::MAX { None } else { Some(hn_raw) };
        let mtp_rows = read_u64(hdr, &mut off)? as usize;
        let stamp = read_u64(hdr, &mut off)?;
        let meta_len = read_u32(hdr, &mut off)? as usize;
        if off + meta_len > hdr.len() {
            return Err("prefix disk: truncated point metadata".into());
        }
        let point_meta = hdr[off..off + meta_len].to_vec();
        off += meta_len;
        let state_offset = read_u64(hdr, &mut off)?;
        let state_len = read_u64(hdr, &mut off)?;
        let state_padded = read_u64(hdr, &mut off)?;
        let nc = read_u32(hdr, &mut off)? as usize;
        if !(state_offset as usize).is_multiple_of(DIRECT_ALIGN)
            || !(state_padded as usize).is_multiple_of(DIRECT_ALIGN)
            || state_len != snap_bytes as u64
            || state_padded != align_up_u64(state_len, DIRECT_ALIGN as u64)
            || state_offset < header_region_bytes
            || state_offset.checked_add(state_padded).is_none_or(|e| e > total_file_bytes)
            || nc != (state_padded as usize).div_ceil(CHECKSUM_CHUNK)
            || pos > tokens.len()
            || mtp_rows.min(pos) > head_rows
        {
            return Err("prefix disk: malformed point entry in header".into());
        }
        let mut cks = Vec::with_capacity(nc);
        for _ in 0..nc {
            cks.push(read_u64(hdr, &mut off)?);
        }
        points.push(DiskPoint {
            pos,
            kind,
            mtp_rows,
            head_next,
            point_meta,
            stamp,
            state_offset,
            state_len,
            state_padded,
            chunk_checksums: cks,
        });
    }
    if off != header_bytes {
        return Err(format!("prefix disk: trailing header bytes ({off} != {header_bytes})"));
    }
    if points.is_empty() {
        return Err("prefix disk: entry has no resume points".into());
    }
    let stamp = points.iter().map(|p| p.stamp).max().unwrap_or(0);
    Ok(DecodedHeader {
        ident,
        entry: DiskEntry {
            uid,
            path,
            file_bytes: total_file_bytes,
            created_unix,
            stamp,
            tokens,
            calls,
            head_rows,
            snap_bytes,
            ranges,
            points,
        },
    })
}

/// Read and decode an entry header via `O_DIRECT` using `ring`.
fn read_header_direct(path: &Path, ring: &Arc<PinnedRing>) -> Result<(DecodedHeader, DirectFd), HeaderErr> {
    let fd = DirectFd::open_read(path)
        .map_err(|e| HeaderErr::Corrupt(format!("prefix disk: open(O_RDONLY|O_DIRECT) {}: {e}", path.display())))?;
    let file_len = fd
        .file_len()
        .map_err(|e| HeaderErr::Corrupt(format!("prefix disk: fstat {}: {e}", path.display())))?;
    if file_len < DIRECT_ALIGN as u64 {
        return Err(HeaderErr::Corrupt(format!("prefix disk: truncated file {} ({file_len} B)", path.display())));
    }
    // Read the first 4 KiB page to learn `header_region_bytes`.
    let g = ring.acquire();
    pread_all_direct(fd.raw(), g.host_ptr(), DIRECT_ALIGN, 0).map_err(HeaderErr::Corrupt)?;
    let first = g.as_slice(DIRECT_ALIGN);
    if first[0..8] != MAGIC {
        return Err(HeaderErr::Corrupt("prefix disk: bad magic (torn or foreign file)".into()));
    }
    // The version before any further read: a layout that moved
    // `header_region_bytes` must be kept as newer, not deleted as corrupt.
    let ver = u32::from_le_bytes(first[8..12].try_into().unwrap());
    if ver == 0 {
        return Err(HeaderErr::Corrupt("prefix disk: format version 0".into()));
    }
    if ver < FORMAT_VERSION {
        let v2_model = (ver == 2).then(|| {
            let mut m = [0u8; 32];
            m.copy_from_slice(&first[V2_FINGERPRINT_OFF..V2_FINGERPRINT_END]);
            m
        });
        return Err(HeaderErr::Older { ver, v2_model, file_bytes: file_len });
    }
    if ver > FORMAT_VERSION {
        return Err(HeaderErr::Newer(ver));
    }
    let header_region_bytes = u64::from_le_bytes(first[16..24].try_into().unwrap());
    if header_region_bytes < DIRECT_ALIGN as u64
        || !(header_region_bytes as usize).is_multiple_of(DIRECT_ALIGN)
        || header_region_bytes > file_len
        || header_region_bytes > (256 << 20)
    {
        return Err(HeaderErr::Corrupt(format!("prefix disk: bogus header_region_bytes {header_region_bytes}")));
    }
    if header_region_bytes as usize <= DIRECT_ALIGN {
        let dec = decode_header(first, path.to_path_buf(), file_len)?;
        return Ok((dec, fd));
    }
    // Header spans multiple 4 KiB pages: read in ring-sized aligned chunks into a Vec.
    let total = header_region_bytes as usize;
    let mut full = Vec::with_capacity(total);
    full.extend_from_slice(first);
    let mut pos = DIRECT_ALIGN;
    while pos < total {
        let step = (total - pos).min(ring.slot_bytes());
        pread_all_direct(fd.raw(), g.host_ptr(), step, pos as u64).map_err(HeaderErr::Corrupt)?;
        full.extend_from_slice(g.as_slice(step));
        pos += step;
    }
    drop(g);
    let dec = decode_header(&full, path.to_path_buf(), file_len)?;
    Ok((dec, fd))
}

// ------------------------------------------------------------------ background writer

enum WriterMsg {
    Extents(Box<ExtentsSpillJob>),
    /// Begin a direct slot->disk entry (chunks follow as `DirectChunk` messages).
    DirectBegin(Box<DirectWritePlan>),
    DirectChunk {
        guard: RingGuard,
        ev: Event,
        file_offset: u64,
        exact_len: usize,
        padded_len: usize,
        target: ChunkTarget,
    },
    DirectFinish,
    DirectAbort,
    Shutdown,
}

#[derive(Clone, Copy)]
enum ChunkTarget {
    Range { range_idx: usize, chunk_start: usize },
    Point { point_idx: usize, chunk_start: usize },
}

struct DirectWritePlan {
    uid: u64,
    path: PathBuf,
    created_unix: u64,
    tokens: Vec<u32>,
    calls: Vec<usize>,
    head_rows: usize,
    snap_bytes: usize,
    stamp: u64,
    layout: HeaderLayout,
    /// The pick chain's head when the spill was queued (#99).
    lt_count: u64,
    lt_chain: [u8; 32],
}

struct ActiveDirect {
    plan: DirectWritePlan,
    fd: Option<DirectFd>,
    failed: Option<String>,
}

fn write_extents_section(
    fd: RawFd,
    copy_stream: &Stream,
    ring: &Arc<PinnedRing>,
    extents: &[DevSlice],
    exact_len: usize,
    file_offset: u64,
    out_checksums: &mut [u64],
) -> Result<(), String> {
    if exact_len == 0 {
        return Ok(());
    }
    let slot_cap = ring.slot_bytes();
    let mut ext_idx = 0usize;
    let mut ext_off = 0usize;
    let mut written = 0usize;
    let mut chunk_cursor = 0usize;
    let ev = Event::new().map_err(|e| format!("prefix disk: event: cuda {e}"))?;

    while written < exact_len {
        let take_exact = (exact_len - written).min(slot_cap);
        let take_padded = align_up(take_exact, DIRECT_ALIGN);
        let mut guard = ring.acquire();
        let host_base = guard.host_ptr();
        let mut buf_off = 0usize;
        let mut enqueued = false;
        let d2h_res: Result<(), String> = (|| {
            while buf_off < take_exact {
                if ext_idx >= extents.len() {
                    return Err("prefix disk: extent list shorter than exact_len".into());
                }
                let e = extents[ext_idx];
                let avail = e.len - ext_off;
                let k = avail.min(take_exact - buf_off);
                if k > 0 {
                    let src = (e.ptr + ext_off) as *const c_void;
                    let dst = unsafe { host_base.add(buf_off) } as *mut c_void;
                    memcpy_async(dst, src, k, MEMCPY_DEVICE_TO_HOST, copy_stream)
                        .map_err(|err| format!("prefix disk: D2H async: cuda {err}"))?;
                    enqueued = true;
                }
                buf_off += k;
                ext_off += k;
                if ext_off == e.len {
                    ext_idx += 1;
                    ext_off = 0;
                }
            }
            ev.record(copy_stream).map_err(|e| format!("prefix disk: event record: cuda {e}"))?;
            ev.sync().map_err(|e| format!("prefix disk: event sync: cuda {e}"))?;
            Ok(())
        })();
        if let Err(e) = d2h_res {
            if enqueued {
                let _ = copy_stream.sync();
            }
            drop(guard);
            return Err(e);
        }
        // Zero trailing alignment padding after DMA completes so hashes are deterministic.
        if take_padded > take_exact {
            guard.as_slice_mut(take_padded)[take_exact..take_padded].fill(0);
        }
        let cks = hash_chunks(guard.as_slice(take_padded));
        if chunk_cursor + cks.len() > out_checksums.len() {
            return Err("prefix disk: chunk checksum overflow".into());
        }
        out_checksums[chunk_cursor..chunk_cursor + cks.len()].copy_from_slice(&cks);
        chunk_cursor += cks.len();

        pwrite_all_direct(fd, guard.host_ptr() as *const u8, take_padded, file_offset + written as u64)?;
        drop(guard);
        written += take_exact;
    }
    Ok(())
}

fn write_header_direct(
    fd: &DirectFd,
    ring: &Arc<PinnedRing>,
    header_bytes: &[u8],
) -> Result<(), String> {
    let total = header_bytes.len();
    debug_assert!(total.is_multiple_of(DIRECT_ALIGN));
    let mut pos = 0usize;
    while pos < total {
        let step = (total - pos).min(ring.slot_bytes());
        let mut guard = ring.acquire();
        guard.as_slice_mut(step).copy_from_slice(&header_bytes[pos..pos + step]);
        pwrite_all_direct(fd.raw(), guard.host_ptr() as *const u8, step, pos as u64)?;
        pos += step;
    }
    Ok(())
}

fn run_extents_job(
    job: ExtentsSpillJob,
    dir: &Path,
    ident: &WriterIdentity,
    copy_stream: &Stream,
    ring: &Arc<PinnedRing>,
) -> Result<DiskEntry, String> {
    copy_stream
        .wait_event(&job.ready_event)
        .map_err(|e| format!("prefix disk: wait_event: cuda {e}"))?;

    let path = entry_file_path(dir, job.uid);
    let created_unix = unix_now_secs();
    let pts_meta: Vec<(usize, CachePoint, usize, Option<u32>, &[u8], u64)> = job
        .points
        .iter()
        .map(|p| (p.pos, p.kind, p.mtp_rows, p.head_next, p.point_meta.as_slice(), p.stamp))
        .collect();
    let mut layout = compute_layout(
        job.tokens.len(),
        job.calls.len(),
        &job.sizes,
        job.snap_bytes,
        &pts_meta,
    );

    let write_res: Result<DiskEntry, String> = (|| {
        let fd = DirectFd::open_write(&path)?;
        // Write payload ranges first (offset 0 remains empty/zero until final header write).
        for (i, exts) in job.ranges.iter().enumerate() {
            let r = &mut layout.ranges[i];
            write_extents_section(
                fd.raw(),
                copy_stream,
                ring,
                exts,
                r.exact_len as usize,
                r.file_offset,
                &mut r.chunk_checksums,
            )?;
        }
        // Write each point's running-state snapshot.
        for (pi, pdesc) in job.points.iter().enumerate() {
            let p = &mut layout.points[pi];
            write_extents_section(
                fd.raw(),
                copy_stream,
                ring,
                &pdesc.extents,
                p.state_len as usize,
                p.state_offset,
                &mut p.chunk_checksums,
            )?;
        }
        fd.fdatasync()?;
        // Encode and write header LAST, then fsync.
        let hdr_buf = encode_header(
            ident,
            job.lt_count,
            &job.lt_chain,
            job.uid,
            created_unix,
            job.head_rows,
            job.snap_bytes,
            layout.total_file_bytes,
            layout.header_region_bytes,
            &job.tokens,
            &job.calls,
            &layout.ranges,
            &layout.points,
        );
        write_header_direct(&fd, ring, &hdr_buf)?;
        fd.fsync()?;

        Ok(DiskEntry {
            uid: job.uid,
            path: path.clone(),
            file_bytes: layout.total_file_bytes,
            created_unix,
            stamp: job.stamp,
            tokens: job.tokens,
            calls: job.calls,
            head_rows: job.head_rows,
            snap_bytes: job.snap_bytes,
            ranges: layout.ranges,
            points: layout.points,
        })
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&path);
    }
    write_res
}

fn writer_loop(
    rx: Receiver<WriterMsg>,
    done_tx: Sender<SpillFinished>,
    in_flight: Arc<AtomicUsize>,
    dir: PathBuf,
    ident: WriterIdentity,
    ring: Arc<PinnedRing>,
) {
    let copy_stream = match Stream::new_nonblocking() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[tenyak] prefix disk writer: could not create non-blocking stream (cuda {e})");
            return;
        }
    };
    let mut active_direct: Option<ActiveDirect> = None;

    while let Ok(msg) = rx.recv() {
        match msg {
            WriterMsg::Extents(job) => {
                let uid = job.uid;
                let res = run_extents_job(*job, &dir, &ident, &copy_stream, &ring);
                in_flight.fetch_sub(1, Ordering::AcqRel);
                let _ = done_tx.send(SpillFinished { uid, result: res });
            }
            WriterMsg::DirectBegin(plan) => {
                let path = plan.path.clone();
                match DirectFd::open_write(&path) {
                    Ok(fd) => {
                        active_direct = Some(ActiveDirect { plan: *plan, fd: Some(fd), failed: None });
                    }
                    Err(e) => {
                        // Keep ActiveDirect alive with fd=None so trailing DirectChunk
                        // events still sync and in_flight only decrements on DirectFinish/Abort.
                        active_direct = Some(ActiveDirect { plan: *plan, fd: None, failed: Some(e) });
                    }
                }
            }
            WriterMsg::DirectChunk { mut guard, ev, file_offset, exact_len, padded_len, target } => {
                // Always wait on the D2H event before releasing `guard` back to the ring,
                // even if an earlier chunk or DirectBegin already failed, so the GPU DMA
                // never writes into a recycled buffer.
                let sync_res = ev.sync().map_err(|e| format!("prefix disk: direct D2H event sync: cuda {e}"));
                let Some(act) = active_direct.as_mut() else {
                    continue;
                };
                if act.failed.is_some() {
                    continue;
                }
                if let Err(e) = sync_res {
                    act.failed = Some(e);
                    continue;
                }
                if padded_len > exact_len {
                    guard.as_slice_mut(padded_len)[exact_len..padded_len].fill(0);
                }
                let cks = hash_chunks(guard.as_slice(padded_len));
                let dest_cks = match target {
                    ChunkTarget::Range { range_idx, chunk_start } => {
                        &mut act.plan.layout.ranges[range_idx].chunk_checksums[chunk_start..chunk_start + cks.len()]
                    }
                    ChunkTarget::Point { point_idx, chunk_start } => {
                        &mut act.plan.layout.points[point_idx].chunk_checksums[chunk_start..chunk_start + cks.len()]
                    }
                };
                dest_cks.copy_from_slice(&cks);
                let Some(fd) = act.fd.as_ref() else {
                    act.failed = Some("prefix disk: missing fd".into());
                    continue;
                };
                if let Err(e) = pwrite_all_direct(fd.raw(), guard.host_ptr() as *const u8, padded_len, file_offset) {
                    act.failed = Some(e);
                }
            }
            WriterMsg::DirectFinish => {
                let Some(act) = active_direct.take() else {
                    continue;
                };
                let uid = act.plan.uid;
                let path = act.plan.path.clone();
                let res = if let Some(err) = act.failed {
                    let had_fd = act.fd.is_some();
                    drop(act.fd);
                    if had_fd {
                        let _ = fs::remove_file(&path);
                    }
                    Err(err)
                } else if let Some(fd) = act.fd {
                    (|| -> Result<DiskEntry, String> {
                        fd.fdatasync()?;
                        let hdr_buf = encode_header(
                            &ident,
                            act.plan.lt_count,
                            &act.plan.lt_chain,
                            act.plan.uid,
                            act.plan.created_unix,
                            act.plan.head_rows,
                            act.plan.snap_bytes,
                            act.plan.layout.total_file_bytes,
                            act.plan.layout.header_region_bytes,
                            &act.plan.tokens,
                            &act.plan.calls,
                            &act.plan.layout.ranges,
                            &act.plan.layout.points,
                        );
                        write_header_direct(&fd, &ring, &hdr_buf)?;
                        fd.fsync()?;
                        Ok(DiskEntry {
                            uid: act.plan.uid,
                            path: act.plan.path,
                            file_bytes: act.plan.layout.total_file_bytes,
                            created_unix: act.plan.created_unix,
                            stamp: act.plan.stamp,
                            tokens: act.plan.tokens,
                            calls: act.plan.calls,
                            head_rows: act.plan.head_rows,
                            snap_bytes: act.plan.snap_bytes,
                            ranges: act.plan.layout.ranges,
                            points: act.plan.layout.points,
                        })
                    })()
                } else {
                    Err("prefix disk: missing fd".into())
                };
                if res.is_err() {
                    let _ = fs::remove_file(&path);
                }
                in_flight.fetch_sub(1, Ordering::AcqRel);
                let _ = done_tx.send(SpillFinished { uid, result: res });
            }
            WriterMsg::DirectAbort => {
                if let Some(act) = active_direct.take() {
                    let uid = act.plan.uid;
                    let path = act.plan.path;
                    let had_fd = act.fd.is_some();
                    drop(act.fd);
                    if had_fd {
                        let _ = fs::remove_file(&path);
                    }
                    in_flight.fetch_sub(1, Ordering::AcqRel);
                    let _ = done_tx.send(SpillFinished {
                        uid,
                        result: Err("prefix disk: direct spill aborted".into()),
                    });
                }
            }
            WriterMsg::Shutdown => break,
        }
    }
}

fn entry_file_path(dir: &Path, uid: u64) -> PathBuf {
    dir.join(format!("entry-{uid:016x}.tpx"))
}

// ------------------------------------------------------------------ DiskTier

/// Unlink one stale entry the prune pass owns.  Counted only when the unlink
/// really succeeded: a file that survives is reported once, as stale, by the
/// normal scan that follows.
fn prune_one(path: &Path, file_bytes: u64, stats: &mut DiskStats) {
    match fs::remove_file(path) {
        Ok(()) => {
            stats.pruned += 1;
            stats.pruned_bytes += file_bytes;
        }
        Err(e) => eprintln!("[tenyak] prefix disk: prune failed for {}: {e}", path.display()),
    }
}

/// Scan `dir`'s `entry-*.tpx` files.
///
/// Normal mode: index the entries that are [`Verdict::Ours`], keep foreign and
/// stale ones (counting each), and drop the torn, corrupt and expired ones.
///
/// Prune mode (`prune_only`): delete **only** this model's stale entries and
/// record `pruned` / `pruned_bytes`; index nothing, delete nothing else and
/// print nothing, so the normal scan that follows is the only pass that builds
/// the index.
#[allow(clippy::too_many_arguments)]
fn scan_dir(
    dir: &Path,
    ring: &Arc<PinnedRing>,
    ident: &StoreIdentity,
    lt: &LtChain,
    ttl_secs: u64,
    prune_only: bool,
    stats: &mut DiskStats,
) -> Result<(Vec<DiskEntry>, u64), String> {
    let now = unix_now_secs();
    let mut entries: Vec<DiskEntry> = Vec::new();
    let mut seen_uids = std::collections::BTreeSet::new();
    let mut max_seen_uid = 0u64;
    let read_dir = fs::read_dir(dir)
        .map_err(|e| format!("prefix disk: read_dir {}: {e}", dir.display()))?;
    for dent in read_dir {
        let Ok(dent) = dent else { continue };
        let path = dent.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else { continue };
        if !name.starts_with("entry-") || !name.ends_with(".tpx") {
            continue;
        }
        let file_uid = name
            .strip_prefix("entry-")
            .and_then(|s| s.strip_suffix(".tpx"))
            .and_then(|hex| u64::from_str_radix(hex, 16).ok());
        if let Some(u) = file_uid {
            max_seen_uid = max_seen_uid.max(u);
        }
        match read_header_direct(&path, ring) {
            Ok((dec, _fd)) => {
                max_seen_uid = max_seen_uid.max(dec.entry.uid);
                match verdict(&dec.ident, ident, lt) {
                    Verdict::Foreign => {
                        if !prune_only {
                            stats.fingerprint_mismatches += 1;
                        }
                    }
                    Verdict::Stale => {
                        if prune_only {
                            prune_one(&path, dec.entry.file_bytes, stats);
                        } else {
                            stats.stale += 1;
                            stats.stale_bytes += dec.entry.file_bytes;
                        }
                    }
                    Verdict::Ours => {
                        if prune_only {
                            continue;
                        }
                        if file_uid != Some(dec.entry.uid) || !seen_uids.insert(dec.entry.uid) {
                            eprintln!(
                                "[tenyak] prefix disk: dropping duplicate/mismatched-uid file {}",
                                path.display()
                            );
                            let _ = fs::remove_file(&path);
                            stats.corrupt += 1;
                            continue;
                        }
                        if ttl_secs > 0 && now.saturating_sub(dec.entry.created_unix) > ttl_secs {
                            let _ = fs::remove_file(&path);
                            stats.expired += 1;
                            continue;
                        }
                        entries.push(dec.entry);
                    }
                }
            }
            Err(HeaderErr::Corrupt(err)) => {
                if prune_only {
                    continue;
                }
                eprintln!("[tenyak] prefix disk: dropping torn/corrupt file {}: {err}", path.display());
                let _ = fs::remove_file(&path);
                stats.corrupt += 1;
            }
            Err(HeaderErr::Older { ver: _, v2_model, file_bytes }) => {
                // this model's own pre-#99 entry is stale; another model's v2
                // entry, or any other older layout, is foreign
                if older_is_stale(v2_model, ident) {
                    if prune_only {
                        prune_one(&path, file_bytes, stats);
                    } else {
                        stats.stale += 1;
                        stats.stale_bytes += file_bytes;
                    }
                } else if !prune_only {
                    stats.fingerprint_mismatches += 1;
                }
            }
            Err(HeaderErr::Newer(_)) => {
                if !prune_only {
                    stats.fingerprint_mismatches += 1;
                }
            }
        }
    }
    Ok((entries, max_seen_uid))
}


/// Why an entry leaves the index (exactly one counter per reason).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Removal {
    Corrupt,
    Expired,
    Stale,
    Foreign,
}

/// The index removal, on its own so a CPU test can drive it without a tier.
#[allow(clippy::too_many_arguments)]
fn remove_from(
    entries: &mut Vec<DiskEntry>,
    used_bytes: &mut u64,
    stats: &mut DiskStats,
    uid: u64,
    path: &Path,
    unlink: bool,
    why: Removal,
) {
    let mut bytes = 0u64;
    if let Some(i) = entries.iter().position(|e| e.uid == uid) {
        let e = entries.swap_remove(i);
        bytes = e.file_bytes;
        *used_bytes = used_bytes.saturating_sub(e.file_bytes);
    }
    if unlink {
        let _ = fs::remove_file(path);
    }
    match why {
        Removal::Corrupt => stats.corrupt += 1,
        Removal::Expired => stats.expired += 1,
        Removal::Stale => {
            stats.stale += 1;
            stats.stale_bytes += bytes;
        }
        Removal::Foreign => stats.fingerprint_mismatches += 1,
    }
}

pub(crate) struct DiskTier {
    dir: PathBuf,
    budget_bytes: u64,
    ttl_secs: u64,
    ident: StoreIdentity,
    lt: LtChain,
    /// The directory lock, held shared for the tier's lifetime: dropping it is
    /// what lets a prune run.
    #[allow(dead_code)]
    lock: fs::File,
    ring: Arc<PinnedRing>,
    entries: Vec<DiskEntry>,
    /// Highest UID seen across all `entry-*.tpx` files (including preserved
    /// foreign-fingerprint files) so post-restart saves never overwrite them.
    max_seen_uid: u64,
    used_bytes: u64,
    stats: DiskStats,
    tx: Option<Sender<WriterMsg>>,
    done_rx: Receiver<SpillFinished>,
    in_flight: Arc<AtomicUsize>,
    writer: Option<JoinHandle<()>>,
}

impl DiskTier {
    /// Initialise the O_DIRECT disk spill tier in `dir`, probing O_DIRECT
    /// support up front and scanning any existing valid entries matching
    /// `engine`'s model digest and this build's numerics identity.
    pub fn new(
        dir: PathBuf,
        budget_bytes: u64,
        ttl_secs: u64,
        engine: &Engine,
        opts: DiskOpts,
    ) -> Result<Self, String> {
        if budget_bytes < DIRECT_ALIGN as u64 {
            return Err(format!("prefix disk: budget {budget_bytes} bytes is too small"));
        }
        fs::create_dir_all(&dir)
            .map_err(|e| format!("prefix disk: create_dir_all {}: {e}", dir.display()))?;

        // The directory lock comes before the ring and the O_DIRECT probe, so a
        // refused prune fails cheaply without touching the directory.
        let lock_path = dir.join(LOCK_FILE);
        let lock = open_dir_lock(&dir)?;
        if opts.prune {
            match flock(&lock, libc::LOCK_EX | libc::LOCK_NB) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    return Err(format!(
                        "prefix disk: --prefix-store-prune needs {} to itself: another tenyak process has it \
                         open; stop it, or start without --prefix-store-prune",
                        dir.display()
                    ));
                }
                Err(e) => {
                    return Err(format!("prefix disk: flock(exclusive) {}: {e}", lock_path.display()));
                }
            }
        } else {
            flock(&lock, libc::LOCK_SH)
                .map_err(|e| format!("prefix disk: flock(shared) {}: {e}", lock_path.display()))?;
        }

        let slot_bytes = if budget_bytes < (512u64 << 20) {
            SMALL_RING_SLOT_BYTES
        } else {
            RING_SLOT_BYTES
        };
        let ring = PinnedRing::new(RING_SLOTS, slot_bytes)?;

        // Probe O_DIRECT support immediately: never silently fall back to buffered I/O.
        let probe_path = dir.join(format!(".odirect-probe-{}", std::process::id()));
        {
            let fd = DirectFd::open_write(&probe_path).map_err(|e| {
                format!(
                    "{e} (--prefix-store-dir must live on an O_DIRECT-capable filesystem, not tmpfs)"
                )
            })?;
            let mut g = ring.acquire();
            g.as_slice_mut(DIRECT_ALIGN).fill(0);
            let res = pwrite_all_direct(fd.raw(), g.host_ptr() as *const u8, DIRECT_ALIGN, 0);
            drop(g);
            drop(fd);
            let _ = fs::remove_file(&probe_path);
            res?;
        }

        // This process's identity: the model digest, the build identity and
        // the cuBLASLt picks it holds right now.
        let mut bid = BuildIdentity::current();
        match opts.tweak {
            Some(IdentityTweak::Epoch(e)) => bid.numerics_epoch = e,
            Some(IdentityTweak::Kernel(k)) => bid.kernel_id = k,
            _ => {}
        }
        let mut lt = match opts.tweak {
            Some(IdentityTweak::NoPicks) => LtChain::frozen(),
            _ => LtChain::new(),
        };
        let model = model_digest(engine);
        let ident = StoreIdentity {
            model,
            full: with_build_identity(&model, &bid, false),
            trusted: with_build_identity(&model, &bid, true),
            trust: opts.trust_build,
        };
        let wident = WriterIdentity {
            fingerprint: if opts.trust_build { ident.trusted } else { ident.full },
            model_fp: model,
            trust_fp: ident.trusted,
        };
        if opts.trust_build {
            eprintln!(
                "WARNING: --prefix-store-trust-build: prefix-store entries from other kernels or numerics \
                 epochs are restored, and entries written now are never reused by a normal run; outputs can \
                 differ from a cold run (development only)"
            );
        }
        for name in path_knob_names(&bid) {
            eprintln!("[tenyak] prefix disk: {name} is set: entries this process writes are not reused by another");
        }
        lt.refresh();

        let mut stats = DiskStats {
            enabled: true,
            budget_bytes,
            ..DiskStats::default()
        };

        // A prune runs in two phases: delete this model's stale entries under
        // the exclusive lock without indexing anything, then downgrade and run
        // the normal scan, so `self.entries` only ever reflects disk while no
        // other pruner can take the lock.
        if opts.prune {
            scan_dir(&dir, &ring, &ident, &lt, ttl_secs, true, &mut stats)?;
            flock(&lock, libc::LOCK_SH)
                .map_err(|e| format!("prefix disk: flock(shared) {}: {e}", lock_path.display()))?;
        }
        let (mut entries, max_seen_uid) =
            scan_dir(&dir, &ring, &ident, &lt, ttl_secs, false, &mut stats)?;

        // Sort oldest first so budget trimming evicts oldest.
        entries.sort_by_key(|e| (e.created_unix, e.stamp, e.uid));
        let mut used_bytes: u64 = entries.iter().map(|e| e.file_bytes).sum();
        while used_bytes > budget_bytes && !entries.is_empty() {
            let victim = entries.remove(0);
            used_bytes = used_bytes.saturating_sub(victim.file_bytes);
            let _ = fs::remove_file(&victim.path);
            stats.evictions += 1;
        }

        if stats.pruned > 0 {
            eprintln!(
                "[tenyak] prefix disk: pruned {} stale entries ({:.1} GiB)",
                stats.pruned,
                crate::memguard::gib(stats.pruned_bytes)
            );
        }
        if stats.stale > 0 {
            eprintln!(
                "[tenyak] prefix disk: skipped {} stale entries ({:.1} GiB) from another build or numerics \
                 (kernel id {}, numerics epoch {}); they are kept, --prefix-store-prune removes them",
                stats.stale,
                crate::memguard::gib(stats.stale_bytes),
                bid.kernel_id[..6].iter().map(|b| format!("{b:02x}")).collect::<String>(),
                bid.numerics_epoch
            );
        }

        let (tx, rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let in_flight = Arc::new(AtomicUsize::new(0));
        let dir_bg = dir.clone();
        let ring_bg = ring.clone();
        let inflight_bg = in_flight.clone();
        let writer = thread::Builder::new()
            .name("tenyak-prefix-writer".into())
            .spawn(move || writer_loop(rx, done_tx, inflight_bg, dir_bg, wident, ring_bg))
            .map_err(|e| format!("prefix disk: spawn writer thread: {e}"))?;

        Ok(Self {
            dir,
            budget_bytes,
            ttl_secs,
            ident,
            lt,
            lock,
            ring,
            entries,
            max_seen_uid,
            used_bytes,
            stats,
            tx: Some(tx),
            done_rx,
            in_flight,
            writer: Some(writer),
        })
    }

    /// The model digest this tier indexes entries for.
    pub fn fingerprint(&self) -> [u8; 32] {
        self.ident.model
    }

    pub fn entries(&self) -> &[DiskEntry] {
        &self.entries
    }

    pub fn max_uid(&self) -> u64 {
        self.max_seen_uid
    }

    pub fn is_writer_busy(&self) -> bool {
        self.in_flight.load(Ordering::Acquire) > 0
    }

    pub fn stats(&self) -> DiskStats {
        let mut s = self.stats;
        s.enabled = true;
        s.used_bytes = self.used_bytes;
        s.budget_bytes = self.budget_bytes;
        s.entries = self.entries.len() as u64;
        s.points = self.entries.iter().map(|e| e.points.len() as u64).sum();
        s
    }

    /// Reap expired entries (by TTL) and enforce `budget_bytes` (by LRU stamp),
    /// never evicting any uid in `protect`.  Returns UIDs removed from disk.
    pub fn expire_and_trim(&mut self, protect: &[u64]) -> Vec<u64> {
        let mut removed = Vec::new();
        if self.ttl_secs > 0 {
            let now = unix_now_secs();
            let mut i = 0;
            while i < self.entries.len() {
                let expired = now.saturating_sub(self.entries[i].created_unix) > self.ttl_secs;
                if expired && !protect.contains(&self.entries[i].uid) {
                    let e = self.entries.swap_remove(i);
                    self.used_bytes = self.used_bytes.saturating_sub(e.file_bytes);
                    let _ = fs::remove_file(&e.path);
                    self.stats.expired += 1;
                    removed.push(e.uid);
                } else {
                    i += 1;
                }
            }
        }
        while self.used_bytes > self.budget_bytes {
            let victim = (0..self.entries.len())
                .filter(|&i| !protect.contains(&self.entries[i].uid))
                .min_by_key(|&i| (self.entries[i].stamp, self.entries[i].created_unix));
            match victim {
                Some(i) => {
                    let e = self.entries.swap_remove(i);
                    self.used_bytes = self.used_bytes.saturating_sub(e.file_bytes);
                    let _ = fs::remove_file(&e.path);
                    self.stats.evictions += 1;
                    removed.push(e.uid);
                }
                None => break,
            }
        }
        removed
    }

    fn record_finished(&mut self, mut fin: SpillFinished, protect: Option<u64>, evicted: &mut Vec<u64>) -> SpillFinished {
        if let Ok(ref entry) = fin.result {
            if entry.file_bytes > self.budget_bytes {
                // Entry alone exceeds the entire disk budget: drop it immediately
                // and report Err so Store never marks the L1 copy as `on_disk = true`.
                let _ = fs::remove_file(&entry.path);
                self.stats.skipped += 1;
                fin.result = Err(format!(
                    "prefix disk: entry {} ({} B) exceeds budget ({} B)",
                    entry.uid, entry.file_bytes, self.budget_bytes
                ));
            } else {
                // Replace any existing entry with the same uid (should not happen).
                if let Some(pos) = self.entries.iter().position(|e| e.uid == entry.uid) {
                    let old = self.entries.swap_remove(pos);
                    self.used_bytes = self.used_bytes.saturating_sub(old.file_bytes);
                }
                self.used_bytes += entry.file_bytes;
                let uid = entry.uid;
                self.max_seen_uid = self.max_seen_uid.max(uid);
                self.entries.push(entry.clone());
                self.stats.writes += 1;
                let rem = match protect {
                    Some(p) => self.expire_and_trim(&[uid, p]),
                    None => self.expire_and_trim(&[uid]),
                };
                evicted.extend(rem);
            }
        }
        fin
    }

    /// Non-blocking drain of completed async spills, protecting `protect` from eviction.
    /// Returns `(finished_spills, removed_disk_uids)`.
    pub fn poll(&mut self, protect: Option<u64>) -> (Vec<SpillFinished>, Vec<u64>) {
        let mut out = Vec::new();
        let mut evicted = Vec::new();
        while let Ok(fin) = self.done_rx.try_recv() {
            out.push(self.record_finished(fin, protect, &mut evicted));
        }
        (out, evicted)
    }

    /// Block until all in-flight spills finish (for tests, `clear`, and `Drop`).
    /// Returns `(finished_spills, removed_disk_uids)`.
    pub fn flush(&mut self) -> (Vec<SpillFinished>, Vec<u64>) {
        let (mut out, mut evicted) = self.poll(None);
        while self.in_flight.load(Ordering::Acquire) > 0 {
            match self.done_rx.recv() {
                Ok(fin) => out.push(self.record_finished(fin, None, &mut evicted)),
                Err(_) => break,
            }
        }
        let (more_out, more_ev) = self.poll(None);
        out.extend(more_out);
        evicted.extend(more_ev);
        (out, evicted)
    }

    /// Start an asynchronous spill from pinned L1 extents.
    /// Returns `Ok(false)` (back-pressure) without blocking if the writer is busy.
    /// Caller must drain completed spills via [`DiskTier::poll`] before calling.
    pub fn start_spill_from_extents(&mut self, mut job: ExtentsSpillJob) -> Result<bool, String> {
        if self.in_flight.load(Ordering::Acquire) > 0 {
            return Ok(false);
        }
        // Every pick the spilled state used was appended before this call
        // returned, so the head taken here covers them.
        self.lt.refresh();
        let (lt_count, lt_chain) = self.lt.head();
        job.lt_count = lt_count;
        job.lt_chain = lt_chain;
        // Check upfront whether the full file fits in the disk budget so we don't
        // waste NVMe writes on an oversized entry.
        let pts_meta: Vec<(usize, CachePoint, usize, Option<u32>, &[u8], u64)> = job
            .points
            .iter()
            .map(|p| (p.pos, p.kind, p.mtp_rows, p.head_next, p.point_meta.as_slice(), p.stamp))
            .collect();
        let est = compute_layout(
            job.tokens.len(),
            job.calls.len(),
            &job.sizes,
            job.snap_bytes,
            &pts_meta,
        );
        if est.total_file_bytes > self.budget_bytes {
            self.stats.skipped += 1;
            return Err(format!(
                "prefix disk: entry {} ({} B) exceeds disk budget ({} B)",
                job.uid, est.total_file_bytes, self.budget_bytes
            ));
        }
        let Some(tx) = self.tx.as_ref() else {
            return Err("prefix disk: writer thread stopped".into());
        };
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        if tx.send(WriterMsg::Extents(Box::new(job))).is_err() {
            self.in_flight.fetch_sub(1, Ordering::AcqRel);
            return Err("prefix disk: writer channel closed".into());
        }
        Ok(true)
    }

    /// Direct slot -> disk spill (used when L1 RAM arena is 0 GiB).
    /// Enqueues D2H directly on `engine.stream` into `PinnedRing` slots so
    /// subsequent forwards on `engine.stream` cannot overwrite `slot` before
    /// the D2H finishes.  If no ring slot is immediately free (back-pressure),
    /// skips the save without blocking admission.
    #[allow(clippy::too_many_arguments)]
    pub fn spill_direct_from_slot(
        &mut self,
        engine: &Engine,
        slot: usize,
        uid: u64,
        tokens: Vec<u32>,
        calls: Vec<usize>,
        head_rows: usize,
        points: Vec<DirectPointDesc>,
        protect: Option<u64>,
        stamp: u64,
    ) -> Result<bool, String> {
        self.poll(protect);
        if self.in_flight.load(Ordering::Acquire) > 0 {
            self.stats.skipped += 1;
            return Ok(false);
        }
        // Every pick this slot's state used was appended before this call
        // returned, so the head taken here covers them.
        self.lt.refresh();
        let (lt_count, lt_chain) = self.lt.head();
        let Some(first_guard) = self.ring.try_acquire() else {
            self.stats.skipped += 1;
            return Ok(false);
        };
        let len = tokens.len();
        let ranges = engine.store_ranges(slot, len, head_rows);
        let sizes: Vec<usize> = ranges.iter().map(|r| r.1).collect();
        let snap_bytes = engine.prefix_snapshot_bytes();
        let pts_meta: Vec<(usize, CachePoint, usize, Option<u32>, &[u8], u64)> = points
            .iter()
            .map(|p| (p.pos, p.kind, p.mtp_rows, p.head_next, p.point_meta.as_slice(), p.stamp))
            .collect();
        let layout = compute_layout(tokens.len(), calls.len(), &sizes, snap_bytes, &pts_meta);
        if layout.total_file_bytes > self.budget_bytes {
            drop(first_guard);
            self.stats.skipped += 1;
            return Ok(false);
        }
        let Some(tx) = self.tx.as_ref() else {
            return Err("prefix disk: writer thread stopped".into());
        };
        let path = entry_file_path(&self.dir, uid);
        let created_unix = unix_now_secs();
        let range_offsets: Vec<(u64, usize)> = layout
            .ranges
            .iter()
            .map(|r| (r.file_offset, r.exact_len as usize))
            .collect();
        let point_offsets: Vec<(u64, usize)> = layout
            .points
            .iter()
            .map(|p| (p.state_offset, p.state_len as usize))
            .collect();
        let plan = DirectWritePlan {
            uid,
            path,
            created_unix,
            tokens,
            calls,
            head_rows,
            snap_bytes,
            stamp,
            layout,
            lt_count,
            lt_chain,
        };
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        if tx.send(WriterMsg::DirectBegin(Box::new(plan))).is_err() {
            self.in_flight.fetch_sub(1, Ordering::AcqRel);
            return Err("prefix disk: writer channel closed".into());
        }

        let mut cached_guard = Some(first_guard);
        let slot_cap = self.ring.slot_bytes();
        let send_slices = |slices: &[DevSlice],
                           exact_len: usize,
                           base_off: u64,
                           is_range: bool,
                           idx: usize,
                           cached_guard: &mut Option<RingGuard>|
         -> Result<(), String> {
            let mut s_idx = 0usize;
            let mut s_off = 0usize;
            let mut sent = 0usize;
            let mut chunk_cursor = 0usize;
            while sent < exact_len {
                let take_exact = (exact_len - sent).min(slot_cap);
                let take_padded = align_up(take_exact, DIRECT_ALIGN);
                let guard = match cached_guard.take() {
                    Some(g) => g,
                    None => self.ring.acquire(),
                };
                let host_base = guard.host_ptr();
                let mut buf_off = 0usize;
                let mut enqueued = false;
                let chunk_res: Result<Event, String> = (|| {
                    while buf_off < take_exact {
                        let s = slices[s_idx];
                        let k = (s.len - s_off).min(take_exact - buf_off);
                        if k > 0 {
                            memcpy_async(
                                unsafe { host_base.add(buf_off) } as *mut c_void,
                                (s.ptr + s_off) as *const c_void,
                                k,
                                MEMCPY_DEVICE_TO_HOST,
                                &engine.rt.stream,
                            )
                            .map_err(|e| format!("prefix disk: direct D2H: cuda {e}"))?;
                            enqueued = true;
                        }
                        buf_off += k;
                        s_off += k;
                        if s_off == s.len {
                            s_idx += 1;
                            s_off = 0;
                        }
                    }
                    let ev = Event::new().map_err(|e| format!("prefix disk: event: cuda {e}"))?;
                    ev.record(&engine.rt.stream)
                        .map_err(|e| format!("prefix disk: event record: cuda {e}"))?;
                    Ok(ev)
                })();
                let ev = match chunk_res {
                    Ok(ev) => ev,
                    Err(e) => {
                        if enqueued {
                            let _ = engine.rt.stream.sync();
                        }
                        drop(guard);
                        return Err(e);
                    }
                };
                let target = if is_range {
                    ChunkTarget::Range { range_idx: idx, chunk_start: chunk_cursor }
                } else {
                    ChunkTarget::Point { point_idx: idx, chunk_start: chunk_cursor }
                };
                chunk_cursor += take_padded.div_ceil(CHECKSUM_CHUNK);
                if let Err(mpsc::SendError(WriterMsg::DirectChunk { guard, .. })) = tx.send(WriterMsg::DirectChunk {
                    guard,
                    ev,
                    file_offset: base_off + sent as u64,
                    exact_len: take_exact,
                    padded_len: take_padded,
                    target,
                }) {
                    if enqueued {
                        let _ = engine.rt.stream.sync();
                    }
                    drop(guard);
                    return Err("prefix disk: writer channel closed".to_string());
                }
                sent += take_exact;
            }
            Ok(())
        };

        let mut err: Option<String> = None;
        for (ri, (&(ptr, n, _), &(foff, elen))) in ranges.iter().zip(&range_offsets).enumerate() {
            debug_assert_eq!(n, elen);
            if n == 0 {
                continue;
            }
            if let Err(e) = send_slices(
                &[DevSlice { ptr: ptr as usize, len: n }],
                n,
                foff,
                true,
                ri,
                &mut cached_guard,
            ) {
                err = Some(e);
                break;
            }
        }
        if err.is_none() {
            for (pi, (pdesc, &(foff, elen))) in points.iter().zip(&point_offsets).enumerate() {
                if elen == 0 {
                    continue;
                }
                if let Err(e) = send_slices(&pdesc.pieces, elen, foff, false, pi, &mut cached_guard) {
                    err = Some(e);
                    break;
                }
            }
        }
        drop(cached_guard);
        if let Some(e) = err {
            let _ = tx.send(WriterMsg::DirectAbort);
            return Err(e);
        }
        tx.send(WriterMsg::DirectFinish)
            .map_err(|_| "prefix disk: writer channel closed".to_string())?;
        Ok(true)
    }

    /// Drop `uid` from the index, optionally unlink it, and bump exactly one
    /// counter.  A stale or foreign entry is never unlinked here: only the
    /// explicit locked prune deletes another build's file.
    fn remove_entry(&mut self, uid: u64, path: &Path, unlink: bool, why: Removal) {
        remove_from(&mut self.entries, &mut self.used_bytes, &mut self.stats, uid, path, unlink, why);
    }

    fn remove_corrupt(&mut self, uid: u64, path: &Path, expired: bool) {
        self.remove_entry(uid, path, true, if expired { Removal::Expired } else { Removal::Corrupt });
    }

    /// Restore `slot` from disk entry `uid` at point `pos` using parallel
    /// `O_DIRECT` `pread` threads, full chunk checksum verification, and H2D
    /// on `engine.stream`.
    #[allow(clippy::too_many_arguments)]
    pub fn restore(
        &mut self,
        engine: &mut Engine,
        slot: usize,
        uid: u64,
        pos: usize,
        stamp: u64,
        skip: &dyn Fn(Part) -> bool,
        skip_state: bool,
    ) -> Result<Restored, RestoreError> {
        let i = self
            .entries
            .iter()
            .position(|e| e.uid == uid)
            .ok_or_else(|| RestoreError::Corrupt("prefix disk: entry is gone".into()))?;
        let path = self.entries[i].path.clone();
        let created_unix = self.entries[i].created_unix;

        // 1. Check TTL before doing any disk I/O.
        if self.ttl_secs > 0 && unix_now_secs().saturating_sub(created_unix) > self.ttl_secs {
            self.remove_corrupt(uid, &path, true);
            return Err(RestoreError::Corrupt(format!("prefix disk: entry {uid} expired")));
        }

        // 2. Open with O_DIRECT and re-validate on-disk header + identity + checksum.
        let (dec, fd) = match read_header_direct(&path, &self.ring) {
            Ok(v) => v,
            Err(HeaderErr::Corrupt(e)) => {
                self.remove_corrupt(uid, &path, false);
                return Err(RestoreError::Corrupt(e));
            }
            Err(HeaderErr::Older { ver, v2_model, .. }) => {
                let stale = older_is_stale(v2_model, &self.ident);
                self.remove_entry(uid, &path, false, if stale { Removal::Stale } else { Removal::Foreign });
                return Err(RestoreError::Corrupt(format!(
                    "prefix disk: entry {uid} has an older layout (v{ver})"
                )));
            }
            Err(HeaderErr::Newer(ver)) => {
                self.remove_entry(uid, &path, false, Removal::Foreign);
                return Err(RestoreError::Corrupt(format!(
                    "prefix disk: entry {uid} has a newer layout (v{ver})"
                )));
            }
        };
        // The picks may have grown since the scan: bind against the chain as
        // it stands now.
        self.lt.refresh();
        match verdict(&dec.ident, &self.ident, &self.lt) {
            Verdict::Ours => {}
            Verdict::Stale => {
                self.remove_entry(uid, &path, false, Removal::Stale);
                return Err(RestoreError::Corrupt(format!(
                    "prefix disk: entry {uid} was written by another build or numerics"
                )));
            }
            Verdict::Foreign => {
                self.remove_entry(uid, &path, false, Removal::Foreign);
                return Err(RestoreError::Corrupt(format!(
                    "prefix disk: entry {uid} belongs to another model"
                )));
            }
        }
        let disk_e = dec.entry;
        let k = match disk_e.points.iter().position(|p| p.pos == pos) {
            Some(k) => k,
            None => {
                self.remove_corrupt(uid, &path, false);
                return Err(RestoreError::Corrupt(format!(
                    "prefix disk: entry {uid} missing point at {pos}"
                )));
            }
        };
        let pt = &disk_e.points[k];
        let (mtp_rows, head_next, kind, point_meta) = (pt.mtp_rows, pt.head_next, pt.kind, pt.point_meta.clone());
        let head = mtp_rows.min(pos);
        if pos > engine.max_len() {
            self.remove_corrupt(uid, &path, false);
            return Err(RestoreError::Corrupt(format!(
                "prefix disk: entry {uid} pos {pos} exceeds engine max_len {}",
                engine.max_len()
            )));
        }
        if engine.is_paged() {
            engine.kv_ensure(slot, pos).map_err(RestoreError::Fatal)?;
        }
        let ranges = engine.store_ranges(slot, pos, head);
        if ranges.len() != disk_e.ranges.len()
            || head > disk_e.head_rows
            || pos > disk_e.tokens.len()
            || disk_e.snap_bytes != engine.prefix_snapshot_bytes()
        {
            self.remove_corrupt(uid, &path, false);
            return Err(RestoreError::Corrupt("prefix disk: entry geometry does not match engine".into()));
        }

        // Handle skipped parts (negative controls) first: poison with 0xFF like RAM store.
        struct ReadTask {
            file_offset: u64,
            read_padded: usize,
            expected_chunks: Vec<u64>,
            /// `(offset in read buffer, dst device ptr, copy bytes)`
            copies: Vec<(usize, usize, usize)>,
        }
        let mut tasks: Vec<ReadTask> = Vec::new();
        // Cap each ReadTask at 16 MiB (aligned to CHECKSUM_CHUNK) so large
        // blobs like a 61-72 MiB running-state snapshot split across all
        // READ_THREADS and pipeline with H2D DMA.
        let read_cap = self.ring.slot_bytes().min(16 << 20);

        for (&(ptr, n, part), dr) in ranges.iter().zip(&disk_e.ranges) {
            if n == 0 {
                continue;
            }
            if n as u64 > dr.exact_len {
                self.remove_corrupt(uid, &path, false);
                return Err(RestoreError::Corrupt("prefix disk: range length exceeds stored range".into()));
            }
            if skip(part) {
                engine.rt.stream.sync().map_err(|e| RestoreError::Fatal(format!("prefix disk: sync: cuda {e}")))?;
                tenyak_cuda::memset(ptr, 0xFF, n)
                    .map_err(|e| RestoreError::Fatal(format!("prefix disk: poison: cuda {e}")))?;
                tenyak_cuda::device_sync()
                    .map_err(|e| RestoreError::Fatal(format!("prefix disk: sync: cuda {e}")))?;
                continue;
            }
            // Read up to the end of the last touched CHECKSUM_CHUNK (capped by dr.padded_len)
            // so every single restored byte is covered by an exact chunk checksum.
            let need_end = align_up(n, CHECKSUM_CHUNK).min(dr.padded_len as usize);
            let mut off = 0usize;
            while off < need_end {
                let take_read = (need_end - off).min(read_cap);
                let chunk0 = off / CHECKSUM_CHUNK;
                let nchunks = take_read.div_ceil(CHECKSUM_CHUNK);
                let copy_len = n.saturating_sub(off).min(take_read);
                let mut copies = Vec::new();
                if copy_len > 0 {
                    copies.push((0, ptr as usize + off, copy_len));
                }
                tasks.push(ReadTask {
                    file_offset: dr.file_offset + off as u64,
                    read_padded: take_read,
                    expected_chunks: dr.chunk_checksums[chunk0..chunk0 + nchunks].to_vec(),
                    copies,
                });
                off += take_read;
            }
        }

        if !skip_state {
            let pieces = engine.prefix_pieces(slot);
            let total_snap = pt.state_padded as usize;
            let mut p_idx = 0usize;
            let mut p_off = 0usize;
            let mut off = 0usize;
            while off < total_snap {
                let take_read = (total_snap - off).min(read_cap);
                let chunk0 = off / CHECKSUM_CHUNK;
                let nchunks = take_read.div_ceil(CHECKSUM_CHUNK);
                let copy_end = (off + take_read).min(pt.state_len as usize);
                let mut copies = Vec::new();
                let mut cursor = off;
                while cursor < copy_end && p_idx < pieces.len() {
                    let (pptr, plen) = pieces[p_idx];
                    let k = (plen - p_off).min(copy_end - cursor);
                    if k > 0 {
                        copies.push((cursor - off, pptr as usize + p_off, k));
                    }
                    cursor += k;
                    p_off += k;
                    if p_off == plen {
                        p_idx += 1;
                        p_off = 0;
                    }
                }
                tasks.push(ReadTask {
                    file_offset: pt.state_offset + off as u64,
                    read_padded: take_read,
                    expected_chunks: pt.chunk_checksums[chunk0..chunk0 + nchunks].to_vec(),
                    copies,
                });
                off += take_read;
            }
        }

        // 3. Execute parallel O_DIRECT pread + CPU checksum verification across 2-3 threads,
        //    overlapping H2D DMA on `engine.stream` with concurrent disk reads.
        let raw_fd = fd.raw();
        let ring = self.ring.clone();
        let n_tasks = tasks.len();
        let n_threads = READ_THREADS.min(n_tasks).max(1);
        let next_task = AtomicUsize::new(0);
        let aborted = std::sync::atomic::AtomicBool::new(false);
        let (res_tx, res_rx) = mpsc::channel::<Result<(RingGuard, Vec<(usize, usize, usize)>), String>>();

        let restore_err: Option<RestoreError> = thread::scope(|s| {
            for _ in 0..n_threads {
                let tasks_ref = &tasks;
                let next_ref = &next_task;
                let abort_ref = &aborted;
                let ring_ref = &ring;
                let tx_t = res_tx.clone();
                s.spawn(move || {
                    loop {
                        if abort_ref.load(Ordering::Acquire) {
                            break;
                        }
                        let idx = next_ref.fetch_add(1, Ordering::AcqRel);
                        if idx >= tasks_ref.len() {
                            break;
                        }
                        let task = &tasks_ref[idx];
                        let guard = ring_ref.acquire();
                        if abort_ref.load(Ordering::Acquire) {
                            break;
                        }
                        if let Err(e) = pread_all_direct(raw_fd, guard.host_ptr(), task.read_padded, task.file_offset) {
                            abort_ref.store(true, Ordering::Release);
                            let _ = tx_t.send(Err(e));
                            break;
                        }
                        let got = hash_chunks(guard.as_slice(task.read_padded));
                        if got != task.expected_chunks {
                            abort_ref.store(true, Ordering::Release);
                            let _ = tx_t.send(Err(format!(
                                "prefix disk: payload checksum mismatch at offset {}",
                                task.file_offset
                            )));
                            break;
                        }
                        if tx_t.send(Ok((guard, task.copies.clone()))).is_err() {
                            break;
                        }
                    }
                });
            }
            drop(res_tx);

            let mut in_flight_h2d: VecDeque<(RingGuard, Event)> = VecDeque::new();
            let mut first_err: Option<RestoreError> = None;

            for msg in res_rx {
                match msg {
                    Ok((guard, copies)) => {
                        if first_err.is_some() {
                            drop(guard);
                            continue;
                        }
                        // Drain the previous in-flight H2D buffer before queueing the next
                        // so reader threads and any active background writer always have
                        // free ring slots.
                        while let Some((g, ev)) = in_flight_h2d.pop_front() {
                            if let Err(e) = ev.sync() {
                                let _ = engine.rt.stream.sync();
                                first_err = Some(RestoreError::Fatal(format!("prefix disk: H2D sync: cuda {e}")));
                            }
                            drop(g);
                        }
                        if first_err.is_some() {
                            drop(guard);
                            continue;
                        }
                        let host_base = guard.host_ptr();
                        let mut h2d_err = None;
                        let mut h2d_enqueued = false;
                        for (buf_off, dev_ptr, len) in copies {
                            if let Err(e) = memcpy_async(
                                dev_ptr as *mut c_void,
                                unsafe { host_base.add(buf_off) } as *const c_void,
                                len,
                                MEMCPY_HOST_TO_DEVICE,
                                &engine.rt.stream,
                            ) {
                                h2d_err = Some(RestoreError::Fatal(format!("prefix disk: H2D async: cuda {e}")));
                                break;
                            }
                            h2d_enqueued = true;
                        }
                        if let Some(e) = h2d_err {
                            if h2d_enqueued {
                                let _ = engine.rt.stream.sync();
                            }
                            aborted.store(true, Ordering::Release);
                            first_err = Some(e);
                            drop(guard);
                            continue;
                        }
                        match Event::new().and_then(|ev| ev.record(&engine.rt.stream).map(|()| ev)) {
                            Ok(ev) => in_flight_h2d.push_back((guard, ev)),
                            Err(e) => {
                                if h2d_enqueued {
                                    let _ = engine.rt.stream.sync();
                                }
                                aborted.store(true, Ordering::Release);
                                first_err = Some(RestoreError::Fatal(format!("prefix disk: H2D event: cuda {e}")));
                                drop(guard);
                            }
                        }
                    }
                    Err(e) => {
                        aborted.store(true, Ordering::Release);
                        if first_err.is_none() {
                            first_err = Some(RestoreError::Corrupt(e));
                        }
                    }
                }
            }

            // Ensure all H2D copies complete before dropping their PinnedBuf guards.
            while let Some((guard, ev)) = in_flight_h2d.pop_front() {
                if let Err(e) = ev.sync() {
                    let _ = engine.rt.stream.sync();
                    if first_err.is_none() {
                        first_err = Some(RestoreError::Fatal(format!("prefix disk: H2D final sync: cuda {e}")));
                    }
                }
                drop(guard);
            }
            first_err
        });

        drop(fd);
        if let Some(err) = restore_err {
            if matches!(err, RestoreError::Corrupt(_)) {
                let _ = engine.rt.stream.sync();
                self.remove_corrupt(uid, &path, false);
            }
            return Err(err);
        }

        let calls: Vec<usize> = disk_e.calls.iter().copied().filter(|&c| c <= pos).collect();
        if let Some(e) = self.entries.iter_mut().find(|e| e.uid == uid) {
            e.stamp = stamp;
            if let Some(p) = e.points.iter_mut().find(|p| p.pos == pos) {
                p.stamp = stamp;
            }
        }
        self.stats.hits += 1;
        self.stats.hit_tokens += pos as u64;

        engine.set_seq_len(slot, pos);
        engine.restore_point_meta(slot, &point_meta);
        engine.set_head_rows(slot, mtp_rows);
        engine.prefix_cut(slot, pos);
        engine.runner.clear_mrope(slot);

        Ok(Restored { kind, head_next, calls, from_disk: true })
    }

    /// Check disk tier invariants at a quiescent point.
    pub fn check_invariants(&self, engine: &Engine) -> Result<(), String> {
        let mut seen = std::collections::BTreeSet::new();
        let mut sum = 0u64;
        for e in &self.entries {
            if !seen.insert(e.uid) {
                return Err(format!("disk/uids-unique: duplicate disk uid {}", e.uid));
            }
            if e.points.is_empty() {
                return Err(format!("disk/entries-have-points: disk entry {} has no points", e.uid));
            }
            if e.snap_bytes != engine.prefix_snapshot_bytes() {
                return Err(format!("disk/snap-size: entry {} snap_bytes mismatch", e.uid));
            }
            if !e.path.exists() {
                return Err(format!("disk/files-exist: entry {} missing {}", e.uid, e.path.display()));
            }
            sum += e.file_bytes;
        }
        if sum != self.used_bytes {
            return Err(format!("disk/used-bytes: tracked {} != summed {sum}", self.used_bytes));
        }
        if self.used_bytes > self.budget_bytes {
            return Err(format!(
                "disk/within-budget: used {} > budget {}",
                self.used_bytes, self.budget_bytes
            ));
        }
        Ok(())
    }
}

impl Drop for DiskTier {
    fn drop(&mut self) {
        // Wait for any in-flight spills and join the writer thread BEFORE
        // `Store` drops its CUDA arena, so no D2H can touch freed memory.
        let _ = self.flush();
        if let Some(tx) = self.tx.take() {
            let _ = tx.send(WriterMsg::Shutdown);
        }
        if let Some(h) = self.writer.take() {
            let _ = h.join();
        }
    }
}

/// Count how many 4 KiB pages of `path` are currently resident in the OS page
/// cache via `mincore(2)` (verification helper: proves O_DIRECT writes and
/// reads leave 0 pages cached).
pub fn file_resident_pages(path: &Path) -> Result<(usize, usize), String> {
    let c = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| format!("mincore: invalid path {}", path.display()))?;
    let fd = unsafe { libc::open(c.as_ptr(), libc::O_RDONLY) };
    if fd < 0 {
        return Err(format!("mincore: open {}: {}", path.display(), std::io::Error::last_os_error()));
    }
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::fstat(fd, &mut st) };
    if rc < 0 {
        unsafe { libc::close(fd) };
        return Err(format!("mincore: fstat: {}", std::io::Error::last_os_error()));
    }
    let len = st.st_size.max(0) as usize;
    if len == 0 {
        unsafe { libc::close(fd) };
        return Ok((0, 0));
    }
    let map = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, fd, 0) };
    unsafe { libc::close(fd) };
    if map == libc::MAP_FAILED {
        return Err(format!("mincore: mmap: {}", std::io::Error::last_os_error()));
    }
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let npages = len.div_ceil(page);
    let mut vec = vec![0u8; npages];
    let rc = unsafe { libc::mincore(map, len, vec.as_mut_ptr()) };
    unsafe { libc::munmap(map, len) };
    if rc < 0 {
        return Err(format!("mincore: {}", std::io::Error::last_os_error()));
    }
    let resident = vec.iter().filter(|&&b| (b & 1) != 0).count();
    Ok((resident, npages))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn writer_ident() -> WriterIdentity {
        WriterIdentity { fingerprint: [0xABu8; 32], model_fp: [0xCDu8; 32], trust_fp: [0xEFu8; 32] }
    }

    fn encoded_header() -> (Vec<u8>, HeaderLayout) {
        let tokens = vec![10u32, 20, 30, 40, 50];
        let calls = vec![3, 5];
        let sizes = vec![1024usize, 5000, 0];
        let snap_bytes = 6000usize;
        let meta = crate::runner::encode_u32_slice(&[111, 222]);
        let pts_meta = vec![(5usize, CachePoint::LiveEnd, 5usize, Some(99u32), meta.as_slice(), 42u64)];
        let mut layout = compute_layout(tokens.len(), calls.len(), &sizes, snap_bytes, &pts_meta);
        layout.ranges[0].chunk_checksums[0] = 0x1111;
        layout.ranges[1].chunk_checksums[0] = 0x2222;
        layout.points[0].chunk_checksums[0] = 0x3333;
        let encoded = encode_header(
            &writer_ident(),
            3,
            &[0x77u8; 32],
            7,
            1_700_000_000,
            5,
            snap_bytes,
            layout.total_file_bytes,
            layout.header_region_bytes,
            &tokens,
            &calls,
            &layout.ranges,
            &layout.points,
        );
        (encoded, layout)
    }

    #[test]
    fn header_roundtrip_and_corruption_controls() {
        let (encoded, layout) = encoded_header();
        assert_eq!(encoded.len(), layout.header_region_bytes as usize);
        let dec = decode_header(&encoded, PathBuf::from("entry.tpx"), layout.total_file_bytes).unwrap();
        assert_eq!(dec.ident.fingerprint, [0xABu8; 32]);
        assert_eq!(dec.ident.model_fp, [0xCDu8; 32]);
        assert_eq!(dec.ident.trust_fp, [0xEFu8; 32]);
        assert_eq!(dec.ident.lt_count, 3);
        assert_eq!(dec.ident.lt_chain, [0x77u8; 32]);
        assert_eq!(dec.entry.uid, 7);
        assert_eq!(dec.entry.tokens, vec![10u32, 20, 30, 40, 50]);
        assert_eq!(dec.entry.calls, vec![3, 5]);
        assert_eq!(dec.entry.ranges.iter().map(|r| r.exact_len as usize).collect::<Vec<_>>(), vec![1024, 5000, 0]);
        assert_eq!(dec.entry.points.len(), 1);
        assert_eq!(dec.entry.points[0].head_next, Some(99));
        assert_eq!(crate::runner::decode_u32_slice(&dec.entry.points[0].point_meta), vec![111, 222]);

        // Negative control 1: single-bit flip in header fails checksum.
        let mut flipped = encoded.clone();
        flipped[30] ^= 0x01;
        assert!(matches!(
            decode_header(&flipped, PathBuf::from("entry.tpx"), layout.total_file_bytes),
            Err(HeaderErr::Corrupt(_))
        ));

        // Negative control 2: truncated file size fails check.
        assert!(matches!(
            decode_header(&encoded, PathBuf::from("entry.tpx"), layout.total_file_bytes - 4096),
            Err(HeaderErr::Corrupt(_))
        ));

        // Negative control 3: torn magic (all zeros) fails check.
        let mut torn = encoded.clone();
        torn[0..8].fill(0);
        assert!(matches!(
            decode_header(&torn, PathBuf::from("entry.tpx"), layout.total_file_bytes),
            Err(HeaderErr::Corrupt(_))
        ));
    }

    /// The version is read before any length field, so a layout that moved
    /// `header_region_bytes` is kept as newer, never deleted as corrupt.
    #[test]
    fn header_version_is_checked_first() {
        // a 120-byte v2 buffer is Older(2), not Corrupt, and carries #98's model digest
        let mut v2 = vec![0u8; 120];
        v2[0..8].copy_from_slice(&MAGIC);
        v2[8..12].copy_from_slice(&2u32.to_le_bytes());
        v2[24..56].copy_from_slice(&[0x5Au8; 32]);
        match decode_header(&v2, PathBuf::from("entry.tpx"), 120) {
            Err(HeaderErr::Older { ver, v2_model, file_bytes }) => {
                assert_eq!(ver, 2);
                assert_eq!(v2_model, Some([0x5Au8; 32]));
                assert_eq!(file_bytes, 120);
            }
            other => panic!("expected Older(2), got {}", match other {
                Ok(_) => "a decoded header".to_string(),
                Err(e) => format!("{e:?}"),
            }),
        }
        // a truncated v2 buffer cannot carry the fingerprint: Corrupt, never a panic
        assert!(matches!(
            decode_header(&v2[..40], PathBuf::from("entry.tpx"), 40),
            Err(HeaderErr::Corrupt(_))
        ));
        // ver 0 is corrupt
        let mut zero = v2.clone();
        zero[8..12].copy_from_slice(&0u32.to_le_bytes());
        assert!(matches!(decode_header(&zero, PathBuf::from("entry.tpx"), 120), Err(HeaderErr::Corrupt(_))));
        // an older layout that is not v2 has no model digest to compare
        let mut v1 = v2.clone();
        v1[8..12].copy_from_slice(&1u32.to_le_bytes());
        assert!(matches!(
            decode_header(&v1, PathBuf::from("entry.tpx"), 120),
            Err(HeaderErr::Older { ver: 1, v2_model: None, .. })
        ));
        // ver 4 is Newer, whatever its header_region_bytes says
        let (encoded, layout) = encoded_header();
        let mut newer = encoded.clone();
        newer[8..12].copy_from_slice(&4u32.to_le_bytes());
        newer[16..24].copy_from_slice(&0xdead_beefu64.to_le_bytes());
        assert!(matches!(
            decode_header(&newer, PathBuf::from("entry.tpx"), layout.total_file_bytes),
            Err(HeaderErr::Newer(4))
        ));
        // a v3 header with a garbage header_region_bytes is still Corrupt
        let mut bogus = encoded.clone();
        bogus[16..24].copy_from_slice(&0xdead_beefu64.to_le_bytes());
        assert!(matches!(
            decode_header(&bogus, PathBuf::from("entry.tpx"), layout.total_file_bytes),
            Err(HeaderErr::Corrupt(_))
        ));
        // the caller maps an older layout by its v2 model digest
        let me = StoreIdentity { model: [0x5Au8; 32], full: [1; 32], trusted: [2; 32], trust: false };
        assert!(older_is_stale(Some([0x5Au8; 32]), &me));
        assert!(!older_is_stale(Some([0x5Bu8; 32]), &me));
        assert!(!older_is_stale(None, &me));
    }

    fn me() -> StoreIdentity {
        StoreIdentity { model: [0x01u8; 32], full: [0x02u8; 32], trusted: [0x03u8; 32], trust: false }
    }

    fn header_for(me: &StoreIdentity, lt_count: u64, lt_chain: [u8; 32]) -> HeaderIdent {
        HeaderIdent {
            model_fp: me.model,
            fingerprint: me.full,
            trust_fp: me.trusted,
            lt_count,
            lt_chain,
        }
    }

    #[test]
    fn verdict_ours_foreign_and_stale() {
        let picks = [[8, 16, 32, 64, 3], [8, 16, 64, 64, 1]];
        let lt = LtChain::from_picks(&picks);
        let (count, head) = lt.head();
        let id = me();
        assert_eq!(verdict(&header_for(&id, count, head), &id, &lt), Verdict::Ours);

        // another model
        let mut other = header_for(&id, count, head);
        other.model_fp = [0x99u8; 32];
        assert_eq!(verdict(&other, &id, &lt), Verdict::Foreign);

        // another build (B differs)
        let mut stale = header_for(&id, count, head);
        stale.fingerprint = [0x42u8; 32];
        assert_eq!(verdict(&stale, &id, &lt), Verdict::Stale);

        // another pick table: a diverged pick, and a reader with fewer picks
        let diverged = LtChain::from_picks(&[[8, 16, 32, 64, 3], [8, 16, 64, 64, 2]]);
        let (_, d) = diverged.head();
        assert_eq!(verdict(&header_for(&id, count, d), &id, &lt), Verdict::Stale);
        let shorter = LtChain::from_picks(&picks[..1]);
        assert_eq!(verdict(&header_for(&id, count, head), &id, &shorter), Verdict::Stale);
        // a header written with no picks at all is ours for an empty reader
        let empty = LtChain::from_picks(&[]);
        let (_, seed) = empty.head();
        assert_eq!(verdict(&header_for(&id, 0, seed), &id, &lt), Verdict::Ours);
    }

    #[test]
    fn verdict_trust_and_trust_written_entries() {
        let picks = [[8, 16, 32, 64, 3]];
        let lt = LtChain::from_picks(&picks);
        let (count, head) = lt.head();
        let normal = me();
        let trust = StoreIdentity { trust: true, ..normal };

        // a trust reader compares trust_fp: another kernel is accepted
        let mut other_kernel = header_for(&normal, count, head);
        other_kernel.fingerprint = [0x42u8; 32];
        assert_eq!(verdict(&other_kernel, &trust, &lt), Verdict::Ours);
        // ... but another knob (a different trust_fp) is not
        let mut other_knob = header_for(&normal, count, head);
        other_knob.trust_fp = [0x43u8; 32];
        assert_eq!(verdict(&other_knob, &trust, &lt), Verdict::Stale);
        // ... and neither is another model
        let mut other_model = header_for(&normal, count, head);
        other_model.model_fp = [0x99u8; 32];
        assert_eq!(verdict(&other_model, &trust, &lt), Verdict::Foreign);

        // a trust-written entry carries the trust digest in `fingerprint`: a
        // normal process of the same build must treat it as stale, and another
        // trust process as its own
        let written = HeaderIdent {
            model_fp: normal.model,
            fingerprint: normal.trusted,
            trust_fp: normal.trusted,
            lt_count: count,
            lt_chain: head,
        };
        assert_eq!(verdict(&written, &normal, &lt), Verdict::Stale);
        assert_eq!(verdict(&written, &trust, &lt), Verdict::Ours);
    }

    #[test]
    fn removal_counters_bump_exactly_one_and_stale_keeps_the_file() {
        let dir = std::env::temp_dir().join(format!("tenyak-prefixdisk-rm-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("entry-0000000000000001.tpx");
        fs::write(&path, b"x").unwrap();
        let entry = |uid: u64| DiskEntry {
            uid,
            path: path.clone(),
            file_bytes: 4096,
            created_unix: 0,
            stamp: 0,
            tokens: vec![1],
            calls: vec![],
            head_rows: 0,
            snap_bytes: 0,
            ranges: vec![],
            points: vec![],
        };
        let mut entries = vec![entry(1)];
        let mut used = 4096u64;
        let mut stats = DiskStats::default();

        // stale: dropped from the index, file kept, only `stale` moves
        remove_from(&mut entries, &mut used, &mut stats, 1, &path, false, Removal::Stale);
        assert!(path.exists(), "a stale entry is never unlinked automatically");
        assert!(entries.is_empty());
        assert_eq!(used, 0);
        assert_eq!((stats.stale, stats.stale_bytes, stats.corrupt, stats.fingerprint_mismatches), (1, 4096, 0, 0));

        // foreign: the same, with the mismatch counter
        let mut entries = vec![entry(2)];
        let mut used = 4096u64;
        let mut stats = DiskStats::default();
        remove_from(&mut entries, &mut used, &mut stats, 2, &path, false, Removal::Foreign);
        assert!(path.exists(), "another model's entry is never unlinked");
        assert_eq!((stats.stale, stats.corrupt, stats.fingerprint_mismatches), (0, 0, 1));

        // corrupt: unlinked, and counted as corrupt
        let mut entries = vec![entry(3)];
        let mut used = 4096u64;
        let mut stats = DiskStats::default();
        remove_from(&mut entries, &mut used, &mut stats, 3, &path, true, Removal::Corrupt);
        assert!(!path.exists());
        assert_eq!((stats.stale, stats.corrupt, stats.expired), (0, 1, 0));

        // expired: unlinked, and counted as expired
        fs::write(&path, b"x").unwrap();
        let mut stats = DiskStats::default();
        remove_from(&mut vec![entry(4)], &mut 4096, &mut stats, 4, &path, true, Removal::Expired);
        assert!(!path.exists());
        assert_eq!((stats.corrupt, stats.expired), (0, 1));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn dir_lock_shared_blocks_exclusive_and_a_downgrade_frees_it() {
        let dir = std::env::temp_dir().join(format!("tenyak-prefixdisk-lock-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        // a tier holds the lock shared
        let a = open_dir_lock(&dir).unwrap();
        flock(&a, libc::LOCK_SH).unwrap();
        // a prune on a second descriptor is refused, exactly as for another process
        let b = open_dir_lock(&dir).unwrap();
        let err = flock(&b, libc::LOCK_EX | libc::LOCK_NB).unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::WouldBlock);
        // two shared holders do not conflict
        flock(&b, libc::LOCK_SH).unwrap();
        drop(b);
        drop(a);

        // a pruner takes it exclusively, then downgrades
        let c = open_dir_lock(&dir).unwrap();
        flock(&c, libc::LOCK_EX | libc::LOCK_NB).unwrap();
        let d = open_dir_lock(&dir).unwrap();
        assert_eq!(
            flock(&d, libc::LOCK_EX | libc::LOCK_NB).unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
        flock(&c, libc::LOCK_SH).unwrap();
        // after the downgrade a second shared lock succeeds and no prune can
        flock(&d, libc::LOCK_SH).unwrap();
        assert_eq!(
            flock(&d, libc::LOCK_EX | libc::LOCK_NB).unwrap_err().kind(),
            std::io::ErrorKind::WouldBlock
        );
        drop(c);
        drop(d);

        // the lock file is never unlinked, so every open shares one inode
        assert!(dir.join(LOCK_FILE).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn direct_alignment_rejects_unaligned_without_fallback() {
        assert!(check_direct_alignment(4096 as *const u8, 4096, 0).is_ok());
        assert!(check_direct_alignment(4097 as *const u8, 4096, 0).is_err());
        assert!(check_direct_alignment(4096 as *const u8, 4095, 0).is_err());
        assert!(check_direct_alignment(4096 as *const u8, 4096, 512).is_err());
    }
}

#[cfg(test)]
mod bufspec_c4_tests {
    //! CPU only: the disk tier's pinned staging ring.
    use super::*;

    /// One aligned pinned slot per ring position: 4 MiB below a 512 MiB disk
    /// budget, 64 MiB above it.
    #[test]
    fn bufspec_prefix_disk_ring_table() {
        for (count, slot_bytes) in [(RING_SLOTS, SMALL_RING_SLOT_BYTES), (RING_SLOTS, RING_SLOT_BYTES)] {
            let ctx = format!("count={count} slot={slot_bytes}");
            let table = PinnedRing::specs(count, slot_bytes);
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(table.rows().len(), count, "{ctx}");
            for (i, row) in table.rows().iter().enumerate() {
                assert_eq!(row.key(), ("staging", Some(i)), "{ctx}");
                assert_eq!(row.backing, tenyak_cuda::bufspec::BufBacking::Pinned, "{ctx}");
                assert_eq!(row.spec.bytes, slot_bytes, "{ctx}");
            }
            assert_eq!(
                table.total(tenyak_cuda::bufspec::BufBacking::Pinned).unwrap(),
                count * slot_bytes,
                "{ctx}"
            );
            assert_eq!(table.committed().unwrap(), 0, "{ctx}");
        }
    }
}
