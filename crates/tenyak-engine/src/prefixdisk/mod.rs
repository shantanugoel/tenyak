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

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread::{self, JoinHandle};

use tenyak_cuda::Event;

use crate::fingerprint::{path_knob_names, with_build_identity, BuildIdentity, LtChain};
use crate::forward::Engine;
use crate::prefix::{CachePoint, IdentityTweak};
use crate::prefixstore::{AuxId, AuxRows};

use format::model_digest;
use index::scan_dir;
use io::{pwrite_all_direct, DirectFd, PinnedRing};
use writer::{writer_loop, WriterMsg};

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
pub(crate) const FORMAT_VERSION: u32 = 4;
const FIXED_HEADER_LEN: usize = 224;
const CHECKSUM_FIELD_OFF: usize = 216;
/// Most aux banks a header may frame.
const MAX_AUX_BANKS: usize = 8;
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
    /// Entries of this model written by another build or numerics, and every
    /// entry of an older store layout: kept on disk, never indexed, outside
    /// `budget_bytes`.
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
    /// Delete the stale entries, under the exclusive directory lock.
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

/// One drafter bank an entry frames beside the trunk's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DiskAuxBank {
    pub id: AuxId,
    pub kind: AuxRows,
    /// Trunk: the entry's tokens.  Own: the drafter's own rows.
    pub rows: usize,
}

/// A point's row count in each of `banks`: a trunk bank's is the point's
/// position, one with its own counter takes the point's `own` rows.
pub(crate) fn point_bank_rows(banks: &[DiskAuxBank], pos: usize, own: usize) -> Vec<usize> {
    banks.iter().map(|b| b.kind.of(pos, own)).collect()
}

/// The entry's own aux rows (0 without a bank with its own counter), and where
/// that bank is in `banks`.
pub(crate) fn own_bank(banks: &[DiskAuxBank]) -> Option<(usize, usize)> {
    banks.iter().enumerate().find(|(_, b)| b.kind == AuxRows::Own).map(|(i, b)| (i, b.rows))
}

/// Whether an entry's banks are the engine's, in order.
pub(crate) fn banks_match(entry: &[DiskAuxBank], engine: &[DiskAuxBank]) -> bool {
    entry.len() == engine.len() && entry.iter().zip(engine).all(|(a, b)| (a.id, a.kind) == (b.id, b.kind))
}

/// One resume point stored on disk.
#[derive(Clone, Debug)]
pub(crate) struct DiskPoint {
    pub pos: usize,
    pub kind: CachePoint,
    /// Rows in each of the entry's aux banks, in their order.
    pub aux_rows: Vec<usize>,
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
    pub aux_banks: Vec<DiskAuxBank>,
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
    /// The drafter's own rows.
    pub aux_rows: usize,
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
    pub aux_banks: Vec<DiskAuxBank>,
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
    /// The drafter's own rows.
    pub aux_rows: usize,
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
    /// An older layout, of which only the magic and version are read: stale.
    Older { ver: u32, file_bytes: u64 },
    /// A layout from the future: kept, never pruned.
    Newer(u32),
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

// ------------------------------------------------------------------ DiskTier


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

        // A prune runs in two phases: delete the stale entries under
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
                "[tenyak] prefix disk: skipped {} stale entries ({:.1} GiB) from another build, numerics or store layout \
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

mod format;
mod index;
mod io;
mod restore;
mod spill;
mod writer;
#[cfg(test)]
mod tests;

pub use format::{align_up, align_up_u64};
pub use io::file_resident_pages;
