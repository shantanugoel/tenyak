//! The prefix store (`--prefix-cache-gb`): cached prefixes kept beyond the
//! slots, so more conversations stay warm than there are slots.
//!
//! With the prefix cache alone a cached prefix lives in a slot, and a slot
//! that another conversation takes loses it.  With the store, an idle slot
//! about to lose everything it holds (taken by a request that reuses none of
//! it, a hit copied in from elsewhere, an `n > 1` choice, or the pooled KV
//! cache evicting it) is first copied here, at its actual length:
//!
//! * the positional rows `[0, len)`: every QSA layer's KV rows (in the
//!   cache's dtype, scales inside each row), the pooled indexer keys of the
//!   complete groups, and the MTP head's rows and keys;
//! * its resume points, each a copy of the running state (the same pieces
//!   as a prefix-cache snapshot): the live end, and the snapshots the slot
//!   holds in the pool, at most [`crate::prefix::PrefixConfig::checkpoints`]
//!   of them, the most recently used.
//!
//! A prompt is matched against the store's entries as against the slots
//! (deepest resume point wins; a slot wins a tie), and a hit copies the rows
//! `[0, r)` and the running state at `r` into a free slot: the same bits a
//! copy between slots gives, so the same exactness ([`crate::prefix`]).
//!
//! When a slot that was restored from an entry is stored again, it carries
//! that entry's rows `[0, r)` bit for bit, so the old entry's points up to
//! `r` are taken out of it, and an entry left with no points is dropped: a
//! conversation's next turns supersede its earlier ones instead of piling
//! up.  The message boundaries among them move into the new entry (no
//! copy); an earlier turn's live end, prompt end and tail are let go.
//!
//! Memory is one arena of the configured size, allocated up front and cut
//! into 2 MiB blocks; an entry's rows and each of its points take a run of
//! blocks (scattered runs when the arena is fragmented, at the cost of more
//! copies).  Entries are evicted least recently used (saved or hit) first,
//! except that an entry restored at its live end goes before any other: a
//! slot then holds all its rows and carries on from there.
//! Every copy goes on the engine's stream, so it is ordered with every
//! forward and with reuse of the blocks.

use std::cell::Cell;
use std::collections::BTreeSet;
use std::os::raw::c_void;
use std::path::PathBuf;

use tenyak_cuda::{DeviceBuf, Event, Stream};

use crate::forward::Engine;
use crate::prefix::CachePoint;
use crate::prefixdisk::{DiskAuxBank, 
    align_up_u64, DevSlice, DirectPointDesc, DiskEntry, DiskTier, ExtentsSpillJob, RestoreError,
    SpillPointDesc, DIRECT_ALIGN,
};
use crate::state::{copy_device_to_device, KvBank};

/// The arena's allocation unit.
pub const BLOCK: usize = 2 << 20;

/// What the store has done, for `/health`, `/metrics` and checks.
#[derive(Clone, Copy, Debug, Default)]
pub struct StoreStats {
    /// Slots copied in, and the resume points they brought (moved ones
    /// included).
    pub saves: u64,
    pub saved_points: u64,
    /// Entries evicted to make room.
    pub evictions: u64,
    /// Entries dropped because a newer one took over all their points.
    pub superseded: u64,
    /// Slots not stored: even the live end and its rows did not fit.
    pub skipped: u64,
    /// Bytes held (blocks in use) and the arena's size.
    pub used_bytes: u64,
    pub budget_bytes: u64,
    /// Entries and resume points held.
    pub entries: u64,
    pub points: u64,
    /// O_DIRECT disk spill tier counters and occupancy (issue #41).
    pub disk_enabled: bool,
    pub disk_used_bytes: u64,
    pub disk_budget_bytes: u64,
    pub disk_entries: u64,
    pub disk_points: u64,
    pub disk_writes: u64,
    pub disk_hits: u64,
    pub disk_hit_tokens: u64,
    pub disk_evictions: u64,
    pub disk_expired: u64,
    pub disk_corrupt: u64,
    pub disk_skipped: u64,
    pub disk_fingerprint_mismatches: u64,
    /// Disk entries of this model written by another build or numerics, and
    /// entries of an older store layout: kept on disk, never indexed, outside
    /// the budget (issue #99).
    pub disk_stale: u64,
    pub disk_stale_bytes: u64,
    /// Stale disk entries `--prefix-store-prune` unlinked.
    pub disk_pruned: u64,
    pub disk_pruned_bytes: u64,
}

/// A run of blocks: `(byte offset in the arena, bytes)` extents, in order.
#[derive(Default)]
pub(crate) struct Blob {
    ext: Vec<(usize, usize)>,
}

/// Total bytes covered by a blob's extents.
fn blob_bytes(b: &Blob) -> usize {
    b.ext.iter().map(|&(_, len)| len).sum()
}

/// Blocks a blob holds (`Blob::ext` is `(offset, bytes)`, always whole blocks).
fn blob_blocks(b: &Blob) -> usize {
    b.ext.iter().map(|&(_, len)| len / BLOCK).sum()
}

/// Blocks an entry holds (its rows blob plus every resume point's state blob).
fn entry_blocks(e: &StoreEntry) -> usize {
    blob_blocks(&e.rows) + e.points.iter().map(|p| blob_blocks(&p.state)).sum::<usize>()
}

/// One resume point of an entry.
pub(crate) struct StorePoint {
    pub pos: usize,
    pub kind: CachePoint,
    pub aux_rows: usize,
    pub head_next: Option<u32>,
    pub point_meta: Vec<u8>,
    /// Last saved or restored.
    pub stamp: u64,
    state: Blob,
}

/// One stored prefix.
pub(crate) struct StoreEntry {
    pub uid: u64,
    /// The tokens of the rows `[0, len)`.
    pub tokens: Vec<u32>,
    /// Ends of the prefill calls that built them (recording only).
    pub calls: Vec<usize>,
    /// The drafter's own rows held (`<= len`, 0 without its own counter).
    pub aux_rows: usize,
    /// Bytes of each positional range, in [`Engine::store_ranges`] order, at
    /// `(len, aux_rows)`.
    sizes: Vec<usize>,
    rows: Blob,
    pub points: Vec<StorePoint>,
    /// Last saved or hit, for eviction.
    pub stamp: u64,
    /// Restored at its live end: a slot holds all of its rows and goes on
    /// from there (when that slot is stored, this entry's points move to
    /// the new one), so it is evicted before any other.
    pub in_slot: bool,
    /// True while the background O_DIRECT writer thread is reading this
    /// entry's L1 arena blocks (blocks are pinned until the spill finishes).
    spilling: bool,
    /// True once a valid copy of this entry has been fsync'd to L2 disk.
    on_disk: bool,
    /// True after a disk spill attempt failed (e.g. ENOSPC or exceeds disk
    /// budget) so we do not retry-storm or keep L1 blocks pinned.
    disk_failed: bool,
}

/// What a resume point needs restored, for [`Store::restore`].
pub(crate) struct Restored {
    pub kind: CachePoint,
    pub head_next: Option<u32>,
    pub calls: Vec<usize>,
    pub from_disk: bool,
}

/// Which part of the positional rows a range is (for the negative controls).
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Part {
    Kv,
    Idx,
    Aux,
}

/// Which drafter bank an aux bank is.  The ids are written to disk: append only.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AuxId {
    MtpKv = 1,
    DsparkKv = 2,
}

impl AuxId {
    pub(crate) fn from_u32(v: u32) -> Option<Self> {
        match v {
            1 => Some(Self::MtpKv),
            2 => Some(Self::DsparkKv),
            _ => None,
        }
    }

    /// Name of the bank's KV rows in a state digest.
    pub(crate) fn kv_part_name(self) -> &'static str {
        match self {
            Self::MtpKv => "aux kv mtp",
            Self::DsparkKv => "aux kv dspark",
        }
    }

    /// Name of the bank's pooled keys in a state digest.
    pub(crate) fn keys_part_name(self) -> &'static str {
        match self {
            Self::MtpKv => "aux keys mtp",
            Self::DsparkKv => "aux keys dspark",
        }
    }
}

/// How many rows of an aux bank go with `r` rows of the trunk.  The codes are
/// written to disk.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AuxRows {
    /// Always the trunk's rows.
    Trunk = 0,
    /// The drafter's own row counter ([`Engine::aux_rows`]).
    Own = 1,
}

impl AuxRows {
    pub(crate) fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Trunk),
            1 => Some(Self::Own),
            _ => None,
        }
    }

    pub(crate) fn of(self, trunk: usize, own: usize) -> usize {
        match self {
            Self::Trunk => trunk,
            Self::Own => own,
        }
    }
}

/// A drafter's positional rows that the store keeps and a slot copy moves
/// beside the trunk's ([`crate::spec::DrafterOps::prefix_banks`]).
pub(crate) struct AuxBank<'a> {
    pub id: AuxId,
    pub bank: &'a KvBank,
    /// Whether the bank's pooled indexer keys go with its rows.
    pub keys: bool,
    pub rows: AuxRows,
}

impl AuxBank<'_> {
    /// The bank's device ranges of `slot` next to `r` trunk rows.
    pub(crate) fn ranges(&self, slot: usize, r: usize, own: usize) -> Vec<(*mut c_void, usize)> {
        self.bank.positional(slot, self.rows.of(r, own), true, self.keys)
    }

    /// What the model digest hashes: id, rows rule, number of ranges and bytes per row.
    pub(crate) fn layout(&self) -> (u32, u32, u64, u64) {
        let per_layer = 2 + (self.keys && self.bank.idx_k.is_some()) as usize;
        (
            self.id as u32,
            self.rows as u32,
            (self.bank.kv_k.layers * per_layer) as u64,
            (self.bank.kv_k.layers * 2 * self.bank.kv_row) as u64,
        )
    }
}

/// A point offered to [`Store::save`].
pub(crate) struct NewPoint {
    pub pos: usize,
    pub kind: CachePoint,
    pub aux_rows: usize,
    pub head_next: Option<u32>,
    pub point_meta: Vec<u8>,
    pub stamp: u64,
    pub from: PointSource,
}

/// Where a new point's running state is copied from.
pub(crate) enum PointSource {
    /// The slot's own state (its live end).
    Slot(usize),
    /// A pool snapshot: the device address of its segment.
    Pool(*mut c_void),
    /// An older entry's point, moved over (no copy).
    Moved(Blob),
}

pub(crate) struct Store {
    /// L2 O_DIRECT disk spill tier.  Declared BEFORE `arena` so `DiskTier::drop`
    /// flushes and joins the async writer thread before `cudaFree(arena)`.
    disk: Option<DiskTier>,
    arena: Option<DeviceBuf>,
    free: BTreeSet<usize>,
    nblocks: usize,
    pub entries: Vec<StoreEntry>,
    stats: StoreStats,
    /// Verification only: an injected failure in [`Store::copy`].
    fault: Cell<StoreFault>,
    /// Calls to [`Store::copy`] since the knob was armed.
    fault_calls: Cell<u32>,
}

/// Verification only: inject a failure into the prefix store's device copies.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StoreFault {
    #[default]
    None,
    /// The `call`-th `Store::copy` call after arming (1-based) fails, `after`
    /// bytes into it; the knob then disarms itself.  `call == 0` never fires.
    Nth { call: u32, after: usize },
    /// Every `Store::copy` call fails `after` bytes into it, until re-armed.
    Always { after: usize },
}

/// Verification only (`schedcheck --invariants`): break exactly one prefix-store
/// invariant on purpose, so the checker has something to catch.  Every variant
/// mutates host-side metadata alone -- never a `DeviceBuf`, never a raw
/// pointer, never a CUDA call -- and [`Store::restore_for_test`] puts the exact
/// prior value back.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreCorrupt {
    /// `store/blocks-in-range`: a free block past the arena.
    BlocksInRange,
    /// `store/blocks-disjoint`: a free block an entry holds.
    BlocksDisjoint,
    /// `store/blocks-conserved`: a block that is neither free nor held.
    BlocksConserved,
    /// `store/entries-have-points`: an entry with no resume point.
    EntriesHavePoints,
    /// `store/uids-unique`: two entries with one uid.
    UidsUnique,
    /// `store/sizes-match`: an entry with one recorded size too many.
    SizesMatch,
    /// `store/rows-fit`: an entry whose rows blob is one byte short.
    RowsFit,
    /// `store/point-fits`: a resume point past the entry's tokens.
    PointFits,
    /// `store/point-state-size`: a resume point holding too much state.
    PointStateSize,
}

/// What [`Store::corrupt_for_test`] replaced, for [`Store::restore_for_test`].
/// Dropping it leaves the corruption in place.
#[doc(hidden)]
#[must_use = "hand this to Store::restore_for_test, or the corruption stays"]
pub struct StoreUndo(StoreUndoInner);

enum StoreUndoInner {
    FreeRemoved(usize),
    FreeInserted(usize),
    Points(usize, Vec<StorePoint>),
    Uid(usize, u64),
    SizesPopped(usize),
    SizeAt(usize, usize, usize),
    PointPos(usize, usize, usize),
    StateExt(usize, usize, usize, usize),
}

impl Store {
    /// The one row the RAM arena is allocated from: whole 2 MiB blocks, and no
    /// row at all for a disk-only store.
    pub(crate) fn specs(nblocks: usize) -> tenyak_cuda::bufspec::BufTable {
        let rows: Vec<tenyak_cuda::bufspec::BufRow> = if nblocks == 0 {
            Vec::new()
        } else {
            vec![tenyak_cuda::bufspec::BufRow::device("arena", nblocks * BLOCK)]
        };
        tenyak_cuda::bufspec::BufTable::from_rows("prefix store arena", rows)
    }

    /// An arena of `bytes` (rounded down to whole blocks; 0 allowed when a disk
    /// tier is configured), plus an optional O_DIRECT disk spill tier.
    pub fn new(
        bytes: usize,
        disk_dir: Option<PathBuf>,
        disk_bytes: u64,
        disk_ttl_secs: u64,
        engine: &Engine,
        disk_opts: crate::prefixdisk::DiskOpts,
    ) -> Result<Self, String> {
        let nblocks = bytes / BLOCK;
        if bytes > 0 && nblocks == 0 {
            return Err(format!("prefix store: {bytes} bytes is less than one {BLOCK}-byte block"));
        }
        if nblocks == 0 && disk_dir.is_none() {
            return Err(format!("prefix store: {bytes} bytes is less than one {BLOCK}-byte block"));
        }
        let _scope = tenyak_cuda::memledger::scope("prefix store arena");
        let arena = if nblocks > 0 {
            let table = Self::specs(nblocks);
            let mut cur = table.cursor().map_err(|e| e.to_string())?;
            let arena = cur.alloc_device("arena", None).map_err(|e| match e {
                tenyak_cuda::bufspec::BufAllocError::Cuda { row, code } => {
                    format!("prefix store: {} bytes: cuda {code}", row.spec.bytes)
                }
                other => other.to_string(),
            })?;
            cur.finish().map_err(|e| e.to_string())?;
            Some(arena)
        } else {
            None
        };
        let disk = match disk_dir {
            Some(dir) => Some(DiskTier::new(dir, disk_bytes, disk_ttl_secs, engine, disk_opts)?),
            None => None,
        };
        Ok(Self {
            disk,
            arena,
            free: (0..nblocks).collect(),
            nblocks,
            entries: Vec::new(),
            stats: StoreStats::default(),
            fault: Cell::new(StoreFault::None),
            fault_calls: Cell::new(0),
        })
    }

    pub fn disk_entries(&self) -> &[DiskEntry] {
        self.disk.as_ref().map_or(&[], DiskTier::entries)
    }

    pub fn max_disk_uid(&self) -> u64 {
        self.disk.as_ref().map_or(0, DiskTier::max_uid)
    }

    pub fn disk_fingerprint(&self) -> Option<[u8; 32]> {
        self.disk.as_ref().map(DiskTier::fingerprint)
    }

    /// Drain completed async disk spills, unpinning their L1 blocks and
    /// clearing `on_disk` for any L1 entry whose disk copy was evicted/expired.
    /// Does NOT start any new spill (safe between `can_save` and `save`).
    pub fn drain_disk(&mut self, protect: Option<u64>) {
        let Some(disk) = self.disk.as_mut() else {
            return;
        };
        let (finished, evicted) = disk.poll(protect);
        self.apply_disk_events(finished, evicted);
    }

    fn apply_disk_events(&mut self, finished: Vec<crate::prefixdisk::SpillFinished>, evicted: Vec<u64>) {
        for uid in evicted {
            if let Some(e) = self.entries.iter_mut().find(|e| e.uid == uid) {
                e.on_disk = false;
            }
        }
        for fin in finished {
            if let Some(e) = self.entries.iter_mut().find(|e| e.uid == fin.uid) {
                e.spilling = false;
                if fin.result.is_ok() {
                    e.on_disk = true;
                } else {
                    e.disk_failed = true;
                }
            }
            if let Err(err) = fin.result {
                eprintln!("[tenyak] prefix disk: async spill of entry {} failed ({err})", fin.uid);
            }
        }
    }

    /// Drain completed async disk spills, unpinning their L1 blocks, and
    /// kick off the next unspilled L1 entry if the writer is idle.
    pub fn poll_disk(&mut self, engine: &Engine, protect: Option<u64>) {
        self.drain_disk(protect);
        self.maybe_start_disk_spill(engine, None);
    }

    /// Block until all in-flight async disk spills finish and unpin L1 blocks.
    pub fn flush_disk(&mut self) {
        let Some(disk) = self.disk.as_mut() else {
            return;
        };
        let (finished, evicted) = disk.flush();
        self.apply_disk_events(finished, evicted);
    }

    /// If the background writer is idle, start spilling the oldest unspilled
    /// L1 entry (or `prefer_uid`) asynchronously to disk.
    fn maybe_start_disk_spill(&mut self, engine: &Engine, prefer_uid: Option<u64>) {
        if self.nblocks == 0 {
            return;
        }
        let Some(disk) = self.disk.as_ref() else {
            return;
        };
        if disk.is_writer_busy() {
            return;
        }
        let pick = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| !e.on_disk && !e.spilling && !e.disk_failed && !e.in_slot)
            .min_by_key(|(_, e)| (Some(e.uid) != prefer_uid, e.stamp))
            .map(|(i, _)| i);
        let Some(i) = pick else {
            return;
        };
        let Some(arena) = self.arena.as_ref() else {
            return;
        };
        let base = arena.as_ptr() as usize;
        let snap_bytes = engine.prefix_snapshot_bytes();
        let ev = match Event::new().and_then(|ev| ev.record(&engine.rt.stream).map(|()| ev)) {
            Ok(ev) => ev,
            Err(e) => {
                eprintln!("[tenyak] prefix disk: event record failed (cuda {e})");
                return;
            }
        };
        let e = &self.entries[i];
        // Slice `e.rows` extents per range in `e.sizes` order.
        let mut ranges = Vec::with_capacity(e.sizes.len());
        let mut at = 0usize;
        for &sz in &e.sizes {
            ranges.push(blob_slices(&e.rows, base, at, sz));
            at += sz;
        }
        let points: Vec<SpillPointDesc> = e
            .points
            .iter()
            .map(|p| SpillPointDesc {
                pos: p.pos,
                kind: p.kind,
                aux_rows: p.aux_rows,
                head_next: p.head_next,
                point_meta: p.point_meta.clone(),
                stamp: p.stamp,
                extents: blob_slices(&p.state, base, 0, snap_bytes),
            })
            .collect();
        let job = ExtentsSpillJob {
            uid: e.uid,
            tokens: e.tokens.clone(),
            calls: e.calls.clone(),
            aux_banks: engine.disk_aux_banks(e.tokens.len(), e.aux_rows),
            snap_bytes,
            sizes: e.sizes.clone(),
            stamp: e.stamp,
            ranges,
            points,
            ready_event: ev,
            // filled by `start_spill_from_extents` from the tier's pick chain
            lt_count: 0,
            lt_chain: [0u8; 32],
        };
        if let Some(disk) = self.disk.as_mut() {
            match disk.start_spill_from_extents(job) {
                Ok(true) => {
                    self.entries[i].spilling = true;
                }
                Ok(false) => {}
                Err(err) => {
                    self.entries[i].disk_failed = true;
                    eprintln!("[tenyak] prefix disk: start spill failed ({err})");
                }
            }
        }
    }

    /// Verification only: inject a failure into [`Store::copy`].  Resets the
    /// call counter; `Nth { call: 0, .. }` never fires and is mapped to `None`.
    #[doc(hidden)]
    pub(crate) fn set_fault(&self, f: StoreFault) {
        let f = match f {
            StoreFault::Nth { call: 0, .. } => StoreFault::None,
            other => other,
        };
        self.fault.set(f);
        self.fault_calls.set(0);
    }

    fn check_fault(&self) -> Option<usize> {
        match self.fault.get() {
            StoreFault::None => None,
            StoreFault::Always { after } => Some(after),
            StoreFault::Nth { call, after } => {
                let n = self.fault_calls.get().saturating_add(1);
                self.fault_calls.set(n);
                if n == call {
                    self.fault.set(StoreFault::None);
                    Some(after)
                } else {
                    None
                }
            }
        }
    }

    pub fn stats(&self) -> StoreStats {
        let mut s = self.stats;
        s.used_bytes = ((self.nblocks - self.free.len()) * BLOCK) as u64;
        s.budget_bytes = self.arena.as_ref().map_or(0, |a| a.bytes() as u64);
        s.entries = self.entries.len() as u64;
        s.points = self.entries.iter().map(|e| e.points.len() as u64).sum();
        if let Some(d) = self.disk.as_ref().map(DiskTier::stats) {
            s.disk_enabled = d.enabled;
            s.disk_used_bytes = d.used_bytes;
            s.disk_budget_bytes = d.budget_bytes;
            s.disk_entries = d.entries;
            s.disk_points = d.points;
            s.disk_writes = d.writes;
            s.disk_hits = d.hits;
            s.disk_hit_tokens = d.hit_tokens;
            s.disk_evictions = d.evictions;
            s.disk_expired = d.expired;
            s.disk_corrupt = d.corrupt;
            s.disk_skipped = d.skipped;
            s.disk_fingerprint_mismatches = d.fingerprint_mismatches;
            s.disk_stale = d.stale;
            s.disk_stale_bytes = d.stale_bytes;
            s.disk_pruned = d.pruned;
            s.disk_pruned_bytes = d.pruned_bytes;
        }
        s
    }

    fn blocks_for(bytes: usize) -> usize {
        bytes.div_ceil(BLOCK)
    }

    /// `n` blocks: the first run of `n` free consecutive ones, else the
    /// lowest `n` free ones.  `None` when fewer are free.
    fn alloc(&mut self, n: usize) -> Option<Blob> {
        if n == 0 {
            return Some(Blob::default());
        }
        if self.free.len() < n {
            return None;
        }
        let mut pick: Vec<usize> = Vec::with_capacity(n);
        let (mut start, mut len, mut prev) = (0usize, 0usize, usize::MAX);
        for &b in &self.free {
            if prev != usize::MAX && b == prev + 1 {
                len += 1;
            } else {
                start = b;
                len = 1;
            }
            prev = b;
            if len == n {
                pick.extend(start..start + n);
                break;
            }
        }
        if pick.is_empty() {
            pick.extend(self.free.iter().take(n).copied());
        }
        let mut ext: Vec<(usize, usize)> = Vec::new();
        for &b in &pick {
            self.free.remove(&b);
            match ext.last_mut() {
                Some(e) if e.0 + e.1 == b * BLOCK => e.1 += BLOCK,
                _ => ext.push((b * BLOCK, BLOCK)),
            }
        }
        Some(Blob { ext })
    }

    fn release(&mut self, b: Blob) {
        for (off, n) in b.ext {
            self.free.extend(off / BLOCK..(off + n) / BLOCK);
        }
    }

    fn drop_entry(&mut self, i: usize) {
        let e = self.entries.swap_remove(i);
        self.release(e.rows);
        for p in e.points {
            self.release(p.state);
        }
    }

    /// Forget everything in L1 (a step failed).  Waits for any in-flight
    /// async disk spill before releasing L1 arena blocks.
    pub fn clear(&mut self) {
        self.flush_disk();
        while !self.entries.is_empty() {
            self.drop_entry(0);
        }
    }

    /// Copy between the device range `ptr..ptr+n` and bytes `at..at+n` of
    /// `blob` (`to_blob`: into the blob).
    fn copy(&self, stream: &Stream, blob: &Blob, mut at: usize, mut ptr: *mut c_void, mut n: usize, to_blob: bool) -> Result<(), String> {
        let total = n;
        let armed = self.check_fault();
        if armed == Some(0) {
            return Err(format!("prefix store: injected copy failure after 0 of {total} bytes"));
        }
        let mut copied = 0usize;
        let base = self.arena.as_ref().ok_or("prefix store: no L1 arena")?.as_ptr() as *mut u8;
        let mut start = 0usize;
        for &(off, len) in &blob.ext {
            if n == 0 {
                break;
            }
            if at >= start + len {
                start += len;
                continue;
            }
            let mut k = (start + len - at).min(n);
            if let Some(after) = armed {
                k = k.min(after.saturating_sub(copied));
            }
            let b = unsafe { base.add(off + at - start) } as *mut c_void;
            if to_blob {
                copy_device_to_device(stream, b, ptr, k)?;
            } else {
                copy_device_to_device(stream, ptr, b, k)?;
            }
            copied += k;
            if armed.is_some_and(|after| copied >= after) {
                return Err(format!("prefix store: injected copy failure after {copied} of {total} bytes"));
            }
            ptr = unsafe { (ptr as *mut u8).add(k) } as *mut c_void;
            at += k;
            n -= k;
            start += len;
        }
        if n > 0 {
            return Err(format!("prefix store: {n} bytes past the end of a blob"));
        }
        if armed.is_some() {
            return Err(format!("prefix store: injected copy failure after {copied} of {total} bytes"));
        }
        Ok(())
    }

    /// Blocks that could be freed by evicting every entry except `protect`
    /// and entries whose blocks are currently pinned by an in-flight disk spill.
    fn evictable_blocks(&self, protect: Option<u64>) -> usize {
        self.entries
            .iter()
            .filter(|e| Some(e.uid) != protect && !e.spilling)
            .map(entry_blocks)
            .sum()
    }

    /// Would [`Store::save`] store an entry of `len` tokens (`aux_rows` of the
    /// drafter's own rows) right now, evicting every entry except `protect` and dropping
    /// every point except the live end if it had to?
    /// Exact when called before `take_points` (no moved points in flight yet).
    pub(crate) fn can_save(&self, engine: &Engine, len: usize, aux_rows: usize, protect: Option<u64>) -> bool {
        if self.nblocks == 0 {
            let Some(disk) = self.disk.as_ref() else {
                return false;
            };
            let ranges_padded: u64 = engine
                .store_ranges(0, len, aux_rows)
                .iter()
                .map(|r| align_up_u64(r.1 as u64, DIRECT_ALIGN as u64))
                .sum();
            let snap_padded = align_up_u64(engine.prefix_snapshot_bytes() as u64, DIRECT_ALIGN as u64);
            let min_bytes = DIRECT_ALIGN as u64 + ranges_padded + snap_padded;
            return min_bytes <= disk.stats().budget_bytes;
        }
        let sizes: usize = engine.store_ranges(0, len, aux_rows).iter().map(|r| r.1).sum();
        let rows_blocks = Self::blocks_for(sizes);
        let snap_blocks = Self::blocks_for(engine.prefix_snapshot_bytes());
        rows_blocks + snap_blocks <= self.free.len() + self.evictable_blocks(protect)
    }

    /// Count a slot that [`PrefixCache::spill`] did not store because
    /// [`Store::can_save`] returned `false` (keeps `/metrics` `skipped` accurate).
    pub(crate) fn note_skipped(&mut self) {
        self.stats.skipped += 1;
    }

    /// Store `slot`'s rows `[0, len)` (the drafter's own `[0, aux_rows)`) with
    /// `points` (the first is its live end), as a new entry `uid`, evicting
    /// least recently used entries other than `protect` to make room.
    /// Points the room cannot hold are dropped, the oldest first (never the
    /// first); when even it does not fit nothing is stored.  Returns
    /// whether the entry was stored.
    #[allow(clippy::too_many_arguments)]
    pub fn save(
        &mut self,
        engine: &Engine,
        slot: usize,
        uid: u64,
        tokens: Vec<u32>,
        calls: Vec<usize>,
        aux_rows: usize,
        mut points: Vec<NewPoint>,
        protect: Option<u64>,
        stamp: u64,
    ) -> Result<bool, String> {
        // Drain completed spills only (never start a new spill here, which could
        // pin an L1 entry and shrink evictable_blocks after `can_save` succeeded).
        self.drain_disk(protect);
        if self.nblocks == 0 {
            let snap = engine.prefix_snapshot_bytes();
            let mut dpts = Vec::with_capacity(points.len());
            for p in points {
                let pieces = match p.from {
                    PointSource::Slot(s) => engine
                        .prefix_pieces(s)
                        .into_iter()
                        .map(|(ptr, len)| DevSlice { ptr: ptr as usize, len })
                        .collect(),
                    PointSource::Pool(ptr) => {
                        if snap == 0 || ptr.is_null() {
                            Vec::new()
                        } else {
                            vec![DevSlice { ptr: ptr as usize, len: snap }]
                        }
                    }
                    PointSource::Moved(_) => continue,
                };
                dpts.push(DirectPointDesc {
                    pos: p.pos,
                    kind: p.kind,
                    aux_rows: p.aux_rows,
                    head_next: p.head_next,
                    point_meta: p.point_meta,
                    stamp: p.stamp,
                    pieces,
                });
            }
            let n_pts = dpts.len() as u64;
            let Some(disk) = self.disk.as_mut() else {
                self.stats.skipped += 1;
                return Ok(false);
            };
            let ok = disk.spill_direct_from_slot(engine, slot, uid, tokens, calls, aux_rows, dpts, protect, stamp)?;
            if ok {
                self.stats.saves += 1;
                self.stats.saved_points += n_pts;
            } else {
                self.stats.skipped += 1;
            }
            return Ok(ok);
        }
        let len = tokens.len();
        let ranges = engine.store_ranges(slot, len, aux_rows);
        let sizes: Vec<usize> = ranges.iter().map(|r| r.1).collect();
        let snap = engine.prefix_snapshot_bytes();
        let cost = |p: &NewPoint| if matches!(p.from, PointSource::Moved(_)) { 0 } else { Self::blocks_for(snap) };
        let rows_blocks = Self::blocks_for(sizes.iter().sum());
        // the live end and its rows must fit without evicting `protect`: every
        // other point can be dropped, a moved one frees its own blocks
        let min_need = rows_blocks + points.first().map_or(0, cost);
        let droppable_moved: usize = points
            .iter()
            .skip(1)
            .map(|p| match &p.from {
                PointSource::Moved(b) => blob_blocks(b),
                _ => 0,
            })
            .sum();
        if min_need > self.free.len() + self.evictable_blocks(protect) + droppable_moved {
            for p in points {
                if let PointSource::Moved(b) = p.from {
                    self.release(b);
                }
            }
            self.stats.skipped += 1;
            return Ok(false);
        }
        // the room: free blocks, then the least recently used entries
        loop {
            let need = rows_blocks + points.iter().map(cost).sum::<usize>();
            if self.free.len() >= need {
                break;
            }
            let victim = (0..self.entries.len())
                .filter(|&i| Some(self.entries[i].uid) != protect && !self.entries[i].spilling)
                .min_by_key(|&i| (!self.entries[i].in_slot, !self.entries[i].on_disk, self.entries[i].stamp));
            if let Some(i) = victim {
                self.drop_entry(i);
                self.stats.evictions += 1;
                continue;
            }
            // nothing left to evict: drop the oldest point but the live end
            let oldest = (1..points.len()).min_by_key(|&i| points[i].stamp);
            match oldest {
                Some(i) => {
                    if let PointSource::Moved(b) = points.remove(i).from {
                        self.release(b);
                    }
                }
                None => {
                    debug_assert!(false, "Store::save pre-check guaranteed the live end fits");
                    for p in points {
                        if let PointSource::Moved(b) = p.from {
                            self.release(b);
                        }
                    }
                    self.stats.skipped += 1;
                    return Ok(false);
                }
            }
        }
        // Scoped rollback: any allocation or copy failure releases `rows`,
        // the current in-flight point blob, every already-built `StorePoint`,
        // and every remaining `PointSource::Moved` blob in `points`.
        let mut rows: Option<Blob> = None;
        let mut stored: Vec<StorePoint> = Vec::with_capacity(points.len());
        let mut in_flight: Option<Blob> = None;
        let mut iter = points.into_iter();
        let copy_res: Result<(), String> = (|| {
            let r = self.alloc(rows_blocks).ok_or("prefix store: no room after eviction")?;
            let r = rows.insert(r);
            let mut at = 0usize;
            for &(ptr, n, _) in &ranges {
                if n > 0 {
                    self.copy(&engine.rt.stream, r, at, ptr, n, true)?;
                    at += n;
                }
            }
            for p in &mut iter {
                let state = match p.from {
                    PointSource::Moved(b) => b,
                    PointSource::Slot(s) => {
                        let b = self.alloc(Self::blocks_for(snap)).ok_or("prefix store: no room for a point")?;
                        let b = in_flight.insert(b);
                        let mut at = 0usize;
                        for (ptr, n) in engine.prefix_pieces(s) {
                            if n > 0 {
                                self.copy(&engine.rt.stream, b, at, ptr, n, true)?;
                                at += n;
                            }
                        }
                        in_flight.take().expect("in-flight point blob")
                    }
                    PointSource::Pool(src) => {
                        let b = self.alloc(Self::blocks_for(snap)).ok_or("prefix store: no room for a point")?;
                        let b = in_flight.insert(b);
                        if snap > 0 && !src.is_null() {
                            self.copy(&engine.rt.stream, b, 0, src, snap, true)?;
                        }
                        in_flight.take().expect("in-flight point blob")
                    }
                };
                stored.push(StorePoint {
                    pos: p.pos,
                    kind: p.kind,
                    aux_rows: p.aux_rows,
                    head_next: p.head_next,
                    point_meta: p.point_meta,
                    stamp: p.stamp,
                    state,
                });
            }
            Ok(())
        })();
        if let Err(e) = copy_res {
            if let Some(b) = in_flight {
                self.release(b);
            }
            if let Some(r) = rows {
                self.release(r);
            }
            for sp in stored {
                self.release(sp.state);
            }
            for p in iter {
                if let PointSource::Moved(b) = p.from {
                    self.release(b);
                }
            }
            return Err(e);
        }
        let rows = rows.expect("rows allocated on Ok");
        self.stats.saves += 1;
        self.stats.saved_points += stored.len() as u64;
        self.entries.push(StoreEntry {
            uid,
            tokens,
            calls,
            aux_rows,
            sizes,
            rows,
            points: stored,
            stamp,
            in_slot: false,
            spilling: false,
            on_disk: false,
            disk_failed: false,
        });
        self.maybe_start_disk_spill(engine, Some(uid));
        Ok(true)
    }

    /// Take entry `uid`'s points at or before `upto` whose own aux rows lie
    /// within `aux_rows` out of it (their state blobs move with them); an
    /// entry left with none is dropped.  Disk-only entries and entries
    /// currently spilling to disk stay out of `take_points` bookkeeping.
    pub fn take_points(&mut self, uid: u64, upto: usize, aux_rows: usize) -> Vec<StorePoint> {
        let Some(i) = self.entries.iter().position(|e| e.uid == uid) else { return Vec::new() };
        if self.entries[i].spilling {
            return Vec::new();
        }
        let e = &mut self.entries[i];
        let mut taken = Vec::new();
        let mut k = 0;
        while k < e.points.len() {
            let p = &e.points[k];
            if p.pos <= upto && p.aux_rows.min(p.pos) <= aux_rows {
                taken.push(e.points.remove(k));
            } else {
                k += 1;
            }
        }
        if e.points.is_empty() {
            self.drop_entry(i);
            self.stats.superseded += 1;
        }
        taken
    }

    /// A point not offered after all: a moved one's blocks are freed.
    pub fn discard(&mut self, p: NewPoint) {
        if let PointSource::Moved(b) = p.from {
            self.release(b);
        }
    }

    /// A point taken out of an entry, offered to [`Store::save`] again.
    pub fn moved(p: StorePoint) -> NewPoint {
        NewPoint {
            pos: p.pos,
            kind: p.kind,
            aux_rows: p.aux_rows,
            head_next: p.head_next,
            point_meta: p.point_meta,
            stamp: p.stamp,
            from: PointSource::Moved(p.state),
        }
    }

    /// Give `slot` entry `uid`'s state at its point at `pos`: the rows
    /// `[0, pos)` (the drafter's own `[0, min(aux_rows, pos))`) and the running
    /// state, and the host bookkeeping.  `skip` leaves out parts of the rows
    /// (NaN-filled in the slot) and `skip_state` the running state:
    /// negative controls.
    pub fn restore(
        &mut self,
        engine: &mut Engine,
        slot: usize,
        uid: u64,
        pos: usize,
        prefer_disk: bool,
        stamp: u64,
        skip: &dyn Fn(Part) -> bool,
        skip_state: bool,
    ) -> Result<Restored, RestoreError> {
        self.drain_disk(Some(uid));
        // Only restore from L1 if L1 actually holds both `uid` AND the point at `pos`
        // (L1 `take_points` may have moved `pos` out of L1 while L2 still holds it).
        let ram_hit = if prefer_disk {
            None
        } else {
            self.entries
                .iter()
                .enumerate()
                .find_map(|(i, e)| (e.uid == uid).then(|| e.points.iter().position(|p| p.pos == pos).map(|k| (i, k))).flatten())
        };
        let Some((i, k)) = ram_hit else {
            if let Some(disk) = self.disk.as_mut() {
                return disk.restore(engine, slot, uid, pos, stamp, skip, skip_state);
            }
            return Err(RestoreError::Fatal("prefix store: the entry is gone".into()));
        };
        let (own_rows, head_next, kind, point_meta) = {
            let p = &self.entries[i].points[k];
            (p.aux_rows, p.head_next, p.kind, p.point_meta.clone())
        };
        let aux = own_rows.min(pos);
        if engine.is_paged() {
            engine.kv_ensure(slot, pos).map_err(RestoreError::Fatal)?;
        }
        let ranges = engine.store_ranges(slot, pos, aux);
        let e = &self.entries[i];
        if ranges.len() != e.sizes.len() || aux > e.aux_rows || pos > e.tokens.len() {
            return Err(RestoreError::Fatal("prefix store: an entry that does not fit the slot".into()));
        }
        let mut at = 0usize;
        for (&(ptr, n, part), &size) in ranges.iter().zip(&e.sizes) {
            if n > 0 {
                if skip(part) {
                    engine.rt.stream.sync().map_err(|e| RestoreError::Fatal(format!("prefix store: sync: cuda {e}")))?;
                    tenyak_cuda::memset(ptr, 0xFF, n)
                        .map_err(|e| RestoreError::Fatal(format!("prefix store: poison: cuda {e}")))?;
                    tenyak_cuda::device_sync()
                        .map_err(|e| RestoreError::Fatal(format!("prefix store: sync: cuda {e}")))?;
                } else {
                    self.copy(&engine.rt.stream, &e.rows, at, ptr, n, false)
                        .map_err(RestoreError::Fatal)?;
                }
            }
            at += size;
        }
        if !skip_state {
            let state = &e.points[k].state;
            let mut at = 0usize;
            for (ptr, n) in engine.prefix_pieces_at(slot, pos) {
                if n > 0 {
                    self.copy(&engine.rt.stream, state, at, ptr, n, false)
                        .map_err(RestoreError::Fatal)?;
                    at += n;
                }
            }
        }
        let calls: Vec<usize> = e.calls.iter().copied().filter(|&c| c <= pos).collect();
        let e = &mut self.entries[i];
        e.stamp = stamp;
        e.points[k].stamp = stamp;
        e.in_slot |= pos == e.tokens.len();
        engine.set_seq_len(slot, pos);
        engine.restore_point_meta(slot, &point_meta);
        engine.set_aux_rows(slot, own_rows);
        engine.prefix_cut(slot, pos);
        engine.runner.clear_mrope(slot);
        Ok(Restored { kind, head_next, calls, from_disk: false })
    }

    /// Verification only: break one prefix-store invariant (see
    /// [`StoreCorrupt`]) and hand back the token that undoes it.  Fails
    /// without touching anything when the state it needs is not there.
    ///
    /// Every arm first refuses unless the invariant it is about to break
    /// currently holds, so a second call made without the first undo returns
    /// `Err` instead of capturing an already-corrupted value in its token.
    #[doc(hidden)]
    pub(crate) fn corrupt_for_test(&mut self, engine: &Engine, c: StoreCorrupt) -> Result<StoreUndo, String> {
        match c {
            StoreCorrupt::BlocksInRange => {
                let b = self.nblocks;
                // the invariant itself: the free set names no block past the arena
                if self.free.iter().any(|&f| f >= self.nblocks) {
                    return Err("store/blocks-in-range: the free set already names a block past the arena".into());
                }
                if self.free.contains(&b) {
                    return Err(format!("store/blocks-in-range: block {b} is already free"));
                }
                self.free.insert(b);
                Ok(StoreUndo(StoreUndoInner::FreeRemoved(b)))
            }
            StoreCorrupt::BlocksDisjoint => {
                let e = self.entries.first().ok_or("store/blocks-disjoint: the store holds no entry")?;
                let (off, _) = *e.rows.ext.first().ok_or("store/blocks-disjoint: entry 0 holds no rows")?;
                let b = off / BLOCK;
                if self.free.contains(&b) {
                    return Err(format!("store/blocks-disjoint: block {b} is already free"));
                }
                self.free.insert(b);
                Ok(StoreUndo(StoreUndoInner::FreeRemoved(b)))
            }
            StoreCorrupt::BlocksConserved => {
                // the invariant itself: every block is free or held by a blob
                let mut held = 0usize;
                for e in &self.entries {
                    let blobs = std::iter::once(&e.rows).chain(e.points.iter().map(|p| &p.state));
                    for blob in blobs {
                        for &(off, len) in &blob.ext {
                            held += (off / BLOCK..(off + len) / BLOCK).count();
                        }
                    }
                }
                if self.free.len() + held != self.nblocks {
                    return Err(format!(
                        "store/blocks-conserved: {} free + {held} held is already not {} blocks",
                        self.free.len(),
                        self.nblocks
                    ));
                }
                match self.free.pop_first() {
                    Some(b) => Ok(StoreUndo(StoreUndoInner::FreeInserted(b))),
                    None => Err("store/blocks-conserved: no block is free".into()),
                }
            }
            StoreCorrupt::EntriesHavePoints => {
                let e = self.entries.first().ok_or("store/entries-have-points: the store holds no entry")?;
                if e.points.is_empty() {
                    return Err("store/entries-have-points: entry 0 already has no resume point".into());
                }
                let pts = std::mem::take(&mut self.entries[0].points);
                // hand the state blocks back, so blocks-conserved still holds
                for p in &pts {
                    for &(off, len) in &p.state.ext {
                        self.free.extend(off / BLOCK..(off + len) / BLOCK);
                    }
                }
                Ok(StoreUndo(StoreUndoInner::Points(0, pts)))
            }
            StoreCorrupt::UidsUnique => {
                if self.entries.len() < 2 {
                    return Err(format!("store/uids-unique: needs 2 entries, the store holds {}", self.entries.len()));
                }
                // the invariant itself: no uid appears twice
                let mut seen: BTreeSet<u64> = BTreeSet::new();
                if self.entries.iter().any(|e| !seen.insert(e.uid)) {
                    return Err("store/uids-unique: a uid already appears twice".into());
                }
                let old = self.entries[1].uid;
                self.entries[1].uid = self.entries[0].uid;
                Ok(StoreUndo(StoreUndoInner::Uid(1, old)))
            }
            StoreCorrupt::SizesMatch => {
                if self.entries.is_empty() {
                    return Err("store/sizes-match: the store holds no entry".into());
                }
                // the invariant itself: every entry records one size per range
                for e in &self.entries {
                    let expected = engine.store_ranges(0, e.tokens.len(), e.aux_rows).len();
                    if e.sizes.len() != expected || e.aux_rows > e.tokens.len() {
                        return Err(format!(
                            "store/sizes-match: entry {} already records {} sizes for {expected} ranges",
                            e.uid,
                            e.sizes.len()
                        ));
                    }
                }
                self.entries[0].sizes.push(0);
                Ok(StoreUndo(StoreUndoInner::SizesPopped(0)))
            }
            StoreCorrupt::RowsFit => {
                let e = self.entries.first().ok_or("store/rows-fit: the store holds no entry")?;
                if e.sizes.is_empty() {
                    return Err("store/rows-fit: entry 0 records no sizes".into());
                }
                // the invariant itself: the rows blob holds exactly the sizes
                for e in &self.entries {
                    let need: usize = e.sizes.iter().sum();
                    let have = blob_bytes(&e.rows);
                    if have < need || have != Self::blocks_for(need) * BLOCK {
                        return Err(format!(
                            "store/rows-fit: entry {} already has {have} bytes of rows for {need} bytes of ranges",
                            e.uid
                        ));
                    }
                }
                let old = e.sizes[0];
                let have = blob_bytes(&e.rows);
                self.entries[0].sizes[0] = have + 1;
                Ok(StoreUndo(StoreUndoInner::SizeAt(0, 0, old)))
            }
            StoreCorrupt::PointFits => {
                let e = self.entries.first().ok_or("store/point-fits: the store holds no entry")?;
                if e.points.is_empty() {
                    return Err("store/point-fits: entry 0 has no resume point".into());
                }
                // the invariant itself: every point fits its entry
                for e in &self.entries {
                    for p in &e.points {
                        if p.pos > e.tokens.len() || p.aux_rows.min(p.pos) > e.aux_rows {
                            return Err(format!(
                                "store/point-fits: entry {} already has a point at {} that does not fit {} tokens",
                                e.uid, p.pos, e.tokens.len()
                            ));
                        }
                    }
                }
                let old = e.points[0].pos;
                let len = e.tokens.len();
                self.entries[0].points[0].pos = len + 1;
                Ok(StoreUndo(StoreUndoInner::PointPos(0, 0, old)))
            }
            StoreCorrupt::PointStateSize => {
                let e = self.entries.first().ok_or("store/point-state-size: the store holds no entry")?;
                if e.points.is_empty() {
                    return Err("store/point-state-size: entry 0 has no resume point".into());
                }
                // the invariant itself: every point holds exactly a snapshot
                let snap_bytes = Self::blocks_for(engine.prefix_snapshot_bytes()) * BLOCK;
                for e in &self.entries {
                    for p in &e.points {
                        let have = blob_bytes(&p.state);
                        if have != snap_bytes {
                            return Err(format!(
                                "store/point-state-size: entry {} already has a point at {} with {have} bytes of state, a snapshot is {snap_bytes}",
                                e.uid, p.pos
                            ));
                        }
                    }
                }
                let b = self.free.pop_first().ok_or("store/point-state-size: no block is free")?;
                let ext_len = self.entries[0].points[0].state.ext.len();
                self.entries[0].points[0].state.ext.push((b * BLOCK, BLOCK));
                Ok(StoreUndo(StoreUndoInner::StateExt(0, 0, ext_len, b)))
            }
        }
    }

    /// Verification only: undo [`Store::corrupt_for_test`], putting back the
    /// exact value it replaced.
    #[doc(hidden)]
    pub(crate) fn restore_for_test(&mut self, undo: StoreUndo) {
        match undo.0 {
            StoreUndoInner::FreeRemoved(b) => {
                self.free.remove(&b);
            }
            StoreUndoInner::FreeInserted(b) => {
                self.free.insert(b);
            }
            StoreUndoInner::Points(i, pts) => {
                for p in &pts {
                    for &(off, len) in &p.state.ext {
                        for b in off / BLOCK..(off + len) / BLOCK {
                            self.free.remove(&b);
                        }
                    }
                }
                if let Some(e) = self.entries.get_mut(i) {
                    e.points = pts;
                }
            }
            StoreUndoInner::Uid(i, v) => {
                if let Some(e) = self.entries.get_mut(i) {
                    e.uid = v;
                }
            }
            StoreUndoInner::SizesPopped(i) => {
                if let Some(e) = self.entries.get_mut(i) {
                    e.sizes.pop();
                }
            }
            StoreUndoInner::SizeAt(i, k, v) => {
                if let Some(s) = self.entries.get_mut(i).and_then(|e| e.sizes.get_mut(k)) {
                    *s = v;
                }
            }
            StoreUndoInner::PointPos(i, k, v) => {
                if let Some(p) = self.entries.get_mut(i).and_then(|e| e.points.get_mut(k)) {
                    p.pos = v;
                }
            }
            StoreUndoInner::StateExt(i, k, ext_len, b) => {
                if let Some(p) = self.entries.get_mut(i).and_then(|e| e.points.get_mut(k)) {
                    p.state.ext.truncate(ext_len);
                }
                self.free.insert(b);
            }
        }
    }

    /// Check the prefix store's arena, entry, and disk-tier invariants at a quiescent point.
    pub(crate) fn check_invariants(&self, engine: &Engine) -> Result<(), String> {
        let arena_bytes = self.arena.as_ref().map_or(0, DeviceBuf::bytes);

        // 1. blocks-in-range (all blob extents and free-set entries)
        for &b in &self.free {
            if b >= self.nblocks {
                return Err(format!(
                    "store/blocks-in-range: free block {b} is out of range ({} blocks)",
                    self.nblocks
                ));
            }
        }
        for e in &self.entries {
            let blobs = std::iter::once(&e.rows).chain(e.points.iter().map(|p| &p.state));
            for blob in blobs {
                for &(off, len) in &blob.ext {
                    let end = off.checked_add(len);
                    let ok = off % BLOCK == 0
                        && len % BLOCK == 0
                        && len > 0
                        && end.is_some_and(|hi| hi <= arena_bytes && hi / BLOCK <= self.nblocks);
                    if !ok {
                        return Err(format!(
                            "store/blocks-in-range: entry {}: extent ({off}, {len}) is not a whole-block run inside the arena",
                            e.uid
                        ));
                    }
                }
            }
        }

        // 2. blocks-disjoint (pairwise across all blobs and disjoint from self.free)
        let mut owner: Vec<Option<u64>> = vec![None; self.nblocks];
        let mut held = 0usize;
        for e in &self.entries {
            let blobs = std::iter::once(&e.rows).chain(e.points.iter().map(|p| &p.state));
            for blob in blobs {
                for &(off, len) in &blob.ext {
                    for b in (off / BLOCK)..((off + len) / BLOCK) {
                        if let Some(prev) = owner[b] {
                            return Err(format!(
                                "store/blocks-disjoint: block {b} is held by entry {prev} and by entry {}",
                                e.uid
                            ));
                        }
                        if self.free.contains(&b) {
                            return Err(format!(
                                "store/blocks-disjoint: block {b} is both free and held by entry {}",
                                e.uid
                            ));
                        }
                        owner[b] = Some(e.uid);
                        held += 1;
                    }
                }
            }
        }

        // 3. blocks-conserved
        if self.free.len() + held != self.nblocks {
            return Err(format!(
                "store/blocks-conserved: {} free + {held} held != {} blocks",
                self.free.len(),
                self.nblocks
            ));
        }

        // 4. entries-have-points
        for e in &self.entries {
            if e.points.is_empty() {
                return Err(format!(
                    "store/entries-have-points: entry {} has no resume point",
                    e.uid
                ));
            }
        }

        // 5. uids-unique
        let mut seen_uids: BTreeSet<u64> = BTreeSet::new();
        for e in &self.entries {
            if !seen_uids.insert(e.uid) {
                return Err(format!(
                    "store/uids-unique: store uid {} appears twice",
                    e.uid
                ));
            }
        }

        // Guard against engine.slots() == 0 before calling slot-0 range/piece helpers
        if !self.entries.is_empty() && engine.slots() == 0 {
            return Err("store/sizes-match: engine has 0 slots".into());
        }

        // 6. sizes-match
        for e in &self.entries {
            if e.aux_rows > e.tokens.len() {
                return Err(format!(
                    "store/sizes-match: entry {}: aux_rows {} exceeds {} tokens",
                    e.uid, e.aux_rows, e.tokens.len()
                ));
            }
            let expected = engine.store_ranges(0, e.tokens.len(), e.aux_rows).len();
            if e.sizes.len() != expected {
                return Err(format!(
                    "store/sizes-match: entry {}: {} recorded sizes, the engine has {expected} ranges",
                    e.uid, e.sizes.len()
                ));
            }
        }

        // 7. rows-fit
        for e in &self.entries {
            let need: usize = e.sizes.iter().sum();
            let have = blob_bytes(&e.rows);
            if have < need || have != Self::blocks_for(need) * BLOCK {
                return Err(format!(
                    "store/rows-fit: entry {}: rows blob holds {have} bytes for {need} bytes of ranges",
                    e.uid
                ));
            }
        }

        // 8. point-fits
        for e in &self.entries {
            for p in &e.points {
                if p.pos > e.tokens.len() || p.aux_rows.min(p.pos) > e.aux_rows {
                    return Err(format!(
                        "store/point-fits: entry {}: point at {} ({} aux rows) does not fit {} tokens / {} aux rows",
                        e.uid, p.pos, p.aux_rows, e.tokens.len(), e.aux_rows
                    ));
                }
            }
        }

        // 9. point-state-size
        if !self.entries.is_empty() {
            let snap_bytes = Self::blocks_for(engine.prefix_snapshot_bytes()) * BLOCK;
            for e in &self.entries {
                for p in &e.points {
                    let have = blob_bytes(&p.state);
                    if have != snap_bytes {
                        return Err(format!(
                            "store/point-state-size: entry {}: point at {} holds {have} bytes of state, a snapshot is {snap_bytes}",
                            e.uid, p.pos
                        ));
                    }
                }
            }
        }

        if let Some(disk) = self.disk.as_ref() {
            disk.check_invariants(engine)?;
        }

        Ok(())
    }
}

/// Extract device slices `(arena_base + off, len)` covering bytes `[at .. at + n)` of `blob`.
fn blob_slices(blob: &Blob, base: usize, mut at: usize, mut n: usize) -> Vec<DevSlice> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for &(off, len) in &blob.ext {
        if n == 0 {
            break;
        }
        if at >= start + len {
            start += len;
            continue;
        }
        let k = (start + len - at).min(n);
        out.push(DevSlice { ptr: base + off + (at - start), len: k });
        at += k;
        n -= k;
        start += len;
    }
    debug_assert_eq!(n, 0, "blob_slices ran past end of blob");
    out
}

impl Engine {
    /// The positional ranges of `slot` a store entry holds, in order: the KV
    /// rows `[0, r)` of every QSA layer (k, then v), the pooled indexer keys
    /// of the `r / ratio` complete groups per layer, and the drafter's aux
    /// banks (`aux_rows` rows of a bank with its own counter).  The count does
    /// not depend on `r`, and each range at a smaller `r` is a prefix of the
    /// same range at a larger one.
    pub(crate) fn store_ranges(&self, slot: usize, r: usize, aux_rows: usize) -> Vec<(*mut c_void, usize, Part)> {
        self.runner.prefix_store_ranges(slot, r, aux_rows)
    }

    /// Verification only: number of positional ranges [`Engine::store_ranges`]
    /// returns.  Every per-layer range is one entry whatever `r`, `aux_rows`
    /// and the slot (only the byte counts change), so this equals the number
    /// of ranges any `store_ranges` call returns.
    #[doc(hidden)]
    pub fn store_range_count(&self) -> usize {
        self.store_ranges(0, 0, 0).len()
    }

    /// How the disk tier frames the aux banks of an entry of `len` tokens
    /// with `aux_rows` of the drafter's own rows.
    pub(crate) fn disk_aux_banks(&self, len: usize, aux_rows: usize) -> Vec<DiskAuxBank> {
        self.runner
            .drafter()
            .prefix_banks()
            .iter()
            .map(|b| DiskAuxBank { id: b.id, kind: b.rows, rows: b.rows.of(len, aux_rows) })
            .collect()
    }

    /// Verification only: whether the drafter has a bank beside the trunk's rows.
    #[doc(hidden)]
    pub fn has_prefix_aux(&self) -> bool {
        !self.runner.drafter().prefix_banks().is_empty()
    }

    /// Verification only: bytes the positional ranges of an entry of `len`
    /// tokens (`aux_rows` of the drafter's own rows) take in the prefix store.
    #[doc(hidden)]
    pub fn store_row_bytes(&self, len: usize, aux_rows: usize) -> usize {
        self.store_ranges(0, len, aux_rows).iter().map(|r| r.1).sum()
    }
}

impl Engine {
    /// Bytes one token's positional state takes in the prefix store (and in
    /// a copy between slots): its KV rows in every QSA layer, its share of
    /// the pooled indexer keys, and the drafter's aux banks'.
    pub fn kv_token_bytes(&self) -> usize {
        let n = 1usize << 16;
        self.store_ranges(0, n, n).iter().map(|r| r.1).sum::<usize>() / n
    }
}

#[cfg(test)]
mod bufspec_c4_tests {
    //! CPU only: the prefix store's RAM arena.
    use super::*;

    /// Whole 2 MiB blocks, and no row at all for a disk-only store.
    #[test]
    fn bufspec_prefix_store_arena_row() {
        for nblocks in [0usize, 1, 4, 16] {
            let ctx = format!("nblocks={nblocks}");
            let table = Store::specs(nblocks);
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            if nblocks == 0 {
                assert!(table.is_empty(), "{ctx}");
                continue;
            }
            assert_eq!(table.rows().len(), 1, "{ctx}");
            assert_eq!(table.rows()[0].spec.bytes, nblocks * BLOCK, "{ctx}");
            assert_eq!(
                table.total(tenyak_cuda::bufspec::BufBacking::Device).unwrap(),
                nblocks * BLOCK,
                "{ctx}"
            );
        }
    }
}
