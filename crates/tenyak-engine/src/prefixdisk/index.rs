//! Directory scanning, indexing, eviction and invariant checks for the disk tier.

use std::fs;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use crate::fingerprint::LtChain;
use crate::forward::Engine;

use super::format::{unix_now_secs, DecodedHeader};
use super::io::{read_header_direct, PinnedRing};
use super::{verdict, DiskEntry, DiskStats, DiskTier, HeaderErr, SpillFinished, StoreIdentity, Verdict};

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
/// An older layout is stale.
///
/// Prune mode (`prune_only`): delete **only** the stale entries and
/// record `pruned` / `pruned_bytes`; index nothing, delete nothing else and
/// print nothing, so the normal scan that follows is the only pass that builds
/// the index.
#[allow(clippy::too_many_arguments)]
pub(super) fn scan_dir(
    dir: &Path,
    ring: &Arc<PinnedRing>,
    ident: &StoreIdentity,
    lt: &LtChain,
    ttl_secs: u64,
    prune_only: bool,
    stats: &mut DiskStats,
) -> Result<(Vec<DiskEntry>, u64), String> {
    let read = |path: &Path| read_header_direct(path, ring).map(|(dec, _fd)| dec);
    scan_dir_with(dir, read, ident, lt, ttl_secs, prune_only, stats)
}

/// [`scan_dir`] over any header reader, so a CPU test needs no pinned ring.
#[allow(clippy::too_many_arguments)]
pub(super) fn scan_dir_with(
    dir: &Path,
    read: impl Fn(&Path) -> Result<DecodedHeader, HeaderErr>,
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
        match read(&path) {
            Ok(dec) => {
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
            Err(HeaderErr::Older { ver: _, file_bytes }) => {
                // no build reads an older layout again: stale, whatever wrote it
                if prune_only {
                    prune_one(&path, file_bytes, stats);
                } else {
                    stats.stale += 1;
                    stats.stale_bytes += file_bytes;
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
pub(super) enum Removal {
    Corrupt,
    Expired,
    Stale,
    Foreign,
}

/// The index removal, on its own so a CPU test can drive it without a tier.
#[allow(clippy::too_many_arguments)]
pub(super) fn remove_from(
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

impl DiskTier {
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

    pub(super) fn record_finished(&mut self, mut fin: SpillFinished, protect: Option<u64>, evicted: &mut Vec<u64>) -> SpillFinished {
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
            // The writer publishes a completion only through this message;
            // the spill stays `in_flight` until the receiver drains it, so
            // `flush` cannot miss a message between the writer's send and
            // its bookkeeping.
            self.in_flight.fetch_sub(1, Ordering::AcqRel);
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
                Ok(fin) => {
                    self.in_flight.fetch_sub(1, Ordering::AcqRel);
                    out.push(self.record_finished(fin, None, &mut evicted));
                }
                Err(_) => break,
            }
        }
        let (more_out, more_ev) = self.poll(None);
        out.extend(more_out);
        evicted.extend(more_ev);
        (out, evicted)
    }

    /// Drop `uid` from the index, optionally unlink it, and bump exactly one
    /// counter.  A stale or foreign entry is never unlinked here: only the
    /// explicit locked prune deletes another build's file.
    pub(super) fn remove_entry(&mut self, uid: u64, path: &Path, unlink: bool, why: Removal) {
        remove_from(&mut self.entries, &mut self.used_bytes, &mut self.stats, uid, path, unlink, why);
    }

    pub(super) fn remove_corrupt(&mut self, uid: u64, path: &Path, expired: bool) {
        self.remove_entry(uid, path, true, if expired { Removal::Expired } else { Removal::Corrupt });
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
