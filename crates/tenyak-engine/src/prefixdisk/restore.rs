//! Restore of an on-disk entry into a KV slot.

use std::collections::VecDeque;
use std::os::raw::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;

use tenyak_cuda::{memcpy_async, Event, MEMCPY_HOST_TO_DEVICE};

use crate::forward::Engine;
use crate::prefixstore::{Part, Restored};

use super::format::{align_up, hash_chunks, unix_now_secs};
use super::index::Removal;
use super::io::{pread_all_direct, read_header_direct, RingGuard};
use super::{banks_match, own_bank, verdict, DiskTier, HeaderErr, RestoreError, Verdict, CHECKSUM_CHUNK, READ_THREADS};

impl DiskTier {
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
            Err(HeaderErr::Older { ver, .. }) => {
                self.remove_entry(uid, &path, false, Removal::Stale);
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
        let (head_next, kind, point_meta) = (pt.head_next, pt.kind, pt.point_meta.clone());
        // the digest already pins the banks: this is defence in depth
        if !banks_match(&disk_e.aux_banks, &engine.disk_aux_banks(0, 0)) {
            self.remove_corrupt(uid, &path, false);
            return Err(RestoreError::Corrupt(format!("prefix disk: entry {uid} frames other aux banks")));
        }
        let own = own_bank(&disk_e.aux_banks);
        let own_rows = own.map_or_else(
            || engine.point_aux_rows(&point_meta),
            |(i, _)| pt.aux_rows[i],
        );
        let aux = own_rows.min(pos);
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
        engine.restore_point_meta(slot, &point_meta);
        let ranges = engine.store_ranges(slot, pos, aux);
        if ranges.len() != disk_e.ranges.len()
            || aux > own.map_or(pos, |(_, rows)| rows)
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
        if !disk_e.aux_banks.is_empty() || own_rows > 0 {
            engine.set_aux_rows(slot, own_rows);
        }
        engine.prefix_cut(slot, pos);
        engine.runner.clear_mrope(slot);

        Ok(Restored { kind, head_next, calls, from_disk: true })
    }
}
