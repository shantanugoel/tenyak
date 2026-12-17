//! Asynchronous and direct spills to the background writer.

use std::os::raw::c_void;
use std::sync::atomic::Ordering;
use std::sync::mpsc;

use tenyak_cuda::{memcpy_async, Event, MEMCPY_DEVICE_TO_HOST};

use crate::forward::Engine;
use crate::prefix::CachePoint;

use super::format::{align_up, compute_layout, unix_now_secs};
use super::io::{entry_file_path, RingGuard};
use super::writer::{ChunkTarget, DirectWritePlan, WriterMsg};
use super::{point_bank_rows, DevSlice, DirectPointDesc, DiskTier, ExtentsSpillJob, CHECKSUM_CHUNK, DIRECT_ALIGN};

impl DiskTier {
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
        let pts_meta: Vec<(usize, CachePoint, Vec<usize>, Option<u32>, &[u8], u64)> = job
            .points
            .iter()
            .map(|p| {
                let rows = point_bank_rows(&job.aux_banks, p.pos, p.aux_rows);
                (p.pos, p.kind, rows, p.head_next, p.point_meta.as_slice(), p.stamp)
            })
            .collect();
        let est = compute_layout(
            job.tokens.len(),
            job.calls.len(),
            job.aux_banks.len(),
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
        aux_rows: usize,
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
        let ranges = engine.store_ranges(slot, len, aux_rows);
        let aux_banks = engine.disk_aux_banks(len, aux_rows);
        let sizes: Vec<usize> = ranges.iter().map(|r| r.1).collect();
        let snap_bytes = engine.prefix_snapshot_bytes();
        let pts_meta: Vec<(usize, CachePoint, Vec<usize>, Option<u32>, &[u8], u64)> = points
            .iter()
            .map(|p| {
                let rows = point_bank_rows(&aux_banks, p.pos, p.aux_rows);
                (p.pos, p.kind, rows, p.head_next, p.point_meta.as_slice(), p.stamp)
            })
            .collect();
        let layout = compute_layout(tokens.len(), calls.len(), aux_banks.len(), &sizes, snap_bytes, &pts_meta);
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
            aux_banks,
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
}
