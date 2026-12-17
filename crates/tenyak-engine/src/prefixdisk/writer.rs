//! The background writer thread for asynchronous and direct disk spills.

use std::fs;
use std::os::raw::c_void;
use std::os::unix::io::RawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::Arc;

use tenyak_cuda::{memcpy_async, Event, Stream, MEMCPY_DEVICE_TO_HOST};

use crate::prefix::CachePoint;

use super::format::{align_up, compute_layout, encode_header, hash_chunks, unix_now_secs, HeaderLayout};
use super::io::{entry_file_path, pwrite_all_direct, DirectFd, PinnedRing, RingGuard};
use super::{point_bank_rows, DevSlice, DiskAuxBank, DiskEntry, ExtentsSpillJob, SpillFinished, WriterIdentity, DIRECT_ALIGN};

// ------------------------------------------------------------------ background writer

pub(super) enum WriterMsg {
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
pub(super) enum ChunkTarget {
    Range { range_idx: usize, chunk_start: usize },
    Point { point_idx: usize, chunk_start: usize },
}

pub(super) struct DirectWritePlan {
    pub(super) uid: u64,
    pub(super) path: PathBuf,
    pub(super) created_unix: u64,
    pub(super) tokens: Vec<u32>,
    pub(super) calls: Vec<usize>,
    pub(super) aux_banks: Vec<DiskAuxBank>,
    pub(super) snap_bytes: usize,
    pub(super) stamp: u64,
    pub(super) layout: HeaderLayout,
    /// The pick chain's head when the spill was queued (#99).
    pub(super) lt_count: u64,
    pub(super) lt_chain: [u8; 32],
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
    let pts_meta: Vec<(usize, CachePoint, Vec<usize>, Option<u32>, &[u8], u64)> = job
        .points
        .iter()
        .map(|p| {
            let rows = point_bank_rows(&job.aux_banks, p.pos, p.aux_rows);
            (p.pos, p.kind, rows, p.head_next, p.point_meta.as_slice(), p.stamp)
        })
        .collect();
    let mut layout = compute_layout(
        job.tokens.len(),
        job.calls.len(),
        job.aux_banks.len(),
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
            &job.aux_banks,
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
            aux_banks: job.aux_banks,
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

pub(super) fn writer_loop(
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
                            &act.plan.aux_banks,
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
                            aux_banks: act.plan.aux_banks,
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
