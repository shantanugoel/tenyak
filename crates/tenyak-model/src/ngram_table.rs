//! Sharded n-gram embedding table discovery and host-side row gathering.
//!
//! Separated from [`crate::store::ModelStore`] so core safetensors/VMM/DMA
//! storage stays decoupled from Qwen4's PLE n-gram table format.

use std::collections::HashMap;
use std::os::raw::c_void;
use std::sync::{Arc, OnceLock};

use crate::safetensors::Dtype;
use crate::store::{page_size, ModelStore, Shard, TensorInfo};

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
    pub decode: Option<Arc<[u16; 256]>>,
}

impl NgramTable {
    /// (tensor id, byte offset inside that tensor) for a global row index.
    pub fn locate(&self, row: usize) -> (usize, usize) {
        let shard = row / self.rows_per_shard;
        let within = row % self.rows_per_shard;
        (self.tensor_ids[shard], within * self.src_row_bytes)
    }

    /// Discover the sharded n-gram table inside `infos`/`index`, if present.
    pub(crate) fn discover(
        infos: &[TensorInfo],
        index: &HashMap<String, usize>,
        shards: &[Shard],
    ) -> Result<Option<Self>, String> {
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
        Ok(Some(Self {
            total_rows: rows_per_shard * tensor_ids.len(),
            tensor_ids,
            rows_per_shard,
            dim,
            row_bytes: dim * 2,
            src_row_bytes: dim * first.dtype.bytes(),
            decode,
        }))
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

/// Whether `TENYAK_NGRAM_DIRECT` is set in the process environment.
pub fn ngram_direct_env() -> bool {
    std::env::var("TENYAK_NGRAM_DIRECT")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// How many threads a batched n-gram gather may use (`TENYAK_NGRAM_THREADS`, default 8).
pub fn ngram_gather_threads() -> usize {
    static THREADS: OnceLock<usize> = OnceLock::new();
    *THREADS.get_or_init(|| {
        std::env::var("TENYAK_NGRAM_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&n| n >= 1)
            .unwrap_or(8)
    })
}

fn ngram_min_rows_per_thread() -> usize {
    static MIN_ROWS: OnceLock<usize> = OnceLock::new();
    *MIN_ROWS.get_or_init(|| {
        std::env::var("TENYAK_NGRAM_MIN_ROWS_PER_THREAD")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(64)
            .max(1)
    })
}

/// A 4096-byte aligned stack buffer for `O_DIRECT` row reads (avoids heap alloc/free
/// on every gathered row and satisfies both 512B and 4Kn block alignment).
#[repr(C, align(4096))]
struct DirectPage([u8; 4096]);

/// Fallback 4096-byte aligned heap buffer for unexpectedly wide rows (> 3584 bytes).
struct AlignedBuf {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

impl AlignedBuf {
    fn new(bytes: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(bytes, 4096).expect("layout");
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

/// Mark every n-gram tensor's pages `MADV_RANDOM` so the kernel stops reading
/// a readahead window around each random row gather.
pub(crate) fn mark_ngram_random(infos: &[TensorInfo], shards: &[Shard]) {
    let ps = page_size();
    let mut per_shard: HashMap<usize, Vec<(usize, usize)>> = HashMap::new();
    for i in infos.iter().filter(|i| i.is_ngram()) {
        let base = shards[i.shard].mmap.as_ptr() as usize;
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

fn decode_row(src: &[u8], decode: &Option<Arc<[u16; 256]>>, dst: &mut [u8]) {
    match decode {
        None => dst.copy_from_slice(src),
        Some(lut) => {
            for (d, &q) in dst.as_chunks_mut::<2>().0.iter_mut().zip(src) {
                *d = lut[q as usize].to_le_bytes();
            }
        }
    }
}

pub(crate) fn gather_row(store: &ModelStore, row: usize, dst: &mut [u8]) -> Result<(), String> {
    let t = store
        .ngram
        .as_ref()
        .ok_or_else(|| "no n-gram table".to_string())?;
    if row >= t.total_rows {
        return Err(format!("n-gram row {row} out of range {}", t.total_rows));
    }
    let (tid, off) = t.locate(row);
    if store.ngram_direct() {
        return gather_row_direct(store, tid, off, t.src_row_bytes, &t.decode, dst);
    }
    let src = &store.host_bytes(tid)[off..off + t.src_row_bytes];
    decode_row(src, &t.decode, dst);
    Ok(())
}

fn gather_row_direct(
    store: &ModelStore,
    tid: usize,
    off: usize,
    src_row_bytes: usize,
    decode: &Option<Arc<[u16; 256]>>,
    dst: &mut [u8],
) -> Result<(), String> {
    const ALIGN: usize = 512;
    let info = &store.infos[tid];
    let fd = store.shards[info.shard].dfd;
    if fd < 0 {
        return Err(format!("shard {} has no O_DIRECT descriptor", info.shard));
    }
    let abs = info.offset as u64 + off as u64;
    let lo = (abs / ALIGN as u64) * ALIGN as u64;
    let skip = (abs - lo) as usize;
    let read_len = (skip + src_row_bytes).next_multiple_of(ALIGN);

    if read_len <= 4096 {
        let mut page = std::mem::MaybeUninit::<DirectPage>::uninit();
        let ptr = page.as_mut_ptr() as *mut u8;
        let n = unsafe { libc::pread(fd, ptr as *mut c_void, read_len, lo as libc::off_t) };
        if n < (skip + src_row_bytes) as isize {
            return Err(format!(
                "n-gram O_DIRECT read at {lo}: {n} bytes, need {} ({})",
                skip + src_row_bytes,
                std::io::Error::last_os_error()
            ));
        }
        // SAFETY: `pread` initialized `n >= skip + src_row_bytes` bytes at `ptr`.
        let slice = unsafe { std::slice::from_raw_parts(ptr.add(skip), src_row_bytes) };
        decode_row(slice, decode, dst);
    } else {
        let mut buf = AlignedBuf::new(read_len);
        let n = unsafe {
            libc::pread(fd, buf.as_mut_ptr() as *mut c_void, read_len, lo as libc::off_t)
        };
        if n < (skip + src_row_bytes) as isize {
            return Err(format!(
                "n-gram O_DIRECT read at {lo}: {n} bytes, need {} ({})",
                skip + src_row_bytes,
                std::io::Error::last_os_error()
            ));
        }
        decode_row(&buf.as_slice()[skip..skip + src_row_bytes], decode, dst);
    }
    Ok(())
}

pub(crate) fn gather_rows(store: &ModelStore, rows: &[u32], dst: &mut [u8]) -> Result<(), String> {
    let t = store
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

    let per_thread = ngram_min_rows_per_thread();
    let threads = ngram_gather_threads().min(rows.len() / per_thread).max(1);
    if threads <= 1 {
        for (i, &r) in rows.iter().enumerate() {
            gather_row(store, r as usize, &mut dst[i * row_bytes..(i + 1) * row_bytes])?;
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
                    if let Err(e) =
                        gather_row(store, r as usize, &mut head[i * row_bytes..(i + 1) * row_bytes])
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

/// Queue readahead (`madvise(WILLNEED)`) for the pages holding `rows`, and
/// return once the requests are issued.  A hint only: rows out of range are
/// skipped, and an `O_DIRECT` table, whose gathers never read the page cache,
/// is left alone.
pub(crate) fn advise_rows(store: &ModelStore, rows: &[u32]) {
    let Some(t) = store.ngram.as_ref() else { return };
    if store.ngram_direct() {
        return;
    }
    let ps = page_size();
    let shard_base: Vec<usize> = t
        .tensor_ids
        .iter()
        .map(|&tid| {
            let i = &store.infos[tid];
            store.shards[i.shard].mmap.as_ptr() as usize + i.offset
        })
        .collect();
    // every page each row touches (a row can straddle two), each page once
    let mut pages: Vec<usize> = Vec::with_capacity(rows.len());
    for &r in rows {
        let row = r as usize;
        if row >= t.total_rows {
            continue;
        }
        let at = shard_base[row / t.rows_per_shard] + (row % t.rows_per_shard) * t.src_row_bytes;
        let mut page = at & !(ps - 1);
        while page < at + t.src_row_bytes {
            pages.push(page);
            page += ps;
        }
    }
    pages.sort_unstable();
    pages.dedup();
    // neighbouring pages in one call
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for page in pages {
        match ranges.last_mut() {
            Some((start, len)) if *start + *len == page => *len += ps,
            _ => ranges.push((page, ps)),
        }
    }
    if ranges.is_empty() {
        return;
    }
    let threads = ngram_gather_threads().min(ranges.len() / 256).max(1);
    std::thread::scope(|scope| {
        for chunk in ranges.chunks(ranges.len().div_ceil(threads)) {
            scope.spawn(move || {
                for &(start, len) in chunk {
                    if store.stopping() {
                        break;
                    }
                    // SAFETY: a hint on pages of a mapping `store` keeps alive.
                    unsafe {
                        libc::madvise(start as *mut c_void, len, libc::MADV_WILLNEED);
                    }
                }
            });
        }
    });
}
