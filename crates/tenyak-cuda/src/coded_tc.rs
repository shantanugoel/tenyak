//! #74 microbench: host side of `kernels/tenyak_coded_tc.cu` -- a tensor-core GEMM for M > 16 that reads the
//! coded weight layout (#60), the decode-to-scratch kernel, and cuBLASLt candidate access for the `codedtc`
//! tool.  Nothing in the engine calls this.
//!
//! Block geometry is generalised over `tch` (chunks per lane per block: 4 = the #60 layout, 3 = 768-weight
//! blocks, 1 = 256-weight blocks); see the header of the `.cu`.  [`reference_pack_t`] is the host packer for
//! any `tch`: at 4 it equals [`crate::coded::reference_pack`] byte for byte (the `codedtc` selftest asserts it).

use std::os::raw::{c_char, c_int, c_void};

use crate::Stream;

extern "C" {
    fn ty_tcg_gemm(a: *const c_void, w: *const c_void, c: *mut c_void, m: c_int, n: c_int, k: c_int, variant: c_int, stream: *mut c_void) -> c_int;
    fn ty_tcg_gemm_coded(
        a: *const c_void,
        cw: *const c_void,
        rawtab: *const c_void,
        base: c_int,
        ks: c_int,
        nblk: c_int,
        tch: c_int,
        c: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        variant: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_tcg_unpack(cw: *const c_void, rawtab: *const c_void, base: c_int, ks: c_int, nblk: c_int, tch: c_int, w_out: *mut c_void, n: c_int, k: c_int, stream: *mut c_void) -> c_int;
    fn ty_tcg_variants() -> c_int;
    fn ty_tcg_variant_info(variant: c_int, info: *mut c_int) -> c_int;
    fn ty_tcg_lt_candidates(m: c_int, n: c_int, k: c_int, ws_bytes: usize, returned: *mut c_int) -> c_int;
    fn ty_tcg_lt_run(a: *const c_void, w: *const c_void, c: *mut c_void, m: c_int, n: c_int, k: c_int, ws: *mut c_void, ws_bytes: usize, idx: c_int, stream: *mut c_void) -> c_int;
    fn ty_tcg_lt_describe(m: c_int, n: c_int, k: c_int, ws_bytes: usize, idx: c_int, buf: *mut c_char, len: c_int) -> c_int;
}

/// Bytes of one coded block holding `tch * 256` weights.
pub const fn blk_bytes(tch: usize) -> usize {
    384 * tch + 16
}
/// 16-byte chunks per block.
pub const fn blk_chunks(tch: usize) -> usize {
    32 * tch
}
/// Blocks per (row, K slice).
pub fn nblk_t(k: usize, ks: usize, tch: usize) -> usize {
    (k / 8).div_ceil(ks).div_ceil(blk_chunks(tch))
}

/// A coded matrix in the (generalised) layout, as device pointers.
#[derive(Debug, Clone, Copy)]
pub struct CodedView {
    pub cw: *const c_void,
    pub rawtab: *const c_void,
    pub base: i32,
    pub ks: i32,
    pub nblk: i32,
    pub tch: i32,
    pub n: usize,
    pub k: usize,
}

fn tri(rc: c_int) -> Result<bool, i32> {
    match rc {
        0 => Ok(true),
        1 => Ok(false),
        neg => Err(-neg),
    }
}

/// Number of tiling variants.
pub fn variants() -> usize {
    unsafe { ty_tcg_variants() as usize }
}

/// (BM, BN, BK, threads, stages, dynamic smem bytes, the device's opt-in smem limit) of a variant.
pub fn variant_info(v: usize) -> Option<[i32; 7]> {
    let mut info = [0 as c_int; 7];
    (unsafe { ty_tcg_variant_info(v as c_int, info.as_mut_ptr()) } == 0).then_some(info)
}

/// `C[m][n] = A[m][k] W[n][k]^T` on raw bf16 weights, tensor cores, no split-K.  `Ok(false)` = declined
/// (m <= 16, shape, alignment, a variant that does not fit).
pub fn gemm_raw(s: &Stream, a: *const c_void, w: *const c_void, c: *mut c_void, m: usize, n: usize, k: usize, variant: usize) -> Result<bool, i32> {
    tri(unsafe { ty_tcg_gemm(a, w, c, m as c_int, n as c_int, k as c_int, variant as c_int, s.as_ptr()) })
}

/// The same GEMM reading the coded copy.  Bit-identical to [`gemm_raw`] with the same variant.
pub fn gemm_coded(s: &Stream, a: *const c_void, cv: &CodedView, c: *mut c_void, m: usize, variant: usize) -> Result<bool, i32> {
    tri(unsafe { ty_tcg_gemm_coded(a, cv.cw, cv.rawtab, cv.base, cv.ks, cv.nblk, cv.tch, c, m as c_int, cv.n as c_int, cv.k as c_int, variant as c_int, s.as_ptr()) })
}

/// Decode the whole coded matrix to raw bf16 `[n][k]` at `out`.
pub fn unpack(s: &Stream, cv: &CodedView, out: *mut c_void) -> Result<bool, i32> {
    tri(unsafe { ty_tcg_unpack(cv.cw, cv.rawtab, cv.base, cv.ks, cv.nblk, cv.tch, out, cv.n as c_int, cv.k as c_int, s.as_ptr()) })
}

/// Build the cuBLASLt descriptors and candidate list for a GEMM (call outside graph capture);
/// returns the candidate count.
pub fn lt_candidates(m: usize, n: usize, k: usize, ws_bytes: usize) -> Result<usize, i32> {
    let mut ret: c_int = 0;
    let rc = unsafe { ty_tcg_lt_candidates(m as c_int, n as c_int, k as c_int, ws_bytes, &mut ret) };
    if rc != 0 {
        return Err(rc);
    }
    Ok(ret as usize)
}

/// Run candidate `idx` of the heuristic list (after [`lt_candidates`] for the same shape and workspace
/// size).  Only calls `cublasLtMatmul`, so it is graph-capturable.
pub fn lt_run(s: &Stream, a: *const c_void, w: *const c_void, c: *mut c_void, m: usize, n: usize, k: usize, ws: *mut c_void, ws_bytes: usize, idx: usize) -> Result<(), i32> {
    let rc = unsafe { ty_tcg_lt_run(a, w, c, m as c_int, n as c_int, k as c_int, ws, ws_bytes, idx as c_int, s.as_ptr()) };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// A one-line description of candidate `idx` (algo, tile, stages, split-K, reduction, swizzle, custom,
/// inner/cluster shape, waves, workspace, cuBLASLt version).
pub fn lt_describe(m: usize, n: usize, k: usize, ws_bytes: usize, idx: usize) -> String {
    let mut buf = vec![0u8; 512];
    let rc = unsafe { ty_tcg_lt_describe(m as c_int, n as c_int, k as c_int, ws_bytes, idx as c_int, buf.as_mut_ptr().cast::<c_char>(), buf.len() as c_int) };
    if rc != 0 {
        return format!("(no candidate {idx}: rc {rc})");
    }
    let end = buf.iter().position(|&c| c == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

/// The best 8-wide window of exponent bits 7..1 over the matrix (first on a tie): the per-matrix `base`
/// every packer in this crate picks.
pub fn best_base(w: &[u16]) -> i32 {
    let mut hist = [0u64; 128];
    for &v in w {
        hist[((v >> 8) & 0x7f) as usize] += 1;
    }
    let (mut best, mut base) = (0u64, 0i32);
    for b in 0..=120usize {
        let s: u64 = hist[b..b + 8].iter().sum();
        if s > best {
            best = s;
            base = b as i32;
        }
    }
    base
}

/// Host reference packer for any `tch` (the rule of [`crate::coded::reference_pack`], block size
/// parameterised).  `base` is per matrix, so the device packer's T = 4 result is valid for any `tch`; `None`
/// picks it with the same histogram rule.  A block with more than 3 escapes is stored raw.
/// Returns (cw, rawtab as u16s, base, [escapes, escape blocks, raw blocks]).
pub fn reference_pack_t(w: &[u16], n: usize, k: usize, ks_n: usize, tch: usize, base: Option<i32>) -> (Vec<u8>, Vec<u16>, i32, [u64; 3]) {
    assert_eq!(w.len(), n * k);
    assert!(tch == 1 || tch == 3 || tch == 4);
    let base = base.unwrap_or_else(|| best_base(w));
    let chunks = k / 8;
    let per = chunks.div_ceil(ks_n);
    let nblk = nblk_t(k, ks_n, tch);
    let (blkb, wpb) = (blk_bytes(tch), 256 * tch);
    let mut cw = vec![0u8; n * ks_n * nblk * blkb];
    let mut raw: Vec<u16> = Vec::new();
    let mut stats = [0u64; 3];
    for row in 0..n {
        for ks in 0..ks_n {
            let c0 = ks * per;
            let c1 = chunks.min(c0 + per);
            for b in 0..nblk {
                let blk = &mut cw[((row * ks_n + ks) * nblk + b) * blkb..][..blkb];
                let mut ents: Vec<u32> = Vec::new();
                let mut rawb = vec![0u16; wpb];
                for lane in 0..32usize {
                    for t in 0..tch {
                        let c = c0 + lane + 32 * (tch * b + t);
                        if c >= c1 {
                            continue;
                        }
                        for e in 0..8usize {
                            let v = w[row * k + c * 8 + e];
                            rawb[lane * 8 * tch + t * 8 + e] = v;
                            let hb = (v >> 8) as i32;
                            let (s, e7) = (hb >> 7, hb & 0x7f);
                            let o = e7 - base;
                            let nib = ((s << 3) | o.clamp(0, 7)) as u8;
                            blk[lane * 8 * tch + t * 8 + e] = (v & 0xff) as u8;
                            blk[256 * tch + lane * 4 * tch + t * 4 + (e & 3)] |= nib << (4 * (e >> 2));
                            if !(0..=7).contains(&o) {
                                ents.push((((lane << 5) | (t << 3) | e) as u32) << 8 | hb as u32);
                            }
                        }
                    }
                }
                stats[0] += ents.len() as u64;
                if !ents.is_empty() {
                    stats[1] += 1;
                }
                let tr = &mut blk[384 * tch..384 * tch + 16];
                if ents.len() > crate::coded::MAX_ESC {
                    tr[0..4].copy_from_slice(&u32::MAX.to_le_bytes());
                    tr[4..8].copy_from_slice(&(stats[2] as u32).to_le_bytes());
                    stats[2] += 1;
                    raw.extend_from_slice(&rawb);
                } else {
                    tr[0..4].copy_from_slice(&(ents.len() as u32).to_le_bytes());
                    for (j, e) in ents.iter().enumerate() {
                        tr[4 + 4 * j..8 + 4 * j].copy_from_slice(&e.to_le_bytes());
                    }
                }
            }
        }
    }
    (cw, raw, base, stats)
}

/// Host decode of a [`reference_pack_t`] matrix back to bf16 bits (the codec round-trips exactly).
pub fn reference_unpack_t(cw: &[u8], raw: &[u16], base: i32, n: usize, k: usize, ks_n: usize, tch: usize) -> Vec<u16> {
    let chunks = k / 8;
    let per = chunks.div_ceil(ks_n);
    let nblk = nblk_t(k, ks_n, tch);
    let (blkb, wpb) = (blk_bytes(tch), 256 * tch);
    let mut out = vec![0u16; n * k];
    for row in 0..n {
        for ks in 0..ks_n {
            let c0 = ks * per;
            let c1 = chunks.min(c0 + per);
            for b in 0..nblk {
                let blk = &cw[((row * ks_n + ks) * nblk + b) * blkb..][..blkb];
                let tr: Vec<u32> = (0..4).map(|j| u32::from_le_bytes(blk[384 * tch + 4 * j..384 * tch + 4 * j + 4].try_into().unwrap())).collect();
                for lane in 0..32usize {
                    for t in 0..tch {
                        let c = c0 + lane + 32 * (tch * b + t);
                        if c >= c1 {
                            continue;
                        }
                        for e in 0..8usize {
                            let dst = row * k + c * 8 + e;
                            if tr[0] == u32::MAX {
                                out[dst] = raw[tr[1] as usize * wpb + lane * 8 * tch + t * 8 + e];
                                continue;
                            }
                            let lo = blk[lane * 8 * tch + t * 8 + e] as u16;
                            let nw = blk[256 * tch + lane * 4 * tch + t * 4 + (e & 3)];
                            let nib = ((nw >> (4 * (e >> 2))) & 15) as i32;
                            let mut hb = (((nib & 7) + base) | ((nib >> 3) << 7)) as u16;
                            for j in 0..tr[0] as usize {
                                let ent = tr[1 + j];
                                let pos = ent >> 8;
                                if (pos >> 5) as usize == lane && ((pos >> 3) & 3) as usize == t && (pos & 7) as usize == e {
                                    hb = (ent & 0xff) as u16;
                                }
                            }
                            out[dst] = (hb << 8) | lo;
                        }
                    }
                }
            }
        }
    }
    out
}
