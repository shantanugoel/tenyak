//! FFI over the DFlash2 draft-model kernels (`kernels/tenyak_dflash.cu`).
//! Layouts are documented at the top of the `.cu` file.

use std::os::raw::{c_int, c_void};

use crate::{CudaResult, Stream};

extern "C" {
    fn ty_df_tap_copy(src: *const c_void, dst: *mut c_void, rows: c_int, h: c_int, ntap: c_int, tap: c_int, s: *mut c_void) -> c_int;
    fn ty_df_qk_norm_rope(qkv: *mut c_void, rows: c_int, ld: c_int, qw: *const c_void, kw: *const c_void, pos0: c_int, theta: f32, eps: f32, s: *mut c_void) -> c_int;
    fn ty_df_ctx_write(kv: *const c_void, n: c_int, nlayer: c_int, kw: *const c_void, pos: *const c_int, slot: *const c_int, cache: *mut c_void, ring: c_int, theta: f32, eps: f32, s: *mut c_void) -> c_int;
    fn ty_df_conv(x: *const c_void, proj: *const c_void, side: c_int, base: *const c_void, out: *mut c_void, rows: c_int, block: c_int, h: c_int, group: c_int, s: *mut c_void) -> c_int;
    fn ty_df_attn(qkv: *const c_void, ld: c_int, cache_l: *const c_void, ring: c_int, a: c_int, rows: c_int, window: c_int, nsplit: c_int, scratch_ml: *mut c_void, scratch_acc: *mut c_void, out: *mut c_void, s: *mut c_void) -> c_int;
    fn ty_df_topk16(x: *const c_void, rows: c_int, cols: c_int, ld: c_int, scratch_v: *mut c_void, scratch_i: *mut c_void, out_v: *mut f32, out_i: *mut c_int, s: *mut c_void) -> c_int;
    fn ty_df_select(cand: *const c_int, unary: *const f32, hp: *const c_void, p: *const c_void, sc: *const c_void, rank: c_int, n: c_int, anchor: *const c_int, out: *mut c_int, s: *mut c_void) -> c_int;
    fn ty_df_add_offset(ix: *mut c_void, n: c_int, off: c_int, stream: *mut c_void) -> c_int;
    fn ty_df_merge16(va: *const c_void, ia: *const c_void, vb: *const c_void, ib: *const c_void, out_v: *mut c_void, out_i: *mut c_void, rows: c_int, s: *mut c_void) -> c_int;
}

fn check(rc: c_int) -> CudaResult<()> {
    if rc == 0 { Ok(()) } else { Err(rc) }
}

/// `dst[r, tap*h ..] = src[r, ..]` for `rows` rows (`dst` row stride `ntap*h`).
pub fn tap_copy(s: &Stream, src: *const c_void, dst: *mut c_void, rows: usize, h: usize, ntap: usize, tap: usize) -> CudaResult<()> {
    check(unsafe { ty_df_tap_copy(src, dst, rows as c_int, h as c_int, ntap as c_int, tap as c_int, s.as_ptr()) })
}

/// Per-head RMSNorm + NeoX rope of the q and k heads of a `[rows, ld]` qkv block, in place.
pub fn qk_norm_rope(s: &Stream, qkv: *mut c_void, rows: usize, ld: usize, qw: *const c_void, kw: *const c_void, pos0: usize, theta: f32, eps: f32) -> CudaResult<()> {
    check(unsafe { ty_df_qk_norm_rope(qkv, rows as c_int, ld as c_int, qw, kw, pos0 as c_int, theta, eps, s.as_ptr()) })
}

/// k_norm + rope the context K of every layer and store K/V into the per-slot ring.
pub fn ctx_write(s: &Stream, kv: *const c_void, n: usize, nlayer: usize, kw: *const c_void, pos: *const c_int, slot: *const c_int, cache: *mut c_void, ring: usize, theta: f32, eps: f32) -> CudaResult<()> {
    check(unsafe { ty_df_ctx_write(kv, n as c_int, nlayer as c_int, kw, pos, slot, cache, ring as c_int, theta, eps, s.as_ptr()) })
}

/// Grouped dynamic conv, `side` 0 (input) or 1 (output).
pub fn conv(s: &Stream, x: *const c_void, proj: *const c_void, side: usize, base: *const c_void, out: *mut c_void, rows: usize, block: usize, h: usize, group: usize) -> CudaResult<()> {
    check(unsafe { ty_df_conv(x, proj, side as c_int, base, out, rows as c_int, block as c_int, h as c_int, group as c_int, s.as_ptr()) })
}

/// Block attention over the ring + the causal block.
pub fn attn(s: &Stream, qkv: *const c_void, ld: usize, cache_l: *const c_void, ring: usize, a: usize, rows: usize, window: usize, nsplit: usize, scratch_ml: *mut c_void, scratch_acc: *mut c_void, out: *mut c_void) -> CudaResult<()> {
    check(unsafe { ty_df_attn(qkv, ld as c_int, cache_l, ring as c_int, a as c_int, rows as c_int, window as c_int, nsplit as c_int, scratch_ml, scratch_acc, out, s.as_ptr()) })
}

/// Row-wise top-16 (descending) over the first `cols` of a `[rows, ld]` bf16 matrix.
pub fn topk16(s: &Stream, x: *const c_void, rows: usize, cols: usize, ld: usize, scratch_v: *mut c_void, scratch_i: *mut c_void, out_v: *mut f32, out_i: *mut c_int) -> CudaResult<()> {
    check(unsafe { ty_df_topk16(x, rows as c_int, cols as c_int, ld as c_int, scratch_v, scratch_i, out_v, out_i, s.as_ptr()) })
}

/// Greedy walk of the candidate selector's lattice.
/// Merge two top-16 sets per row into the row's top-16 (descending).
/// Add `off` to each of `n` ints in place.  Used to rebase the control-token
/// topk's slice-relative column indices to real token ids.
pub fn add_offset(s: &Stream, ix: *mut c_int, n: usize, off: i32) -> CudaResult<()> {
    check(unsafe { ty_df_add_offset(ix as *mut c_void, n as c_int, off as c_int, s.as_ptr()) })
}

pub fn merge16(s: &Stream, va: *const c_void, ia: *const c_void, vb: *const c_void, ib: *const c_void,
               out_v: *mut f32, out_i: *mut c_int, rows: usize) -> CudaResult<()> {
    check(unsafe { ty_df_merge16(va, ia, vb, ib, out_v as *mut c_void, out_i as *mut c_void, rows as c_int, s.as_ptr()) })
}

pub fn select(s: &Stream, cand: *const c_int, unary: *const f32, hp: *const c_void, p: *const c_void, sc: *const c_void, rank: usize, n: usize, anchor: *const c_int, out: *mut c_int) -> CudaResult<()> {
    check(unsafe { ty_df_select(cand, unary, hp, p, sc, rank as c_int, n as c_int, anchor, out, s.as_ptr()) })
}

/// Scratch the topk kernels need, in bytes: (values, indices).
pub fn topk_scratch_bytes(rows: usize) -> (usize, usize) {
    (rows * 32 * 16 * 4, rows * 32 * 16 * 4)
}
