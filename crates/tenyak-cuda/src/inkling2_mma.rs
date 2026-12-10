//! FFI wrappers over `kernels/tenyak_inkling2_mma.cu` (compiled for `sm_121a`):
//! NVFP4 (`fouroversix_mae`) and MXFP8 (`ue8m0`) quantizers, fused interleaved
//! softcapped SwiGLU, row-invariant decode GEMVs, and native `sm_121a`
//! block-scaled MMA grouped MoE GEMMs.

use std::os::raw::{c_int, c_void};

use crate::{CudaResult, Stream};

extern "C" {
    fn ty_inkling_quant_nvfp4(
        x: *const c_void,
        x_q: *mut c_void,
        x_s: *mut c_void,
        x_amax: *mut f32,
        r: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_quant_mxfp8(
        x: *const c_void,
        x_q: *mut c_void,
        x_s: *mut c_void,
        r: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_swiglu_quant_nvfp4(
        w13_out: *const c_void,
        mid_q: *mut c_void,
        mid_s: *mut c_void,
        mid_amax: *mut f32,
        r: c_int,
        i: c_int,
        gate_cap: f32,
        up_cap: f32,
        in_is_f32: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_swiglu_quant_mxfp8(
        w13_out: *const c_void,
        mid_q: *mut c_void,
        mid_s: *mut c_void,
        r: c_int,
        i: c_int,
        gate_cap: f32,
        up_cap: f32,
        in_is_f32: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_swiglu_interleaved_bf16(
        w13_out: *const c_void,
        out: *mut c_void,
        r: c_int,
        i: c_int,
        gate_cap: f32,
        up_cap: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_moed_w13_nvfp4(
        x_q: *const c_void,
        x_s: *const c_void,
        x_amax: *const f32,
        w_q: *const c_void,
        w_s: *const c_void,
        w_amax: *const f32,
        w_denom: *const f32,
        router_idx: *const c_int,
        out: *mut c_void,
        t: c_int,
        e: c_int,
        top_k: c_int,
        h: c_int,
        i: c_int,
        gate_cap: f32,
        up_cap: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_moed_w2_nvfp4(
        mid_q: *const c_void,
        mid_s: *const c_void,
        mid_amax: *const f32,
        w_q: *const c_void,
        w_s: *const c_void,
        w_amax: *const f32,
        w_denom: *const f32,
        router_idx: *const c_int,
        router_w: *const f32,
        out: *mut c_void,
        t: c_int,
        e: c_int,
        top_k: c_int,
        h: c_int,
        i: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_moed_w13_mxfp8(
        x_q: *const c_void,
        x_s: *const c_void,
        w_q: *const c_void,
        w_s: *const c_void,
        router_idx: *const c_int,
        out: *mut c_void,
        t: c_int,
        e: c_int,
        top_k: c_int,
        h: c_int,
        i: c_int,
        gate_cap: f32,
        up_cap: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_moed_w2_mxfp8(
        mid_q: *const c_void,
        mid_s: *const c_void,
        w_q: *const c_void,
        w_s: *const c_void,
        router_idx: *const c_int,
        router_w: *const f32,
        out: *mut c_void,
        t: c_int,
        e: c_int,
        top_k: c_int,
        h: c_int,
        i: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_moe_tile_bm(t: c_int) -> c_int;

    fn ty_inkling_moe_max_tiles(t: c_int, e: c_int, top_k: c_int, bm: c_int) -> usize;

    fn ty_inkling_moe_sort(
        router_idx: *const c_int,
        dst2src: *mut c_int,
        src2dst: *mut c_int,
        pair_token: *mut c_int,
        expert_count: *mut c_int,
        expert_offset: *mut c_int,
        tile_expert: *mut c_int,
        tile_start: *mut c_int,
        tile_count: *mut c_int,
        t: c_int,
        e: c_int,
        top_k: c_int,
        bm: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_moe_gemm_nvfp4(
        x_q: *const c_void,
        x_s: *const c_void,
        x_amax: *const f32,
        w_q: *const c_void,
        w_s: *const c_void,
        w_amax: *const f32,
        w_denom: *const f32,
        tile_expert: *const c_int,
        tile_start: *const c_int,
        tile_count: *const c_int,
        pair_token: *const c_int,
        out: *mut c_void,
        n: c_int,
        k: c_int,
        max_tiles: c_int,
        bm: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_moe_gemm_mxfp8(
        x_q: *const c_void,
        x_s: *const c_void,
        w_q: *const c_void,
        w_s: *const c_void,
        tile_expert: *const c_int,
        tile_start: *const c_int,
        tile_count: *const c_int,
        pair_token: *const c_int,
        out: *mut c_void,
        n: c_int,
        k: c_int,
        max_tiles: c_int,
        bm: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_moe_scatter_reduce(
        y_sorted: *const c_void,
        dst2src: *const c_int,
        router_w: *const f32,
        out: *mut c_void,
        acc_f32: *mut f32,
        t: c_int,
        top_k: c_int,
        h: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_moe_combine_sorted(
        y_sorted: *const c_void,
        src2dst: *const c_int,
        router_w: *const f32,
        out: *mut c_void,
        t: c_int,
        top_k: c_int,
        h: c_int,
        stream: *mut c_void,
    ) -> c_int;
}

fn check(rc: c_int) -> CudaResult<()> {
    if rc != 0 {
        Err(rc)
    } else {
        Ok(())
    }
}

/// Quantize BF16 `[r, k]` (`k % 16 == 0`) to NVFP4 (`fouroversix_mae`):
/// `x_q: u8 [r, k/2]`, `x_s: e4m3 [r, k/16]`, `x_amax: f32 [r]`.
///
/// # Safety
/// All pointers must be valid device pointers sized for `r` and `k`.
pub unsafe fn quant_nvfp4(
    s: &Stream,
    x: *const c_void,
    x_q: *mut c_void,
    x_s: *mut c_void,
    x_amax: *mut f32,
    r: usize,
    k: usize,
) -> CudaResult<()> {
    check(ty_inkling_quant_nvfp4(
        x,
        x_q,
        x_s,
        x_amax,
        r as c_int,
        k as c_int,
        s.as_ptr(),
    ))
}

/// Quantize BF16 `[r, k]` (`k % 32 == 0`) to MXFP8 (`ue8m0`):
/// `x_q: e4m3 [r, k]`, `x_s: u8 [r, k/32]`.
///
/// # Safety
/// All pointers must be valid device pointers sized for `r` and `k`.
pub unsafe fn quant_mxfp8(
    s: &Stream,
    x: *const c_void,
    x_q: *mut c_void,
    x_s: *mut c_void,
    r: usize,
    k: usize,
) -> CudaResult<()> {
    check(ty_inkling_quant_mxfp8(
        x,
        x_q,
        x_s,
        r as c_int,
        k as c_int,
        s.as_ptr(),
    ))
}

/// Fused interleaved softcapped SwiGLU on `[r, 2*i]` (BF16 if `!in_is_f32`, else FP32)
/// followed by NVFP4 (`fouroversix_mae`) quantization into `[r, i/2]`, `[r, i/16]`, `[r]`.
///
/// # Safety
/// All pointers must be valid device pointers sized for `r` and `i`.
pub unsafe fn swiglu_quant_nvfp4(
    s: &Stream,
    w13_out: *const c_void,
    mid_q: *mut c_void,
    mid_s: *mut c_void,
    mid_amax: *mut f32,
    r: usize,
    i: usize,
    gate_cap: f32,
    up_cap: f32,
    in_is_f32: bool,
) -> CudaResult<()> {
    check(ty_inkling_swiglu_quant_nvfp4(
        w13_out,
        mid_q,
        mid_s,
        mid_amax,
        r as c_int,
        i as c_int,
        gate_cap,
        up_cap,
        if in_is_f32 { 1 } else { 0 },
        s.as_ptr(),
    ))
}

/// Fused interleaved softcapped SwiGLU on `[r, 2*i]` (BF16 if `!in_is_f32`, else FP32)
/// followed by MXFP8 (`ue8m0`) quantization into `[r, i]` and `[r, i/32]`.
///
/// # Safety
/// All pointers must be valid device pointers sized for `r` and `i`.
pub unsafe fn swiglu_quant_mxfp8(
    s: &Stream,
    w13_out: *const c_void,
    mid_q: *mut c_void,
    mid_s: *mut c_void,
    r: usize,
    i: usize,
    gate_cap: f32,
    up_cap: f32,
    in_is_f32: bool,
) -> CudaResult<()> {
    check(ty_inkling_swiglu_quant_mxfp8(
        w13_out,
        mid_q,
        mid_s,
        r as c_int,
        i as c_int,
        gate_cap,
        up_cap,
        if in_is_f32 { 1 } else { 0 },
        s.as_ptr(),
    ))
}

/// Interleaved softcapped SwiGLU: BF16 `[r, 2*i]` -> BF16 `[r, i]`.
///
/// # Safety
/// `w13_out` and `out` must be valid device pointers sized for `[r, 2*i]` and `[r, i]` BF16.
pub unsafe fn swiglu_interleaved_bf16(
    s: &Stream,
    w13_out: *const c_void,
    out: *mut c_void,
    r: usize,
    i: usize,
    gate_cap: f32,
    up_cap: f32,
) -> CudaResult<()> {
    check(ty_inkling_swiglu_interleaved_bf16(
        w13_out,
        out,
        r as c_int,
        i as c_int,
        gate_cap,
        up_cap,
        s.as_ptr(),
    ))
}

/// Row-invariant NVFP4 decode `w13` + fused softcapped SwiGLU -> BF16 `[t, top_k, i]`.
///
/// # Safety
/// All pointers must be valid device pointers with matching shapes.
pub unsafe fn moed_w13_nvfp4(
    s: &Stream,
    x_q: *const c_void,
    x_s: *const c_void,
    x_amax: *const f32,
    w_q: *const c_void,
    w_s: *const c_void,
    w_amax: *const f32,
    w_denom: *const f32,
    router_idx: *const i32,
    out: *mut c_void,
    t: usize,
    e: usize,
    top_k: usize,
    h: usize,
    i: usize,
    gate_cap: f32,
    up_cap: f32,
) -> CudaResult<()> {
    check(ty_inkling_moed_w13_nvfp4(
        x_q,
        x_s,
        x_amax,
        w_q,
        w_s,
        w_amax,
        w_denom,
        router_idx,
        out,
        t as c_int,
        e as c_int,
        top_k as c_int,
        h as c_int,
        i as c_int,
        gate_cap,
        up_cap,
        s.as_ptr(),
    ))
}

/// Row-invariant NVFP4 decode `w2` with FP32 `router_w` accumulation -> BF16 `[t, h]`.
///
/// # Safety
/// All pointers must be valid device pointers with matching shapes.
pub unsafe fn moed_w2_nvfp4(
    s: &Stream,
    mid_q: *const c_void,
    mid_s: *const c_void,
    mid_amax: *const f32,
    w_q: *const c_void,
    w_s: *const c_void,
    w_amax: *const f32,
    w_denom: *const f32,
    router_idx: *const i32,
    router_w: *const f32,
    out: *mut c_void,
    t: usize,
    e: usize,
    top_k: usize,
    h: usize,
    i: usize,
) -> CudaResult<()> {
    check(ty_inkling_moed_w2_nvfp4(
        mid_q,
        mid_s,
        mid_amax,
        w_q,
        w_s,
        w_amax,
        w_denom,
        router_idx,
        router_w,
        out,
        t as c_int,
        e as c_int,
        top_k as c_int,
        h as c_int,
        i as c_int,
        s.as_ptr(),
    ))
}

/// Row-invariant MXFP8 decode `w13` + fused softcapped SwiGLU -> BF16 `[t, top_k, i]`.
///
/// # Safety
/// All pointers must be valid device pointers with matching shapes.
pub unsafe fn moed_w13_mxfp8(
    s: &Stream,
    x_q: *const c_void,
    x_s: *const c_void,
    w_q: *const c_void,
    w_s: *const c_void,
    router_idx: *const i32,
    out: *mut c_void,
    t: usize,
    e: usize,
    top_k: usize,
    h: usize,
    i: usize,
    gate_cap: f32,
    up_cap: f32,
) -> CudaResult<()> {
    check(ty_inkling_moed_w13_mxfp8(
        x_q,
        x_s,
        w_q,
        w_s,
        router_idx,
        out,
        t as c_int,
        e as c_int,
        top_k as c_int,
        h as c_int,
        i as c_int,
        gate_cap,
        up_cap,
        s.as_ptr(),
    ))
}

/// Row-invariant MXFP8 decode `w2` with FP32 `router_w` accumulation -> BF16 `[t, h]`.
///
/// # Safety
/// All pointers must be valid device pointers with matching shapes.
pub unsafe fn moed_w2_mxfp8(
    s: &Stream,
    mid_q: *const c_void,
    mid_s: *const c_void,
    w_q: *const c_void,
    w_s: *const c_void,
    router_idx: *const i32,
    router_w: *const f32,
    out: *mut c_void,
    t: usize,
    e: usize,
    top_k: usize,
    h: usize,
    i: usize,
) -> CudaResult<()> {
    check(ty_inkling_moed_w2_mxfp8(
        mid_q,
        mid_s,
        w_q,
        w_s,
        router_idx,
        router_w,
        out,
        t as c_int,
        e as c_int,
        top_k as c_int,
        h as c_int,
        i as c_int,
        s.as_ptr(),
    ))
}

/// Default M-tile height (`16` for `t <= 255`, `64` otherwise) for grouped MMA kernels.
pub fn moe_tile_bm(t: usize) -> usize {
    unsafe { ty_inkling_moe_tile_bm(t as c_int) as usize }
}

/// Upper bound on M-tiles produced by [`moe_sort`] for `(t, e, top_k, bm)`.
pub fn moe_max_tiles(t: usize, e: usize, top_k: usize, bm: usize) -> usize {
    unsafe { ty_inkling_moe_max_tiles(t as c_int, e as c_int, top_k as c_int, bm as c_int) }
}

/// Bucket-sort `[t, top_k]` routed pairs by expert (`e <= 1024`, `bm` in `{16, 64}`).
/// `dst2src`, `src2dst`, `pair_token`, `expert_count`, and `expert_offset` are nullable.
///
/// # Safety
/// Non-null pointers must be valid device buffers sized for `t * top_k`, `e`, or `max_tiles`.
pub unsafe fn moe_sort(
    s: &Stream,
    router_idx: *const i32,
    dst2src: *mut i32,
    src2dst: *mut i32,
    pair_token: *mut i32,
    expert_count: *mut i32,
    expert_offset: *mut i32,
    tile_expert: *mut i32,
    tile_start: *mut i32,
    tile_count: *mut i32,
    t: usize,
    e: usize,
    top_k: usize,
    bm: usize,
) -> CudaResult<()> {
    check(ty_inkling_moe_sort(
        router_idx,
        dst2src,
        src2dst,
        pair_token,
        expert_count,
        expert_offset,
        tile_expert,
        tile_start,
        tile_count,
        t as c_int,
        e as c_int,
        top_k as c_int,
        bm as c_int,
        s.as_ptr(),
    ))
}

/// Grouped NVFP4 MMA (`m16n8k64.kind::mxf4nvf4.block_scale.scale_vec::4X.ue4m3`) -> BF16 `[r, n]`.
/// If `pair_token` is non-null, row `m` reads `x[pair_token[p0 + m]]` (for `w13`);
/// if null, row `m` reads `x[p0 + m]` directly (for `w2`).
///
/// # Safety
/// All pointers must be valid device pointers with matching shapes and `bm` in `{16, 64}`.
pub unsafe fn moe_gemm_nvfp4(
    s: &Stream,
    x_q: *const c_void,
    x_s: *const c_void,
    x_amax: *const f32,
    w_q: *const c_void,
    w_s: *const c_void,
    w_amax: *const f32,
    w_denom: *const f32,
    tile_expert: *const i32,
    tile_start: *const i32,
    tile_count: *const i32,
    pair_token: *const i32,
    out: *mut c_void,
    n: usize,
    k: usize,
    max_tiles: usize,
    bm: usize,
) -> CudaResult<()> {
    check(ty_inkling_moe_gemm_nvfp4(
        x_q,
        x_s,
        x_amax,
        w_q,
        w_s,
        w_amax,
        w_denom,
        tile_expert,
        tile_start,
        tile_count,
        pair_token,
        out,
        n as c_int,
        k as c_int,
        max_tiles as c_int,
        bm as c_int,
        s.as_ptr(),
    ))
}

/// Grouped MXFP8 MMA (`m16n8k32.kind::mxf8f6f4.block_scale.scale_vec::1X.ue8m0`) -> BF16 `[r, n]`.
/// If `pair_token` is non-null, row `m` reads `x[pair_token[p0 + m]]`; if null, `x[p0 + m]`.
///
/// # Safety
/// All pointers must be valid device pointers with matching shapes and `bm` in `{16, 64}`.
pub unsafe fn moe_gemm_mxfp8(
    s: &Stream,
    x_q: *const c_void,
    x_s: *const c_void,
    w_q: *const c_void,
    w_s: *const c_void,
    tile_expert: *const i32,
    tile_start: *const i32,
    tile_count: *const i32,
    pair_token: *const i32,
    out: *mut c_void,
    n: usize,
    k: usize,
    max_tiles: usize,
    bm: usize,
) -> CudaResult<()> {
    check(ty_inkling_moe_gemm_mxfp8(
        x_q,
        x_s,
        w_q,
        w_s,
        tile_expert,
        tile_start,
        tile_count,
        pair_token,
        out,
        n as c_int,
        k as c_int,
        max_tiles as c_int,
        bm as c_int,
        s.as_ptr(),
    ))
}

/// Scatter-reduce sorted `[t*top_k, h]` BF16 outputs via `dst2src` and FP32 `router_w`
/// into BF16 `[t, h]`. `acc_f32` must be a valid `[t, h]` FP32 scratch buffer.
///
/// # Safety
/// All non-null pointers must be valid device pointers with matching shapes.
pub unsafe fn moe_scatter_reduce(
    s: &Stream,
    y_sorted: *const c_void,
    dst2src: *const i32,
    router_w: *const f32,
    out: *mut c_void,
    acc_f32: *mut f32,
    t: usize,
    top_k: usize,
    h: usize,
) -> CudaResult<()> {
    check(ty_inkling_moe_scatter_reduce(
        y_sorted,
        dst2src,
        router_w,
        out,
        acc_f32,
        t as c_int,
        top_k as c_int,
        h as c_int,
        s.as_ptr(),
    ))
}

/// Deterministic fixed-order (`0..top_k-1`) gather-reduce of `[t*top_k, h]` BF16 sorted
/// outputs via `src2dst` and FP32 `router_w` into BF16 `[t, h]`.
///
/// # Safety
/// All pointers must be valid device pointers with matching shapes.
pub unsafe fn moe_combine(
    s: &Stream,
    y_sorted: *const c_void,
    src2dst: *const i32,
    router_w: *const f32,
    out: *mut c_void,
    t: usize,
    top_k: usize,
    h: usize,
) -> CudaResult<()> {
    check(ty_inkling_moe_combine_sorted(
        y_sorted,
        src2dst,
        router_w,
        out,
        t as c_int,
        top_k as c_int,
        h as c_int,
        s.as_ptr(),
    ))
}
