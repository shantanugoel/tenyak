//! FFI over the vision-tower kernels (`kernels/tenyak_vision.cu`).
//!
//! Layouts are documented at the top of the `.cu` file; the wrappers here only
//! add the Rust signatures.

use std::os::raw::{c_int, c_void};

use crate::{CudaResult, Stream};

extern "C" {
    fn ty_vision_layernorm(
        x: *const c_void,
        w: *const c_void,
        b: *const c_void,
        out: *mut c_void,
        rows: c_int,
        dim: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_vision_gelu_tanh(x: *mut c_void, n: usize, stream: *mut c_void) -> c_int;
    fn ty_vision_gelu_erf(x: *mut c_void, n: usize, stream: *mut c_void) -> c_int;
    fn ty_vision_silu(x: *mut c_void, n: usize, stream: *mut c_void) -> c_int;
    fn ty_vision_pos_embed(
        table: *const c_void,
        indices: *const c_void,
        weights: *const c_void,
        out: *mut c_void,
        patches: c_int,
        dim: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_vision_rope_axial(
        src: *const c_void,
        dst: *mut c_void,
        cos: *const c_void,
        sin: *const c_void,
        tokens: c_int,
        heads: c_int,
        dim: c_int,
        src_col: c_int,
        src_row: c_int,
        dst_col: c_int,
        dst_row: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_vision_rope_pairwise(
        src: *const c_void,
        dst: *mut c_void,
        cos: *const c_void,
        sin: *const c_void,
        tokens: c_int,
        heads: c_int,
        dim: c_int,
        src_col: c_int,
        src_row: c_int,
        dst_col: c_int,
        dst_row: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_vision_layerscale_add(
        x: *const c_void,
        gamma: *const c_void,
        resid: *mut c_void,
        rows: c_int,
        dim: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_vision_unmerge_patches(
        pixel_values: *const c_void,
        out: *mut c_void,
        n_tokens: c_int,
        merge: c_int,
        patch: c_int,
        channels: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_vision_scatter_cls_and_patches(
        class_emb: *const c_void,
        cls_pos_emb: *const c_void,
        patch_emb: *const c_void,
        pos_emb: *const c_void,
        cu_seqlens: *const c_void,
        patch_index: *const c_void,
        out: *mut c_void,
        num_images: c_int,
        num_patches: c_int,
        dim: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_vision_gather_patches(
        src: *const c_void,
        patch_index: *const c_void,
        out: *mut c_void,
        num_patches: c_int,
        dim: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_vision_nemo_merge(
        src: *const c_void,
        dst: *mut c_void,
        rows: c_int,
        cols: c_int,
        hidden: c_int,
        patch_major: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_vision_attn(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        cu_seqlens: *const c_void,
        out: *mut c_void,
        tokens: c_int,
        heads: c_int,
        dim: c_int,
        num_segments: c_int,
        max_seg_len: c_int,
        q_col: c_int,
        q_row: c_int,
        k_col: c_int,
        k_row: c_int,
        v_col: c_int,
        v_row: c_int,
        scale: f32,
        variant: c_int,
        stream: *mut c_void,
    ) -> c_int;
}

/// Which attention implementation to run.
pub mod variant {
    /// The original FMA (CUDA-core) flash-attention kernel.
    pub const FMA: i32 = 0;
    /// bf16 tensor cores (`mma.m16n8k16`), the default.
    pub const MMA: i32 = 1;
}

/// The attention variant the plain [`attn`] wrapper uses: the tensor-core path.
pub fn default_variant() -> i32 {
    variant::MMA
}

fn check(rc: c_int) -> CudaResult<()> {
    if rc != 0 {
        return Err(rc);
    }
    Ok(())
}

/// `out = (x - mean) * rsqrt(var + eps) * w + b` over `[rows, dim]`, fp32
/// internally, one rounding.
pub fn layernorm(
    stream: &Stream,
    x: *const c_void,
    w: *const c_void,
    b: *const c_void,
    out: *mut c_void,
    rows: usize,
    dim: usize,
    eps: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_vision_layernorm(
            x,
            w,
            b,
            out,
            rows as c_int,
            dim as c_int,
            eps,
            stream.as_ptr(),
        )
    })
}

/// In-place `gelu_pytorch_tanh` (the MLP's activation).
pub fn gelu_tanh(stream: &Stream, x: *mut c_void, n: usize) -> CudaResult<()> {
    check(unsafe { ty_vision_gelu_tanh(x, n, stream.as_ptr()) })
}

/// In-place exact `nn.GELU()` (the merger's activation).
pub fn gelu_erf(stream: &Stream, x: *mut c_void, n: usize) -> CudaResult<()> {
    check(unsafe { ty_vision_gelu_erf(x, n, stream.as_ptr()) })
}

/// In-place SiLU.  **Not** part of the tower: this exists only so
/// `visioncheck`'s negative control can substitute a genuinely wrong
/// activation.
pub fn silu(stream: &Stream, x: *mut c_void, n: usize) -> CudaResult<()> {
    check(unsafe { ty_vision_silu(x, n, stream.as_ptr()) })
}

/// `out[p, d] = sum_t w[p, t] * table[idx[p, t], d]` — the resampled position
/// embedding, fp32 internally, one rounding.
pub fn pos_embed(
    stream: &Stream,
    table: *const c_void,
    indices: *const c_void,
    weights: *const c_void,
    out: *mut c_void,
    patches: usize,
    dim: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_vision_pos_embed(
            table,
            indices,
            weights,
            out,
            patches as c_int,
            dim as c_int,
            stream.as_ptr(),
        )
    })
}

/// Axial 2-D RoPE (`rotate_half` convention), fp32 internally, out of place.
pub fn rope_axial(
    stream: &Stream,
    src: *const c_void,
    dst: *mut c_void,
    cos: *const c_void,
    sin: *const c_void,
    tokens: usize,
    heads: usize,
    dim: usize,
    src_col: usize,
    src_row: usize,
    dst_col: usize,
    dst_row: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_vision_rope_axial(
            src,
            dst,
            cos,
            sin,
            tokens as c_int,
            heads as c_int,
            dim as c_int,
            src_col as c_int,
            src_row as c_int,
            dst_col as c_int,
            dst_row as c_int,
            stream.as_ptr(),
        )
    })
}

/// Pairwise 2-D axial RoPE (`(2k, 2k+1)` pairs), fp32 internally, out of place.
pub fn rope_pairwise(
    stream: &Stream,
    src: *const c_void,
    dst: *mut c_void,
    cos: *const c_void,
    sin: *const c_void,
    tokens: usize,
    heads: usize,
    dim: usize,
    src_col: usize,
    src_row: usize,
    dst_col: usize,
    dst_row: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_vision_rope_pairwise(
            src,
            dst,
            cos,
            sin,
            tokens as c_int,
            heads as c_int,
            dim as c_int,
            src_col as c_int,
            src_row as c_int,
            dst_col as c_int,
            dst_row as c_int,
            stream.as_ptr(),
        )
    })
}

/// Exact BF16 LayerScale residual add:
/// `resid = bf16(f32(resid) + f32(bf16(f32(gamma) * f32(x))))`.
pub fn layerscale_add(
    stream: &Stream,
    x: *const c_void,
    gamma: *const c_void,
    resid: *mut c_void,
    rows: usize,
    dim: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_vision_layerscale_add(
            x,
            gamma,
            resid,
            rows as c_int,
            dim as c_int,
            stream.as_ptr(),
        )
    })
}

/// Unmerge FP32 `pixel_values` `[n_tokens, merge, patch, merge, patch, channels]`
/// into BF16 `[n_tokens * merge * merge, patch * patch * channels]`.
pub fn unmerge_patches(
    stream: &Stream,
    pixel_values: *const c_void,
    out: *mut c_void,
    n_tokens: usize,
    merge: usize,
    patch: usize,
    channels: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_vision_unmerge_patches(
            pixel_values,
            out,
            n_tokens as c_int,
            merge as c_int,
            patch as c_int,
            channels as c_int,
            stream.as_ptr(),
        )
    })
}

/// Scatter `bf16(f32(class_emb) + f32(cls_pos_emb))` to `cu_seqlens[img]`
/// and `bf16(f32(patch_emb[p]) + f32(pos_emb[p]))` to `patch_index[p]`.
pub fn scatter_cls_and_patches(
    stream: &Stream,
    class_emb: *const c_void,
    cls_pos_emb: *const c_void,
    patch_emb: *const c_void,
    pos_emb: *const c_void,
    cu_seqlens: *const c_void,
    patch_index: *const c_void,
    out: *mut c_void,
    num_images: usize,
    num_patches: usize,
    dim: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_vision_scatter_cls_and_patches(
            class_emb,
            cls_pos_emb,
            patch_emb,
            pos_emb,
            cu_seqlens,
            patch_index,
            out,
            num_images as c_int,
            num_patches as c_int,
            dim as c_int,
            stream.as_ptr(),
        )
    })
}

/// Gather `[num_patches, dim]` BF16 rows from `src` at `patch_index`.
pub fn gather_patches(
    stream: &Stream,
    src: *const c_void,
    patch_index: *const c_void,
    out: *mut c_void,
    num_patches: usize,
    dim: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_vision_gather_patches(
            src,
            patch_index,
            out,
            num_patches as c_int,
            dim as c_int,
            stream.as_ptr(),
        )
    })
}

/// NemoChonk/Pixtral 2x2 patch merger input: each 2x2 block's four raster
/// patches interleaved feature-major `[p0[d], p1[d], p2[d], p3[d]]`.
/// `patch_major` selects the wrong layout for the negative control.
pub fn nemo_merge_patches(
    stream: &Stream,
    src: *const c_void,
    dst: *mut c_void,
    rows: usize,
    cols: usize,
    hidden: usize,
    patch_major: bool,
) -> CudaResult<()> {
    check(unsafe {
        ty_vision_nemo_merge(
            src,
            dst,
            rows as c_int,
            cols as c_int,
            hidden as c_int,
            patch_major as c_int,
            stream.as_ptr(),
        )
    })
}

/// Non-causal full attention inside each `cu_seqlens` segment, using
/// [`default_variant`].
pub fn attn(
    stream: &Stream,
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    cu_seqlens: *const c_void,
    out: *mut c_void,
    tokens: usize,
    heads: usize,
    dim: usize,
    num_segments: usize,
    max_seg_len: usize,
    q_col: usize,
    q_row: usize,
    k_col: usize,
    k_row: usize,
    v_col: usize,
    v_row: usize,
    scale: f32,
) -> CudaResult<()> {
    attn_variant(
        stream,
        q,
        k,
        v,
        cu_seqlens,
        out,
        tokens,
        heads,
        dim,
        num_segments,
        max_seg_len,
        q_col,
        q_row,
        k_col,
        k_row,
        v_col,
        v_row,
        scale,
        default_variant(),
    )
}

/// Non-causal full attention inside each `cu_seqlens` segment, with the
/// implementation chosen explicitly ([`variant::FMA`] or [`variant::MMA`]).
pub fn attn_variant(
    stream: &Stream,
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    cu_seqlens: *const c_void,
    out: *mut c_void,
    tokens: usize,
    heads: usize,
    dim: usize,
    num_segments: usize,
    max_seg_len: usize,
    q_col: usize,
    q_row: usize,
    k_col: usize,
    k_row: usize,
    v_col: usize,
    v_row: usize,
    scale: f32,
    variant: i32,
) -> CudaResult<()> {
    check(unsafe {
        ty_vision_attn(
            q,
            k,
            v,
            cu_seqlens,
            out,
            tokens as c_int,
            heads as c_int,
            dim as c_int,
            num_segments as c_int,
            max_seg_len as c_int,
            q_col as c_int,
            q_row as c_int,
            k_col as c_int,
            k_row as c_int,
            v_col as c_int,
            v_row as c_int,
            scale,
            variant,
            stream.as_ptr(),
        )
    })
}
