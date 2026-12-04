//! FFI over the vision-tower kernels (`kernels/tenyak_vision.cu`).
//!
//! Layouts are documented at the top of the `.cu` file; the wrappers here only
//! add the Rust signatures.

use std::os::raw::{c_int, c_void};

use crate::{CudaResult, Stream};

/// A private cuBLASLt handle with a per-shape plan cache and a bias epilogue.
#[repr(C)]
pub struct VisionLt {
    _private: [u8; 0],
}

extern "C" {
    fn ty_vision_lt_create(workspace_mb: usize) -> *mut VisionLt;
    fn ty_vision_lt_destroy(lt: *mut VisionLt);
    fn ty_vision_lt_linear(
        lt: *mut VisionLt,
        stream: *mut c_void,
        a: *const c_void,
        w: *const c_void,
        bias: *const c_void,
        c: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
    ) -> c_int;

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

/// The attention variant the plain [`attn`] wrapper uses.
///
/// `TENYAK_VISION_ATTN=fma|mma` overrides it; the default is the tensor-core
/// path.  Read once, so a benchmark loop does not pay for `getenv`.
pub fn default_variant() -> i32 {
    use std::sync::OnceLock;
    static V: OnceLock<i32> = OnceLock::new();
    *V.get_or_init(|| match std::env::var("TENYAK_VISION_ATTN").as_deref() {
        Ok("fma") | Ok("0") => variant::FMA,
        _ => variant::MMA,
    })
}

fn check(rc: c_int) -> CudaResult<()> {
    if rc != 0 {
        return Err(rc);
    }
    Ok(())
}

/// cuBLASLt handle for the vision tower's GEMMs.
pub struct Lt {
    handle: *mut VisionLt,
}

impl Lt {
    pub fn new(workspace_mb: usize) -> Option<Self> {
        let handle = unsafe { ty_vision_lt_create(workspace_mb) };
        if handle.is_null() {
            return None;
        }
        Some(Self { handle })
    }

    /// `C[m, n] = A[m, k] * W[n, k]^T + bias[n]`, all row-major bf16.
    ///
    /// The bias is applied by the GEMM's epilogue, i.e. added to the fp32
    /// accumulator before the single rounding to bf16 — what upstream's
    /// `F.linear` does.
    #[allow(clippy::too_many_arguments)]
    pub fn linear(
        &self,
        stream: &Stream,
        a: *const c_void,
        w: *const c_void,
        bias: *const c_void,
        c: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        check(unsafe {
            ty_vision_lt_linear(
                self.handle,
                stream.as_ptr(),
                a,
                w,
                bias,
                c,
                m as c_int,
                n as c_int,
                k as c_int,
            )
        })
    }
}

impl Drop for Lt {
    fn drop(&mut self) {
        unsafe { ty_vision_lt_destroy(self.handle) };
    }
}

/// `out = (x - mean) * rsqrt(var + eps) * w + b` over `[rows, dim]`, fp32
/// internally, one rounding.
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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

/// Non-causal full attention inside each `cu_seqlens` segment, using
/// [`default_variant`].
#[allow(clippy::too_many_arguments)]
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
#[allow(clippy::too_many_arguments)]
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
