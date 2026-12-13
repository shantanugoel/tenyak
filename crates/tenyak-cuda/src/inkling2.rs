//! Safe-ish FFI wrappers over the non-MMA Inkling-2-Mini kernels in
//! `kernels/tenyak_inkling2.cu`.
//!
//! All tensor arguments are raw device pointers in row-major layout unless noted;
//! `seq_ids` and `positions` are device `int32` arrays of length `t`.

use std::os::raw::{c_int, c_void};

use crate::kernels::KvDtype;
use crate::{CudaResult, Stream};

/// Output mode for [`sconv_static`] and [`sconv_dynamic`].
pub mod sconv_out {
    /// Write BF16 `conv_out` to `out`.
    pub const BF16: i32 = 0;
    /// Write FP32 `conv_out` to `out`.
    pub const F32: i32 = 1;
    /// Write FP32 `residual + conv_out` to `out`.
    pub const F32_ADD_RESIDUAL: i32 = 2;
    /// Write BF16 `residual + conv_out` to `out`.
    pub const BF16_ADD_RESIDUAL: i32 = 3;
    /// Write FP32 `bf16_to_f32(residual) + conv_out` to `out`.
    pub const F32_ADD_RESIDUAL_BF16: i32 = 4;
}

/// Device descriptor for batched sconv snapshot and rollback kernels.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct SconvDesc {
    pub state_base: *mut f32,
    pub hist_base: *const c_void,
    pub slot_stride_f32: u64,
    pub snap_off_f32: u32,
    pub c: i32,
}
// the layout of `SconvDesc` in kernels/tenyak_inkling2.cu, which asserts the same
const _: () = assert!(
    std::mem::size_of::<SconvDesc>() == 32
        && std::mem::offset_of!(SconvDesc, state_base) == 0
        && std::mem::offset_of!(SconvDesc, hist_base) == 8
        && std::mem::offset_of!(SconvDesc, slot_stride_f32) == 16
        && std::mem::offset_of!(SconvDesc, snap_off_f32) == 24
        && std::mem::offset_of!(SconvDesc, c) == 28
);

extern "C" {
    fn ty_inkling_attn_res(
        b0: *const c_void,
        b1: *const c_void,
        b2: *const c_void,
        b3: *const c_void,
        partial: *const c_void,
        queries: *const f32,
        norm_weights: *const c_void,
        out: *mut c_void,
        t: c_int,
        h: c_int,
        num_blocks: c_int,
        num_q: c_int,
        partial_is_f32: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_attn_res_ref(
        b0: *const c_void,
        b1: *const c_void,
        b2: *const c_void,
        b3: *const c_void,
        partial: *const c_void,
        queries: *const f32,
        norm_weights: *const c_void,
        out: *mut c_void,
        t: c_int,
        h: c_int,
        num_blocks: c_int,
        num_q: c_int,
        partial_is_f32: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_attn_res_negctl(
        b0: *const c_void,
        b1: *const c_void,
        b2: *const c_void,
        b3: *const c_void,
        partial: *const c_void,
        queries: *const f32,
        norm_weights: *const c_void,
        out: *mut c_void,
        t: c_int,
        h: c_int,
        num_blocks: c_int,
        num_q: c_int,
        partial_is_f32: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_cross_pass_msgs(
        b_prev: *const c_void,
        partial_prev: *const c_void,
        q_mlp_queries: *const f32,
        kv_queries: *const f32,
        msg_out: *mut f32,
        t: c_int,
        h: c_int,
        l_core: c_int,
        partial_is_f32: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_cross_pass_msgs_layer(
        b_prev: *const c_void,
        partial_prev: *const c_void,
        q_mlp_queries: *const f32,
        kv_queries: *const f32,
        msg_out: *mut f32,
        t: c_int,
        h: c_int,
        layer_idx: c_int,
        partial_is_f32: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_cross_pass_msgs_layer_ref(
        b_prev: *const c_void,
        partial_prev: *const c_void,
        q_mlp_queries: *const f32,
        kv_queries: *const f32,
        msg_out: *mut f32,
        t: c_int,
        h: c_int,
        layer_idx: c_int,
        partial_is_f32: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_cross_pass_msgs_layer_negctl(
        b_prev: *const c_void,
        partial_prev: *const c_void,
        q_mlp_queries: *const f32,
        kv_queries: *const f32,
        msg_out: *mut f32,
        t: c_int,
        h: c_int,
        layer_idx: c_int,
        partial_is_f32: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_msg_gate_prep(
        h_ptr: *const f32,
        m_ptr: *const f32,
        out: *mut c_void,
        t: c_int,
        h: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_msg_gate_prep_ref(
        h_ptr: *const f32,
        m_ptr: *const f32,
        out: *mut c_void,
        t: c_int,
        h: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_msg_gate_prep_negctl(
        h_ptr: *const f32,
        m_ptr: *const f32,
        out: *mut c_void,
        t: c_int,
        h: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_msg_gate_apply(
        h_ptr: *const f32,
        m_ptr: *const f32,
        forget_raw: *const c_void,
        gain_raw: *const c_void,
        norm_w: *const c_void,
        out: *mut c_void,
        t: c_int,
        h: c_int,
        raw_is_f32: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_msg_gate_up_apply(
        h_ptr: *const f32,
        m_ptr: *const f32,
        msg_low: *const c_void,
        forget_w: *const c_void,
        gain_w: *const c_void,
        norm_w: *const c_void,
        out: *mut c_void,
        tmp_f32: *mut f32,
        t: c_int,
        h: c_int,
        gate_rank: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_split_qrg_sink(
        src: *const c_void,
        q: *mut c_void,
        r: *mut c_void,
        gate: *mut c_void,
        sink: *mut c_void,
        t: c_int,
        q_dim: c_int,
        r_dim: c_int,
        nq: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_split_kv(
        src: *const c_void,
        k: *mut c_void,
        v: *mut c_void,
        t: c_int,
        kv_dim: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_sconv_static(
        x: *const c_void,
        w: *const c_void,
        residual: *const c_void,
        out: *mut c_void,
        conv_state: *mut f32,
        seq_ids: *const c_int,
        positions: *const c_int,
        t: c_int,
        c: c_int,
        out_mode: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_sconv_dynamic(
        x: *const c_void,
        static_w: *const c_void,
        dyn_w: *const c_void,
        residual: *const c_void,
        out: *mut c_void,
        conv_state: *mut f32,
        seq_ids: *const c_int,
        positions: *const c_int,
        t: c_int,
        c: c_int,
        nkv: c_int,
        out_mode: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_qkvr_prep(
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        r: *mut c_void,
        q_scale: *const c_void,
        rel_scale: *const c_void,
        kv_k: *mut c_void,
        kv_v: *mut c_void,
        seq_ids: *const c_int,
        positions: *const c_int,
        t: c_int,
        nq: c_int,
        nkv: c_int,
        hd: c_int,
        d_rel: c_int,
        ring_cap: c_int,
        kv_fmt: c_int,
        kv_slot_bytes: i64,
        qk_clip_thresh: f32,
        rel_clip_thresh: f32,
        is_global: c_int,
        log_n_floor: f32,
        log_alpha: f32,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_swa_ring_commit(
        ws_k: *const c_void,
        ws_v: *const c_void,
        kv_k: *mut c_void,
        kv_v: *mut c_void,
        seq_ids: *const c_int,
        positions: *const c_int,
        t: c_int,
        nkv: c_int,
        hd: c_int,
        ring_cap: c_int,
        window: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_attn_decode_workspace_bytes(
        max_t: c_int,
        nq: c_int,
        hd: c_int,
        max_splits: c_int,
    ) -> usize;

    fn ty_inkling_attn_decode(
        q: *const c_void,
        kv_k: *const c_void,
        kv_v: *const c_void,
        rel_logits: *const c_void,
        sink: *const c_void,
        gate_attn: *const c_void,
        out: *mut c_void,
        seq_ids: *const c_int,
        positions: *const c_int,
        workspace: *mut c_void,
        workspace_bytes: usize,
        t: c_int,
        nq: c_int,
        nkv: c_int,
        hd: c_int,
        rel_extent: c_int,
        window: c_int,
        ring_cap: c_int,
        kv_fmt: c_int,
        kv_slot_bytes: i64,
        rel_is_f32: c_int,
        max_splits: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_attn_prefill(
        q: *const c_void,
        r: *const c_void,
        rel_proj: *const c_void,
        sink: *const c_void,
        gate_attn: *const c_void,
        kv_k: *const c_void,
        kv_v: *const c_void,
        ws_k: *const c_void,
        ws_v: *const c_void,
        out: *mut c_void,
        seq_ids: *const c_int,
        positions: *const c_int,
        t: c_int,
        nq: c_int,
        nkv: c_int,
        hd: c_int,
        d_rel: c_int,
        rel_extent: c_int,
        window: c_int,
        ring_cap: c_int,
        kv_fmt: c_int,
        kv_slot_bytes: i64,
        rel_transposed: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_router_topk(
        logits: *const f32,
        bias: *const f32,
        weights: *mut f32,
        indices: *mut c_int,
        t: c_int,
        e: c_int,
        top_k: c_int,
        route_scale: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_moe_combine(
        expert_out: *const c_void,
        router_w: *const f32,
        out: *mut c_void,
        t: c_int,
        top_k: c_int,
        h: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_lm_head_f32_softcap(
        x: *const c_void,
        w: *const c_void,
        out: *mut f32,
        t: c_int,
        v_unpad: c_int,
        h: c_int,
        cap: f32,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_softcap_f32(x: *mut f32, n: usize, cap: f32, stream: *mut c_void) -> c_int;

    fn ty_inkling_rel_logits(
        r: *const c_void,
        proj: *const c_void,
        out: *mut f32,
        t: c_int,
        nq: c_int,
        d_rel: c_int,
        rel_extent: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_rel_logits_pos(
        r: *const c_void,
        proj: *const c_void,
        positions: *const c_int,
        out: *mut f32,
        t: c_int,
        nq: c_int,
        d_rel: c_int,
        rel_extent: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_bf16_to_f32(
        src: *const c_void,
        dst: *mut f32,
        n: usize,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_add_bf16_to_f32(
        src: *const c_void,
        dst: *mut f32,
        n: usize,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_sconv_snapshot_batched(
        descs: *const c_void,
        n_convs: c_int,
        slot: c_int,
        snap_out: *mut c_void,
        max_c: c_int,
        state_len: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_inkling_sconv_rollback_batched(
        descs: *const c_void,
        n_convs: c_int,
        slot: c_int,
        pre_base: *const c_void,
        max_c: c_int,
        row_off: c_int,
        committed: c_int,
        state_len: c_int,
        stream: *mut c_void,
    ) -> c_int;
}

fn check(rc: c_int) -> CudaResult<()> {
    if rc != 0 {
        return Err(rc);
    }
    Ok(())
}

/// Which kernel the loop-state wrappers ([`attn_res`], [`cross_pass_msgs_layer`], [`msg_gate_prep`])
/// launch.  `Batched` is the engine's (Fix A of #66: one shared-memory round per pass instead of up
/// to 23 serial block reductions, bit-identical to `Reference`); `Reference` is the original
/// serial kernel (`TENYAK_INKLING_ATTN_RES=ref`, read once); `NegCtl` is `inkattncheck`'s
/// negative control (one reduction tree changed; an error for shapes it does not cover).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LoopKernel {
    Batched,
    Reference,
    NegCtl,
}

/// `TENYAK_INKLING_ATTN_RES=ref` selects the reference kernels, for A/B runs and checks.
pub fn loop_kernel_from_env() -> LoopKernel {
    static MODE: std::sync::OnceLock<LoopKernel> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("TENYAK_INKLING_ATTN_RES").as_deref() {
        Ok("ref") => LoopKernel::Reference,
        _ => LoopKernel::Batched,
    })
}

/// Block attention residual over `blocks[..num_blocks]` (BF16 `[T, H]`) plus `partial`
/// (BF16 or FP32 `[T, H]` depending on `partial_is_f32`).
///
/// If `norm_weights` (`[num_q, H]` BF16) is non-null, fuses `Inkling2LoopRMSNorm(eps)`
/// and writes BF16 `[num_q, T, H]` to `out`; otherwise writes FP32 `[num_q, T, H]`.
#[allow(clippy::too_many_arguments)]
pub fn attn_res(
    s: &Stream,
    blocks: &[*const c_void],
    partial: *const c_void,
    queries: *const f32,
    norm_weights: *const c_void,
    out: *mut c_void,
    t: usize,
    h: usize,
    num_q: usize,
    partial_is_f32: bool,
    eps: f32,
) -> CudaResult<()> {
    attn_res_with(
        loop_kernel_from_env(),
        s,
        blocks,
        partial,
        queries,
        norm_weights,
        out,
        t,
        h,
        num_q,
        partial_is_f32,
        eps,
    )
}

/// [`attn_res`] with an explicit kernel choice.
#[allow(clippy::too_many_arguments)]
pub fn attn_res_with(
    kernel: LoopKernel,
    s: &Stream,
    blocks: &[*const c_void],
    partial: *const c_void,
    queries: *const f32,
    norm_weights: *const c_void,
    out: *mut c_void,
    t: usize,
    h: usize,
    num_q: usize,
    partial_is_f32: bool,
    eps: f32,
) -> CudaResult<()> {
    let f = match kernel {
        LoopKernel::Batched => ty_inkling_attn_res,
        LoopKernel::Reference => ty_inkling_attn_res_ref,
        LoopKernel::NegCtl => ty_inkling_attn_res_negctl,
    };
    assert!(blocks.len() <= 4, "attn_res supports up to 4 block states");
    let b0 = blocks.first().copied().unwrap_or(std::ptr::null());
    let b1 = blocks.get(1).copied().unwrap_or(std::ptr::null());
    let b2 = blocks.get(2).copied().unwrap_or(std::ptr::null());
    let b3 = blocks.get(3).copied().unwrap_or(std::ptr::null());
    check(unsafe {
        f(
            b0,
            b1,
            b2,
            b3,
            partial,
            queries,
            norm_weights,
            out,
            t as c_int,
            h as c_int,
            blocks.len() as c_int,
            num_q as c_int,
            partial_is_f32 as c_int,
            eps,
            s.as_ptr(),
        )
    })
}

/// Compute all `[L_core, 4, T, H]` FP32 cross-pass message vectors `(q, k, v, mlp)`
/// in a single launch from `b_prev` (nullable BF16 `[T, H]`) and `partial_prev` (`[T, H]`).
#[allow(clippy::too_many_arguments)]
pub fn cross_pass_msgs(
    s: &Stream,
    b_prev: *const c_void,
    partial_prev: *const c_void,
    q_mlp_queries: *const f32,
    kv_queries: *const f32,
    msg_out: *mut f32,
    t: usize,
    h: usize,
    l_core: usize,
    partial_is_f32: bool,
    eps: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_inkling_cross_pass_msgs(
            b_prev,
            partial_prev,
            q_mlp_queries,
            kv_queries,
            msg_out,
            t as c_int,
            h as c_int,
            l_core as c_int,
            partial_is_f32 as c_int,
            eps,
            s.as_ptr(),
        )
    })
}

/// Compute `[4, T, H]` FP32 cross-pass message vectors `(q, k, v, mlp)` for a single
/// loop layer `layer_idx` from `b_prev` (nullable BF16 `[T, H]`) and `partial_prev` (`[T, H]`).
#[allow(clippy::too_many_arguments)]
pub fn cross_pass_msgs_layer(
    s: &Stream,
    b_prev: *const c_void,
    partial_prev: *const c_void,
    q_mlp_queries: *const f32,
    kv_queries: *const f32,
    msg_out: *mut f32,
    t: usize,
    h: usize,
    layer_idx: usize,
    partial_is_f32: bool,
    eps: f32,
) -> CudaResult<()> {
    cross_pass_msgs_layer_with(
        loop_kernel_from_env(),
        s,
        b_prev,
        partial_prev,
        q_mlp_queries,
        kv_queries,
        msg_out,
        t,
        h,
        layer_idx,
        partial_is_f32,
        eps,
    )
}

/// [`cross_pass_msgs_layer`] with an explicit kernel choice.
#[allow(clippy::too_many_arguments)]
pub fn cross_pass_msgs_layer_with(
    kernel: LoopKernel,
    s: &Stream,
    b_prev: *const c_void,
    partial_prev: *const c_void,
    q_mlp_queries: *const f32,
    kv_queries: *const f32,
    msg_out: *mut f32,
    t: usize,
    h: usize,
    layer_idx: usize,
    partial_is_f32: bool,
    eps: f32,
) -> CudaResult<()> {
    let f = match kernel {
        LoopKernel::Batched => ty_inkling_cross_pass_msgs_layer,
        LoopKernel::Reference => ty_inkling_cross_pass_msgs_layer_ref,
        LoopKernel::NegCtl => ty_inkling_cross_pass_msgs_layer_negctl,
    };
    check(unsafe {
        f(
            b_prev,
            partial_prev,
            q_mlp_queries,
            kv_queries,
            msg_out,
            t as c_int,
            h as c_int,
            layer_idx as c_int,
            partial_is_f32 as c_int,
            eps,
            s.as_ptr(),
        )
    })
}

/// Concatenate `[RMSNorm_unw(h) || RMSNorm_unw(m)]` into BF16 `[T, 2*H]`.
pub fn msg_gate_prep(
    s: &Stream,
    h_ptr: *const f32,
    m_ptr: *const f32,
    out: *mut c_void,
    t: usize,
    h: usize,
    eps: f32,
) -> CudaResult<()> {
    msg_gate_prep_with(
        loop_kernel_from_env(),
        s,
        h_ptr,
        m_ptr,
        out,
        t,
        h,
        eps,
    )
}

/// [`msg_gate_prep`] with an explicit kernel choice.
#[allow(clippy::too_many_arguments)]
pub fn msg_gate_prep_with(
    kernel: LoopKernel,
    s: &Stream,
    h_ptr: *const f32,
    m_ptr: *const f32,
    out: *mut c_void,
    t: usize,
    h: usize,
    eps: f32,
) -> CudaResult<()> {
    let f = match kernel {
        LoopKernel::Batched => ty_inkling_msg_gate_prep,
        LoopKernel::Reference => ty_inkling_msg_gate_prep_ref,
        LoopKernel::NegCtl => ty_inkling_msg_gate_prep_negctl,
    };
    check(unsafe {
        f(h_ptr, m_ptr, out, t as c_int, h as c_int, eps, s.as_ptr())
    })
}

/// Apply cross-pass message gates `(1 - tanh(forget_raw)) * h + tanh(gain_raw) * m`
/// with optional fused `Inkling2LoopRMSNorm(norm_w, eps)` -> BF16 `[T, H]`.
#[allow(clippy::too_many_arguments)]
pub fn msg_gate_apply(
    s: &Stream,
    h_ptr: *const f32,
    m_ptr: *const f32,
    forget_raw: *const c_void,
    gain_raw: *const c_void,
    norm_w: *const c_void,
    out: *mut c_void,
    t: usize,
    h: usize,
    raw_is_f32: bool,
    eps: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_inkling_msg_gate_apply(
            h_ptr,
            m_ptr,
            forget_raw,
            gain_raw,
            norm_w,
            out,
            t as c_int,
            h as c_int,
            raw_is_f32 as c_int,
            eps,
            s.as_ptr(),
        )
    })
}

/// Fused cross-pass message gate up-projections (`forget_w`, `gain_w` on `msg_low`) +
/// `(1 - tanh(forget)) * h + tanh(gain) * m` + optional `Inkling2LoopRMSNorm(norm_w, eps)`.
///
/// For `t <= 16`, uses a 2-stage row-invariant tile split across SMs via `tmp_f32`
/// (sized for at least `t * (h + 64)` floats); for `t > 16`, runs in 1 launch.
#[allow(clippy::too_many_arguments)]
pub fn msg_gate_up_apply(
    s: &Stream,
    h_ptr: *const f32,
    m_ptr: *const f32,
    msg_low: *const c_void,
    forget_w: *const c_void,
    gain_w: *const c_void,
    norm_w: *const c_void,
    out: *mut c_void,
    tmp_f32: *mut f32,
    t: usize,
    h: usize,
    gate_rank: usize,
    eps: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_inkling_msg_gate_up_apply(
            h_ptr,
            m_ptr,
            msg_low,
            forget_w,
            gain_w,
            norm_w,
            out,
            tmp_f32,
            t as c_int,
            h as c_int,
            gate_rank as c_int,
            eps,
            s.as_ptr(),
        )
    })
}

/// Unpack `[T, 2*q_dim + r_dim + nq]` BF16 into `q`, `r`, `gate`, and `sink`.
#[allow(clippy::too_many_arguments)]
pub fn split_qrg_sink(
    s: &Stream,
    src: *const c_void,
    q: *mut c_void,
    r: *mut c_void,
    gate: *mut c_void,
    sink: *mut c_void,
    t: usize,
    q_dim: usize,
    r_dim: usize,
    nq: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_inkling_split_qrg_sink(
            src,
            q,
            r,
            gate,
            sink,
            t as c_int,
            q_dim as c_int,
            r_dim as c_int,
            nq as c_int,
            s.as_ptr(),
        )
    })
}

/// Unpack `[T, 2*kv_dim]` BF16 into `k` and `v`.
pub fn split_kv(
    s: &Stream,
    src: *const c_void,
    k: *mut c_void,
    v: *mut c_void,
    t: usize,
    kv_dim: usize,
) -> CudaResult<()> {
    check(unsafe { ty_inkling_split_kv(src, k, v, t as c_int, kv_dim as c_int, s.as_ptr()) })
}

/// Static causal short convolution (`k = 4`): `w` is BF16 `[C, 4]` with `w[c, 3]` at `lag=0`.
#[allow(clippy::too_many_arguments)]
pub fn sconv_static(
    s: &Stream,
    x: *const c_void,
    w: *const c_void,
    residual: *const c_void,
    out: *mut c_void,
    conv_state: *mut f32,
    seq_ids: *const i32,
    positions: *const i32,
    t: usize,
    c: usize,
    out_mode: i32,
) -> CudaResult<()> {
    check(unsafe {
        ty_inkling_sconv_static(
            x,
            w,
            residual,
            out,
            conv_state,
            seq_ids as *const c_int,
            positions as *const c_int,
            t as c_int,
            c as c_int,
            out_mode as c_int,
            s.as_ptr(),
        )
    })
}

/// Dynamic causal short convolution (`k = 4`): `static_w` is BF16 `[4, C]`, `dyn_w` is BF16 `[T, nkv, 4]`.
#[allow(clippy::too_many_arguments)]
pub fn sconv_dynamic(
    s: &Stream,
    x: *const c_void,
    static_w: *const c_void,
    dyn_w: *const c_void,
    residual: *const c_void,
    out: *mut c_void,
    conv_state: *mut f32,
    seq_ids: *const i32,
    positions: *const i32,
    t: usize,
    c: usize,
    nkv: usize,
    out_mode: i32,
) -> CudaResult<()> {
    check(unsafe {
        ty_inkling_sconv_dynamic(
            x,
            static_w,
            dyn_w,
            residual,
            out,
            conv_state,
            seq_ids as *const c_int,
            positions as *const c_int,
            t as c_int,
            c as c_int,
            nkv as c_int,
            out_mode as c_int,
            s.as_ptr(),
        )
    })
}

/// Fused Q/K/V/R post-norm, L2-clip, log-scale, and KV cache scatter.
///
/// `kv_dtype` / `kv_slot_bytes` describe the global cache (`ring_cap == 0`): its format and
/// the byte stride between slots (an SWA ring, `ring_cap > 0`, is bf16 and ignores the
/// stride; pass `Bf16, 0`).  With `Fp8` the K/V rows are written quantised
/// (`kvq_row_bytes`, issue #62).  An unsupported combination (fp8 on a ring, with null
/// caches, with `hd % 32 != 0` or a stride / pointer that is not 4-byte aligned; bf16 with
/// an odd stride) is refused: `Err(-1)`.
#[allow(clippy::too_many_arguments)]
pub fn qkvr_prep(
    s: &Stream,
    q: *mut c_void,
    k: *mut c_void,
    v: *mut c_void,
    r: *mut c_void,
    q_scale: *const c_void,
    rel_scale: *const c_void,
    kv_k: *mut c_void,
    kv_v: *mut c_void,
    seq_ids: *const i32,
    positions: *const i32,
    t: usize,
    nq: usize,
    nkv: usize,
    hd: usize,
    d_rel: usize,
    ring_cap: usize,
    kv_dtype: KvDtype,
    kv_slot_bytes: i64,
    qk_clip_thresh: f32,
    rel_clip_thresh: f32,
    is_global: bool,
    log_n_floor: f32,
    log_alpha: f32,
    eps: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_inkling_qkvr_prep(
            q,
            k,
            v,
            r,
            q_scale,
            rel_scale,
            kv_k,
            kv_v,
            seq_ids as *const c_int,
            positions as *const c_int,
            t as c_int,
            nq as c_int,
            nkv as c_int,
            hd as c_int,
            d_rel as c_int,
            ring_cap as c_int,
            kv_dtype.code(),
            kv_slot_bytes,
            qk_clip_thresh,
            rel_clip_thresh,
            is_global as c_int,
            log_n_floor,
            log_alpha,
            eps,
            s.as_ptr(),
        )
    })
}

/// Copy the last `min(seq_tokens, window)` rows per sequence from workspace `ws_k`/`ws_v`
/// into the SWA ring buffer `kv_k`/`kv_v` at `(pos % ring_cap)`.
#[allow(clippy::too_many_arguments)]
pub fn swa_ring_commit(
    s: &Stream,
    ws_k: *const c_void,
    ws_v: *const c_void,
    kv_k: *mut c_void,
    kv_v: *mut c_void,
    seq_ids: *const i32,
    positions: *const i32,
    t: usize,
    nkv: usize,
    hd: usize,
    ring_cap: usize,
    window: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_inkling_swa_ring_commit(
            ws_k,
            ws_v,
            kv_k,
            kv_v,
            seq_ids as *const c_int,
            positions as *const c_int,
            t as c_int,
            nkv as c_int,
            hd as c_int,
            ring_cap as c_int,
            window as c_int,
            s.as_ptr(),
        )
    })
}

/// Workspace bytes required by [`attn_decode`] for split-K (`max_splits > 1`).
pub fn attn_decode_workspace_bytes(max_t: usize, nq: usize, hd: usize, max_splits: usize) -> usize {
    unsafe {
        ty_inkling_attn_decode_workspace_bytes(
            max_t as c_int,
            nq as c_int,
            hd as c_int,
            max_splits as c_int,
        )
    }
}

/// Decode / small-batch attention (`T <= 16` row-invariant) with `rel_logits`, per-token
/// sinks, and folded sigmoid output gate.
#[allow(clippy::too_many_arguments)]
pub fn attn_decode(
    s: &Stream,
    q: *const c_void,
    kv_k: *const c_void,
    kv_v: *const c_void,
    rel_logits: *const c_void,
    sink: *const c_void,
    gate_attn: *const c_void,
    out: *mut c_void,
    seq_ids: *const i32,
    positions: *const i32,
    workspace: *mut c_void,
    workspace_bytes: usize,
    t: usize,
    nq: usize,
    nkv: usize,
    hd: usize,
    rel_extent: usize,
    window: usize,
    ring_cap: usize,
    kv_dtype: KvDtype,
    kv_slot_bytes: i64,
    rel_is_f32: bool,
    max_splits: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_inkling_attn_decode(
            q,
            kv_k,
            kv_v,
            rel_logits,
            sink,
            gate_attn,
            out,
            seq_ids as *const c_int,
            positions as *const c_int,
            workspace,
            workspace_bytes,
            t as c_int,
            nq as c_int,
            nkv as c_int,
            hd as c_int,
            rel_extent as c_int,
            window as c_int,
            ring_cap as c_int,
            kv_dtype.code(),
            kv_slot_bytes,
            rel_is_f32 as c_int,
            max_splits as c_int,
            s.as_ptr(),
        )
    })
}

/// Tiled FlashAttention prefill with on-the-fly `d_rel` bias, two-source SWA (`ring_cap > 0`)
/// or global linear KV (`ring_cap == 0`), per-token sinks, and folded sigmoid output gate.
#[allow(clippy::too_many_arguments)]
pub fn attn_prefill(
    s: &Stream,
    q: *const c_void,
    r: *const c_void,
    rel_proj: *const c_void,
    sink: *const c_void,
    gate_attn: *const c_void,
    kv_k: *const c_void,
    kv_v: *const c_void,
    ws_k: *const c_void,
    ws_v: *const c_void,
    out: *mut c_void,
    seq_ids: *const i32,
    positions: *const i32,
    t: usize,
    nq: usize,
    nkv: usize,
    hd: usize,
    d_rel: usize,
    rel_extent: usize,
    window: usize,
    ring_cap: usize,
    kv_dtype: KvDtype,
    kv_slot_bytes: i64,
    rel_transposed: bool,
) -> CudaResult<()> {
    check(unsafe {
        ty_inkling_attn_prefill(
            q,
            r,
            rel_proj,
            sink,
            gate_attn,
            kv_k,
            kv_v,
            ws_k,
            ws_v,
            out,
            seq_ids as *const c_int,
            positions as *const c_int,
            t as c_int,
            nq as c_int,
            nkv as c_int,
            hd as c_int,
            d_rel as c_int,
            rel_extent as c_int,
            window as c_int,
            ring_cap as c_int,
            kv_dtype.code(),
            kv_slot_bytes,
            rel_transposed as c_int,
            s.as_ptr(),
        )
    })
}

/// Inkling2 sigmoid-plus-bias top-k MoE router (`logits` FP32 `[T, E]` -> FP32 `weights`, `int32` `indices`).
#[allow(clippy::too_many_arguments)]
pub fn router_topk(
    s: &Stream,
    logits: *const f32,
    bias: *const f32,
    weights: *mut f32,
    indices: *mut i32,
    t: usize,
    e: usize,
    top_k: usize,
    route_scale: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_inkling_router_topk(
            logits,
            bias,
            weights,
            indices as *mut c_int,
            t as c_int,
            e as c_int,
            top_k as c_int,
            route_scale,
            s.as_ptr(),
        )
    })
}

/// Accumulate `[T, top_k, H]` BF16 expert outputs weighted by FP32 `router_w` -> BF16 `[T, H]`.
pub fn moe_combine(
    s: &Stream,
    expert_out: *const c_void,
    router_w: *const f32,
    out: *mut c_void,
    t: usize,
    top_k: usize,
    h: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_inkling_moe_combine(
            expert_out,
            router_w,
            out,
            t as c_int,
            top_k as c_int,
            h as c_int,
            s.as_ptr(),
        )
    })
}

/// BF16xBF16->FP32 LM-head `[T, H] @ [V_unpad, H]^T` with fused `cap * tanh(acc / cap)`.
#[allow(clippy::too_many_arguments)]
pub fn lm_head_f32_softcap(
    s: &Stream,
    x: *const c_void,
    w: *const c_void,
    out: *mut f32,
    t: usize,
    v_unpad: usize,
    h: usize,
    cap: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_inkling_lm_head_f32_softcap(
            x,
            w,
            out,
            t as c_int,
            v_unpad as c_int,
            h as c_int,
            cap,
            s.as_ptr(),
        )
    })
}

/// In-place `x[i] = cap * tanh(x[i] / cap)` on an FP32 buffer of `n` elements.
pub fn softcap_f32(s: &Stream, x: *mut f32, n: usize, cap: f32) -> CudaResult<()> {
    check(unsafe { ty_inkling_softcap_f32(x, n, cap, s.as_ptr()) })
}

/// Compute `out[t, h, d] = sum_{j=0..d_rel-1} to_f(r[t, h, j]) * to_f(proj[j, d])`
/// into FP32 `[T, nq, rel_extent]` where `proj` is `[d_rel, rel_extent]` BF16.
#[allow(clippy::too_many_arguments)]
pub fn rel_logits(
    s: &Stream,
    r: *const c_void,
    proj: *const c_void,
    out: *mut f32,
    t: usize,
    nq: usize,
    d_rel: usize,
    rel_extent: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_inkling_rel_logits(
            r,
            proj,
            out,
            t as c_int,
            nq as c_int,
            d_rel as c_int,
            rel_extent as c_int,
            s.as_ptr(),
        )
    })
}

/// Compute `out[t, h, d] = sum_{j=0..d_rel-1} to_f(r[t, h, j]) * to_f(proj[j, d])`
/// for `d <= min(positions[t], rel_extent - 1)` into FP32 `[T, nq, rel_extent]`.
#[allow(clippy::too_many_arguments)]
pub fn rel_logits_pos(
    s: &Stream,
    r: *const c_void,
    proj: *const c_void,
    positions: *const i32,
    out: *mut f32,
    t: usize,
    nq: usize,
    d_rel: usize,
    rel_extent: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_inkling_rel_logits_pos(
            r,
            proj,
            positions as *const c_int,
            out,
            t as c_int,
            nq as c_int,
            d_rel as c_int,
            rel_extent as c_int,
            s.as_ptr(),
        )
    })
}

/// Convert `n` BF16 elements in `src` to FP32 in `dst`.
pub fn bf16_to_f32_dev(s: &Stream, src: *const c_void, dst: *mut f32, n: usize) -> CudaResult<()> {
    check(unsafe { ty_inkling_bf16_to_f32(src, dst, n, s.as_ptr()) })
}

/// Accumulate `dst[i] += to_f(src[i])` across `n` elements.
pub fn add_bf16_to_f32(s: &Stream, src: *const c_void, dst: *mut f32, n: usize) -> CudaResult<()> {
    check(unsafe { ty_inkling_add_bf16_to_f32(src, dst, n, s.as_ptr()) })
}

/// Batched snapshot of all `n_convs` short-conv states for `slot` in 1 kernel launch.
///
/// # Safety
/// `descs` must point to `n_convs` valid device [`SconvDesc`] entries and `snap_out`
/// must hold the full snapshot segment.
pub unsafe fn sconv_snapshot_batched(
    s: &Stream,
    descs: *const SconvDesc,
    n_convs: usize,
    slot: usize,
    snap_out: *mut c_void,
    max_c: usize,
    state_len: usize,
) -> CudaResult<()> {
    check(ty_inkling_sconv_snapshot_batched(
        descs as *const c_void,
        n_convs as c_int,
        slot as c_int,
        snap_out,
        max_c as c_int,
        state_len as c_int,
        s.as_ptr(),
    ))
}

/// Batched speculative rollback of all `n_convs` short-conv states for `slot` in 1 kernel launch.
///
/// # Safety
/// `descs` must point to `n_convs` valid device [`SconvDesc`] entries and `pre_base`
/// must hold the full snapshot segment.
#[allow(clippy::too_many_arguments)]
pub unsafe fn sconv_rollback_batched(
    s: &Stream,
    descs: *const SconvDesc,
    n_convs: usize,
    slot: usize,
    pre_base: *const c_void,
    max_c: usize,
    row_off: usize,
    committed: usize,
    state_len: usize,
) -> CudaResult<()> {
    check(ty_inkling_sconv_rollback_batched(
        descs as *const c_void,
        n_convs as c_int,
        slot as c_int,
        pre_base,
        max_c as c_int,
        row_off as c_int,
        committed as c_int,
        state_len as c_int,
        s.as_ptr(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{bf16_to_f32, f32_to_bf16, DeviceBuf};

    /// `sconv_rollback_batched` for every `committed` in `0..=4` (the pre-state rows that
    /// survive, then the `hist` rows that follow) over two convs of different widths: the
    /// narrower one hits the `c >= d.c` early return, and the other slot stays untouched.
    #[test]
    fn gpu_sconv_rollback_edge_cases() {
        let stream = Stream::new().expect("stream");
        let state_len = 3usize;
        let row_off = 2usize;
        let t_verify = 7usize;
        let slot = 1usize;
        let n_slots = 2usize;
        let sentinel = -7.0f32;
        let max_c = 16usize;

        // conv 0: c = 16, conv 1: c = 8 (< max_c); each with its own pre-state and history
        struct Conv {
            c: usize,
            pre: Vec<f32>,
            hist: Vec<f32>,
            snap_off: usize,
            hist_buf: DeviceBuf,
            state_buf: DeviceBuf,
        }
        let mut convs: Vec<Conv> = Vec::new();
        let mut snap_off = 0usize;
        for (c, pre0, pre_step, h0, h_step) in
            [(16usize, 100.0f32, 0.25f32, -3.0f32, 0.5f32), (8, 200.0, 0.5, 1.0, 0.25)]
        {
            let pre: Vec<f32> = (0..state_len * c).map(|i| pre0 + i as f32 * pre_step).collect();
            let hist: Vec<f32> = (0..t_verify * c)
                .map(|i| bf16_to_f32(f32_to_bf16(h0 + (i as f32) * h_step)))
                .collect();
            let hist_bf16: Vec<u16> = hist.iter().map(|&v| f32_to_bf16(v)).collect();
            let hist_buf = DeviceBuf::new(hist_bf16.len() * 2).expect("hist");
            hist_buf.copy_from_host(&hist_bf16).expect("hist h2d");
            let state_buf = DeviceBuf::new(n_slots * state_len * c * 4).expect("state");
            convs.push(Conv { c, pre, hist, snap_off, hist_buf, state_buf });
            snap_off += state_len * c;
        }
        let pre_all: Vec<f32> = convs.iter().flat_map(|v| v.pre.iter().copied()).collect();
        let pre_buf = DeviceBuf::new(pre_all.len() * 4).expect("pre");
        pre_buf.copy_from_host(&pre_all).expect("pre h2d");
        let descs: Vec<SconvDesc> = convs
            .iter()
            .map(|v| SconvDesc {
                state_base: v.state_buf.as_ptr() as *mut f32,
                hist_base: v.hist_buf.as_ptr() as *const c_void,
                slot_stride_f32: (state_len * v.c) as u64,
                snap_off_f32: v.snap_off as u32,
                c: v.c as i32,
            })
            .collect();
        let desc_buf = DeviceBuf::new(descs.len() * std::mem::size_of::<SconvDesc>()).expect("descs");
        desc_buf.copy_from_host(&descs).expect("descs h2d");

        for committed in [0usize, 1, 2, 3, 4] {
            // each iteration starts from a state buffer that nothing has written
            for v in &convs {
                v.state_buf
                    .copy_from_host(&vec![sentinel; n_slots * state_len * v.c])
                    .expect("state reset");
            }
            unsafe {
                sconv_rollback_batched(
                    &stream,
                    desc_buf.as_ptr() as *const SconvDesc,
                    convs.len(),
                    slot,
                    pre_buf.as_ptr() as *const c_void,
                    max_c,
                    row_off,
                    committed,
                    state_len,
                )
            }
            .expect("sconv_rollback_batched");
            stream.sync().expect("sync");

            for (ci, v) in convs.iter().enumerate() {
                let c = v.c;
                let mut got = vec![0.0f32; n_slots * state_len * c];
                v.state_buf.copy_to_host(&mut got).expect("state d2h");
                let (other, mine) = got.split_at(state_len * c);
                assert!(
                    other.iter().all(|&x| x == sentinel),
                    "conv {ci} committed={committed}: slot 0 was written"
                );
                for j in 0..state_len {
                    for col in 0..c {
                        let idx = committed + j;
                        let want = if idx < state_len {
                            v.pre[idx * c + col]
                        } else {
                            v.hist[(row_off + idx - state_len) * c + col]
                        };
                        assert_eq!(
                            mine[j * c + col],
                            want,
                            "mismatch at conv={ci} committed={committed} j={j} col={col}"
                        );
                    }
                }
            }
        }
    }

    /// Deterministic value in [-1, 1], already a bf16.
    fn hval(seed: u64, a: usize, b: usize, c: usize, d: usize) -> f32 {
        let mut x = seed ^ ((a as u64) << 48) ^ ((b as u64) << 24) ^ ((c as u64) << 12) ^ d as u64;
        x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 29;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 32;
        bf16_to_f32(f32_to_bf16(((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0))
    }

    /// `ty_inkling_attn_decode` (grouped split-K path for hd 128, per-head
    /// path otherwise) against an f64 CPU reference: short and long rows,
    /// split tails, ring wrap-around, rel logits / sink / gate on and off,
    /// n_rep 1..5; and every row of a batch equal bitwise to the row alone.
    #[test]
    fn gpu_attn_decode_vs_reference() {
        let stream = Stream::new().expect("stream");
        struct Case {
            hd: usize,
            rel_extent: usize,
            rel_f32: bool,
            nrep: usize,
            window: usize,
            ring_cap: usize,
            rel: bool,
            sink: bool,
            gate: bool,
            positions: Vec<usize>,
        }
        let long = vec![0, 1, 2, 3, 6, 14, 127, 128, 129, 512, 1023, 1024, 5000, 16_383, 20_000];
        let c = |hd, rel_extent, rel_f32, nrep, window, ring_cap, rel, sink, gate, positions: Vec<usize>| Case {
            hd,
            rel_extent,
            rel_f32,
            nrep,
            window,
            ring_cap,
            rel,
            sink,
            gate,
            positions,
        };
        let cases = [
            c(128, 64, true, 3, 0, 0, true, true, true, long.clone()),
            c(128, 64, true, 3, 0, 0, false, false, false, long.clone()),
            // rel logits spanning several splits (Inkling-2-Mini: 1024), bf16 rel logits
            c(128, 1024, true, 3, 0, 0, true, true, true, vec![0, 300, 1023, 1024, 1500, 7000]),
            c(128, 300, false, 3, 0, 0, true, true, true, vec![2, 299, 300, 650, 2000]),
            c(128, 64, true, 1, 0, 0, true, true, false, vec![0, 200, 3000]),
            c(128, 64, true, 2, 0, 0, true, false, true, vec![5, 777]),
            c(128, 64, true, 4, 0, 0, true, true, true, vec![1, 129, 4097]),
            // per-q-head fallbacks: n_rep 5, hd 64, a window of one split
            c(128, 64, true, 5, 0, 0, true, true, true, vec![3, 1500]),
            c(64, 64, true, 3, 0, 0, true, true, true, vec![0, 255, 256, 3000]),
            c(128, 64, true, 3, 100, 132, true, true, true, vec![0, 99, 100, 131, 132, 500]),
            c(128, 1024, true, 3, 1024, 1056, true, true, true, vec![0, 7, 1023, 1024, 1056, 1057, 3000, 9999]),
            c(128, 64, true, 3, 200, 232, true, true, true, vec![50, 199, 200, 201, 431, 700]),
        ];
        for (ci, c) in cases.iter().enumerate() {
            let (hd, rel_extent) = (c.hd, c.rel_extent);
            let nkv = 2usize;
            let nq = nkv * c.nrep;
            let t_n = c.positions.len();
            let seed = 0x5eed_0000 + ci as u64;
            // one slot per row; global rows store keys 0..=p, ring rows the last ring_cap
            let max_p = *c.positions.iter().max().unwrap();
            let per_slot = if c.ring_cap > 0 { c.ring_cap } else { max_p + 1 };
            let row = nkv * hd;
            let mut kh = vec![0u16; t_n * per_slot * row];
            let mut vh = vec![0u16; t_n * per_slot * row];
            for (t, &p_q) in c.positions.iter().enumerate() {
                let lo = if c.ring_cap > 0 { p_q.saturating_sub(c.ring_cap - 1) } else { 0 };
                for p in lo..=p_q {
                    let phys = if c.ring_cap > 0 { p % c.ring_cap } else { p };
                    for h in 0..nkv {
                        for d in 0..hd {
                            let i = (t * per_slot + phys) * row + h * hd + d;
                            kh[i] = f32_to_bf16(hval(seed, 1 + t, p, h, d));
                            vh[i] = f32_to_bf16(hval(seed, 100 + t, p, h, d));
                        }
                    }
                }
            }
            let qf: Vec<f32> = (0..t_n * nq * hd).map(|i| hval(seed, 7, i / hd, 0, i % hd)).collect();
            let relf: Vec<f32> = (0..t_n * nq * rel_extent).map(|i| hval(seed, 8, i, 0, 0) * 3.0).collect();
            let sinkf: Vec<f32> = (0..t_n * nq).map(|i| hval(seed, 9, i, 0, 0) * 4.0).collect();
            let gatef: Vec<f32> = (0..t_n * nq * hd).map(|i| hval(seed, 10, i, 0, 0) * 2.0).collect();
            let up16 = |v: &[f32]| {
                let b = DeviceBuf::new(v.len().max(1) * 2).unwrap();
                b.copy_from_host(&v.iter().map(|&x| f32_to_bf16(x)).collect::<Vec<u16>>()).unwrap();
                b
            };
            let kb = DeviceBuf::new(kh.len() * 2).unwrap();
            kb.copy_from_host(&kh).unwrap();
            let vb = DeviceBuf::new(vh.len() * 2).unwrap();
            vb.copy_from_host(&vh).unwrap();
            let qb = up16(&qf);
            let sinkb = up16(&sinkf);
            let gateb = up16(&gatef);
            let rel_elt = if c.rel_f32 { 4 } else { 2 };
            let relb = if c.rel_f32 {
                let b = DeviceBuf::new(relf.len() * 4).unwrap();
                b.copy_from_host(&relf).unwrap();
                b
            } else {
                up16(&relf)
            };
            // the reference sees the logits at the precision the kernel reads
            let relf: Vec<f32> = if c.rel_f32 { relf } else { relf.iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect() };
            let ws_bytes = attn_decode_workspace_bytes(16, nq, hd, 128);
            let wsb = DeviceBuf::new(ws_bytes.max(4)).unwrap();
            let outb = DeviceBuf::new(t_n * nq * hd * 2).unwrap();
            let idb = DeviceBuf::new(t_n * 4).unwrap();
            let posb = DeviceBuf::new(t_n * 4).unwrap();
            let kv_slot_bytes = if c.ring_cap > 0 { 0 } else { (per_slot * row * 2) as i64 };

            // run rows [t0, t0 + n) as one batch; slot = row index
            let run = |t0: usize, n: usize| -> Vec<u16> {
                let ids: Vec<i32> = (t0..t0 + n).map(|t| t as i32).collect();
                let pos: Vec<i32> = c.positions[t0..t0 + n].iter().map(|&p| p as i32).collect();
                idb.copy_from_host(&ids).unwrap();
                posb.copy_from_host(&pos).unwrap();
                // poison the workspace and the output: nothing may read a split
                // slot it did not write, and every output element must be written
                wsb.copy_from_host(&vec![f32::NAN; ws_bytes.max(4) / 4]).unwrap();
                outb.copy_from_host(&vec![0x7fc1u16; t_n * nq * hd]).unwrap();
                let off = |b: &DeviceBuf, per_row: usize| unsafe { (b.as_ptr() as *const u8).add(t0 * per_row) } as *const c_void;
                attn_decode(
                    &stream,
                    off(&qb, nq * hd * 2),
                    kb.as_ptr() as *const c_void,
                    vb.as_ptr() as *const c_void,
                    if c.rel { off(&relb, nq * rel_extent * rel_elt) } else { std::ptr::null() },
                    if c.sink { off(&sinkb, nq * 2) } else { std::ptr::null() },
                    if c.gate { off(&gateb, nq * hd * 2) } else { std::ptr::null() },
                    unsafe { (outb.as_ptr() as *mut u8).add(t0 * nq * hd * 2) } as *mut c_void,
                    idb.as_ptr() as *const i32,
                    posb.as_ptr() as *const i32,
                    wsb.as_ptr(),
                    ws_bytes,
                    n,
                    nq,
                    nkv,
                    hd,
                    if c.rel { rel_extent } else { 0 },
                    c.window,
                    c.ring_cap,
                    KvDtype::Bf16,
                    kv_slot_bytes,
                    c.rel_f32,
                    128,
                )
                .expect("attn_decode");
                stream.sync().expect("sync");
                let mut all = vec![0u16; t_n * nq * hd];
                outb.copy_to_host(&mut all).unwrap();
                all[t0 * nq * hd..(t0 + n) * nq * hd].to_vec()
            };

            let mut batched = Vec::new();
            for t0 in (0..t_n).step_by(16) {
                batched.extend(run(t0, (t_n - t0).min(16)));
            }
            for t in 0..t_n {
                let alone = run(t, 1);
                assert_eq!(&batched[t * nq * hd..(t + 1) * nq * hd], &alone[..], "case {ci} row {t}: batched != alone");
            }

            let scale = 1.0 / (hd as f64).sqrt();
            let mut worst = 0.0f64;
            for (t, &p_q) in c.positions.iter().enumerate() {
                let lo = if c.window > 0 { (p_q + 1).saturating_sub(c.window) } else { 0 };
                for h in 0..nq {
                    let kvh = h / c.nrep;
                    let qi = (t * nq + h) * hd;
                    let mut sc = Vec::with_capacity(p_q + 1 - lo);
                    for p in lo..=p_q {
                        let phys = if c.ring_cap > 0 { p % c.ring_cap } else { p };
                        let kr = (t * per_slot + phys) * row + kvh * hd;
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += qf[qi + d] as f64 * bf16_to_f32(kh[kr + d]) as f64;
                        }
                        let mut s = dot * scale;
                        let dist = p_q - p;
                        if c.rel && dist < rel_extent {
                            s += relf[(t * nq + h) * rel_extent + dist] as f64;
                        }
                        sc.push(s);
                    }
                    let sink = if c.sink { sinkf[t * nq + h] as f64 } else { f64::NEG_INFINITY };
                    let mx = sc.iter().cloned().fold(sink, f64::max);
                    let mut l = (sink - mx).exp();
                    let w: Vec<f64> = sc.iter().map(|&s| (s - mx).exp()).collect();
                    l += w.iter().sum::<f64>();
                    for d in 0..hd {
                        let mut a = 0.0f64;
                        for (j, p) in (lo..=p_q).enumerate() {
                            let phys = if c.ring_cap > 0 { p % c.ring_cap } else { p };
                            a += w[j] * bf16_to_f32(vh[(t * per_slot + phys) * row + kvh * hd + d]) as f64;
                        }
                        let g = if c.gate { 1.0 / (1.0 + (-(gatef[qi + d] as f64)).exp()) } else { 1.0 };
                        let want = a / l * g;
                        let got = bf16_to_f32(batched[qi + d]) as f64;
                        let err = (got - want).abs();
                        worst = worst.max(err);
                        assert!(
                            err <= 4e-3 + 8e-3 * want.abs(),
                            "case {ci} row {t} (p {p_q}) head {h} dim {d}: got {got} want {want}"
                        );
                    }
                }
            }
            eprintln!(
                "attn_decode case {ci} (hd {hd}, nrep {}, window {}, ring {}, rel {}): worst abs err {worst:.2e}",
                c.nrep, c.window, c.ring_cap, c.rel_extent
            );
        }
    }
}
