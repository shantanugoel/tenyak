//! Safe-ish FFI wrappers over the non-MMA Inkling-2-Mini kernels in
//! `kernels/tenyak_inkling2.cu`.
//!
//! All tensor arguments are raw device pointers in row-major layout unless noted;
//! `seq_ids` and `positions` are device `int32` arrays of length `t`.

use std::os::raw::{c_int, c_void};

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

    fn ty_inkling_msg_gate_prep(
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
        kv_stride: i64,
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
        kv_stride: i64,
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
        kv_stride: i64,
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

    fn ty_inkling_sconv_rollback(
        pre_state_f32: *const f32,
        hist_in_bf16: *const c_void,
        state_out_f32: *mut f32,
        c: c_int,
        row_off: c_int,
        committed: c_int,
        state_len: c_int,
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
    assert!(blocks.len() <= 4, "attn_res supports up to 4 block states");
    let b0 = blocks.first().copied().unwrap_or(std::ptr::null());
    let b1 = blocks.get(1).copied().unwrap_or(std::ptr::null());
    let b2 = blocks.get(2).copied().unwrap_or(std::ptr::null());
    let b3 = blocks.get(3).copied().unwrap_or(std::ptr::null());
    check(unsafe {
        ty_inkling_attn_res(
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
    check(unsafe {
        ty_inkling_cross_pass_msgs_layer(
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
    check(unsafe {
        ty_inkling_msg_gate_prep(h_ptr, m_ptr, out, t as c_int, h as c_int, eps, s.as_ptr())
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
    kv_stride: i64,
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
            kv_stride,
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
    kv_stride: i64,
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
            kv_stride,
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
    kv_stride: i64,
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
            kv_stride,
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

/// Zero-replay speculative rollback for `k = 4` short convolution state (`[state_len, C]` FP32).
#[allow(clippy::too_many_arguments)]
pub fn sconv_rollback(
    s: &Stream,
    pre_state_f32: *const f32,
    hist_in_bf16: *const c_void,
    state_out_f32: *mut f32,
    c: usize,
    row_off: usize,
    committed: usize,
    state_len: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_inkling_sconv_rollback(
            pre_state_f32,
            hist_in_bf16,
            state_out_f32,
            c as c_int,
            row_off as c_int,
            committed as c_int,
            state_len as c_int,
            s.as_ptr(),
        )
    })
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

    #[test]
    fn gpu_sconv_rollback_edge_cases() {
        let stream = Stream::new().expect("stream");
        let c = 16usize;
        let state_len = 3usize;
        let row_off = 2usize;
        let t_verify = 7usize;

        let pre_host: Vec<f32> = (0..state_len * c)
            .map(|i| 100.0 + i as f32 * 0.25)
            .collect();
        let hist_f32: Vec<f32> = (0..t_verify * c)
            .map(|i| bf16_to_f32(f32_to_bf16((i as f32) * 0.5 - 3.0)))
            .collect();
        let hist_bf16: Vec<u16> = hist_f32.iter().map(|&v| f32_to_bf16(v)).collect();

        let pre_buf = DeviceBuf::new(pre_host.len() * 4).expect("pre");
        pre_buf.copy_from_host(&pre_host).expect("pre h2d");
        let hist_buf = DeviceBuf::new(hist_bf16.len() * 2).expect("hist");
        hist_buf.copy_from_host(&hist_bf16).expect("hist h2d");
        let out_buf = DeviceBuf::new(state_len * c * 4).expect("out");

        for committed in [0usize, 1, 2, 3, 4] {
            sconv_rollback(
                &stream,
                pre_buf.as_ptr() as *const f32,
                hist_buf.as_ptr() as *const c_void,
                out_buf.as_ptr() as *mut f32,
                c,
                row_off,
                committed,
                state_len,
            )
            .expect("sconv_rollback");
            stream.sync().expect("sync");
            let mut got = vec![0.0f32; state_len * c];
            out_buf.copy_to_host(&mut got).expect("out d2h");

            for j in 0..state_len {
                for col in 0..c {
                    let idx = committed + j;
                    let want = if idx < state_len {
                        pre_host[idx * c + col]
                    } else {
                        hist_f32[(row_off + idx - state_len) * c + col]
                    };
                    assert_eq!(
                        got[j * c + col],
                        want,
                        "mismatch at committed={committed} j={j} col={col}"
                    );
                }
            }
        }
    }
}
