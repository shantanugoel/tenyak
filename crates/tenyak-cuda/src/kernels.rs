//! FFI over the GDN, QSA and MoE kernels (`kernels/tenyak_gdn.cu`,
//! `kernels/tenyak_qsa.cu`, `kernels/tenyak_moe.cu`).
//!
//! Layouts and preconditions are documented at the top of each `.cu` file; the
//! wrappers here only add the Rust signatures.

use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_void};

use crate::{CudaResult, Stream};

extern "C" {
    // ---- FP8 skinny GEMM (issue #36) -----------------------------------
    fn ty_skinny_gemm(x: *const c_void, w: *const c_void, y: *mut c_void, m: c_int, n: c_int, k: c_int, stream: *mut c_void) -> c_int;
    fn ty_skinny_gemm_fp8(
        x: *const c_void,
        w: *const c_void,
        scale: f32,
        y: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_skinny_gemm_opts(
        x: *const c_void,
        w: *const c_void,
        y: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        big_n: c_int,
        ran: *mut c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_skinny_gemm_fp8_opts(
        x: *const c_void,
        w: *const c_void,
        scale: f32,
        y: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        big_n: c_int,
        ran: *mut c_int,
        stream: *mut c_void,
    ) -> c_int;
    // ---- row-count knobs (#85), kernels/tenyak_skinny.cu ---------------
    fn ty_row_knob_parse(s: *const c_char, dflt: c_int) -> c_int;
    fn ty_skinny_max_m() -> c_int;

    // ---- GDN -----------------------------------------------------------
    fn ty_gdn_chunk_workspace_bytes_ex(t: c_int, hv: c_int, chunk_size: c_int) -> usize;
    fn ty_gdn_chunk(
        q_raw: *const c_void,
        k_raw: *const c_void,
        v_raw: *const c_void,
        a: *const c_void,
        b: *const c_void,
        a_log: *const f32,
        dt_bias: *const f32,
        slot: *const c_int,
        state: *mut f32,
        out: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        t: c_int,
        hk: c_int,
        hv: c_int,
        dk: c_int,
        dv: c_int,
        chunk_size: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_gdn_chunk_opts(
        q_raw: *const c_void,
        k_raw: *const c_void,
        v_raw: *const c_void,
        a: *const c_void,
        b: *const c_void,
        a_log: *const f32,
        dt_bias: *const f32,
        slot: *const c_int,
        state: *mut f32,
        out: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        t: c_int,
        hk: c_int,
        hv: c_int,
        dk: c_int,
        dv: c_int,
        chunk_size: c_int,
        inv: c_int,
        chunk2: c_int,
        ran: *mut c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_gdn_recurrent_snap(
        q_raw: *const c_void,
        k_raw: *const c_void,
        v_raw: *const c_void,
        a: *const c_void,
        b: *const c_void,
        a_log: *const f32,
        dt_bias: *const f32,
        slot: *const c_int,
        state: *mut f32,
        out: *mut c_void,
        snap: *mut f32,
        snap_stride: i64,
        workspace: *mut c_void,
        workspace_bytes: usize,
        t: c_int,
        hk: c_int,
        hv: c_int,
        dk: c_int,
        dv: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_gdn_recurrent(
        q_raw: *const c_void,
        k_raw: *const c_void,
        v_raw: *const c_void,
        a: *const c_void,
        b: *const c_void,
        a_log: *const f32,
        dt_bias: *const f32,
        slot: *const c_int,
        state: *mut f32,
        out: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        t: c_int,
        hk: c_int,
        hv: c_int,
        dk: c_int,
        dv: c_int,
        stream: *mut c_void,
    ) -> c_int;

    // ---- QSA -----------------------------------------------------------
    fn ty_qsa_q_prep(
        x: *const c_void,
        w: *const c_void,
        out: *mut c_void,
        cos: *const f32,
        sin: *const f32,
        pos: *const c_int,
        t: c_int,
        h: c_int,
        d: c_int,
        rotary_dim: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_kv_row_bytes(kv_fmt: c_int, hkv: c_int, d: c_int) -> c_int;
    fn ty_qsa_kv_write(
        k: *const c_void,
        v: *const c_void,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        slot: *const c_int,
        pos: *const c_int,
        kv_len: *mut c_int,
        t: c_int,
        hkv: c_int,
        d: c_int,
        max_len: c_int,
        kv_fmt: c_int,
        slot_bytes: i64,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_qsa_attention_workspace_bytes(
        max_t: c_int,
        s: c_int,
        hq: c_int,
        hkv: c_int,
        d: c_int,
        w: c_int,
    ) -> usize;
    fn ty_qsa_attention_gated_kv(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out_idx: *const c_int,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        slot: *const c_int,
        pos: *const c_int,
        kv_len: *mut c_int,
        out: *mut c_void,
        t: c_int,
        s: c_int,
        max_len: c_int,
        hq: c_int,
        hkv: c_int,
        d: c_int,
        w: c_int,
        gate: *const c_void,
        gate_ld: c_int,
        kv_fmt: c_int,
        slot_bytes: i64,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_qsa_norm_heads(
        x: *const c_void,
        w: *const c_void,
        out: *mut c_void,
        t: c_int,
        h: c_int,
        d: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_qsa_rope_qk(
        q: *mut c_void,
        k: *mut c_void,
        cos_tab: *const f32,
        sin_tab: *const f32,
        pos: *const c_int,
        t: c_int,
        hq: c_int,
        hkv: c_int,
        d: c_int,
        rotary_dim: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_qsa_indexer_workspace(t: c_int, s: c_int, max_groups: c_int, bytes: *mut usize) -> c_int;
    fn ty_qsa_score_rows(
        qk_raw: *const c_void,
        q_norm_w: *const c_void,
        idx_k_cache: *const c_void,
        cos_tab: *const f32,
        sin_tab: *const f32,
        slot: *const c_int,
        pos: *const c_int,
        rpos: *const c_int,
        scores: *mut f32,
        t: c_int,
        hq_idx: c_int,
        d_idx: c_int,
        rotary_dim: c_int,
        compress_ratio: c_int,
        max_groups: c_int,
        eps: f32,
        mode: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_qsa_select_rows_workspace(
        t: c_int,
        max_groups: c_int,
        budget: c_int,
        compress_ratio: c_int,
        bytes: *mut usize,
    ) -> c_int;
    fn ty_qsa_select_rows(
        scores: *const f32,
        pos: *const c_int,
        out_idx: *mut c_int,
        ws: *mut c_void,
        ws_bytes: usize,
        t: c_int,
        max_groups: c_int,
        budget: c_int,
        compress_ratio: c_int,
        mode: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_qsa_indexer(
        qk_raw: *const c_void,
        q_norm_w: *const c_void,
        k_norm_w: *const c_void,
        cos_tab: *const f32,
        sin_tab: *const f32,
        slot: *const c_int,
        pos: *const c_int,
        rope_pos: *const c_int,
        idx_k_cache: *mut c_void,
        idx_tail_k: *mut c_void,
        idx_tail_pos: *mut c_int,
        idx_tail_len: *mut c_int,
        idx_ngroups: *mut c_int,
        out_idx: *mut c_int,
        workspace: *mut c_void,
        workspace_bytes: usize,
        t: c_int,
        s: c_int,
        max_groups: c_int,
        hq_idx: c_int,
        hkv_idx: c_int,
        d_idx: c_int,
        rotary_dim: c_int,
        budget: c_int,
        compress_ratio: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_qsa_attention(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out_idx: *const c_int,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        slot: *const c_int,
        pos: *const c_int,
        kv_len: *mut c_int,
        out: *mut c_void,
        t: c_int,
        s: c_int,
        max_len: c_int,
        hq: c_int,
        hkv: c_int,
        d: c_int,
        w: c_int,
        workspace: *mut c_void,
        workspace_bytes: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_qsa_attention_gated_kv_opts(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out_idx: *const c_int,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        slot: *const c_int,
        pos: *const c_int,
        kv_len: *mut c_int,
        out: *mut c_void,
        t: c_int,
        s: c_int,
        max_len: c_int,
        hq: c_int,
        hkv: c_int,
        d: c_int,
        w: c_int,
        gate: *const c_void,
        gate_ld: c_int,
        kv_fmt: c_int,
        slot_bytes: i64,
        workspace: *mut c_void,
        workspace_bytes: usize,
        mode: c_int,
        combine: c_int,
        ran: *mut c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_qsa_attention_opts(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out_idx: *const c_int,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        slot: *const c_int,
        pos: *const c_int,
        kv_len: *mut c_int,
        out: *mut c_void,
        t: c_int,
        s: c_int,
        max_len: c_int,
        hq: c_int,
        hkv: c_int,
        d: c_int,
        w: c_int,
        workspace: *mut c_void,
        workspace_bytes: usize,
        mode: c_int,
        combine: c_int,
        ran: *mut c_int,
        stream: *mut c_void,
    ) -> c_int;

    // ---- MoE -----------------------------------------------------------
    fn ty_moe_route(
        logits: *const c_void,
        weights: *mut f32,
        weights_bf16: *mut c_void,
        indices: *mut c_int,
        t: c_int,
        e: c_int,
        k: c_int,
        norm_topk_prob: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_moe_workspace_bytes(t: c_int, e: c_int, k: c_int, h: c_int, i: c_int) -> usize;
    fn ty_moe_experts(
        x: *const c_void,
        weights_bf16: *const c_void,
        indices: *const c_int,
        gate_up_proj: *const c_void,
        down_proj: *const c_void,
        out: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        t: c_int,
        e: c_int,
        k: c_int,
        h: c_int,
        i: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_moe_experts_ex(
        x: *const c_void,
        weights_bf16: *const c_void,
        indices: *const c_int,
        gate_up_proj: *const c_void,
        down_proj: *const c_void,
        out: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        t: c_int,
        e: c_int,
        k: c_int,
        h: c_int,
        i: c_int,
        sh_out: *const c_void,
        sh_gate_logit: *const c_void,
        dbg_experts: *mut c_void,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_moe_experts_ex_opts(
        x: *const c_void,
        weights_bf16: *const c_void,
        indices: *const c_int,
        gate_up_proj: *const c_void,
        down_proj: *const c_void,
        out: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        t: c_int,
        e: c_int,
        k: c_int,
        h: c_int,
        i: c_int,
        sh_out: *const c_void,
        sh_gate_logit: *const c_void,
        dbg_experts: *mut c_void,
        pipe: c_int,
        pipe_min_t: c_int,
        ran: *mut c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_moe_decode_fp8(
        x: *const c_void,
        idx: *const c_int,
        wts: *const c_void,
        wgu: *const c_void,
        sgu: *const f32,
        wd: *const c_void,
        sd: *const f32,
        wsg: *const c_void,
        wsu: *const c_void,
        wsd: *const c_void,
        wse: *const c_void,
        out: *mut c_void,
        dbg_experts: *mut c_void,
        dbg_shared: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        t: c_int,
        k: c_int,
        h: c_int,
        i: c_int,
        is: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_moe_experts_fp8(
        x: *const c_void,
        weights_bf16: *const c_void,
        indices: *const c_int,
        gate_up_proj: *const c_void,
        gate_up_scale: *const f32,
        down_proj: *const c_void,
        down_scale: *const f32,
        out: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        t: c_int,
        e: c_int,
        k: c_int,
        h: c_int,
        i: c_int,
        sh_out: *const c_void,
        sh_gate_logit: *const c_void,
        dbg_experts: *mut c_void,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_fp8_dequant(q: *const c_void, s: *const f32, out: *mut c_void, r: usize, c: c_int, stream: *mut c_void) -> c_int;
    fn ty_moe_decode_ok(t: c_int, k: c_int, h: c_int, i: c_int, is: c_int) -> c_int;
    fn ty_moe_decode_workspace_bytes(t: c_int, k: c_int, i: c_int, is: c_int) -> usize;
    fn ty_moe_decode(
        x: *const c_void,
        idx: *const c_int,
        wts: *const c_void,
        wgu: *const c_void,
        wd: *const c_void,
        wsg: *const c_void,
        wsu: *const c_void,
        wsd: *const c_void,
        wse: *const c_void,
        out: *mut c_void,
        dbg_experts: *mut c_void,
        dbg_shared: *mut c_void,
        workspace: *mut c_void,
        workspace_bytes: usize,
        t: c_int,
        k: c_int,
        h: c_int,
        i: c_int,
        is: c_int,
        stream: *mut c_void,
    ) -> c_int;
}

/// Whether [`moe_decode`] handles this shape.
pub fn moe_decode_ok(t: usize, k: usize, h: usize, i: usize, is: usize) -> bool {
    unsafe { ty_moe_decode_ok(t as c_int, k as c_int, h as c_int, i as c_int, is as c_int) != 0 }
}

pub fn moe_decode_workspace_bytes(t: usize, k: usize, i: usize, is: usize) -> usize {
    unsafe { ty_moe_decode_workspace_bytes(t as c_int, k as c_int, i as c_int, is as c_int) }
}

/// Routed and shared experts of a small-T call in two launches:
/// `out = experts(x) + sigmoid(shared_gate(x)) * shared(x)`.  `dbg_experts` /
/// `dbg_shared` (nullable) receive the routed sum and the ungated shared output.
pub fn moe_decode(
    s: &Stream,
    x: *const c_void,
    idx: *const c_int,
    wts: *const c_void,
    wgu: *const c_void,
    wd: *const c_void,
    wsg: *const c_void,
    wsu: *const c_void,
    wsd: *const c_void,
    wse: *const c_void,
    out: *mut c_void,
    dbg_experts: *mut c_void,
    dbg_shared: *mut c_void,
    workspace: *mut c_void,
    workspace_bytes: usize,
    t: usize,
    k: usize,
    h: usize,
    i: usize,
    is: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_moe_decode(
            x, idx, wts, wgu, wd, wsg, wsu, wsd, wse, out, dbg_experts, dbg_shared, workspace,
            workspace_bytes, t as c_int, k as c_int, h as c_int, i as c_int, is as c_int, s.as_ptr(),
        )
    })
}

/// The fp32 128x128 block scales of FP8 routed experts (`weight_scale_inv`):
/// `gate_up` `[E, 2*ceil(I/128), ceil(H/128)]`, `down` `[E, ceil(H/128),
/// ceil(I/128)]`.  See the "FP8 experts" section of `kernels/tenyak_moe.cu`.
#[derive(Debug, Clone, Copy)]
pub struct Fp8Scales {
    pub gate_up: *const f32,
    pub down: *const f32,
}

/// [`moe_decode`] with FP8 routed experts (`wgu`, `wd` E4M3).  Bit-identical
/// to [`moe_decode`] on the weights dequantised by [`fp8_dequant`].
pub fn moe_decode_fp8(
    s: &Stream,
    x: *const c_void,
    idx: *const c_int,
    wts: *const c_void,
    wgu: *const c_void,
    wd: *const c_void,
    sc: Fp8Scales,
    wsg: *const c_void,
    wsu: *const c_void,
    wsd: *const c_void,
    wse: *const c_void,
    out: *mut c_void,
    dbg_experts: *mut c_void,
    dbg_shared: *mut c_void,
    workspace: *mut c_void,
    workspace_bytes: usize,
    t: usize,
    k: usize,
    h: usize,
    i: usize,
    is: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_moe_decode_fp8(
            x, idx, wts, wgu, sc.gate_up, wd, sc.down, wsg, wsu, wsd, wse, out, dbg_experts,
            dbg_shared, workspace, workspace_bytes, t as c_int, k as c_int, h as c_int, i as c_int,
            is as c_int, s.as_ptr(),
        )
    })
}

/// [`moe_experts_shared`] with FP8 routed experts.  Always the pipelined
/// grouped GEMM (H and I multiples of 64); bit-identical to
/// [`moe_experts_shared`]'s pipelined path on the dequantised weights.
pub fn moe_experts_fp8(
    s: &Stream,
    x: *const c_void,
    weights_bf16: *const c_void,
    indices: *const c_int,
    gate_up_proj: *const c_void,
    down_proj: *const c_void,
    sc: Fp8Scales,
    out: *mut c_void,
    workspace: *mut c_void,
    workspace_bytes: usize,
    t: usize,
    e: usize,
    k: usize,
    h: usize,
    i: usize,
    sh_out: *const c_void,
    sh_gate_logit: *const c_void,
    dbg_experts: *mut c_void,
) -> CudaResult<()> {
    check(unsafe {
        ty_moe_experts_fp8(
            x, weights_bf16, indices, gate_up_proj, sc.gate_up, down_proj, sc.down, out, workspace,
            workspace_bytes, t as c_int, e as c_int, k as c_int, h as c_int, i as c_int, sh_out,
            sh_gate_logit, dbg_experts, s.as_ptr(),
        )
    })
}

/// Dequantise a block-FP8 `[rows, cols]` matrix (scales `[ceil(rows/128),
/// ceil(cols/128)]`) to bf16 `bf16(q * s)`, transformers' `Fp8Dequantize`.
pub fn fp8_dequant(s: &Stream, q: *const c_void, scales: *const f32, out: *mut c_void, rows: usize, cols: usize) -> CudaResult<()> {
    check(unsafe { ty_fp8_dequant(q, scales, out, rows, cols as c_int, s.as_ptr()) })
}

fn check(rc: c_int) -> CudaResult<()> {
    if rc != 0 {
        return Err(rc);
    }
    Ok(())
}

// ---------------------------------------------------------------- GDN

/// Workspace for the chunk path including the pre-pass outputs, which are sized
/// by (chunks, value heads, chunk size) rather than by `t` alone.
pub fn gdn_chunk_workspace_bytes_ex(t: usize, hv: usize, chunk_size: usize) -> usize {
    unsafe { ty_gdn_chunk_workspace_bytes_ex(t as c_int, hv as c_int, chunk_size as c_int) }
}

/// The GDN chunk-path options: `None` is the production default (-1 on the C ABI), on
/// for both fields. `inv = Some(false)` is the in-loop forward substitution (the reference
/// path); `chunk2 = Some(false)` is the unpipelined chunk kernel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GdnOpts {
    pub inv: Option<bool>,
    pub chunk2: Option<bool>,
}

/// What a successful `gdn_chunk_with_opts` call actually launched (never a request).
pub const GDN_RAN_INV: i32 = 1;
pub const GDN_RAN_CHUNK: i32 = 2;
pub const GDN_RAN_CHUNK2: i32 = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GdnRan {
    pub inv: bool,
    pub chunk: bool,
    pub chunk2: bool,
}

impl GdnRan {
    pub fn from_bits(bits: i32) -> Self {
        Self {
            inv: bits & GDN_RAN_INV != 0,
            chunk: bits & GDN_RAN_CHUNK != 0,
            chunk2: bits & GDN_RAN_CHUNK2 != 0,
        }
    }
}

pub fn gdn_chunk(
    s: &Stream,
    q_raw: *const c_void,
    k_raw: *const c_void,
    v_raw: *const c_void,
    a: *const c_void,
    b: *const c_void,
    a_log: *const f32,
    dt_bias: *const f32,
    slot: *const i32,
    state: *mut f32,
    out: *mut c_void,
    workspace: *mut c_void,
    workspace_bytes: usize,
    t: usize,
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    chunk_size: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_gdn_chunk(
            q_raw, k_raw, v_raw, a, b, a_log, dt_bias, slot, state, out, workspace,
            workspace_bytes, t as c_int, hk as c_int, hv as c_int, dk as c_int, dv as c_int,
            chunk_size as c_int, s.as_ptr(),
        )
    })
}

/// [`gdn_chunk`] with explicit selector options and the observed path of a successful call.
pub fn gdn_chunk_with_opts(
    s: &Stream,
    q_raw: *const c_void,
    k_raw: *const c_void,
    v_raw: *const c_void,
    a: *const c_void,
    b: *const c_void,
    a_log: *const f32,
    dt_bias: *const f32,
    slot: *const i32,
    state: *mut f32,
    out: *mut c_void,
    workspace: *mut c_void,
    workspace_bytes: usize,
    t: usize,
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
    chunk_size: usize,
    opts: GdnOpts,
) -> CudaResult<GdnRan> {
    let opt = |v: Option<bool>| match v {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    let mut ran: c_int = 0;
    let rc = unsafe {
        ty_gdn_chunk_opts(
            q_raw, k_raw, v_raw, a, b, a_log, dt_bias, slot, state, out, workspace,
            workspace_bytes, t as c_int, hk as c_int, hv as c_int, dk as c_int, dv as c_int,
            chunk_size as c_int, opt(opts.inv), opt(opts.chunk2), &mut ran, s.as_ptr(),
        )
    };
    if rc == 0 {
        Ok(GdnRan::from_bits(ran))
    } else {
        Err(rc)
    }
}

pub fn gdn_recurrent(
    s: &Stream,
    q_raw: *const c_void,
    k_raw: *const c_void,
    v_raw: *const c_void,
    a: *const c_void,
    b: *const c_void,
    a_log: *const f32,
    dt_bias: *const f32,
    slot: *const i32,
    state: *mut f32,
    out: *mut c_void,
    workspace: *mut c_void,
    workspace_bytes: usize,
    t: usize,
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_gdn_recurrent(
            q_raw, k_raw, v_raw, a, b, a_log, dt_bias, slot, state, out, workspace,
            workspace_bytes, t as c_int, hk as c_int, hv as c_int, dk as c_int, dv as c_int,
            s.as_ptr(),
        )
    })
}

/// [`gdn_recurrent`] that also saves each segment's state as it was before
/// the call, `[hv, dk, dv]` fp32: the i-th run of equal slot ids at
/// `snap + i * snap_stride` floats.
pub fn gdn_recurrent_snap(
    s: &Stream,
    q_raw: *const c_void,
    k_raw: *const c_void,
    v_raw: *const c_void,
    a: *const c_void,
    b: *const c_void,
    a_log: *const f32,
    dt_bias: *const f32,
    slot: *const i32,
    state: *mut f32,
    out: *mut c_void,
    snap: *mut f32,
    snap_stride: usize,
    workspace: *mut c_void,
    workspace_bytes: usize,
    t: usize,
    hk: usize,
    hv: usize,
    dk: usize,
    dv: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_gdn_recurrent_snap(
            q_raw, k_raw, v_raw, a, b, a_log, dt_bias, slot, state, out, snap, snap_stride as i64, workspace,
            workspace_bytes, t as c_int, hk as c_int, hv as c_int, dk as c_int, dv as c_int,
            s.as_ptr(),
        )
    })
}

// ---------------------------------------------------------------- QSA

/// Per-head RMSNorm with `1 + w` over `[T, H, D]`.
/// q_proj's [T, H, 2*D] output (query | gate per head) -> the normalised,
/// rotated query [T, H, D]: split + q_norm + rope in one pass, bit-identical.
pub fn qsa_q_prep(
    s: &Stream,
    x: *const c_void,
    w: *const c_void,
    out: *mut c_void,
    cos: *const f32,
    sin: *const f32,
    pos: *const i32,
    t: usize,
    h: usize,
    d: usize,
    rotary_dim: usize,
    eps: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_qsa_q_prep(
            x, w, out, cos, sin, pos, t as c_int, h as c_int, d as c_int, rotary_dim as c_int, eps,
            s.as_ptr(),
        )
    })
}

/// The QSA KV cache's element format (`--kv-cache-dtype`; the layouts are in
/// `kernels/tenyak_kvq.cuh`).  The pooled indexer keys stay bf16 whatever
/// this is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KvDtype {
    /// bf16 `[slots, max_len, nkv, head_dim]`, as it always was.
    #[default]
    Bf16,
    /// E4M3 values, one fp32 scale per (token, head).
    Fp8,
    /// E2M1 values in blocks of 16 with an E4M3 scale each, one fp32 scale
    /// per (token, head).
    Nvfp4,
}

impl KvDtype {
    pub const ALL: [KvDtype; 3] = [KvDtype::Bf16, KvDtype::Fp8, KvDtype::Nvfp4];

    /// The kernels' format code.
    pub fn code(self) -> i32 {
        match self {
            KvDtype::Bf16 => 0,
            KvDtype::Fp8 => 1,
            KvDtype::Nvfp4 => 2,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            KvDtype::Bf16 => "bf16",
            KvDtype::Fp8 => "fp8",
            KvDtype::Nvfp4 => "nvfp4",
        }
    }

    /// `bf16`, `fp8` (also `fp8_e4m3`) or `nvfp4`.
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" | "auto" => Ok(KvDtype::Bf16),
            "fp8" | "fp8_e4m3" | "e4m3" => Ok(KvDtype::Fp8),
            "nvfp4" | "fp4" => Ok(KvDtype::Nvfp4),
            o => Err(format!("unknown KV cache dtype {o:?} (bf16, fp8, nvfp4)")),
        }
    }

    /// `TENYAK_KV_DTYPE` (benches and checks; default bf16).
    pub fn from_env() -> Result<Self, String> {
        match std::env::var("TENYAK_KV_DTYPE") {
            Err(_) => Ok(KvDtype::Bf16),
            Ok(v) => Self::parse(&v).map_err(|e| format!("TENYAK_KV_DTYPE: {e}")),
        }
    }

    /// Bytes of one token's row of the K (or V) cache: `nkv` heads of
    /// `head_dim` values and, quantised, their scales, padded to 16 bytes.
    /// `None` when the kernels do not support the shape.
    pub fn row_bytes(self, nkv: usize, head_dim: usize) -> Option<usize> {
        let b = unsafe { ty_kv_row_bytes(self.code(), nkv as c_int, head_dim as c_int) };
        (b > 0).then_some(b as usize)
    }
}

/// Write `t` rows of k/v (bf16 `[t, hkv, d]`) into a KV cache of format
/// `dtype` whose per-slot stride is `slot_bytes` (bf16: `max_len` rows), as
/// the attention does before it reads.
pub fn qsa_kv_write(
    s: &Stream,
    k: *const c_void,
    v: *const c_void,
    k_cache: *mut c_void,
    v_cache: *mut c_void,
    slot: *const i32,
    pos: *const i32,
    kv_len: *mut i32,
    t: usize,
    hkv: usize,
    d: usize,
    max_len: usize,
    dtype: KvDtype,
    slot_bytes: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_qsa_kv_write(
            k, v, k_cache, v_cache, slot, pos, kv_len, t as c_int, hkv as c_int, d as c_int,
            max_len as c_int, dtype.code(), slot_bytes as i64, s.as_ptr(),
        )
    })
}

/// Workspace bytes needed by [`qsa_attention_gated_kv`] / [`qsa_attention`] for
/// call lengths up to `max_t` (split-K flash-decoding partials and tensor-core
/// tile-union scratch).
pub fn qsa_attention_workspace_bytes(
    max_t: usize,
    slots: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    w: usize,
) -> usize {
    unsafe {
        ty_qsa_attention_workspace_bytes(
            max_t as c_int,
            slots as c_int,
            hq as c_int,
            hkv as c_int,
            d as c_int,
            w as c_int,
        )
    }
}

/// Which attention implementation [`qsa_attention_with_opts`] asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum QsaAttnMode {
    /// the tensor-core tile-union kernel when eligible (`T >= 64`), FMA otherwise
    #[default]
    Tc,
    /// the FMA kernel
    Fma,
    /// the BF16-only legacy kernel
    Legacy,
}

impl QsaAttnMode {
    fn code(self) -> c_int {
        match self {
            QsaAttnMode::Tc => 0,
            QsaAttnMode::Fma => 1,
            QsaAttnMode::Legacy => 2,
        }
    }
}

/// Which split-KV combine [`qsa_attention_with_opts`] asks for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum QsaCombine {
    /// the two-pass max-then-sum combine
    #[default]
    TwoPass,
    /// the serial online-softmax combine
    Online,
}

impl QsaCombine {
    fn code(self) -> c_int {
        match self {
            QsaCombine::TwoPass => 0,
            QsaCombine::Online => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QsaAttnOpts {
    pub mode: QsaAttnMode,
    pub combine: QsaCombine,
}

/// What a successful `qsa_attention*_with_opts` call actually launched (never a request).
pub const QSA_RAN_TC: i32 = 1;
pub const QSA_RAN_LEGACY: i32 = 2;
pub const QSA_RAN_FMA_SINGLE: i32 = 4;
pub const QSA_RAN_FMA_SPLIT: i32 = 8;
pub const QSA_RAN_COMB_ONLINE: i32 = 16;
pub const QSA_RAN_COMB_TWOPASS: i32 = 32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QsaRan {
    pub tc: bool,
    pub legacy: bool,
    pub fma_single: bool,
    pub fma_split: bool,
    pub comb_online: bool,
    pub comb_twopass: bool,
}

impl QsaRan {
    pub fn from_bits(bits: i32) -> Self {
        Self {
            tc: bits & QSA_RAN_TC != 0,
            legacy: bits & QSA_RAN_LEGACY != 0,
            fma_single: bits & QSA_RAN_FMA_SINGLE != 0,
            fma_split: bits & QSA_RAN_FMA_SPLIT != 0,
            comb_online: bits & QSA_RAN_COMB_ONLINE != 0,
            comb_twopass: bits & QSA_RAN_COMB_TWOPASS != 0,
        }
    }
}

/// [`qsa_attention`] over a KV cache of format `dtype` whose per-slot stride is
/// `slot_bytes` (ignored for bf16, whose stride is `max_len` rows), with optional
/// output gating (`out *= bf16(sigmoid(gate))`).
pub fn qsa_attention_gated_kv(
    s: &Stream,
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out_idx: *const i32,
    k_cache: *mut c_void,
    v_cache: *mut c_void,
    slot: *const i32,
    pos: *const i32,
    kv_len: *mut i32,
    out: *mut c_void,
    t: usize,
    slots: usize,
    max_len: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    w: usize,
    gate: *const c_void,
    gate_ld: usize,
    dtype: KvDtype,
    slot_bytes: usize,
    workspace: *mut c_void,
    workspace_bytes: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_qsa_attention_gated_kv(
            q, k, v, out_idx, k_cache, v_cache, slot, pos, kv_len, out, t as c_int,
            slots as c_int, max_len as c_int, hq as c_int, hkv as c_int, d as c_int, w as c_int,
            gate, gate_ld as c_int, dtype.code(), slot_bytes as i64, workspace, workspace_bytes,
            s.as_ptr(),
        )
    })
}

/// [`qsa_attention_gated_kv`] with explicit attention mode and combine options, returning the
/// path a successful call actually launched.
#[allow(clippy::too_many_arguments)]
pub fn qsa_attention_gated_kv_with_opts(
    s: &Stream,
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out_idx: *const i32,
    k_cache: *mut c_void,
    v_cache: *mut c_void,
    slot: *const i32,
    pos: *const i32,
    kv_len: *mut i32,
    out: *mut c_void,
    t: usize,
    slots: usize,
    max_len: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    w: usize,
    gate: *const c_void,
    gate_ld: usize,
    dtype: KvDtype,
    slot_bytes: usize,
    workspace: *mut c_void,
    workspace_bytes: usize,
    opts: QsaAttnOpts,
) -> CudaResult<QsaRan> {
    let mut ran: c_int = 0;
    let rc = unsafe {
        ty_qsa_attention_gated_kv_opts(
            q, k, v, out_idx, k_cache, v_cache, slot, pos, kv_len, out, t as c_int,
            slots as c_int, max_len as c_int, hq as c_int, hkv as c_int, d as c_int, w as c_int,
            gate, gate_ld as c_int, dtype.code(), slot_bytes as i64, workspace, workspace_bytes,
            opts.mode.code(), opts.combine.code(), &mut ran, s.as_ptr(),
        )
    };
    if rc == 0 {
        Ok(QsaRan::from_bits(ran))
    } else {
        Err(rc)
    }
}

pub fn qsa_norm_heads(
    s: &Stream,
    x: *const c_void,
    w: *const c_void,
    out: *mut c_void,
    t: usize,
    h: usize,
    d: usize,
    eps: f32,
) -> CudaResult<()> {
    check(unsafe { ty_qsa_norm_heads(x, w, out, t as c_int, h as c_int, d as c_int, eps, s.as_ptr()) })
}

/// In-place partial RoPE on q and k.
pub fn qsa_rope_qk(
    s: &Stream,
    q: *mut c_void,
    k: *mut c_void,
    cos_tab: *const f32,
    sin_tab: *const f32,
    pos: *const i32,
    t: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    rotary_dim: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_qsa_rope_qk(
            q, k, cos_tab, sin_tab, pos, t as c_int, hq as c_int, hkv as c_int, d as c_int,
            rotary_dim as c_int, s.as_ptr(),
        )
    })
}

pub fn qsa_indexer_workspace_bytes(t: usize, s: usize, max_groups: usize) -> usize {
    let mut b = 0usize;
    unsafe { ty_qsa_indexer_workspace(t as c_int, s as c_int, max_groups as c_int, &mut b) };
    b
}

/// Which scorer [`qsa_score_rows`] runs (the check's entry, see `tenyak_api.h`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum QsaScoreMode {
    /// the legacy `k_qsa_score` with the production chunking: the oracle
    Legacy = 0,
    /// the decode scorer `k_qsa_score_dec` with the production grid (an error for a shape without
    /// an instance, never a fall-back to the legacy kernel)
    Decode = 1,
    /// the decode scorer with the head sum reversed: the check's negative control
    DecodeReversedHeads = -1,
}

/// One scoring launch over a finished pool: `scores[t][g]` for the visible groups of each row
/// (`slot[t]`, `pos[t]`, rotary row `rpos[t]` or `pos[t]` when `rpos` is null), by the scorer
/// `mode` picks.  `qk_raw` is `[t][hq_idx + 1][d_idx]` bf16, `idx_k_cache` `[S][max_groups][d_idx]`.
#[allow(clippy::too_many_arguments)]
pub fn qsa_score_rows(
    s: &Stream,
    qk_raw: *const c_void,
    q_norm_w: *const c_void,
    idx_k_cache: *const c_void,
    cos_tab: *const f32,
    sin_tab: *const f32,
    slot: *const i32,
    pos: *const i32,
    rpos: *const i32,
    scores: *mut f32,
    t: usize,
    hq_idx: usize,
    d_idx: usize,
    rotary_dim: usize,
    compress_ratio: usize,
    max_groups: usize,
    eps: f32,
    mode: QsaScoreMode,
) -> CudaResult<()> {
    check(unsafe {
        ty_qsa_score_rows(
            qk_raw, q_norm_w, idx_k_cache, cos_tab, sin_tab, slot, pos, rpos, scores, t as c_int,
            hq_idx as c_int, d_idx as c_int, rotary_dim as c_int, compress_ratio as c_int,
            max_groups as c_int, eps, mode as c_int, s.as_ptr(),
        )
    })
}

/// Which select [`qsa_select_rows`] runs (the check's entry, see `tenyak_api.h`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum QsaSelectMode {
    /// the legacy one-block-per-row kernel: the oracle
    Legacy = 0,
    /// multi-block (T <= 32 rows per launch)
    MultiBlock = 1,
    /// tile-max (the 8-group maxima are derived from the scores)
    TileMax = 2,
    /// multi-block with the tie choice reversed: the check's negative control
    MultiBlockReversedTies = -1,
}

/// Scratch bytes [`qsa_select_rows`] needs for `t` rows.
pub fn qsa_select_rows_workspace_bytes(t: usize, max_groups: usize, budget: usize, ratio: usize) -> usize {
    let mut b = 0usize;
    let rc = unsafe {
        ty_qsa_select_rows_workspace(t as c_int, max_groups as c_int, budget as c_int, ratio as c_int, &mut b)
    };
    assert_eq!(rc, 0, "ty_qsa_select_rows_workspace rejected the shape");
    b
}

/// One select over a finished score matrix `[t][max_groups]` (visible groups
/// per row from `pos`), into `out_idx [t][budget + ratio - 1]`.
#[allow(clippy::too_many_arguments)]
pub fn qsa_select_rows(
    s: &Stream,
    scores: *const f32,
    pos: *const i32,
    out_idx: *mut i32,
    ws: *mut c_void,
    ws_bytes: usize,
    t: usize,
    max_groups: usize,
    budget: usize,
    ratio: usize,
    mode: QsaSelectMode,
) -> CudaResult<()> {
    check(unsafe {
        ty_qsa_select_rows(
            scores, pos, out_idx, ws, ws_bytes, t as c_int, max_groups as c_int, budget as c_int,
            ratio as c_int, mode as c_int, s.as_ptr(),
        )
    })
}

pub fn qsa_indexer(
    s: &Stream,
    qk_raw: *const c_void,
    q_norm_w: *const c_void,
    k_norm_w: *const c_void,
    cos_tab: *const f32,
    sin_tab: *const f32,
    slot: *const i32,
    pos: *const i32,
    rope_pos: *const i32,
    idx_k_cache: *mut c_void,
    idx_tail_k: *mut c_void,
    idx_tail_pos: *mut i32,
    idx_tail_len: *mut i32,
    idx_ngroups: *mut i32,
    out_idx: *mut i32,
    workspace: *mut c_void,
    workspace_bytes: usize,
    t: usize,
    slots: usize,
    max_groups: usize,
    hq_idx: usize,
    hkv_idx: usize,
    d_idx: usize,
    rotary_dim: usize,
    budget: usize,
    compress_ratio: usize,
    eps: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_qsa_indexer(
            qk_raw, q_norm_w, k_norm_w, cos_tab, sin_tab, slot, pos, rope_pos, idx_k_cache, idx_tail_k,
            idx_tail_pos, idx_tail_len, idx_ngroups, out_idx, workspace, workspace_bytes,
            t as c_int, slots as c_int, max_groups as c_int, hq_idx as c_int, hkv_idx as c_int,
            d_idx as c_int, rotary_dim as c_int, budget as c_int, compress_ratio as c_int, eps,
            s.as_ptr(),
        )
    })
}

/// [`qsa_attention`] with explicit attention mode and combine options, returning the path a
/// successful call actually launched.
#[allow(clippy::too_many_arguments)]
pub fn qsa_attention_with_opts(
    s: &Stream,
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out_idx: *const i32,
    k_cache: *mut c_void,
    v_cache: *mut c_void,
    slot: *const i32,
    pos: *const i32,
    kv_len: *mut i32,
    out: *mut c_void,
    t: usize,
    slots: usize,
    max_len: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    w: usize,
    workspace: *mut c_void,
    workspace_bytes: usize,
    opts: QsaAttnOpts,
) -> CudaResult<QsaRan> {
    let mut ran: c_int = 0;
    let rc = unsafe {
        ty_qsa_attention_opts(
            q, k, v, out_idx, k_cache, v_cache, slot, pos, kv_len, out, t as c_int,
            slots as c_int, max_len as c_int, hq as c_int, hkv as c_int, d as c_int, w as c_int,
            workspace, workspace_bytes, opts.mode.code(), opts.combine.code(), &mut ran,
            s.as_ptr(),
        )
    };
    if rc == 0 {
        Ok(QsaRan::from_bits(ran))
    } else {
        Err(rc)
    }
}

pub fn qsa_attention(
    s: &Stream,
    q: *const c_void,
    k: *const c_void,
    v: *const c_void,
    out_idx: *const i32,
    k_cache: *mut c_void,
    v_cache: *mut c_void,
    slot: *const i32,
    pos: *const i32,
    kv_len: *mut i32,
    out: *mut c_void,
    t: usize,
    slots: usize,
    max_len: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    w: usize,
    workspace: *mut c_void,
    workspace_bytes: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_qsa_attention(
            q, k, v, out_idx, k_cache, v_cache, slot, pos, kv_len, out, t as c_int,
            slots as c_int, max_len as c_int, hq as c_int, hkv as c_int, d as c_int, w as c_int,
            workspace, workspace_bytes, s.as_ptr(),
        )
    })
}

// ---------------------------------------------------------------- MoE

pub fn moe_route(
    s: &Stream,
    logits: *const c_void,
    weights: *mut f32,
    weights_bf16: *mut c_void,
    indices: *mut i32,
    t: usize,
    e: usize,
    k: usize,
    norm_topk_prob: bool,
) -> CudaResult<()> {
    check(unsafe {
        ty_moe_route(
            logits, weights, weights_bf16, indices, t as c_int, e as c_int, k as c_int,
            norm_topk_prob as c_int, s.as_ptr(),
        )
    })
}

pub fn moe_workspace_bytes(t: usize, e: usize, k: usize, h: usize, i: usize) -> usize {
    unsafe { ty_moe_workspace_bytes(t as c_int, e as c_int, k as c_int, h as c_int, i as c_int) }
}

/// The BF16 routed-expert dispatcher options: `None` is the production default (-1 on the
/// C ABI).  `pipe = Some(false)` disables the pipelined BM128 kernel; `pipe_min_t` is the
/// smallest T for it (default 256) and must fit an i32.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoeOpts {
    pub pipe: Option<bool>,
    pub pipe_min_t: Option<u32>,
}

/// What a successful BF16 `moe_experts*_with_opts` call actually launched (never a request).
pub const MOE_RAN_BM16: i32 = 1;
pub const MOE_RAN_BM64: i32 = 2;
pub const MOE_RAN_BM128_PIPE: i32 = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MoeRan {
    pub bm16: bool,
    pub bm64: bool,
    pub bm128_pipe: bool,
}

impl MoeRan {
    pub fn from_bits(bits: i32) -> Self {
        Self {
            bm16: bits & MOE_RAN_BM16 != 0,
            bm64: bits & MOE_RAN_BM64 != 0,
            bm128_pipe: bits & MOE_RAN_BM128_PIPE != 0,
        }
    }
}

fn moe_opt_args(opts: MoeOpts) -> Result<(c_int, c_int), i32> {
    let pipe = match opts.pipe {
        None => -1,
        Some(false) => 0,
        Some(true) => 1,
    };
    let pipe_min_t = match opts.pipe_min_t {
        None => -1,
        Some(v) if v <= i32::MAX as u32 => v as c_int,
        Some(_) => return Err(-1),
    };
    Ok((pipe, pipe_min_t))
}

/// [`moe_experts`] with explicit BF16 dispatcher options and the observed path.
#[allow(clippy::too_many_arguments)]
pub fn moe_experts_with_opts(
    s: &Stream,
    x: *const c_void,
    weights_bf16: *const c_void,
    indices: *const c_int,
    gate_up_proj: *const c_void,
    down_proj: *const c_void,
    out: *mut c_void,
    workspace: *mut c_void,
    workspace_bytes: usize,
    t: usize,
    e: usize,
    k: usize,
    h: usize,
    i: usize,
    opts: MoeOpts,
) -> CudaResult<MoeRan> {
    let (pipe, pipe_min_t) = moe_opt_args(opts)?;
    let mut ran: c_int = 0;
    let rc = unsafe {
        ty_moe_experts_ex_opts(
            x, weights_bf16, indices, gate_up_proj, down_proj, out, workspace,
            workspace_bytes, t as c_int, e as c_int, k as c_int, h as c_int, i as c_int,
            std::ptr::null(), std::ptr::null(), std::ptr::null_mut(), pipe, pipe_min_t,
            &mut ran, s.as_ptr(),
        )
    };
    if rc == 0 {
        Ok(MoeRan::from_bits(ran))
    } else {
        Err(rc)
    }
}

/// [`moe_experts_shared`] with explicit BF16 dispatcher options and the observed path.
#[allow(clippy::too_many_arguments)]
pub fn moe_experts_shared_with_opts(
    s: &Stream,
    x: *const c_void,
    weights_bf16: *const c_void,
    indices: *const c_int,
    gate_up_proj: *const c_void,
    down_proj: *const c_void,
    out: *mut c_void,
    workspace: *mut c_void,
    workspace_bytes: usize,
    t: usize,
    e: usize,
    k: usize,
    h: usize,
    i: usize,
    sh_out: *const c_void,
    sh_gate_logit: *const c_void,
    dbg_experts: *mut c_void,
    opts: MoeOpts,
) -> CudaResult<MoeRan> {
    let (pipe, pipe_min_t) = moe_opt_args(opts)?;
    let mut ran: c_int = 0;
    let rc = unsafe {
        ty_moe_experts_ex_opts(
            x, weights_bf16, indices, gate_up_proj, down_proj, out, workspace,
            workspace_bytes, t as c_int, e as c_int, k as c_int, h as c_int, i as c_int,
            sh_out, sh_gate_logit, dbg_experts, pipe, pipe_min_t, &mut ran, s.as_ptr(),
        )
    };
    if rc == 0 {
        Ok(MoeRan::from_bits(ran))
    } else {
        Err(rc)
    }
}

/// [`moe_experts`] with the shared expert folded into its last pass:
/// `out = bf16(experts + bf16(sh_out * bf16(sigmoid(sh_gate_logit[t]))))`;
/// `dbg_experts` (may be null) receives the routed sum.
pub fn moe_experts_shared(
    s: &Stream,
    x: *const c_void,
    weights_bf16: *const c_void,
    indices: *const c_int,
    gate_up_proj: *const c_void,
    down_proj: *const c_void,
    out: *mut c_void,
    workspace: *mut c_void,
    workspace_bytes: usize,
    t: usize,
    e: usize,
    k: usize,
    h: usize,
    i: usize,
    sh_out: *const c_void,
    sh_gate_logit: *const c_void,
    dbg_experts: *mut c_void,
) -> CudaResult<()> {
    check(unsafe {
        ty_moe_experts_ex(
            x, weights_bf16, indices, gate_up_proj, down_proj, out, workspace, workspace_bytes,
            t as c_int, e as c_int, k as c_int, h as c_int, i as c_int, sh_out, sh_gate_logit,
            dbg_experts, s.as_ptr(),
        )
    })
}

pub fn moe_experts(
    s: &Stream,
    x: *const c_void,
    weights_bf16: *const c_void,
    indices: *const c_int,
    gate_up_proj: *const c_void,
    down_proj: *const c_void,
    out: *mut c_void,
    workspace: *mut c_void,
    workspace_bytes: usize,
    t: usize,
    e: usize,
    k: usize,
    h: usize,
    i: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_moe_experts(
            x, weights_bf16, indices, gate_up_proj, down_proj, out, workspace, workspace_bytes,
            t as c_int, e as c_int, k as c_int, h as c_int, i as c_int, s.as_ptr(),
        )
    })
}

/// The skinny GEMM's K-split threshold option: `None` is the production default (-1 on the C
/// ABI, 3072).  A value must be a positive i32.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkinnyOpts {
    pub big_n: Option<u32>,
}

impl SkinnyOpts {
    /// `-1` for the default, the positive value, or `Err(2)` (the C `-2` invalid-option code).
    pub(crate) fn big_n_code(self) -> Result<c_int, i32> {
        match self.big_n {
            None => Ok(-1),
            Some(v) if (1..=i32::MAX as u32).contains(&v) => Ok(v as c_int),
            Some(_) => Err(2),
        }
    }
}

/// The observed K split of a skinny call (never a request).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkinnyKs {
    One,
    Two,
    Four,
}

impl SkinnyKs {
    pub fn code(self) -> i32 {
        match self {
            SkinnyKs::One => 1,
            SkinnyKs::Two => 2,
            SkinnyKs::Four => 4,
        }
    }

    pub fn from_code(code: i32) -> Option<Self> {
        match code {
            1 => Some(SkinnyKs::One),
            2 => Some(SkinnyKs::Two),
            4 => Some(SkinnyKs::Four),
            _ => None,
        }
    }

    pub fn from_bits(bits: i32) -> Option<Self> {
        Self::from_code(bits)
    }
}

/// The FP8 twin of [`skinny_gemm`]: E4M3 weights with one fp32 per-tensor
/// scale (issue #36).  Halves the weight bytes on a bandwidth-bound GEMM.
pub fn skinny_gemm_fp8(
    s: &Stream,
    x: *const c_void,
    w: *const c_void,
    scale: f32,
    y: *mut c_void,
    m: usize,
    n: usize,
    k: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_skinny_gemm_fp8(x, w, scale, y, m as c_int, n as c_int, k as c_int, s.as_ptr())
    };
    if rc == 0 { Ok(()) } else if rc > 0 { Err(-1) } else { Err(-rc) }
}

/// [`skinny_gemm_fp8`] with an explicit K-split threshold, returning the observed split
/// (`Ok(None)`: the dispatcher declined the shape and the caller must use another path).
#[allow(clippy::too_many_arguments)]
pub fn skinny_gemm_fp8_with_opts(
    s: &Stream,
    x: *const c_void,
    w: *const c_void,
    scale: f32,
    y: *mut c_void,
    m: usize,
    n: usize,
    k: usize,
    opts: SkinnyOpts,
) -> CudaResult<Option<SkinnyKs>> {
    let big_n = opts.big_n_code()?;
    let mut ran: c_int = 0;
    let rc = unsafe {
        ty_skinny_gemm_fp8_opts(
            x, w, scale, y, m as c_int, n as c_int, k as c_int, big_n, &mut ran, s.as_ptr(),
        )
    };
    match rc {
        0 => Ok(SkinnyKs::from_bits(ran)),
        1 => Ok(None),
        neg => Err(-neg),
    }
}

/// [`skinny_gemm`] with an explicit K-split threshold, returning the observed split
/// (`Ok(None)`: the dispatcher declined the shape).
#[allow(clippy::too_many_arguments)]
pub fn skinny_gemm_with_opts(
    s: &Stream,
    x: *const c_void,
    w: *const c_void,
    y: *mut c_void,
    m: usize,
    n: usize,
    k: usize,
    opts: SkinnyOpts,
) -> CudaResult<Option<SkinnyKs>> {
    let big_n = opts.big_n_code()?;
    let mut ran: c_int = 0;
    let rc = unsafe {
        ty_skinny_gemm_opts(
            x, w, y, m as c_int, n as c_int, k as c_int, big_n, &mut ran, s.as_ptr(),
        )
    };
    match rc {
        0 => Ok(SkinnyKs::from_bits(ran)),
        1 => Ok(None),
        neg => Err(-neg),
    }
}

/// The bf16 skinny GEMM, the reference the FP8 twin is checked against.
pub fn skinny_gemm(
    s: &Stream,
    x: *const c_void,
    w: *const c_void,
    y: *mut c_void,
    m: usize,
    n: usize,
    k: usize,
) -> CudaResult<()> {
    let rc = unsafe { ty_skinny_gemm(x, w, y, m as c_int, n as c_int, k as c_int, s.as_ptr()) };
    if rc == 0 { Ok(()) } else if rc > 0 { Err(-1) } else { Err(-rc) }
}

/// The one grammar of the row-crossover knobs (`TENYAK_SKINNY_MAX_M`, `TENYAK_MOE_DECODE_MAX_T`,
/// `TENYAK_HC_SMALL_MAX_T`): `None` (unset) is `dflt`; ASCII digits only, at most `i32::MAX`, is the
/// value (`"016"` is 16); anything else (`""`, `"abc"`, `"-1"`, `"+16"`, `" 16"`, `"16 "`, an overflow,
/// text with a NUL) is `None`, i.e. malformed.  Host-only C: needs no GPU.
pub fn row_knob_parse(raw: Option<&str>, dflt: usize) -> Option<usize> {
    let rc = match raw {
        None => unsafe { ty_row_knob_parse(std::ptr::null(), dflt as c_int) },
        Some(s) => {
            let c = CString::new(s).ok()?;
            unsafe { ty_row_knob_parse(c.as_ptr(), dflt as c_int) }
        }
    };
    usize::try_from(rc).ok()
}

/// `TENYAK_SKINNY_MAX_M` as `ty_lt_gemm_bf16` reads it (parsed once, in C): the largest M routed to
/// the skinny kernels, or `None` when the variable is malformed.
pub fn skinny_max_m() -> Option<usize> {
    usize::try_from(unsafe { ty_skinny_max_m() }).ok()
}

#[cfg(test)]
mod row_knob_tests {
    use super::row_knob_parse;

    #[test]
    fn row_knob_grammar() {
        assert_eq!(row_knob_parse(None, 16), Some(16));
        for (s, v) in [("0", 0), ("1", 1), ("15", 15), ("16", 16), ("17", 17), ("016", 16), ("2147483647", 2147483647)] {
            assert_eq!(row_knob_parse(Some(s), 16), Some(v), "{s:?}");
        }
        for s in ["", "abc", "-1", "+16", " 16", "16 ", "16x", "1.5", "2147483648", "99999999999999999999", "16\0", "１６"] {
            assert_eq!(row_knob_parse(Some(s), 16), None, "{s:?}");
        }
    }
}
