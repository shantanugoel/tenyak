//! Safe wrappers over the elementwise / reduction kernels in
//! `kernels/tenyak_ops.cu`.
//!
//! All tensor arguments are raw device pointers in the engine's convention:
//! row-major bf16 unless stated otherwise. Dimensions are passed explicitly so
//! the caller cannot silently disagree with the kernel about a shape.

use std::os::raw::{c_int, c_void};

use crate::{CudaResult, Stream};

extern "C" {
    fn ty_rmsnorm(
        x: *const c_void,
        w: *const c_void,
        out: *mut c_void,
        rows: c_int,
        dim: c_int,
        eps: f32,
        add_one: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_rmsnorm_grouped(
        x: *const c_void,
        w: *const c_void,
        out: *mut c_void,
        rows: c_int,
        dim: c_int,
        group: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_silu_scale(x: *mut c_void, n: usize, scale: f32, stream: *mut c_void) -> c_int;
    fn ty_sigmoid(x: *mut c_void, n: usize, stream: *mut c_void) -> c_int;
    fn ty_sigmoid_scale(
        x: *const c_void,
        out: *mut c_void,
        n: usize,
        scale: f32,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_mul(a: *const c_void, b: *const c_void, out: *mut c_void, n: usize, stream: *mut c_void) -> c_int;
    fn ty_add(a: *const c_void, b: *const c_void, out: *mut c_void, n: usize, stream: *mut c_void) -> c_int;
    fn ty_gather_rows(
        table: *const c_void,
        idx: *const c_void,
        out: *mut c_void,
        rows: c_int,
        dim: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_repeat_streams(
        x: *const c_void,
        out: *mut c_void,
        rows: c_int,
        dim: c_int,
        hc: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_hc_mix_reduce_sigmoid(
        w: *const c_void,
        normed: *const c_void,
        out: *mut c_void,
        rows: c_int,
        dim: c_int,
        hc: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_hc_mix_reduce(
        w: *const c_void,
        normed: *const c_void,
        out: *mut c_void,
        rows: c_int,
        dim: c_int,
        hc: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_hc_stats(x: *const c_void, inv: *mut f32, rows: c_int, h: c_int, hc: c_int, eps: f32, stream: *mut c_void) -> c_int;
    fn ty_hc_post_stats(
        hyper: *const c_void,
        block_out: *const c_void,
        inj: *const c_void,
        out: *mut c_void,
        inv: *mut f32,
        rows: c_int,
        h: c_int,
        hc: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_hc_fused_ok(h: c_int, hc: c_int, lowr: c_int) -> c_int;
    fn ty_hc_small_ok(t: c_int, h: c_int, hc: c_int, lowr: c_int) -> c_int;
    fn ty_hc_fused_small(
        x: *const c_void,
        w_norm: *const c_void,
        w_down: *const c_void,
        w_up: *const c_void,
        w_inj: *const c_void,
        low: *mut c_void,
        mixed: *mut c_void,
        inj: *mut c_void,
        inv: *mut f32,
        inv_ready: c_int,
        t: c_int,
        h: c_int,
        hc: c_int,
        lowr: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_hc_fused(
        x: *const c_void,
        inv: *const f32,
        w_norm: *const c_void,
        w_down: *const c_void,
        w_up: *const c_void,
        w_inj: *const c_void,
        low: *mut c_void,
        mixed: *mut c_void,
        inj: *mut c_void,
        t: c_int,
        h: c_int,
        hc: c_int,
        lowr: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_hc_post(
        hyper: *const c_void,
        block_out: *const c_void,
        inj: *const c_void,
        out: *mut c_void,
        rows: c_int,
        dim: c_int,
        hc: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_causal_conv1d(
        x: *const c_void,
        w: *const c_void,
        state: *mut c_void,
        out: *mut c_void,
        t: c_int,
        c: c_int,
        k: c_int,
        silu: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_causal_conv1d_slots(
        x: *const c_void,
        w: *const c_void,
        state_base: *mut c_void,
        group_start: *const c_int,
        group_slot: *const c_int,
        out: *mut c_void,
        t: c_int,
        c: c_int,
        k: c_int,
        silu: c_int,
        n_groups: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_silu_mul(
        a: *const c_void,
        b: *const c_void,
        out: *mut c_void,
        n: usize,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_scale(x: *mut c_void, n: usize, scale: f32, stream: *mut c_void) -> c_int;
    fn ty_argmax(
        x: *const c_void,
        out_idx: *mut c_int,
        out_val: *mut c_void,
        rows: c_int,
        cols: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_norm_gated(
        x: *const c_void,
        w: *const c_void,
        gate: *const c_void,
        out: *mut c_void,
        rows: c_int,
        dim: c_int,
        eps: f32,
        activation: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_ple_gate(
        key: *const c_void,
        query: *const c_void,
        value: *const c_void,
        out: *mut c_void,
        rows: c_int,
        hc: c_int,
        dim: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_causal_conv1d_dilated(
        x: *const c_void,
        w: *const c_void,
        state: *mut c_void,
        out: *mut c_void,
        t: c_int,
        c: c_int,
        k: c_int,
        d: c_int,
        silu: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_causal_conv1d_dilated_slots(
        x: *const c_void,
        w: *const c_void,
        state_base: *mut c_void,
        group_start: *const c_int,
        group_slot: *const c_int,
        out: *mut c_void,
        t: c_int,
        c: c_int,
        k: c_int,
        d: c_int,
        silu: c_int,
        n_groups: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_conv1d_split3(
        x: *const c_void,
        w: *const c_void,
        state_base: *mut c_void,
        group_start: *const c_int,
        group_slot: *const c_int,
        a: *mut c_void,
        b: *mut c_void,
        c: *mut c_void,
        t: c_int,
        d0: c_int,
        d1: c_int,
        d2: c_int,
        k: c_int,
        silu: c_int,
        n_groups: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_split_cols3(
        x: *const c_void,
        a: *mut c_void,
        b: *mut c_void,
        c: *mut c_void,
        rows: c_int,
        d0: c_int,
        d1: c_int,
        d2: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_split_halves(
        x: *const c_void,
        a: *mut c_void,
        b: *mut c_void,
        rows: c_int,
        heads: c_int,
        dim: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_mul_row_scalar(
        a: *const c_void,
        b: *const c_void,
        out: *mut c_void,
        rows: c_int,
        cols: c_int,
        stream: *mut c_void,
    ) -> c_int;

    fn ty_rope_partial(
        x: *const c_void,
        cos_tab: *const f32,
        sin_tab: *const f32,
        pos: *const c_int,
        out: *mut c_void,
        rows: c_int,
        heads: c_int,
        dim: c_int,
        rotary_dim: c_int,
        stream: *mut c_void,
    ) -> c_int;
}

fn check(rc: c_int) -> CudaResult<()> {
    if rc != 0 {
        return Err(rc);
    }
    Ok(())
}

/// `out = x * rsqrt(mean(x^2) + eps) * (add_one ? 1 + w : w)` over `[rows, dim]`.
///
/// Qwen4 uses two flavours: `Qwen4MoeTextRMSNorm` scales by `1 + w`
/// (`add_one = true`), while the gated norm inside the DeltaNet scales by `w`
/// directly.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm(
    s: &Stream,
    x: *const c_void,
    w: *const c_void,
    out: *mut c_void,
    rows: usize,
    dim: usize,
    eps: f32,
    add_one: bool,
) -> CudaResult<()> {
    check(unsafe {
        ty_rmsnorm(
            x,
            w,
            out,
            rows as c_int,
            dim as c_int,
            eps,
            add_one as c_int,
            s.as_ptr(),
        )
    })
}

/// RMSNorm applied independently to each `group`-sized block of a row, always
/// scaling by `1 + w`. Used by the hyper-connection norm, where a row of
/// `hc_count * hidden` is normalised per stream.
#[allow(clippy::too_many_arguments)]
pub fn rmsnorm_grouped(
    s: &Stream,
    x: *const c_void,
    w: *const c_void,
    out: *mut c_void,
    rows: usize,
    dim: usize,
    group: usize,
    eps: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_rmsnorm_grouped(
            x,
            w,
            out,
            rows as c_int,
            dim as c_int,
            group as c_int,
            eps,
            s.as_ptr(),
        )
    })
}

/// In-place `x = silu(x * scale)`.
pub fn silu_scale(s: &Stream, x: *mut c_void, n: usize, scale: f32) -> CudaResult<()> {
    check(unsafe { ty_silu_scale(x, n, scale, s.as_ptr()) })
}

/// In-place `x = sigmoid(x)`.
pub fn sigmoid(s: &Stream, x: *mut c_void, n: usize) -> CudaResult<()> {
    check(unsafe { ty_sigmoid(x, n, s.as_ptr()) })
}

/// `out = scale * sigmoid(x)`. The hyper-connection injection weights use
/// `scale = 2`.
pub fn sigmoid_scale(
    s: &Stream,
    x: *const c_void,
    out: *mut c_void,
    n: usize,
    scale: f32,
) -> CudaResult<()> {
    check(unsafe { ty_sigmoid_scale(x, out, n, scale, s.as_ptr()) })
}

pub fn mul(
    s: &Stream,
    a: *const c_void,
    b: *const c_void,
    out: *mut c_void,
    n: usize,
) -> CudaResult<()> {
    check(unsafe { ty_mul(a, b, out, n, s.as_ptr()) })
}

pub fn add(
    s: &Stream,
    a: *const c_void,
    b: *const c_void,
    out: *mut c_void,
    n: usize,
) -> CudaResult<()> {
    check(unsafe { ty_add(a, b, out, n, s.as_ptr()) })
}

/// `out[r, :] = table[idx[r], :]`, with `idx` an `int32[rows]` device array.
pub fn gather_rows(
    s: &Stream,
    table: *const c_void,
    idx: *const c_void,
    out: *mut c_void,
    rows: usize,
    dim: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_gather_rows(table, idx, out, rows as c_int, dim as c_int, s.as_ptr())
    })
}

/// `[rows, dim]` -> `[rows, hc * dim]`, every stream a copy of the input.
pub fn repeat_streams(
    s: &Stream,
    x: *const c_void,
    out: *mut c_void,
    rows: usize,
    dim: usize,
    hc: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_repeat_streams(x, out, rows as c_int, dim as c_int, hc as c_int, s.as_ptr())
    })
}

/// `mixed[t, h] = mean_c( w[t, c, h] * normed[t, c, h] )` — the hyper-connection
/// input mix, where `w` and `normed` are `[rows, hc, dim]`.
pub fn hc_mix_reduce_sigmoid(
    s: &Stream,
    w: *const c_void,
    normed: *const c_void,
    out: *mut c_void,
    rows: usize,
    dim: usize,
    hc: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_hc_mix_reduce_sigmoid(
            w,
            normed,
            out,
            rows as c_int,
            dim as c_int,
            hc as c_int,
            s.as_ptr(),
        )
    })
}

pub fn hc_mix_reduce(
    s: &Stream,
    w: *const c_void,
    normed: *const c_void,
    out: *mut c_void,
    rows: usize,
    dim: usize,
    hc: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_hc_mix_reduce(w, normed, out, rows as c_int, dim as c_int, hc as c_int, s.as_ptr())
    })
}

/// `out[t, c, h] = hyper[t, c, h] + block_out[t, h] * inj[t, c]` — the residual
/// write-back after a block, with `inj` the per-stream injection weights.
pub fn hc_post(
    s: &Stream,
    hyper: *const c_void,
    block_out: *const c_void,
    inj: *const c_void,
    out: *mut c_void,
    rows: usize,
    dim: usize,
    hc: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_hc_post(
            hyper,
            block_out,
            inj,
            out,
            rows as c_int,
            dim as c_int,
            hc as c_int,
            s.as_ptr(),
        )
    })
}

/// Depthwise causal conv1d over `[T, C]` with kernel `K`, left-padded from
/// `state` (`[C, K-1]`, oldest first) and updating it in place.
#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d(
    s: &Stream,
    x: *const c_void,
    w: *const c_void,
    state: *mut c_void,
    out: *mut c_void,
    t: usize,
    c: usize,
    k: usize,
    silu: bool,
) -> CudaResult<()> {
    check(unsafe {
        ty_causal_conv1d(
            x,
            w,
            state,
            out,
            t as c_int,
            c as c_int,
            k as c_int,
            silu as c_int,
            s.as_ptr(),
        )
    })
}

/// Batched [`causal_conv1d`]: the `t` rows belong to `n_groups` sequences whose
/// rows are contiguous.  `group_start[g]` is the first row of group `g` and
/// `group_slot[g]` its slot; `state_base` is one layer's `[slots, C, K-1]` state
/// array, indexed by slot.
///
/// This is what lets a multi-stream decode step run one conv launch per layer
/// instead of one per stream.
#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d_slots(
    s: &Stream,
    x: *const c_void,
    w: *const c_void,
    state_base: *mut c_void,
    group_start: *const i32,
    group_slot: *const i32,
    out: *mut c_void,
    t: usize,
    c: usize,
    k: usize,
    silu: bool,
    n_groups: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_causal_conv1d_slots(
            x,
            w,
            state_base,
            group_start,
            group_slot,
            out,
            t as c_int,
            c as c_int,
            k as c_int,
            silu as c_int,
            n_groups as c_int,
            s.as_ptr(),
        )
    })
}

/// [`causal_conv1d_slots`] fused with [`split_cols3`]: the conv output goes
/// straight into the three column blocks `a | b | c` (widths `d0, d1, d2`),
/// `x` is left untouched, and the slot conv states are advanced.  Time-tiled,
/// so a long prefill segment runs in parallel; bit-identical to the
/// sequential kernel.
#[allow(clippy::too_many_arguments)]
pub fn conv1d_split3(
    s: &Stream,
    x: *const c_void,
    w: *const c_void,
    state_base: *mut c_void,
    group_start: *const i32,
    group_slot: *const i32,
    a: *mut c_void,
    b: *mut c_void,
    c: *mut c_void,
    t: usize,
    d0: usize,
    d1: usize,
    d2: usize,
    k: usize,
    silu: bool,
    n_groups: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_conv1d_split3(
            x, w, state_base, group_start, group_slot, a, b, c,
            t as c_int, d0 as c_int, d1 as c_int, d2 as c_int, k as c_int,
            silu as c_int, n_groups as c_int, s.as_ptr(),
        )
    })
}

/// `out = silu(a) * b`.
pub fn silu_mul(
    s: &Stream,
    a: *const c_void,
    b: *const c_void,
    out: *mut c_void,
    n: usize,
) -> CudaResult<()> {
    check(unsafe { ty_silu_mul(a, b, out, n, s.as_ptr()) })
}

/// In-place `x *= scale`.
pub fn scale(s: &Stream, x: *mut c_void, n: usize, scale: f32) -> CudaResult<()> {
    check(unsafe { ty_scale(x, n, scale, s.as_ptr()) })
}

/// Row-wise argmax over `[rows, cols]` bf16, ties to the lowest column.
/// `out_idx` is `int32[rows]`; pass null for `out_val` if the value is not
/// needed.
pub fn argmax(
    s: &Stream,
    x: *const c_void,
    out_idx: *mut i32,
    out_val: *mut c_void,
    rows: usize,
    cols: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_argmax(
            x,
            out_idx,
            out_val,
            rows as c_int,
            cols as c_int,
            s.as_ptr(),
        )
    })
}

/// PLE gate: `key` and `query` are `[rows, hc, dim]`, `value` is
/// `[rows, dim]`, `out` is `[rows, hc, dim]`.
///
/// `gate = sum_h(key*query)/sqrt(dim)`, then `sqrt(clamp(|gate|,1e-6))*sign(gate)`,
/// then `out = sigmoid(gate) * value` broadcast over the stream axis.
pub fn ple_gate(
    s: &Stream,
    key: *const c_void,
    query: *const c_void,
    value: *const c_void,
    out: *mut c_void,
    rows: usize,
    hc: usize,
    dim: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_ple_gate(
            key,
            query,
            value,
            out,
            rows as c_int,
            hc as c_int,
            dim as c_int,
            s.as_ptr(),
        )
    })
}

/// Dilated depthwise causal conv1d over `[T, C]`, kernel `K`, dilation `D`,
/// silu, with a `[C, (K-1)*D]` state (oldest first) updated in place.
#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d_dilated(
    s: &Stream,
    x: *const c_void,
    w: *const c_void,
    state: *mut c_void,
    out: *mut c_void,
    t: usize,
    c: usize,
    k: usize,
    d: usize,
    silu: bool,
) -> CudaResult<()> {
    check(unsafe {
        ty_causal_conv1d_dilated(
            x,
            w,
            state,
            out,
            t as c_int,
            c as c_int,
            k as c_int,
            d as c_int,
            silu as c_int,
            s.as_ptr(),
        )
    })
}

/// Batched [`causal_conv1d_dilated`]; `state_base` is one layer's
/// `[slots, C, (K-1)*D]` state array, indexed by slot.  See
/// [`causal_conv1d_slots`] for the grouping contract.
#[allow(clippy::too_many_arguments)]
pub fn causal_conv1d_dilated_slots(
    s: &Stream,
    x: *const c_void,
    w: *const c_void,
    state_base: *mut c_void,
    group_start: *const i32,
    group_slot: *const i32,
    out: *mut c_void,
    t: usize,
    c: usize,
    k: usize,
    d: usize,
    silu: bool,
    n_groups: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_causal_conv1d_dilated_slots(
            x,
            w,
            state_base,
            group_start,
            group_slot,
            out,
            t as c_int,
            c as c_int,
            k as c_int,
            d as c_int,
            silu as c_int,
            n_groups as c_int,
            s.as_ptr(),
        )
    })
}

/// Partial RoPE with the `rotate_half` convention, per head.
///
/// `x` and `out` are `[rows, heads, dim]` bf16; `cos_tab`/`sin_tab` are fp32
/// `[max_pos, rotary_dim]`; `pos` is `int32[rows]`. The first `rotary_dim`
/// dims are rotated, the rest copied through.
#[allow(clippy::too_many_arguments)]
pub fn rope_partial(
    s: &Stream,
    x: *const c_void,
    cos_tab: *const f32,
    sin_tab: *const f32,
    pos: *const i32,
    out: *mut c_void,
    rows: usize,
    heads: usize,
    dim: usize,
    rotary_dim: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_rope_partial(
            x,
            cos_tab,
            sin_tab,
            pos,
            out,
            rows as c_int,
            heads as c_int,
            dim as c_int,
            rotary_dim as c_int,
            s.as_ptr(),
        )
    })
}

/// Split `[rows, heads, 2*dim]` into the first and second `dim` of every head.
/// `q_proj` uses this to separate the query from the sigmoid gate.
pub fn split_halves(
    s: &Stream,
    x: *const c_void,
    a: *mut c_void,
    b: *mut c_void,
    rows: usize,
    heads: usize,
    dim: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_split_halves(
            x,
            a,
            b,
            rows as c_int,
            heads as c_int,
            dim as c_int,
            s.as_ptr(),
        )
    })
}

/// `out[r, c] = a[r, c] * b[r]`, with `b` broadcast across the row. Used for
/// the shared expert's sigmoid gate, which is one scalar per token.
pub fn mul_row_scalar(
    s: &Stream,
    a: *const c_void,
    b: *const c_void,
    out: *mut c_void,
    rows: usize,
    cols: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_mul_row_scalar(a, b, out, rows as c_int, cols as c_int, s.as_ptr())
    })
}

/// Copy three column ranges out of `[rows, d0+d1+d2]`.
#[allow(clippy::too_many_arguments)]
pub fn split_cols3(
    s: &Stream,
    x: *const c_void,
    a: *mut c_void,
    b: *mut c_void,
    c: *mut c_void,
    rows: usize,
    d0: usize,
    d1: usize,
    d2: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_split_cols3(
            x, a, b, c, rows as c_int, d0 as c_int, d1 as c_int, d2 as c_int, s.as_ptr(),
        )
    })
}

/// Which activation the gated RMSNorm applies to its gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateActivation {
    Silu = 0,
    Sigmoid = 1,
}

impl GateActivation {
    /// Map the config's `output_gate_type` / `hidden_act` string.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "silu" | "swish" => Some(Self::Silu),
            "sigmoid" => Some(Self::Sigmoid),
            _ => None,
        }
    }
}

/// `Qwen4MoeTextRMSNormGated`: `out = act(gate) * (w * rmsnorm(x))`, with the
/// three bf16 roundings upstream performs.
#[allow(clippy::too_many_arguments)]
pub fn norm_gated(
    s: &Stream,
    x: *const c_void,
    w: *const c_void,
    gate: *const c_void,
    out: *mut c_void,
    rows: usize,
    dim: usize,
    eps: f32,
    activation: GateActivation,
) -> CudaResult<()> {
    check(unsafe {
        ty_norm_gated(
            x,
            w,
            gate,
            out,
            rows as c_int,
            dim as c_int,
            eps,
            activation as c_int,
            s.as_ptr(),
        )
    })
}

/// `inv[r, c] = rsqrt(mean(x[r, c, :]^2) + eps)` for `x` `[rows, hc, h]`; `inv`
/// is fp32 `[rows, hc]`.  The input of [`hc_fused`].
pub fn hc_stats(s: &Stream, x: *const c_void, inv: *mut f32, rows: usize, h: usize, hc: usize, eps: f32) -> CudaResult<()> {
    check(unsafe { ty_hc_stats(x, inv, rows as c_int, h as c_int, hc as c_int, eps, s.as_ptr()) })
}

/// [`hc_post`] that also writes the per-stream inverse RMS of what it stores
/// (for the next [`hc_fused`]); `inv` may be null.
#[allow(clippy::too_many_arguments)]
pub fn hc_post_stats(
    s: &Stream,
    hyper: *const c_void,
    block_out: *const c_void,
    inj: *const c_void,
    out: *mut c_void,
    inv: *mut f32,
    rows: usize,
    h: usize,
    hc: usize,
    eps: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_hc_post_stats(hyper, block_out, inj, out, inv, rows as c_int, h as c_int, hc as c_int, eps, s.as_ptr())
    })
}

/// Whether [`hc_fused`] handles these dimensions.
pub fn hc_fused_ok(h: usize, hc: usize, lowr: usize) -> bool {
    unsafe { ty_hc_fused_ok(h as c_int, hc as c_int, lowr as c_int) != 0 }
}

/// The whole hyper-connection mix (`kernels/tenyak_hc.cu`) from `x`
/// `[t, hc*h]` and its [`hc_stats`]: writes `low` `[t, lowr]`, `mixed`
/// `[t, h]` and, when `w_inj` is non-null, `inj` `[t, hc]`.
#[allow(clippy::too_many_arguments)]
pub fn hc_fused(
    s: &Stream,
    x: *const c_void,
    inv: *const f32,
    w_norm: *const c_void,
    w_down: *const c_void,
    w_up: *const c_void,
    w_inj: *const c_void,
    low: *mut c_void,
    mixed: *mut c_void,
    inj: *mut c_void,
    t: usize,
    h: usize,
    hc: usize,
    lowr: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_hc_fused(x, inv, w_norm, w_down, w_up, w_inj, low, mixed, inj, t as c_int, h as c_int, hc as c_int, lowr as c_int, s.as_ptr())
    })
}

/// Whether [`hc_fused_small`] handles a `t`-row call.
pub fn hc_small_ok(t: usize, h: usize, hc: usize, lowr: usize) -> bool {
    unsafe { ty_hc_small_ok(t as c_int, h as c_int, hc as c_int, lowr as c_int) != 0 }
}

/// The hyper-connection mix for decode-sized calls (`t <= 8`): two
/// weight-streaming kernels that compute the per-stream RMS themselves.  `inv`
/// is fp32 `[t, hc]` scratch.
#[allow(clippy::too_many_arguments)]
pub fn hc_fused_small(
    s: &Stream,
    x: *const c_void,
    w_norm: *const c_void,
    w_down: *const c_void,
    w_up: *const c_void,
    w_inj: *const c_void,
    low: *mut c_void,
    mixed: *mut c_void,
    inj: *mut c_void,
    inv: *mut f32,
    inv_ready: bool,
    t: usize,
    h: usize,
    hc: usize,
    lowr: usize,
    eps: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_hc_fused_small(
            x, w_norm, w_down, w_up, w_inj, low, mixed, inj, inv, inv_ready as c_int, t as c_int, h as c_int, hc as c_int,
            lowr as c_int, eps, s.as_ptr(),
        )
    })
}
