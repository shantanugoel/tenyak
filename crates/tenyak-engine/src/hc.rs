//! Hyper-connection mix, as in `Qwen4MoeTextGatedResidual`.
//!
//! ```text
//! normed = grouped_rmsnorm(hyper, hc_norm)                  // per stream, 1 + w
//! low    = silu(down(normed) / hc_count)                   // [T, hc_lowrank]
//! mix_w  = sigmoid(up(low))                                 // [T, hc_count, hidden]
//! mixed  = mean_c(mix_w * normed)                           // [T, hidden]
//! inj    = 2 * sigmoid(inject(normed) / hc_count)           // [T, hc_count]
//! ```
//!
//! `inj` is only produced for the per-block hyper-connections; the final
//! `hyper_connection_mixer` has no `block_inject_weight`.
//!
//! For `T <= 16` (decode, MTP / DFlash2 verify) the mix runs as two weight-streaming kernels
//! ([`small`]); they read `down` and `up` from the lossless coded copy (#71,
//! [`crate::coded::CodedState::hc`]) once it is packed, which is the same bits from 0.758x the
//! bytes.
//! For `T >= TENYAK_HC_FUSED_MIN_T` (default 512) the whole mix runs as two
//! fused kernels (`kernels/tenyak_hc.cu`) that never materialise `normed` or
//! `mix_w`; they take the per-stream inverse RMS of `hidden`, which
//! [`post`] produces for free while it writes `hidden`.  `TENYAK_HC_FUSED=0`
//! restores the unfused path (whose `normed` / `mix_w` captures are useful when
//! bisecting against upstream).

use std::os::raw::c_void;
use std::sync::OnceLock;

use tenyak_cuda::coded::CodedMat;
use tenyak_cuda::{ops, Lt, Stream};
use tenyak_model::ModelStore;

use crate::weights::HcWeights;

/// Whether a `t`-row call takes the fused kernels.
pub fn fused(t: usize, h: usize, hc_count: usize, low: usize) -> bool {
    static CFG: OnceLock<(bool, usize)> = OnceLock::new();
    let (on, min_t) = *CFG.get_or_init(|| {
        let on = std::env::var("TENYAK_HC_FUSED").map(|v| v != "0").unwrap_or(true);
        let min_t = std::env::var("TENYAK_HC_FUSED_MIN_T").ok().and_then(|v| v.parse().ok()).unwrap_or(512);
        (on, min_t)
    });
    on && t >= min_t && ops::hc_fused_ok(h, hc_count, low)
}

/// Whether a `t`-row call takes the decode-sized kernels: `t <=
/// TENYAK_HC_SMALL_MAX_T` (default 16 = `ROW_INVARIANT_MAX_T`; 0 disables but is
/// refused while speculating; 1..15 are refused at start-up, see
/// [`crate::row_window`]).  Every row of a call goes through the same
/// arithmetic in these kernels whatever `t` is, so a speculative verify of up to
/// 16 rows computes each row bit-identically to a one-row decode step; the
/// unfused path rounds differently, and a verify through it can flip a
/// near-tie that plain decoding would not.
pub fn small(t: usize, h: usize, hc_count: usize, low: usize) -> bool {
    // a malformed value never gets here in an engine: `EngineOptions::resolve` refused it
    let max_t = crate::row_window::Knob::HcSmallMaxT.value().unwrap_or(crate::ROW_INVARIANT_MAX_T);
    t <= max_t && ops::hc_small_ok(t, h, hc_count, low)
}

/// `out = hidden + inj * block_out` per stream (`out` may alias `hidden`), and
/// when the next hyper-connection is fused, its per-stream inverse RMS.
/// Returns whether `inv` now holds the stats of `out`.
pub fn post(
    s: &Stream,
    hidden: *const c_void,
    block_out: *const c_void,
    inj: *const c_void,
    out: *mut c_void,
    inv: *mut f32,
    t: usize,
    h: usize,
    hc_count: usize,
    low: usize,
    eps: f32,
) -> Result<bool, String> {
    let want = fused(t, h, hc_count, low) || small(t, h, hc_count, low);
    ops::hc_post_stats(s, hidden, block_out, inj, out, if want { inv } else { std::ptr::null_mut() }, t, h, hc_count, eps)
        .map_err(|e| format!("hc post: {e}"))?;
    Ok(want)
}

/// The coded copies of a hyper-connection's `down` and `up` matrices (`None`: not packed, rejected,
/// or coding is off), as [`crate::coded::CodedState::hc`] returns them.
pub type HcCoded<'a> = (Option<&'a CodedMat>, Option<&'a CodedMat>);

/// The hyper-connection mix.  `inv` is fp32 `[t, hc_count]` scratch; when
/// `inv_ready` it already holds the stats of `hidden` (from [`post`]).  `coded` is read by the
/// decode-sized kernels only; every other path reads the raw matrices.
pub fn hyper_connection(
    lt: &Lt,
    s: &Stream,
    store: &ModelStore,
    hc: &HcWeights,
    coded: HcCoded<'_>,
    hidden: *const c_void,
    normed: *mut c_void,
    lowrank: *mut c_void,
    mix_w: *mut c_void,
    mixed: *mut c_void,
    inj: *mut c_void,
    t: usize,
    hdim: usize,
    h: usize,
    hc_count: usize,
    low: usize,
    eps: f32,
    inv: *mut f32,
    inv_ready: bool,
) -> Result<(), String> {
    let w_norm = store.device_ptr(hc.norm)?;
    let w_down = store.device_ptr(hc.down.data_id())?;
    let w_up = store.device_ptr(hc.up.data_id())?;
    if small(t, h, hc_count, low) {
        let w_inj = match hc.inject {
            Some(i) => store.device_ptr(i.data_id())? as *const c_void,
            None => std::ptr::null(),
        };
        return ops::hc_fused_small(
            s, hidden, w_norm as *const c_void, w_down as *const c_void, w_up as *const c_void,
            w_inj, coded.0, coded.1, lowrank, mixed, inj, inv, inv_ready, t, h, hc_count, low, eps,
        )
        .map_err(|e| format!("hc small: {e}"));
    }
    if fused(t, h, hc_count, low) {
        if !inv_ready {
            ops::hc_stats(s, hidden, inv, t, h, hc_count, eps).map_err(|e| format!("hc stats: {e}"))?;
        }
        let w_inj = match hc.inject {
            Some(i) => store.device_ptr(i.data_id())? as *const c_void,
            None => std::ptr::null(),
        };
        return ops::hc_fused(
            s, hidden, inv, w_norm as *const c_void, w_down as *const c_void, w_up as *const c_void,
            w_inj, lowrank, mixed, inj, t, h, hc_count, low,
        )
        .map_err(|e| format!("hc fused: {e}"));
    }

    ops::rmsnorm_grouped(s, hidden, w_norm as *const c_void, normed, t, hdim, h, eps)
        .map_err(|e| format!("hc norm: {e}"))?;
    lt.gemm_bf16_raw(s, normed as *const c_void, w_down as *const c_void, lowrank, t, low, hdim)
        .map_err(|e| format!("hc down: {e}"))?;
    ops::silu_scale(s, lowrank, t * low, 1.0 / hc_count as f32)
        .map_err(|e| format!("hc silu: {e}"))?;
    lt.gemm_bf16_raw(s, lowrank as *const c_void, w_up as *const c_void, mix_w, t, hdim, low)
        .map_err(|e| format!("hc up: {e}"))?;
    // Fused: the sigmoid and the stream reduction were two passes over
    // [T, hc_count * hidden], which at 80 calls per forward was ~5.4 GB of pure
    // elementwise traffic per 2048-token chunk -- about half the stage.
    ops::hc_mix_reduce_sigmoid(s, mix_w as *const c_void, normed as *const c_void, mixed, t, h, hc_count)
        .map_err(|e| format!("hc mix+sigmoid: {e}"))?;
    if let Some(inject) = hc.inject {
        let w_inj = store.device_ptr(inject.data_id())?;
        lt.gemm_bf16_raw(s, normed as *const c_void, w_inj as *const c_void, inj, t, hc_count, hdim)
            .map_err(|e| format!("hc inject: {e}"))?;
        ops::scale(s, inj, t * hc_count, 1.0 / hc_count as f32)
            .map_err(|e| format!("hc inject scale: {e}"))?;
        ops::sigmoid_scale(s, inj as *const c_void, inj, t * hc_count, 2.0)
            .map_err(|e| format!("hc inject sigmoid: {e}"))?;
    }
    Ok(())
}
