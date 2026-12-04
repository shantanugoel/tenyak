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

use std::os::raw::c_void;

use tenyak_cuda::{ops, Lt, Stream};
use tenyak_model::ModelStore;

use crate::weights::HcWeights;

#[allow(clippy::too_many_arguments)]
pub fn hyper_connection(
    lt: &Lt,
    s: &Stream,
    store: &ModelStore,
    hc: &HcWeights,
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
) -> Result<(), String> {
    let w_norm = store.device_ptr(hc.norm)?;
    let w_down = store.device_ptr(hc.down)?;
    let w_up = store.device_ptr(hc.up)?;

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
        let w_inj = store.device_ptr(inject)?;
        lt.gemm_bf16_raw(s, normed as *const c_void, w_inj as *const c_void, inj, t, hc_count, hdim)
            .map_err(|e| format!("hc inject: {e}"))?;
        ops::scale(s, inj, t * hc_count, 1.0 / hc_count as f32)
            .map_err(|e| format!("hc inject scale: {e}"))?;
        ops::sigmoid_scale(s, inj as *const c_void, inj, t * hc_count, 2.0)
            .map_err(|e| format!("hc inject sigmoid: {e}"))?;
    }
    Ok(())
}
