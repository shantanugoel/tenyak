//! Validates the PLE layer kernels, including the full layer composition
//! (norms -> gate -> norm -> dilated conv -> residual add) against a CPU
//! transcription of `Qwen4MoeTextPLELayer.forward`.
//!
//! Run with: ./target/release/pletest

use std::os::raw::c_void;

use tenyak_cuda::ops;
use tenyak_cuda::testutil::{compare, download, round_bf16, silu, upload, Rng};
use tenyak_cuda::{DeviceBuf, Stream};

fn grouped_rmsnorm_ref(x: &[f32], w: &[f32], rows: usize, dim: usize, group: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; rows * dim];
    for r in 0..rows {
        for g in 0..dim / group {
            let base = r * dim + g * group;
            let mean = x[base..base + group].iter().map(|v| v * v).sum::<f32>() / group as f32;
            let inv = 1.0 / (mean + eps).sqrt();
            for i in 0..group {
                out[base + i] = x[base + i] * inv * (1.0 + w[g * group + i]);
            }
        }
    }
    round_bf16(&out)
}

fn dilated_conv_ref(
    x: &[f32],
    w: &[f32],
    state: &[f32],
    t: usize,
    c: usize,
    k: usize,
    d: usize,
) -> (Vec<f32>, Vec<f32>) {
    let l = (k - 1) * d;
    let mut out = vec![0f32; t * c];
    let mut new_state = vec![0f32; c * l];
    for ch in 0..c {
        // history oldest-first: the L state values, then this call's tokens
        let mut hist = vec![0f32; l + t];
        for i in 0..l {
            hist[i] = state[ch * l + i];
        }
        for i in 0..t {
            hist[l + i] = x[i * c + ch];
        }
        for i in 0..t {
            let mut acc = 0f32;
            for j in 0..k {
                acc += w[ch * k + j] * hist[i + j * d];
            }
            out[i * c + ch] = silu(acc);
        }
        for i in 0..l {
            new_state[ch * l + i] = hist[t + i];
        }
    }
    (round_bf16(&out), new_state)
}

/// CPU transcription of the PLE layer, minus the two projections (the caller
/// supplies their outputs directly) and minus the n-gram gather.
#[allow(clippy::too_many_arguments)]
fn ple_ref(
    key_raw: &[f32],
    value: &[f32],
    hidden: &[f32],
    w_key_norm: &[f32],
    w_query_norm: &[f32],
    w_conv_norm: &[f32],
    conv_w: &[f32],
    conv_state: &[f32],
    t: usize,
    hc: usize,
    dim: usize,
    k: usize,
    d: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let hdim = hc * dim;
    let key_normed = grouped_rmsnorm_ref(key_raw, w_key_norm, t, hdim, dim, eps);
    let query_normed = grouped_rmsnorm_ref(hidden, w_query_norm, t, hdim, dim, eps);

    let mut gated = vec![0f32; t * hdim];
    for r in 0..t {
        for c in 0..hc {
            let base = r * hdim + c * dim;
            let dot: f32 = (0..dim)
                .map(|i| key_normed[base + i] * query_normed[base + i])
                .sum();
            let g0 = dot / (dim as f32).sqrt();
            let mag = g0.abs().max(1e-6);
            let sgn = if g0 > 0.0 {
                1.0
            } else if g0 < 0.0 {
                -1.0
            } else {
                0.0
            };
            let g = mag.sqrt() * sgn;
            let sig = 1.0 / (1.0 + (-g).exp());
            for i in 0..dim {
                gated[base + i] = sig * value[r * dim + i];
            }
        }
    }
    let gated = round_bf16(&gated);
    let gated_normed = grouped_rmsnorm_ref(&gated, w_conv_norm, t, hdim, dim, eps);
    let (conv_out, new_state) = dilated_conv_ref(&gated_normed, conv_w, conv_state, t, hdim, k, d);
    let out: Vec<f32> = gated.iter().zip(&conv_out).map(|(a, b)| a + b).collect();
    (round_bf16(&out), new_state)
}

struct Case {
    name: &'static str,
    t: usize,
    hc: usize,
    dim: usize,
    k: usize,
    d: usize,
}

fn run_case(case: &Case, rng: &mut Rng, s: &Stream) -> bool {
    let Case { t, hc, dim, k, d, .. } = *case;
    let hdim = hc * dim;
    let l = (k - 1) * d;
    let eps = 1e-6f32;

    let key_raw = round_bf16(&rng.vec(t * hdim));
    let value = round_bf16(&rng.vec(t * dim));
    let hidden = round_bf16(&rng.vec(t * hdim));
    let w_key_norm = round_bf16(&rng.vec(hdim));
    let w_query_norm = round_bf16(&rng.vec(hdim));
    let w_conv_norm = round_bf16(&rng.vec(hdim));
    let conv_w = round_bf16(&rng.vec(hdim * k));
    let state0 = round_bf16(&rng.vec(hdim * l));

    let (dkey, dval, dhid) = (upload(&key_raw), upload(&value), upload(&hidden));
    let (dwkey, dwq, dwc) = (upload(&w_key_norm), upload(&w_query_norm), upload(&w_conv_norm));
    let dconvw = upload(&conv_w);
    let dstate = upload(&state0);
    let dkey_n = DeviceBuf::new(t * hdim * 2).unwrap();
    let dq_n = DeviceBuf::new(t * hdim * 2).unwrap();
    let dgated = DeviceBuf::new(t * hdim * 2).unwrap();
    let dgated_n = DeviceBuf::new(t * hdim * 2).unwrap();
    let dconv = DeviceBuf::new(t * hdim * 2).unwrap();
    let dout = DeviceBuf::new(t * hdim * 2).unwrap();

    ops::rmsnorm_grouped(&s, dkey.as_ptr() as *const c_void, dwkey.as_ptr() as *const c_void, dkey_n.as_ptr(), t, hdim, dim, eps).unwrap();
    ops::rmsnorm_grouped(&s, dhid.as_ptr() as *const c_void, dwq.as_ptr() as *const c_void, dq_n.as_ptr(), t, hdim, dim, eps).unwrap();
    ops::ple_gate(
        &s,
        dkey_n.as_ptr() as *const c_void,
        dq_n.as_ptr() as *const c_void,
        dval.as_ptr() as *const c_void,
        dgated.as_ptr(),
        t,
        hc,
        dim,
    )
    .unwrap();
    ops::rmsnorm_grouped(&s, dgated.as_ptr() as *const c_void, dwc.as_ptr() as *const c_void, dgated_n.as_ptr(), t, hdim, dim, eps).unwrap();
    ops::causal_conv1d_dilated(
        &s,
        dgated_n.as_ptr() as *const c_void,
        dconvw.as_ptr() as *const c_void,
        dstate.as_ptr(),
        dconv.as_ptr(),
        t,
        hdim,
        k,
        d,
        true,
    )
    .unwrap();
    ops::add(&s, dgated.as_ptr() as *const c_void, dconv.as_ptr() as *const c_void, dout.as_ptr(), t * hdim).unwrap();
    s.sync().unwrap();

    let (want, want_state) = ple_ref(
        &key_raw, &value, &hidden, &w_key_norm, &w_query_norm, &w_conv_norm, &conv_w, &state0, t, hc, dim, k, d, eps,
    );
    let ok_out = compare(case.name, &download(&dout, t * hdim), &want);
    let ok_state = compare(&format!("{} (state)", case.name), &download(&dstate, hdim * l), &want_state);
    ok_out && ok_state
}

fn main() {
    let s = Stream::new().expect("stream");
    let mut rng = Rng(0xC0FF_EE11);
    let cases = [
        Case { name: "ple decode t=1", t: 1, hc: 4, dim: 2048, k: 4, d: 3 },
        Case { name: "ple prefill t=37", t: 37, hc: 4, dim: 2048, k: 4, d: 3 },
        Case { name: "ple small t=9", t: 9, hc: 2, dim: 256, k: 4, d: 3 },
        Case { name: "ple short t=2 (state<1 step)", t: 2, hc: 2, dim: 256, k: 4, d: 3 },
    ];
    let mut ok = true;
    for c in &cases {
        ok &= run_case(c, &mut rng, &s);
    }

    // State carry-over: 20 tokens then 15 must equal one call of 35.
    {
        let (hc, dim, k, d) = (2usize, 256usize, 4usize, 3usize);
        let hdim = hc * dim;
        let l = (k - 1) * d;
        let eps = 1e-6f32;
        let total = 35usize;
        let key_raw = round_bf16(&rng.vec(total * hdim));
        let value = round_bf16(&rng.vec(total * dim));
        let hidden = round_bf16(&rng.vec(total * hdim));
        let w_key_norm = round_bf16(&rng.vec(hdim));
        let w_query_norm = round_bf16(&rng.vec(hdim));
        let w_conv_norm = round_bf16(&rng.vec(hdim));
        let conv_w = round_bf16(&rng.vec(hdim * k));
        let state0 = round_bf16(&rng.vec(hdim * l));

        let (want, _) = ple_ref(
            &key_raw, &value, &hidden, &w_key_norm, &w_query_norm, &w_conv_norm, &conv_w, &state0, total, hc, dim, k, d, eps,
        );

        let (dkey, dval, dhid) = (upload(&key_raw), upload(&value), upload(&hidden));
        let (dwkey, dwq, dwc) = (upload(&w_key_norm), upload(&w_query_norm), upload(&w_conv_norm));
        let dconvw = upload(&conv_w);
        let dstate = upload(&state0);
        let dkey_n = DeviceBuf::new(total * hdim * 2).unwrap();
        let dq_n = DeviceBuf::new(total * hdim * 2).unwrap();
        let dgated = DeviceBuf::new(total * hdim * 2).unwrap();
        let dgated_n = DeviceBuf::new(total * hdim * 2).unwrap();
        let dconv = DeviceBuf::new(total * hdim * 2).unwrap();
        let dout = DeviceBuf::new(total * hdim * 2).unwrap();

        let mut got = Vec::new();
        let mut done = 0usize;
        for step in [20usize, 15] {
            let t = step;
            let off = done;
            // slice the device buffers by offsetting the pointers
            let b = |buf: &DeviceBuf, row: usize| unsafe { (buf.as_ptr() as *mut u8).add(row * hdim * 2) as *mut c_void };
            let bh = |buf: &DeviceBuf, row: usize| unsafe { (buf.as_ptr() as *mut u8).add(row * dim * 2) as *mut c_void };
            ops::rmsnorm_grouped(&s, b(&dkey, off) as *const c_void, dwkey.as_ptr() as *const c_void, b(&dkey_n, off), t, hdim, dim, eps).unwrap();
            ops::rmsnorm_grouped(&s, b(&dhid, off) as *const c_void, dwq.as_ptr() as *const c_void, b(&dq_n, off), t, hdim, dim, eps).unwrap();
            ops::ple_gate(&s, b(&dkey_n, off) as *const c_void, b(&dq_n, off) as *const c_void, bh(&dval, off) as *const c_void, b(&dgated, off), t, hc, dim).unwrap();
            ops::rmsnorm_grouped(&s, b(&dgated, off) as *const c_void, dwc.as_ptr() as *const c_void, b(&dgated_n, off), t, hdim, dim, eps).unwrap();
            ops::causal_conv1d_dilated(&s, b(&dgated_n, off) as *const c_void, dconvw.as_ptr() as *const c_void, dstate.as_ptr(), b(&dconv, off), t, hdim, k, d, true).unwrap();
            ops::add(&s, b(&dgated, off) as *const c_void, b(&dconv, off) as *const c_void, b(&dout, off), t * hdim).unwrap();
            s.sync().unwrap();
            got.extend(download(&dout, total * hdim)[off * hdim..(off + t) * hdim].to_vec());
            done += t;
        }
        ok &= compare("ple chunked 20+15 vs 35", &got, &want);
    }

    println!("\n{}", if ok { "all PLE checks passed" } else { "PLE CHECKS FAILED" });
    if !ok {
        std::process::exit(1);
    }
}
