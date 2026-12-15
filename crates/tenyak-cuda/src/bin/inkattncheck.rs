//! Kernel-level check of Inkling's loop-state kernels, bit for bit (#66, Fix A).
//!
//! `k_attn_res`, `k_cross_pass_msgs_layer` and `k_msg_gate_prep` were rewritten to batch their
//! block reductions (up to 23 serial `block_sum`s became 3 rounds) and to keep their per-thread
//! arrays in registers.  The rewrite must not move a bit: every value keeps `block_sum`'s tree and
//! every thread its accumulation order.  The original kernels are still in the binary
//! (`LoopKernel::Reference`); this runs both on the same inputs and demands identical output
//! bit patterns, NaN payloads and unwritten elements included.
//!
//! Cases (and 512 rows of `msg_gate_prep`, whose bf16 output shows few differences): T in {1, 2, 8, 16, 37}; H in {2304 (Inkling), 256, 2432 (one row element past 9 per
//! thread), 64, 4352 (past the batched kernels' 10 per thread: the reference kernel runs)};
//! every num_blocks 0..=4 and num_q 1..=4 (the batched kernel covers 1 and 3), a bf16 or f32
//! partial, a fused-norm output or not (`attn_res`); has_b, a bf16 or f32 partial and layer 0 / 3
//! (`cross_pass_msgs_layer`); `msg_gate_prep`.  Data: uniform, magnitudes spread over 1e-30..1e30
//! (overflowing squares), all-equal states (softmax ties), +-0 and subnormals, NaN / +-Inf rows,
//! 1e30-scaled rows; the kind of each case is a hash of its number, and the run fails if any
//! (norm | layer, kind) pair is never run.  A loose float64 host model also checks the finite uniform cases, so a rewrite
//! that dropped elements (a row longer than the registers hold) cannot hide behind "same as the
//! reference".
//!
//! Negative controls (each must be caught): each batched kernel with one reduction tree changed
//! (`LoopKernel::NegCtl`: two per-warp partials swap places in the second step) must differ from
//! the reference, a one-bit flip in an output must be reported, and each of the fused decode
//! chain's two controls (`MsgGateDecode::NegDown`, `NegTile`) must differ from the old chain.
//!
//! The fused decode message-gate chain (#70, `msg_gate_decode`): for one row, prep + the down GEMV
//! in one launch and the up tiles + the norm epilogue in a second, for one gate or a group of
//! three.  Each case runs it against an oracle built from the untouched entries (`msg_gate_prep` +
//! `skinny_gemm` + `msg_gate_up_apply`) on the same inputs and compares the 64 BF16 `low` values,
//! every f32 tile value, every f32 tile sum and the BF16 output bit for bit, with poison in every
//! buffer and guard words past each one.  Cases: G = 1 and G = 3 (shared `u` and norm, as the
//! local visits pass them, and distinct ones, as the global visits do) over all six data kinds;
//! row consistency against the old chain at T = 2, 8, 16; a CUDA graph of three back-to-back
//! groups over one poisoned scratch, replayed with alternating inputs; every decline of the
//! eligibility predicate, each of which must launch nothing.
//!
//! ```text
//! ./target/release/inkattncheck [--quick]
//! ```
use std::os::raw::{c_int, c_void};
use std::time::Instant;

use tenyak_cuda::inkling2::{self, LoopKernel, MsgGateDecode, MsgGatePtrs};
use tenyak_cuda::testutil::Rng;
use tenyak_cuda::{bf16_to_f32, f32_to_bf16, DeviceBuf, Stream};

const KINDS: usize = 6;
const KIND_NAMES: [&str; KINDS] = [
    "uniform",
    "magnitudes",
    "ties",
    "zeros-subnormals",
    "nan-inf-rows",
    "big",
];
const EPS: f32 = 1e-6;

/// The data kind of case `n`.  `n % KINDS` would phase-lock: the innermost loops have period 2
/// (`norm`, `layer`), KINDS is even, so one `norm` value would only ever see three of the six
/// kinds.  A hash of the case number breaks the lock; `Coverage` below fails the run if any
/// (flag, kind) pair is still missed.
fn kind_of(n: u64) -> usize {
    let mut z = n.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) % KINDS as u64) as usize
}

/// Which (flag value, data kind) pairs a loop has run: every pair must be hit.
#[derive(Default)]
struct Coverage([[usize; KINDS]; 2]);

impl Coverage {
    fn hit(&mut self, flag: bool, kind: usize) {
        self.0[flag as usize][kind] += 1;
    }
    /// Names every missed pair; true when none is missing.
    fn complete(&self, what: &str, flag: &str) -> bool {
        let mut ok = true;
        for (f, row) in self.0.iter().enumerate() {
            for (k, n) in row.iter().enumerate() {
                if *n == 0 {
                    eprintln!(
                        "inkattncheck: FAIL coverage: {what} never ran {flag}={} on data={}",
                        f == 1,
                        KIND_NAMES[k]
                    );
                    ok = false;
                }
            }
        }
        ok
    }
}

/// One input value of the given kind (before any bf16 rounding).
fn gen(kind: usize, rng: &mut Rng, row: usize) -> f32 {
    match kind {
        0 | 2 => rng.unit(),
        1 => {
            let e = (rng.next_u64() % 61) as i32 - 30;
            rng.unit() * 10f32.powi(e)
        }
        3 => match rng.next_u64() % 6 {
            0 => 0.0,
            1 => -0.0,
            2 => f32::from_bits(1 + (rng.next_u64() % 0x7fffff) as u32), // f32 subnormal
            3 => -f32::from_bits(1 + (rng.next_u64() % 0x7fffff) as u32),
            4 => f32::from_bits(((rng.next_u64() % 0x7f) as u32) << 16), // bf16 subnormal / tiny
            _ => rng.unit() * 1e-3,
        },
        4 => {
            let _ = row;
            rng.unit()
        }
        _ => rng.unit() * 1e30,
    }
}

/// `n` values for `rows` rows of `h`; the nan-inf kind poisons one element of rows 0..3.
fn fill(kind: usize, rng: &mut Rng, rows: usize, h: usize) -> Vec<f32> {
    let mut v: Vec<f32> = (0..rows * h).map(|i| gen(kind, rng, i / h)).collect();
    if kind == 4 {
        for (r, bad) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY]
            .into_iter()
            .enumerate()
        {
            if r < rows {
                let at = (rng.next_u64() as usize) % h;
                v[r * h + at] = bad;
            }
        }
    }
    v
}

fn up_bf16(v: &[f32]) -> DeviceBuf {
    let bits: Vec<u16> = v.iter().map(|x| f32_to_bf16(*x)).collect();
    let b = DeviceBuf::new(bits.len().max(1) * 2).unwrap();
    b.copy_from_host(&bits).unwrap();
    b
}

fn up_f32(v: &[f32]) -> DeviceBuf {
    let b = DeviceBuf::new(v.len().max(1) * 4).unwrap();
    b.copy_from_host(v).unwrap();
    b
}

/// A buffer of `n` 32-bit words filled with a NaN-patterned sentinel (an element a kernel does not
/// write stays the sentinel in both runs).
fn sentinel(n: usize) -> DeviceBuf {
    let b = DeviceBuf::new(n.max(1) * 4).unwrap();
    b.copy_from_host(&vec![0xFFFF_FFFFu32; n.max(1)]).unwrap();
    b
}

fn down_u32(b: &DeviceBuf, n: usize) -> Vec<u32> {
    let mut v = vec![0u32; n];
    b.copy_to_host(&mut v).unwrap();
    v
}

fn down_u16(b: &DeviceBuf, n: usize) -> Vec<u16> {
    let mut v = vec![0u16; n];
    b.copy_to_host(&mut v).unwrap();
    v
}

#[derive(Default)]
struct Tally {
    cases: usize,
    elems: usize,
    differing: usize,
    model_cases: usize,
    batched_cases: usize,
    failures: usize,
    model_norm: [usize; 2],
}

impl Tally {
    fn report(&mut self, what: &str, differing: usize, first: Option<usize>) {
        if differing > 0 {
            self.failures += 1;
            eprintln!(
                "inkattncheck: FAIL {what}: {differing} differing outputs (first at {first:?})"
            );
        }
        self.differing += differing;
    }
}

fn diff_u32(a: &[u32], b: &[u32]) -> (usize, Option<usize>) {
    let mut n = 0;
    let mut first = None;
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x != y {
            n += 1;
            first.get_or_insert(i);
        }
    }
    (n, first)
}

fn diff_u16(a: &[u16], b: &[u16]) -> (usize, Option<usize>) {
    let wide = |v: &[u16]| v.iter().map(|x| *x as u32).collect::<Vec<_>>();
    diff_u32(&wide(a), &wide(b))
}

struct AttnCase {
    t: usize,
    h: usize,
    nb: usize,
    nq: usize,
    f32p: bool,
    norm: bool,
    kind: usize,
}

/// Run one attn_res case with `kernel`; returns the raw output words (bf16 widened) .
fn run_attn(
    c: &AttnCase,
    kernel: LoopKernel,
    s: &Stream,
    rng_seed: u64,
) -> Result<(Vec<u32>, Vec<f32>, Vec<f32>), i32> {
    let mut rng = Rng(rng_seed);
    let blocks_h: Vec<Vec<f32>> = (0..c.nb)
        .map(|_| fill(c.kind, &mut rng, c.t, c.h))
        .collect();
    let mut partial_h = fill(c.kind, &mut rng, c.t, c.h);
    let mut blocks_h = blocks_h;
    if c.kind == 2 {
        // equal states: every softmax logit ties (bf16-representable so the f32 partial matches)
        let base: Vec<f32> = partial_h
            .iter()
            .map(|x| bf16_to_f32(f32_to_bf16(*x)))
            .collect();
        for b in blocks_h.iter_mut() {
            *b = base.clone();
        }
        partial_h = base;
    }
    let mut qscale = 1.0f32;
    if c.kind == 1 || c.kind == 5 {
        qscale = 1e3;
    }
    let q_h: Vec<f32> = fill(0, &mut rng, c.nq, c.h)
        .into_iter()
        .map(|x| x * qscale)
        .collect();
    let nw_h = fill(0, &mut rng, c.nq, c.h);

    let blocks_d: Vec<DeviceBuf> = blocks_h.iter().map(|b| up_bf16(b)).collect();
    let partial_d = if c.f32p {
        up_f32(&partial_h)
    } else {
        up_bf16(&partial_h)
    };
    let q_d = up_f32(&q_h);
    let nw_d = up_bf16(&nw_h);
    let n_out = c.nq * c.t * c.h;
    let out_d = sentinel(if c.norm { n_out.div_ceil(2) } else { n_out });
    let ptrs: Vec<*const c_void> = blocks_d
        .iter()
        .map(|b| b.as_ptr() as *const c_void)
        .collect();
    inkling2::attn_res_with(
        kernel,
        s,
        &ptrs,
        partial_d.as_ptr(),
        q_d.as_ptr() as *const f32,
        if c.norm {
            nw_d.as_ptr()
        } else {
            std::ptr::null()
        },
        out_d.as_ptr(),
        c.t,
        c.h,
        c.nq,
        c.f32p,
        EPS,
    )?;
    s.sync().unwrap();
    let words = if c.norm { n_out.div_ceil(2) } else { n_out };
    // a host float64 model for finite uniform data: returned alongside the raw words
    let model = if c.kind == 0 && kernel == LoopKernel::Reference {
        attn_model(c, &blocks_h, &partial_h, &q_h, &nw_h)
    } else {
        Vec::new()
    };
    let raw = down_u32(&out_d, words);
    let as_f32: Vec<f32> = if c.norm {
        raw.iter()
            .flat_map(|w| {
                [
                    bf16_to_f32((*w & 0xffff) as u16),
                    bf16_to_f32((*w >> 16) as u16),
                ]
            })
            .take(n_out)
            .collect()
    } else {
        raw.iter().map(|w| f32::from_bits(*w)).collect()
    };
    Ok((raw, as_f32, model))
}

/// The op in float64 (inputs as the device sees them): softmax over the states of dot(S_hat, q),
/// then the weighted sum, optionally Inkling2LoopRMSNorm-ed.
fn attn_model(
    c: &AttnCase,
    blocks: &[Vec<f32>],
    partial: &[f32],
    q: &[f32],
    nw: &[f32],
) -> Vec<f32> {
    let m = c.nb + 1;
    let r = |x: f32| {
        if c.f32p {
            x as f64
        } else {
            bf16_to_f32(f32_to_bf16(x)) as f64
        }
    };
    let mut out = vec![0f32; c.nq * c.t * c.h];
    for t in 0..c.t {
        let st = |j: usize, i: usize| -> f64 {
            if j < c.nb {
                bf16_to_f32(f32_to_bf16(blocks[j][t * c.h + i])) as f64
            } else if c.f32p {
                partial[t * c.h + i] as f64
            } else {
                r(partial[t * c.h + i])
            }
        };
        let inv: Vec<f64> = (0..m)
            .map(|j| {
                let ss: f64 = (0..c.h).map(|i| st(j, i) * st(j, i)).sum();
                1.0 / (ss / c.h as f64 + EPS as f64).sqrt()
            })
            .collect();
        for k in 0..c.nq {
            let logits: Vec<f64> = (0..m)
                .map(|j| {
                    (0..c.h)
                        .map(|i| st(j, i) * inv[j] * q[k * c.h + i] as f64)
                        .sum::<f64>()
                        / (c.h as f64).sqrt()
                })
                .collect();
            let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let e: Vec<f64> = logits.iter().map(|l| (l - mx).exp()).collect();
            let z: f64 = e.iter().sum();
            let acc: Vec<f64> = (0..c.h)
                .map(|i| (0..m).map(|j| e[j] / z * st(j, i) * inv[j]).sum())
                .collect();
            let oi = if c.norm {
                1.0 / (acc.iter().map(|a| a * a).sum::<f64>() / c.h as f64 + EPS as f64).sqrt()
            } else {
                1.0
            };
            for i in 0..c.h {
                let w = if c.norm {
                    bf16_to_f32(f32_to_bf16(nw[k * c.h + i])) as f64
                } else {
                    1.0
                };
                out[(k * c.t + t) * c.h + i] = (w * acc[i] * oi) as f32;
            }
        }
    }
    out
}

fn close(got: &[f32], model: &[f32], norm: bool) -> Option<(usize, f32, f32)> {
    let tol = if norm { 2e-2 } else { 2e-3 };
    for (i, (g, m)) in got.iter().zip(model).enumerate() {
        if !g.is_finite() || (g - m).abs() > tol * m.abs().max(0.05) {
            return Some((i, *g, *m));
        }
    }
    None
}

struct CrossCase {
    t: usize,
    h: usize,
    layer: usize,
    has_b: bool,
    f32p: bool,
    kind: usize,
}

fn run_cross(c: &CrossCase, kernel: LoopKernel, s: &Stream, seed: u64) -> Result<Vec<u32>, i32> {
    let mut rng = Rng(seed);
    let b_h = fill(c.kind, &mut rng, c.t, c.h);
    let mut p_h = fill(c.kind, &mut rng, c.t, c.h);
    let mut b_h = b_h;
    if c.kind == 2 {
        p_h = b_h.iter().map(|x| bf16_to_f32(f32_to_bf16(*x))).collect();
        b_h = p_h.clone();
    }
    let nq = 2 * c.layer + 2;
    let scale = if c.kind == 1 || c.kind == 5 { 1e3 } else { 1.0 };
    let qm: Vec<f32> = fill(0, &mut rng, nq, c.h)
        .into_iter()
        .map(|x| x * scale)
        .collect();
    let kv: Vec<f32> = fill(0, &mut rng, nq, c.h)
        .into_iter()
        .map(|x| x * scale)
        .collect();
    let b_d = up_bf16(&b_h);
    let p_d = if c.f32p { up_f32(&p_h) } else { up_bf16(&p_h) };
    let qm_d = up_f32(&qm);
    let kv_d = up_f32(&kv);
    let out = sentinel(4 * c.t * c.h);
    inkling2::cross_pass_msgs_layer_with(
        kernel,
        s,
        if c.has_b {
            b_d.as_ptr()
        } else {
            std::ptr::null()
        },
        p_d.as_ptr(),
        qm_d.as_ptr() as *const f32,
        kv_d.as_ptr() as *const f32,
        out.as_ptr() as *mut f32,
        c.t,
        c.h,
        c.layer,
        c.f32p,
        EPS,
    )?;
    s.sync().unwrap();
    Ok(down_u32(&out, 4 * c.t * c.h))
}

fn run_prep(
    t: usize,
    h: usize,
    kind: usize,
    kernel: LoopKernel,
    s: &Stream,
    seed: u64,
) -> Result<Vec<u16>, i32> {
    let mut rng = Rng(seed);
    let hh = fill(kind, &mut rng, t, h);
    let mm = fill(kind, &mut rng, t, h);
    let h_d = up_f32(&hh);
    let m_d = up_f32(&mm);
    let out = sentinel((t * 2 * h).div_ceil(2));
    inkling2::msg_gate_prep_with(
        kernel,
        s,
        h_d.as_ptr() as *const f32,
        m_d.as_ptr() as *const f32,
        out.as_ptr(),
        t,
        h,
        EPS,
    )?;
    s.sync().unwrap();
    Ok(down_u16(&out, t * 2 * h))
}

// ---- msg_gate (decode, fused) ------------------------------------------------
//
// One row of a message gate in two launches (prep + down GEMV, up tiles + norm epilogue) for one
// gate or a group of three, against an oracle built from the untouched entries: msg_gate_prep,
// the skinny GEMM and msg_gate_up_apply.  Every value is compared as a bit pattern.

const MG_H: usize = 2304;
const MG_RANK: usize = 64;
const MG_TILES: usize = MG_H.div_ceil(128); // 18 tiles of 128 rows
const MG_GUARD: usize = 64; // words past what the kernels write in every buffer

const POISON_LOW: u16 = 0xbeef;
const POISON_OUT: u16 = 0xcafe;
const POISON_TMP: u32 = 0xdead_beef;
const POISON_CAT: u16 = 0xabcd;
const POISON_OLOW: u16 = 0x0bad;
const POISON_OTMP: u32 = 0x0bad_f00d;

fn poison16(b: &DeviceBuf, n: usize, p: u16) {
    b.copy_from_host(&vec![p; n]).unwrap();
}

fn poison32(b: &DeviceBuf, n: usize, p: u32) {
    b.copy_from_host(&vec![p; n]).unwrap();
}

/// Host data of one fused case, per gate: the two f32 inputs, the three controller weights and
/// the gate's norm.  A shared input (the local visits' `u`, the local `attn_norm`) repeats gate
/// 0's values and is aliased to gate 0's pointer by [`GateDev::ptrs`].
struct GateHost {
    h: Vec<Vec<f32>>,
    m: Vec<Vec<f32>>,
    down: Vec<Vec<f32>>,
    forget: Vec<Vec<f32>>,
    gain: Vec<Vec<f32>>,
    norm: Vec<Vec<f32>>,
}

impl GateHost {
    fn new(g: usize, kind: usize, seed: u64, shared_h: bool, shared_norm: bool) -> Self {
        let mut rng = Rng(seed);
        let mut host = GateHost {
            h: Vec::new(),
            m: Vec::new(),
            down: Vec::new(),
            forget: Vec::new(),
            gain: Vec::new(),
            norm: Vec::new(),
        };
        for gi in 0..g {
            if gi == 0 || !shared_h {
                host.h.push(fill(kind, &mut rng, 1, MG_H));
            } else {
                host.h.push(host.h[0].clone());
            }
            host.m.push(fill(kind, &mut rng, 1, MG_H));
            // finite bf16 weights: uniform +-0.05, and a non-unit norm
            host.down
                .push((0..MG_RANK * 2 * MG_H).map(|_| rng.unit() * 0.05).collect());
            host.forget
                .push((0..MG_H * MG_RANK).map(|_| rng.unit() * 0.05).collect());
            host.gain
                .push((0..MG_H * MG_RANK).map(|_| rng.unit() * 0.05).collect());
            if gi == 0 || !shared_norm {
                host.norm
                    .push((0..MG_H).map(|_| 1.0 + rng.unit() * 0.5).collect());
            } else {
                host.norm.push(host.norm[0].clone());
            }
        }
        host
    }
}

/// The device buffers of one fused case; `upload` rewrites them in place, so a captured graph
/// replays over new inputs.
struct GateDev {
    h: Vec<DeviceBuf>,
    m: Vec<DeviceBuf>,
    down: Vec<DeviceBuf>,
    forget: Vec<DeviceBuf>,
    gain: Vec<DeviceBuf>,
    norm: Vec<DeviceBuf>,
}

impl GateDev {
    fn new(g: usize) -> Self {
        Self {
            h: (0..g).map(|_| up_f32(&vec![0.0; MG_H])).collect(),
            m: (0..g).map(|_| up_f32(&vec![0.0; MG_H])).collect(),
            down: (0..g)
                .map(|_| up_bf16(&vec![0.0; MG_RANK * 2 * MG_H]))
                .collect(),
            forget: (0..g).map(|_| up_bf16(&vec![0.0; MG_H * MG_RANK])).collect(),
            gain: (0..g).map(|_| up_bf16(&vec![0.0; MG_H * MG_RANK])).collect(),
            norm: (0..g).map(|_| up_bf16(&vec![0.0; MG_H])).collect(),
        }
    }

    fn upload(&self, host: &GateHost) {
        for (b, v) in self.h.iter().zip(&host.h) {
            b.copy_from_host(v).unwrap();
        }
        for (b, v) in self.m.iter().zip(&host.m) {
            b.copy_from_host(v).unwrap();
        }
        for (b, v) in self.down.iter().zip(&host.down) {
            b.copy_from_host(&v.iter().map(|x| f32_to_bf16(*x)).collect::<Vec<u16>>())
                .unwrap();
        }
        for (b, v) in self.forget.iter().zip(&host.forget) {
            b.copy_from_host(&v.iter().map(|x| f32_to_bf16(*x)).collect::<Vec<u16>>())
                .unwrap();
        }
        for (b, v) in self.gain.iter().zip(&host.gain) {
            b.copy_from_host(&v.iter().map(|x| f32_to_bf16(*x)).collect::<Vec<u16>>())
                .unwrap();
        }
        for (b, v) in self.norm.iter().zip(&host.norm) {
            b.copy_from_host(&v.iter().map(|x| f32_to_bf16(*x)).collect::<Vec<u16>>())
                .unwrap();
        }
    }

    fn ptrs(&self, outs: &[DeviceBuf], shared_h: bool, shared_norm: bool) -> Vec<MsgGatePtrs> {
        (0..self.h.len())
            .map(|g| MsgGatePtrs {
                h: self.h[if shared_h { 0 } else { g }].as_ptr() as *const f32,
                m: self.m[g].as_ptr() as *const f32,
                down_w: self.down[g].as_ptr() as *const c_void,
                forget_w: self.forget[g].as_ptr() as *const c_void,
                gain_w: self.gain[g].as_ptr() as *const c_void,
                norm_w: self.norm[if shared_norm { 0 } else { g }].as_ptr() as *const c_void,
                out: outs[g].as_ptr(),
            })
            .collect()
    }
}

/// `g` output buffers of `[H]` BF16 plus guard words, poisoned.
fn new_outs(g: usize) -> Vec<DeviceBuf> {
    (0..g)
        .map(|_| DeviceBuf::new((MG_H + MG_GUARD) * 2).unwrap())
        .collect()
}

fn poison_outs(outs: &[DeviceBuf]) {
    for o in outs {
        poison16(o, MG_H + MG_GUARD, POISON_OUT);
    }
}

/// Every word of each output from `start` on is still poison: `start = MG_H` checks the guard
/// words after a run that wrote the row, `start = 0` the whole buffer when nothing may have run.
fn outs_untouched(outs: &[DeviceBuf], start: usize) -> bool {
    outs.iter()
        .all(|o| down_u16(o, MG_H + MG_GUARD)[start..].iter().all(|w| *w == POISON_OUT))
}

/// The host array the C entries read: seven device pointers per gate.
fn flat_gates(gates: &[MsgGatePtrs]) -> Vec<*const c_void> {
    gates
        .iter()
        .flat_map(|g| {
            [
                g.h as *const c_void,
                g.m as *const c_void,
                g.down_w,
                g.forget_w,
                g.gain_w,
                g.norm_w,
                g.out as *const c_void,
            ]
        })
        .collect()
}

/// The fused chain's shared scratch, sized for `g` gates as the runner's workspace is and
/// poisoned: `low` is the [g, 64] BF16 down output, `tmp` holds the tile values, the tile sums and
/// one ticket per gate.  Both have guard words past what the kernels write.
struct FusedScratch {
    low: DeviceBuf,
    tmp: DeviceBuf,
}

impl FusedScratch {
    fn new(g: usize) -> Self {
        Self {
            low: DeviceBuf::new(((g * MG_RANK + MG_GUARD) * 2).max(256)).unwrap(),
            tmp: DeviceBuf::new(((g * MG_H + (MG_TILES + 1) * g + MG_GUARD) * 4).max(256)).unwrap(),
        }
    }

    fn poison(&self) {
        poison16(&self.low, self.low.bytes() / 2, POISON_LOW);
        poison32(&self.tmp, self.tmp.bytes() / 4, POISON_TMP);
    }

    /// Every word past what the kernels write is still poison.
    fn untouched(&self, g: usize) -> bool {
        down_u16(&self.low, self.low.bytes() / 2)[g * MG_RANK..]
            .iter()
            .all(|w| *w == POISON_LOW)
            && down_u32(&self.tmp, self.tmp.bytes() / 4)[g * MG_H + (MG_TILES + 1) * g..]
                .iter()
                .all(|w| *w == POISON_TMP)
    }
}

/// The old chain's scratch for one gate: the [2H] BF16 prep output, the [64] BF16 down output,
/// the f32 tile values and sums (`H + 64` floats per row, as the runner sizes it) and the output.
struct OracleScratch {
    cat: DeviceBuf,
    low: DeviceBuf,
    tmp: DeviceBuf,
    out: DeviceBuf,
}

impl OracleScratch {
    fn new() -> Self {
        Self {
            cat: DeviceBuf::new(MG_H * 2 * 2).unwrap(),
            low: DeviceBuf::new((MG_RANK + MG_GUARD) * 2).unwrap(),
            tmp: DeviceBuf::new((MG_H + 64) * 4).unwrap(),
            out: DeviceBuf::new((MG_H + MG_GUARD) * 2).unwrap(),
        }
    }

    fn poison(&self) {
        poison16(&self.cat, MG_H * 2, POISON_CAT);
        poison16(&self.low, MG_RANK + MG_GUARD, POISON_OLOW);
        poison32(&self.tmp, MG_H + 64, POISON_OTMP);
        poison16(&self.out, MG_H + MG_GUARD, POISON_OUT);
    }

    /// The oracle's spare tail (`tmp` past the tile sums) and its guard words are still poison.
    fn untouched(&self) -> bool {
        down_u16(&self.low, MG_RANK + MG_GUARD)[MG_RANK..]
            .iter()
            .all(|w| *w == POISON_OLOW)
            && down_u32(&self.tmp, MG_H + 64)[MG_H + MG_TILES..]
                .iter()
                .all(|w| *w == POISON_OTMP)
            && down_u16(&self.out, MG_H + MG_GUARD)[MG_H..]
                .iter()
                .all(|w| *w == POISON_OUT)
    }
}

/// What the fused chain wrote, read back from its own scratch layout.
struct FusedRead {
    low: Vec<u16>,       // [g, 64]
    vals: Vec<u32>,      // [g, H] f32 bits
    sums: Vec<u32>,      // [g, 18] f32 bits
    tickets: Vec<u32>,   // [g]
    outs: Vec<Vec<u16>>, // per gate [H]
    untouched: bool,
}

fn run_fused(
    s: &Stream,
    gates: &[MsgGatePtrs],
    mode: MsgGateDecode,
    fs: &FusedScratch,
    outs: &[DeviceBuf],
) -> Result<FusedRead, i32> {
    fs.poison();
    poison_outs(outs);
    inkling2::msg_gate_decode(
        mode,
        s,
        gates,
        1,
        MG_H,
        MG_RANK,
        EPS,
        fs.low.as_ptr(),
        fs.low.bytes(),
        fs.tmp.as_ptr() as *mut f32,
        fs.tmp.bytes() / 4,
    )?;
    s.sync().unwrap();
    let g = gates.len();
    let low = down_u16(&fs.low, g * MG_RANK);
    let tmp = down_u32(&fs.tmp, g * MG_H + (MG_TILES + 1) * g);
    Ok(FusedRead {
        low,
        vals: tmp[..g * MG_H].to_vec(),
        sums: tmp[g * MG_H..g * MG_H + MG_TILES * g].to_vec(),
        tickets: tmp[g * MG_H + MG_TILES * g..].to_vec(),
        outs: (0..g).map(|i| down_u16(&outs[i], MG_H)).collect(),
        untouched: fs.untouched(g) && outs_untouched(outs, MG_H),
    })
}

/// What the old chain wrote for the same gates, read back from its own scratch layout.
struct OracleRead {
    low: Vec<u16>,       // [g, 64]
    vals: Vec<u32>,      // [g, H] f32 bits
    sums: Vec<u32>,      // [g, 18] f32 bits
    outs: Vec<Vec<u16>>, // per gate [H]
    untouched: bool,
}

fn run_oracle(
    s: &Stream,
    dev: &GateDev,
    shared_h: bool,
    shared_norm: bool,
    os: &OracleScratch,
) -> Result<OracleRead, i32> {
    os.poison();
    let g = dev.h.len();
    let mut read = OracleRead {
        low: Vec::new(),
        vals: Vec::new(),
        sums: Vec::new(),
        outs: Vec::new(),
        untouched: true,
    };
    for i in 0..g {
        let h = dev.h[if shared_h { 0 } else { i }].as_ptr() as *const f32;
        let m = dev.m[i].as_ptr() as *const f32;
        inkling2::msg_gate_prep_with(LoopKernel::Batched, s, h, m, os.cat.as_ptr(), 1, MG_H, EPS)?;
        tenyak_cuda::kernels::skinny_gemm(
            s,
            os.cat.as_ptr() as *const c_void,
            dev.down[i].as_ptr() as *const c_void,
            os.low.as_ptr(),
            1,
            MG_RANK,
            2 * MG_H,
        )?;
        inkling2::msg_gate_up_apply(
            s,
            h,
            m,
            os.low.as_ptr() as *const c_void,
            dev.forget[i].as_ptr() as *const c_void,
            dev.gain[i].as_ptr() as *const c_void,
            dev.norm[if shared_norm { 0 } else { i }].as_ptr() as *const c_void,
            os.out.as_ptr(),
            os.tmp.as_ptr() as *mut f32,
            1,
            MG_H,
            MG_RANK,
            EPS,
        )?;
        s.sync().unwrap();
        read.low.extend(down_u16(&os.low, MG_RANK));
        let tmp = down_u32(&os.tmp, MG_H + MG_TILES);
        read.vals.extend_from_slice(&tmp[..MG_H]);
        read.sums.extend_from_slice(&tmp[MG_H..]);
        read.outs.push(down_u16(&os.out, MG_H));
        read.untouched &= os.untouched();
    }
    Ok(read)
}

/// The per-category differences of one fused run against the oracle.
#[derive(Default)]
struct FusedDiff {
    low: (usize, Option<usize>),
    vals: (usize, Option<usize>),
    sums: (usize, Option<usize>),
    outs: (usize, Option<usize>),
}

fn diff_fused(f: &FusedRead, o: &OracleRead) -> FusedDiff {
    let mut d = FusedDiff {
        low: diff_u16(&f.low, &o.low),
        vals: diff_u32(&f.vals, &o.vals),
        sums: diff_u32(&f.sums, &o.sums),
        outs: (0, None),
    };
    for (a, b) in f.outs.iter().zip(&o.outs) {
        let (n, first) = diff_u16(a, b);
        if n > 0 && d.outs.1.is_none() {
            d.outs.1 = first;
        }
        d.outs.0 += n;
    }
    d
}

/// Compare one fused run with the oracle and the witnesses; every difference is a failure.
fn report_fused(what: &str, f: &FusedRead, o: &OracleRead, tally: &mut Tally) -> FusedDiff {
    let d = diff_fused(f, o);
    tally.report(&format!("{what}: low"), d.low.0, d.low.1);
    tally.report(&format!("{what}: tile values"), d.vals.0, d.vals.1);
    tally.report(&format!("{what}: tile sums"), d.sums.0, d.sums.1);
    tally.report(&format!("{what}: output"), d.outs.0, d.outs.1);
    if !f.untouched {
        tally.failures += 1;
        eprintln!("inkattncheck: FAIL {what}: the fused chain wrote past its buffers");
    }
    if !o.untouched {
        tally.failures += 1;
        eprintln!("inkattncheck: FAIL {what}: the oracle wrote past its buffers");
    }
    for (i, t) in f.tickets.iter().enumerate() {
        if *t != MG_TILES as u32 {
            tally.failures += 1;
            eprintln!("inkattncheck: FAIL {what}: ticket {i} is {t}, expected {MG_TILES}");
        }
    }
    d
}

/// One fused case: a group of `g` gates over data `kind`, run and compared with the oracle.
#[allow(clippy::too_many_arguments)]
fn check_fused_case(
    s: &Stream,
    what: &str,
    g: usize,
    kind: usize,
    seed: u64,
    shared_h: bool,
    shared_norm: bool,
    fs: &FusedScratch,
    os: &OracleScratch,
    tally: &mut Tally,
) -> Result<FusedDiff, i32> {
    let host = GateHost::new(g, kind, seed, shared_h, shared_norm);
    let dev = GateDev::new(g);
    dev.upload(&host);
    let outs = new_outs(g);
    let gates = dev.ptrs(&outs, shared_h, shared_norm);
    let f = run_fused(s, &gates, MsgGateDecode::Fused, fs, &outs)?;
    let o = run_oracle(s, &dev, shared_h, shared_norm, os)?;
    tally.cases += 1;
    tally.elems += f.low.len() + f.vals.len() + f.sums.len() + g * MG_H;
    Ok(report_fused(what, &f, &o, tally))
}

/// Row consistency, the model-free `rowinv`: a forced fused T=1 gate equals row t of the old
/// chain run at T rows on the same stacked inputs (the old chain is row-invariant).
fn check_row_consistency(
    s: &Stream,
    kind: usize,
    seed: u64,
    t: usize,
    fs: &FusedScratch,
    outs: &[DeviceBuf],
    tally: &mut Tally,
) -> Result<(), i32> {
    let mut rng = Rng(seed);
    let hh = fill(kind, &mut rng, t, MG_H);
    let mm = fill(kind, &mut rng, t, MG_H);
    let down_h: Vec<f32> = (0..MG_RANK * 2 * MG_H).map(|_| rng.unit() * 0.05).collect();
    let forget_h: Vec<f32> = (0..MG_H * MG_RANK).map(|_| rng.unit() * 0.05).collect();
    let gain_h: Vec<f32> = (0..MG_H * MG_RANK).map(|_| rng.unit() * 0.05).collect();
    let norm_h: Vec<f32> = (0..MG_H).map(|_| 1.0 + rng.unit() * 0.5).collect();

    let h_d = up_f32(&hh);
    let m_d = up_f32(&mm);
    let down = up_bf16(&down_h);
    let forget = up_bf16(&forget_h);
    let gain = up_bf16(&gain_h);
    let norm = up_bf16(&norm_h);
    let cat = DeviceBuf::new(t * 2 * MG_H * 2).unwrap();
    let low = DeviceBuf::new(t * MG_RANK * 2).unwrap();
    let tmp = DeviceBuf::new(t * (MG_H + 64) * 4).unwrap();
    let out = DeviceBuf::new(t * MG_H * 2).unwrap();

    inkling2::msg_gate_prep_with(
        LoopKernel::Batched,
        s,
        h_d.as_ptr() as *const f32,
        m_d.as_ptr() as *const f32,
        cat.as_ptr(),
        t,
        MG_H,
        EPS,
    )?;
    tenyak_cuda::kernels::skinny_gemm(
        s,
        cat.as_ptr() as *const c_void,
        down.as_ptr() as *const c_void,
        low.as_ptr(),
        t,
        MG_RANK,
        2 * MG_H,
    )?;
    inkling2::msg_gate_up_apply(
        s,
        h_d.as_ptr() as *const f32,
        m_d.as_ptr() as *const f32,
        low.as_ptr() as *const c_void,
        forget.as_ptr() as *const c_void,
        gain.as_ptr() as *const c_void,
        norm.as_ptr() as *const c_void,
        out.as_ptr(),
        tmp.as_ptr() as *mut f32,
        t,
        MG_H,
        MG_RANK,
        EPS,
    )?;
    s.sync().unwrap();
    let low_t = down_u16(&low, t * MG_RANK);
    let tmp_t = down_u32(&tmp, t * (MG_H + MG_TILES));
    let out_t = down_u16(&out, t * MG_H);

    for r in 0..t {
        let gates = [MsgGatePtrs {
            h: unsafe { (h_d.as_ptr() as *const f32).add(r * MG_H) },
            m: unsafe { (m_d.as_ptr() as *const f32).add(r * MG_H) },
            down_w: down.as_ptr() as *const c_void,
            forget_w: forget.as_ptr() as *const c_void,
            gain_w: gain.as_ptr() as *const c_void,
            norm_w: norm.as_ptr() as *const c_void,
            out: outs[0].as_ptr(),
        }];
        let f = run_fused(s, &gates, MsgGateDecode::Fused, fs, outs)?;
        let what = format!("msg_gate decode row consistency T={t} row={r}");
        let (n, first) = diff_u16(&f.low, &low_t[r * MG_RANK..(r + 1) * MG_RANK]);
        tally.report(&format!("{what}: low"), n, first);
        let (n, first) = diff_u32(&f.vals, &tmp_t[r * MG_H..(r + 1) * MG_H]);
        tally.report(&format!("{what}: tile values"), n, first);
        let (n, first) = diff_u32(
            &f.sums,
            &tmp_t[t * MG_H + r * MG_TILES..t * MG_H + (r + 1) * MG_TILES],
        );
        tally.report(&format!("{what}: tile sums"), n, first);
        let (n, first) = diff_u16(&f.outs[0], &out_t[r * MG_H..(r + 1) * MG_H]);
        tally.report(&format!("{what}: output"), n, first);
        if !f.untouched {
            tally.failures += 1;
            eprintln!("inkattncheck: FAIL {what}: the fused chain wrote past its buffers");
        }
        if f.tickets[0] != MG_TILES as u32 {
            tally.failures += 1;
            eprintln!("inkattncheck: FAIL {what}: ticket is {}", f.tickets[0]);
        }
    }
    Ok(())
}

/// A CUDA graph of three back-to-back groups (G=1, G=3, G=1) over one poisoned scratch, replayed
/// with two alternating input sets; every replay is compared with a fresh oracle run.  The last
/// group owns the scratch's gate-0 slots, so its values are compared there and the middle group's
/// gates 1 and 2 in theirs; every group's output has its own buffer.
fn check_graph(
    s: &Stream,
    seed: u64,
    replays: usize,
    fs: &FusedScratch,
    os: &OracleScratch,
    tally: &mut Tally,
) -> Result<(), i32> {
    let devs = [GateDev::new(1), GateDev::new(3), GateDev::new(1)];
    let hosts = [
        [GateHost::new(1, 0, seed, false, false), GateHost::new(1, 0, seed + 1, false, false)],
        [GateHost::new(3, 0, seed + 2, true, true), GateHost::new(3, 0, seed + 3, true, true)],
        [GateHost::new(1, 0, seed + 4, false, false), GateHost::new(1, 0, seed + 5, false, false)],
    ];
    let outs = [new_outs(1), new_outs(3), new_outs(1)];
    for (d, hs) in devs.iter().zip(&hosts) {
        d.upload(&hs[0]);
    }
    let gates = [
        devs[0].ptrs(&outs[0], false, false),
        devs[1].ptrs(&outs[1], true, true),
        devs[2].ptrs(&outs[2], false, false),
    ];

    s.begin_capture().inspect_err(|e| {
        eprintln!("inkattncheck: graph capture did not start (rc {e})");
    })?;
    for g in &gates {
        if let Err(e) = inkling2::msg_gate_decode(
            MsgGateDecode::Fused,
            s,
            g,
            1,
            MG_H,
            MG_RANK,
            EPS,
            fs.low.as_ptr(),
            fs.low.bytes(),
            fs.tmp.as_ptr() as *mut f32,
            fs.tmp.bytes() / 4,
        ) {
            eprintln!("inkattncheck: the fused chain refused a capture (rc {e})");
            let _ = s.end_capture();
            return Err(e);
        }
    }
    let exec = s.end_capture().inspect_err(|e| {
        eprintln!("inkattncheck: graph capture failed (rc {e})");
    })?;

    for rep in 0..replays {
        let which = rep % 2;
        for (d, hs) in devs.iter().zip(&hosts) {
            d.upload(&hs[which]);
        }
        fs.poison();
        for o in &outs {
            poison_outs(o);
        }
        exec.launch(s).inspect_err(|e| {
            eprintln!("inkattncheck: graph replay {rep} did not launch (rc {e})");
        })?;
        s.sync().unwrap();
        // The three groups share one scratch, so only what the last group (z, G=1: low[0..64],
        // tmp[0..H+19]) cannot reach is still there: y's (G=3) tickets, y's gate 1 and 2 low, y's
        // gate 2 tile values and all of y's tile sums.  Every output has its own buffer.
        let low = down_u16(&fs.low, 3 * MG_RANK);
        let tmp = down_u32(&fs.tmp, 3 * MG_H + (MG_TILES + 1) * 3);
        let what = format!("msg_gate decode graph replay {rep}");
        let mut low_d = (0usize, None);
        let mut vals_d = (0usize, None);
        let mut sums_d = (0usize, None);
        let mut outs_d = (0usize, None);
        let acc = |d: &mut (usize, Option<usize>), n: (usize, Option<usize>)| {
            d.0 += n.0;
            if d.1.is_none() {
                d.1 = n.1;
            }
        };
        let oy = run_oracle(s, &devs[1], true, true, os)?;
        for i in 1..3 {
            acc(
                &mut low_d,
                diff_u16(
                    &low[i * MG_RANK..(i + 1) * MG_RANK],
                    &oy.low[i * MG_RANK..(i + 1) * MG_RANK],
                ),
            );
            acc(
                &mut sums_d,
                diff_u32(
                    &tmp[3 * MG_H + i * MG_TILES..3 * MG_H + (i + 1) * MG_TILES],
                    &oy.sums[i * MG_TILES..(i + 1) * MG_TILES],
                ),
            );
            acc(&mut outs_d, diff_u16(&down_u16(&outs[1][i], MG_H), &oy.outs[i]));
        }
        acc(
            &mut vals_d,
            diff_u32(&tmp[2 * MG_H..3 * MG_H], &oy.vals[2 * MG_H..3 * MG_H]),
        );
        acc(
            &mut sums_d,
            diff_u32(&tmp[3 * MG_H..3 * MG_H + MG_TILES], &oy.sums[0..MG_TILES]),
        );
        acc(&mut outs_d, diff_u16(&down_u16(&outs[1][0], MG_H), &oy.outs[0]));
        // the last group (z, one gate) owns the G=1 layout
        let oz = run_oracle(s, &devs[2], false, false, os)?;
        acc(&mut low_d, diff_u16(&low[0..MG_RANK], &oz.low));
        acc(&mut vals_d, diff_u32(&tmp[0..MG_H], &oz.vals));
        acc(&mut sums_d, diff_u32(&tmp[MG_H..MG_H + MG_TILES], &oz.sums));
        acc(&mut outs_d, diff_u16(&down_u16(&outs[2][0], MG_H), &oz.outs[0]));
        // the first group (x, one gate) kept only its output
        let ox = run_oracle(s, &devs[0], false, false, os)?;
        acc(&mut outs_d, diff_u16(&down_u16(&outs[0][0], MG_H), &ox.outs[0]));
        tally.report(&format!("{what}: low"), low_d.0, low_d.1);
        tally.report(&format!("{what}: tile values"), vals_d.0, vals_d.1);
        tally.report(&format!("{what}: tile sums"), sums_d.0, sums_d.1);
        tally.report(&format!("{what}: outputs"), outs_d.0, outs_d.1);
        if !fs.untouched(3) || !outs.iter().all(|o| outs_untouched(o, MG_H)) {
            tally.failures += 1;
            eprintln!("inkattncheck: FAIL {what}: the graph wrote past its buffers");
        }
        let tickets = [
            tmp[MG_H + MG_TILES],             // z's, the G=1 layout
            tmp[3 * MG_H + MG_TILES * 3],     // y's, the G=3 layout
            tmp[3 * MG_H + MG_TILES * 3 + 1],
            tmp[3 * MG_H + MG_TILES * 3 + 2],
        ];
        for (i, t) in tickets.iter().enumerate() {
            if *t != MG_TILES as u32 {
                tally.failures += 1;
                eprintln!("inkattncheck: FAIL {what}: ticket {i} is {t}, expected {MG_TILES}");
            }
        }
    }
    Ok(())
}

/// The eligibility predicate must refuse the shape, and a forced launch must return -3 without
/// writing anything (the scratch is still poison).
#[allow(clippy::too_many_arguments)]
fn expect_decline(
    s: &Stream,
    what: &str,
    gates: &[MsgGatePtrs],
    t: usize,
    h: usize,
    rank: usize,
    eps: f32,
    low: *mut c_void,
    low_bytes: usize,
    tmp: *mut f32,
    tmp_floats: usize,
    fs: &FusedScratch,
    outs: &[DeviceBuf],
    tally: &mut Tally,
) {
    let ok = inkling2::msg_gate_decode_ok(
        gates,
        t,
        h,
        rank,
        eps,
        low as *const c_void,
        low_bytes,
        tmp,
        tmp_floats,
    );
    let rc = inkling2::msg_gate_decode(
        MsgGateDecode::Fused,
        s,
        gates,
        t,
        h,
        rank,
        eps,
        low,
        low_bytes,
        tmp,
        tmp_floats,
    );
    s.sync().unwrap();
    let untouched = fs.untouched(0) && outs_untouched(outs, 0);
    if ok || rc != Err(-3) || !untouched {
        tally.failures += 1;
        eprintln!(
            "inkattncheck: FAIL decline {what}: ok={ok} rc={rc:?} scratch untouched={untouched}"
        );
    }
}

fn offset(p: *const c_void, bytes: usize) -> *const c_void {
    unsafe { (p as *const u8).add(bytes) as *const c_void }
}

/// Every decline of the fused chain's eligibility predicate, the exact minimum `low` and `tmp`
/// sizes that must still be accepted, and the modes outside 0..=2.  Returns the number of declines
/// checked.
fn check_declines(
    s: &Stream,
    seed: u64,
    fs: &FusedScratch,
    outs: &[DeviceBuf],
    tally: &mut Tally,
) -> usize {
    let dev = GateDev::new(3);
    dev.upload(&GateHost::new(3, 0, seed, false, false));
    let base = dev.ptrs(outs, false, false);
    let dev1 = GateDev::new(1);
    dev1.upload(&GateHost::new(1, 0, seed + 1, false, false));
    let one = dev1.ptrs(&outs[0..1], false, false);

    fs.poison();
    poison_outs(outs);
    let low = fs.low.as_ptr();
    let tmp = fs.tmp.as_ptr() as *mut f32;
    // the sizes this scratch and the runner's workspace give
    let low_bytes = fs.low.bytes();
    let tmp_floats = fs.tmp.bytes() / 4;
    let mut n = 0usize;
    // a macro, not a closure: each call borrows `tally` and `n` mutably
    macro_rules! expect {
        ($what:expr, $gates:expr, $t:expr, $h:expr, $rank:expr, $eps:expr, $low:expr, $lb:expr,
         $tmp:expr, $tf:expr $(,)?) => {{
            n += 1;
            expect_decline(
                s, $what, $gates, $t, $h, $rank, $eps, $low, $lb, $tmp, $tf, fs, outs, tally,
            );
        }};
    }

    // the groups these buffers were built for are eligible (nothing runs here)
    for (what, gates, low_bytes, tmp_floats) in [
        ("G=3", &base[..], 3 * MG_RANK * 2, 3 * MG_H + (MG_TILES + 1) * 3),
        ("G=1", &one[..], MG_RANK * 2, MG_H + MG_TILES + 1),
    ] {
        if !inkling2::msg_gate_decode_ok(
            gates,
            1,
            MG_H,
            MG_RANK,
            EPS,
            low as *const c_void,
            low_bytes,
            tmp,
            tmp_floats,
        ) {
            tally.failures += 1;
            eprintln!("inkattncheck: FAIL declines: the reference {what} group is not eligible");
        }
    }

    for t in [0usize, 2, 16, 17] {
        expect!(&format!("T={t}"), &base, t, MG_H, MG_RANK, EPS, low, low_bytes, tmp, tmp_floats);
    }
    for h in [2048usize, 2432] {
        expect!(&format!("H={h}"), &base, 1, h, MG_RANK, EPS, low, low_bytes, tmp, tmp_floats);
    }
    for rank in [32usize, 128] {
        expect!(&format!("rank={rank}"), &base, 1, MG_H, rank, EPS, low, low_bytes, tmp, tmp_floats);
    }
    expect!("G=0", &[], 1, MG_H, MG_RANK, EPS, low, low_bytes, tmp, tmp_floats);
    expect!("G=2", &base[..2], 1, MG_H, MG_RANK, EPS, low, low_bytes, tmp, tmp_floats);
    let mut four = base.clone();
    four.push(base[0]);
    expect!("G=4", &four, 1, MG_H, MG_RANK, EPS, low, low_bytes, tmp, tmp_floats);

    // a null gate_ptrs array reaches the C entry itself
    let ok = unsafe {
        inkling2::ty_inkling_msg_gate_decode_ok(
            std::ptr::null(),
            3,
            1,
            MG_H as c_int,
            MG_RANK as c_int,
            EPS,
            low as *const c_void,
            low_bytes,
            tmp,
            tmp_floats,
        )
    };
    let rc = unsafe {
        inkling2::ty_inkling_msg_gate_decode(
            0,
            std::ptr::null(),
            3,
            1,
            MG_H as c_int,
            MG_RANK as c_int,
            EPS,
            low,
            low_bytes,
            tmp,
            tmp_floats,
            s.as_ptr(),
        )
    };
    s.sync().unwrap();
    let untouched = fs.untouched(0) && outs_untouched(outs, 0);
    n += 1;
    if ok != 0 || rc != -3 || !untouched {
        tally.failures += 1;
        eprintln!("inkattncheck: FAIL decline null gate_ptrs: ok={ok} rc={rc} untouched={untouched}");
    }

    // a mode outside 0..=2 is refused before any launch, however eligible the group is
    let flat = flat_gates(&base);
    for mode in [-1, 3] {
        let rc = unsafe {
            inkling2::ty_inkling_msg_gate_decode(
                mode,
                flat.as_ptr(),
                3,
                1,
                MG_H as c_int,
                MG_RANK as c_int,
                EPS,
                low,
                low_bytes,
                tmp,
                tmp_floats,
                s.as_ptr(),
            )
        };
        s.sync().unwrap();
        let untouched = fs.untouched(0) && outs_untouched(outs, 0);
        n += 1;
        if rc != -3 || !untouched {
            tally.failures += 1;
            eprintln!("inkattncheck: FAIL decline mode={mode}: rc={rc} untouched={untouched}");
        }
    }

    let mut g = base.clone();
    g[1].norm_w = std::ptr::null();
    expect!("null norm_w", &g, 1, MG_H, MG_RANK, EPS, low, low_bytes, tmp, tmp_floats);
    expect!("null low", &base, 1, MG_H, MG_RANK, EPS, std::ptr::null_mut(), low_bytes, tmp, tmp_floats);
    expect!("null tmp", &base, 1, MG_H, MG_RANK, EPS, low, low_bytes, std::ptr::null_mut(), tmp_floats);
    for (what, eps) in [("eps=NaN", f32::NAN), ("eps=+inf", f32::INFINITY)] {
        expect!(what, &base, 1, MG_H, MG_RANK, eps, low, low_bytes, tmp, tmp_floats);
    }
    for (what, which) in [("down_w +2", 2usize), ("forget_w +2", 3), ("gain_w +2", 4)] {
        let mut g = base.clone();
        match which {
            2 => g[0].down_w = offset(g[0].down_w, 2),
            3 => g[0].forget_w = offset(g[0].forget_w, 2),
            _ => g[0].gain_w = offset(g[0].gain_w, 2),
        }
        expect!(what, &g, 1, MG_H, MG_RANK, EPS, low, low_bytes, tmp, tmp_floats);
    }
    // h and m are floats: 2 bytes off is not 4-byte aligned
    for (what, which) in [("h +2", 0usize), ("m +2", 1)] {
        let mut g = base.clone();
        if which == 0 {
            g[0].h = unsafe { (g[0].h as *const u8).add(2) as *const f32 };
        } else {
            g[0].m = unsafe { (g[0].m as *const u8).add(2) as *const f32 };
        }
        expect!(what, &g, 1, MG_H, MG_RANK, EPS, low, low_bytes, tmp, tmp_floats);
    }
    expect!(
        "tmp +2",
        &base,
        1,
        MG_H,
        MG_RANK,
        EPS,
        low,
        low_bytes,
        unsafe { (tmp as *mut u8).add(2) as *mut f32 },
        tmp_floats,
    );
    expect!(
        "low +2",
        &base,
        1,
        MG_H,
        MG_RANK,
        EPS,
        unsafe { (low as *mut u8).add(2) as *mut c_void },
        low_bytes,
        tmp,
        tmp_floats,
    );
    let mut g = base.clone();
    g[0].norm_w = offset(g[0].norm_w, 1);
    expect!("norm_w +1", &g, 1, MG_H, MG_RANK, EPS, low, low_bytes, tmp, tmp_floats);
    let mut g = base.clone();
    g[0].out = unsafe { (g[0].out as *mut u8).add(1) as *mut c_void };
    expect!("out +1", &g, 1, MG_H, MG_RANK, EPS, low, low_bytes, tmp, tmp_floats);
    expect!(
        "low_bytes one short (G=3)",
        &base,
        1,
        MG_H,
        MG_RANK,
        EPS,
        low,
        3 * MG_RANK * 2 - 1,
        tmp,
        tmp_floats,
    );
    expect!(
        "tmp one float short (G=3)",
        &base,
        1,
        MG_H,
        MG_RANK,
        EPS,
        low,
        low_bytes,
        tmp,
        3 * MG_H + (MG_TILES + 1) * 3 - 1,
    );
    expect!(
        "tmp one float short (G=1)",
        &one,
        1,
        MG_H,
        MG_RANK,
        EPS,
        low,
        low_bytes,
        tmp,
        MG_H + MG_TILES + 1 - 1,
    );
    expect!(
        "low_bytes one short (G=1)",
        &one,
        1,
        MG_H,
        MG_RANK,
        EPS,
        low,
        MG_RANK * 2 - 1,
        tmp,
        tmp_floats,
    );
    n
}

/// The NegDown control's crafted case: `h = m = 1.0` (the prep is then exactly BF16 1.0) and every
/// down row split by K slice as +1e8 / 0 / -1e8 / +1, so the production fold gives 1152 in every
/// `low` element and the 0,1,3,2 fold gives 0 (1152 is below half an ulp of the first slice's
/// 1.15e11).  `forget_w` and `gain_w` differ, so the gate output differs too.  Returns the number
/// of differing `low` and output words under NegDown.
fn check_neg_down(
    s: &Stream,
    fs: &FusedScratch,
    outs: &[DeviceBuf],
    os: &OracleScratch,
    tally: &mut Tally,
) -> Result<(usize, usize), i32> {
    let mut rng = Rng(0x9e37_79b9);
    let ones = vec![1.0f32; MG_H];
    let mut down_h = vec![0.0f32; MG_RANK * 2 * MG_H];
    for row in 0..MG_RANK {
        for k in 0..2 * MG_H {
            down_h[row * 2 * MG_H + k] = match k / (MG_H / 2) {
                0 => 1e8,
                1 => 0.0,
                2 => -1e8,
                _ => 1.0,
            };
        }
    }
    let host = GateHost {
        h: vec![ones.clone()],
        m: vec![ones],
        down: vec![down_h],
        forget: vec![vec![1.0; MG_H * MG_RANK]],
        gain: vec![vec![0.0; MG_H * MG_RANK]],
        norm: vec![(0..MG_H).map(|_| 1.0 + rng.unit() * 0.5).collect()],
    };
    let dev = GateDev::new(1);
    dev.upload(&host);
    let gates = dev.ptrs(outs, false, false);
    let prod = run_fused(s, &gates, MsgGateDecode::Fused, fs, outs)?;
    let o = run_oracle(s, &dev, false, false, os)?;
    let want = f32_to_bf16(1152.0);
    if !prod.low.iter().all(|w| *w == want) || !o.low.iter().all(|w| *w == want) {
        tally.failures += 1;
        eprintln!(
            "inkattncheck: FAIL NegDown case: production or the oracle did not give 1152 in every low element"
        );
    }
    report_fused("msg_gate decode NegDown case (production)", &prod, &o, tally);
    let neg = run_fused(s, &gates, MsgGateDecode::NegDown, fs, outs)?;
    let d = diff_fused(&neg, &o);
    Ok((d.low.0, d.outs.0))
}

/// The NegTile control: the tile sum's second step reads two per-warp partials swapped, so the f32
/// tile sums differ.  Returns the number of differing tile sums.
fn check_neg_tile(
    s: &Stream,
    fs: &FusedScratch,
    outs: &[DeviceBuf],
    os: &OracleScratch,
    tally: &mut Tally,
) -> Result<usize, i32> {
    let dev = GateDev::new(1);
    dev.upload(&GateHost::new(1, 0, 0x1234_5678, false, false));
    let gates = dev.ptrs(outs, false, false);
    let prod = run_fused(s, &gates, MsgGateDecode::Fused, fs, outs)?;
    let o = run_oracle(s, &dev, false, false, os)?;
    report_fused("msg_gate decode NegTile case (production)", &prod, &o, tally);
    let neg = run_fused(s, &gates, MsgGateDecode::NegTile, fs, outs)?;
    Ok(diff_fused(&neg, &o).sums.0)
}

fn main() {
    knobs::scan();
    let quick = std::env::args().any(|a| a == "--quick");
    let t0 = Instant::now();
    let s = Stream::new().expect("stream");
    let mut tally = Tally::default();
    let mut case_no = 0u64;
    let mut attn_cov = Coverage::default();
    let mut cross_cov = Coverage::default();

    let (ts, hs, nbs, nqs): (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>) = if quick {
        (
            vec![1, 8],
            vec![2304, 2432, 4352],
            vec![0, 4],
            vec![1, 3, 4],
        )
    } else {
        (
            vec![1, 2, 8, 16, 37],
            vec![2304, 256, 2432, 64, 4352],
            vec![0, 1, 2, 3, 4],
            vec![1, 2, 3, 4],
        )
    };

    // ---- attn_res ----
    for &t in &ts {
        for &h in &hs {
            for &nb in &nbs {
                for &nq in &nqs {
                    for f32p in [false, true] {
                        for norm in [false, true] {
                            case_no += 1;
                            let kind = kind_of(case_no);
                            attn_cov.hit(norm, kind);
                            let c = AttnCase {
                                t,
                                h,
                                nb,
                                nq,
                                f32p,
                                norm,
                                kind,
                            };
                            let seed = 0x1234_5678 + case_no * 7919;
                            let (r0, g0, m0) = run_attn(&c, LoopKernel::Reference, &s, seed)
                                .expect("reference attn_res");
                            let (r1, _, _) = run_attn(&c, LoopKernel::Batched, &s, seed)
                                .expect("batched attn_res");
                            let (n, first) = diff_u32(&r0, &r1);
                            tally.cases += 1;
                            tally.elems += r0.len();
                            if (nq == 1 || nq == 3) && h <= 2560 {
                                tally.batched_cases += 1;
                            }
                            tally.report(
                                &format!("attn_res T={t} H={h} nb={nb} nq={nq} f32={f32p} norm={norm} data={}", KIND_NAMES[kind]),
                                n,
                                first,
                            );
                            if kind == 0 {
                                tally.model_cases += 1;
                                tally.model_norm[norm as usize] += 1;
                                if let Some((i, g, m)) = close(&g0, &m0, norm) {
                                    tally.failures += 1;
                                    eprintln!("inkattncheck: FAIL host model: attn_res T={t} H={h} nb={nb} nq={nq} norm={norm}: element {i} = {g}, model {m}");
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // ---- cross_pass_msgs_layer ----
    for &t in &ts {
        for &h in &hs {
            for has_b in [false, true] {
                for f32p in [false, true] {
                    for layer in [0usize, 3] {
                        case_no += 1;
                        let kind = kind_of(case_no);
                        cross_cov.hit(layer == 3, kind);
                        let c = CrossCase {
                            t,
                            h,
                            layer,
                            has_b,
                            f32p,
                            kind,
                        };
                        let seed = 0x9abc_def0 + case_no * 104729;
                        let r0 = run_cross(&c, LoopKernel::Reference, &s, seed)
                            .expect("reference cross_pass");
                        let r1 = run_cross(&c, LoopKernel::Batched, &s, seed)
                            .expect("batched cross_pass");
                        let (n, first) = diff_u32(&r0, &r1);
                        tally.cases += 1;
                        tally.elems += r0.len();
                        if h <= 2560 {
                            tally.batched_cases += 1;
                        }
                        tally.report(
                            &format!("cross_pass_msgs_layer T={t} H={h} has_b={has_b} f32={f32p} layer={layer} data={}", KIND_NAMES[kind]),
                            n,
                            first,
                        );
                    }
                }
            }
        }
    }

    // ---- msg_gate_prep ----
    for &t in &ts {
        for &h in &hs {
            for kind in 0..KINDS {
                case_no += 1;
                let seed = 0x5555_aaaa + case_no * 15485863;
                let r0 =
                    run_prep(t, h, kind, LoopKernel::Reference, &s, seed).expect("reference prep");
                let r1 = run_prep(t, h, kind, LoopKernel::Batched, &s, seed).expect("batched prep");
                let (n, first) = diff_u16(&r0, &r1);
                tally.cases += 1;
                tally.elems += r0.len();
                if h <= 2560 {
                    tally.batched_cases += 1;
                }
                tally.report(
                    &format!("msg_gate_prep T={t} H={h} data={}", KIND_NAMES[kind]),
                    n,
                    first,
                );
            }
        }
    }

    // msg_gate_prep writes bf16, which hides all but a few one-ulp differences of the f32 inverse
    // RMS: a long batch of rows gives a tree change a chance to show
    for kind in 0..if quick { 0 } else { 2 } {
        case_no += 1;
        let seed = 0x7777_1111 + case_no * 32452843;
        let r0 =
            run_prep(512, 2304, kind, LoopKernel::Reference, &s, seed).expect("reference prep");
        let r1 = run_prep(512, 2304, kind, LoopKernel::Batched, &s, seed).expect("batched prep");
        let (n, first) = diff_u16(&r0, &r1);
        tally.cases += 1;
        tally.batched_cases += 1;
        tally.elems += r0.len();
        tally.report(
            &format!("msg_gate_prep T=512 H=2304 data={}", KIND_NAMES[kind]),
            n,
            first,
        );
    }

    // ---- msg_gate (decode, fused) ----
    let fs1 = FusedScratch::new(1);
    let fs3 = FusedScratch::new(3);
    let os = OracleScratch::new();
    let outs1 = new_outs(1);
    let outs3 = new_outs(3);
    let mut fused_cases = 0usize;
    let mut fused_g = [0usize; 2];
    let mut fused_kinds = [0usize; KINDS];
    let mut fused_rows = 0usize;
    let mut fused_replays = 0usize;
    for kind in 0..KINDS {
        for (g, shared_h, shared_norm, what) in [
            (1usize, false, false, "one gate"),
            (3, true, true, "q/k/v, shared u and norm"),
            (3, false, false, "q/k/v, distinct u and norms"),
        ] {
            case_no += 1;
            let seed = 0x3c6e_f372 + case_no * 104729;
            let what = format!("msg_gate decode G={g} ({what}) data={}", KIND_NAMES[kind]);
            let fs = if g == 1 { &fs1 } else { &fs3 };
            match check_fused_case(
                &s,
                &what,
                g,
                kind,
                seed,
                shared_h,
                shared_norm,
                fs,
                &os,
                &mut tally,
            ) {
                Ok(_) => {}
                Err(e) => {
                    tally.failures += 1;
                    eprintln!("inkattncheck: FAIL {what}: the fused chain did not run (rc {e})");
                }
            }
            fused_cases += 1;
            fused_g[(g == 3) as usize] += 1;
            fused_kinds[kind] += 1;
        }
    }
    for t in [2usize, 8, 16] {
        case_no += 1;
        let seed = 0x2f6b_1d35 + case_no * 15485863;
        if let Err(e) = check_row_consistency(&s, 0, seed, t, &fs1, &outs1, &mut tally) {
            tally.failures += 1;
            eprintln!("inkattncheck: FAIL msg_gate decode row consistency T={t}: rc {e}");
        }
        fused_rows += t;
    }
    let replays = if quick { 8 } else { 100 };
    if let Err(e) = check_graph(&s, 0x51ed_270b, replays, &fs3, &os, &mut tally) {
        tally.failures += 1;
        eprintln!("inkattncheck: FAIL msg_gate decode graph: rc {e}");
    }
    fused_replays += replays;
    let declines = check_declines(&s, 0x7f4a_7c15, &fs3, &outs3, &mut tally);

    println!(
        "inkattncheck: {} cases ({} on the batched kernels, the rest through the reference fallback), {} output words compared, {} differing outputs; {} cases also against a float64 host model; {:.1} s",
        tally.cases,
        tally.batched_cases,
        tally.elems,
        tally.differing,
        tally.model_cases,
        t0.elapsed().as_secs_f64()
    );
    println!(
        "inkattncheck: msg_gate decode chain: {fused_cases} cases (G=1: {}, G=3: {}), {fused_rows} row-consistency rows, {fused_replays} graph replays, {declines} declines",
        fused_g[0], fused_g[1]
    );
    let mut ok = tally.failures == 0 && tally.differing == 0;
    ok &= attn_cov.complete("attn_res", "norm");
    ok &= cross_cov.complete("cross_pass_msgs_layer", "layer==3");
    if tally.model_norm.contains(&0) {
        eprintln!("inkattncheck: FAIL coverage: the float64 host model did not run for both norm=false and norm=true");
        ok = false;
    }
    if fused_cases == 0 || fused_g.contains(&0) {
        eprintln!("inkattncheck: FAIL coverage: the fused decode chain did not run both G=1 and G=3");
        ok = false;
    }
    for (k, n) in fused_kinds.iter().enumerate() {
        if *n == 0 {
            eprintln!(
                "inkattncheck: FAIL coverage: the fused decode chain never ran data={}",
                KIND_NAMES[k]
            );
            ok = false;
        }
    }

    // ---- negative controls ----
    let mut caught = 0;
    let mut ctl_diff = [0usize; 4];
    // f32 outputs show every ulp of a changed tree; the bf16 outputs (the fused norm, prep) hide
    // almost all of them, so those controls run over more rows and seeds
    for seed in 0..if quick { 3u64 } else { 6 } {
        let t = [8usize, 16, 37][(seed % 3) as usize];
        for norm in [false, true] {
            let a = AttnCase {
                t,
                h: 2304,
                nb: 3,
                nq: 3,
                f32p: false,
                norm,
                kind: 0,
            };
            let r0 = run_attn(&a, LoopKernel::Reference, &s, 77 + seed)
                .unwrap()
                .0;
            match run_attn(&a, LoopKernel::NegCtl, &s, 77 + seed) {
                Ok((r1, _, _)) => ctl_diff[norm as usize] += diff_u32(&r0, &r1).0,
                Err(e) => {
                    eprintln!("inkattncheck: attn_res control did not run (rc {e})");
                    ok = false;
                }
            }
        }
        let c = CrossCase {
            t,
            h: 2304,
            layer: 3,
            has_b: true,
            f32p: true,
            kind: 0,
        };
        let r0 = run_cross(&c, LoopKernel::Reference, &s, 78 + seed).unwrap();
        match run_cross(&c, LoopKernel::NegCtl, &s, 78 + seed) {
            Ok(r1) => ctl_diff[2] += diff_u32(&r0, &r1).0,
            Err(e) => {
                eprintln!("inkattncheck: cross_pass control did not run (rc {e})");
                ok = false;
            }
        }
        let t = 512; // bf16 outputs: one row in a million-odd elements sees a 1-ulp change in the f32 inverse
        let r0 = run_prep(t, 2304, 0, LoopKernel::Reference, &s, 79 + seed).unwrap();
        match run_prep(t, 2304, 0, LoopKernel::NegCtl, &s, 79 + seed) {
            Ok(r1) => ctl_diff[3] += diff_u16(&r0, &r1).0,
            Err(e) => {
                eprintln!("inkattncheck: prep control did not run (rc {e})");
                ok = false;
            }
        }
    }
    for (name, d) in [
        "attn_res (plain output)",
        "attn_res (fused norm)",
        "cross_pass_msgs_layer",
        "msg_gate_prep",
    ]
    .iter()
        .zip(ctl_diff)
    {
        if d > 0 {
            caught += 1;
        } else {
            eprintln!("inkattncheck: control NOT caught: the {name} kernel with a changed reduction tree never differed");
            ok = false;
        }
    }
    // a single flipped bit in an output is reported by the comparison itself
    let a = AttnCase {
        t: 2,
        h: 256,
        nb: 1,
        nq: 1,
        f32p: false,
        norm: false,
        kind: 0,
    };
    let r0 = run_attn(&a, LoopKernel::Reference, &s, 5).unwrap().0;
    let mut r1 = r0.clone();
    r1[3] ^= 1;
    if diff_u32(&r0, &r1).0 == 1 {
        caught += 1;
    } else {
        eprintln!("inkattncheck: control NOT caught: a flipped output bit was not reported");
        ok = false;
    }
    // the fused decode chain's two controls: a changed slice order in the down GEMV (caught by a
    // crafted absorption input) and a changed tile-sum tree in the up tiles
    let mut neg_down = (0usize, 0usize);
    let mut neg_tile = 0usize;
    match check_neg_down(&s, &fs1, &outs1, &os, &mut tally) {
        Ok(d) => neg_down = d,
        Err(e) => {
            eprintln!("inkattncheck: the NegDown control did not run (rc {e})");
            ok = false;
        }
    }
    match check_neg_tile(&s, &fs1, &outs1, &os, &mut tally) {
        Ok(n) => neg_tile = n,
        Err(e) => {
            eprintln!("inkattncheck: the NegTile control did not run (rc {e})");
            ok = false;
        }
    }
    // the two controls above ran after `ok` was first computed and wrote into `tally` (the crafted
    // case's 1152 assertion, and each control's own production run against the oracle): fold that
    // back in, or a failure there would print FAIL and still exit 0
    ok &= tally.failures == 0 && tally.differing == 0;
    if neg_down.0 > 0 && neg_down.1 > 0 {
        caught += 1;
    } else {
        eprintln!(
            "inkattncheck: control NOT caught: the fused chain with a changed down-GEMV slice order never differed (low {}, output {})",
            neg_down.0, neg_down.1
        );
        ok = false;
    }
    if neg_tile > 0 {
        caught += 1;
    } else {
        eprintln!(
            "inkattncheck: control NOT caught: the fused chain with a changed tile-sum tree never differed"
        );
        ok = false;
    }
    println!(
        "{caught} negative controls caught (words differing under the changed tree: attn_res {} plain + {} fused norm, cross_pass {}, prep {}; under the fused chain's changed order: NegDown {} low + {} output, NegTile {} tile sums)",
        ctl_diff[0], ctl_diff[1], ctl_diff[2], ctl_diff[3], neg_down.0, neg_down.1, neg_tile
    );
    println!(
        "{}",
        if ok {
            "inkattncheck: PASS"
        } else {
            "inkattncheck: FAIL"
        }
    );
    std::process::exit(if ok { 0 } else { 1 });
}
