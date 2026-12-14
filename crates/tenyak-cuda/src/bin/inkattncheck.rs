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
//! the reference, and a one-bit flip in an output must be reported.
//!
//! ```text
//! ./target/release/inkattncheck [--quick]
//! ```
use std::os::raw::c_void;
use std::time::Instant;

use tenyak_cuda::inkling2::{self, LoopKernel};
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

    println!(
        "inkattncheck: {} cases ({} on the batched kernels, the rest through the reference fallback), {} output words compared, {} differing outputs; {} cases also against a float64 host model; {:.1} s",
        tally.cases,
        tally.batched_cases,
        tally.elems,
        tally.differing,
        tally.model_cases,
        t0.elapsed().as_secs_f64()
    );
    let mut ok = tally.failures == 0 && tally.differing == 0;
    ok &= attn_cov.complete("attn_res", "norm");
    ok &= cross_cov.complete("cross_pass_msgs_layer", "layer==3");
    if tally.model_norm.contains(&0) {
        eprintln!("inkattncheck: FAIL coverage: the float64 host model did not run for both norm=false and norm=true");
        ok = false;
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
    println!(
        "{caught} negative controls caught (words differing under the changed tree: attn_res {} plain + {} fused norm, cross_pass {}, prep {})",
        ctl_diff[0], ctl_diff[1], ctl_diff[2], ctl_diff[3]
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
