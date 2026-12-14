//! Kernel-level check of Inkling's decode expert kernels, `k_moed_*` (#66, B2).
//!
//! `ty_inkling_moed_{w13,w2}_{nvfp4,mxfp8}` replace the tensor-core expert GEMM for T <= 16 rows
//! (plain decode and every speculative verify batch).  This runs all four on synthetic packed
//! experts and holds each against two host models:
//!
//! * a bit-exact f32 model of the kernel's own order (lane `l` takes the 16-element chunks
//!   `c = 16 l, 16 l + 512, ...`, accumulates `fmaf(scale, dot16, acc)`, the warp reduces with the
//!   xor butterfly 16, 8, 4, 2, 1; `w2` sums the routed slots in order with `fmaf(router_w, bf16(e), s)`).
//!   `w2` must match it bit for bit; `w13` ends in `tanhf`/`expf`, so it may differ from the host's
//!   libm by one bf16 ulp;
//! * a float64 model of the exact packed values (a loose bound, not applied to the cancelling data: it catches a dropped block, a
//!   wrong scale or a wrong expert, which the f32 model could only catch if the model itself were
//!   wrong in the same way).
//!
//! Row invariance is checked directly: a T-row call and T single-row calls (pointer offsets) must
//! write identical bits.  Cases: both formats; T in {1, 2, 4, 8, 16}; top_k in {2, 3, 4, 6, 8, 9}
//! (the kernels special-case 2, 4, 8 and loop in groups of 8 above); (H, I) = (2304, 96) (Inkling's
//! H: 4.5 512-element passes), (512, 64) and (256, 1152) (Inkling's I: `w2` runs 2.25 passes, so
//! its lanes 0..7 take three `c += 512` turns and lanes 8..31 two; `--quick` runs (2304, 96) and (64, 1152)); routers that repeat experts
//! across slots and rows and hold out-of-range ids (-1, E, E+5, INT_MAX, INT_MIN); zero amax;
//! `w_denom` null and non-null (NVFP4); soft caps on and off.
//!
//! Negative controls (each must be caught, for both formats): the model with every block scale
//! dropped, with the last 512-element pass of every lane dropped (`w13` and `w2`), with two warp lanes
//! swapped before the reduction (`w2`, bit-exact), and a one-bit flip in the kernel's output.  The controls run on (2304, 96) and on (256, 1152), where
//! dropping the last pass in `w2` removes one turn of 8 lanes and leaves the rest.
//!
//! ```text
//! ./target/release/inkmoedcheck [--quick]
//! ```
use std::os::raw::c_void;
use std::time::Instant;

use tenyak_cuda::inkling2_mma as mma;
use tenyak_cuda::testutil::Rng;
use tenyak_cuda::{bf16_to_f32, f32_to_bf16, DeviceBuf, Stream};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fmt {
    Nv,
    Mx,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Normal,
    DropScale,
    DropLastPass,
    LaneSwap,
}

const E: usize = 5;

// ------------------------------------------------------------------ decoding, as the kernels do it

fn e2m1(code: u8) -> f32 {
    const T: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = T[(code & 7) as usize];
    if code & 8 != 0 {
        -v
    } else {
        v
    }
}

fn e4m3(v: u8) -> f32 {
    let e = ((v >> 3) & 0xf) as i32;
    let m = (v & 7) as f32;
    let val = if e == 0 {
        m * (1.0 / 512.0)
    } else {
        (1.0 + m * 0.125) * 2f32.powi(e - 7)
    };
    if v & 0x80 != 0 {
        -val
    } else {
        val
    }
}

fn ue8m0_prod(xs: u8, ws: u8) -> f32 {
    2f32.powi(xs as i32 + ws as i32 - 254)
}

fn bf(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}

fn warp_sum(mut v: [f32; 32], swap: bool) -> f32 {
    if swap {
        v.swap(1, 2);
    }
    for lvl in [16usize, 8, 4, 2, 1] {
        let mut n = v;
        for l in 0..32 {
            n[l] = v[l] + v[l ^ lvl];
        }
        v = n;
    }
    v[0]
}

/// One row dot product `sum_k x[k] w[k]` over `k_len` packed elements in the kernel's order:
/// returns the f32 model's warp-reduced value and the float64 value of the same products.
fn row_dot(
    fmt: Fmt,
    xq: &[u8],
    xs: &[u8],
    wq: &[u8],
    ws: &[u8],
    k_len: usize,
    mode: Mode,
) -> (f32, f64) {
    let mut lanes = [0f32; 32];
    let mut sum64 = 0f64;
    for lane in 0..32 {
        let mut acc = 0f32;
        let mut c = lane * 16;
        while c < k_len {
            let last = c + 512 >= k_len;
            if !(mode == Mode::DropLastPass && last) {
                let (scale, d, d64) = match fmt {
                    Fmt::Nv => {
                        let mut d = 0f32;
                        let mut d64 = 0f64;
                        for b in 0..8 {
                            let xb = xq[c / 2 + b];
                            let wb = wq[c / 2 + b];
                            let p = e2m1(xb & 15) * e2m1(wb & 15) + e2m1(xb >> 4) * e2m1(wb >> 4);
                            d += p; // exact: multiples of 1/4, at most 16 * 36
                            d64 += p as f64;
                        }
                        let s = e4m3(xs[c / 16]) * e4m3(ws[c / 16]);
                        (if mode == Mode::DropScale { 1.0 } else { s }, d, d64)
                    }
                    Fmt::Mx => {
                        let mut d = 0f32;
                        let mut d64 = 0f64;
                        for b in 0..16 {
                            let p = e4m3(xq[c + b]) * e4m3(wq[c + b]);
                            d = e4m3(xq[c + b]).mul_add(e4m3(wq[c + b]), d);
                            d64 += p as f64;
                        }
                        let s = ue8m0_prod(xs[c / 32], ws[c / 32]);
                        (if mode == Mode::DropScale { 1.0 } else { s }, d, d64)
                    }
                };
                acc = scale.mul_add(d, acc);
                sum64 += scale as f64 * d64;
            }
            c += 512;
        }
        lanes[lane] = acc;
    }
    (warp_sum(lanes, mode == Mode::LaneSwap), sum64)
}

// ------------------------------------------------------------------ one synthetic problem

struct Case {
    fmt: Fmt,
    t: usize,
    top_k: usize,
    h: usize,
    i: usize,
    gate_cap: f32,
    up_cap: f32,
    w_denom: Option<f32>,
    x_q: Vec<u8>,
    x_s: Vec<u8>,
    x_amax: Vec<f32>,
    w13_q: Vec<u8>,
    w13_s: Vec<u8>,
    w13_amax: Vec<f32>,
    mid_q: Vec<u8>,
    mid_s: Vec<u8>,
    mid_amax: Vec<f32>,
    w2_q: Vec<u8>,
    w2_s: Vec<u8>,
    w2_amax: Vec<f32>,
    idx: Vec<i32>,
    rw: Vec<f32>,
}

fn rbytes(rng: &mut Rng, n: usize) -> Vec<u8> {
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

/// packed values: random FP4 pairs / FP8 bytes with the NaN codes (0x7f, 0xff) replaced
fn qdata(fmt: Fmt, rng: &mut Rng, n_elems: usize) -> Vec<u8> {
    match fmt {
        Fmt::Nv => rbytes(rng, n_elems / 2),
        Fmt::Mx => (0..n_elems)
            .map(|_| {
                let b = rng.next_u64() as u8;
                let exp = 3 + (b >> 3) % 9; // 2^-4 .. 2^4: keeps sums far from the bf16 range
                (b & 0x80) | (exp << 3) | (b & 7)
            })
            .collect(),
    }
}

/// block scales: e4m3 in 2^-3..2^2 (NVFP4), UE8M0 bytes within 125..129 (MXFP8)
fn sdata(fmt: Fmt, rng: &mut Rng, n_blocks: usize) -> Vec<u8> {
    (0..n_blocks)
        .map(|_| {
            let b = rng.next_u64() as u8;
            match fmt {
                Fmt::Nv => ((4 + (b >> 3) % 6) << 3) | (b & 7),
                Fmt::Mx => 125 + b % 5,
            }
        })
        .collect()
}

fn amax(rng: &mut Rng, n: usize, zero_every: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            if zero_every > 0 && i % zero_every == 1 {
                0.0
            } else {
                1.0 + 0.5 * rng.unit()
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn make_case(
    fmt: Fmt,
    rng: &mut Rng,
    t: usize,
    top_k: usize,
    h: usize,
    i: usize,
    caps: bool,
    denom: bool,
) -> Case {
    let sd = match fmt {
        Fmt::Nv => 16,
        Fmt::Mx => 32,
    };
    let pairs = t * top_k;
    let bad = [-1, E as i32, E as i32 + 5, i32::MAX, i32::MIN];
    let idx: Vec<i32> = (0..pairs)
        .map(|_| {
            // E = 5 experts against up to 9 slots: experts repeat across slots and rows
            let r = rng.next_u64();
            if r.is_multiple_of(9) {
                bad[(r >> 8) as usize % bad.len()]
            } else {
                ((r >> 16) % E as u64) as i32
            }
        })
        .collect();
    Case {
        fmt,
        t,
        top_k,
        h,
        i,
        gate_cap: if caps { 30.0 } else { 0.0 },
        up_cap: if caps { 8.0 } else { 0.0 },
        w_denom: if denom { Some(0.75) } else { None },
        x_q: qdata(fmt, rng, t * h),
        x_s: sdata(fmt, rng, t * h / sd),
        x_amax: amax(rng, t, 3),
        w13_q: qdata(fmt, rng, E * 2 * i * h),
        w13_s: sdata(fmt, rng, E * 2 * i * h / sd),
        w13_amax: amax(rng, E, 0),
        mid_q: qdata(fmt, rng, pairs * i),
        mid_s: sdata(fmt, rng, pairs * i / sd),
        mid_amax: amax(rng, pairs, 4),
        w2_q: qdata(fmt, rng, E * h * i),
        w2_s: sdata(fmt, rng, E * h * i / sd),
        w2_amax: amax(rng, E, 0),
        idx,
        rw: (0..pairs).map(|_| 0.5 + 0.5 * rng.unit()).collect(),
    }
}

impl Case {
    /// bytes per row of `k` packed elements, and scale bytes per row
    fn rb(&self, k: usize) -> (usize, usize) {
        match self.fmt {
            Fmt::Nv => (k / 2, k / 16),
            Fmt::Mx => (k, k / 32),
        }
    }
    fn valid(&self, p: usize) -> Option<usize> {
        let e = self.idx[p];
        if e < 0 || e as usize >= E {
            None
        } else {
            Some(e as usize)
        }
    }
    fn outer(&self, amax_row: f32, w_amax: f32) -> f32 {
        let wd = self.w_denom.unwrap_or(1.0);
        (amax_row * (1.0 / 1536.0)) * (w_amax / wd)
    }
}


/// Rewrite packed rows so two groups of lanes hold huge, exactly opposite partial sums: the second
/// group of 16-element chunks repeats the first with the weights negated, and both groups' block
/// scales are set to 2^15 (NVFP4) / 2^16 (MXFP8) against ~1 elsewhere.  Whatever order the lanes
/// are added in, the cancellation leaves the rounding of the huge terms in the result, so a
/// reordered reduction moves it by far more than a bf16 ulp (random data moves it only about once
/// in 10^4 outputs, which would make a reordering control a coin flip).
fn cancel_rows(fmt: Fmt, q: &mut [u8], s: &mut [u8], rows: usize, k: usize, negate: bool) {
    let (rb, sb) = match fmt {
        Fmt::Nv => (k / 2, k / 16),
        Fmt::Mx => (k, k / 32),
    };
    for r in 0..rows {
        let (qr, sr) = (&mut q[r * rb..(r + 1) * rb], &mut s[r * sb..(r + 1) * sb]);
        match fmt {
            Fmt::Nv => {
                // lane 1 = chunk 16..32 (bytes 8..16), lane 2 = chunk 32..48 (bytes 16..24)
                for b in 0..8 {
                    qr[16 + b] = if negate { qr[8 + b] ^ 0x88 } else { qr[8 + b] };
                }
                sr[1] = 0x78;
                sr[2] = 0x78;
            }
            Fmt::Mx => {
                // blocks 0 and 1 (lanes 0..4); block 1 = -block 0
                for b in 0..32 {
                    qr[32 + b] = if negate { qr[b] ^ 0x80 } else { qr[b] };
                }
                sr[0] = 135;
                sr[1] = 135;
            }
        }
    }
}

impl Case {
    fn cancel(&mut self) {
        let (fmt, t, h, i) = (self.fmt, self.t, self.h, self.i);
        let pairs = t * self.top_k;
        cancel_rows(fmt, &mut self.x_q, &mut self.x_s, t, h, false);
        cancel_rows(fmt, &mut self.w13_q, &mut self.w13_s, E * 2 * i, h, true);
        cancel_rows(fmt, &mut self.mid_q, &mut self.mid_s, pairs, i, false);
        cancel_rows(fmt, &mut self.w2_q, &mut self.w2_s, E * h, i, true);
    }
}

fn swiglu(g: f32, u: f32, gate_cap: f32, up_cap: f32) -> f32 {
    let gc = if gate_cap > 0.0 { gate_cap * (g / gate_cap).tanh() } else { g };
    let sig = 1.0 / (1.0 + (-g).exp());
    let uc = if up_cap > 0.0 { up_cap * (u / up_cap).tanh() } else { u };
    bf(gc * sig * uc)
}

fn swiglu64(g: f64, u: f64, gate_cap: f32, up_cap: f32) -> f64 {
    let (gcap, ucap) = (gate_cap as f64, up_cap as f64);
    let gc = if gcap > 0.0 { gcap * (g / gcap).tanh() } else { g };
    let sig = 1.0 / (1.0 + (-g).exp());
    let uc = if ucap > 0.0 { ucap * (u / ucap).tanh() } else { u };
    gc * sig * uc
}

/// (f32 model as bf16 bits, float64 value) of `w13`: `[pair, I]`
fn model_w13(c: &Case, mode: Mode) -> (Vec<u16>, Vec<f64>) {
    let (xb, xsb) = c.rb(c.h);
    let mut bits = vec![0u16; c.t * c.top_k * c.i];
    let mut f64s = vec![0f64; bits.len()];
    for p in 0..c.t * c.top_k {
        let Some(e) = c.valid(p) else { continue };
        let t = p / c.top_k;
        for n in 0..c.i {
            let mut gu = [(0f32, 0f64); 2];
            for (k, r) in [2 * n, 2 * n + 1].into_iter().enumerate() {
                let row = e * 2 * c.i + r;
                gu[k] = row_dot(
                    c.fmt,
                    &c.x_q[t * xb..(t + 1) * xb],
                    &c.x_s[t * xsb..(t + 1) * xsb],
                    &c.w13_q[row * xb..(row + 1) * xb],
                    &c.w13_s[row * xsb..(row + 1) * xsb],
                    c.h,
                    mode,
                );
            }
            let (g, u, g64, u64v) = match c.fmt {
                Fmt::Nv => {
                    let o = c.outer(c.x_amax[t], c.w13_amax[e]);
                    (bf(gu[0].0 * o), bf(gu[1].0 * o), gu[0].1 * o as f64, gu[1].1 * o as f64)
                }
                Fmt::Mx => (bf(gu[0].0), bf(gu[1].0), gu[0].1, gu[1].1),
            };
            bits[p * c.i + n] = f32_to_bf16(swiglu(g, u, c.gate_cap, c.up_cap));
            f64s[p * c.i + n] = swiglu64(g64, u64v, c.gate_cap, c.up_cap);
        }
    }
    (bits, f64s)
}

/// (f32 model as bf16 bits, float64 value) of `w2`: `[t, H]`
fn model_w2(c: &Case, mode: Mode) -> (Vec<u16>, Vec<f64>) {
    let (mb, msb) = c.rb(c.i);
    let mut bits = vec![0u16; c.t * c.h];
    let mut f64s = vec![0f64; bits.len()];
    for t in 0..c.t {
        for n in 0..c.h {
            let mut sum = 0f32;
            let mut sum64 = 0f64;
            for j in 0..c.top_k {
                let p = t * c.top_k + j;
                let Some(e) = c.valid(p) else { continue };
                let row = e * c.h + n;
                let (ds, d64) = row_dot(
                    c.fmt,
                    &c.mid_q[p * mb..(p + 1) * mb],
                    &c.mid_s[p * msb..(p + 1) * msb],
                    &c.w2_q[row * mb..(row + 1) * mb],
                    &c.w2_s[row * msb..(row + 1) * msb],
                    c.i,
                    mode,
                );
                let (eo, e64) = match c.fmt {
                    Fmt::Nv => {
                        let o = c.outer(c.mid_amax[p], c.w2_amax[e]);
                        (bf(ds * o), d64 * o as f64)
                    }
                    Fmt::Mx => (bf(ds), d64),
                };
                sum = c.rw[p].mul_add(eo, sum);
                sum64 += c.rw[p] as f64 * e64;
            }
            bits[t * c.h + n] = f32_to_bf16(sum);
            f64s[t * c.h + n] = sum64;
        }
    }
    (bits, f64s)
}

// ------------------------------------------------------------------ device side

fn up<T: Copy>(v: &[T]) -> DeviceBuf {
    let b = DeviceBuf::new((v.len().max(1)) * std::mem::size_of::<T>()).unwrap();
    if !v.is_empty() {
        b.copy_from_host(v).unwrap();
    }
    b
}

fn sentinel16(n: usize) -> DeviceBuf {
    up(&vec![0xFFFFu16; n])
}

fn down16(b: &DeviceBuf, n: usize) -> Vec<u16> {
    let mut v = vec![0u16; n];
    b.copy_to_host(&mut v).unwrap();
    v
}

struct Dev {
    x_q: DeviceBuf,
    x_s: DeviceBuf,
    x_amax: DeviceBuf,
    w13_q: DeviceBuf,
    w13_s: DeviceBuf,
    w13_amax: DeviceBuf,
    mid_q: DeviceBuf,
    mid_s: DeviceBuf,
    mid_amax: DeviceBuf,
    w2_q: DeviceBuf,
    w2_s: DeviceBuf,
    w2_amax: DeviceBuf,
    idx: DeviceBuf,
    rw: DeviceBuf,
    denom: DeviceBuf,
}

fn upload(c: &Case) -> Dev {
    Dev {
        x_q: up(&c.x_q),
        x_s: up(&c.x_s),
        x_amax: up(&c.x_amax),
        w13_q: up(&c.w13_q),
        w13_s: up(&c.w13_s),
        w13_amax: up(&c.w13_amax),
        mid_q: up(&c.mid_q),
        mid_s: up(&c.mid_s),
        mid_amax: up(&c.mid_amax),
        w2_q: up(&c.w2_q),
        w2_s: up(&c.w2_s),
        w2_amax: up(&c.w2_amax),
        idx: up(&c.idx),
        rw: up(&c.rw),
        denom: up(&[c.w_denom.unwrap_or(1.0)]),
    }
}

fn off<T>(b: &DeviceBuf, n: usize) -> *const T {
    unsafe { (b.as_ptr() as *const T).add(n) }
}

/// Run `w13` on rows `r0..r0+t` of the case (a slice of the problem; pointer offsets only).
fn run_w13(s: &Stream, c: &Case, d: &Dev, r0: usize, t: usize, out: &DeviceBuf, out_off: usize) {
    let (xb, xsb) = c.rb(c.h);
    let denom: *const f32 = if c.w_denom.is_some() { d.denom.as_ptr() as *const f32 } else { std::ptr::null() };
    let o = (out.as_ptr() as *mut u16).wrapping_add(out_off) as *mut c_void;
    unsafe {
        match c.fmt {
            Fmt::Nv => mma::moed_w13_nvfp4(
                s,
                off::<u8>(&d.x_q, r0 * xb) as *const c_void,
                off::<u8>(&d.x_s, r0 * xsb) as *const c_void,
                off::<f32>(&d.x_amax, r0),
                d.w13_q.as_ptr() as *const c_void,
                d.w13_s.as_ptr() as *const c_void,
                d.w13_amax.as_ptr() as *const f32,
                denom,
                off::<i32>(&d.idx, r0 * c.top_k),
                o,
                t,
                E,
                c.top_k,
                c.h,
                c.i,
                c.gate_cap,
                c.up_cap,
            ),
            Fmt::Mx => mma::moed_w13_mxfp8(
                s,
                off::<u8>(&d.x_q, r0 * xb) as *const c_void,
                off::<u8>(&d.x_s, r0 * xsb) as *const c_void,
                d.w13_q.as_ptr() as *const c_void,
                d.w13_s.as_ptr() as *const c_void,
                off::<i32>(&d.idx, r0 * c.top_k),
                o,
                t,
                E,
                c.top_k,
                c.h,
                c.i,
                c.gate_cap,
                c.up_cap,
            ),
        }
        .unwrap();
    }
}

fn run_w2(s: &Stream, c: &Case, d: &Dev, r0: usize, t: usize, out: &DeviceBuf, out_off: usize) {
    let (mb, msb) = c.rb(c.i);
    let p0 = r0 * c.top_k;
    let denom: *const f32 = if c.w_denom.is_some() { d.denom.as_ptr() as *const f32 } else { std::ptr::null() };
    let o = (out.as_ptr() as *mut u16).wrapping_add(out_off) as *mut c_void;
    unsafe {
        match c.fmt {
            Fmt::Nv => mma::moed_w2_nvfp4(
                s,
                off::<u8>(&d.mid_q, p0 * mb) as *const c_void,
                off::<u8>(&d.mid_s, p0 * msb) as *const c_void,
                off::<f32>(&d.mid_amax, p0),
                d.w2_q.as_ptr() as *const c_void,
                d.w2_s.as_ptr() as *const c_void,
                d.w2_amax.as_ptr() as *const f32,
                denom,
                off::<i32>(&d.idx, p0),
                off::<f32>(&d.rw, p0),
                o,
                t,
                E,
                c.top_k,
                c.h,
                c.i,
            ),
            Fmt::Mx => mma::moed_w2_mxfp8(
                s,
                off::<u8>(&d.mid_q, p0 * mb) as *const c_void,
                off::<u8>(&d.mid_s, p0 * msb) as *const c_void,
                d.w2_q.as_ptr() as *const c_void,
                d.w2_s.as_ptr() as *const c_void,
                off::<i32>(&d.idx, p0),
                off::<f32>(&d.rw, p0),
                o,
                t,
                E,
                c.top_k,
                c.h,
                c.i,
            ),
        }
        .unwrap();
    }
}

// ------------------------------------------------------------------ comparison

/// bf16 bit patterns as a monotone integer, for "within one ulp"
fn ord(b: u16) -> i32 {
    if b & 0x8000 != 0 {
        -((b & 0x7fff) as i32)
    } else {
        b as i32
    }
}

#[derive(Default, Clone, Copy)]
struct Stat {
    n: usize,
    exact: usize,
    ulp1: usize,
    bad_f32: usize,
    bad_f64: usize,
}

impl Stat {
    fn add(&mut self, o: Stat) {
        self.n += o.n;
        self.exact += o.exact;
        self.ulp1 += o.ulp1;
        self.bad_f32 += o.bad_f32;
        self.bad_f64 += o.bad_f64;
    }
}

/// `max_ulp` is 0 for kernels that must match the f32 model bit for bit, 1 where a libm call sits
/// in the middle; the float64 bound is 3 % of the value plus 3 % of the case's rms.
fn compare(got: &[u16], want: &[u16], want64: &[f64], max_ulp: i32) -> Stat {
    let rms = (want64.iter().map(|v| v * v).sum::<f64>() / want64.len().max(1) as f64).sqrt();
    let mut st = Stat { n: got.len(), ..Default::default() };
    for k in 0..got.len() {
        let dif = (ord(got[k]) - ord(want[k])).abs();
        if dif == 0 {
            st.exact += 1;
        } else if dif <= 1 {
            st.ulp1 += 1;
        }
        if dif > max_ulp {
            st.bad_f32 += 1;
        }
        let g = bf16_to_f32(got[k]) as f64;
        if !g.is_finite() || (g - want64[k]).abs() > 0.03 * want64[k].abs() + 0.03 * rms {
            st.bad_f64 += 1;
        }
    }
    st
}

fn flip_one_bit(v: &mut [u16]) {
    let at = v.len() / 2;
    v[at] ^= 1 << 3;
}

// ------------------------------------------------------------------ driver

struct Run {
    fails: usize,
    cases: usize,
    words: usize,
    w13: Stat,
    w2: Stat,
}

fn main() {
    knobs::scan();
    let quick = std::env::args().any(|a| a == "--quick");
    let t0 = Instant::now();
    let s = Stream::new().expect("stream");
    let mut rng = Rng(0x1ee7_c0de);
    let mut run = Run { fails: 0, cases: 0, words: 0, w13: Stat::default(), w2: Stat::default() };

    let (ts, tks, shapes): (Vec<usize>, Vec<usize>, Vec<(usize, usize)>) = if quick {
        (vec![1, 16], vec![2, 9], vec![(2304, 96), (64, 1152)])
    } else {
        (
            vec![1, 2, 4, 8, 16],
            vec![2, 3, 4, 6, 8, 9],
            // (2304, 96): Inkling's H, I <= one 512-element pass; (512, 64); (256, 1152): Inkling's
            // I = 1152 = 2.25 passes, so lanes 0..7 run three `c += 512` passes in `w2` and the
            // rest two
            vec![(2304, 96), (512, 64), (256, 1152)],
        )
    };

    for fmt in [Fmt::Nv, Fmt::Mx] {
        for &(h, i) in &shapes {
            for &t in &ts {
                for &tk in &tks {
                    // 0: soft caps, no w_denom; 1: no caps, w_denom; 2: caps and w_denom on
                    // cancelling data
                    for variant in 0..3 {
                        let mut c = make_case(fmt, &mut rng, t, tk, h, i, variant != 1, variant != 0);
                        if variant == 2 {
                            c.cancel();
                        }
                        let d = upload(&c);
                        let pairs = t * tk;
                        let o13 = sentinel16(pairs * i);
                        let o2 = sentinel16(t * h);
                        run_w13(&s, &c, &d, 0, t, &o13, 0);
                        run_w2(&s, &c, &d, 0, t, &o2, 0);
                        s.sync().unwrap();
                        let (g13, g2) = (down16(&o13, pairs * i), down16(&o2, t * h));
                        let (m13, f13) = model_w13(&c, Mode::Normal);
                        let (m2, f2) = model_w2(&c, Mode::Normal);
                        // the float64 bound does not apply to the cancelling data: its f32 rounding
                        // error is the point (the f32 model, which it must match bit for bit, is
                        // the check there)
                        let mut s13 = compare(&g13, &m13, &f13, 1);
                        let mut s2 = compare(&g2, &m2, &f2, 0);
                        if variant == 2 {
                            s13.bad_f64 = 0;
                            s2.bad_f64 = 0;
                        }
                        // row invariance: T single-row calls write the same bits
                        let r13 = sentinel16(pairs * i);
                        let r2 = sentinel16(t * h);
                        for r in 0..t {
                            run_w13(&s, &c, &d, r, 1, &r13, r * tk * i);
                            run_w2(&s, &c, &d, r, 1, &r2, r * h);
                        }
                        s.sync().unwrap();
                        let inv13 = down16(&r13, pairs * i) == g13;
                        let inv2 = down16(&r2, t * h) == g2;
                        let ok = s13.bad_f32 == 0 && s13.bad_f64 == 0 && s2.bad_f32 == 0 && s2.bad_f64 == 0 && inv13 && inv2;
                        run.cases += 1;
                        run.words += g13.len() + g2.len();
                        run.w13.add(s13);
                        run.w2.add(s2);
                        if !ok {
                            let cancel = variant == 2;
                            run.fails += 1;
                            println!(
                                "FAIL {:?} T={t} top_k={tk} H={h} I={i} caps={} denom={}: w13 f32-bad {} f64-bad {} / {}, w2 f32-bad {} f64-bad {} / {}, rows invariant: w13 {inv13} w2 {inv2}, cancelling data {cancel}",
                                fmt, c.gate_cap > 0.0, c.w_denom.is_some(),
                                s13.bad_f32, s13.bad_f64, s13.n, s2.bad_f32, s2.bad_f64, s2.n
                            );
                        }
                    }
                }
            }
        }
    }

    // ---- negative controls: each must be caught, for both formats ----
    let mut ctl_fail = 0;
    for (fmt, (ch, ci)) in [Fmt::Nv, Fmt::Mx]
        .into_iter()
        .flat_map(|f| [(f, (2304, 96)), (f, (256, 1152))])
    {
        let mut c = make_case(fmt, &mut rng, 4, 8, ch, ci, true, fmt == Fmt::Nv);
        c.cancel();
        let d = upload(&c);
        let (pairs, t, h, i) = (c.t * c.top_k, c.t, c.h, c.i);
        let o13 = sentinel16(pairs * i);
        let o2 = sentinel16(t * h);
        run_w13(&s, &c, &d, 0, t, &o13, 0);
        run_w2(&s, &c, &d, 0, t, &o2, 0);
        s.sync().unwrap();
        let (g13, g2) = (down16(&o13, pairs * i), down16(&o2, t * h));
        // sanity: the unmodified model passes
        let (m13, f13) = model_w13(&c, Mode::Normal);
        let (m2, f2) = model_w2(&c, Mode::Normal);
        let base13 = compare(&g13, &m13, &f13, 1);
        let base2 = compare(&g2, &m2, &f2, 0);
        // the cancelling data has no float64 bound (see above)
        if base13.bad_f32 + base2.bad_f32 != 0 {
            println!("FAIL control base {fmt:?} H={ch} I={ci}: the unmodified model disagrees with the kernels");
            ctl_fail += 1;
        }
        for (name, mode, on13) in [
            ("drop block scales", Mode::DropScale, true),
            ("drop last 512-pass", Mode::DropLastPass, true),
            ("drop block scales", Mode::DropScale, false),
            ("drop last 512-pass", Mode::DropLastPass, false),
            ("swap lanes 1,2 in the warp reduce", Mode::LaneSwap, false),
        ] {
            let (got, st) = if on13 {
                let (m, f) = model_w13(&c, mode);
                (g13.clone(), compare(&g13, &m, &f, 1))
            } else {
                let (m, f) = model_w2(&c, mode);
                (g2.clone(), compare(&g2, &m, &f, 0))
            };
            let _ = got;
            // the lane swap only has to move the bit-exact model; the others also the f64 bound
            let caught = if mode == Mode::LaneSwap { st.bad_f32 > 0 } else { st.bad_f32 > 0 && st.bad_f64 > 0 };
            println!(
                "control {fmt:?} H={ch} I={ci} {}: {name}: {} of {} differ from the f32 model, {} outside the f64 bound -> {}",
                if on13 { "w13" } else { "w2" },
                st.bad_f32,
                st.n,
                st.bad_f64,
                if caught { "caught" } else { "MISSED" }
            );
            if !caught {
                ctl_fail += 1;
            }
        }
        // a one-bit flip in the kernel output
        let mut f2v = g2.clone();
        flip_one_bit(&mut f2v);
        let st = compare(&f2v, &m2, &f2, 0);
        let mut f13v = g13.clone();
        flip_one_bit(&mut f13v);
        let st13 = compare(&f13v, &m13, &f13, 1);
        let caught = st.bad_f32 > 0 && st13.bad_f32 > 0;
        println!("control {fmt:?} H={ch} I={ci}: bit flip in the outputs -> {}", if caught { "caught" } else { "MISSED" });
        if !caught {
            ctl_fail += 1;
        }
    }

    println!(
        "{} cases, {} output words; w13 {}/{} exact, {} within 1 ulp; w2 {}/{} exact; {} failing cases, {} missed controls ({:.1} s)",
        run.cases, run.words, run.w13.exact, run.w13.n, run.w13.ulp1, run.w2.exact, run.w2.n, run.fails, ctl_fail,
        t0.elapsed().as_secs_f64()
    );
    if run.fails == 0 && ctl_fail == 0 {
        println!("inkmoedcheck: PASS");
    } else {
        println!("inkmoedcheck: FAIL");
        std::process::exit(1);
    }
}
