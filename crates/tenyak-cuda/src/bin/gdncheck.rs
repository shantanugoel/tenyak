//! A/B check of the chunked Gated DeltaNet kernel (`kernels/tenyak_gdn.cu`) at
//! the real model's shapes: the chunk path with the prepass inverse (`inv=1`,
//! default) and with the in-loop forward substitution (`inv=0`) against the
//! sequential recurrent kernel, the templated chunk2 launch (`chunk2=1`) against
//! the plain inverse chunk, plus an fp64 CPU recurrence for one head of one
//! sequence and a negative control.  Two packed sequences of lengths that are
//! not multiples of the chunk size, with non-zero initial states, so the
//! segment and state paths are exercised.  Every chunk size 16, 32 and 64 runs
//! the same matrix of arms; `GdnRan` proves which launch each call took.
//!
//! ```text
//! ./target/release/gdncheck [--t 4096] [--bench 5]
//! ```

use std::os::raw::c_void;
use std::time::Instant;

use tenyak_cuda::kernels::{self, GdnOpts, GdnRan};
use tenyak_cuda::testutil::{diff, Diff};
use tenyak_cuda::{bf16_to_f32, f32_to_bf16, DeviceBuf, Stream};

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}
fn arg(args: &[String], name: &str, d: usize) -> usize {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(d)
}
fn rb(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}
fn up_bf(v: &[f32]) -> DeviceBuf {
    let bits: Vec<u16> = v.iter().map(|x| f32_to_bf16(*x)).collect();
    let b = DeviceBuf::new(bits.len() * 2).unwrap();
    b.copy_from_host(&bits).unwrap();
    b
}
fn up_f32(v: &[f32]) -> DeviceBuf {
    let b = DeviceBuf::new(v.len() * 4).unwrap();
    b.copy_from_host(v).unwrap();
    b
}
fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
fn softplus(x: f64) -> f64 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

#[derive(Clone, Copy)]
enum Arm {
    Rec,
    Chunk(GdnOpts),
}

#[derive(Default)]
struct Tally {
    chunk_inv0: usize,
    chunk_inv1: usize,
    chunk2: usize,
    unexpected: usize,
}

/// The live A/B verifier: the plain inverse chunk arm must have run the chunk kernel and the
/// chunk2 arm the templated chunk2 kernel, both with the prepass inverse and bit-equal results.
fn verify_inv_chunk2(a: GdnRan, b: GdnRan, equal: bool) -> bool {
    equal && a.inv && a.chunk && !a.chunk2 && b.inv && !b.chunk && b.chunk2
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    let t = arg(&args, "--t", 4096);
    let bench = arg(&args, "--bench", 5);
    let (hk, hv, dk, dv) = (16usize, 32usize, 128usize, 128usize);
    let nslots = 2usize;
    let split = t / 2 + 13; // rows [0, split) are slot 1, the rest slot 0
    let mut rng = Rng(3);
    let q: Vec<f32> = (0..t * hk * dk).map(|_| rb(rng.unit() * 2.0)).collect();
    let k: Vec<f32> = (0..t * hk * dk).map(|_| rb(rng.unit() * 2.0)).collect();
    let v: Vec<f32> = (0..t * hv * dv).map(|_| rb(rng.unit())).collect();
    let a: Vec<f32> = (0..t * hv).map(|_| rb(rng.unit() * 3.0)).collect();
    let b: Vec<f32> = (0..t * hv).map(|_| rb(rng.unit() * 3.0)).collect();
    let a_log: Vec<f32> = (0..hv).map(|i| -2.0 + 3.0 * i as f32 / hv as f32).collect();
    let dt_bias: Vec<f32> = (0..hv).map(|_| rng.unit()).collect();
    let state0: Vec<f32> = (0..nslots * hv * dk * dv).map(|_| rng.unit() * 0.05).collect();
    let slot: Vec<i32> = (0..t).map(|r| if r < split { 1 } else { 0 }).collect();

    let s = Stream::new().unwrap();
    let (qd, kd, vd, ad, bd) = (up_bf(&q), up_bf(&k), up_bf(&v), up_bf(&a), up_bf(&b));
    let ald = up_f32(&a_log);
    let dtd = up_f32(&dt_bias);
    let sld = DeviceBuf::new(t * 4).unwrap();
    sld.copy_from_host(&slot).unwrap();
    let st = DeviceBuf::new(state0.len() * 4).unwrap();
    let out = DeviceBuf::new(t * hv * dv * 2).unwrap();
    let wsb = kernels::gdn_chunk_workspace_bytes_ex(t + 64 * nslots, hv, 64);
    let ws = DeviceBuf::new(wsb).unwrap();

    // returns (out, final state, best ms, observed path)
    let run = |arm: Arm, bbuf: &DeviceBuf, iters: usize, chunk: usize| -> (Vec<f32>, Vec<f32>, f64, GdnRan) {
        let mut best = f64::MAX;
        let mut seen = GdnRan::default();
        for _ in 0..iters.max(1) {
            st.copy_from_host(&state0).unwrap();
            s.sync().unwrap();
            let t0 = Instant::now();
            match arm {
                Arm::Rec => {
                    kernels::gdn_recurrent(
                        &s, qd.as_ptr() as *const c_void, kd.as_ptr() as *const c_void, vd.as_ptr() as *const c_void,
                        ad.as_ptr() as *const c_void, bbuf.as_ptr() as *const c_void, ald.as_ptr() as *const f32,
                        dtd.as_ptr() as *const f32, sld.as_ptr() as *const i32, st.as_ptr() as *mut f32, out.as_ptr(),
                        ws.as_ptr(), wsb, t, hk, hv, dk, dv,
                    )
                    .unwrap();
                }
                Arm::Chunk(opts) => {
                    seen = kernels::gdn_chunk_with_opts(
                        &s, qd.as_ptr() as *const c_void, kd.as_ptr() as *const c_void, vd.as_ptr() as *const c_void,
                        ad.as_ptr() as *const c_void, bbuf.as_ptr() as *const c_void, ald.as_ptr() as *const f32,
                        dtd.as_ptr() as *const f32, sld.as_ptr() as *const i32, st.as_ptr() as *mut f32, out.as_ptr(),
                        ws.as_ptr(), wsb, t, hk, hv, dk, dv, chunk, opts,
                    )
                    .unwrap();
                }
            }
            s.sync().unwrap();
            best = best.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        let mut ob = vec![0u16; t * hv * dv];
        out.copy_to_host(&mut ob).unwrap();
        let mut sb = vec![0f32; state0.len()];
        st.copy_to_host(&mut sb).unwrap();
        (ob.into_iter().map(bf16_to_f32).collect(), sb, best, seen)
    };
    let (o_rec, s_rec, ms_rec, _) = run(Arm::Rec, &bd, 1, 64);

    let maxdiff = |x: &[f32], y: &[f32]| diff(x, y).max_abs as f64;
    let maxabs = |x: &[f32]| x.iter().map(|a| a.abs() as f64).fold(0f64, f64::max);
    let mo = maxabs(&o_rec);
    let ms = maxabs(&s_rec);
    let ulp = mo * 2f64.powi(-8);

    // fp64 recurrence: head `hh`, the slot-1 sequence (rows [0, split)); the
    // same reference serves every chunk size and arm.
    let hh = 5usize;
    let kh = hh / (hv / hk);
    let mut sref = vec![0f64; dk * dv];
    for i in 0..dk * dv {
        sref[i] = state0[(hv + hh) * dk * dv + i] as f64;
    }
    let mut ref_h = vec![0f64; split * dv];
    let mut m64 = 0f64;
    for r in 0..split {
        let qr = &q[(r * hk + kh) * dk..(r * hk + kh + 1) * dk];
        let kr = &k[(r * hk + kh) * dk..(r * hk + kh + 1) * dk];
        let qn = (qr.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() + 1e-6).sqrt();
        let kn = (kr.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() + 1e-6).sqrt();
        let qs: Vec<f64> = qr.iter().map(|x| *x as f64 / qn / (dk as f64).sqrt()).collect();
        let ks: Vec<f64> = kr.iter().map(|x| *x as f64 / kn).collect();
        let beta = sigmoid(b[r * hv + hh] as f64);
        let g = -(a_log[hh] as f64).exp() * softplus(a[r * hv + hh] as f64 + dt_bias[hh] as f64);
        let dec = g.exp();
        for x in sref.iter_mut() {
            *x *= dec;
        }
        for e in 0..dv {
            let mut kv = 0f64;
            for d in 0..dk {
                kv += ks[d] * sref[d * dv + e];
            }
            let delta = (v[(r * hv + hh) * dv + e] as f64 - kv) * beta;
            let mut o = 0f64;
            for d in 0..dk {
                sref[d * dv + e] += ks[d] * delta;
                o += qs[d] * sref[d * dv + e];
            }
            ref_h[r * dv + e] = o;
            m64 = m64.max(o.abs());
        }
    }
    println!("vs recurrent: max|out| {mo:.3e}, bf16 ulp {ulp:.3e}, max|state| {ms:.3e}");

    // negative control input: one row's beta logit for one head
    let mut bbad = b.clone();
    let row = split + 100;
    bbad[row * hv + 7] = rb(bbad[row * hv + 7] + 4.0);
    let bbd = up_bf(&bbad);

    let want_old = GdnRan { inv: false, chunk: true, chunk2: false };
    let want_plain = GdnRan { inv: true, chunk: true, chunk2: false };
    let want_c2 = GdnRan { inv: true, chunk: false, chunk2: true };
    let opts_old = GdnOpts { inv: Some(false), chunk2: Some(false) };
    let opts_plain = GdnOpts { inv: Some(true), chunk2: Some(false) };
    let opts_c2 = GdnOpts { inv: Some(true), chunk2: Some(true) };

    let mut tally = Tally::default();
    let mut arms_ok = true;
    let mut bitwise_ok = true;
    let mut bounds_ok = true;
    let mut neg_ok = true;
    for c in [16usize, 32, 64] {
        let (o_old, s_old, ms_old, ran_old) = run(Arm::Chunk(opts_old), &bd, bench, c);
        let (o_plain, s_plain, ms_plain, ran_plain) = run(Arm::Chunk(opts_plain), &bd, bench, c);
        let (o_c2, s_c2, ms_c2, ran_c2) = run(Arm::Chunk(opts_c2), &bd, bench, c);
        let observed_ok = ran_old == want_old && ran_plain == want_plain && ran_c2 == want_c2;
        arms_ok &= observed_ok;
        for ran in [ran_old, ran_plain, ran_c2] {
            if !ran.inv && ran.chunk && !ran.chunk2 {
                tally.chunk_inv0 += 1;
            } else if ran.inv && ran.chunk && !ran.chunk2 {
                tally.chunk_inv1 += 1;
            } else if ran.inv && !ran.chunk && ran.chunk2 {
                tally.chunk2 += 1;
            } else {
                tally.unexpected += 1;
            }
        }

        let (eo_old, eo_new) = (maxdiff(&o_old, &o_rec), maxdiff(&o_plain, &o_rec));
        let (es_old, es_new) = (maxdiff(&s_old, &s_rec), maxdiff(&s_plain, &s_rec));
        // the templated chunk2 arm computes the same products in the same order
        // as the plain inverse chunk arm: output and final state must be bitwise equal
        let nb_o = o_plain.iter().zip(&o_c2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let nb_s = s_plain.iter().zip(&s_c2).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
        let bitwise = nb_o == 0 && nb_s == 0;
        bitwise_ok &= bitwise;
        arms_ok &= verify_inv_chunk2(ran_plain, ran_c2, bitwise);

        let (mut d_old, mut d_new, mut d_rec) = (Diff::new(), Diff::new(), Diff::new());
        for r in 0..split {
            for e in 0..dv {
                let idx = (r * hv + hh) * dv + e;
                let rf = ref_h[r * dv + e];
                d_rec.push(o_rec[idx] as f64, rf);
                d_old.push(o_old[idx] as f64, rf);
                d_new.push(o_plain[idx] as f64, rf);
            }
        }
        let (e64_old, e64_new, e64_rec) = (d_old.max_abs, d_new.max_abs, d_rec.max_abs);
        // `old.max(ulp)` would drop a NaN `old`
        let finite = [eo_old, es_old, e64_old, e64_rec].iter().all(|e| e.is_finite());
        let bounds = finite
            && eo_new <= 2.0 * eo_old.max(ulp)
            && es_new <= 2.0 * es_old.max(1e-6 * ms)
            && e64_new <= 2.0 * e64_old.max(m64 * 2f64.powi(-8));
        bounds_ok &= bounds;

        // negative control: corrupt one row's beta logit and run the chunk2 arm
        let (o_bad, _, _, _) = run(Arm::Chunk(opts_c2), &bbd, 1, c);
        let at = (row * hv + 7) * dv..(row * hv + 8) * dv;
        let dneg = maxdiff(&o_bad[at.clone()], &o_plain[at]);
        let neg = dneg > 4.0 * ulp.max(eo_old);
        neg_ok &= neg;

        println!(
            "C {c}: recurrent {ms_rec:.2} ms  chunk(forward-subst) {ms_old:.3} ms  chunk(prepass inverse) {ms_plain:.3} ms  chunk2(templated) {ms_c2:.3} ms  -> {:.2}x",
            ms_old / ms_plain
        );
        println!(
            "  arms old={ran_old:?} plain={ran_plain:?} chunk2={ran_c2:?}{}  vs recurrent: out old {eo_old:.3e} new {eo_new:.3e}; state old {es_old:.3e} new {es_new:.3e}; chunk2 vs inverse chunk: {nb_o} out, {nb_s} state bits differ",
            if observed_ok { "" } else { " (MISMATCH)" }
        );
        println!(
            "  vs fp64 (head {hh}, {split} rows): recurrent {e64_rec:.3e} old {e64_old:.3e} new {e64_new:.3e} (max|out| {m64:.3e}); negative control (row {row} head 7 beta shifted): out diff {dneg:.3e} -> {}",
            if neg { "rejected" } else { "NOT DETECTED" }
        );
    }
    println!(
        "gdn path tally: chunk(inv=0)={} chunk(inv=1)={} chunk2(inv=1)={} unexpected={} (3 chunk sizes: 16, 32, 64)",
        tally.chunk_inv0, tally.chunk_inv1, tally.chunk2, tally.unexpected
    );

    // the verifier itself must reject a zero mask and the same arm on both sides
    let chunk_arm = GdnRan { inv: true, chunk: true, chunk2: false };
    let chunk2_arm = GdnRan { inv: true, chunk: false, chunk2: true };
    let zero_arm = GdnRan::default();
    let verifier_ok = verify_inv_chunk2(chunk_arm, chunk2_arm, true)
        && !verify_inv_chunk2(chunk_arm, chunk_arm, true)
        && !verify_inv_chunk2(chunk2_arm, chunk2_arm, true)
        && !verify_inv_chunk2(zero_arm, zero_arm, true)
        && !verify_inv_chunk2(zero_arm, chunk2_arm, true);
    println!(
        "verifier controls: same arm twice rejected, zero mask rejected -> {}",
        if verifier_ok { "ok" } else { "FAILED" }
    );

    let ok = arms_ok && bitwise_ok && bounds_ok && neg_ok && verifier_ok && tally.unexpected == 0
        && tally.chunk_inv0 == 3 && tally.chunk_inv1 == 3 && tally.chunk2 == 3;
    println!("{}", if ok { "gdncheck: PASS" } else { "gdncheck: FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
