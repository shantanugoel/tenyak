//! A/B check of the chunked Gated DeltaNet kernel (`kernels/tenyak_gdn.cu`) at
//! the real model's shapes: the chunk path with the prepass inverse
//! (`TENYAK_GDN_INV=1`, default) and with the in-loop forward substitution
//! (`=0`) against the sequential recurrent kernel, plus an fp64 CPU recurrence
//! for one head of one sequence and a negative control.  Two packed sequences
//! of lengths that are not multiples of the chunk, with non-zero initial
//! states, so the segment and state paths are exercised.
//!
//! ```text
//! ./target/release/gdncheck [--t 4096] [--bench 5]
//! ```

use std::os::raw::c_void;
use std::time::Instant;

use tenyak_cuda::{bf16_to_f32, f32_to_bf16, kernels, DeviceBuf, Stream};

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

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    let t = arg(&args, "--t", 4096);
    let bench = arg(&args, "--bench", 5);
    let chunk = arg(&args, "--chunk", 64);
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

    // returns (out, final state, best ms)
    let run = |mode: &str, bbuf: &DeviceBuf, iters: usize| -> (Vec<f32>, Vec<f32>, f64) {
        let mut best = f64::MAX;
        for _ in 0..iters.max(1) {
            st.copy_from_host(&state0).unwrap();
            s.sync().unwrap();
            let t0 = Instant::now();
            if mode == "rec" {
                kernels::gdn_recurrent(
                    &s, qd.as_ptr() as *const c_void, kd.as_ptr() as *const c_void, vd.as_ptr() as *const c_void,
                    ad.as_ptr() as *const c_void, bbuf.as_ptr() as *const c_void, ald.as_ptr() as *const f32,
                    dtd.as_ptr() as *const f32, sld.as_ptr() as *const i32, st.as_ptr() as *mut f32, out.as_ptr(),
                    ws.as_ptr(), wsb, t, hk, hv, dk, dv,
                )
                .unwrap();
            } else {
                std::env::set_var("TENYAK_GDN_INV", mode);
                kernels::gdn_chunk(
                    &s, qd.as_ptr() as *const c_void, kd.as_ptr() as *const c_void, vd.as_ptr() as *const c_void,
                    ad.as_ptr() as *const c_void, bbuf.as_ptr() as *const c_void, ald.as_ptr() as *const f32,
                    dtd.as_ptr() as *const f32, sld.as_ptr() as *const i32, st.as_ptr() as *mut f32, out.as_ptr(),
                    ws.as_ptr(), wsb, t, hk, hv, dk, dv, chunk,
                )
                .unwrap();
            }
            s.sync().unwrap();
            best = best.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        let mut ob = vec![0u16; t * hv * dv];
        out.copy_to_host(&mut ob).unwrap();
        let mut sb = vec![0f32; state0.len()];
        st.copy_to_host(&mut sb).unwrap();
        (ob.into_iter().map(bf16_to_f32).collect(), sb, best)
    };
    let (o_rec, s_rec, ms_rec) = run("rec", &bd, 1);
    let (o_old, s_old, ms_old) = run("0", &bd, bench);
    let (o_new, s_new, ms_new) = run("1", &bd, bench);
    println!("T {t}: recurrent {ms_rec:.2} ms  chunk(forward-subst) {ms_old:.3} ms  chunk(prepass inverse) {ms_new:.3} ms  -> {:.2}x", ms_old / ms_new);

    let maxdiff = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(a, b)| (a - b).abs() as f64).fold(0f64, f64::max);
    let maxabs = |x: &[f32]| x.iter().map(|a| a.abs() as f64).fold(0f64, f64::max);
    let mo = maxabs(&o_rec);
    let ms = maxabs(&s_rec);
    let (eo_old, eo_new) = (maxdiff(&o_old, &o_rec), maxdiff(&o_new, &o_rec));
    let (es_old, es_new) = (maxdiff(&s_old, &s_rec), maxdiff(&s_new, &s_rec));
    let ulp = mo * 2f64.powi(-8);
    println!("vs recurrent: out  old {eo_old:.3e} new {eo_new:.3e} (max|out| {mo:.3e}, bf16 ulp {ulp:.3e})");
    println!("              state old {es_old:.3e} new {es_new:.3e} (max|state| {ms:.3e})");

    // fp64 recurrence: head `hh`, the slot-1 sequence (rows [0, split))
    let hh = 5usize;
    let kh = hh / (hv / hk);
    let mut sref = vec![0f64; dk * dv];
    for i in 0..dk * dv {
        sref[i] = state0[(hv + hh) * dk * dv + i] as f64;
    }
    let (mut e64_old, mut e64_new, mut e64_rec, mut m64) = (0f64, 0f64, 0f64, 0f64);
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
            let idx = (r * hv + hh) * dv + e;
            m64 = m64.max(o.abs());
            e64_rec = e64_rec.max((o_rec[idx] as f64 - o).abs());
            e64_old = e64_old.max((o_old[idx] as f64 - o).abs());
            e64_new = e64_new.max((o_new[idx] as f64 - o).abs());
        }
    }
    println!("vs fp64 (head {hh}, {split} rows): recurrent {e64_rec:.3e} old {e64_old:.3e} new {e64_new:.3e} (max|out| {m64:.3e})");

    // negative control: one row's beta logit for one head
    let mut bbad = b.clone();
    let row = split + 100;
    bbad[row * hv + 7] = rb(bbad[row * hv + 7] + 4.0);
    let bbd = up_bf(&bbad);
    let (o_bad, _, _) = run("1", &bbd, 1);
    let dneg = (0..dv).map(|e| (o_bad[(row * hv + 7) * dv + e] - o_new[(row * hv + 7) * dv + e]).abs() as f64).fold(0f64, f64::max);
    let neg = dneg > 4.0 * ulp.max(eo_old);
    println!("negative control (row {row} head 7 beta shifted): out diff {dneg:.3e} -> {}", if neg { "rejected" } else { "NOT DETECTED" });

    // the pipelined chunk kernel (default) against the unpipelined one with the
    // same pre-pass inverse: same products in the same order, so bitwise equal
    std::env::set_var("TENYAK_GDN_CHUNK2", "0");
    let (o_c1, s_c1, ms_c1) = run("1", &bd, bench);
    std::env::remove_var("TENYAK_GDN_CHUNK2");
    let nb_o = o_c1.iter().zip(&o_new).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    let nb_s = s_c1.iter().zip(&s_new).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
    println!("unpipelined chunk kernel {ms_c1:.3} ms: {nb_o} out and {nb_s} state values differ bitwise from the default");
    let bitwise = nb_o == 0 && nb_s == 0;

    let ok = bitwise && eo_new <= 2.0 * eo_old.max(ulp) && es_new <= 2.0 * es_old.max(1e-6 * ms) && e64_new <= 2.0 * e64_old.max(m64 * 2f64.powi(-8)) && neg;
    println!("{}", if ok { "gdncheck: PASS" } else { "gdncheck: FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
