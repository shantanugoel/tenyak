//! Check of the small-T MoE path (`k_moed_up` + `k_moed_down`, routed and
//! shared experts in two launches) at the real model's shapes against
//!
//! * the unfused path the engine used before: the grouped routed-expert
//!   kernels plus the shared expert as cuBLASLt GEMMs and elementwise ops;
//! * an fp64 reference with upstream's bf16 rounding points, on every token.
//!
//! Plus run-to-run bitwise determinism of the fused path and a negative
//! control (one routing weight changed).
//!
//! ```text
//! ./target/release/moedcheck [--t 1] [--bench 20]
//! ```

use std::os::raw::c_void;
use std::time::Instant;

use tenyak_cuda::testutil::Diff;
use tenyak_cuda::{bf16_to_f32, f32_to_bf16, kernels, ops, DeviceBuf, Lt, Stream};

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
fn rb(x: f64) -> f64 {
    bf16_to_f32(f32_to_bf16(x as f32)) as f64
}
fn up(v: &[u16]) -> DeviceBuf {
    let b = DeviceBuf::new(v.len() * 2).unwrap();
    b.copy_from_host(v).unwrap();
    b
}
fn down(b: &DeviceBuf, n: usize) -> Vec<f32> {
    let mut v = vec![0u16; n];
    b.copy_to_host(&mut v).unwrap();
    v.into_iter().map(bf16_to_f32).collect()
}
fn silu(v: f64) -> f64 {
    v / (1.0 + (-v).exp())
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    let t = arg(&args, "--t", 1);
    let bench = arg(&args, "--bench", 20);
    let (e, k, h, i, is) = (256usize, 8usize, 2048usize, 512usize, 512usize);
    let mut rng = Rng(11);
    let mut gen = |n: usize, sc: f32| -> Vec<u16> { (0..n).map(|_| f32_to_bf16(rng.unit() * sc)).collect() };
    let x = gen(t * h, 1.0);
    let wgu = gen(e * 2 * i * h, 0.05);
    let wd = gen(e * h * i, 0.05);
    let wsg = gen(is * h, 0.05);
    let wsu = gen(is * h, 0.05);
    let wsd = gen(h * is, 0.05);
    let wse = gen(h, 0.05);
    let mut idx = vec![0i32; t * k];
    let mut wts = vec![0u16; t * k];
    let mut rng2 = Rng(5);
    for r in 0..t {
        let mut chosen: Vec<i32> = Vec::new();
        while chosen.len() < k {
            let ex = ((rng2.unit() + 1.0) * 0.5 * e as f32) as i32 % e as i32;
            if !chosen.contains(&ex) {
                chosen.push(ex);
            }
        }
        for j in 0..k {
            idx[r * k + j] = chosen[j];
            wts[r * k + j] = f32_to_bf16((rng2.unit() + 1.0) * 0.1);
        }
    }
    let s = Stream::new().unwrap();
    let lt = Lt::new(64).unwrap();
    let (dx, dgu, dd, dsg, dsu, dsd, dse) = (up(&x), up(&wgu), up(&wd), up(&wsg), up(&wsu), up(&wsd), up(&wse));
    let didx = DeviceBuf::new(t * k * 4).unwrap();
    didx.copy_from_host(&idx).unwrap();
    let dw = up(&wts);
    let ws_bytes = kernels::moe_workspace_bytes(t, e, k, h, i).max(kernels::moe_decode_workspace_bytes(t, k, i, is));
    let ws = DeviceBuf::new(ws_bytes).unwrap();
    let out_new = DeviceBuf::new(t * h * 2).unwrap();
    let dbg_e = DeviceBuf::new(t * h * 2).unwrap();
    let dbg_s = DeviceBuf::new(t * h * 2).unwrap();
    let (eo, sg, su, sd, sgl, out_old) = (
        DeviceBuf::new(t * h * 2).unwrap(),
        DeviceBuf::new(t * is * 2).unwrap(),
        DeviceBuf::new(t * is * 2).unwrap(),
        DeviceBuf::new(t * h * 2).unwrap(),
        DeviceBuf::new(t * 2).unwrap(),
        DeviceBuf::new(t * h * 2).unwrap(),
    );
    let p = |b: &DeviceBuf| b.as_ptr() as *const c_void;

    let run_new = |w: &DeviceBuf| {
        kernels::moe_decode(
            &s, p(&dx), didx.as_ptr() as *const i32, p(w), p(&dgu), p(&dd), p(&dsg), p(&dsu), p(&dsd), p(&dse),
            out_new.as_ptr(), dbg_e.as_ptr(), dbg_s.as_ptr(), ws.as_ptr(), ws.bytes(), t, k, h, i, is,
        )
        .unwrap();
    };
    let run_old = || {
        kernels::moe_experts(&s, p(&dx), p(&dw), didx.as_ptr() as *const i32, p(&dgu), p(&dd), eo.as_ptr(), ws.as_ptr(), ws.bytes(), t, e, k, h, i).unwrap();
        lt.gemm_bf16_raw(&s, p(&dx), p(&dsg), sg.as_ptr(), t, is, h).unwrap();
        lt.gemm_bf16_raw(&s, p(&dx), p(&dsu), su.as_ptr(), t, is, h).unwrap();
        ops::silu_mul(&s, p(&sg), p(&su), sg.as_ptr(), t * is).unwrap();
        lt.gemm_bf16_raw(&s, p(&sg), p(&dsd), sd.as_ptr(), t, h, is).unwrap();
        lt.gemm_bf16_raw(&s, p(&dx), p(&dse), sgl.as_ptr(), t, 1, h).unwrap();
        ops::sigmoid(&s, sgl.as_ptr(), t).unwrap();
        ops::mul_row_scalar(&s, p(&sd), p(&sgl), sd.as_ptr(), t, h).unwrap();
        ops::add(&s, p(&eo), p(&sd), out_old.as_ptr(), t * h).unwrap();
    };
    run_old();
    run_new(&dw);
    s.sync().unwrap();
    let o_old = down(&out_old, t * h);
    let o_new = down(&out_new, t * h);
    let e_new = down(&dbg_e, t * h);
    let e_old = down(&eo, t * h);
    run_new(&dw);
    s.sync().unwrap();
    let o_new2 = down(&out_new, t * h);
    let det = o_new.iter().zip(&o_new2).all(|(a, b)| a.to_bits() == b.to_bits());

    // timings
    let time = |f: &dyn Fn()| {
        let mut best = f64::MAX;
        for _ in 0..bench.max(1) {
            s.sync().unwrap();
            let t0 = Instant::now();
            f();
            s.sync().unwrap();
            best = best.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        best
    };
    let ms_old = time(&|| run_old());
    let ms_new = time(&|| run_new(&dw));

    // fp64 reference with upstream's roundings
    let f = |v: &[u16], n: usize| bf16_to_f32(v[n]) as f64;
    let mut r_out = vec![0f64; t * h];
    let mut r_eo = vec![0f64; t * h];
    for r in 0..t {
        let xr = |c: usize| f(&x, r * h + c);
        let mlp = |g_rows: &dyn Fn(usize, usize) -> f64, u_rows: &dyn Fn(usize, usize) -> f64, ni: usize| -> Vec<f64> {
            (0..ni)
                .map(|n| {
                    let g = rb((0..h).map(|c| g_rows(n, c) * xr(c)).sum());
                    let u = rb((0..h).map(|c| u_rows(n, c) * xr(c)).sum());
                    rb(rb(silu(g)) * u)
                })
                .collect()
        };
        let mut acc = vec![0f64; h];
        for j in 0..k {
            let ex = idx[r * k + j] as usize;
            let hv = mlp(&|n, c| f(&wgu, (ex * 2 * i + n) * h + c), &|n, c| f(&wgu, (ex * 2 * i + i + n) * h + c), i);
            let w = f(&wts, r * k + j);
            for n in 0..h {
                let d = rb((0..i).map(|c| f(&wd, (ex * h + n) * i + c) * hv[c]).sum());
                acc[n] += d * w;
            }
        }
        let hs = mlp(&|n, c| f(&wsg, n * h + c), &|n, c| f(&wsu, n * h + c), is);
        let sig = rb(1.0 / (1.0 + (-rb((0..h).map(|c| f(&wse, c) * xr(c)).sum())).exp()));
        for n in 0..h {
            let so = rb((0..is).map(|c| f(&wsd, n * is + c) * hs[c]).sum());
            let e1 = rb(acc[n]);
            r_eo[r * h + n] = e1;
            r_out[r * h + n] = rb(e1 + rb(so * sig));
        }
    }
    let stats = |o: &[f32], refv: &[f64]| {
        let mut d = Diff::new();
        for (a, b) in o.iter().zip(refv) {
            d.push(*a as f64, *b);
        }
        (d.max_abs, (o.len() - d.differ) as f64 / o.len() as f64)
    };
    let mref = r_out.iter().fold(0f64, |m, v| m.max(v.abs()));
    let ulp = mref * 2f64.powi(-8);
    let (eo_old, xo_old) = stats(&o_old, &r_out);
    let (eo_new, xo_new) = stats(&o_new, &r_out);
    let (ee_old, xe_old) = stats(&e_old, &r_eo);
    let (ee_new, xe_new) = stats(&e_new, &r_eo);
    println!("T {t}: unfused {ms_old:.3} ms  fused {ms_new:.3} ms  -> {:.2}x", ms_old / ms_new);
    println!("vs fp64 (all {t} tokens), max|out| {mref:.3e}, bf16 ulp there {ulp:.3e}:");
    println!("  out      unfused max err {eo_old:.3e} exact {:.1}%   fused max err {eo_new:.3e} exact {:.1}%", 100.0 * xo_old, 100.0 * xo_new);
    println!("  experts  unfused max err {ee_old:.3e} exact {:.1}%   fused max err {ee_new:.3e} exact {:.1}%", 100.0 * xe_old, 100.0 * xe_new);
    if args.iter().any(|a| a == "--debug") {
        let g = down(&sgl, t);
        for r in 0..t {
            let xr = |c: usize| bf16_to_f32(x[r * h + c]) as f64;
            let lg: f64 = (0..h).map(|c| bf16_to_f32(wse[c]) as f64 * xr(c)).sum();
            println!("  token {r}: gpu sig {} ref sig {} (logit {lg:.5})", g[r], rb(1.0 / (1.0 + (-rb(lg)).exp())));
            let ex = (0..h).filter(|&n| (o_old[r * h + n] as f64 - r_out[r * h + n]).abs() == 0.0).count();
            println!("  token {r}: unfused out exact {ex}/{h}");
        }
    }
    println!("fused run-to-run: {}", if det { "bitwise identical" } else { "DIFFERS" });

    // negative control: one routing weight of the last token
    let mut wbad = wts.clone();
    let jj = (t - 1) * k + 3;
    wbad[jj] = f32_to_bf16(bf16_to_f32(wbad[jj]) + 0.25);
    let dwb = up(&wbad);
    run_new(&dwb);
    s.sync().unwrap();
    let o_bad = down(&out_new, t * h);
    let (eb, _) = stats(&o_bad, &r_out);
    let neg = eb > 4.0 * eo_old.max(ulp);
    println!("negative control (routing weight changed): max err {eb:.3e} -> {}", if neg { "rejected" } else { "NOT DETECTED" });
    // `old.max(ulp)` would drop a NaN `old`
    let old_finite = eo_old.is_finite() && ee_old.is_finite();
    let ok = det && neg && old_finite && eo_new <= 2.0 * eo_old.max(ulp) && ee_new <= 2.0 * ee_old.max(ulp) && xo_new >= 0.9 * xo_old;
    println!("{}", if ok { "moedcheck: PASS" } else { "moedcheck: FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
