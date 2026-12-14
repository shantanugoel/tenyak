//! A/B check of the routed-expert kernels at the real model's shapes: the
//! pipelined prefill GEMM (`TENYAK_MOE_PIPE=1`) against the original kernels
//! (`=0`) on identical inputs, plus an fp64 CPU reference on sampled tokens and
//! a negative control.  Routing is skewed (Zipf-like) the way real routers are.
//!
//! ```text
//! ./target/release/moecheck [--t 4096] [--bench 5]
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

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    let t = arg(&args, "--t", 4096);
    let bench = arg(&args, "--bench", 5);
    let uniform = args.iter().any(|a| a == "--uniform");
    let (e, k, h, i) = (256usize, 8usize, 2048usize, 512usize);
    let mut rng = Rng(7);
    let x: Vec<f32> = (0..t * h).map(|_| rb(rng.unit())).collect();
    let wgu: Vec<f32> = (0..e * 2 * i * h).map(|_| rb(rng.unit() * 0.05)).collect();
    let wd: Vec<f32> = (0..e * h * i).map(|_| rb(rng.unit() * 0.05)).collect();
    // skewed routing: expert = floor(256 * u^2), distinct per token
    let mut idx = vec![0i32; t * k];
    let mut wts = vec![0f32; t * k];
    for r in 0..t {
        let mut chosen: Vec<i32> = Vec::new();
        while chosen.len() < k {
            let u = (rng.unit() + 1.0) * 0.5;
            let ex = if uniform { (u * e as f32) as i32 % e as i32 } else { ((u * u) * e as f32) as i32 % e as i32 };
            if !chosen.contains(&ex) {
                chosen.push(ex);
            }
        }
        for j in 0..k {
            idx[r * k + j] = chosen[j];
            wts[r * k + j] = rb((rng.unit() + 1.0) * 0.1);
        }
    }
    let up_bf = |v: &[f32]| {
        let bits: Vec<u16> = v.iter().map(|x| f32_to_bf16(*x)).collect();
        let b = DeviceBuf::new(bits.len() * 2).unwrap();
        b.copy_from_host(&bits).unwrap();
        b
    };
    let s = Stream::new().unwrap();
    let xd = up_bf(&x);
    let gud = up_bf(&wgu);
    let dd = up_bf(&wd);
    let wtd = up_bf(&wts);
    let idd = DeviceBuf::new(idx.len() * 4).unwrap();
    idd.copy_from_host(&idx).unwrap();
    let wsb = kernels::moe_workspace_bytes(t, e, k, h, i);
    let ws = DeviceBuf::new(wsb).unwrap();
    let out = DeviceBuf::new(t * h * 2).unwrap();

    let run = |ix: &DeviceBuf, pipe: &str, iters: usize| -> (Vec<f32>, f64) {
        std::env::set_var("TENYAK_MOE_PIPE", pipe);
        let mut best = f64::MAX;
        for _ in 0..iters.max(1) {
            s.sync().unwrap();
            let t0 = Instant::now();
            kernels::moe_experts(
                &s, xd.as_ptr() as *const c_void, wtd.as_ptr() as *const c_void,
                ix.as_ptr() as *const i32, gud.as_ptr() as *const c_void,
                dd.as_ptr() as *const c_void, out.as_ptr(), ws.as_ptr(), wsb, t, e, k, h, i,
            )
            .unwrap();
            s.sync().unwrap();
            best = best.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        let mut bits = vec![0u16; t * h];
        out.copy_to_host(&mut bits).unwrap();
        (bits.into_iter().map(bf16_to_f32).collect(), best)
    };
    let (o_old, ms_old) = run(&idd, "0", bench);
    let (o_new, ms_new) = run(&idd, "1", bench);
    let flops = (t * k * 2 * (2 * i * h + h * i)) as f64;
    println!(
        "T {t}: old {ms_old:.3} ms ({:.1} TFLOP/s)  pipe {ms_new:.3} ms ({:.1} TFLOP/s)  -> {:.2}x",
        flops / ms_old / 1e9,
        flops / ms_new / 1e9,
        ms_old / ms_new
    );
    // fp64 reference with upstream's bf16 roundings, sampled tokens
    let mut e_old = 0f64;
    let mut e_new = 0f64;
    let mut mref = 0f64;
    for &r in &[0usize, 1, t / 3, t / 2, t - 1] {
        let mut accv = vec![0f64; h];
        for j in 0..k {
            let ex = idx[r * k + j] as usize;
            let mut hv = vec![0f32; i];
            for n in 0..i {
                let (mut g, mut u) = (0f64, 0f64);
                for kk in 0..h {
                    g += x[r * h + kk] as f64 * wgu[(ex * 2 * i + n) * h + kk] as f64;
                    u += x[r * h + kk] as f64 * wgu[(ex * 2 * i + i + n) * h + kk] as f64;
                }
                let gb = rb(g as f32);
                let sb = rb(gb / (1.0 + (-gb).exp()));
                hv[n] = rb(sb * rb(u as f32));
            }
            for n in 0..h {
                let mut o = 0f64;
                for kk in 0..i {
                    o += hv[kk] as f64 * wd[(ex * h + n) * i + kk] as f64;
                }
                accv[n] += rb(o as f32) as f64 * wts[r * k + j] as f64;
            }
        }
        for n in 0..h {
            mref = mref.max(accv[n].abs());
            e_old = e_old.max((o_old[r * h + n] as f64 - accv[n]).abs());
            e_new = e_new.max((o_new[r * h + n] as f64 - accv[n]).abs());
        }
    }
    let mut ab = 0f64;
    let mut ndiff = 0usize;
    for q in 0..o_old.len() {
        let d = (o_old[q] - o_new[q]).abs() as f64;
        if d > 0.0 {
            ndiff += 1;
        }
        ab = ab.max(d);
    }
    let ulp = mref * 2f64.powi(-8);
    println!("vs fp64 ref (5 tokens): old {e_old:.3e} pipe {e_new:.3e} max|ref| {mref:.3e} ulp {ulp:.3e}");
    println!("old vs pipe: max abs {ab:.3e}, {ndiff} of {} outputs differ (fp32 atomic order)", o_old.len());
    // negative control: reroute one token's first expert
    let mut bad = idx.clone();
    bad[(t / 2) * k] = (bad[(t / 2) * k] + 1) % e as i32;
    while bad[(t / 2) * k + 1..(t / 2) * k + k].contains(&bad[(t / 2) * k]) {
        bad[(t / 2) * k] = (bad[(t / 2) * k] + 1) % e as i32;
    }
    let bd = DeviceBuf::new(bad.len() * 4).unwrap();
    bd.copy_from_host(&bad).unwrap();
    let (o_bad, _) = run(&bd, "1", 1);
    let rowdiff = (0..h).map(|n| (o_bad[(t / 2) * h + n] - o_new[(t / 2) * h + n]).abs()).fold(0f32, f32::max);
    let neg = rowdiff as f64 > 4.0 * ulp;
    println!("negative control (token {} rerouted): row diff {rowdiff:.3e} -> {}", t / 2, if neg { "rejected" } else { "NOT DETECTED" });
    let ok = e_new <= 2.0 * ulp.max(e_old) && neg;
    println!("{}", if ok { "moecheck: PASS" } else { "moecheck: FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
