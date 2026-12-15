//! A/B check of the routed-expert kernels at the real model's shapes: the
//! pipelined prefill GEMM (`pipe=1`, `pipe_min_t=1`) against the original
//! grouped kernels (`pipe=0`) on identical inputs, plus an fp64 CPU reference on
//! sampled tokens and a negative control.  Routing is skewed (Zipf-like) the way
//! real routers are.  A separate 256-row probe checks the default cutoff: T=255
//! takes the BM16 narrow tile, T=256 the pipelined BM128 kernel, and an explicit
//! grouped arm at T=256 covers BM64; each default call must agree bit for bit
//! with the matching explicit arm.  Every call reports its observed path
//! through `MoeRan`.
//!
//! ```text
//! ./target/release/moecheck [--t 4096] [--bench 5]
//! ```

use std::os::raw::c_void;
use std::time::Instant;

use tenyak_cuda::kernels::{self, MoeOpts, MoeRan};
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

#[derive(Default)]
struct PathTally {
    bm16: usize,
    bm64: usize,
    bm128_pipe: usize,
    unexpected: usize,
}

fn tally(t: &mut PathTally, ran: MoeRan) {
    let n = ran.bm16 as u8 + ran.bm64 as u8 + ran.bm128_pipe as u8;
    if n != 1 {
        t.unexpected += 1;
    } else if ran.bm16 {
        t.bm16 += 1;
    } else if ran.bm64 {
        t.bm64 += 1;
    } else {
        t.bm128_pipe += 1;
    }
}

/// The A/B verifier: the grouped arm must be one grouped tile (BM16 or BM64), the pipelined
/// arm BM128, and the outputs equal.
fn verify_pipe_pair(grouped: MoeRan, pipe: MoeRan, equal: bool) -> bool {
    equal
        && (grouped.bm16 ^ grouped.bm64)
        && !grouped.bm128_pipe
        && pipe.bm128_pipe
        && !pipe.bm16
        && !pipe.bm64
}

fn expected_grouped(t: usize) -> MoeRan {
    if t <= 255 {
        MoeRan { bm16: true, ..MoeRan::default() }
    } else {
        MoeRan { bm64: true, ..MoeRan::default() }
    }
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

    // the cutoff probe has its own 256-row inputs, routing, workspace and output
    let probe_rows = 256usize;
    let mut prng = Rng(17);
    let px: Vec<f32> = (0..probe_rows * h).map(|_| rb(prng.unit())).collect();
    let mut pidx = vec![0i32; probe_rows * k];
    let mut pwts = vec![0f32; probe_rows * k];
    for r in 0..probe_rows {
        let mut chosen: Vec<i32> = Vec::new();
        while chosen.len() < k {
            let u = (prng.unit() + 1.0) * 0.5;
            let ex = if uniform { (u * e as f32) as i32 % e as i32 } else { ((u * u) * e as f32) as i32 % e as i32 };
            if !chosen.contains(&ex) {
                chosen.push(ex);
            }
        }
        for j in 0..k {
            pidx[r * k + j] = chosen[j];
            pwts[r * k + j] = rb((prng.unit() + 1.0) * 0.1);
        }
    }
    let pxd = up_bf(&px);
    let pwtd = up_bf(&pwts);
    let pidd = DeviceBuf::new(pidx.len() * 4).unwrap();
    pidd.copy_from_host(&pidx).unwrap();
    let pwsb = kernels::moe_workspace_bytes(probe_rows, e, k, h, i);
    let pws = DeviceBuf::new(pwsb).unwrap();
    let pout = DeviceBuf::new(probe_rows * h * 2).unwrap();

    // run `rows` tokens from the given buffers and report the observed path
    #[allow(clippy::too_many_arguments)]
    let run_on = |xd: &DeviceBuf, idd: &DeviceBuf, wtd: &DeviceBuf, outd: &DeviceBuf,
                  wsd: &DeviceBuf, wsb: usize, rows: usize, opts: MoeOpts, iters: usize|
     -> (Vec<f32>, f64, MoeRan) {
        let mut best = f64::MAX;
        let mut ran = MoeRan::default();
        for _ in 0..iters.max(1) {
            s.sync().unwrap();
            let t0 = Instant::now();
            ran = kernels::moe_experts_with_opts(
                &s, xd.as_ptr() as *const c_void, wtd.as_ptr() as *const c_void,
                idd.as_ptr() as *const i32, gud.as_ptr() as *const c_void,
                dd.as_ptr() as *const c_void, outd.as_ptr(), wsd.as_ptr(), wsb, rows, e, k, h, i,
                opts,
            )
            .unwrap();
            s.sync().unwrap();
            best = best.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        let mut bits = vec![0u16; rows * h];
        outd.copy_to_host(&mut bits).unwrap();
        (bits.into_iter().map(bf16_to_f32).collect(), best, ran)
    };

    let opts_grouped = MoeOpts { pipe: Some(false), pipe_min_t: None };
    let opts_pipe = MoeOpts { pipe: Some(true), pipe_min_t: Some(1) };
    let opts_default = MoeOpts::default();
    let mut paths = PathTally::default();
    let mut arms_ok = true;

    let (o_old, ms_old, ran_old) = run_on(&xd, &idd, &wtd, &out, &ws, wsb, t, opts_grouped, bench);
    let (o_new, ms_new, ran_new) = run_on(&xd, &idd, &wtd, &out, &ws, wsb, t, opts_pipe, bench);
    tally(&mut paths, ran_old);
    tally(&mut paths, ran_new);
    let want_grouped = expected_grouped(t);
    let want_pipe = MoeRan { bm128_pipe: true, ..MoeRan::default() };
    let main_arms = ran_old == want_grouped && ran_new == want_pipe;
    arms_ok &= main_arms;
    let flops = (t * k * 2 * (2 * i * h + h * i)) as f64;
    println!(
        "T {t}: grouped {ms_old:.3} ms ({:.1} TFLOP/s)  pipe {ms_new:.3} ms ({:.1} TFLOP/s)  -> {:.2}x  paths old={ran_old:?} new={ran_new:?}{}",
        flops / ms_old / 1e9,
        flops / ms_new / 1e9,
        ms_old / ms_new,
        if main_arms { "" } else { " (MISMATCH)" }
    );

    // default-cutoff probe: T=255 takes BM16, T=256 takes the BM128 pipelined kernel
    let (pdef255, _, ran_def255) = run_on(&pxd, &pidd, &pwtd, &pout, &pws, pwsb, 255, opts_default, 1);
    let (pexp255, _, ran_exp255) = run_on(&pxd, &pidd, &pwtd, &pout, &pws, pwsb, 255, opts_grouped, 1);
    let (pdef256, _, ran_def256) = run_on(&pxd, &pidd, &pwtd, &pout, &pws, pwsb, 256, opts_default, 1);
    let (pexp256, _, ran_exp256) = run_on(&pxd, &pidd, &pwtd, &pout, &pws, pwsb, 256, opts_pipe, 1);
    let (_pgrp256, _, ran_grp256) = run_on(&pxd, &pidd, &pwtd, &pout, &pws, pwsb, 256, opts_grouped, 1);
    for ran in [ran_def255, ran_exp255, ran_def256, ran_exp256, ran_grp256] {
        tally(&mut paths, ran);
    }
    let eq255 = pdef255.iter().zip(&pexp255).all(|(a, b)| a.to_bits() == b.to_bits());
    let eq256 = pdef256.iter().zip(&pexp256).all(|(a, b)| a.to_bits() == b.to_bits());
    let probe_ok = ran_def255 == want_model_bm16()
        && ran_exp255 == want_model_bm16()
        && ran_def256 == want_pipe
        && ran_exp256 == want_pipe
        && ran_grp256 == want_model_bm64()
        && eq255
        && eq256;
    arms_ok &= probe_ok;
    println!(
        "cutoff probe (256-row buffers): T=255 default={ran_def255:?} explicit-grouped={ran_exp255:?} equal={eq255}; T=256 default={ran_def256:?} explicit-pipe={ran_exp256:?} equal={eq256}; explicit-grouped T=256={ran_grp256:?}"
    );

    // fp64 reference with upstream's bf16 roundings, sampled tokens (main t buffers)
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
    // negative control: reroute one token's first expert (main t buffers, pipe arm)
    let mut bad = idx.clone();
    bad[(t / 2) * k] = (bad[(t / 2) * k] + 1) % e as i32;
    while bad[(t / 2) * k + 1..(t / 2) * k + k].contains(&bad[(t / 2) * k]) {
        bad[(t / 2) * k] = (bad[(t / 2) * k] + 1) % e as i32;
    }
    let bd = DeviceBuf::new(bad.len() * 4).unwrap();
    bd.copy_from_host(&bad).unwrap();
    let (o_bad, _, ran_bad) = run_on(&xd, &bd, &wtd, &out, &ws, wsb, t, opts_pipe, 1);
    tally(&mut paths, ran_bad);
    arms_ok &= ran_bad == want_pipe;
    let rowdiff = (0..h).map(|n| (o_bad[(t / 2) * h + n] - o_new[(t / 2) * h + n]).abs()).fold(0f32, f32::max);
    let neg = rowdiff as f64 > 4.0 * ulp;
    println!("negative control (token {} rerouted): row diff {rowdiff:.3e} -> {}", t / 2, if neg { "rejected" } else { "NOT DETECTED" });

    println!(
        "moe path tally: bm16={} bm64={} bm128_pipe={} unexpected={}",
        paths.bm16, paths.bm64, paths.bm128_pipe, paths.unexpected
    );
    // the verifier must reject the same arm twice and a zero mask
    let bm16 = MoeRan { bm16: true, ..MoeRan::default() };
    let bm64 = MoeRan { bm64: true, ..MoeRan::default() };
    let pipe = MoeRan { bm128_pipe: true, ..MoeRan::default() };
    let zero = MoeRan::default();
    let verifier_ok = verify_pipe_pair(bm16, pipe, true)
        && verify_pipe_pair(bm64, pipe, true)
        && !verify_pipe_pair(bm16, bm16, true)
        && !verify_pipe_pair(pipe, pipe, true)
        && !verify_pipe_pair(zero, zero, true)
        && !verify_pipe_pair(zero, pipe, true);
    println!(
        "verifier controls: same arm twice rejected, zero mask rejected -> {}",
        if verifier_ok { "ok" } else { "FAILED" }
    );

    let tally_ok = paths.unexpected == 0 && paths.bm16 > 0 && paths.bm64 > 0 && paths.bm128_pipe > 0;
    let fp64_ok = e_new <= 2.0 * ulp.max(e_old);
    let pair_verdict = verify_pipe_pair(ran_old, ran_new, fp64_ok);
    let ok = arms_ok && tally_ok && verifier_ok && neg && fp64_ok && pair_verdict;
    println!("{}", if ok { "moecheck: PASS" } else { "moecheck: FAIL" });
    if !ok {
        std::process::exit(1);
    }
}

fn want_model_bm16() -> MoeRan {
    MoeRan { bm16: true, ..MoeRan::default() }
}

fn want_model_bm64() -> MoeRan {
    MoeRan { bm64: true, ..MoeRan::default() }
}
