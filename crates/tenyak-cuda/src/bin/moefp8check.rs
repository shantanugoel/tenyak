//! Check of the FP8 routed-expert kernels at the real model's shapes.
//!
//! The FP8 kernels use each weight as `bf16(f32(q) * s)` (transformers'
//! `Fp8Dequantize`) and otherwise do the bf16 kernels' arithmetic in the same
//! order, so the bar is **bitwise identity** with the bf16 kernels run on the
//! dequantised weights:
//!
//! 1. `fp8_dequant` against a host evaluation of `bf16(e4m3(q) * s)`;
//! 2. `moe_decode_fp8` vs `moe_decode` (T = 1..16, the decode and speculative
//!    verify sizes): output, routed sum and shared output;
//! 3. `moe_experts_fp8` vs the bf16 pipelined grouped GEMM (forced `pipe=1`,
//!    `pipe_min_t=1`) at prefill sizes;
//! 4. run-to-run determinism of both FP8 paths;
//! 5. negative controls: one block scale of one routed expert nudged by one
//!    ulp-ish factor must change the output of each path;
//! 6. a BF16 default-vs-forced probe at T=17 sized for 17 rows: the default
//!    cutoff takes the BM16 narrow tile and the forced arm the BM128 pipelined
//!    kernel, both proven through `MoeRan`.
//!
//! Then kernel timings, bf16 against FP8.
//!
//! ```text
//! tools/gpu ./target/release/moefp8check [--bench 20]
//! ```

use std::os::raw::c_void;
use std::time::Instant;

use tenyak_cuda::kernels::{self, Fp8Scales, MoeOpts, MoeRan};
use tenyak_cuda::nvfp4::e4m3_to_f32;
use tenyak_cuda::testutil::Rng;
use tenyak_cuda::{bf16_to_f32, f32_to_bf16, DeviceBuf, Stream};

fn arg(args: &[String], name: &str, d: usize) -> usize {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(d)
}
fn up<T: Copy>(v: &[T]) -> DeviceBuf {
    let b = DeviceBuf::new(std::mem::size_of_val(v).max(256)).unwrap();
    b.copy_from_host(v).unwrap();
    b
}
fn down16(b: &DeviceBuf, n: usize) -> Vec<u16> {
    let mut v = vec![0u16; n];
    b.copy_to_host(&mut v).unwrap();
    v
}

const BLK: usize = 128;

struct Report {
    fails: usize,
}
impl Report {
    fn check(&mut self, name: &str, ok: bool, detail: String) {
        println!("  [{}] {name}{}", if ok { "ok" } else { "FAIL" }, if detail.is_empty() { String::new() } else { format!(": {detail}") });
        if !ok {
            self.fails += 1;
        }
    }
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

/// The T=17 probe verifier: the narrow default arm must be BM16 and the forced arm BM128.
fn verify_narrow_pipe(narrow: MoeRan, pipe: MoeRan) -> bool {
    narrow.bm16 && !narrow.bm64 && !narrow.bm128_pipe && pipe.bm128_pipe && !pipe.bm16 && !pipe.bm64
}

/// bitwise compare of two bf16 buffers; (equal, mismatches, first index)
fn same(a: &[u16], b: &[u16]) -> (bool, usize, Option<usize>) {
    let mut n = 0;
    let mut first = None;
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        if x != y {
            n += 1;
            first.get_or_insert(i);
        }
    }
    (n == 0, n, first)
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    let bench = arg(&args, "--bench", 20);
    let (e, k, h, i, is) = (256usize, 8usize, 2048usize, 512usize, 512usize);
    let (bi, bh) = (i.div_ceil(BLK), h.div_ceil(BLK));
    let s = Stream::new().unwrap();
    let mut rep = Report { fails: 0 };

    // ---- weights: random E4M3 codes (no NaN), arbitrary fp32 block scales
    let mut rng = Rng(7);
    let mut codes = |n: usize| -> Vec<u8> {
        (0..n)
            .map(|_| loop {
                let c = (rng.next_u64() & 0xff) as u8;
                if c & 0x7f != 0x7f {
                    break c;
                }
            })
            .collect()
    };
    let qgu = codes(e * 2 * i * h);
    let qd = codes(e * h * i);
    let mut rng = Rng(9);
    // realistic magnitudes: |w| = |q| * s with |q| up to 448 and s ~ 1e-4
    let mut scales = |n: usize| -> Vec<f32> { (0..n).map(|_| 1e-4 * (1.0 + rng.unit().abs() * 3.0)).collect() };
    let sgu = scales(e * 2 * bi * bh);
    let sd = scales(e * bh * bi);

    let d_qgu = up(&qgu);
    let d_qd = up(&qd);
    let d_sgu = up(&sgu);
    let d_sd = up(&sd);
    let sc = Fp8Scales { gate_up: d_sgu.as_ptr() as *const f32, down: d_sd.as_ptr() as *const f32 };

    // ---- 1. the dequantised reference weights
    println!("== fp8_dequant vs host bf16(e4m3(q) * s) ==");
    let d_wgu = DeviceBuf::new(e * 2 * i * h * 2).unwrap();
    let d_wd = DeviceBuf::new(e * h * i * 2).unwrap();
    kernels::fp8_dequant(&s, d_qgu.as_ptr(), sc.gate_up, d_wgu.as_ptr(), e * 2 * i, h).unwrap();
    kernels::fp8_dequant(&s, d_qd.as_ptr(), sc.down, d_wd.as_ptr(), e * h, i).unwrap();
    s.sync().unwrap();
    {
        let wgu = down16(&d_wgu, e * 2 * i * h);
        let wd = down16(&d_wd, e * h * i);
        let mut bad = 0usize;
        for x in [0usize, 1, 77, 255] {
            for r in 0..2 * i {
                for c in 0..h {
                    let at = (x * 2 * i + r) * h + c;
                    let sv = sgu[(x * 2 * bi + r / BLK) * bh + c / BLK];
                    if wgu[at] != f32_to_bf16(e4m3_to_f32(qgu[at]) * sv) {
                        bad += 1;
                    }
                }
            }
            for r in 0..h {
                for c in 0..i {
                    let at = (x * h + r) * i + c;
                    let sv = sd[(x * bh + r / BLK) * bi + c / BLK];
                    if wd[at] != f32_to_bf16(e4m3_to_f32(qd[at]) * sv) {
                        bad += 1;
                    }
                }
            }
        }
        rep.check("4 experts' gate_up and down, every element", bad == 0, format!("{bad} mismatches"));
    }

    // ---- shared expert (bf16) and inputs
    let mut rng = Rng(11);
    let mut gen = |n: usize, sc: f32| -> Vec<u16> { (0..n).map(|_| f32_to_bf16(rng.unit() * sc)).collect() };
    let wsg = up(&gen(is * h, 0.05));
    let wsu = up(&gen(is * h, 0.05));
    let wsd = up(&gen(h * is, 0.05));
    let wse = up(&gen(h, 0.05));
    let tmax = 4096usize;
    let x_all = gen(tmax * h, 1.0);
    let sh_all = gen(tmax * h, 0.5);
    let gl_all = gen(tmax, 2.0);
    let mut idx_all = vec![0i32; tmax * k];
    let mut wts_all = vec![0u16; tmax * k];
    let mut rng2 = Rng(5);
    for r in 0..tmax {
        let mut chosen: Vec<i32> = Vec::new();
        while chosen.len() < k {
            let ex = ((rng2.unit() + 1.0) * 0.5 * e as f32) as i32 % e as i32;
            if !chosen.contains(&ex) {
                chosen.push(ex);
            }
        }
        for j in 0..k {
            idx_all[r * k + j] = chosen[j];
            wts_all[r * k + j] = f32_to_bf16((rng2.unit() + 1.0) * 0.1);
        }
    }
    let ws_bytes = kernels::moe_workspace_bytes(tmax, e, k, h, i)
        .max(kernels::moe_decode_workspace_bytes(64, k, i, is));
    let ws = DeviceBuf::new(ws_bytes).unwrap();
    let out_a = DeviceBuf::new(tmax * h * 2).unwrap();
    let out_b = DeviceBuf::new(tmax * h * 2).unwrap();
    let dbg_a = DeviceBuf::new(tmax * h * 2).unwrap();
    let dbg_b = DeviceBuf::new(tmax * h * 2).unwrap();
    let dsh_a = DeviceBuf::new(tmax * h * 2).unwrap();
    let dsh_b = DeviceBuf::new(tmax * h * 2).unwrap();
    let x = up(&x_all);
    let sh = up(&sh_all);
    let gl = up(&gl_all);
    let idx = up(&idx_all);
    let wts = up(&wts_all);
    let null = std::ptr::null_mut::<c_void>();

    let dec_bf16 = |t: usize, out: &DeviceBuf, de: *mut c_void, ds: *mut c_void| {
        kernels::moe_decode(
            &s, x.as_ptr(), idx.as_ptr() as *const i32, wts.as_ptr(), d_wgu.as_ptr(), d_wd.as_ptr(),
            wsg.as_ptr(), wsu.as_ptr(), wsd.as_ptr(), wse.as_ptr(), out.as_ptr(), de, ds,
            ws.as_ptr(), ws.bytes(), t, k, h, i, is,
        )
        .unwrap();
    };
    let dec_fp8 = |t: usize, sc: Fp8Scales, out: &DeviceBuf, de: *mut c_void, ds: *mut c_void| {
        kernels::moe_decode_fp8(
            &s, x.as_ptr(), idx.as_ptr() as *const i32, wts.as_ptr(), d_qgu.as_ptr(), d_qd.as_ptr(), sc,
            wsg.as_ptr(), wsu.as_ptr(), wsd.as_ptr(), wse.as_ptr(), out.as_ptr(), de, ds,
            ws.as_ptr(), ws.bytes(), t, k, h, i, is,
        )
        .unwrap();
    };
    let forced = MoeOpts { pipe: Some(true), pipe_min_t: Some(1) };
    let default = MoeOpts::default();
    let grp_bf16 = |t: usize, out: &DeviceBuf, de: *mut c_void, opts: MoeOpts| -> MoeRan {
        kernels::moe_experts_shared_with_opts(
            &s, x.as_ptr(), wts.as_ptr(), idx.as_ptr() as *const i32, d_wgu.as_ptr(), d_wd.as_ptr(),
            out.as_ptr(), ws.as_ptr(), ws.bytes(), t, e, k, h, i, sh.as_ptr(), gl.as_ptr(), de, opts,
        )
        .unwrap()
    };
    let mut paths = PathTally::default();
    let mut arms_ok = true;
    let grp_fp8 = |t: usize, sc: Fp8Scales, out: &DeviceBuf, de: *mut c_void| {
        kernels::moe_experts_fp8(
            &s, x.as_ptr(), wts.as_ptr(), idx.as_ptr() as *const i32, d_qgu.as_ptr(), d_qd.as_ptr(), sc,
            out.as_ptr(), ws.as_ptr(), ws.bytes(), t, e, k, h, i, sh.as_ptr(), gl.as_ptr(), de,
        )
        .unwrap();
    };

    // ---- 2. decode path
    println!("\n== moe_decode_fp8 vs moe_decode on the dequantised weights (bitwise) ==");
    for t in [1usize, 2, 3, 4, 5, 8, 12, 16] {
        dec_bf16(t, &out_a, dbg_a.as_ptr(), dsh_a.as_ptr());
        dec_fp8(t, sc, &out_b, dbg_b.as_ptr(), dsh_b.as_ptr());
        s.sync().unwrap();
        let n = t * h;
        let (o, on, of) = same(&down16(&out_a, n), &down16(&out_b, n));
        let (r, rn, _) = same(&down16(&dbg_a, n), &down16(&dbg_b, n));
        let (q, qn, _) = same(&down16(&dsh_a, n), &down16(&dsh_b, n));
        rep.check(
            &format!("T={t:<3} out / routed sum / shared"),
            o && r && q,
            if o && r && q { String::new() } else { format!("{on}/{rn}/{qn} mismatches, first out {of:?}") },
        );
    }

    // ---- 3. grouped path
    println!("\n== moe_experts_fp8 vs the bf16 pipelined grouped GEMM (bitwise) ==");
    for t in [17usize, 40, 64, 255, 256, 1000, 4096] {
        let ran = grp_bf16(t, &out_a, dbg_a.as_ptr(), forced);
        tally(&mut paths, ran);
        if ran != (MoeRan { bm128_pipe: true, ..MoeRan::default() }) {
            arms_ok = false;
        }
        grp_fp8(t, sc, &out_b, dbg_b.as_ptr());
        s.sync().unwrap();
        let n = t * h;
        let (o, on, of) = same(&down16(&out_a, n), &down16(&out_b, n));
        let (r, rn, _) = same(&down16(&dbg_a, n), &down16(&dbg_b, n));
        rep.check(
            &format!("T={t:<4} out / routed sum"),
            o && r,
            if o && r { String::new() } else { format!("{on}/{rn} mismatches, first {of:?}") },
        );
    }

    // ---- BF16 default-vs-forced probe at T=17, sized for 17 rows
    println!("\n== BF16 default vs forced at T=17 (narrow vs pipe) ==");
    let (x17, sh17, gl17) = (up(&x_all[..17 * h]), up(&sh_all[..17 * h]), up(&gl_all[..17]));
    let (idx17, wts17) = (up(&idx_all[..17 * k]), up(&wts_all[..17 * k]));
    let ws17 = DeviceBuf::new(kernels::moe_workspace_bytes(17, e, k, h, i)).unwrap();
    let (o17_a, o17_b) = (DeviceBuf::new(17 * h * 2).unwrap(), DeviceBuf::new(17 * h * 2).unwrap());
    let run17 = |out: &DeviceBuf, opts: MoeOpts| -> MoeRan {
        kernels::moe_experts_shared_with_opts(
            &s, x17.as_ptr(), wts17.as_ptr(), idx17.as_ptr() as *const i32, d_wgu.as_ptr(),
            d_wd.as_ptr(), out.as_ptr(), ws17.as_ptr(), ws17.bytes(), 17, e, k, h, i,
            sh17.as_ptr(), gl17.as_ptr(), null, opts,
        )
        .unwrap()
    };
    let ran_narrow = run17(&o17_a, default);
    let ran_pipe = run17(&o17_b, forced);
    tally(&mut paths, ran_narrow);
    tally(&mut paths, ran_pipe);
    let probe_ok = verify_narrow_pipe(ran_narrow, ran_pipe);
    arms_ok &= probe_ok;
    rep.check(
        "T=17 default narrow / forced pipe",
        probe_ok,
        format!("default={ran_narrow:?} forced={ran_pipe:?}"),
    );

    // ---- 4. determinism
    println!("\n== determinism ==");
    for (t, grouped) in [(1usize, false), (16, false), (4096, true)] {
        let run = |out: &DeviceBuf| {
            if grouped {
                grp_fp8(t, sc, out, null)
            } else {
                dec_fp8(t, sc, out, null, null)
            }
        };
        run(&out_a);
        run(&out_b);
        s.sync().unwrap();
        let (ok, n, _) = same(&down16(&out_a, t * h), &down16(&out_b, t * h));
        rep.check(&format!("T={t} two runs"), ok, format!("{n} mismatches"));
    }

    // ---- 5. negative controls: one block scale of token 0's first expert
    println!("\n== negative controls ==");
    {
        let ex = idx_all[0] as usize;
        let mut sgu2 = sgu.clone();
        sgu2[ex * 2 * bi * bh + bi * bh] *= 1.01; // its first up block
        let mut sd2 = sd.clone();
        sd2[ex * bh * bi] *= 1.01; // its first down block
        let d_sgu2 = up(&sgu2);
        let d_sd2 = up(&sd2);
        for (name, sc2) in [
            ("gate_up scale", Fp8Scales { gate_up: d_sgu2.as_ptr() as *const f32, down: sc.down }),
            ("down scale", Fp8Scales { gate_up: sc.gate_up, down: d_sd2.as_ptr() as *const f32 }),
        ] {
            for (t, grouped) in [(1usize, false), (300, true)] {
                if grouped {
                    let ran = grp_bf16(t, &out_a, null, forced);
                    tally(&mut paths, ran);
                    if ran != (MoeRan { bm128_pipe: true, ..MoeRan::default() }) {
                        arms_ok = false;
                    }
                    grp_fp8(t, sc2, &out_b, null);
                } else {
                    dec_bf16(t, &out_a, null, null);
                    dec_fp8(t, sc2, &out_b, null, null);
                }
                s.sync().unwrap();
                let (eq, n, _) = same(&down16(&out_a, t * h), &down16(&out_b, t * h));
                rep.check(&format!("{name} x1.01, T={t}: detected"), !eq, format!("{n} elements differ"));
            }
        }
    }

    // ---- timings
    if bench > 0 {
        println!("\n== kernel time (ms, mean of {bench}) ==");
        // Bytes one decode call reads.  At T > 1 the routed experts overlap
        // across rows, so the read set is the number of *distinct* experts in
        // the first T rows of `idx_all`.  That is deterministic (Rng(5)), so
        // count it rather than using E*(1-(1-k/E)^T), which is only exact in
        // expectation and overstates the real read set by 1.8% at T=4 and 3.0%
        // at T=16.
        let per_expert = (2 * i * h + h * i) as f64;
        let shared = (3 * is * h + h) as f64;
        let distinct = |t: usize| -> f64 {
            let mut seen = vec![false; e];
            for r in 0..t {
                for j in 0..k {
                    seen[idx_all[r * k + j] as usize] = true;
                }
            }
            seen.iter().filter(|&&s| s).count() as f64
        };
        let bytes_bf16 = |t: usize| distinct(t) * per_expert * 2.0 + shared * 2.0;
        let bytes_fp8 = |t: usize| distinct(t) * per_expert + shared * 2.0;
        // Every weight load is `__ldcs` (evict-first): `ld_stream16` for bf16
        // (kernels/tenyak_moe.cu:1299) and `ld_stream8` for fp8 (:1515).  At
        // T=1 the read set is 31.5 MB (FP8) / 56.6 MB (BF16), both over the
        // 24 MiB L2, so these timings are DRAM-bound without any extra effort
        // to make them cold.
        let time = |f: &dyn Fn()| -> f64 {
            f();
            s.sync().unwrap();
            let t0 = Instant::now();
            for _ in 0..bench {
                f();
            }
            s.sync().unwrap();
            t0.elapsed().as_secs_f64() * 1e3 / bench as f64
        };
        for t in [1usize, 4, 16] {
            let a = time(&|| dec_bf16(t, &out_a, null, null));
            let b = time(&|| dec_fp8(t, sc, &out_b, null, null));
            println!(
                "  decode T={t:<5} ({:3.0} distinct experts)  bf16 {a:7.3} ({:6.1} GB/s)  fp8 {b:7.3} ({:6.1} GB/s)  ({:.2}x)",
                distinct(t),
                bytes_bf16(t) / (a * 1e-3) / 1e9,
                bytes_fp8(t) / (b * 1e-3) / 1e9,
                a / b
            );
        }
        for t in [64usize, 512, 4096] {
            let a = time(&|| {
                grp_bf16(t, &out_a, null, default);
            });
            let b = time(&|| grp_fp8(t, sc, &out_b, null));
            println!("  grouped T={t:<4} bf16 {a:7.3}  fp8 {b:7.3}  ({:.2}x)  [bf16 default dispatch]", a / b);
        }
        for t in [64usize, 512] {
            let a = time(&|| {
                grp_bf16(t, &out_a, null, forced);
            });
            println!("  grouped T={t:<4} bf16 pipelined {a:7.3}");
        }
    }

    println!(
        "moe fp8 path tally: bm16={} bm64={} bm128_pipe={} unexpected={}",
        paths.bm16, paths.bm64, paths.bm128_pipe, paths.unexpected
    );
    let narrow = MoeRan { bm16: true, ..MoeRan::default() };
    let pipe = MoeRan { bm128_pipe: true, ..MoeRan::default() };
    let zero = MoeRan::default();
    let verifier_ok = verify_narrow_pipe(narrow, pipe)
        && !verify_narrow_pipe(narrow, narrow)
        && !verify_narrow_pipe(pipe, pipe)
        && !verify_narrow_pipe(zero, zero)
        && !verify_narrow_pipe(zero, pipe);
    println!(
        "verifier controls: same arm twice rejected, zero mask rejected -> {}",
        if verifier_ok { "ok" } else { "FAILED" }
    );
    let tally_ok = paths.unexpected == 0 && paths.bm16 > 0 && paths.bm128_pipe > 0;
    rep.check(
        "bf16 dispatcher paths",
        arms_ok && tally_ok,
        format!("arms_ok={arms_ok} tally_ok={tally_ok}"),
    );
    rep.check("path verifier controls", verifier_ok, String::new());

    let _ = bf16_to_f32(0);
    if rep.fails == 0 {
        println!("\nmoefp8check: PASS");
    } else {
        println!("\nmoefp8check: FAIL ({} checks)", rep.fails);
        std::process::exit(1);
    }
}
