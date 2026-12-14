//! Kernel-level check of the tensor-core tile-union QSA attention
//! (`kernels/tenyak_qsa_tc.cu`) at the real model's shapes.
//!
//! Builds a synthetic KV cache and indexer selections with the real structure
//! (top-512 groups of 4 tokens, scored by a smooth function so adjacent queries
//! share most groups, plus the tail group), runs the FMA kernel and the
//! tensor-core kernel on the same inputs, and compares both against an fp64
//! CPU reference on sampled rows.  A negative control corrupts one selection
//! and must be detected.
//!
//! ```text
//! ./target/release/qsatccheck [--ctx 16384] [--t 1024] [--bench 3]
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
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(|v| v.parse().unwrap())
        .unwrap_or(d)
}

fn hash(a: u64) -> f32 {
    let mut r = Rng(a);
    r.unit()
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    let ctx = arg(&args, "--ctx", 16384);
    let t = arg(&args, "--t", 1024);
    let bench = arg(&args, "--bench", 3);
    let (hq, hkv, d, budget, ratio) = (16usize, 2usize, 256usize, 2048usize, 4usize);
    let w = budget + ratio - 1;
    let max_len = ctx + 8;
    let p0 = ctx - t; // first query position
    let mut rng = Rng(42);

    // KV cache [1][max_len][hkv][d], q [t][hq][d]
    let kv_n = max_len * hkv * d;
    let kc: Vec<f32> = (0..kv_n).map(|_| rng.unit()).collect();
    let vc: Vec<f32> = (0..kv_n).map(|_| rng.unit()).collect();
    let qv: Vec<f32> = (0..t * hq * d).map(|_| rng.unit() * 0.6).collect();
    let rb = |x: f32| bf16_to_f32(f32_to_bf16(x));
    let kc: Vec<f32> = kc.into_iter().map(rb).collect();
    let vc: Vec<f32> = vc.into_iter().map(rb).collect();
    let qv: Vec<f32> = qv.into_iter().map(rb).collect();

    // selections
    let gsel = budget / ratio;
    let mut idx = vec![-1i32; t * w];
    for r in 0..t {
        let p = p0 + r;
        let qc = p + 1;
        let cg = qc / ratio;
        let row = &mut idx[r * w..(r + 1) * w];
        let k_sel = gsel.min(cg);
        let mut gs: Vec<(f32, usize)> = (0..cg)
            .map(|g| {
                // smooth in the query position: a per-group base plus a slow drift
                let s = hash(g as u64 * 7 + 1) + 0.15 * hash((g as u64) << 20 ^ (p as u64 / 16));
                (s, g)
            })
            .collect();
        gs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        for (j, &(_, g)) in gs.iter().take(k_sel).enumerate() {
            for e in 0..ratio {
                row[j * ratio + e] = (g * ratio + e) as i32;
            }
        }
        for e in 0..ratio - 1 {
            let tp = cg * ratio + e;
            row[budget + e] = if tp < qc { tp as i32 } else { -1 };
        }
    }

    let up_bf = |v: &[f32]| {
        let bits: Vec<u16> = v.iter().map(|x| f32_to_bf16(*x)).collect();
        let b = DeviceBuf::new(bits.len() * 2).unwrap();
        b.copy_from_host(&bits).unwrap();
        b
    };
    let up_i = |v: &[i32]| {
        let b = DeviceBuf::new(v.len() * 4).unwrap();
        b.copy_from_host(v).unwrap();
        b
    };
    let s = Stream::new().unwrap();
    let kcd = up_bf(&kc);
    let vcd = up_bf(&vc);
    let qd = up_bf(&qv);
    // the call's own k/v rows are written into the cache by the kernel entry;
    // pass exactly what the cache already holds
    let krows: Vec<f32> = kc[p0 * hkv * d..(p0 + t) * hkv * d].to_vec();
    let vrows: Vec<f32> = vc[p0 * hkv * d..(p0 + t) * hkv * d].to_vec();
    let kr = up_bf(&krows);
    let vr = up_bf(&vrows);
    let slot = up_i(&vec![0i32; t]);
    let pos = up_i(&(0..t).map(|r| (p0 + r) as i32).collect::<Vec<_>>());
    let kvlen = up_i(&[p0 as i32]);

    let ws_bytes = kernels::qsa_attention_workspace_bytes(t, 1, hq, hkv, d, w);
    let attn_ws = DeviceBuf::new(ws_bytes.max(256)).unwrap();

    let run = |sel: &DeviceBuf, mode: &str, iters: usize| -> (Vec<f32>, f64) {
        std::env::set_var("TENYAK_QSA_ATTN", mode);
        let out = DeviceBuf::new(t * hq * d * 2).unwrap();
        let mut best = f64::MAX;
        for _ in 0..iters.max(1) {
            s.sync().unwrap();
            let t0 = Instant::now();
            kernels::qsa_attention(
                &s, qd.as_ptr() as *const c_void, kr.as_ptr() as *const c_void,
                vr.as_ptr() as *const c_void, sel.as_ptr() as *const i32, kcd.as_ptr(),
                vcd.as_ptr(), slot.as_ptr() as *const i32, pos.as_ptr() as *const i32,
                kvlen.as_ptr() as *mut i32, out.as_ptr(), t, 1, max_len, hq, hkv, d, w,
                attn_ws.as_ptr(), ws_bytes,
            )
            .unwrap();
            s.sync().unwrap();
            best = best.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        let mut bits = vec![0u16; t * hq * d];
        out.copy_to_host(&mut bits).unwrap();
        (bits.into_iter().map(bf16_to_f32).collect(), best)
    };

    let seld = up_i(&idx);
    let (o_fma, ms_fma) = run(&seld, "fma", bench);
    let (o_tc, ms_tc) = run(&seld, "tc", bench);
    // the split-KV combine (small T): two-pass (default) vs the serial online one
    std::env::set_var("TENYAK_QSA_COMB", "online");
    let (o_onl, ms_onl) = run(&seld, "fma", bench);
    std::env::remove_var("TENYAK_QSA_COMB");
    println!("fma with online combine {ms_onl:.3} ms vs two-pass {ms_fma:.3} ms");
    let flops = (t * hq * w * d * 4) as f64;
    println!(
        "ctx {ctx} T {t}: fma {ms_fma:.2} ms ({:.2} TFLOP/s nominal)   tc {ms_tc:.2} ms ({:.2} TFLOP/s nominal)  -> {:.2}x",
        flops / ms_fma / 1e9,
        flops / ms_tc / 1e9,
        ms_fma / ms_tc
    );

    // fp64 reference on sampled rows
    let scale = 1.0 / (d as f64).sqrt();
    let reference = |sel: &[i32], r: usize, h: usize| -> Vec<f64> {
        let kvh = h / (hq / hkv);
        let qrow = &qv[(r * hq + h) * d..(r * hq + h + 1) * d];
        let ps: Vec<i32> = sel[r * w..(r + 1) * w].iter().copied().filter(|&p| p >= 0).collect();
        let sc: Vec<f64> = ps
            .iter()
            .map(|&p| {
                let kr = &kc[(p as usize * hkv + kvh) * d..(p as usize * hkv + kvh + 1) * d];
                qrow.iter().zip(kr).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * scale
            })
            .collect();
        let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
        let z: f64 = e.iter().sum();
        let mut o = vec![0f64; d];
        for (j, &p) in ps.iter().enumerate() {
            let vr = &vc[(p as usize * hkv + kvh) * d..(p as usize * hkv + kvh + 1) * d];
            for i in 0..d {
                o[i] += e[j] / z * vr[i] as f64;
            }
        }
        o
    };
    let sample: Vec<usize> = (0..48).map(|i| (i * 7919 + 13) % t).chain([0, t - 1]).collect();
    let (mut e_fma, mut e_tc, mut e_ab, mut mref, mut e_onl) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for &r in &sample {
        for h in 0..hq {
            let rf = reference(&idx, r, h);
            for i in 0..d {
                let k = (r * hq + h) * d + i;
                mref = mref.max(rf[i].abs());
                e_fma = e_fma.max((o_fma[k] as f64 - rf[i]).abs());
                e_tc = e_tc.max((o_tc[k] as f64 - rf[i]).abs());
                e_onl = e_onl.max((o_onl[k] as f64 - rf[i]).abs());
            }
        }
    }
    for k in 0..o_fma.len() {
        e_ab = e_ab.max((o_fma[k] - o_tc[k]).abs() as f64);
    }
    // the bf16 output rounding alone is half an ulp of max|ref|
    let ulp = mref * 2f64.powi(-8);
    println!(
        "vs fp64 reference (sampled {} rows x {hq} heads): fma {e_fma:.3e}  tc {e_tc:.3e}  max|ref| {mref:.3e}  bf16 ulp@max {ulp:.3e}",
        sample.len()
    );
    println!("fma vs tc, all rows: max abs {e_ab:.3e}; fma(online combine) vs fp64 {e_onl:.3e}");
    let ok = e_tc <= 2.0 * ulp && e_tc <= 2.0 * e_fma.max(ulp) && e_fma <= 2.0 * e_onl.max(ulp);

    // negative control: drop one selected group from one row -> must differ
    let mut bad = idx.clone();
    let r_bad = t / 2;
    for e in 0..ratio {
        bad[r_bad * w + e] = -1;
    }
    let badd = up_i(&bad);
    let (o_bad, _) = run(&badd, "tc", 1);
    let mut diff = 0f64;
    for k in (r_bad * hq * d)..((r_bad + 1) * hq * d) {
        diff = diff.max((o_bad[k] - o_tc[k]).abs() as f64);
    }
    let mut other = 0f64;
    for k in 0..o_bad.len() {
        if k / (hq * d) != r_bad {
            other = other.max((o_bad[k] - o_tc[k]).abs() as f64);
        }
    }
    let neg_ok = diff > 0.0 && other == 0.0;
    println!(
        "negative control (row {r_bad} loses one group): row diff {diff:.3e} (must be > 0), other rows {other:.3e} (must be 0) -> {}",
        if neg_ok { "rejected" } else { "NOT DETECTED" }
    );
    println!("{}", if ok && neg_ok { "qsatccheck: PASS" } else { "qsatccheck: FAIL" });
    if !(ok && neg_ok) {
        std::process::exit(1);
    }
}
