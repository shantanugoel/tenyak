//! Issue #36: does the FP8 skinny GEMM halve the drafter's weight traffic?
//!
//! The DFlash2 drafter runs at M <= 8, where its GEMMs are weight-bandwidth
//! bound: `docs/BACKLOG.md` §0.3 measures the draft at 3.82 ms for 0.79 GB, i.e.
//! 228 GB/s, the DRAM roof. So halving the weight bytes is the whole win, and
//! the activation side can stay bf16 because it is tiny at M <= 8.
//!
//! `k_skinny_fp8` reads E4M3 weights (8 B/lane) with a per-tensor scale instead
//! of bf16 (16 B/lane) and runs the same fmaf chain, so it is bit-identical to
//! the bf16 kernel on the dequantised weights.
//!
//! ```text
//! tools/gpu ./target/release/skinnyfp8 [--m 8] [--n 6144] [--k 2048] [--bench 200]
//! ```

use std::time::Instant;

use tenyak_cuda::kernels;
use tenyak_cuda::{f32_to_bf16, DeviceBuf, Stream};

fn arg(args: &[String], name: &str, d: usize) -> usize {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(d)
}

/// Round to nearest E4M3, via the fp8 conversion the kernel uses.
fn to_e4m3(x: f32) -> u8 {
    // E4M3 has 3 mantissa bits; round-to-nearest-even on the fp32 value.
    let bits = x.to_bits();
    let sign = ((bits >> 31) as u8) << 7;
    let exp = ((bits >> 23) & 0xff) as i32 - 127;
    let mant = bits & 0x7f_ffff;
    if x == 0.0 {
        return sign;
    }
    let e = (exp + 7).clamp(0, 15) as u8;
    let m = ((mant + 0x10_0000) >> 20) as u8 & 0x7;
    sign | (e << 3) | m
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let m = arg(&args, "--m", 8);
    let n = arg(&args, "--n", 6144);
    let k = arg(&args, "--k", 2048);
    let bench = arg(&args, "--bench", 200);

    let s = Stream::new().expect("stream");
    // Weights: bf16 and the E4M3 quantisation of the same values.
    let wv: Vec<f32> = (0..n * k).map(|i| ((i % 97) as f32 - 48.0) * 0.01).collect();
    let amax = wv.iter().fold(0f32, |a, x| a.max(x.abs())).max(1e-6);
    let scale = amax / 448.0;
    let wb: Vec<u16> = wv.iter().map(|&x| f32_to_bf16(x)).collect();
    let wq: Vec<u8> = wv.iter().map(|&x| to_e4m3(x / scale)).collect();

    let xb: Vec<u16> = (0..m * k).map(|i| f32_to_bf16(((i % 53) as f32 - 26.0) * 0.02)).collect();

    let dwb = DeviceBuf::new(wb.len() * 2).unwrap();
    dwb.copy_from_host(&wb).unwrap();
    let dwq = DeviceBuf::new(wq.len()).unwrap();
    dwq.copy_from_host(&wq).unwrap();
    let dx = DeviceBuf::new(xb.len() * 2).unwrap();
    dx.copy_from_host(&xb).unwrap();
    let dy = DeviceBuf::new(m * n * 2).unwrap();

    // Correctness: the fp8 path must equal the bf16 path on the dequantised
    // weights.  Quantise, dequantise, and compare against the bf16 kernel run on
    // the dequantised bf16 values.
    let deq: Vec<u16> = wq.iter().map(|&q| f32_to_bf16(e4m3_to_f32(q) * scale)).collect();
    let ddeq = DeviceBuf::new(deq.len() * 2).unwrap();
    ddeq.copy_from_host(&deq).unwrap();
    kernels::skinny_gemm(&s, dx.as_ptr(), ddeq.as_ptr(), dy.as_ptr(), m, n, k).unwrap();
    s.sync().unwrap();
    let mut a = vec![0u16; m * n];
    dy.copy_to_host(&mut a).unwrap();
    kernels::skinny_gemm_fp8(&s, dx.as_ptr(), dwq.as_ptr(), scale, dy.as_ptr(), m, n, k).unwrap();
    s.sync().unwrap();
    let mut b = vec![0u16; m * n];
    dy.copy_to_host(&mut b).unwrap();
    let diff = a.iter().zip(&b).filter(|(x, y)| x != y).count();
    println!("m={m} n={n} k={k}: fp8 vs bf16-on-dequantised: {diff} of {} outputs differ", a.len());
    assert_eq!(diff, 0, "the fp8 skinny path is not bit-identical");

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
    let t_bf16 = time(&|| {
        kernels::skinny_gemm(&s, dx.as_ptr(), dwb.as_ptr(), dy.as_ptr(), m, n, k).unwrap();
    });
    let t_fp8 = time(&|| {
        kernels::skinny_gemm_fp8(&s, dx.as_ptr(), dwq.as_ptr(), scale, dy.as_ptr(), m, n, k).unwrap();
    });
    let b16 = (n * k * 2) as f64;
    let b8 = (n * k) as f64;
    println!("  bf16  {t_bf16:8.4} ms   {:7.1} GB/s", b16 / (t_bf16 * 1e-3) / 1e9);
    println!("  fp8   {t_fp8:8.4} ms   {:7.1} GB/s", b8 / (t_fp8 * 1e-3) / 1e9);
    println!("  speedup {:.3}x", t_bf16 / t_fp8);
}

fn e4m3_to_f32(c: u8) -> f32 {
    tenyak_cuda::nvfp4::e4m3_to_f32(c)
}
