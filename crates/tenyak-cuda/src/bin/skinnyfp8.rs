//! Issue #36: does the FP8 skinny GEMM halve the drafter's weight traffic?
//!
//! The DFlash2 drafter runs at M <= 8, where its GEMMs are weight-bandwidth
//! bound: the draft was measured at 3.82 ms for 0.79 GB (nsys), i.e.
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

/// Round to nearest even E4M3 (OCP `E4M3FN`), saturating -- the same conversion
/// the engine's drafter quantiser uses, and the inverse of what `k_skinny_fp8`
/// decodes.
///
/// An earlier version added `0x10_0000` to a 23-bit mantissa, which always
/// increments (so `1.0` became `0x39` = 1.125, not RNE) and mapped 448 to `0x7f`
/// = NaN.  Since `scale = amax / 448`, the largest weight hit exactly 448, so
/// every row contained a NaN and the "0 outputs differ" check was comparing NaN
/// to NaN -- vacuous.
fn to_e4m3(x: f32) -> u8 {
    if !x.is_finite() {
        return 0x7f;
    }
    let sign = if x < 0.0 { 0x80u8 } else { 0 };
    let a = x.abs();
    if a == 0.0 {
        return sign;
    }
    // subnormal: value = m * 2^-9
    if a < 2f32.powi(-6) {
        let m = (a * 2f32.powi(9)).round() as u32;
        return sign | (m.min(7) as u8);
    }
    let e = a.log2().floor() as i32 + 7;
    if e > 15 {
        return sign | 0x7e;
    }
    // round-half-even on the 3-bit mantissa
    let frac = (a / 2f32.powi(e - 7) - 1.0) * 8.0;
    let mut m = frac.floor() as u32;
    let rem = frac - m as f32;
    if rem > 0.5 || (rem == 0.5 && m % 2 == 1) {
        m += 1;
    }
    if m > 7 {
        let e = e + 1;
        if e > 15 {
            return sign | 0x7e;
        }
        return sign | ((e as u8) << 3);
    }
    sign | ((e as u8) << 3) | (m as u8)
}

fn main() {
    knobs::scan();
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
    let nan = wq.iter().filter(|&&q| q == 0x7f || q == 0xff).count();
    assert_eq!(nan, 0, "{nan} quantised weights are NaN -- the bit-identity check would compare NaN to NaN");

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
