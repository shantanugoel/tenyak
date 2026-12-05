//! Throughput of the engine's bf16 GEMM (`Lt::gemm_bf16_raw`: cuBLASLt with
//! the engine's autotuned plans, or the skinny kernel at small M) at given
//! shapes, `C[m, n] = A[m, k] . W[n, k]^T`.
//!
//! ```text
//! ./target/release/gemmbench [--shapes 8192x8192x8192,8192x2048x4096] [--iters 20]
//! ```

use std::os::raw::c_void;
use std::time::Instant;

use tenyak_cuda::{DeviceBuf, Lt, Stream};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let shapes: Vec<(usize, usize, usize)> = get("--shapes")
        .unwrap_or_else(|| "8192x8192x8192".into())
        .split(',')
        .map(|s| {
            let v: Vec<usize> = s.split('x').map(|x| x.parse().unwrap()).collect();
            (v[0], v[1], v[2])
        })
        .collect();
    let iters: usize = get("--iters").map(|v| v.parse().unwrap()).unwrap_or(20);
    let s = Stream::new().unwrap();
    let lt = Lt::new(64).expect("cuBLASLt");
    for (m, n, k) in shapes {
        let a = DeviceBuf::new(m * k * 2).unwrap();
        let w = DeviceBuf::new(n * k * 2).unwrap();
        let c = DeviceBuf::new(m * n * 2).unwrap();
        a.zero().unwrap();
        w.zero().unwrap();
        let run = || lt.gemm_bf16_raw(&s, a.as_ptr() as *const c_void, w.as_ptr() as *const c_void, c.as_ptr(), m, n, k).unwrap();
        for _ in 0..3 {
            run();
        }
        s.sync().unwrap();
        let t0 = Instant::now();
        for _ in 0..iters {
            run();
        }
        s.sync().unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
        let tf = 2.0 * (m * n * k) as f64 / ms / 1e9;
        println!("{m}x{n}x{k}: {ms:.3} ms, {tf:.1} TFLOP/s");
    }
}
