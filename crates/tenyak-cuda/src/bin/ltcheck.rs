//! cuBLASLt exactness at the model's small-m shapes: `C = A W^T` in bf16 with
//! fp32 accumulation should equal the fp64 product rounded once to bf16 for
//! nearly every element (only values within an fp32 summation error of a bf16
//! rounding boundary may differ).  A kernel that reduces split-K partials in
//! the output type rounds twice and shows up here as a low exact fraction.
//!
//! ```text
//! ./target/release/ltcheck [--m 1,2,4,8]
//! ```

use std::os::raw::c_void;

use tenyak_cuda::{bf16_to_f32, f32_to_bf16, DeviceBuf, Lt, Stream};

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    let ms: Vec<usize> = args
        .iter()
        .position(|a| a == "--m")
        .map(|i| args[i + 1].split(',').map(|v| v.parse().unwrap()).collect())
        .unwrap_or(vec![1, 2, 3, 4, 8, 16, 64]);
    // (n, k, what)
    let shapes = [
        (8192usize, 2048usize, "gdn qkv / qsa q"),
        (4096, 2048, "gdn z"),
        (32, 2048, "gdn a/b"),
        (2048, 4096, "gdn out / qsa o"),
        (512, 2048, "shared gate/up, qsa k/v"),
        (2048, 512, "shared down"),
        (256, 2048, "router"),
        (1, 2048, "shared expert gate"),
    ];
    let s = Stream::new().unwrap();
    let lt = Lt::new(64).unwrap();
    let mut rng = Rng(3);
    let mut worst = 1.0f64;
    for &(n, k, what) in &shapes {
        let w: Vec<u16> = (0..n * k).map(|_| f32_to_bf16(rng.unit() * 0.05)).collect();
        let dw = DeviceBuf::new(w.len() * 2).unwrap();
        dw.copy_from_host(&w).unwrap();
        let wf: Vec<f64> = w.iter().map(|v| bf16_to_f32(*v) as f64).collect();
        let mut line = format!("{n:>6} x {k:>5}  {what:<26}");
        for &m in &ms {
            let a: Vec<u16> = (0..m * k).map(|_| f32_to_bf16(rng.unit())).collect();
            let da = DeviceBuf::new(a.len() * 2).unwrap();
            da.copy_from_host(&a).unwrap();
            let dc = DeviceBuf::new(m * n * 2).unwrap();
            lt.gemm_bf16_raw(&s, da.as_ptr() as *const c_void, dw.as_ptr() as *const c_void, dc.as_ptr(), m, n, k).unwrap();
            s.sync().unwrap();
            let mut c = vec![0u16; m * n];
            dc.copy_to_host(&mut c).unwrap();
            let af: Vec<f64> = a.iter().map(|v| bf16_to_f32(*v) as f64).collect();
            let mut exact = 0usize;
            for r in 0..m {
                for j in 0..n {
                    let d: f64 = (0..k).map(|q| af[r * k + q] * wf[j * k + q]).sum();
                    if f32_to_bf16(d as f32) == c[r * n + j] {
                        exact += 1;
                    }
                }
            }
            let fr = exact as f64 / (m * n) as f64;
            worst = worst.min(fr);
            line += &format!("  m={m}: {:5.1}%", 100.0 * fr);
        }
        println!("{line}");
    }
    // negative control: the metric must reject a double rounding (two K
    // halves each rounded to bf16, then summed and rounded again -- what a
    // split-K kernel reducing in the output type does)
    let (n, k) = (512usize, 2048usize);
    let w: Vec<f64> = (0..n * k).map(|_| bf16_to_f32(f32_to_bf16(rng.unit() * 0.05)) as f64).collect();
    let a: Vec<f64> = (0..k).map(|_| bf16_to_f32(f32_to_bf16(rng.unit())) as f64).collect();
    let rb = |v: f64| bf16_to_f32(f32_to_bf16(v as f32)) as f64;
    let mut same = 0usize;
    for j in 0..n {
        let lo: f64 = (0..k / 2).map(|q| a[q] * w[j * k + q]).sum();
        let hi: f64 = (k / 2..k).map(|q| a[q] * w[j * k + q]).sum();
        if rb(rb(lo) + rb(hi)) == rb(lo + hi) {
            same += 1;
        }
    }
    let neg = same as f64 / n as f64;
    println!("negative control (emulated bf16 split-K reduction): {:.1}% exact -> {}", 100.0 * neg, if neg < 0.9 { "rejected" } else { "NOT DETECTED" });
    let ok = worst >= 0.99 && neg < 0.9;
    println!("ltcheck: worst exact fraction {:.1}% -> {}", 100.0 * worst, if ok { "PASS" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
