//! Toolchain smoke test: CUDA context, a trivial kernel, and a cuBLASLt BF16
//! GEMM in the exact layout the model uses (C[m,n] = A[m,k] * W[n,k]^T),
//! checked against an fp32 CPU reference.

use tenyak_cuda::{add_f32, bf16_to_f32, device_info, f32_to_bf16, DeviceBuf, Lt, Stream};

fn main() {
    let info = device_info().expect("device info");
    println!(
        "device: {}  cc {}.{}  SMs {}  mem {:.1} GiB",
        info.name,
        info.cc_major,
        info.cc_minor,
        info.sm_count,
        info.total_mem as f64 / (1024.0 * 1024.0 * 1024.0)
    );

    let stream = Stream::new().expect("stream");

    // ---- vector add -----------------------------------------------------
    let n = 1 << 20;
    let a: Vec<f32> = (0..n).map(|i| i as f32 * 0.5).collect();
    let b: Vec<f32> = (0..n).map(|i| i as f32 * -0.25).collect();
    let da = DeviceBuf::new(n * 4).unwrap();
    let db = DeviceBuf::new(n * 4).unwrap();
    let dc = DeviceBuf::new(n * 4).unwrap();
    da.copy_from_host(&a).unwrap();
    db.copy_from_host(&b).unwrap();
    add_f32(&da, &db, &dc, n, &stream).unwrap();
    stream.sync().unwrap();
    let mut c = vec![0f32; n];
    dc.copy_to_host(&mut c).unwrap();
    let bad = c
        .iter()
        .zip(a.iter().zip(b.iter()))
        .filter(|(got, (x, y))| (**got - (**x + **y)).abs() > 1e-6)
        .count();
    println!("vector add: {} mismatches of {}", bad, n);
    assert_eq!(bad, 0);

    // ---- bf16 GEMM vs fp32 reference ------------------------------------
    let (m, k, n_out) = (256usize, 2048usize, 512usize);
    let a_f: Vec<f32> = (0..m * k)
        .map(|i| (((i * 37) % 1000) as f32 / 1000.0 - 0.5) * 0.5)
        .collect();
    let w_f: Vec<f32> = (0..n_out * k)
        .map(|i| (((i * 91) % 1000) as f32 / 1000.0 - 0.5) * 0.5)
        .collect();
    let a_bf: Vec<u16> = a_f.iter().map(|v| f32_to_bf16(*v)).collect();
    let w_bf: Vec<u16> = w_f.iter().map(|v| f32_to_bf16(*v)).collect();

    let da = DeviceBuf::new(m * k * 2).unwrap();
    let dw = DeviceBuf::new(n_out * k * 2).unwrap();
    let dcout = DeviceBuf::new(m * n_out * 2).unwrap();
    da.copy_from_host(&a_bf).unwrap();
    dw.copy_from_host(&w_bf).unwrap();

    let lt = Lt::new(32).expect("cublasLt init");
    lt.gemm_bf16(&stream, &da, &dw, &dcout, m, n_out, k)
        .expect("gemm");
    stream.sync().unwrap();

    let mut out_bf = vec![0u16; m * n_out];
    dcout.copy_to_host(&mut out_bf).unwrap();

    // fp32 reference over the same bf16-rounded inputs
    let a_r: Vec<f32> = a_bf.iter().map(|b| bf16_to_f32(*b)).collect();
    let w_r: Vec<f32> = w_bf.iter().map(|b| bf16_to_f32(*b)).collect();
    let mut max_abs = 0f32;
    let mut max_rel = 0f32;
    let mut sum_ref = 0f64;
    for i in 0..m {
        for j in 0..n_out {
            let mut acc = 0f32;
            for l in 0..k {
                acc += a_r[i * k + l] * w_r[j * k + l];
            }
            let got = bf16_to_f32(out_bf[i * n_out + j]);
            let err = (got - acc).abs();
            max_abs = max_abs.max(err);
            if acc.abs() > 1e-3 {
                max_rel = max_rel.max(err / acc.abs());
            }
            sum_ref += acc.abs() as f64;
        }
    }
    let mean_ref = sum_ref / (m * n_out) as f64;
    println!(
        "bf16 gemm [{m}x{k}]x[{n_out}x{k}]^T: max_abs_err {max_abs:.3e}  max_rel_err {max_rel:.3e}  mean|ref| {mean_ref:.4}"
    );
    assert!(
        max_abs < 0.05,
        "bf16 GEMM error too large: {max_abs} (mean |ref| {mean_ref})"
    );

    println!("OK");
}
