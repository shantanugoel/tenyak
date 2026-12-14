//! Validates the engine's central memory assumption: weight shards are `mmap`'d
//! from NVMe and read by the GPU **zero-copy** via `cudaHostRegister`, with no
//! staging copy and no duplicate RAM. Also measures the read bandwidth we can
//! actually get from mapped host memory, which is what decode speed depends on.

use std::fs::File;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;

use memmap2::MmapOptions;
use tenyak_cuda::{
    device_info, f32_to_bf16, memcpy_async, sum_f32, DeviceBuf, Lt, MappedHost, PinnedBuf, Stream,
    MEMCPY_HOST_TO_DEVICE,
};

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp")
        .join("zerocopy");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn main() {
    knobs::scan();
    let info = device_info().unwrap();
    println!(
        "device: {} cc {}.{} SMs {}",
        info.name, info.cc_major, info.cc_minor, info.sm_count
    );
    let stream = Stream::new().unwrap();

    // ---- 1. zero-copy correctness over a file-backed mmap ---------------
    let n_f32: usize = 256 * 1024 * 1024; // 1 GiB
    let bytes = n_f32 * 4;
    let path = scratch("ones.f32");
    {
        let mut f = File::create(&path).unwrap();
        let chunk = vec![1.0f32; 1 << 20];
        let mut written = 0usize;
        while written < n_f32 {
            let take = chunk.len().min(n_f32 - written);
            f.write_all(unsafe {
                std::slice::from_raw_parts(chunk.as_ptr() as *const u8, take * 4)
            })
            .unwrap();
            written += take;
        }
        f.sync_all().unwrap();
    }

    let file = File::open(&path).unwrap();
    let mmap = unsafe { MmapOptions::new().map(&file).unwrap() };
    assert_eq!(mmap.len(), bytes);
    let host_ptr = mmap.as_ptr() as *mut std::os::raw::c_void;

    let mapped = match MappedHost::register(host_ptr, bytes) {
        Ok(m) => m,
        Err(rc) => {
            println!("cudaHostRegister on file-backed mmap FAILED (rc={rc})");
            println!("=> zero-copy over mmap is not available; the loader must read into device memory");
            std::process::exit(1);
        }
    };
    println!(
        "cudaHostRegister ok: host {:?} -> device {:?} ({} MiB)",
        mapped.host_ptr(),
        mapped.device_ptr(),
        bytes / (1 << 20)
    );

    let d_out = DeviceBuf::new(4).unwrap();
    d_out.zero().unwrap();
    sum_f32(mapped.device_ptr() as *const f32, d_out.as_ptr() as *mut f32, n_f32, &stream).unwrap();
    stream.sync().unwrap();
    let mut out = [0f32; 1];
    d_out.copy_to_host(&mut out).unwrap();
    let expected = n_f32 as f64;
    let rel = (out[0] as f64 - expected).abs() / expected;
    println!(
        "zero-copy sum: got {:.1}, expected {:.1}, rel err {:.2e}",
        out[0], expected, rel
    );
    assert!(rel < 1e-2, "zero-copy read returned wrong data");

    // ---- 2. bandwidth: mapped host vs device memory ---------------------
    let iters = 5;
    let t = Instant::now();
    for _ in 0..iters {
        sum_f32(mapped.device_ptr() as *const f32, d_out.as_ptr() as *mut f32, n_f32, &stream)
            .unwrap();
    }
    stream.sync().unwrap();
    let dt = t.elapsed().as_secs_f64() / iters as f64;
    println!(
        "mapped-host read: {:.3} s per 1 GiB => {:.1} GB/s",
        dt,
        (bytes as f64 / 1e9) / dt
    );

    let d_in = DeviceBuf::new(bytes).unwrap();
    memcpy_async(
        d_in.as_ptr(),
        mapped.host_ptr(),
        bytes,
        MEMCPY_HOST_TO_DEVICE,
        &stream,
    )
    .unwrap();
    stream.sync().unwrap();
    let t = Instant::now();
    for _ in 0..iters {
        sum_f32(d_in.as_ptr() as *const f32, d_out.as_ptr() as *mut f32, n_f32, &stream).unwrap();
    }
    stream.sync().unwrap();
    let dt_dev = t.elapsed().as_secs_f64() / iters as f64;
    println!(
        "device-mem read: {:.3} s per 1 GiB => {:.1} GB/s",
        dt_dev,
        (bytes as f64 / 1e9) / dt_dev
    );

    // ---- 3. cuBLASLt GEMM with the weight matrix in mapped host memory --
    // This is the real decode path: W is a weight shard we never copy.
    let (m, k, n_out) = (64usize, 2048usize, 8192usize);
    let w_bytes = n_out * k * 2;
    let wpath = scratch("w.bf16");
    {
        let w: Vec<u16> = (0..n_out * k)
            .map(|i| f32_to_bf16((((i * 91) % 1000) as f32 / 1000.0 - 0.5) * 0.5))
            .collect();
        let mut f = File::create(&wpath).unwrap();
        f.write_all(unsafe {
            std::slice::from_raw_parts(w.as_ptr() as *const u8, w_bytes)
        })
        .unwrap();
        f.sync_all().unwrap();
    }
    let wfile = File::open(&wpath).unwrap();
    let wmmap = unsafe { MmapOptions::new().map(&wfile).unwrap() };
    let wmapped = MappedHost::register(wmmap.as_ptr() as *mut std::os::raw::c_void, w_bytes).unwrap();

    let a_host: Vec<u16> = (0..m * k)
        .map(|i| f32_to_bf16((((i * 37) % 1000) as f32 / 1000.0 - 0.5) * 0.5))
        .collect();
    let d_a = DeviceBuf::new(m * k * 2).unwrap();
    d_a.copy_from_host(&a_host).unwrap();
    let d_c = DeviceBuf::new(m * n_out * 2).unwrap();
    let lt = Lt::new(32).unwrap();

    // warm up + time with mapped weights
    lt.gemm_bf16_raw(
        &stream,
        d_a.as_ptr(),
        wmapped.device_ptr(),
        d_c.as_ptr(),
        m,
        n_out,
        k,
    )
    .unwrap();
    stream.sync().unwrap();

    let t = Instant::now();
    let reps = 20;
    for _ in 0..reps {
        lt.gemm_bf16_raw(
            &stream,
            d_a.as_ptr(),
            wmapped.device_ptr(),
            d_c.as_ptr(),
            m,
            n_out,
            k,
        )
        .unwrap();
    }
    stream.sync().unwrap();
    let dt_map = t.elapsed().as_secs_f64() / reps as f64;

    let d_w = DeviceBuf::new(w_bytes).unwrap();
    memcpy_async(
        d_w.as_ptr(),
        wmapped.host_ptr(),
        w_bytes,
        MEMCPY_HOST_TO_DEVICE,
        &stream,
    )
    .unwrap();
    stream.sync().unwrap();
    let t = Instant::now();
    for _ in 0..reps {
        lt.gemm_bf16(&stream, &d_a, &d_w, &d_c, m, n_out, k).unwrap();
    }
    stream.sync().unwrap();
    let dt_devw = t.elapsed().as_secs_f64() / reps as f64;

    println!(
        "gemm m={m} n={n_out} k={k}: mapped-weight {:.3} ms ({:.1} GB/s of W), device-weight {:.3} ms ({:.1} GB/s of W)",
        dt_map * 1e3,
        (w_bytes as f64 / 1e9) / dt_map,
        dt_devw * 1e3,
        (w_bytes as f64 / 1e9) / dt_devw
    );

    // ---- 4. pinned staging buffer works --------------------------------
    let pinned = PinnedBuf::new(1 << 20).unwrap();
    println!("pinned staging buffer ok: {:?} -> {:?}", pinned.host_ptr(), pinned.device_ptr());

    println!("OK");
}
