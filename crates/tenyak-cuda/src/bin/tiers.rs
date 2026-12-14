//! Measures the machine's memory hierarchy, because the loader policy for a
//! 113.6 GB model on a 121.6 GiB unified-memory box is decided by these numbers:
//!
//!   NVMe (cold pread) -> page cache (warm pread) -> mapped host (GPU read)
//!   -> pinned host (GPU read) -> device memory (GPU read)
//!
//! plus the cost of the n-gram gather (16 random 4 KiB rows per token).

use std::fs::File;
use std::io::Write;
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::time::Instant;

use memmap2::MmapOptions;
use tenyak_cuda::{
    device_info, memcpy_async, sum_f32, DeviceBuf, MappedHost, PinnedBuf, Stream,
    MEMCPY_HOST_TO_DEVICE,
};

fn scratch(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tmp")
        .join("tiers");
    std::fs::create_dir_all(&dir).unwrap();
    dir.join(name)
}

fn gbps(bytes: usize, secs: f64) -> f64 {
    (bytes as f64 / 1e9) / secs
}

fn main() {
    knobs::scan();
    let info = device_info().unwrap();
    println!(
        "device: {} cc {}.{} SMs {}\n",
        info.name, info.cc_major, info.cc_minor, info.sm_count
    );
    let stream = Stream::new().unwrap();

    let gib = 1usize << 30;
    let n_f32 = gib / 4;
    let path = scratch("ones.f32");
    if !path.exists() || std::fs::metadata(&path).unwrap().len() != gib as u64 {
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

    // ---- 1. NVMe cold sequential read ----------------------------------
    unsafe {
        use std::os::unix::io::AsRawFd;
        libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
    let mut buf = vec![0u8; 8 << 20];
    let t = Instant::now();
    let mut off = 0u64;
    while off < gib as u64 {
        let got = file.read_at(&mut buf, off).unwrap();
        off += got as u64;
    }
    let dt = t.elapsed().as_secs_f64();
    println!("NVMe cold pread      : {:7.3} s  {:6.1} GB/s", dt, gbps(gib, dt));

    // ---- 2. page-cache warm read ---------------------------------------
    let t = Instant::now();
    let mut off = 0u64;
    while off < gib as u64 {
        let got = file.read_at(&mut buf, off).unwrap();
        off += got as u64;
    }
    let dt = t.elapsed().as_secs_f64();
    println!("page-cache warm pread: {:7.3} s  {:6.1} GB/s", dt, gbps(gib, dt));

    // ---- 3. GPU read: mapped file-backed host --------------------------
    let mmap = unsafe { MmapOptions::new().map(&file).unwrap() };
    let mapped = MappedHost::register(mmap.as_ptr() as *mut std::os::raw::c_void, gib).unwrap();
    let d_out = DeviceBuf::new(4).unwrap();
    let iters = 5;
    sum_f32(mapped.device_ptr() as *const f32, d_out.as_ptr() as *mut f32, n_f32, &stream).unwrap();
    stream.sync().unwrap();
    let t = Instant::now();
    for _ in 0..iters {
        sum_f32(mapped.device_ptr() as *const f32, d_out.as_ptr() as *mut f32, n_f32, &stream)
            .unwrap();
    }
    stream.sync().unwrap();
    let dt = t.elapsed().as_secs_f64() / iters as f64;
    println!("GPU read mapped file : {:7.3} s  {:6.1} GB/s", dt, gbps(gib, dt));

    // ---- 3b. GPU read: mapped file-backed host, with transparent huge pages
    //
    // The mapped-file read above is ~26% slower than device memory, and that
    // gap is what makes a zero-copy cold start unattractive: it would cost
    // decode speed forever.  But it may not be a memory-path cost at all -- on
    // hardware-coherent Grace the GPU walks the same page tables the CPU does,
    // so a 4 KiB PTE per page means a TLB miss every 4 KiB.  THP is in
    // `madvise` mode on this box, so `MADV_HUGEPAGE` on the mapping is enough,
    // no root needed.  If this reads near device speed, cold boot stops needing
    // to copy 67.7 GiB at all.
    {
        let mmap2 = unsafe { MmapOptions::new().map(&file).unwrap() };
        let base = mmap2.as_ptr() as usize;
        let aligned = base & !(2 * 1024 * 1024 - 1);
        unsafe {
            libc::madvise(aligned as *mut std::os::raw::c_void, gib + (base - aligned),
                          libc::MADV_HUGEPAGE);
        }
        // touch so the huge pages are actually populated before we register
        let mut acc: u64 = 0;
        for i in (0..gib).step_by(4096) {
            acc += unsafe { *mmap2.as_ptr().add(i) } as u64;
        }
        std::hint::black_box(acc);
        let mapped2 =
            MappedHost::register(mmap2.as_ptr() as *mut std::os::raw::c_void, gib).unwrap();
        sum_f32(mapped2.device_ptr() as *const f32, d_out.as_ptr() as *mut f32, n_f32, &stream)
            .unwrap();
        stream.sync().unwrap();
        let t = Instant::now();
        for _ in 0..iters {
            sum_f32(mapped2.device_ptr() as *const f32, d_out.as_ptr() as *mut f32, n_f32, &stream)
                .unwrap();
        }
        stream.sync().unwrap();
        let dt = t.elapsed().as_secs_f64() / iters as f64;
        println!("GPU read mapped+THP  : {:7.3} s  {:6.1} GB/s", dt, gbps(gib, dt));
    }

    // ---- 4. GPU read: anonymous pinned host ----------------------------
    let mut pinned = PinnedBuf::new(gib).unwrap();
    {
        let s = unsafe { pinned.host_slice_mut::<f32>(n_f32) };
        for v in s.iter_mut() {
            *v = 1.0;
        }
    }
    sum_f32(pinned.device_ptr() as *const f32, d_out.as_ptr() as *mut f32, n_f32, &stream).unwrap();
    stream.sync().unwrap();
    let t = Instant::now();
    for _ in 0..iters {
        sum_f32(pinned.device_ptr() as *const f32, d_out.as_ptr() as *mut f32, n_f32, &stream)
            .unwrap();
    }
    stream.sync().unwrap();
    let dt = t.elapsed().as_secs_f64() / iters as f64;
    println!("GPU read pinned host : {:7.3} s  {:6.1} GB/s", dt, gbps(gib, dt));

    // ---- 5. GPU read: device memory ------------------------------------
    let d_in = DeviceBuf::new(gib).unwrap();
    memcpy_async(d_in.as_ptr(), pinned.host_ptr(), gib, MEMCPY_HOST_TO_DEVICE, &stream).unwrap();
    stream.sync().unwrap();
    let t = Instant::now();
    for _ in 0..iters {
        sum_f32(d_in.as_ptr() as *const f32, d_out.as_ptr() as *mut f32, n_f32, &stream).unwrap();
    }
    stream.sync().unwrap();
    let dt = t.elapsed().as_secs_f64() / iters as f64;
    println!("GPU read device mem  : {:7.3} s  {:6.1} GB/s", dt, gbps(gib, dt));

    // ---- 6. host -> device copy ----------------------------------------
    let t = Instant::now();
    let reps = 5;
    for _ in 0..reps {
        memcpy_async(d_in.as_ptr(), pinned.host_ptr(), gib, MEMCPY_HOST_TO_DEVICE, &stream).unwrap();
    }
    stream.sync().unwrap();
    let dt = t.elapsed().as_secs_f64() / reps as f64;
    println!("pinned->device copy  : {:7.3} s  {:6.1} GB/s", dt, gbps(gib, dt));

    // ---- 7. n-gram gather: 16 random 4 KiB rows per token ---------------
    // Simulates one token's PLE lookup against the 41 GB table.
    let rows = 16usize;
    let row_bytes = 4096usize;
    let tokens = 2000usize;
    let mut page = vec![0u8; row_bytes];
    // deterministic pseudo-random offsets across the 1 GiB file
    let mut state = 0x243f6a8885a308d3u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let t = Instant::now();
    let mut sink = 0u64;
    for _ in 0..tokens {
        for _ in 0..rows {
            let off = (next() % ((gib - row_bytes) as u64)) & !4095u64;
            file.read_at(&mut page, off).unwrap();
            sink = sink.wrapping_add(page[0] as u64);
        }
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "n-gram gather (warm) : {:7.3} ms/token  ({rows} rows x {row_bytes} B, {tokens} tokens, sink {sink})",
        dt / tokens as f64 * 1e3
    );

    // same, but with the page cache dropped so the rows come from NVMe
    unsafe {
        use std::os::unix::io::AsRawFd;
        libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
    let t = Instant::now();
    let mut sink = 0u64;
    for _ in 0..tokens {
        for _ in 0..rows {
            let off = (next() % ((gib - row_bytes) as u64)) & !4095u64;
            file.read_at(&mut page, off).unwrap();
            sink = sink.wrapping_add(page[0] as u64);
        }
    }
    let dt = t.elapsed().as_secs_f64();
    println!(
        "n-gram gather (cold) : {:7.3} ms/token  (sink {sink})",
        dt / tokens as f64 * 1e3
    );

    println!("\nOK");
}
