//! Hold `n` GiB of anonymous memory, touched so it is really resident.
//!
//! Used to put the box in the low-memory regime, where the n-gram table's
//! kernel page cache has to be reclaimed instead of sitting in idle memory.
//! That is the regime where `O_DIRECT` + a bounded hot cache would differ from
//! an unbounded page cache.
//!
//! ```text
//! ./target/release/memhog <GiB>   # blocks until killed
//! ```
//!
//! **Careful.** The engine needs ~75 GiB for weights, state and workspace, so a
//! hog above ~35 GiB on a 121.6 GiB box OOMs it. This exists to reproduce the
//! low-memory regime; the `docs/bench/qwen4-35b-a3b.md` measurement uses a real KV pool
//! (`ctxbench --slots 8 --len 131072`) instead, which is the realistic way to
//! get there and cannot overshoot the way a synthetic hog can.

fn main() {
    let gib: usize = std::env::args().nth(1).and_then(|v| v.parse().ok()).unwrap_or(30);
    let bytes = gib << 30;
    let mut v: Vec<u8> = Vec::with_capacity(bytes);
    // Touch every page so the allocation is resident, not just reserved.
    let chunk = 1 << 20;
    let mut i = 0usize;
    while i < bytes {
        v.resize((i + chunk).min(bytes), 0xA5);
        i += chunk;
    }
    println!("memhog: holding {gib} GiB resident; pid {}", std::process::id());
    // Park forever; the caller kills it.
    loop {
        std::thread::sleep(std::time::Duration::from_secs(3600));
    }
}
