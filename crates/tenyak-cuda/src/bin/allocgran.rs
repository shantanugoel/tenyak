//! Measures `cudaMalloc`'s allocation granularity.
//!
//! Issue #43's second half proposes slab-allocating the 847 warmable tensors
//! that are <= 2 MiB (0.34 GiB of real bytes).  Whether that is worth doing
//! depends entirely on how much each `cudaMalloc` rounds up: at 512 B the waste
//! is ~0.2 MiB and the change is not worth its risk, at 2 MiB it is ~1.3 GiB.
//!
//! Allocates N buffers of a given size and reports the device-memory delta.
//!
//! ```text
//! tools/gpu ./target/release/allocgran [--n 847] [--bytes 524288]
//! ```

use tenyak_cuda::DeviceBuf;

fn arg(args: &[String], name: &str, d: usize) -> usize {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(d)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let n = arg(&args, "--n", 847);
    let bytes = arg(&args, "--bytes", 512 * 1024);

    // GB10 has one unified pool, so device allocations show up in the host's
    // MemAvailable.  (There is no `cudaMemGetInfo` binding in tenyak-cuda.)
    let avail = || -> u64 {
        let s = std::fs::read_to_string("/proc/meminfo").expect("/proc/meminfo");
        s.lines()
            .find(|l| l.starts_with("MemAvailable:"))
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|v| v.parse::<u64>().ok())
            .expect("MemAvailable")
            * 1024
    };
    let before = avail();
    let bufs: Vec<DeviceBuf> = (0..n).map(|_| DeviceBuf::new(bytes).expect("cudaMalloc")).collect();
    let after = avail();
    let used = before.saturating_sub(after);
    let ideal = (n as u64) * (bytes as u64);
    let mib = 1024.0 * 1024.0;
    println!("{n} buffers of {} KiB", bytes / 1024);
    println!("  ideal            {:9.1} MiB", ideal as f64 / mib);
    println!("  device memory    {:9.1} MiB", used as f64 / mib);
    println!("  waste            {:9.1} MiB  ({:.2}x)", (used - ideal) as f64 / mib, used as f64 / ideal as f64);
    if used > ideal {
        println!("  per-allocation   {:9.1} KiB", (used - ideal) as f64 / n as f64 / 1024.0);
    }
    drop(bufs);
}
