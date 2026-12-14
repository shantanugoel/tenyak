//! Measures `cudaMalloc`'s marginal allocation granularity.
//!
//! Issue #43's second half proposes slab-allocating the 847 warmable tensors
//! that are <= 2 MiB (0.34 GiB of real bytes).  Whether that is worth doing
//! depends on how much each `cudaMalloc` rounds up.
//!
//! The first version of this measured a fixed ~265 MiB over 847 allocations and
//! called it ~320 KiB per allocation.  That was wrong: it took `before` before
//! any CUDA call, so the delta was the lazily-created primary context, not
//! rounding.  (847 x 512 KiB wasted 274.4 MiB and 847 x 64 KiB wasted 264.3 MiB
//! -- no power-of-two granularity gives both.)
//!
//! This version warms the context up first, then sweeps `n` so the fixed cost
//! can be told apart from the marginal one, and tests sizes that are *not*
//! multiples of the page size so rounding actually shows.
//!
//! ```text
//! tools/gpu ./target/release/allocgran [--bytes 524288] [--ns 1,847,8470]
//! ```

use tenyak_cuda::{DeviceBuf, Stream};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

/// GB10 has one unified pool, so device allocations show up in the host's
/// MemAvailable.  (tenyak-cuda has no `cudaMemGetInfo` binding.)
fn avail() -> u64 {
    let s = std::fs::read_to_string("/proc/meminfo").expect("/proc/meminfo");
    s.lines()
        .find(|l| l.starts_with("MemAvailable:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|v| v.parse::<u64>().ok())
        .expect("MemAvailable")
        * 1024
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    let bytes: usize = arg(&args, "--bytes").and_then(|v| v.parse().ok()).unwrap_or(512 * 1024);
    let ns: Vec<usize> = arg(&args, "--ns")
        .unwrap_or_else(|| "1,847,8470".to_string())
        .split(',')
        .filter_map(|v| v.parse().ok())
        .collect();

    // Warm the CUDA context up before the baseline: creating it lazily costs
    // ~260 MiB on this box and has nothing to do with allocation rounding.
    let _s = Stream::new().expect("stream");
    let warm = DeviceBuf::new(4096).expect("warm-up cudaMalloc");
    drop(warm);
    std::thread::sleep(std::time::Duration::from_millis(200));

    let mib = 1024.0 * 1024.0;
    println!("{bytes} B per allocation, CUDA context warmed\n");
    println!("        n       ideal    measured      waste   per-alloc");
    let mut prev: Option<(usize, u64)> = None;
    for &n in &ns {
        let before = avail();
        let bufs: Vec<DeviceBuf> = (0..n).map(|_| DeviceBuf::new(bytes).expect("cudaMalloc")).collect();
        let after = avail();
        let used = before.saturating_sub(after);
        let ideal = (n as u64) * (bytes as u64);
        let waste = used.saturating_sub(ideal);
        let marginal = match prev {
            Some((pn, pu)) if n > pn => {
                let dn = (n - pn) as u64;
                let du = used.saturating_sub(pu);
                format!("  marginal {:7.1} B/alloc", du as f64 / dn as f64)
            }
            _ => String::new(),
        };
        println!(
            "  {n:7} {:9.1} MiB {:9.1} MiB {:8.1} MiB {:8.1} B{marginal}",
            ideal as f64 / mib,
            used as f64 / mib,
            waste as f64 / mib,
            waste as f64 / n as f64
        );
        prev = Some((n, used));
        drop(bufs);
    }
    println!("\nA flat marginal cost per allocation is rounding; a cost that does not");
    println!("scale with n is the context or the driver's arena, not this change.");
}
