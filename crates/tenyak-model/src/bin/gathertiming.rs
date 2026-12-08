//! Measures the n-gram gather's cold cost against the thread count (issue #34).
//!
//! `gather_ngram_rows` fans out with `ngram_gather_threads().min(rows/64).max(1)`
//! and spawns a `std::thread::scope` per call, so a decode token (16 rows)
//! gathers on **one** thread: `docs/DESIGN.md` §3.0 measured 3.93 ms/token
//! there against 0.71 ms on eight.
//!
//! `ctxbench` cannot show this: pass 1 re-warms every row pass 2 reads, so the
//! cold cost is invisible by construction.  This picks fresh random rows each
//! iteration instead.
//!
//! ```text
//! tools/gpu ./target/release/gathertiming [--rows 16] [--iters 20] [--threads 1,2,4,8]
//! ```

use std::path::Path;
use std::time::Instant;

use tenyak_model::{Config, ModelStore};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = Path::new(args.get(1).map(|s| s.as_str()).unwrap_or("models/qwen4-35b-a3b"));
    let rows: usize = arg(&args, "--rows").and_then(|v| v.parse().ok()).unwrap_or(16);
    let iters: usize = arg(&args, "--iters").and_then(|v| v.parse().ok()).unwrap_or(20);
    let threads: Vec<usize> = arg(&args, "--threads")
        .unwrap_or_else(|| "1,2,4,8".to_string())
        .split(',')
        .filter_map(|v| v.parse().ok())
        .collect();

    let _cfg = Config::load(model).expect("config");
    let store = ModelStore::open(model).expect("store");
    let t = store.ngram.as_ref().expect("n-gram table");
    let row_bytes = t.row_bytes;
    let total = t.total_rows;

    // A cheap deterministic spread over the whole table, so successive
    // iterations touch rows that are not in the page cache.
    let mut seed: u64 = 0x9E3779B97F4A7C15;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    let mut dst = vec![0u8; rows * row_bytes];
    println!("{rows} rows of {row_bytes} B, {iters} iterations, fresh rows each time\n");
    println!("  threads    ms/call   ms/row");
    for &th in &threads {
        std::env::set_var("TENYAK_NGRAM_THREADS", th.to_string());
        // touch the rows first so the timing below is the cold read
        let _ = next();
        let t0 = Instant::now();
        let mut n = 0usize;
        for _ in 0..iters {
            let rs: Vec<u32> = (0..rows).map(|_| (next() % total as u64) as u32).collect();
            store.gather_ngram_rows(&rs, &mut dst).expect("gather");
            n += 1;
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / n as f64;
        println!("  {th:7} {ms:9.3} {:8.3}", ms / rows as f64);
    }
}
