//! Issue #42 follow-up: what does the n-gram table cost with **no page cache**?
//!
//! The table is 38.15 GiB, `mmap`'d, and read 16 rows of 256 B per token from 16
//! different shards. Today every read is a 4 KiB page fault served by the page
//! cache, so the box spends ~20 GiB of its 121.6 GiB caching rows it may never
//! read again. Reading with `O_DIRECT` instead would free that memory for KV
//! and slots, at the cost of a real NVMe read per row.
//!
//! `O_DIRECT` needs 512-byte aligned offsets and sizes, so a 256-byte row is
//! read as 512 bytes. `io_uring` submits the whole batch at once, which is the
//! point: threads pay a spawn per call (measured 0.534 ms for 16 rows at 16
//! threads against 0.135 ms at 4), while a ring keeps every read in flight with
//! no spawn.
//!
//! This measures the floor. It is a probe, not the production path.
//!
//! ```text
//! ./target/release/ngdirect <model-dir> [--rows 16] [--iters 200] [--qd 16]
//! ```

use std::path::Path;
use std::time::Instant;

use io_uring::{opcode, types, IoUring};

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

/// 512-byte aligned buffer, as `O_DIRECT` requires.
struct Aligned {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

impl Aligned {
    fn new(bytes: usize) -> Self {
        let layout = std::alloc::Layout::from_size_align(bytes, 512).expect("layout");
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        assert!(!ptr.is_null(), "alloc");
        Self { ptr, layout }
    }
    fn as_mut_ptr(&self) -> *mut u8 {
        self.ptr
    }
}

impl Drop for Aligned {
    fn drop(&mut self) {
        unsafe { std::alloc::dealloc(self.ptr, self.layout) }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = Path::new(args.get(1).map(|s| s.as_str()).unwrap_or("models/qwen4-35b-a3b"));
    let rows: usize = arg(&args, "--rows").and_then(|v| v.parse().ok()).unwrap_or(16);
    let iters: usize = arg(&args, "--iters").and_then(|v| v.parse().ok()).unwrap_or(200);
    let qd: u32 = arg(&args, "--qd").and_then(|v| v.parse().ok()).unwrap_or(16);

    let store = tenyak_model::ModelStore::open(model).expect("store");
    let t = store.ngram.as_ref().expect("n-gram table");
    // The store already holds an `O_DIRECT` descriptor per shard (`Shard::dfd`).
    let infos = store.infos();
    let shards = store.shards();
    let mut fds: Vec<i32> = Vec::new();
    let mut base: Vec<u64> = Vec::new();
    for &tid in &t.tensor_ids {
        let i = &infos[tid];
        let fd = shards[i.shard].dfd;
        assert!(fd >= 0, "shard {} has no O_DIRECT descriptor", i.shard);
        fds.push(fd);
        base.push(i.offset as u64);
    }
    let row_bytes = t.row_bytes as u64;
    let total = t.total_rows as u64;

    let mut ring = IoUring::new(qd).expect("io_uring");
    // 512 B per row, rounded up, in one aligned staging block.
    let stride = 512usize;
    let buf = Aligned::new(rows * stride);

    let mut seed: u64 = 0x9E3779B97F4A7C15;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    // Warm the ring and the file descriptors.
    let _ = next();

    // Byte-equality against the page-cache path, so `TENYAK_NGRAM_DIRECT=1`
    // cannot silently change a row.
    {
        let mut seed2: u64 = 0xDEADBEEFCAFEF00D;
        let mut nx = || { seed2 ^= seed2 << 13; seed2 ^= seed2 >> 7; seed2 ^= seed2 << 17; seed2 };
        let mut bad = 0usize;
        for _ in 0..2000 {
            let r = (nx() % total) as usize;
            let mut a = vec![0u8; t.row_bytes];
            let mut b = vec![0u8; t.row_bytes];
            store.gather_ngram_row(r, &mut a).expect("mmap row");
            std::env::set_var("TENYAK_NGRAM_DIRECT", "1");
            store.gather_ngram_row(r, &mut b).expect("direct row");
            std::env::set_var("TENYAK_NGRAM_DIRECT", "0");
            if a != b { bad += 1; }
        }
        println!("byte-equality mmap vs O_DIRECT over 2000 rows: {} mismatches", bad);
        assert_eq!(bad, 0, "O_DIRECT rows differ from the page-cache rows");
    }

    let t0 = Instant::now();
    let mut done = 0usize;
    for _ in 0..iters {
        // Submit the whole batch, then wait for all of it.
        let mut sq = ring.submission();
        for j in 0..rows {
            let r = next() % total;
            // `locate` returns (tensor id, byte offset within that tensor).
            let (tid, within) = t.locate(r as usize);
            let info = &infos[tid];
            let fd = shards[info.shard].dfd;
            let off = info.offset as u64 + within as u64;
            let dst = unsafe { buf.as_mut_ptr().add(j * stride) };
            let e = opcode::Read::new(
                types::Fd(fd),
                dst,
                stride as u32,
            )
            .offset(off & !511);
            unsafe { sq.push(&e.build().user_data(j as u64)).expect("sq full") };
        }
        drop(sq);
        ring.submit_and_wait(rows).expect("submit");
        let mut cq = ring.completion();
        for _ in 0..rows {
            let _ = cq.next();
        }
        done += 1;
    }
    let ms = t0.elapsed().as_secs_f64() * 1e3 / done as f64;
    println!("{rows} rows of {row_bytes} B, O_DIRECT, io_uring qd={qd}, {iters} iterations");
    println!("  {ms:8.3} ms/call   {:8.3} ms/row", ms / rows as f64);
    println!("  (the pread path measured 0.154 ms/call at 16 rows, 0.339 ms at 64)");
}

