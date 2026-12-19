//! The weight holder: keeps a model's weights resident on the device across
//! engine restarts (the warm boot).
//!
//! ```text
//! tools/gpu ./target/release/tenyak-hold models/qwen4-35b-a3b &
//! ```
//!
//! It copies every weight except the n-gram table (67.7 GiB for Qwen4-35B-A3B)
//! into one device allocation and publishes the allocation's CUDA IPC handle
//! and layout in `/dev/shm/tenyak-hold-<hash of the model dir>`.  Every engine
//! that then opens the same model directory maps that allocation instead of
//! reading the weights from disk, so it starts in about a second.  Engines
//! only read the weights, so any number of them can share one holder.
//!
//! The holder runs until it is killed (SIGINT / SIGTERM remove the manifest;
//! after a SIGKILL the next engine sees the stale pid and ignores it).  While it
//! runs the 67.7 GiB is held, so an engine that does *not* use it
//! (`TENYAK_HOLD=0`) will not fit beside it.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use tenyak_model::store::{ModelStore, StoreOptions, StorePolicy};
use tenyak_model::ModelConfig;

static STOP: AtomicBool = AtomicBool::new(false);
extern "C" fn on_signal(_: libc::c_int) {
    STOP.store(true, Ordering::Release);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: tenyak-hold <model-dir> [--threads N]");
        std::process::exit(2);
    }
    // after the usage check and before the holder rewrites its own environment
    knobs::scan();
    let dir = Path::new(&args[1]);
    let threads: usize = args
        .iter()
        .position(|a| a == "--threads")
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    // the holder must not import from another holder
    std::env::set_var("TENYAK_HOLD", "0");
    let path = ModelStore::holder_manifest_path(dir);
    if let Ok(text) = std::fs::read_to_string(&path) {
        if let Some(pid) = text.lines().find_map(|l| l.strip_prefix("pid ")).and_then(|v| v.parse::<i32>().ok()) {
            if unsafe { libc::kill(pid, 0) } == 0 {
                eprintln!("tenyak-hold: pid {pid} already holds {} ({})", dir.display(), path.display());
                std::process::exit(1);
            }
        }
    }
    let t0 = Instant::now();
    let store = if dir.join("config.json").exists() || tenyak_model::config::params_without_config(dir) {
        let cfg = ModelConfig::from_dir(dir).unwrap_or_else(|e| {
            eprintln!("tenyak-hold: {e}");
            std::process::exit(1);
        });
        let policy = StorePolicy::from_config(&cfg, true);
        ModelStore::open_with_policy(dir, policy, StoreOptions { include_mtp: true })
    } else {
        ModelStore::open(dir)
    }
    .unwrap_or_else(|e| {
        eprintln!("tenyak-hold: {e}");
        std::process::exit(1);
    });
    let (arena, path) = store.export_holder(threads).unwrap_or_else(|e| {
        eprintln!("tenyak-hold: {e}");
        std::process::exit(1);
    });
    let gib = arena.bytes() as f64 / (1u64 << 30) as f64;
    println!(
        "tenyak-hold: {gib:.2} GiB resident in {:.1} s, manifest {}",
        t0.elapsed().as_secs_f64(),
        path.display()
    );
    unsafe {
        libc::signal(libc::SIGINT, on_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, on_signal as *const () as libc::sighandler_t);
    }
    while !STOP.load(Ordering::Acquire) {
        std::thread::sleep(std::time::Duration::from_millis(200));
    }
    let _ = std::fs::remove_file(&path);
    drop(arena);
    println!("tenyak-hold: released");
}
