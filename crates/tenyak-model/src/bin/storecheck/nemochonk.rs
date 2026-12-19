use std::path::Path;
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};

use tenyak_model::{ModelConfig, ModelStore, StoreOptions, StorePolicy};

fn mem_available() -> Result<u64, String> {
    std::fs::read_to_string("/proc/meminfo")
        .map_err(|e| e.to_string())?
        .lines()
        .find_map(|l| l.strip_prefix("MemAvailable:"))
        .and_then(|l| l.split_whitespace().next()?.parse::<u64>().ok())
        .map(|kib| kib * 1024)
        .ok_or_else(|| "missing MemAvailable".into())
}

pub fn run(dir: &Path, reference: &Path, sample: bool) -> Result<(), String> {
    let start = Instant::now();
    let available = mem_available()?;
    let cfg = ModelConfig::from_dir(dir)?;
    let opts = StoreOptions { include_mtp: false };
    let store = Arc::new(ModelStore::open_with_policy(
        dir,
        StorePolicy::from_config(&cfg, false),
        opts,
    )?);
    let inv = store
        .nemo_inventory()
        .ok_or("expected a NemoChonk checkpoint")?;
    let expected =
        ModelStore::open_index_with_policy(reference, StorePolicy::qwen4_default(), opts)?;
    if !sample && expected.infos().len() != store.infos().len() {
        return Err(format!(
            "PyTorch produced {} tensors, loader produced {}",
            expected.infos().len(),
            store.infos().len()
        ));
    }
    let gib = |n: u64| n as f64 / (1u64 << 30) as f64;
    let bytes = store.warmable_bytes();
    let required = bytes + (8u64 << 30) + (1u64 << 30); // workers, staging and CUDA
    if !store.is_imported() && available < required {
        return Err(format!(
            "need {:.2} GiB MemAvailable to load {:.2} GiB and leave the 8 GiB floor",
            gib(required),
            gib(bytes)
        ));
    }

    let (done_tx, done_rx) = mpsc::channel::<()>();
    let monitor = std::thread::spawn(move || {
        let mut min = available;
        loop {
            let done = done_rx.recv_timeout(Duration::from_millis(25));
            min = min.min(mem_available()?);
            if !matches!(done, Err(mpsc::RecvTimeoutError::Timeout)) {
                return Ok::<_, String>(min);
            }
        }
    });
    let worker = store.spawn_warmer_with_prefetch(16, 0);
    store.release_warmer();
    store.release_expert_warmer();
    worker
        .join()
        .map_err(|_| "weight promotion thread panicked")?;
    while store.warming() {
        std::thread::sleep(Duration::from_millis(10));
    }
    drop(done_tx);
    let min = monitor.join().map_err(|_| "memory sampler panicked")??;
    if !store.all_resident() || store.resident_bytes() != bytes {
        return Err(format!(
            "loaded {} of {bytes} bytes",
            store.resident_bytes()
        ));
    }
    println!(
        "storecheck NemoChonk load: {} source tensors, {} resident, {:.3} GiB loaded in {:.3} s; peak MemAvailable draw {:.3} GiB, minimum MemAvailable {:.3} GiB{}",
        inv.source_tensors, store.infos().len(), gib(bytes), start.elapsed().as_secs_f64(),
        gib(available - min), gib(min), if store.is_imported() { " (holder)" } else { "" }
    );

    let mut compared = 0usize;
    let mut checked_bytes = 0usize;
    for t in expected.infos() {
        let dst = store.require(&t.name)?;
        let shape_ok = t.shape == dst.shape
            || (sample
                && t.shape.len() == dst.shape.len()
                && t.shape[0] <= dst.shape[0]
                && t.shape[1..] == dst.shape[1..]);
        if !shape_ok || t.dtype != dst.dtype {
            return Err(format!(
                "{}: expected {:?} {:?}, loaded {:?} {:?}",
                t.name, t.dtype, t.shape, dst.dtype, dst.shape
            ));
        }
        let ptr = store.device_ptr(dst.id)?;
        let mut actual = vec![0u8; t.nbytes];
        let rc = unsafe { tenyak_cuda::device_to_host(actual.as_mut_ptr().cast(), ptr, t.nbytes) };
        if rc != 0 {
            return Err(format!("{}: CUDA download error {rc}", t.name));
        }
        let want = expected.host_bytes(t.id);
        if let Some(i) = actual.iter().zip(want).position(|(a, b)| a != b) {
            return Err(format!(
                "{}: byte {i} is {:02x}, PyTorch expected {:02x}",
                t.name, actual[i], want[i]
            ));
        }
        compared += 1;
        checked_bytes += t.nbytes;
    }
    if compared == 0 {
        return Err("empty PyTorch reference".into());
    }
    println!("storecheck NemoChonk: PASS ({compared} tensors, {checked_bytes} bytes identical to PyTorch)");
    Ok(())
}
