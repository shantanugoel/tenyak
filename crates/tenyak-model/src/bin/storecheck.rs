//! Weight promotion check: promote a set of tensors through the store's real
//! path (staged `O_DIRECT`/buffered reads into pinned memory, then DMA) and
//! compare every byte of the device copy with the file.
//!
//! The set covers what the staging arithmetic can get wrong: the smallest
//! tensors, tensors whose file offset is not 4 KiB aligned (the `O_DIRECT`
//! head/tail widening), tensors larger than one 16 MiB staging chunk (both
//! staging buffers), the largest tensor, and tensors fused from per-expert
//! pieces (`tenyak_model::layout`: an FP8 checkpoint's experts and their
//! 256-byte block scales), whose device copy must equal the concatenation of
//! the pieces.  On an FP8 n-gram table, gathered rows must equal
//! `bf16(e4m3(q) * weight_scale)` of the stored bytes.  Negative control: one tensor's
//! device copy compared against a different tensor's bytes must mismatch.
//!
//! ```text
//! ./target/release/storecheck models/qwen4-35b-a3b [--n 40]
//! ```

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use tenyak_model::store::{PromoteFault, StoreOptions, StorePolicy};
use tenyak_model::{ModelConfig, ModelStore};

#[path = "storecheck/nemochonk.rs"]
mod nemochonk;

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    if args.iter().skip(1).any(|a| a == "--slice-fault") {
        run_slice_fault();
        return;
    }
    let dir = Path::new(&args[1]);
    if dir.join("params.json").exists() && !dir.join("config.json").exists() {
        let reference = args.iter().position(|a| a == "--reference")
            .and_then(|i| args.get(i + 1)).map(Path::new);
        let result = match reference {
            Some(reference) => nemochonk::run(dir, reference, args.iter().any(|a| a == "--sample")),
            None => Err("NemoChonk requires --reference DIR from tools/oracle/nemochonk/load_reference.py".into()),
        };
        if let Err(e) = result {
            eprintln!("storecheck: {e}");
            std::process::exit(1);
        }
        return;
    }
    let store = if dir.join("config.json").exists() {
        let cfg = ModelConfig::from_dir(dir).expect("config");
        let policy = StorePolicy::from_config(&cfg, true);
        ModelStore::open_with_policy(dir, policy, StoreOptions { include_mtp: true }).expect("store")
    } else {
        ModelStore::open(dir).expect("store")
    };
    let n: usize = args
        .iter()
        .position(|a| a == "--n")
        .map(|i| args[i + 1].parse().unwrap())
        .unwrap_or(40);
    let ids: Vec<usize> = store.warm_order();
    let mut pick: Vec<usize> = Vec::new();
    let mut by_size = ids.clone();
    by_size.sort_by_key(|&i| store.infos[i].nbytes);
    pick.extend(by_size.iter().take(n / 4));
    pick.extend(
        ids.iter()
            .filter(|&&i| !store.infos[i].offset.is_multiple_of(4096))
            .take(n / 4),
    );
    pick.extend(
        ids.iter()
            .filter(|&&i| store.infos[i].nbytes > (16 << 20) && store.infos[i].nbytes < (300 << 20))
            .take(n / 4),
    );
    pick.push(*by_size.last().unwrap());
    // fused tensors that are not promoted per expert (block scales)
    pick.extend(
        ids.iter()
            .filter(|&&i| !store.infos[i].is_contiguous() && !store.is_sliced(i))
            .take(4),
    );
    pick.sort();
    pick.dedup();
    let mut bad = 0usize;
    let mut bytes = 0usize;
    let mut unaligned = 0usize;
    let mut multi = 0usize;
    let mut fused = 0usize;
    let has_fused = store.infos.iter().any(|i| !i.is_contiguous());
    let mut neg_ok = false;
    let mut prev: Option<(usize, Vec<u8>)> = None;
    for &id in &pick {
        let info = &store.infos[id];
        let p = store.device_ptr(id).expect("promote");
        let mut dev = vec![0u8; info.nbytes];
        let rc = unsafe {
            tenyak_cuda::device_to_host(dev.as_mut_ptr() as *mut _, p as *const _, info.nbytes)
        };
        assert_eq!(rc, 0, "download");
        let host = store.host_copy(id);
        if dev != host {
            let first = dev.iter().zip(&host).position(|(a, b)| a != b).unwrap_or(0);
            println!(
                "MISMATCH {} ({} bytes, offset {}): first differing byte {first}",
                info.name, info.nbytes, info.offset
            );
            bad += 1;
        }
        bytes += info.nbytes;
        unaligned += !info.offset.is_multiple_of(4096) as usize;
        fused += !info.is_contiguous() as usize;
        multi += (info.nbytes > (16 << 20)) as usize;
        if let Some((pid, pdev)) = &prev {
            let other = store.host_copy(*pid);
            if !neg_ok && pdev.len() == info.nbytes && dev != other {
                neg_ok = true;
            }
            if !neg_ok && pdev.len() != info.nbytes {
                neg_ok = true; // sizes differ: a swapped tensor cannot compare equal
            }
        }
        prev = Some((id, dev));
    }
    // Per-expert promotion: a few experts of two stacked tensors (one with an
    // unaligned file offset if there is one), byte-compared slice by slice;
    // the tensor must not report resident until every expert is, and a full
    // promotion afterwards must still match the file.
    let mut sliced_checked = 0usize;
    let mut sliced_bad = 0usize;
    let sliced: Vec<usize> = ids
        .iter()
        .copied()
        .filter(|&i| store.is_sliced(i) && !pick.contains(&i))
        .collect();
    let mut sl_pick: Vec<usize> = sliced
        .iter()
        .copied()
        .filter(|&i| !store.infos[i].offset.is_multiple_of(4096))
        .take(1)
        .collect();
    let more: Vec<usize> = sliced
        .iter()
        .copied()
        .filter(|i| !sl_pick.contains(i))
        .take(2 - sl_pick.len().min(2))
        .collect();
    sl_pick.extend(more);
    // a fused stacked tensor promoted several experts per slice (FP8 down_proj)
    if let Some(&f) = sliced
        .iter()
        .find(|&&i| !store.infos[i].is_contiguous() && store.infos[i].name.ends_with("down_proj"))
    {
        if !sl_pick.contains(&f) {
            sl_pick.push(f);
        }
    }
    for &id in &sl_pick {
        let info = &store.infos[id];
        let n = info.shape[0];
        let sb = info.nbytes / n;
        let which = [0usize, 3, n / 2, n - 1];
        store.ensure_slices(id, &which).expect("slices");
        let base = store.base_ptr(id).expect("base");
        if store.is_resident(id) {
            println!(
                "{}: reports resident after {} of {n} experts",
                info.name,
                which.len()
            );
            sliced_bad += 1;
        }
        let host = store.host_copy(id);
        for &e in &which {
            let mut dev = vec![0u8; sb];
            let rc = unsafe {
                tenyak_cuda::device_to_host(
                    dev.as_mut_ptr() as *mut _,
                    (base as *const u8).add(e * sb) as *const _,
                    sb,
                )
            };
            assert_eq!(rc, 0, "download slice");
            if dev[..] != host[e * sb..(e + 1) * sb] {
                println!("MISMATCH {} expert {e}", info.name);
                sliced_bad += 1;
            }
            sliced_checked += 1;
        }
        let p = store.device_ptr(id).expect("promote rest");
        let mut dev = vec![0u8; info.nbytes];
        let rc = unsafe {
            tenyak_cuda::device_to_host(dev.as_mut_ptr() as *mut _, p as *const _, info.nbytes)
        };
        assert_eq!(rc, 0, "download");
        if dev != host || !store.is_resident(id) {
            println!(
                "MISMATCH {} after full promotion (resident {})",
                info.name,
                store.is_resident(id)
            );
            sliced_bad += 1;
        }
        bytes += info.nbytes;
    }
    println!(
        "per-expert promotion: {} tensors, {} slices checked then completed; {} problems",
        sl_pick.len(),
        sliced_checked,
        sliced_bad
    );
    bad += sliced_bad;
    println!(
        "{} tensors, {:.2} GiB: {} with an unaligned file offset, {} spanning several staging chunks; {} mismatched",
        pick.len(),
        bytes as f64 / (1u64 << 30) as f64,
        unaligned,
        multi,
        bad
    );
    println!(
        "negative control (a device copy against another tensor's bytes): {}",
        if neg_ok { "rejected" } else { "NOT DETECTED" }
    );
    // FP8 n-gram rows: the decode the gather applies
    let mut ngram_ok = true;
    if let Some(t) = store.ngram.as_ref().filter(|t| t.decode.is_some()) {
        let module = &store.infos[t.tensor_ids[0]].name;
        let module = &module[..module.find("shard_").unwrap()];
        let sc = store.require(&format!("{module}weight_scale")).expect("weight_scale");
        let sb = store.host_bytes(sc.id);
        let scale = tenyak_cuda::bf16_to_f32(u16::from_le_bytes([sb[0], sb[1]]));
        let mut nbad = 0;
        let rows = [0usize, 1, t.rows_per_shard - 1, t.rows_per_shard, t.total_rows / 2, t.total_rows - 1];
        for &r in &rows {
            let mut got = vec![0u8; t.row_bytes];
            store.gather_ngram_row(r, &mut got).expect("gather");
            let (tid, off) = t.locate(r);
            let raw = &store.host_bytes(tid)[off..off + t.dim];
            for (c, &q) in raw.iter().enumerate() {
                let want = tenyak_cuda::f32_to_bf16(tenyak_cuda::nvfp4::e4m3_to_f32(q) * scale);
                if u16::from_le_bytes([got[2 * c], got[2 * c + 1]]) != want {
                    nbad += 1;
                }
            }
        }
        ngram_ok = nbad == 0;
        println!(
            "FP8 n-gram rows: {} rows, scale {scale}: {nbad} values differ from bf16(e4m3(q) * scale)",
            rows.len()
        );
    }
    println!("fused (per-expert) tensors checked: {fused}");
    let ok = bad == 0
        && neg_ok
        && unaligned > 0
        && multi > 0
        && ngram_ok
        && (!has_fused || fused > 0);
    println!("storecheck: {}", if ok { "PASS" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
}

/// Run `f` on a helper thread and require its result within 2 s.
/// `rx.recv_timeout` yields `Result<Result<(), String>, RecvTimeoutError>`, so
/// a failed promotion is `Ok(Err(e))`.
fn within_2s<F>(what: &str, f: F) -> Result<(), String>
where
    F: FnOnce() -> Result<(), String> + Send + 'static,
{
    let (tx, rx) = std::sync::mpsc::channel();
    let h = std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    match rx.recv_timeout(Duration::from_secs(2)) {
        Ok(r) => {
            let _ = h.join();
            r
        }
        Err(_) => {
            // Exit immediately without unwinding: the spinning thread is not in
            // WARM_THREADS, so the atexit handler will not wait for it and CUDA
            // must not be torn down under it.
            println!("slice fault: FAIL ({what}: ensure_slices did not return within 2 s)");
            std::process::exit(1);
        }
    }
}

/// `--slice-fault`: what a sliced expert promotion does when its mapping or
/// its copy fails.  Three scenarios, each on a fresh store over the same
/// fixture: the failure must come back to every later caller and must leave
/// no mapping behind.
fn run_slice_fault() {
    let dir = std::path::PathBuf::from("tmp/storecheck-slice-fixture");
    let _ = std::fs::remove_dir_all(&dir);

    // One stacked expert tensor: two experts of 1024 x 1024 bf16 = 2 MiB
    // each, one mapping granule apiece.
    let header = r#"{"model.layers.0.mlp.experts.gate_up_proj.weight":{"dtype":"BF16","shape":[2,1024,1024],"data_offsets":[0,4194304]}}"#;
    let nbytes: usize = 2 * 1024 * 1024 * 2;
    let mut buf = Vec::with_capacity(8 + header.len() + nbytes);
    buf.extend_from_slice(&(header.len() as u64).to_le_bytes());
    buf.extend_from_slice(header.as_bytes());
    buf.extend((0..nbytes).map(|i| (i.wrapping_mul(31).wrapping_add(7) & 0xff) as u8));
    std::fs::create_dir_all(&dir).expect("create fixture dir");
    std::fs::write(dir.join("model.safetensors"), &buf).expect("write fixture");

    // Open the store first, so CUDA is initialised before the granularity is
    // read.
    let open_fixture = || -> (Arc<ModelStore>, usize) {
        let store = Arc::new(ModelStore::open(&dir).expect("fixture store"));
        let id = store.infos.iter().position(|i| i.name.contains(".experts.")).expect("the expert tensor");
        let is_sl = store.is_sliced(id);
        let gran = tenyak_cuda::VmmRange::granularity();
        let info = &store.infos[id];
        let n = info.shape.first().copied().unwrap_or(0);
        let per_expert = info.nbytes.checked_div(n).unwrap_or(0);
        if gran == 0 || per_expert == 0 || !per_expert.is_multiple_of(gran) || !is_sl {
            println!(
                "slice fault: SKIP/FAIL (preconditions unmet: gran={gran}, per_expert={per_expert}, is_sliced={is_sl}; ensure TENYAK_SLICED=1)"
            );
            store.stop_warmers();
            let _ = std::fs::remove_dir_all(&dir);
            std::process::exit(1);
        }
        assert!(is_sl, "the fixture tensor is not promoted per expert");
        (store, id)
    };

    let mut fails = 0usize;
    let mut fail = |msg: String| {
        println!("FAIL {msg}");
        fails += 1;
    };

    // ---- scenario A: the mapping fails ----------------------------------
    let map_ms;
    {
        let (store, id) = open_fixture();
        let name = store.infos[id].name.clone();
        store.set_promote_fault_for_test(PromoteFault::MapNth(1));
        let s1 = Arc::clone(&store);
        let t0 = Instant::now();
        let r1 = within_2s("map failure, first call", move || s1.ensure_slices(id, &[0]));
        map_ms = t0.elapsed().as_secs_f64() * 1e3;
        match &r1 {
            Ok(()) => fail("map failure, first call: ensure_slices returned Ok(())".to_string()),
            Err(e) => {
                let names = e.matches(name.as_str()).count();
                if !e.contains("injected map failure") {
                    fail(format!("map failure, first call: {e}"));
                } else if names != 1 {
                    fail(format!("map failure, first call: the tensor name appears {names} times: {e}"));
                }
            }
        }
        let s2 = Arc::clone(&store);
        let r2 = within_2s("map failure, second call", move || s2.ensure_slices(id, &[0]));
        match &r2 {
            Ok(()) => fail("map failure, second call: ensure_slices returned Ok(())".to_string()),
            Err(e) => {
                let names = e.matches(name.as_str()).count();
                if !e.contains("injected map failure") {
                    fail(format!("map failure, second call: {e}"));
                } else if names != 1 {
                    fail(format!("map failure, second call: the tensor name appears {names} times: {e}"));
                }
            }
        }
        let mapped = store.sliced_mapped_bytes(id);
        if mapped != 0 {
            fail(format!("map failure: {mapped} bytes stay mapped after both calls"));
        }
        store.stop_warmers();
        drop(store);
    }

    // ---- scenario B: the copy fails ------------------------------------
    let copy_ms;
    {
        let (store, id) = open_fixture();
        let name = store.infos[id].name.clone();
        store.set_promote_fault_for_test(PromoteFault::CopyNth(1));
        let s1 = Arc::clone(&store);
        let t0 = Instant::now();
        let r1 = within_2s("copy failure, first call", move || s1.ensure_slices(id, &[0]));
        copy_ms = t0.elapsed().as_secs_f64() * 1e3;
        match &r1 {
            Ok(()) => fail("copy failure, first call: ensure_slices returned Ok(())".to_string()),
            Err(e) => {
                let names = e.matches(name.as_str()).count();
                if !e.contains("injected copy failure") {
                    fail(format!("copy failure, first call: {e}"));
                } else if names != 1 {
                    fail(format!("copy failure, first call: the tensor name appears {names} times: {e}"));
                }
            }
        }
        let mapped = store.sliced_mapped_bytes(id);
        if mapped != 0 {
            fail(format!("copy failure: {mapped} bytes stay mapped after the first call"));
        }
        let s2 = Arc::clone(&store);
        let r2 = within_2s("copy failure, second call", move || s2.ensure_slices(id, &[0]));
        match &r2 {
            Ok(()) => fail("copy failure, second call: ensure_slices returned Ok(())".to_string()),
            Err(e) => {
                let names = e.matches(name.as_str()).count();
                if !e.contains("injected copy failure") {
                    fail(format!("copy failure, second call: {e}"));
                } else if names != 1 {
                    fail(format!("copy failure, second call: the tensor name appears {names} times: {e}"));
                }
            }
        }
        let mapped = store.sliced_mapped_bytes(id);
        if mapped != 0 {
            fail(format!("copy failure: {mapped} bytes stay mapped after both calls"));
        }
        store.stop_warmers();
        drop(store);
    }

    // ---- scenario C: the copy fails with a DMA still queued --------------
    // `CopyNth` short-circuits *before* `staged_copy_range` runs, so the
    // sync-on-error loop that makes the caller's `VmmRange::unmap` safe (no
    // H2D DMA may still be writing into the range) is never exercised.  This
    // fault fires inside `staged_copy_range`, after the real `memcpy_async`
    // has been queued on the staging streams and before the trailing sync.
    let queue_ms;
    {
        let (store, id) = open_fixture();
        let name = store.infos[id].name.clone();
        store.set_promote_fault_for_test(PromoteFault::CopyAfterQueue);
        let s1 = Arc::clone(&store);
        let t0 = Instant::now();
        let r1 = within_2s("copy-after-queue failure, first call", move || s1.ensure_slices(id, &[0]));
        queue_ms = t0.elapsed().as_secs_f64() * 1e3;
        let want = match &r1 {
            Ok(()) => {
                fail("copy-after-queue failure, first call: ensure_slices returned Ok(())".to_string());
                None
            }
            Err(e) => {
                let names = e.matches(name.as_str()).count();
                if !e.contains("injected failure after queueing the copy") {
                    fail(format!("copy-after-queue failure, first call: {e}"));
                    None
                } else if names != 1 {
                    fail(format!("copy-after-queue failure, first call: the tensor name appears {names} times: {e}"));
                    None
                } else {
                    Some(e.clone())
                }
            }
        };
        let mapped = store.sliced_mapped_bytes(id);
        if mapped != 0 {
            fail(format!("copy-after-queue failure: {mapped} bytes stay mapped after the first call"));
        }
        // `CopyAfterQueue` never disarms itself, so without this the second
        // call would re-enter `promote_run` and fail identically even if a bug
        // had reset the slice's state instead of marking it terminally failed.
        // With the fault disarmed, a fast verbatim error can only come from the
        // stored one.
        store.set_promote_fault_for_test(PromoteFault::None);
        let s2 = Arc::clone(&store);
        let t1 = Instant::now();
        let r2 = within_2s("copy-after-queue failure, second call", move || s2.ensure_slices(id, &[0]));
        let second_ms = t1.elapsed().as_secs_f64() * 1e3;
        match (&r2, &want) {
            (Ok(()), _) => fail("copy-after-queue failure, second call: ensure_slices returned Ok(())".to_string()),
            (Err(e), Some(w)) => {
                // fail fast with the *stored* error: verbatim, and no spin
                if e != w {
                    fail(format!("copy-after-queue failure, second call: {e} is not the stored error {w}"));
                }
                if second_ms > 1000.0 {
                    fail(format!("copy-after-queue failure, second call: took {second_ms:.1} ms, it must fail fast"));
                }
            }
            (Err(e), None) => {
                let names = e.matches(name.as_str()).count();
                if names != 1 {
                    fail(format!("copy-after-queue failure, second call: the tensor name appears {names} times: {e}"));
                }
            }
        }
        let mapped = store.sliced_mapped_bytes(id);
        if mapped != 0 {
            fail(format!("copy-after-queue failure: {mapped} bytes stay mapped after both calls"));
        }
        store.stop_warmers();
        drop(store);
    }

    let _ = std::fs::remove_dir_all(&dir);
    drop(fail);
    if fails == 0 {
        println!("slice fault: map failure -> Err in {map_ms:.1} ms, 0 bytes mapped, second call Err (ok)");
        println!("slice fault: copy failure -> Err in {copy_ms:.1} ms, 0 bytes mapped, second call Err (ok)");
        println!("slice fault: copy-after-queue failure -> Err in {queue_ms:.1} ms, 0 bytes mapped, second call Err (ok)");
        println!(
            "slice fault: 3/3 scenarios passed (map {map_ms:.1} ms, copy {copy_ms:.1} ms, copy-after-queue {queue_ms:.1} ms, 0 bytes mapped)"
        );
        println!("storecheck: PASS");
    } else {
        println!("storecheck: FAIL ({fails})");
        std::process::exit(1);
    }
}
