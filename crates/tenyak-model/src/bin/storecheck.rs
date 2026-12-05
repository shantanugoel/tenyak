//! Weight promotion check: promote a set of tensors through the store's real
//! path (staged `O_DIRECT`/buffered reads into pinned memory, then DMA) and
//! compare every byte of the device copy with the file.
//!
//! The set covers what the staging arithmetic can get wrong: the smallest
//! tensors, tensors whose file offset is not 4 KiB aligned (the `O_DIRECT`
//! head/tail widening), tensors larger than one 16 MiB staging chunk (both
//! staging buffers), and the largest tensor.  Negative control: one tensor's
//! device copy compared against a different tensor's bytes must mismatch.
//!
//! ```text
//! ./target/release/storecheck models/qwen4-35b-a3b [--n 40]
//! ```

use std::path::Path;

use tenyak_model::ModelStore;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let store = ModelStore::open(Path::new(&args[1])).expect("store");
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
    pick.sort();
    pick.dedup();
    let mut bad = 0usize;
    let mut bytes = 0usize;
    let mut unaligned = 0usize;
    let mut multi = 0usize;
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
        let host = store.host_bytes(id);
        if dev != host {
            let first = dev.iter().zip(host).position(|(a, b)| a != b).unwrap_or(0);
            println!(
                "MISMATCH {} ({} bytes, offset {}): first differing byte {first}",
                info.name, info.nbytes, info.offset
            );
            bad += 1;
        }
        bytes += info.nbytes;
        unaligned += !info.offset.is_multiple_of(4096) as usize;
        multi += (info.nbytes > (16 << 20)) as usize;
        if let Some((pid, pdev)) = &prev {
            let other = store.host_bytes(*pid);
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
        let host = store.host_bytes(id);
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
    let ok = bad == 0 && neg_ok && unaligned > 0 && multi > 0;
    println!("storecheck: {}", if ok { "PASS" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
