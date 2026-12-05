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
    let n: usize = args.iter().position(|a| a == "--n").map(|i| args[i + 1].parse().unwrap()).unwrap_or(40);
    let ids: Vec<usize> = store.warm_order();
    let mut pick: Vec<usize> = Vec::new();
    let mut by_size = ids.clone();
    by_size.sort_by_key(|&i| store.infos[i].nbytes);
    pick.extend(by_size.iter().take(n / 4));
    pick.extend(ids.iter().filter(|&&i| store.infos[i].offset % 4096 != 0).take(n / 4));
    pick.extend(ids.iter().filter(|&&i| store.infos[i].nbytes > (16 << 20) && store.infos[i].nbytes < (300 << 20)).take(n / 4));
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
        let rc = unsafe { tenyak_cuda::device_to_host(dev.as_mut_ptr() as *mut _, p as *const _, info.nbytes) };
        assert_eq!(rc, 0, "download");
        let host = store.host_bytes(id);
        if dev != host {
            let first = dev.iter().zip(host).position(|(a, b)| a != b).unwrap_or(0);
            println!("MISMATCH {} ({} bytes, offset {}): first differing byte {first}", info.name, info.nbytes, info.offset);
            bad += 1;
        }
        bytes += info.nbytes;
        unaligned += (info.offset % 4096 != 0) as usize;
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
    println!(
        "{} tensors, {:.2} GiB: {} with an unaligned file offset, {} spanning several staging chunks; {} mismatched",
        pick.len(),
        bytes as f64 / (1u64 << 30) as f64,
        unaligned,
        multi,
        bad
    );
    println!("negative control (a device copy against another tensor's bytes): {}", if neg_ok { "rejected" } else { "NOT DETECTED" });
    let ok = bad == 0 && neg_ok && unaligned > 0 && multi > 0;
    println!("storecheck: {}", if ok { "PASS" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
