//! On-disk cache of the DSpark drafter's folded output head.
//!
//! `DsparkDrafter` folds the unembedding into the Markov head's hidden-out
//! projection once per start, `fold_w[v, r] = bf16(sum_k unembed[v, k] *
//! hidden_out_w[k, r])` in FP64: for Inkling-2-Mini 200,058 x 256 x 2,304,
//! about 118 G FP64 FMAs, 1.34 s on GB10 -- most of a warm start (issue #54).
//! The result depends only on the checkpoint, so it is cached here and
//! verified before use; a miss computes it as before and writes it back.
//!
//! Key: SHA-256 over a format tag, the shapes, and for each source tensor its
//! name, dtype, shape, shard file (path, size, mtime) and byte offset, plus
//! sampled windows of its bytes read from the device copy.  The file carries
//! the key and a 64-bit checksum of its payload (corruption, not tampering:
//! SHA-256 over the 98 MiB payload took ~0.3 s of the start it was saving); a file that does not match either is
//! ignored and rewritten.  Writes go to a temporary file renamed into place,
//! so two engines starting at once each see a whole file or none.  Failing to
//! read or write the cache is never an error.
//!
//! Location: `$TENYAK_CACHE_DIR`, else `$XDG_CACHE_HOME/tenyak`, else
//! `~/.cache/tenyak`.  `TENYAK_DSPARK_FOLD_CACHE=0` turns it off.

use std::io::Write;
use std::os::raw::c_void;
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;

use tenyak_cuda::{memcpy_async, Stream, MEMCPY_DEVICE_TO_HOST, MEMCPY_HOST_TO_DEVICE};
use tenyak_model::ModelStore;

use crate::prefixdisk::Sha256;

const MAGIC: &[u8; 8] = b"TYFOLD02";
/// Bump when `k_dspark_fold_fp64`'s arithmetic changes (the kernel in
/// `kernels/tenyak_dflash.cu` carries the same reminder).
const KERNEL_TAG: &str = "k_dspark_fold_fp64/v1";
const WINDOW: usize = 4096;
const WINDOWS: usize = 16;

fn cache_dir() -> Option<PathBuf> {
    if std::env::var("TENYAK_DSPARK_FOLD_CACHE").is_ok_and(|v| v == "0") {
        return None;
    }
    let var = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    if let Some(d) = var("TENYAK_CACHE_DIR") {
        return Some(PathBuf::from(d));
    }
    if let Some(d) = var("XDG_CACHE_HOME") {
        return Some(PathBuf::from(d).join("tenyak"));
    }
    var("HOME").map(|h| PathBuf::from(h).join(".cache/tenyak"))
}

/// A fast 64-bit checksum (four independent multiply-rotate lanes over u64
/// words, then the tail), for detecting a torn or corrupted file.
fn checksum(data: &[u8]) -> u64 {
    const P: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut lanes = [0x243F_6A88_85A3_08D3u64, 0x1319_8A2E_0370_7344, 0xA409_3822_299F_31D0, 0x082E_FA98_EC4E_6C89];
    let (chunks, rest) = data.as_chunks::<32>();
    for c in chunks {
        for (i, l) in lanes.iter_mut().enumerate() {
            let w = u64::from_le_bytes(c[i * 8..i * 8 + 8].try_into().unwrap());
            *l = (*l ^ w).wrapping_mul(P).rotate_left(29);
        }
    }
    let mut h = data.len() as u64;
    for l in lanes {
        h = (h ^ l).wrapping_mul(P).rotate_left(31);
    }
    for &b in rest {
        h = (h ^ b as u64).wrapping_mul(P).rotate_left(31);
    }
    h ^ (h >> 33)
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Windows `(off, n)` of a resident tensor, read back from the device with
/// one synchronisation.
fn read_device(store: &ModelStore, id: usize, wins: &[(usize, usize)], s: &Stream) -> Result<Vec<u8>, String> {
    let base = store.device_ptr(id)? as *const u8;
    let mut out = vec![0u8; wins.iter().map(|w| w.1).sum()];
    let mut at = 0;
    for &(off, n) in wins {
        let dst = out[at..].as_mut_ptr() as *mut c_void;
        if let Err(e) = memcpy_async(dst, unsafe { base.add(off) } as *const c_void, n, MEMCPY_DEVICE_TO_HOST, s) {
            // copies already queued still target `out`: drain before dropping it
            let _ = s.sync();
            return Err(format!("fold cache read-back: cuda {e}"));
        }
        at += n;
    }
    s.sync().map_err(|e| format!("fold cache sync: cuda {e}"))?;
    Ok(out)
}

/// The cache key for folding `ids` (unembed, hidden_out_w, hidden_out_b) to
/// `vocab x rank`.
pub fn key(store: &ModelStore, ids: &[usize], vocab: usize, h: usize, rank: usize, s: &Stream) -> Result<[u8; 32], String> {
    if cache_dir().is_none() {
        return Err("fold cache disabled".into());
    }
    let mut sha = Sha256::new();
    sha.update(MAGIC);
    sha.update(KERNEL_TAG.as_bytes());
    for v in [vocab, h, rank] {
        sha.update_u64(v as u64);
    }
    for &id in ids {
        let info = &store.infos()[id];
        sha.update(info.name.as_bytes());
        sha.update(format!("{:?}{:?}", info.dtype, info.shape).as_bytes());
        sha.update_u64(info.nbytes as u64);
        for p in &info.pieces {
            let shard = &store.shards()[p.shard];
            // a shard we cannot stat gets no cache at all, rather than a key
            // that would not notice the file changing
            let real = std::fs::canonicalize(&shard.path).map_err(|e| format!("{}: {e}", shard.path.display()))?;
            let m = std::fs::metadata(&real).map_err(|e| format!("{}: {e}", real.display()))?;
            sha.update(real.to_string_lossy().as_bytes());
            sha.update_u64(m.len());
            sha.update_u64(m.ino());
            sha.update_u64(m.mtime() as u64);
            sha.update_u64(m.mtime_nsec() as u64);
            sha.update_u64(p.offset as u64);
            sha.update_u64(p.nbytes as u64);
        }
        // sampled payload: the first and last window and evenly spaced ones
        let n = info.nbytes;
        let w = WINDOW.min(n);
        let mut offs = vec![0, n - w];
        if n > w {
            offs.extend((1..=WINDOWS).map(|i| (n - w) * i / (WINDOWS + 1)));
        }
        let wins: Vec<(usize, usize)> = offs.into_iter().map(|o| (o, w)).collect();
        sha.update(&read_device(store, id, &wins, s)?);
    }
    Ok(sha.finish())
}

fn path(key: &[u8; 32]) -> Option<PathBuf> {
    cache_dir().map(|d| d.join(format!("dspark-fold-{}.bin", hex(key))))
}

/// Fill `fold_w` / `fold_b` (`w_bytes` / `b_bytes`) from the cache.  `false`
/// on any miss.
pub fn load(key: &[u8; 32], fold_w: *mut c_void, w_bytes: usize, fold_b: *mut c_void, b_bytes: usize, s: &Stream) -> bool {
    let Some(p) = path(key) else { return false };
    let Ok(data) = std::fs::read(&p) else { return false };
    let head = MAGIC.len() + 32 + 16;
    if data.len() != head + w_bytes + b_bytes + 8
        || &data[..8] != MAGIC
        || data[8..40] != key[..]
        || u64::from_le_bytes(data[40..48].try_into().unwrap()) != w_bytes as u64
        || u64::from_le_bytes(data[48..56].try_into().unwrap()) != b_bytes as u64
    {
        return false;
    }
    let payload = &data[head..head + w_bytes + b_bytes];
    if checksum(payload).to_le_bytes()[..] != data[head + w_bytes + b_bytes..] {
        eprintln!("[tenyak] DSpark fold cache {}: checksum mismatch, recomputing", p.display());
        return false;
    }
    let up = |dst: *mut c_void, src: &[u8]| memcpy_async(dst, src.as_ptr() as *const c_void, src.len(), MEMCPY_HOST_TO_DEVICE, s);
    let queued = up(fold_w, &payload[..w_bytes]).is_ok() && up(fold_b, &payload[w_bytes..]).is_ok();
    // always drain the stream before `data` is dropped, even after a failed copy
    s.sync().is_ok() && queued
}

/// Write the computed fold to the cache (best effort).
pub fn store(key: &[u8; 32], fold_w: *const c_void, w_bytes: usize, fold_b: *const c_void, b_bytes: usize, s: &Stream) {
    let Some(p) = path(key) else { return };
    let res = (|| -> Result<(), String> {
        // open the temporary file first, so a cache dir we cannot write costs
        // nothing more than the failed open
        let dir = p.parent().ok_or("no parent")?;
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        // unique per process, thread and call, so concurrent writers never
        // share a temporary file; removed on any failure
        static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let name = format!(
            ".{}.{}.{:?}.{}.tmp",
            p.file_name().unwrap().to_string_lossy(),
            std::process::id(),
            std::thread::current().id(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        )
        .replace(['(', ')'], "");
        let tmp = dir.join(name);
        let mut f = std::fs::File::create(&tmp).map_err(|e| e.to_string())?;
        let write = |f: &mut std::fs::File| -> Result<(), String> {
            let mut payload = vec![0u8; w_bytes + b_bytes];
            let (w, b) = payload.split_at_mut(w_bytes);
            let queued = memcpy_async(w.as_mut_ptr() as *mut c_void, fold_w, w_bytes, MEMCPY_DEVICE_TO_HOST, s)
                .and_then(|_| memcpy_async(b.as_mut_ptr() as *mut c_void, fold_b, b_bytes, MEMCPY_DEVICE_TO_HOST, s));
            // drain before `payload` can be dropped, even after a failed copy
            let synced = s.sync();
            queued.and(synced).map_err(|e| format!("cuda {e}"))?;
            let sum = checksum(&payload).to_le_bytes();
            let io = |f: &mut std::fs::File| -> std::io::Result<()> {
                f.write_all(MAGIC)?;
                f.write_all(key)?;
                f.write_all(&(w_bytes as u64).to_le_bytes())?;
                f.write_all(&(b_bytes as u64).to_le_bytes())?;
                f.write_all(&payload)?;
                f.write_all(&sum)?;
                f.sync_all()?;
                std::fs::rename(&tmp, &p)
            };
            io(f).map_err(|e| e.to_string())
        };
        write(&mut f).inspect_err(|_| {
            let _ = std::fs::remove_file(&tmp);
        })
    })();
    if let Err(e) = res {
        eprintln!("[tenyak] DSpark fold cache: not written to {} ({e})", p.display());
    }
}
