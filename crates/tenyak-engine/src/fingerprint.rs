//! The prefix-store fingerprint's shared parts (#98).
//!
//! Every byte written here is part of the on-disk identity of the NVMe prefix
//! entries: changing any of it (an order, a width, a code) invalidates users'
//! stores and must re-record `tests/gpu_prefix_fingerprint.rs`, in a PR of its
//! own.  Codes are append-only: a new arch or quant scheme takes the next number.
//!
//! The runners (`Qwen4Runner::prefix_fingerprint`,
//! `Inkling2Runner::prefix_fingerprint`) call these in this order and keep their
//! model-specific parts (config fields, per-layer weight format, drafter) themselves:
//!
//! 1. [`base`]: header, format version, arch and quant tags, config files
//!    (then the runner's config fields),
//! 2. [`shard_manifest`],
//! 3. the runner's per-layer weight format,
//! 4. [`kv_geometry`],
//! 5. the runner's drafter identity.

use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use tenyak_cuda::kernels::KvDtype;
use tenyak_model::store::Shard;
use tenyak_model::{ModelArch, QuantScheme};

use crate::util::Sha256;

const TAG: &[u8] = b"tenyak-prefix-store-fingerprint-v2\0";
const CONFIG_FILES: [&str; 2] = ["config.json", "hf_quant_config.json"];

/// A hasher that has taken the header, format version, arch and quant tags and
/// the checkpoint's config files (length and bytes of each; `0` when unreadable).
pub(crate) fn base(arch: ModelArch, quant: &QuantScheme, model_dir: &Path) -> Sha256 {
    let mut h = Sha256::new();
    h.update(TAG);
    h.update_u64(crate::prefixdisk::FORMAT_VERSION as u64);
    h.update_u64(match arch {
        ModelArch::Qwen4Moe => 0,
        ModelArch::Inkling2Loop => 1,
    });
    h.update_u64(match quant {
        QuantScheme::None => 0,
        QuantScheme::Fp8Block128 => 1,
        QuantScheme::Inkling2Mixed(_) => 2,
    });
    for name in CONFIG_FILES {
        match std::fs::read(model_dir.join(name)) {
            Ok(bytes) => {
                h.update_u64(bytes.len() as u64);
                h.update(&bytes);
            }
            // absent and empty hash the same: kept, this is today's identity
            Err(_) => h.update_u64(0),
        }
    }
    h
}

/// The weight shards: their count, then per shard its name, size, safetensors
/// header and the first and last 4 KiB of its payload.
pub(crate) fn shard_manifest(h: &mut Sha256, shards: &[Shard]) {
    h.update_u64(shards.len() as u64);
    for sh in shards {
        let name = sh.path.file_name().map(|s| s.as_bytes()).unwrap_or(b"");
        shard(h, name, &sh.mmap, sh.header.data_start);
    }
}

/// One shard: `file` is its whole mapped bytes, `data_start` the payload offset.
pub(crate) fn shard(h: &mut Sha256, name: &[u8], file: &[u8], data_start: usize) {
    h.update_u64(name.len() as u64);
    h.update(name);
    h.update_u64(file.len() as u64);
    h.update_u64(data_start as u64);
    let hdr_end = data_start.min(file.len());
    h.update(&file[..hdr_end]);
    let payload = &file[hdr_end..];
    h.update(&payload[..payload.len().min(4096)]);
    if payload.len() > 4096 {
        h.update(&payload[payload.len() - 4096..]);
    }
}

/// The KV format and the store's range and snapshot geometry.  `pieces` is `None`
/// with no slots (then only a zero snapshot size is hashed), else the per-slot
/// snapshot piece sizes (`Some(&[])` hashes a zero size and a zero count: not the
/// same as `None`).
pub(crate) fn kv_geometry(
    h: &mut Sha256,
    kv: KvDtype,
    kv_row: usize,
    range_count: usize,
    kv_token_bytes: usize,
    pieces: Option<&[usize]>,
) {
    h.update_u64(kv.code() as u64);
    h.update_u64(kv_row as u64);
    h.update_u64(range_count as u64);
    h.update_u64(kv_token_bytes as u64);
    match pieces {
        None => h.update_u64(0),
        Some(p) => {
            h.update_u64(p.iter().sum::<usize>() as u64);
            h.update_u64(p.len() as u64);
            for &n in p {
                h.update_u64(n as u64);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use tenyak_model::safetensors::ShardHeader;
    use tenyak_model::ModelConfig;

    use super::*;

    fn hex(d: [u8; 32]) -> String {
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    fn oracle(model: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/oracle").join(model)
    }

    fn base_hex(model: &str) -> String {
        let dir = oracle(model);
        let cfg = ModelConfig::from_dir(&dir).expect("tiny config");
        hex(base(cfg.common.arch, &cfg.quant, &dir).finish())
    }

    /// stacked has no `hf_quant_config.json` (the `0` branch), inkling2 has one.
    /// The pinned values also match an independent `hashlib` computation of the layout.
    #[test]
    fn base_digest_tiny() {
        let stacked = base_hex("tiny-model-stacked");
        let ink = base_hex("tiny-inkling2");
        assert_eq!(stacked, "5b84535f1d846863de092a53739cd63b2487eb032dcd14eec092f005f97ad440");
        assert_eq!(ink, "e18fac8fb20bcaf4db972125e37f87b2c24212b39a8428bf35026944f4960922");
        assert_ne!(stacked, ink);
    }

    fn shard_hex(name: &[u8], file: &[u8], data_start: usize) -> String {
        let mut h = Sha256::new();
        shard(&mut h, name, file, data_start);
        hex(h.finish())
    }

    #[test]
    fn shard_digest_tiny() {
        let f = std::fs::read(oracle("tiny-model-stacked").join("model.safetensors")).expect("tiny shard");
        let ds = ShardHeader::parse(&f).expect("tiny header").data_start;
        assert_eq!(
            shard_hex(b"model.safetensors", &f, ds),
            "364c862cb44261a20b72eefcdd654fe39073e4cb5d4a14c063720f9653145118"
        );
    }

    /// The head and tail of the payload: under 4096 bytes only the head, exactly
    /// 4096 still only the head, one more and the last 4096 are hashed too.
    #[test]
    fn shard_digest_head_tail_boundary() {
        let ds = 8usize;
        let file = |payload: usize| -> Vec<u8> {
            (0..ds + payload).map(|i| (i.wrapping_mul(31) % 251) as u8).collect()
        };
        let under = shard_hex(b"s", &file(4095), ds);
        let exact = shard_hex(b"s", &file(4096), ds);
        let over = shard_hex(b"s", &file(4097), ds);
        assert_eq!(under, "b2d1f39140d8aa850ceb033d571ca8bd1daf6a71ce6a6322298ca64e80bace09");
        assert_eq!(exact, "69ee2fc647fe97faeb1d127bee7b6d0f9bdff27bf0f5ede78fb35b064084089f");
        assert_eq!(over, "a3c08aa75c5a070d5aed0c71177f424cc19688a742a56c4795837bf26110691c");
        assert!(under != exact && exact != over);

        // payload bytes [0, 4096) and the last 4096 are hashed; those between are not
        let mut f = file(12288);
        let base_digest = shard_hex(b"s", &f, ds);
        f[ds + 100] ^= 1;
        assert_ne!(shard_hex(b"s", &f, ds), base_digest, "payload head must be hashed");
        f[ds + 100] ^= 1;
        f[ds + 5000] ^= 1;
        assert_eq!(shard_hex(b"s", &f, ds), base_digest, "payload middle is not hashed");
        f[ds + 5000] ^= 1;
        let n = f.len();
        f[n - 1] ^= 1;
        assert_ne!(shard_hex(b"s", &f, ds), base_digest, "payload tail must be hashed");
    }

    /// No slots hashes one `0`; no pieces with slots hashes a `0` size and a `0`
    /// count: the runners pass `None` exactly when `slots == 0`.
    #[test]
    fn kv_geometry_slots_zero_vs_empty() {
        let digest = |pieces: Option<&[usize]>| {
            let mut h = Sha256::new();
            kv_geometry(&mut h, KvDtype::Fp8, 512, 3, 1024, pieces);
            hex(h.finish())
        };
        let none = digest(None);
        let empty = digest(Some(&[]));
        assert_eq!(none, "1bf9130e398cf8932d4fa341f6e9f73578d660ae66e6653b2fe7746c936c85e7");
        assert_eq!(empty, "4abfafa54538e5a95cd9ecb36c6d80c1b009f392c13e2f500ecb64acffe7e27f");
        assert_ne!(none, empty);
        assert_ne!(digest(Some(&[4096, 8192])), digest(Some(&[8192, 4096])));
    }
}
