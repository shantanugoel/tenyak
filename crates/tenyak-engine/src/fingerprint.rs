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
//! 1. [`base`]: header, the pinned layout version, arch and quant tags, config
//!    files (then the runner's config fields),
//! 2. [`shard_manifest`],
//! 3. the runner's per-layer weight format,
//! 4. [`kv_geometry`],
//! 5. the runner's drafter identity,
//! 6. [`aux_banks`].

use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use tenyak_cuda::kernels::KvDtype;
use tenyak_model::store::Shard;
use tenyak_model::{ModelArch, QuantScheme};

use crate::numerics_epoch::NUMERICS_EPOCH;
use crate::util::Sha256;

const TAG: &[u8] = b"tenyak-prefix-store-fingerprint-v2\0";
const CONFIG_FILES: [&str; 2] = ["config.json", "hf_quant_config.json"];

/// The layout version when #98 pinned the goldens.  `decode_header` refuses
/// other layouts itself, so a layout bump does not move the model digest.
const MODEL_FP_FORMAT: u64 = 2;

/// A hasher that has taken the header, format version, arch and quant tags and
/// the checkpoint's config files (length and bytes of each; `0` when unreadable).
pub(crate) fn base(arch: ModelArch, quant: &QuantScheme, model_dir: &Path) -> Sha256 {
    let mut h = Sha256::new();
    h.update(TAG);
    h.update_u64(MODEL_FP_FORMAT);
    h.update_u64(match arch {
        ModelArch::Qwen4Moe => 0,
        ModelArch::Inkling2Loop => 1,
        ModelArch::Qwen3Dense => 2,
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

/// The drafter's aux banks: their count, then each bank's id, rows rule, number
/// of positional ranges and bytes per row.
pub(crate) fn aux_banks(h: &mut Sha256, banks: &[(u32, u32, u64, u64)]) {
    h.update_u64(banks.len() as u64);
    for &(id, rows_kind, ranges, row_bytes) in banks {
        h.update_u64(id as u64);
        h.update_u64(rows_kind as u64);
        h.update_u64(ranges);
        h.update_u64(row_bytes);
    }
}

// ------------------------------------------------------------------ build identity (#99)

/// One numerics knob's value as the build identity hashes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum KnobValue {
    Text(String),
    /// A `Kind::Path` value, replaced by the process nonce: a path is never
    /// hashed, and an entry written by such a process is private to it.
    Private([u8; 16]),
}

/// Everything about a build that can move its outputs without moving its SASS.
#[derive(Clone, Debug)]
pub(crate) struct BuildIdentity {
    /// `tenyak_cuda::KERNEL_ID`: the canonical SASS of every kernel.
    pub kernel_id: [u8; 32],
    pub numerics_epoch: u32,
    /// The cuBLASLt the picks came from.
    pub cublaslt_version: u64,
    /// The registry's `affects_numerics` rows this process overrides, sorted by name.
    pub knobs: Vec<(&'static str, KnobValue)>,
}

impl BuildIdentity {
    /// This process's identity.  Logs nothing: `DiskTier::new` owns the one-time
    /// line a `Kind::Path` override needs.
    pub(crate) fn current() -> Self {
        let nonce = process_nonce();
        let knobs = crate::knobs::resolved()
            .into_iter()
            .filter_map(|(name, value)| {
                let row = crate::knobs::find(name)?;
                if !row.affects_numerics {
                    return None;
                }
                let v = if row.kind == crate::knobs::Kind::Path {
                    KnobValue::Private(nonce)
                } else {
                    KnobValue::Text(value)
                };
                Some((name, v))
            })
            .collect();
        Self {
            kernel_id: tenyak_cuda::KERNEL_ID,
            numerics_epoch: NUMERICS_EPOCH,
            cublaslt_version: cublaslt_version(),
            knobs,
        }
    }
}

/// The names in `id.knobs` whose value is a path: the ones whose entries are
/// private to this process.
pub(crate) fn path_knob_names(id: &BuildIdentity) -> Vec<&'static str> {
    id.knobs
        .iter()
        .filter(|(_, v)| matches!(v, KnobValue::Private(_)))
        .map(|(n, _)| *n)
        .collect()
}

/// 16 bytes of process entropy.  Two processes never share one, so a
/// path-valued knob makes an entry private without hashing the path.
fn process_nonce() -> [u8; 16] {
    static NONCE: OnceLock<[u8; 16]> = OnceLock::new();
    *NONCE.get_or_init(|| {
        use std::io::Read;
        if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
            let mut b = [0u8; 16];
            if f.read_exact(&mut b).is_ok() {
                return b;
            }
        }
        use std::hash::{BuildHasher, Hasher};
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let pid = std::process::id() as u64;
        let mut h1 = std::collections::hash_map::RandomState::new().build_hasher();
        h1.write_u64(pid);
        h1.write_u128(nanos);
        let a = h1.finish();
        let mut h2 = std::collections::hash_map::RandomState::new().build_hasher();
        h2.write_u64(a);
        h2.write_u64(pid);
        let b = h2.finish();
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&a.to_le_bytes());
        out[8..].copy_from_slice(&b.to_le_bytes());
        out
    })
}

/// The cuBLASLt the picks come from: `provenance::cublaslt_version()`, the only reader of
/// that symbol in the engine (#93).
fn cublaslt_version() -> u64 {
    crate::provenance::cublaslt_version() as u64
}

/// The one place the model digest and the build identity are combined.
///
/// `trust` is hashed, so a trust-written entry never equals any normal
/// process's digest, the same build's included.  With `trust` the kernel id and
/// the epoch are skipped (they are what the caller has chosen to ignore); the
/// knobs, the cuBLASLt version and the pick binding still count.
pub(crate) fn with_build_identity(model: &[u8; 32], id: &BuildIdentity, trust: bool) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"tenyak-prefix-store-build-identity-v1\0");
    h.update(model);
    h.update_u64(trust as u64);
    if !trust {
        h.update(&id.kernel_id);
        h.update_u64(id.numerics_epoch as u64);
    }
    h.update_u64(id.cublaslt_version);
    h.update_u64(id.knobs.len() as u64);
    for (name, value) in &id.knobs {
        h.update_u64(name.len() as u64);
        h.update(name.as_bytes());
        match value {
            KnobValue::Text(s) => {
                h.update_u64(0);
                h.update_u64(s.len() as u64);
                h.update(s.as_bytes());
            }
            KnobValue::Private(nonce) => {
                h.update_u64(1);
                h.update_u64(nonce.len() as u64);
                h.update(nonce);
            }
        }
    }
    h.finish()
}

// ------------------------------------------------------------------ cuBLASLt pick chain (#99)

/// A hash chain over this process's cuBLASLt picks, in order.
///
/// `links[0] = H("tenyak-lt-picks-v1\0")` and
/// `links[i + 1] = H(links[i] || m n k ws_mb idx as i32 LE)`, so `links[count]`
/// commits to the first `count` picks.  A reader whose chain is shorter than
/// the stored count has no match: its table was deleted, altered or never
/// persisted.
#[derive(Clone, Debug)]
pub(crate) struct LtChain {
    links: Vec<[u8; 32]>,
    frozen: bool,
}

impl LtChain {
    pub(crate) fn new() -> Self {
        let mut h = Sha256::new();
        h.update(b"tenyak-lt-picks-v1\0");
        Self { links: vec![h.finish()], frozen: false }
    }

    /// A chain that never reads the shim: it holds no picks at all (a check
    /// control, `IdentityTweak::NoPicks`).
    pub(crate) fn frozen() -> Self {
        Self { frozen: true, ..Self::new() }
    }

    /// Pull the picks appended since the last refresh.
    pub(crate) fn refresh(&mut self) {
        if self.frozen {
            return;
        }
        let have = self.links.len() - 1;
        let count = tenyak_cuda::lt_pick_count();
        if count <= have {
            return;
        }
        let mut picks = Vec::with_capacity(count - have);
        tenyak_cuda::lt_picks(have, &mut picks);
        for p in picks {
            self.link(p);
        }
    }

    /// Append one pick to the chain.
    fn link(&mut self, p: [i32; 5]) {
        let prev = self.links[self.links.len() - 1];
        let mut h = Sha256::new();
        h.update(&prev);
        for v in p {
            h.update(&v.to_le_bytes());
        }
        self.links.push(h.finish());
    }

    /// A chain over canned picks (tests only: `refresh` reads the shim).
    #[cfg(test)]
    pub(crate) fn from_picks(picks: &[[i32; 5]]) -> Self {
        let mut c = Self::new();
        for p in picks {
            c.link(*p);
        }
        c
    }

    /// `(picks covered, digest of those picks)`.
    pub(crate) fn head(&self) -> (u64, [u8; 32]) {
        (self.links.len() as u64 - 1, self.links[self.links.len() - 1])
    }

    /// Whether this reader's first `count` picks hash to `d`.
    pub(crate) fn matches(&self, count: u64, d: &[u8; 32]) -> bool {
        (count as usize) < self.links.len() && self.links[count as usize] == *d
    }
}

/// The digest of every pick a run could have used, as 64 lowercase hex digits
/// (the end-of-run `lt_table_hash` of #93's provenance).  Equal hashes mean
/// identical ordered picks for every shape either run touched.
pub fn lt_table_hash() -> String {
    let mut c = LtChain::new();
    c.refresh();
    let (_, d) = c.head();
    d.iter().map(|b| format!("{b:02x}")).collect()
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

    // ---- build identity (#99) -------------------------------------------

    // Every synthetic name is assembled from fragments: `registry_complete`
    // scans `crates/` for `TENYAK_[A-Z0-9_]+` tokens, and this file is part of
    // the tree it scans.
    const KNOB_A: &str = concat!("TENYAK_", "A");
    const KNOB_B: &str = concat!("TENYAK_", "B");

    fn identity() -> BuildIdentity {
        BuildIdentity {
            kernel_id: [0x22; 32],
            numerics_epoch: 7,
            cublaslt_version: 130_101,
            knobs: vec![
                (KNOB_A, KnobValue::Text("1".into())),
                (KNOB_B, KnobValue::Private([0x33; 16])),
            ],
        }
    }

    /// The layout, byte for byte: a pinned golden that an independent
    /// `hashlib` computation of the same field order reproduces.
    #[test]
    fn with_build_identity_golden() {
        let model = [0x11u8; 32];
        assert_eq!(
            hex(with_build_identity(&model, &identity(), false)),
            "b04f53a651eed0438cb7b9aefd5f714f8e410ac77f96ed07f715e0b478c785ff"
        );
        assert_eq!(
            hex(with_build_identity(&model, &identity(), true)),
            "e21810b41bde454a5c649c6d047626dafc214f0f3193fc56f23fadf258c2f9c2"
        );
    }

    /// Each part of the identity moves the digest.
    #[test]
    fn with_build_identity_is_sensitive_to_every_part() {
        let model = [0x11u8; 32];
        let base = with_build_identity(&model, &identity(), false);
        let mut id = identity();
        id.kernel_id[31] ^= 1;
        assert_ne!(with_build_identity(&model, &id, false), base, "kernel id");
        let mut id = identity();
        id.numerics_epoch += 1;
        assert_ne!(with_build_identity(&model, &id, false), base, "epoch");
        let mut id = identity();
        id.cublaslt_version += 1;
        assert_ne!(with_build_identity(&model, &id, false), base, "cuBLASLt version");
        let mut id = identity();
        id.knobs[0].1 = KnobValue::Text("2".into());
        assert_ne!(with_build_identity(&model, &id, false), base, "a knob value");
        let mut id = identity();
        id.knobs[0].0 = KNOB_B;
        assert_ne!(with_build_identity(&model, &id, false), base, "a knob name");
        let mut id = identity();
        id.knobs.pop();
        assert_ne!(with_build_identity(&model, &id, false), base, "the knob count");
        let mut id = identity();
        id.knobs.swap(0, 1);
        assert_ne!(with_build_identity(&model, &id, false), base, "the knob order");
        let mut other_model = model;
        other_model[0] ^= 1;
        assert_ne!(with_build_identity(&other_model, &identity(), false), base, "the model");
    }

    /// Trust skips the kernel id and the epoch, and nothing else.
    #[test]
    fn with_build_identity_trust_skips_kernel_and_epoch_only() {
        let model = [0x11u8; 32];
        let base = with_build_identity(&model, &identity(), true);
        let mut id = identity();
        id.kernel_id[0] ^= 0xff;
        id.numerics_epoch += 9;
        assert_eq!(with_build_identity(&model, &id, true), base, "kernel and epoch are ignored");
        let mut id = identity();
        id.cublaslt_version += 1;
        assert_ne!(with_build_identity(&model, &id, true), base, "the version still counts");
        let mut id = identity();
        id.knobs[0].1 = KnobValue::Text("2".into());
        assert_ne!(with_build_identity(&model, &id, true), base, "a knob still counts");
        // and a trust digest is never a normal one, the same build included
        assert_ne!(with_build_identity(&model, &identity(), true), with_build_identity(&model, &identity(), false));
    }

    /// A path-valued knob is hashed as its nonce: two nonces differ, one nonce
    /// repeats, and the path's bytes never enter the digest.
    #[test]
    fn with_build_identity_private_values_are_the_nonce() {
        let model = [0x11u8; 32];
        let with = |nonce: [u8; 16]| {
            let mut id = identity();
            id.knobs[1].1 = KnobValue::Private(nonce);
            with_build_identity(&model, &id, false)
        };
        let a = with([1u8; 16]);
        let b = with([2u8; 16]);
        assert_ne!(a, b, "two processes' nonces");
        assert_eq!(a, with([1u8; 16]), "the same nonce");
        // the nonce is the only thing that varies: a same-length text value of
        // the same bytes is a different digest (the tag differs)
        let mut id = identity();
        id.knobs[1].1 = KnobValue::Text("\u{1}".repeat(16));
        assert_ne!(with_build_identity(&model, &id, false), a, "tag 0 vs tag 1");
    }

    /// `BuildIdentity::current()` is the registry's `affects_numerics` rows
    /// only, and a path row becomes private without hashing the path.
    #[test]
    fn build_identity_current_uses_the_registry() {
        let id = BuildIdentity::current();
        for (name, _) in &id.knobs {
            assert!(crate::knobs::find(name).is_some_and(|k| k.affects_numerics), "{name}");
        }
        assert_eq!(id.kernel_id, tenyak_cuda::KERNEL_ID);
        assert_eq!(id.numerics_epoch, NUMERICS_EPOCH);
        // a knob that is not a numerics knob is never in it
        for (name, _) in crate::knobs::resolved() {
            if !crate::knobs::find(name).is_some_and(|k| k.affects_numerics) {
                assert!(!id.knobs.iter().any(|(n, _)| *n == name), "{name}");
            }
        }
    }

    // ---- the cuBLASLt pick chain (#99) ----------------------------------

    fn chain(picks: &[[i32; 5]]) -> LtChain {
        LtChain::from_picks(picks)
    }

    #[test]
    fn lt_chain_prefix_property() {
        let picks = [[8, 16, 32, 64, 3], [8, 16, 64, 64, 1], [16, 32, 128, 32, 7]];
        let full = chain(&picks);
        let (n, head) = full.head();
        assert_eq!(n, 3);
        assert!(full.matches(3, &head));
        // a reader holding a prefix of the picks agrees with the writer
        for k in 0..=3 {
            let (_, d) = chain(&picks[..k]).head();
            assert!(full.matches(k as u64, &d), "prefix of {k}");
            assert_eq!(chain(&picks[..k]).head(), (k as u64, d));
        }
        // the empty chain: count 0 is the seed, nothing above it
        let empty = chain(&[]);
        assert_eq!(empty.head().0, 0);
        assert!(empty.matches(0, &empty.head().1));
        assert!(!empty.matches(1, &head));
    }

    #[test]
    fn lt_chain_diverged_shorter_and_zero() {
        let picks = [[8, 16, 32, 64, 3], [8, 16, 64, 64, 1]];
        let writer = chain(&picks);
        let (n, head) = writer.head();
        // a diverged pick: same shapes, one different index
        let mut diverged = picks;
        diverged[1][4] = 2;
        let (_, d) = chain(&diverged).head();
        assert!(!writer.matches(n, &d), "a diverged pick must not match");
        // a reader with fewer picks than the count: no match, never a false hit
        let shorter = chain(&picks[..1]);
        assert!(!shorter.matches(n, &head));
        // count 0 against a reader that has picks: only its own seed matches
        assert!(writer.matches(0, &chain(&[]).head().1));
        assert!(!writer.matches(0, &head));
        // a frozen chain never reads the shim
        let mut frozen = LtChain::frozen();
        frozen.refresh();
        assert_eq!(frozen.head().0, 0);
    }
}
