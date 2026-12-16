//! Pins `Engine::prefix_fingerprint()` for the tiny checkpoints, byte for byte.
//!
//! The digest decides whether a KV entry on NVMe may be reused, so a diff here
//! invalidates every prefix-store entry users already have: only a deliberate
//! identity change (a new hashed checkpoint, KV or drafter field) may re-record
//! these, in a PR of its own.  A refactor of the fingerprint must leave them
//! unchanged.
//!
//! The checkpoints' bytes are part of the digest (config files, safetensors
//! headers, first and last 4 KiB of each shard), so regenerating a tiny model
//! (`tools/oracle/*_tiny.py`, `tiny_model.py`) re-records these deliberately.
//!
//! Every case differs from every other in at least one hashed input, so the
//! all-digests-distinct check below is a built-in negative control: an input
//! that stopped being hashed makes two cases collide.
//!
//! Needs the GPU: run through `tools/gpu` (`tools/gate fast` does).  No test
//! here sets an environment variable: integration tests share one process.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use tenyak_engine::{DrafterPlan, Engine, EngineOptions, KvDtype};

/// The two `#[test]`s run on threads of one process and share one GPU.
static GPU: Mutex<()> = Mutex::new(());

struct Case {
    name: &'static str,
    model: &'static str,
    /// The drafter head: builds the MTP head (Qwen4) or DSpark (Inkling) when the checkpoint has one.
    mtp: bool,
    kv: KvDtype,
    /// Pooled KV budget in bytes (`None`: the dense per-slot rows).
    pool: Option<usize>,
    want: &'static str,
}

fn model_dir(model: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/oracle").join(model)
}

fn run(cases: &[Case]) {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let mut bad = Vec::new();
    let mut seen: HashMap<String, &str> = HashMap::new();
    for c in cases {
        let dir = model_dir(c.model);
        // a missing fixture fails: a skipped golden pins nothing
        assert!(dir.join("config.json").exists(), "missing fixture {}", dir.display());
        let opts = EngineOptions::new(&dir, 32, 2, 256, 16)
            .kv_pool(c.pool)
            .kv_dtype(c.kv)
            .drafter(DrafterPlan { head: c.mtp, ..DrafterPlan::head() });
        let eng = opts.resolve().and_then(|s| Engine::build(&s))
            .unwrap_or_else(|e| panic!("{}: {e}", c.name));
        let got: String = eng.prefix_fingerprint().iter().map(|b| format!("{b:02x}")).collect();
        drop(eng);
        if let Some(prev) = seen.insert(got.clone(), c.name) {
            bad.push(format!("{} == {prev}: an input is not hashed", c.name));
        }
        if got != c.want {
            bad.push(format!("{}: got {got} want {}", c.name, c.want));
        }
    }
    assert!(bad.is_empty(), "prefix fingerprint goldens:\n  {}", bad.join("\n  "));
}

#[test]
fn qwen4_goldens() {
    run(&[
        Case { name: "stacked, bf16", model: "tiny-model-stacked", mtp: false, kv: KvDtype::Bf16, pool: None, want: "599f71362985b8f24a69d04b3b0c30807d6e5c866cff4de6952156211b9a216d" },
        Case { name: "MTP head, bf16", model: "tiny-model-mtp", mtp: true, kv: KvDtype::Bf16, pool: None, want: "e61ea36412da0b9b8e7a9ee6ede4d59192775898f9bb8e30bdb369881c0bd759" },
        Case { name: "MTP ckpt, head off", model: "tiny-model-mtp", mtp: false, kv: KvDtype::Bf16, pool: None, want: "a3ac218203e163dde39698e3baa4b192ff858b60590661042d6da51e3490c445" },
        Case { name: "MTP head, fp8, pooled", model: "tiny-model-mtp", mtp: true, kv: KvDtype::Fp8, pool: Some(64 << 20), want: "b70b945b38c973974621627d58f24e894a96db9e7424c88e5b090a5150f8febd" },
        Case { name: "MTP head, nvfp4, pooled", model: "tiny-model-mtp", mtp: true, kv: KvDtype::Nvfp4, pool: Some(64 << 20), want: "af39e6e62d074900f8260af52740828ddb9d95afb3e34099d8dbb640fd02306b" },
    ]);
}

#[test]
fn inkling2_goldens() {
    run(&[
        Case { name: "no DSpark, bf16", model: "tiny-inkling2", mtp: false, kv: KvDtype::Bf16, pool: None, want: "e6d3682611ad31e88b99c82409a4ebe9d0690b6e09f2ea554dfcb061d3d59813" },
        Case { name: "DSpark, bf16", model: "tiny-inkling2", mtp: true, kv: KvDtype::Bf16, pool: None, want: "6ef4111b08a9b0f1e1f2eaa794c087caa273be85609b4b35a155f79ba4fc1362" },
        Case { name: "DSpark, fp8", model: "tiny-inkling2", mtp: true, kv: KvDtype::Fp8, pool: None, want: "e58ef3472bf25cd76a258ef43b93308ee75576e70ed42dc5b41d1c75685479d8" },
    ]);
}
