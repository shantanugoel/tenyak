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

#[derive(Clone, Copy)]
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
        Case { name: "stacked, bf16", model: "tiny-model-stacked", mtp: false, kv: KvDtype::Bf16, pool: None, want: "36fc60bac42e0928c59be836e6838a3a3cda4283ce30778326e36239b76e944f" },
        Case { name: "MTP head, bf16", model: "tiny-model-mtp", mtp: true, kv: KvDtype::Bf16, pool: None, want: "c7974b0afdac26775e10f7f3776b6e7eea7c818b561c1b14ad0a252ad9a43fa5" },
        Case { name: "MTP ckpt, head off", model: "tiny-model-mtp", mtp: false, kv: KvDtype::Bf16, pool: None, want: "9719bc13dd9aace4101463dda26559b52c2c32763f112ba1759addee299a7376" },
        Case { name: "MTP head, fp8, pooled", model: "tiny-model-mtp", mtp: true, kv: KvDtype::Fp8, pool: Some(64 << 20), want: "617a09eda75eede35568aca26303a7c4bb28024ea6b6da67c3d30fbe1ce96b52" },
        Case { name: "MTP head, nvfp4, pooled", model: "tiny-model-mtp", mtp: true, kv: KvDtype::Nvfp4, pool: Some(64 << 20), want: "65b9debce84aec63c4de7787661d5df03d0b8c9480f3830bfed14b3585e3aa8a" },
    ]);
}

#[test]
fn inkling2_goldens() {
    let cases = [
        Case { name: "no DSpark, bf16", model: "tiny-inkling2", mtp: false, kv: KvDtype::Bf16, pool: None, want: "edd2552bba07a169b8fac9dc5afbf3d153565bc55b6ec8313a441884bf1c006d" },
        Case { name: "DSpark, bf16", model: "tiny-inkling2", mtp: true, kv: KvDtype::Bf16, pool: None, want: "c47259489749b301e25bdf85ccb215c5e6fbc99b1f7a4518f9b9ed953b585ed6" },
        Case { name: "DSpark, fp8", model: "tiny-inkling2", mtp: true, kv: KvDtype::Fp8, pool: None, want: "61ef1a268c6dc3834bad89e3865b5f2ff7890b7bcd714208c342cfb409436215" },
        Case { name: "no DSpark, fp8, pooled", model: "tiny-inkling2", mtp: false, kv: KvDtype::Fp8, pool: Some(64 << 20), want: "79b86c13104b9bb2b8fc6bcc88e9622bd18b69c46b04fdefc3980c83f5f2fde8" },
    ];
    run(&cases);
    // Pooled rows are not hashed: dense and pooled engines share KV bytes and disk entries.
    let dense = &cases[1];
    run(&[Case { name: "DSpark, bf16, pooled", pool: Some(64 << 20), ..*dense }]);
}
