//! What to build: [`EngineOptions`] is what a caller asks for, [`EngineSpec`] is that request after
//! one config read and every process-wide input, and [`crate::Engine::build`] takes a spec.
//!
//! `tenyak-serve`, `memplan`, the benches and the checks all build through this module, so a bench
//! measures the engine the server runs.  The one memory plan is asked for through
//! [`EngineSpec::plan_request`].

use std::path::PathBuf;

use serde_json::{json, Value};
use tenyak_cuda::kernels::KvDtype;
use tenyak_model::{DrafterKind, ModelArch, ModelConfig};

use knobs::Ns;

use crate::memplan::meta::PlanRequest;
use crate::scheduler::{SPEC_MAX_K, SPEC_MAX_ROWS};

/// The startup attachments planned before anything is allocated (issue #113 C5).
#[derive(Clone, Debug, Default)]
pub struct PlannedStartup {
    pub vision_max_patches: Option<usize>,
    pub prefix: Option<crate::prefix::PrefixConfig>,
}

/// Which drafter weights exist and which drafter is planned.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrafterPlan {
    /// Build the checkpoint's own drafter (Qwen4's MTP head, Inkling-2's DSpark).
    pub head: bool,
    /// Plan for the DFlash2 checkpoint here; it is attached later
    /// ([`crate::Engine::enable_planned_dflash`]).
    pub dflash: Option<PathBuf>,
    /// Why, for dumps.  Never written to provenance (it can quote a path).
    pub why: String,
}

impl DrafterPlan {
    /// The checkpoint's own drafter and no DFlash2.
    pub fn head() -> Self {
        Self { head: true, dflash: None, why: "default".into() }
    }

    /// No drafter weights at all.
    pub fn off() -> Self {
        Self { head: false, dflash: None, why: "off".into() }
    }

    /// DFlash2 from `dir`, without the MTP head.
    pub fn dflash2(dir: impl Into<PathBuf>) -> Self {
        Self { head: false, dflash: Some(dir.into()), why: "dflash2".into() }
    }

    /// DFlash2 from `dir` with the MTP head kept beside it (checks that switch mid-run).
    pub fn dflash2_with_head(dir: impl Into<PathBuf>) -> Self {
        Self { head: true, dflash: Some(dir.into()), why: "dflash2 with the MTP head".into() }
    }

    /// What the memory plan counts as the active drafter.
    pub fn kind(&self) -> crate::drafter::Kind {
        match &self.dflash {
            Some(d) => crate::drafter::Kind::Dflash2(d.clone()),
            None if self.head => crate::drafter::Kind::Mtp,
            None => crate::drafter::Kind::Off,
        }
    }

    /// Whether any speculative drafter is configured.
    pub fn any(&self) -> bool {
        self.head || self.dflash.is_some()
    }
}

impl DrafterPlan {
    /// The `drafter:` start-up line ([`crate::drafter::Resolved::describe`]).
    pub fn describe(&self, active: &str, block: Option<usize>) -> String {
        let kind = self.kind();
        crate::drafter::Resolved { kind, include_mtp: self.head, why: self.why.clone() }.describe(active, block)
    }
}

impl From<crate::drafter::Resolved> for DrafterPlan {
    fn from(r: crate::drafter::Resolved) -> Self {
        let dflash = match &r.kind {
            crate::drafter::Kind::Dflash2(d) => Some(d.clone()),
            _ => None,
        };
        Self { head: r.include_mtp, dflash, why: r.why }
    }
}

/// What a caller asks for.  Builder-style; no environment is read here.
#[derive(Clone, Debug)]
pub struct EngineOptions {
    pub model_dir: PathBuf,
    /// Rows one forward may feed (the row budget).
    pub max_tokens: usize,
    pub slots: usize,
    pub max_len: usize,
    pub logits_rows: usize,
    pub kv_dtype: Option<KvDtype>,
    /// Bytes of one pooled KV budget; `None`: `slots x max_len` allocated up front.
    pub kv_pool: Option<usize>,
    pub drafter: DrafterPlan,
    /// Draft length; `None`: the drafter's default (MTP 2; DFlash2 and DSpark their block).
    pub spec_k: Option<usize>,
    pub startup: PlannedStartup,
}

impl EngineOptions {
    /// Dense KV in the checkpoint’s default format, the checkpoint's own drafter, the default draft length and no attachments.
    pub fn new(model_dir: impl Into<PathBuf>, max_tokens: usize, slots: usize, max_len: usize, logits_rows: usize) -> Self {
        Self {
            model_dir: model_dir.into(),
            max_tokens,
            slots,
            max_len,
            logits_rows,
            kv_dtype: None,
            kv_pool: None,
            drafter: DrafterPlan::head(),
            spec_k: None,
            startup: PlannedStartup::default(),
        }
    }

    /// The server's sizing: enough logits rows for every slot and for a speculative verify.
    pub fn serving(model_dir: impl Into<PathBuf>, slots: usize, max_len: usize, row_budget: usize) -> Self {
        let logits_rows = slots.max(SPEC_MAX_K + 1).max(SPEC_MAX_ROWS);
        Self::new(model_dir, row_budget, slots, max_len, logits_rows)
    }

    pub fn kv_dtype(mut self, dtype: KvDtype) -> Self {
        self.kv_dtype = Some(dtype);
        self
    }

    pub fn kv_dtype_override(mut self, dtype: Option<KvDtype>) -> Self {
        self.kv_dtype = dtype;
        self
    }

    pub fn kv_pool(mut self, bytes: Option<usize>) -> Self {
        self.kv_pool = bytes;
        self
    }

    pub fn drafter(mut self, drafter: DrafterPlan) -> Self {
        self.drafter = drafter;
        self
    }

    pub fn spec_k(mut self, k: Option<usize>) -> Self {
        self.spec_k = k;
        self
    }

    pub fn startup(mut self, startup: PlannedStartup) -> Self {
        self.startup = startup;
        self
    }

    /// The only pre-load read of the config and of process-wide inputs.  Everything that can be
    /// refused without opening a weight is refused here.
    pub fn resolve(self) -> Result<EngineSpec, String> {
        // the start-up environment, once per process; a bad namespace exits here
        crate::knobs::scan();
        let model = ModelConfig::from_dir(&self.model_dir)?;
        let caps = model.caps();
        let kv_dtype = self.kv_dtype.unwrap_or(caps.default_kv_dtype);
        if !caps.supports_kv(kv_dtype) {
            return Err(caps.kv_refusal(kv_dtype));
        }
        if caps.uses_moed_threshold {
            crate::arch::inkling2::runner::inkling2_moed_max_t_ok()?;
        }
        if self.drafter.dflash.is_some() && !caps.supports_drafter(DrafterKind::Dflash2) {
            return Err("DFlash2 drafter is only supported for Qwen4Moe".into());
        }
        if let Some(k) = self.spec_k.filter(|&k| k > SPEC_MAX_K) {
            return Err(format!("spec_k {k}: at most {SPEC_MAX_K}"));
        }
        let check = CheckValues {
            graph_max_t: knobs::ns::value(Ns::Check, "graph-max-t").and_then(|v| v.parse().ok()).unwrap_or(64),
            moed_max_t: crate::memplan::meta::moed_max_t_from_env(),
            qsa_select: knobs::ns::value(Ns::Check, "qsa-select").map(str::to_string),
            qsa_score_ws_mib: knobs::ns::value(Ns::Check, "qsa-score-ws-mib").map(str::to_string),
        };
        let number = |name: &str, default: usize| -> usize {
            std::env::var(name).ok().and_then(|v| v.parse().ok()).unwrap_or(default)
        };
        let warm = WarmKnobs {
            mode: match number("TENYAK_WARM", 1) {
                0 => 0,
                1 => 1,
                _ => 2,
            },
            threads: WARM_THREADS,
            window: WARM_WINDOW,
        };
        Ok(EngineSpec {
            opts: self,
            kv_dtype,
            model,
            check,
            warm,
            dflash_fp8: crate::memplan::meta::dflash_fp8_from_env(),
            mrope_pool: crate::memplan::meta::mrope_pool_from_env(),
        })
    }
}

/// The draft length an engine speculates with when nothing else says so: `spec_k`, else 2
/// (tuned for the Qwen4 MTP head), at most [`SPEC_MAX_K`].
pub fn effective_spec_k(spec_k: Option<usize>) -> usize {
    spec_k.unwrap_or(2).min(SPEC_MAX_K)
}

/// The `TENYAK_CHECK` reference selectors the process resolved.  A record: three of the four are
/// process-wide, so there is nothing to set here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckValues {
    /// Largest row count replayed as a CUDA graph; seeds [`crate::Engine::set_graph_max_t`].
    pub graph_max_t: usize,
    pub moed_max_t: usize,
    /// `None`: `auto`.
    pub qsa_select: Option<String>,
    /// `None`: the kernels' default.
    pub qsa_score_ws_mib: Option<String>,
}

/// Threads of the warmer and of staged promotion (7b9fb5b).
pub const WARM_THREADS: usize = 16;

/// The warmer's read-ahead window, in shards.  Staged promotion has none, so nothing reads it;
/// the spec and its JSON still carry it (7b9fb5b).
pub const WARM_WINDOW: usize = 24;

/// What the background warm-up does (`TENYAK_WARM`), and its sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WarmKnobs {
    /// 0: no warm-up, 1: warmer with prefetch, 2: prefaulter.
    pub mode: u8,
    pub threads: usize,
    pub window: usize,
}

/// [`EngineOptions`] after [`EngineOptions::resolve`].  Read-only.
#[derive(Clone, Debug)]
pub struct EngineSpec {
    opts: EngineOptions,
    kv_dtype: KvDtype,
    model: ModelConfig,
    check: CheckValues,
    warm: WarmKnobs,
    dflash_fp8: bool,
    mrope_pool: Option<usize>,
}

impl EngineSpec {
    pub fn kv_dtype(&self) -> KvDtype {
        self.kv_dtype
    }

    pub fn opts(&self) -> &EngineOptions {
        &self.opts
    }

    pub fn model(&self) -> &ModelConfig {
        &self.model
    }

    pub fn arch(&self) -> ModelArch {
        self.model.common.arch
    }

    pub fn check(&self) -> &CheckValues {
        &self.check
    }

    pub fn warm(&self) -> WarmKnobs {
        self.warm
    }

    /// The one request the memory plan is built from: the engine passes the driver's VMM
    /// granularity, `memplan` the assumed one.
    pub fn plan_request(&self, granularity: u64, source: crate::memplan::GranularitySource) -> PlanRequest {
        let o = &self.opts;
        PlanRequest {
            slots: o.slots,
            max_len: o.max_len,
            max_tokens: o.max_tokens,
            logits_rows: o.logits_rows,
            kv_dtype: self.kv_dtype,
            kv_pool: o.kv_pool.map(|v| v as u64),
            granularity,
            granularity_source: source,
            drafter: Some(o.drafter.kind()),
            dflash_dir: o.drafter.dflash.clone(),
            include_mtp: o.drafter.head,
            warm_mode: self.warm.mode,
            warm_threads: self.warm.threads,
            vision_patches: o.startup.vision_max_patches,
            prefix: o.startup.prefix.as_ref().map(|p| crate::memplan::PrefixInfo {
                checkpoints: p.checkpoints,
                store_ram_requested: p.store_bytes as u64,
                disk_dir: p.store_dir.is_some(),
                disk_budget: p.store_disk_bytes,
            }),
            dflash_fp8: self.dflash_fp8,
            mrope_pool: self.mrope_pool,
            moed_max_t: self.check.moed_max_t,
            ..Default::default()
        }
    }

    /// Everything, paths as given: `--print-options` only.  Its shape may change.
    pub fn to_json(&self) -> Value {
        let o = &self.opts;
        let prefix = o.startup.prefix.as_ref().map(|p| {
            let mut v = self.prefix_json(p);
            v["store_dir"] = json!(p.store_dir.as_ref().map(|d| d.display().to_string()));
            v
        });
        json!({
            "opts": {
                "model_dir": o.model_dir.display().to_string(),
                "max_tokens": o.max_tokens,
                "slots": o.slots,
                "max_len": o.max_len,
                "logits_rows": o.logits_rows,
                "kv_dtype": self.kv_dtype.name(),
                "kv_pool": o.kv_pool,
                "drafter": {
                    "head": o.drafter.head,
                    "dflash": o.drafter.dflash.as_ref().map(|d| d.display().to_string()),
                    "why": o.drafter.why,
                },
                "spec_k": o.spec_k,
                "startup": { "vision_patches": o.startup.vision_max_patches, "prefix": prefix },
            },
            "arch": format!("{:?}", self.arch()),
            "check": self.check_json(),
            "warm": self.warm_json(),
            "dflash_fp8": self.dflash_fp8,
            "mrope_pool": self.mrope_pool,
        })
    }

    /// The same without any path: benchmark provenance never carries one.
    pub fn to_provenance_json(&self) -> Value {
        let o = &self.opts;
        json!({
            "arch": format!("{:?}", self.arch()),
            "max_tokens": o.max_tokens,
            "slots": o.slots,
            "max_len": o.max_len,
            "logits_rows": o.logits_rows,
            "kv_dtype": self.kv_dtype.name(),
            "kv_pool": o.kv_pool,
            "drafter": { "head": o.drafter.head, "dflash2": o.drafter.dflash.is_some() },
            "spec_k": o.spec_k,
            "check": self.check_json(),
            "warm": self.warm_json(),
            "dflash_fp8": self.dflash_fp8,
            "mrope_pool": self.mrope_pool,
            "vision_patches": o.startup.vision_max_patches,
            "prefix": o.startup.prefix.as_ref().map(|p| self.prefix_json(p)),
        })
    }

    fn prefix_json(&self, p: &crate::prefix::PrefixConfig) -> Value {
        json!({
            "checkpoints": p.checkpoints,
            "store_ram": p.store_bytes,
            "disk": p.store_dir.is_some(),
            "disk_budget": p.store_disk_bytes,
        })
    }

    fn check_json(&self) -> Value {
        json!({
            "graph_max_t": self.check.graph_max_t,
            "moed_max_t": self.check.moed_max_t,
            "qsa_select": self.check.qsa_select,
            "qsa_score_ws_mib": self.check.qsa_score_ws_mib,
        })
    }

    fn warm_json(&self) -> Value {
        json!({ "mode": self.warm.mode, "threads": self.warm.threads, "window": self.warm.window })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::drafter::Kind;
    use crate::memplan::GranularitySource;

    fn oracle(name: &str) -> PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/oracle").join(name)
    }

    #[test]
    fn serving_logits_rows_cover_the_slots_and_a_verify() {
        assert_eq!(EngineOptions::serving("m", 1, 1024, 512).logits_rows, SPEC_MAX_ROWS);
        assert_eq!(EngineOptions::serving("m", 40, 1024, 512).logits_rows, 40);
        let o = EngineOptions::serving("m", 4, 1024, 512);
        assert_eq!((o.max_tokens, o.slots, o.max_len), (512, 4, 1024));
    }

    /// The request the memory plan sees for the three drafter shapes of the gate, speculation off
    /// and a server's DFlash2.
    #[test]
    fn plan_request_is_the_options() {
        let prefix = crate::prefix::PrefixConfig {
            checkpoints: 3,
            store_bytes: 5,
            store_dir: Some("s".into()),
            store_disk_bytes: 7,
            ..Default::default()
        };
        let shapes: [(DrafterPlan, Kind, bool); 5] = [
            (DrafterPlan::head(), Kind::Mtp, true),
            (DrafterPlan::off(), Kind::Off, false),
            (DrafterPlan::dflash2("d"), Kind::Dflash2("d".into()), false),
            (DrafterPlan::dflash2_with_head("d"), Kind::Dflash2("d".into()), true),
            (DrafterPlan::from(crate::drafter::Resolved { kind: Kind::Dflash2("d".into()), include_mtp: false, why: "w".into() }), Kind::Dflash2("d".into()), false),
        ];
        for (plan, kind, include_mtp) in shapes {
            let dflash = plan.dflash.clone();
            let spec = EngineOptions::new(oracle("tiny-model-mtp"), 64, 2, 512, 16)
                .kv_dtype(KvDtype::Fp8)
                .kv_pool(Some(4096))
                .drafter(plan)
                .startup(PlannedStartup { vision_max_patches: Some(9), prefix: Some(prefix.clone()) })
                .resolve()
                .unwrap();
            let r = spec.plan_request(2 << 20, GranularitySource::Assumed);
            assert_eq!((r.slots, r.max_len, r.max_tokens, r.logits_rows), (2, 512, 64, 16));
            assert_eq!((r.kv_dtype, r.kv_pool), (KvDtype::Fp8, Some(4096)));
            assert_eq!((r.granularity, r.granularity_source), (2 << 20, GranularitySource::Assumed));
            assert_eq!((r.drafter.clone(), r.dflash_dir.clone(), r.include_mtp), (Some(kind), dflash, include_mtp));
            assert_eq!((r.warm_mode, r.warm_threads, r.vision_patches), (1, 16, Some(9)));
            let p = r.prefix.unwrap();
            assert_eq!((p.checkpoints, p.store_ram_requested, p.disk_dir, p.disk_budget), (3, 5, true, 7));
            assert_eq!((r.dflash_fp8, r.mrope_pool, r.moed_max_t), (false, None, 16));
        }
    }

    #[test]
    fn refusals_before_any_weight() {
        let ink = oracle("tiny-inkling2");
        let base = || EngineOptions::new(&ink, 64, 2, 512, 16);
        let e = base().kv_dtype(KvDtype::Nvfp4).resolve().unwrap_err();
        assert_eq!(e, "Inkling2 supports bf16 and fp8 KV caches (got nvfp4)");
        let e = base().drafter(DrafterPlan::dflash2("d")).resolve().unwrap_err();
        assert_eq!(e, "DFlash2 drafter is only supported for Qwen4Moe");
        base().kv_dtype(KvDtype::Fp8).resolve().unwrap();
        let e = EngineOptions::new(oracle("tiny-model-mtp"), 64, 2, 512, 16).spec_k(Some(SPEC_MAX_K + 1)).resolve().unwrap_err();
        assert!(e.contains("at most"), "{e}");
    }

    #[test]
    fn dumps_carry_paths_only_for_print_options() {
        let opts = EngineOptions::new(oracle("tiny-model-mtp"), 64, 2, 512, 16)
            .drafter(DrafterPlan::dflash2_with_head("/home/user/dflash2"))
            .spec_k(Some(3))
            .startup(PlannedStartup {
                vision_max_patches: None,
                prefix: Some(crate::prefix::PrefixConfig { store_dir: Some("/home/user/store".into()), ..Default::default() }),
            });
        let spec = opts.clone().resolve().unwrap();
        let full = spec.to_json();
        assert_eq!(full, opts.resolve().unwrap().to_json(), "the dump is stable");
        assert_eq!(full["opts"]["drafter"]["dflash"], "/home/user/dflash2");
        assert_eq!(full["opts"]["startup"]["prefix"]["store_dir"], "/home/user/store");
        let text = spec.to_provenance_json().to_string();
        assert!(!text.contains("/home/") && !text.contains('/'), "{text}");
        assert_eq!(spec.to_provenance_json()["drafter"], json!({"head": true, "dflash2": true}));
        assert_eq!(spec.to_provenance_json()["spec_k"], 3);
    }
}
