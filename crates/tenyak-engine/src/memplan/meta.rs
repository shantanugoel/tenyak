//! Adapters that read the environment, files, procfs and the store's metadata
//! and produce pure [`PlanInputs`]/[`MemorySnapshot`].  The plan itself never
//! reads any of these.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use tenyak_model::{ArchConfig, ModelConfig, ModelStore, VisionArchConfig};

use crate::coded::{coded_mode, CodedState, CodedMode};
use crate::drafter::Kind;
use crate::memguard;
use crate::memplan::model::{
    CodedInfo, DflashInfo, DrafterInfo, DsparkDerivedInfo, GranularitySource, InklingInfo, PlanArch, PlanInputs,
    PrefixInfo, QwenInfo, WeightInfo,
};
use crate::weights::Qwen4Weights;
use crate::KvDtype;

/// Inputs the caller has already resolved (flags, drafter, vision, prefix).
#[derive(Clone, Debug)]
pub struct PlanRequest {
    pub slots: usize,
    pub max_len: usize,
    pub max_tokens: usize,
    pub logits_rows: usize,
    pub kv_dtype: KvDtype,
    pub kv_pool: Option<u64>,
    pub granularity: u64,
    pub granularity_source: GranularitySource,
    /// The drafter choice (`drafter::resolve` plus `include_mtp` resolved).
    pub drafter: Option<Kind>,
    pub dflash_dir: Option<PathBuf>,
    pub include_mtp: bool,
    pub warm_mode: u8,
    pub warm_threads: usize,
    pub vision_patches: Option<usize>,
    pub prefix: Option<PrefixInfo>,
    pub dflash_fp8: bool,
    pub mrope_pool: Option<usize>,
    pub moed_max_t: usize,
    /// Extra assumptions printed with the report (e.g. cold CLI, no holder).
    pub assumptions: Vec<String>,
    /// Override the store's resident bytes (synthetic tests); None reads the
    /// store's counters.
    pub resident_override: Option<u64>,
    /// Override `partial` weights (missing weights in config-only planning).
    pub weights_partial: Option<String>,
}

impl Default for PlanRequest {
    fn default() -> Self {
        Self {
            slots: 4,
            max_len: 131072,
            max_tokens: 16384,
            logits_rows: 16,
            kv_dtype: KvDtype::Bf16,
            kv_pool: None,
            granularity: 1,
            granularity_source: GranularitySource::Dense,
            drafter: None,
            dflash_dir: None,
            include_mtp: true,
            warm_mode: 1,
            warm_threads: crate::options::WARM_THREADS,
            vision_patches: None,
            prefix: None,
            dflash_fp8: false,
            mrope_pool: None,
            moed_max_t: 16,
            assumptions: Vec::new(),
            resident_override: None,
            weights_partial: None,
        }
    }
}

pub fn dflash_fp8_from_env() -> bool {
    std::env::var("TENYAK_DFLASH_FP8").map(|v| v == "1").unwrap_or(false)
}

pub fn mrope_pool_from_env() -> Option<usize> {
    knobs::ns::value(knobs::Ns::Check, "mrope-pool").and_then(|v| v.parse().ok())
}

pub fn moed_max_t_from_env() -> usize {
    crate::arch::inkling2::runner::moed_max_t()
}

/// The machine snapshot, read from `/proc/meminfo` at the adapter boundary.
pub fn collect_snapshot(skip: bool, holder: bool, granularity_from_driver: bool) -> crate::memplan::model::MemorySnapshot {
    crate::memplan::model::MemorySnapshot {
        total: memguard::mem_total(),
        available: memguard::mem_available(),
        skip: skip || memguard::skip_requested(),
        holder,
        granularity_from_driver,
    }
}

/// Build the pure inputs from a resolved request and the store's metadata.
/// Never promotes, imports a holder, queries VMM, starts a thread or reads
/// weight payloads.
pub fn collect_inputs(
    model_cfg: &ModelConfig,
    store: &Arc<ModelStore>,
    req: &PlanRequest,
) -> Result<PlanInputs, String> {
    let (arch, qwen, inkling, nemo, nemo_vision) = match &model_cfg.arch {
        ArchConfig::Qwen4Moe(tc) => {
            let cfg = (**tc).clone();
            // Match `Qwen4Weights::resolve`: the runtime builds the MTP head whenever
            // the checkpoint carries `mtp.fc_embedding.weight`, even when a tiny
            // test config has no `mtp_num_hidden_layers` count.
            let has_mtp = store.index.contains_key("mtp.fc_embedding.weight");
            let mut gdn_layers = Vec::new();
            for l in 0..cfg.num_hidden_layers {
                if !cfg.is_full_attention(l) {
                    gdn_layers.push(l);
                }
            }
            let vision = match &model_cfg.vision {
                Some(VisionArchConfig::Qwen4(v)) => Some(v.clone()),
                Some(_) => return Err("Qwen4 plan received a non-Qwen4 vision_config".into()),
                None => None,
            };
            let ngram_row_bytes = store.ngram.as_ref().map(|t| t.row_bytes).unwrap_or(0);
            let q = QwenInfo {
                cfg,
                vision,
                gdn_layers,
                ngram_row_bytes,
                mrope_pool: req.mrope_pool,
                has_mtp,
            };
            (PlanArch::Qwen4Moe, Some(q), None, None, None)
        }
        ArchConfig::Inkling2Loop(tc) => {
            let cfg = (**tc).clone();
            let has_fuse = store.index.contains_key("mtp.fuse_weight");
            let vision = match &model_cfg.vision {
                Some(VisionArchConfig::Inkling2(v)) => Some(v.clone()),
                Some(_) => return Err("Inkling plan received a non-Inkling vision_config".into()),
                None => None,
            };
            let derived_layers = crate::arch::inkling2::runner::derived_weight_rows(store, &cfg)?;
            let mtp = model_cfg.mtp.clone();
            let dspark_derived = match (&mtp, req.include_mtp && has_fuse) {
                (Some(m), true) => Some(DsparkDerivedInfo {
                    rows: crate::arch::inkling2::dspark::dspark_derived_rows(store, &cfg, m)?,
                }),
                _ => None,
            };
            let i = InklingInfo {
                cfg,
                mtp,
                has_fuse,
                vision,
                moed_max_t: req.moed_max_t,
                derived_layers,
                dspark_derived,
            };
            (PlanArch::Inkling2Loop, None, Some(i), None, None)
        }
        ArchConfig::NemoChonk(tc) => {
            let vision = match &model_cfg.vision {
                Some(VisionArchConfig::Nemo(v)) => Some(v.clone()),
                Some(_) => return Err("NemoChonk plan received a non-NemoChonk vision_config".into()),
                None => None,
            };
            (PlanArch::NemoChonk, None, None, Some((**tc).clone()), vision)
        }
    };

    // Drafter resolution for the plan.  A DFlash2 checkpoint's header is read
    // (no payload); a missing weight file leaves no drafter footprint.
    let drafter = match arch {
        PlanArch::NemoChonk => {
            if req.include_mtp && nemo.as_ref().is_some_and(|n| n.mtp_layers > 0) {
                DrafterInfo::CheckpointOwn
            } else {
                DrafterInfo::Off
            }
        }
        PlanArch::Qwen4Moe => {
            let wants_dflash = matches!(req.drafter, Some(Kind::Dflash2(_))) || req.dflash_dir.is_some();
            if wants_dflash {
                let dir = match (&req.dflash_dir, &req.drafter) {
                    (Some(d), _) => d.as_path(),
                    (None, Some(Kind::Dflash2(d))) => d.as_path(),
                    _ => return Err("dflash2 requested without a directory".into()),
                };
                match crate::arch::qwen4::dflash::dflash_meta(dir)? {
                    Some((file_len, packed_len)) => DrafterInfo::Dflash2(DflashInfo {
                        file_len,
                        packed_len,
                        fp8: req.dflash_fp8,
                        include_mtp: req.include_mtp,
                    }),
                    None => DrafterInfo::Off,
                }
            } else if req.include_mtp && qwen.as_ref().is_some_and(|q| q.has_mtp) {
                DrafterInfo::CheckpointOwn
            } else {
                DrafterInfo::Off
            }
        }
        PlanArch::Inkling2Loop => {
            let ok = req.include_mtp
                && inkling.as_ref().is_some_and(|i| i.mtp.is_some() && i.has_fuse);
            if ok {
                DrafterInfo::CheckpointOwn
            } else {
                DrafterInfo::Off
            }
        }
        PlanArch::DenseKv => DrafterInfo::Off,
    };

    let warmable = store.warmable_bytes();
    let imported = store.is_imported();
    let resident = req.resident_override.unwrap_or_else(|| {
        if imported {
            warmable
        } else {
            store.resident_bytes().min(warmable)
        }
    });

    // Coded copy projections: metadata only.
    let coded = match arch {
        PlanArch::NemoChonk => {
            let cfg = nemo.as_ref().ok_or("missing NemoChonk config")?;
            let st = crate::arch::nemochonk::runner::plan_coded(store, cfg, coded_mode());
            let dense_rows = st.packer_rows_dense().rows().to_vec();
            let requested = !dense_rows.is_empty();
            CodedInfo { both_rows: dense_rows.clone(), dense_rows, requested }
        }
        PlanArch::Qwen4Moe => {
            let mode = coded_mode();
            let tc = qwen.as_ref().map(|q| &q.cfg).ok_or("missing QwenInfo")?;
            let w = Qwen4Weights::resolve(Arc::clone(store), tc)?;
            let st = CodedState::new(&w, store, tc, mode);
            let dense_rows = st.packer_rows_dense().rows().to_vec();
            let both_rows = st.packer_rows_both().rows().to_vec();
            let requested = mode != CodedMode::Off && !both_rows.is_empty();
            CodedInfo { dense_rows, both_rows, requested }
        }
        PlanArch::Inkling2Loop => {
            let cfg = &inkling.as_ref().ok_or("missing InklingInfo")?.cfg;
            let st = crate::arch::inkling2::runner::plan_coded(store, cfg, coded_mode());
            let dense_rows = st.packer_rows_dense().rows().to_vec();
            CodedInfo { requested: !dense_rows.is_empty(), both_rows: dense_rows.clone(), dense_rows }
        }
        PlanArch::DenseKv => CodedInfo::none(),
    };

    let mut assumptions = req.assumptions.clone();
    if let Some(inv) = store.nemo_inventory() {
        if matches!(&drafter, DrafterInfo::Off) && inv.mtp_bytes > 0 {
            assumptions.push(format!(
                "NemoChonk MTP weights ({} B) are loaded only when the MTP drafter is on",
                inv.mtp_bytes
            ));
        }
    }
    if let Some(p) = &req.weights_partial {
        assumptions.push(p.clone());
    }
    if imported {
        assumptions.push("weights imported from a tenyak-hold holder: no local promotion".into());
    }
    Ok(PlanInputs {
        arch,
        slots: req.slots,
        max_len: req.max_len,
        max_tokens: req.max_tokens,
        logits_rows: req.logits_rows,
        kv_dtype: req.kv_dtype,
        kv_pool: req.kv_pool,
        granularity: req.granularity,
        granularity_source: req.granularity_source,
        drafter,
        warm_mode: req.warm_mode,
        warm_threads: req.warm_threads,
        vision: req.vision_patches.map(|max_patches| crate::memplan::model::VisionInfo { max_patches }),
        prefix: req.prefix.clone(),
        weights: WeightInfo {
            warmable,
            resident,
            imported,
            partial: req.weights_partial.is_some(),
            ngram_bytes: store.ngram_bytes(),
        },
        coded,
        qwen,
        inkling,
        dense: None,
        nemo,
        nemo_vision,
        assumptions,
    })
}

/// Open the store's index with the same policy the runtime uses and build the
/// planner inputs GPU-free.  Returns the store too for callers that need its
/// metadata (the CLI prints weights etc.).
pub fn open_and_collect(
    model_dir: &Path,
    model_cfg: &ModelConfig,
    req: &PlanRequest,
) -> Result<(Arc<ModelStore>, PlanInputs), String> {
    let include_mtp = req.include_mtp;
    let policy = tenyak_model::StorePolicy::from_config(model_cfg, include_mtp);
    let store = Arc::new(ModelStore::open_index_with_policy(
        model_dir,
        policy,
        tenyak_model::StoreOptions { include_mtp },
    )?);
    let inputs = collect_inputs(model_cfg, &store, req)?;
    Ok((store, inputs))
}
