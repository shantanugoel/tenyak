//! The forward pass.
//!
//! One call processes `T` tokens of one sequence (a prefill chunk, or a single
//! decode step) through the whole model and returns the logits for the last
//! `logits_rows` positions. Every buffer is preallocated; a call only uploads
//! the token ids / positions / slot and the PLE n-gram rows.
//!
//! Layer structure, matching `Qwen4MoeTextDecoderLayer.forward`:
//!
//! ```text
//! hidden += PLE(hidden, ids)                      (PLE layers only)
//! mixed, inj = attn_hyper_connection(hidden)
//! block      = DeltaNet(mixed) | QSA(mixed)
//! hidden     = hidden + inj * block
//! mixed, inj = mlp_hyper_connection(hidden)
//! block      = MoE(mixed)
//! hidden     = hidden + inj * block
//! ```
//!
//! and after the last layer `logits = lm_head(hyper_connection_mixer(hidden))`
//! — there is no final norm.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::os::raw::c_void;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

use tenyak_cuda::{
    kernels, ops, Lt, Stream,
    MEMCPY_DEVICE_TO_DEVICE, MEMCPY_HOST_TO_DEVICE,
};
use tenyak_cuda::kernels::KvDtype;
use tenyak_model::{
    CommonTextConfig, ModelArch, ModelConfig, ModelStore, StoreOptions, StorePolicy,
};

use knobs::Ns;

use crate::coded::CodedPhase;
use crate::memplan::MemoryPlan;
use crate::hc::hyper_connection;
use crate::profile::{Profile, Stage};
use crate::runner::{
    GraphKey, GraphStats, Inkling2Runner, MropeSpan, Qwen4Runner, Runtime,
};
pub use crate::runner::{
    DraftVocabPolicy, Group, ImageInput, ModelRunner, SlotReset, EXTRA_LOGITS_ROWS,
};
use crate::state::QsaState;
use crate::vision::{splice_image_embeddings_device, VisionTower};
use crate::weights::{expert_scale_pair, GdnWeights, Qwen4MoeWeights, QsaWeights};
use crate::workspace::Qwen4Workspace;

/// Longest DeltaNet segment that still takes the recurrent kernel.
///
/// The chunked kernel pads to C=64 tokens, so above this the padding is a
/// smaller fraction of the work and the chunked path's parallelism wins.  An MTP
/// verify (k+1 rows of one slot) and a plain decode step are both well under it.
/// It is [`crate::ROW_INVARIANT_MAX_T`]: every verify must take the recurrent
/// kernel (`replay_multi` requires it).
const GDN_RECURRENT_MAX_ROWS: usize = crate::ROW_INVARIANT_MAX_T;

/// Whether any group's segment needs the chunked DeltaNet path. Shared by the
/// graph key and the real branch/snapshot guard so they cannot drift apart.
fn gdn_chunked(groups: &[Group]) -> bool {
    groups.iter().any(|g| g.len > GDN_RECURRENT_MAX_ROWS)
}

/// Largest row count that takes the fused small-T MoE path (`moe_decode`):
/// `TENYAK_MOE_DECODE_MAX_T`, default 16 = [`crate::ROW_INVARIANT_MAX_T`].  0 takes the
/// grouped tensor-core GEMM for every row; 1..15 are refused at start-up, and 0 while
/// speculating (see [`crate::row_window`]).
fn moe_decode_max_t() -> usize {
    // a malformed value never gets here in an engine: `with_kv_mtp_options` refused it
    crate::row_window::Knob::MoeDecodeMaxT.value().unwrap_or(crate::ROW_INVARIANT_MAX_T)
}

/// Rows per DeltaNet chunk (`TENYAK_GDN_CHUNK`, default 32).
fn gdn_chunk_rows() -> i32 {
    static V: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("TENYAK_GDN_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .filter(|&c| c > 0 && c % 4 == 0 && c <= 64)
            .unwrap_or(32)
    })
}

fn moe_zero_force() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| knobs::ns::flag(Ns::Check, "moe-zero"))
}

fn mrope_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TENYAK_MROPE").as_deref() != Ok("0"))
}

fn mrope_trace() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| knobs::ns::flag(Ns::Debug, "mrope-trace"))
}

/// The startup attachments the server plans with (issue #113 C5).
#[derive(Clone, Default)]
pub struct PlannedStartup {
    pub vision_max_patches: Option<usize>,
    pub prefix: Option<crate::prefix::PrefixConfig>,
}

pub struct Engine {
    pub(crate) rt: Runtime,
    pub(crate) runner: ModelRunner,
}

/// The largest call whose PLE layer reads the staged n-gram rows straight from
/// mapped pinned memory instead of copying them to the device first.
const PLE_MAPPED_MAX_T: usize = 8;

impl Engine {
    /// An engine with `slots` sequences of up to `max_len` tokens.  The KV
    /// cache is allocated for all of them up front, unless
    /// `TENYAK_KV_CACHE_GB` asks for a pooled one ([`Engine::with_kv_cache`]);
    /// `TENYAK_KV_DTYPE` sets its format (default bf16).
    pub fn new(
        model_dir: &Path,
        max_tokens: usize,
        slots: usize,
        max_len: usize,
        logits_rows: usize,
    ) -> Result<Self, String> {
        let kv = crate::kvpool::kv_cache_env()?;
        Self::with_kv_cache(model_dir, max_tokens, slots, max_len, logits_rows, kv)
    }

    /// [`Engine::new`] with the KV cache's layout given: `Some(bytes)` pools
    /// the KV rows and pooled indexer keys of every slot (trunk and MTP head)
    /// in one budget of that many bytes, backed on demand (see
    /// [`crate::kvpool`]); `None` allocates `slots x max_len` up front.  With
    /// a pool, `max_len` is rounded up to whole 2 MiB pages of rows.  The
    /// KV format comes from `TENYAK_KV_DTYPE` (default bf16).
    pub fn with_kv_cache(
        model_dir: &Path,
        max_tokens: usize,
        slots: usize,
        max_len: usize,
        logits_rows: usize,
        kv_cache: Option<usize>,
    ) -> Result<Self, String> {
        let kv_dtype = KvDtype::from_env()?;
        Self::with_kv_options(model_dir, max_tokens, slots, max_len, logits_rows, kv_cache, kv_dtype)
    }

    /// [`Engine::with_kv_cache`] with the KV rows' format given
    /// (`--kv-cache-dtype`): bf16, or FP8 / NVFP4 quantised on write and
    /// dequantised in the attention kernels (`kernels/tenyak_kvq.cuh`).  The
    /// trunk's and the MTP head's KV rows take it; the pooled indexer keys
    /// stay bf16.  Inkling-2-Mini takes bf16 or FP8 for its global-attention
    /// KV only (the SWA rings and the DSpark drafter's KV stay bf16) and
    /// refuses NVFP4.
    pub fn with_kv_options(
        model_dir: &Path,
        max_tokens: usize,
        slots: usize,
        max_len: usize,
        logits_rows: usize,
        kv_cache: Option<usize>,
        kv_dtype: KvDtype,
    ) -> Result<Self, String> {
        Self::with_kv_mtp_options(model_dir, max_tokens, slots, max_len, logits_rows, kv_cache, kv_dtype, None)
    }

    /// [`Engine::with_kv_options`] with the MTP head's presence given:
    /// `Some(want)` builds it (and promotes its weights) or not;
    /// `None` leaves it to [`crate::mtp_head_wanted`] (the environment).  A
    /// server that has already chosen its drafter ([`crate::drafter`]) says
    /// so here, before the weight store opens.
    ///
    /// With `None`, the DFlash2 directory the memory check counts is
    /// `TENYAK_DFLASH`'s, which is what [`Engine::enable_dflash_from_env`]
    /// (every bench and check) attaches later; a server passes its own through
    /// [`Engine::with_kv_drafter_options`].
    #[allow(clippy::too_many_arguments)]
    pub fn with_kv_mtp_options(
        model_dir: &Path,
        max_tokens: usize,
        slots: usize,
        max_len: usize,
        logits_rows: usize,
        kv_cache: Option<usize>,
        kv_dtype: KvDtype,
        include_mtp: Option<bool>,
    ) -> Result<Self, String> {
        let env_dflash = match include_mtp {
            None => std::env::var_os("TENYAK_DFLASH").map(std::path::PathBuf::from),
            Some(_) => None,
        };
        Self::with_kv_drafter_options(
            model_dir,
            max_tokens,
            slots,
            max_len,
            logits_rows,
            kv_cache,
            kv_dtype,
            include_mtp,
            env_dflash.as_deref(),
        )
    }

    /// [`Engine::with_kv_mtp_options`] with the DFlash2 directory the caller
    /// will attach ([`Engine::enable_dflash`]) once the engine is up, so that
    /// the startup memory check counts its drafter (Qwen4 only; the drafter is
    /// not loaded here).
    #[allow(clippy::too_many_arguments)]
    pub fn with_kv_drafter_options(
        model_dir: &Path,
        max_tokens: usize,
        slots: usize,
        max_len: usize,
        logits_rows: usize,
        kv_cache: Option<usize>,
        kv_dtype: KvDtype,
        include_mtp: Option<bool>,
        dflash_dir: Option<&Path>,
    ) -> Result<Self, String> {
        Self::with_planned_attachments(
            model_dir,
            max_tokens,
            slots,
            max_len,
            logits_rows,
            kv_cache,
            kv_dtype,
            include_mtp,
            dflash_dir,
            PlannedStartup::default(),
        )
    }

    /// The server's narrow constructor: the same engine plus the startup
    /// attachments it will enable (vision patches, prefix cache + disk tier)
    /// so one [`crate::memplan::MemoryPlan`] can be planned, checked and
    /// retained before anything is allocated (issue #113 C5).
    #[allow(clippy::too_many_arguments)]
    pub fn with_planned_attachments(
        model_dir: &Path,
        max_tokens: usize,
        slots: usize,
        max_len: usize,
        logits_rows: usize,
        kv_cache: Option<usize>,
        kv_dtype: KvDtype,
        include_mtp: Option<bool>,
        dflash_dir: Option<&Path>,
        startup: PlannedStartup,
    ) -> Result<Self, String> {
        // the startup environment, once per process, before the first load mark
        crate::knobs::scan();
        crate::profile::load_mark("engine: start");
        let model_cfg = ModelConfig::from_dir(model_dir)?;
        let common_cfg = model_cfg.common.clone();
        // before the weights are opened (the runner and the plan check it too)
        let caps = model_cfg.caps();
        if !caps.supports_kv(kv_dtype) {
            return Err(caps.kv_refusal(kv_dtype));
        }
        if caps.uses_moed_threshold {
            crate::runner::inkling2::inkling2_moed_max_t_ok()?;
        }

        // Before the weights are opened (#85): the row-crossover knobs must not break
        // `speculative == plain`.  An environment-chosen drafter is `TENYAK_MTP` or `TENYAK_DFLASH`;
        // a caller that decided (`Some`) has already taken `TENYAK_DFLASH` into account, so
        // `--drafter off` is not refused for a variable it ignores.
        let env_dflash = include_mtp.is_none() && std::env::var_os("TENYAK_DFLASH").is_some();
        let include_mtp = include_mtp.unwrap_or_else(crate::mtp_head_wanted);
        crate::row_window::start_check(include_mtp || env_dflash)?;

        // Warm knobs resolved before planning, as the plan's staging rows and
        // staging lifetime depend on them.
        let warm_mode = std::env::var("TENYAK_WARM")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1usize);
        let warm_threads = std::env::var("TENYAK_WARM_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16usize);
        let warm_window = std::env::var("TENYAK_WARM_WINDOW")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(24usize);

        let policy = StorePolicy::from_config(&model_cfg, include_mtp);
        let store = Arc::new(ModelStore::open_with_policy(
            model_dir,
            policy,
            StoreOptions { include_mtp },
        )?);
        crate::profile::load_mark(if store.is_imported() { "store open (holder mapped)" } else { "store open" });

        struct WarmerGuard(Option<Arc<ModelStore>>);
        impl Drop for WarmerGuard {
            fn drop(&mut self) {
                if let Some(store) = self.0.take() {
                    store.stop_warmers();
                }
            }
        }
        let mut warmer_guard = WarmerGuard(Some(Arc::clone(&store)));

        // One pure plan, built and checked before the warmers start promoting
        // weights and before anything is allocated (issues #55, #86, #113).
        let paged = kv_cache.is_some();
        let granularity = if paged {
            let g = tenyak_cuda::VmmRange::granularity();
            if g == 0 {
                return Err("kv_k: the CUDA virtual memory API is not available".into());
            }
            g as u64
        } else {
            1
        };
        let drafter_kind = if let Some(d) = dflash_dir {
            Some(crate::drafter::Kind::Dflash2(d.to_path_buf()))
        } else if include_mtp {
            Some(crate::drafter::Kind::Mtp)
        } else {
            Some(crate::drafter::Kind::Off)
        };
        let req = crate::memplan::meta::PlanRequest {
            slots,
            max_len,
            max_tokens,
            logits_rows,
            kv_dtype,
            kv_pool: kv_cache.map(|v| v as u64),
            granularity,
            granularity_source: if paged {
                crate::memplan::GranularitySource::Driver
            } else {
                crate::memplan::GranularitySource::Dense
            },
            drafter: drafter_kind,
            dflash_dir: dflash_dir.map(|p| p.to_path_buf()),
            include_mtp,
            warm_mode: match warm_mode {
                0 => 0,
                1 => 1,
                _ => 2,
            },
            warm_threads,
            vision_patches: startup.vision_max_patches,
            prefix: startup.prefix.map(|p| crate::memplan::PrefixInfo {
                checkpoints: p.checkpoints,
                store_ram_requested: p.store_bytes as u64,
                disk_dir: p.store_dir.is_some(),
                disk_budget: p.store_disk_bytes,
            }),
            dflash_fp8: crate::memplan::meta::dflash_fp8_from_env(),
            mrope_pool: crate::memplan::meta::mrope_pool_from_env(),
            moed_max_t: crate::memplan::meta::moed_max_t_from_env(),
            ..Default::default()
        };
        let inputs = crate::memplan::meta::collect_inputs(&model_cfg, &store, &req)?;
        let snapshot = crate::memplan::meta::collect_snapshot(false, store.is_imported(), paged);
        let mut plan = MemoryPlan::check(&inputs, &snapshot, &crate::memguard::MarginPolicy::DEFAULT)
            .map_err(|e| e.to_string())?;
        // The plan's downgrade lines are startup log lines; emit them once.
        plan.log_pending_auto_offs();
        // first CUDA mark (driver-free baseline) after the plan check, before
        // warmers or any allocation; process_start -> cuda_init is the context
        // init delta in the ledger table
        tenyak_cuda::memledger::mark("cuda_init");

        match warm_mode {
            0 => {}
            1 => {
                store.spawn_warmer_with_prefetch(warm_threads, warm_window);
            }
            _ => {
                store.spawn_prefaulter(warm_threads);
            }
        }
        store.release_warmer();

        crate::profile::load_mark("memory check, warmers started");
        let stream = Stream::new().map_err(|e| format!("stream: {e}"))?;
        let lt = Rc::new(Lt::new(64).ok_or("cuBLASLt init failed")?);
        crate::profile::load_mark("stream + cuBLASLt");

        let runner = match common_cfg.arch {
            ModelArch::Qwen4Moe => ModelRunner::Qwen4(Box::new(Qwen4Runner::build(
                &model_cfg,
                &store,
                &stream,
                max_tokens,
                slots,
                max_len,
                logits_rows,
                kv_cache,
                kv_dtype,
                include_mtp,
                &plan,
            )?)),
            ModelArch::Inkling2Loop => ModelRunner::Inkling2(Box::new(Inkling2Runner::build(
                &model_cfg,
                &store,
                &stream,
                lt.clone(),
                max_tokens,
                slots,
                max_len,
                logits_rows,
                kv_cache,
                kv_dtype,
                include_mtp,
                &plan,
            )?)),
        };

        crate::profile::load_mark("runner built");
        let raw_snap = runner.prefix_snapshot_bytes();
        let snap_seg = if raw_snap == 0 {
            0
        } else {
            raw_snap.max(4).next_multiple_of(256)
        };
        let snap_buf = if snap_seg == 0 {
            None
        } else {
            Some(crate::runner::grow_snap_buf(snap_seg)?)
        };
        let logits_stage = crate::runner::grow_logits_stage(4096)?;

        crate::profile::load_mark("snapshot buffers");
        warmer_guard.0 = None;
        let rt = Runtime {
            common_cfg,
            model_cfg,
            store,
            stream,
            lt,
            graphs: HashMap::new(),
            graph_seen: HashMap::new(),
            graph_failed: HashSet::new(),
            graph_max_t: knobs::ns::value(Ns::Check, "graph-max-t")
                .and_then(|v| v.parse().ok())
                .unwrap_or(64),
            graph_stats: GraphStats::default(),
            logits_stage,
            extra_logits: None,
            kv_budget: kv_cache,
            kv_live: None,
            kv_live_pinned: false,
            kv_budget_shrunk: false,
            kv_stats: Default::default(),
            kv_ahead: vec![usize::MAX; slots],
            snap_buf,
            snap_seg,
            prof: Runtime::profile_from_env(),
            gpuprof: knobs::ns::flag(Ns::Debug, "gpuprof"),
            cursor: RefCell::new(std::time::Instant::now()),
            kv_dtype,
            trace: knobs::ns::flag(Ns::Debug, "trace"),
            capture: false,
            captures: RefCell::new(Vec::new()),
            captures_i: RefCell::new(Vec::new()),
            cap_slot: 0,
            copy_fault: Cell::new(crate::prefix::CopyFault::None),
            copy_fault_calls: Cell::new(0),
            restore_fault: Cell::new(crate::prefix::RestoreFault::None),
            restore_fault_calls: Cell::new(0),
            spec_timing: None,
            recording: false,
            spec_settle: false,
            last_rows: vec![0; slots],
            last_off: vec![0; slots],
            memory_plan: plan,
        };

        Ok(Self { rt, runner })
    }

    /// The one pure memory plan this engine was built from and rechecks
    /// (issue #113).
    pub fn memory_plan(&self) -> &MemoryPlan {
        &self.rt.memory_plan
    }

    pub fn arch(&self) -> ModelArch {
        self.rt.common_cfg.arch
    }

    pub fn common_cfg(&self) -> &CommonTextConfig {
        &self.rt.common_cfg
    }

    pub fn model_cfg(&self) -> &ModelConfig {
        &self.rt.model_cfg
    }

    pub fn embed_vocab_size(&self) -> usize {
        self.rt.common_cfg.embed_vocab_size
    }

    pub fn unpadded_vocab_size(&self) -> usize {
        self.rt.common_cfg.unpadded_vocab_size
    }

    pub fn hidden_size(&self) -> usize {
        self.rt.common_cfg.hidden_size
    }

    pub fn slots(&self) -> usize {
        self.runner.slots()
    }

    pub fn max_len(&self) -> usize {
        self.runner.max_len()
    }

    pub fn max_tokens(&self) -> usize {
        self.runner.max_tokens()
    }

    pub fn logits_rows(&self) -> usize {
        self.runner.logits_rows()
    }

    pub fn seq_len(&self, slot: usize) -> usize {
        self.runner.seq_len(slot)
    }

    pub fn set_seq_len(&mut self, slot: usize, len: usize) {
        self.runner.set_seq_len(slot, len);
    }

    pub fn is_slot_in_use(&self, slot: usize) -> bool {
        self.runner.is_slot_in_use(slot)
    }

    pub(crate) fn set_slot_in_use_for_test(&mut self, slot: usize, in_use: bool) -> Option<bool> {
        self.runner.set_slot_in_use_for_test(slot, in_use)
    }

    pub(crate) fn set_kv_budget_for_test(&mut self, budget: Option<usize>) -> Option<usize> {
        std::mem::replace(&mut self.rt.kv_budget, budget)
    }

    pub fn drafter_multi_k_cap(&self, n: usize, spec_k: usize) -> usize {
        self.runner.drafter_multi_k_cap(n, spec_k)
    }

    pub fn head_rows(&self, slot: usize) -> usize {
        self.runner.head_rows(slot)
    }

    pub fn set_head_rows(&mut self, slot: usize, rows: usize) {
        self.runner.set_head_rows(slot, rows);
    }

    pub fn copy_slot_meta(&mut self, src: usize, dst: usize) {
        self.runner.copy_slot_meta(src, dst);
    }

    pub fn is_paged(&self) -> bool {
        self.runner.is_paged()
    }

    pub fn ws_device_bytes(&self) -> usize {
        self.runner.ws_device_bytes()
    }

    pub fn per_slot_bytes(&self) -> (usize, usize) {
        self.runner.per_slot_bytes()
    }

    pub fn step_cost(&self, rows: usize) -> f64 {
        self.runner.step_cost(rows)
    }

    pub fn draft_vocab_policy(&self) -> DraftVocabPolicy {
        self.runner.draft_vocab_policy()
    }

    pub fn has_vision(&self) -> bool {
        self.runner.has_vision()
    }

    pub fn prefix_fingerprint(&self) -> [u8; 32] {
        self.runner.prefix_fingerprint(&self.rt)
    }

    pub fn capture_point_meta(&self, slot: usize) -> Vec<u8> {
        self.runner.capture_point_meta(slot)
    }

    pub fn restore_point_meta(&mut self, slot: usize, meta: &[u8]) {
        self.runner.restore_point_meta(slot, meta);
    }

    pub fn last_rows(&self, slot: usize) -> usize {
        self.rt.last_rows[slot]
    }

    pub fn set_last_rows(&mut self, slot: usize, rows: usize) {
        self.rt.last_rows[slot] = rows;
    }

    pub fn last_off(&self, slot: usize) -> usize {
        self.rt.last_off[slot]
    }

    pub fn set_last_off(&mut self, slot: usize, off: usize) {
        self.rt.last_off[slot] = off;
    }

    pub fn spec_settle(&self) -> bool {
        self.rt.spec_settle
    }

    pub fn set_spec_settle(&mut self, on: bool) {
        self.rt.spec_settle = on;
    }

    pub fn store(&self) -> &Arc<ModelStore> {
        &self.rt.store
    }

    pub fn as_qwen4(&self) -> &Qwen4Runner {
        match &self.runner {
            ModelRunner::Qwen4(q) => q,
            ModelRunner::Inkling2(_) => panic!("expected Qwen4 runner, found Inkling2"),
        }
    }

    pub fn as_qwen4_mut(&mut self) -> &mut Qwen4Runner {
        match &mut self.runner {
            ModelRunner::Qwen4(q) => q,
            ModelRunner::Inkling2(_) => panic!("expected Qwen4 runner, found Inkling2"),
        }
    }

    pub(crate) fn split_qwen4(&self) -> (&Runtime, &Qwen4Runner) {
        match &self.runner {
            ModelRunner::Qwen4(q) => (&self.rt, q),
            ModelRunner::Inkling2(_) => panic!("expected Qwen4 runner, found Inkling2"),
        }
    }

    pub(crate) fn split_qwen4_mut(&mut self) -> (&mut Runtime, &mut Qwen4Runner) {
        match &mut self.runner {
            ModelRunner::Qwen4(q) => (&mut self.rt, q),
            ModelRunner::Inkling2(_) => panic!("expected Qwen4 runner, found Inkling2"),
        }
    }

    pub fn as_inkling2(&self) -> &Inkling2Runner {
        match &self.runner {
            ModelRunner::Inkling2(i) => i,
            ModelRunner::Qwen4(_) => panic!("expected Inkling2 runner, found Qwen4"),
        }
    }

    pub fn as_inkling2_mut(&mut self) -> &mut Inkling2Runner {
        match &mut self.runner {
            ModelRunner::Inkling2(i) => i,
            ModelRunner::Qwen4(_) => panic!("expected Inkling2 runner, found Qwen4"),
        }
    }

    pub(crate) fn split_inkling2_mut(&mut self) -> (&mut Runtime, &mut Inkling2Runner) {
        match &mut self.runner {
            ModelRunner::Inkling2(i) => (&mut self.rt, i),
            ModelRunner::Qwen4(_) => panic!("expected Inkling2 runner, found Qwen4"),
        }
    }

    /// Build the vision tower for this checkpoint.
    pub fn enable_vision(&mut self, max_patches: usize) -> Result<(), String> {
        match &mut self.runner {
            ModelRunner::Qwen4(q) => q.enable_vision(&mut self.rt, max_patches),
            ModelRunner::Inkling2(i) => i.enable_vision(&mut self.rt, max_patches),
        }
    }

    /// The rotary-table row of `slot`'s row `row`: its own row for an image
    /// token, otherwise `row` shifted by the images before it.
    pub fn rope_row(&self, slot: usize, row: usize) -> i32 {
        match &self.runner {
            ModelRunner::Qwen4(q) => q.rope_row(slot, row),
            ModelRunner::Inkling2(_) => row as i32,
        }
    }

    /// Whether `tok` marks a row the vision tower fills: the checkpoint's
    /// `image_token_id` or `video_token_id`.
    pub fn is_vision_placeholder(&self, tok: u32) -> bool {
        self.runner.is_vision_placeholder(tok)
    }

    /// The checkpoint's `video_token_id`, if it has one.
    pub fn video_token_id(&self) -> Option<u64> {
        self.runner.video_token_id()
    }

    /// The vision tower, if [`Engine::enable_vision`] has been called.
    pub fn vision(&self) -> Option<&VisionTower> {
        match &self.runner {
            ModelRunner::Qwen4(q) => q.vision.as_ref(),
            ModelRunner::Inkling2(_) => None,
        }
    }

    /// The vision tower, mutable (verification: injections).
    pub fn vision_mut(&mut self) -> Option<&mut VisionTower> {
        match &mut self.runner {
            ModelRunner::Qwen4(q) => q.vision.as_mut(),
            ModelRunner::Inkling2(_) => None,
        }
    }

    /// Verification only: replace the indexer's selection with a recording.
    pub fn set_indexer_injection(&mut self, dir: Option<String>, file: Option<String>) {
        if let ModelRunner::Qwen4(q) = &mut self.runner {
            q.inject_qsa_dir = dir;
            q.inject_qsa_file = file;
        }
    }

    /// Verification only: replace the router's decision with a recording.
    pub fn set_router_injection(&mut self, dir: Option<String>) {
        match &mut self.runner {
            ModelRunner::Qwen4(q) => q.inject_router_dir = dir,
            ModelRunner::Inkling2(i) => i.inject_router_dir = dir,
        }
    }

    /// Verification only: replace the MTP head's router and indexer decisions.
    pub fn set_mtp_injection(&mut self, dir: Option<String>) {
        if let ModelRunner::Qwen4(q) = &mut self.runner {
            q.inject_mtp_dir = dir;
        }
    }

    /// Verification only: download named intermediates during `forward`.
    pub fn set_capture(&mut self, on: bool) {
        self.rt.capture = on;
        if !on {
            self.rt.captures.borrow_mut().clear();
            self.rt.captures_i.borrow_mut().clear();
        }
    }

    pub fn take_captures(&mut self) -> (Vec<(String, Vec<f32>)>, Vec<(String, Vec<i64>)>) {
        (
            std::mem::take(&mut *self.rt.captures.borrow_mut()),
            std::mem::take(&mut *self.rt.captures_i.borrow_mut()),
        )
    }

    #[inline]
    pub fn prof(&self, stage: Stage, dt: std::time::Duration) {
        self.rt.prof(stage, dt);
    }

    /// The accumulated stage profile, if one is running.
    pub fn profile(&self) -> Option<Arc<Profile>> {
        self.rt.prof.clone()
    }

    /// Largest call (in tokens) that is recorded into a CUDA graph and
    /// replayed; 0 turns graphs off.
    pub fn set_graph_max_t(&mut self, max_t: usize) {
        self.rt.graph_max_t = max_t;
        self.rt.drop_graphs();
        self.rt.graph_seen.clear();
        self.rt.graph_failed.clear();
    }

    /// How many device passes are currently held as graphs.
    pub fn graph_count(&self) -> usize {
        self.rt.graphs.len()
    }

    /// What the CUDA-graph cache has done since the engine was built (never reset):
    /// see [`GraphStats`].  [`Engine::graph_count`] is how many graphs it holds now.
    pub fn graph_stats(&self) -> GraphStats {
        self.rt.graph_stats
    }

    pub fn eos(&self) -> u32 {
        self.rt.common_cfg.eos_token_ids.first().copied().unwrap_or(0)
    }

    /// Start a sequence in a free slot.
    pub fn new_sequence(&mut self) -> Result<usize, String> {
        let eos = self.eos();
        let slot = match &mut self.runner {
            ModelRunner::Qwen4(q) => q
                .state
                .alloc_slot(eos as u64)
                .ok_or("no free sequence slot")?,
            ModelRunner::Inkling2(i) => i
                .state
                .alloc_slot()
                .ok_or("no free sequence slot")?,
        };
        let res: Result<(), String> = (|| {
            self.kv_release(slot, Some(0))?;
            match &mut self.runner {
                ModelRunner::Qwen4(q) => {
                    q.state.reset_slot(slot)?;
                    q.drafter.reset_slot(slot, true)?;
                }
                ModelRunner::Inkling2(i) => {
                    i.state.reset_slot(slot)?;
                    if let Some(ds) = i.dspark.as_mut() {
                        ds.reset_slot(slot, true)?;
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = res {
            match &mut self.runner {
                ModelRunner::Qwen4(q) => q.state.free_slot(slot),
                ModelRunner::Inkling2(i) => i.state.free_slot(slot),
            }
            return Err(e);
        }
        self.rt.last_rows[slot] = 0;
        Ok(slot)
    }

    /// Release a slot so another sequence can use it.
    pub fn free_sequence(&mut self, slot: usize) {
        match &mut self.runner {
            ModelRunner::Qwen4(q) => q.state.free_slot(slot),
            ModelRunner::Inkling2(i) => i.state.free_slot(slot),
        }
    }

    /// Start a sequence in a chosen free slot (the prefix cache's admission),
    /// clearing as much of its state as `reset` says.
    pub fn claim_sequence(&mut self, slot: usize, reset: SlotReset) -> Result<(), String> {
        let slots = self.slots();
        if slot >= slots {
            return Err(format!("slot {slot} out of range {slots}"));
        }
        let eos = self.eos();
        match &mut self.runner {
            ModelRunner::Qwen4(q) => {
                q.state
                    .claim_slot(slot, eos as u64, reset == SlotReset::Keep)?;
                let res: Result<(), String> = match reset {
                    SlotReset::All => (|| {
                        q.state.reset_slot(slot)?;
                        q.drafter.reset_slot(slot, true)?;
                        Ok(())
                    })(),
                    SlotReset::State => (|| {
                        q.state.reset_slot_state(slot)?;
                        q.drafter.reset_slot(slot, false)?;
                        Ok(())
                    })(),
                    SlotReset::Keep => return Ok(()),
                };
                if let Err(e) = res {
                    q.state.free_slot(slot);
                    return Err(e);
                }
                q.mrope_spans[slot].clear();
            }
            ModelRunner::Inkling2(i) => {
                i.state.claim_slot(slot, reset == SlotReset::Keep)?;
                let res: Result<(), String> = match reset {
                    SlotReset::All => (|| {
                        i.state.reset_slot(slot)?;
                        if let Some(ds) = i.dspark.as_mut() {
                            ds.reset_slot(slot, true)?;
                        }
                        Ok(())
                    })(),
                    SlotReset::State => (|| {
                        i.state.reset_slot_state(slot)?;
                        if let Some(ds) = i.dspark.as_mut() {
                            ds.reset_slot(slot, false)?;
                        }
                        Ok(())
                    })(),
                    SlotReset::Keep => return Ok(()),
                };
                if let Err(e) = res {
                    i.state.free_slot(slot);
                    return Err(e);
                }
            }
        }
        self.rt.last_rows[slot] = 0;
        Ok(())
    }

    /// Release a slot but keep its length and state, so the prefix cache can
    /// resume it ([`Engine::claim_sequence`] with [`SlotReset::Keep`]).
    pub fn release_sequence(&mut self, slot: usize) {
        match &mut self.runner {
            ModelRunner::Qwen4(q) => q.state.in_use[slot] = false,
            ModelRunner::Inkling2(i) => i.state.in_use[slot] = false,
        }
    }

    /// Run `tokens` for the sequence in `slot` and return the logits of the
    /// last `logits_rows` positions (row-major, `[rows, vocab]`).
    pub fn forward(&mut self, slot: usize, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.forward_with_images(slot, tokens, &[])
    }

    /// `forward`, with images whose embeddings replace placeholder rows.
    pub fn forward_with_images(
        &mut self,
        slot: usize,
        tokens: &[u32],
        images: &[ImageInput],
    ) -> Result<Vec<f32>, String> {
        let t = tokens.len();
        if t == 0 {
            return Err("empty token list".into());
        }
        let first = t.saturating_sub(self.logits_rows());
        let rows: Vec<usize> = (first..t).collect();
        let slots = vec![slot; t];
        self.forward_impl(tokens, &slots, &rows, images)
    }

    /// Run one batched step over several sequences at once.
    pub fn forward_batch(&mut self, tokens: &[u32], slots: &[usize]) -> Result<Vec<f32>, String> {
        self.forward_batch_with_images(tokens, slots, &[])
    }

    /// Queue readahead for the n-gram rows `tokens` will need.
    pub fn prefetch_ngram(&self, slot: usize, tokens: &[u32]) {
        match &self.runner {
            ModelRunner::Qwen4(q) => q.prefetch_ngram(&self.rt, slot, tokens),
            ModelRunner::Inkling2(_) => {}
        }
    }

    /// Queue readahead, without waiting for it, for the n-gram rows of tokens
    /// that the call after the next one will feed.  Each item is `(slot, the
    /// tokens the next forward feeds it, the tokens after those)`; call it
    /// before that forward, which advances the slot's n-gram context.
    pub fn prefetch_ngram_ahead(&self, items: &[(usize, &[u32], &[u32])]) {
        match &self.runner {
            ModelRunner::Qwen4(q) => q.prefetch_ngram_ahead(&self.rt, items),
            ModelRunner::Inkling2(_) => {}
        }
    }

    /// `forward_batch`, with images.
    pub fn forward_batch_with_images(
        &mut self,
        tokens: &[u32],
        slots: &[usize],
        images: &[ImageInput],
    ) -> Result<Vec<f32>, String> {
        let groups = Self::groups(tokens.len(), slots)?;
        let rows: Vec<usize> = groups.iter().map(|g| g.start + g.len - 1).collect();
        self.forward_impl(tokens, slots, &rows, images)
    }

    /// `forward_batch_with_images` returning the logits of `rows`.
    pub fn forward_rows_with_images(
        &mut self,
        tokens: &[u32],
        slots: &[usize],
        rows: &[usize],
        images: &[ImageInput],
    ) -> Result<Vec<f32>, String> {
        self.forward_impl(tokens, slots, rows, images)
    }

    pub(crate) fn groups(t: usize, slots: &[usize]) -> Result<Vec<Group>, String> {
        if slots.len() != t {
            return Err(format!("{} tokens but {} slot ids", t, slots.len()));
        }
        let mut groups: Vec<Group> = Vec::new();
        for (i, &s) in slots.iter().enumerate() {
            match groups.last_mut() {
                Some(g) if g.slot == s => g.len += 1,
                _ => {
                    if groups.iter().any(|g| g.slot == s) {
                        return Err(format!(
                            "slot {s} appears in more than one run; each sequence's tokens must be contiguous"
                        ));
                    }
                    groups.push(Group { slot: s, start: i, len: 1 });
                }
            }
        }
        Ok(groups)
    }

    fn forward_impl(
        &mut self,
        tokens: &[u32],
        slots: &[usize],
        rows: &[usize],
        images: &[ImageInput],
    ) -> Result<Vec<f32>, String> {
        let t_call = std::time::Instant::now();
        let promote0 = self.rt.store.promote_ns();
        *self.rt.cursor.borrow_mut() = t_call;
        let result = match &mut self.runner {
            ModelRunner::Qwen4(q) => q.forward_impl_inner(&mut self.rt, tokens, slots, rows, images),
            ModelRunner::Inkling2(i) => i.forward_impl_inner(&mut self.rt, tokens, slots, rows, images),
        };
        self.rt.prof(
            Stage::WeightPromote,
            std::time::Duration::from_nanos(self.rt.store.promote_ns().saturating_sub(promote0)),
        );
        self.rt.gmark(Stage::Other);
        if let Some(p) = &self.rt.prof {
            p.count();
            p.add_total(t_call.elapsed());
        }
        result
    }

    pub(crate) fn download_bf16_logits_ptr(
        &mut self,
        src: *const c_void,
        need: usize,
        label: &'static str,
    ) -> Result<Vec<f32>, String> {
        self.rt.download_bf16_logits_ptr(src, need, label)
    }

    /// Logits of `rows` of the last forward call as bf16 bits `[rows.len(), vocab]`.
    pub fn logits_of_rows(&mut self, rows: &[usize], out: &mut Vec<u16>) -> Result<(), String> {
        match &mut self.runner {
            ModelRunner::Qwen4(q) => q.logits_of_rows(&mut self.rt, rows, out),
            ModelRunner::Inkling2(i) => i.logits_of_rows(&mut self.rt, rows, out),
        }
    }

    /// Block until the lossless coded copy of the decode weights is packed (or coding is off for this
    /// run): a benchmark calls this before the timed decode so it never measures a raw/coded mix.
    /// A no-op for a model without one.
    pub fn wait_coded(&mut self) -> Result<(), String> {
        let plan = &mut self.rt.memory_plan;
        let store = &self.rt.store;
        match &mut self.runner {
            ModelRunner::Qwen4(q) => {
                let slots = q.state.slots;
                let mut ctx = crate::coded::LateCtx { plan, store, state: &q.state, drafter: &q.drafter, slots };
                q.coded.wait(&mut ctx)
            }
            ModelRunner::Inkling2(_) => Ok(()),
        }
    }

    /// `(coded matrices, seconds until ready)` once the coded copy is packed.
    pub fn coded_info(&self) -> Option<(usize, f64)> {
        match &self.runner {
            ModelRunner::Qwen4(q) if q.coded.ready() => Some((q.coded.len(), q.coded.ready_after_s.unwrap_or(0.0))),
            _ => None,
        }
    }

    /// The coded copy's phase; `Absent` for a model without one (Inkling, until #69).
    pub fn coded_phase(&self) -> CodedPhase {
        match &self.runner {
            ModelRunner::Qwen4(q) => q.coded.phase(),
            ModelRunner::Inkling2(_) => CodedPhase::Absent,
        }
    }

    /// Greedy next token.
    pub fn greedy(&mut self, slot: usize, tokens: &[u32]) -> Result<u32, String> {
        let logits = self.forward(slot, tokens)?;
        let v = self.unpadded_vocab_size();
        Ok(crate::pick::argmax(&logits[logits.len() - v..]))
    }

    pub(crate) fn drop_graphs(&mut self) {
        self.rt.drop_graphs();
    }

    pub(crate) fn ensure_snap_segments(&mut self, n: usize) -> Result<(), String> {
        self.rt.ensure_snap_segments(n)
    }

    pub(crate) fn forward_rows(&mut self, tokens: &[u32], slots: &[usize], rows: &[usize]) -> Result<Vec<f32>, String> {
        self.forward_impl(tokens, slots, rows, &[])
    }
}

impl Qwen4Runner {
    /// `C[m,n] = A[m,k] * W[n,k]^T` for the weight tensor `id` (raw device copy `raw`): through its
    /// lossless coded copy when it has one and the call is a decode-sized GEMM, bit-identically
    /// through the raw copy otherwise (`TENYAK_CODED`).
    pub(crate) fn gemm_w(
        &self,
        rt: &Runtime,
        a: *const c_void,
        id: usize,
        raw: *const c_void,
        c: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), i32> {
        rt.lt.gemm_w(&rt.stream, a, self.coded.w(id, raw), c, m, n, k)
    }

    fn prefetch_ngram(&self, rt: &Runtime, slot: usize, tokens: &[u32]) {
        let Some(layer) = (0..self.cfg.num_hidden_layers)
            .find(|&l| self.cfg.ple_index_for_layer(l).is_some())
        else {
            return;
        };
        let Some(hasher) = self.hashers[layer].as_ref() else { return };
        if tokens.is_empty() {
            return;
        }
        let ctx = self.state.ngram_ctx[slot].clone();
        let ids: Vec<u64> = tokens.iter().map(|x| *x as u64).collect();
        let mut rows: Vec<u32> = Vec::with_capacity(tokens.len() * hasher.ngram_heads);
        hasher.rows(&ctx, &ids, &mut rows);
        rt.store.prefault_ngram_rows(&rows);
    }

    fn prefetch_ngram_ahead(&self, rt: &Runtime, items: &[(usize, &[u32], &[u32])]) {
        if items.is_empty() || rt.store.ngram.is_none() || rt.store.ngram_direct() {
            return;
        }
        let Some(layer) = (0..self.cfg.num_hidden_layers)
            .find(|&l| self.cfg.ple_index_for_layer(l).is_some())
        else {
            return;
        };
        let Some(hasher) = self.hashers[layer].as_ref() else { return };
        let wide = |ids: &[u32]| ids.iter().map(|&x| u64::from(x)).collect::<Vec<u64>>();
        let mut rows: Vec<u32> =
            Vec::with_capacity(items.iter().map(|i| i.2.len()).sum::<usize>() * hasher.ngram_heads);
        for &(slot, fed, ahead) in items {
            let ctx = hasher.next_context(&self.state.ngram_ctx[slot], &wide(fed));
            hasher.rows(&ctx, &wide(ahead), &mut rows);
        }
        rt.store.prefault_ngram_rows_async(rows);
    }

    fn enable_vision(&mut self, rt: &mut Runtime, max_patches: usize) -> Result<(), String> {
        let vcfg = self
            .vision_config
            .clone()
            .ok_or("the checkpoint has no vision_config")?;
        if vcfg.out_hidden_size != self.cfg.hidden_size {
            return Err(format!(
                "vision out_hidden_size {} != text hidden_size {}",
                vcfg.out_hidden_size, self.cfg.hidden_size
            ));
        }
        let tower = VisionTower::new_with_lt(&rt.store, &vcfg, max_patches, rt.lt.clone())?;
        self.vision = Some(tower);
        let merge = self.vision.as_ref().unwrap().cfg.spatial_merge_size.max(1);
        let mut cap = self.state.slots * (max_patches.max(1) / (merge * merge)).max(1);
        if let Some(n) = knobs::ns::value(Ns::Check, "mrope-pool").and_then(|v| v.parse().ok()) {
            cap = n;
        }
        let max_pos = self.rope.max_pos;
        self.rope = self.rope.grown(&rt.stream, cap)?;
        self.img_rope_base = max_pos;
        self.img_rope_cap = cap;
        rt.drop_graphs();
        Ok(())
    }

    pub fn rope_row(&self, slot: usize, row: usize) -> i32 {
        let mut delta = 0i64;
        for sp in &self.mrope_spans[slot] {
            if row >= sp.end {
                delta = sp.delta_after;
            } else if row >= sp.start {
                return (self.img_rope_base + sp.off + row - sp.start) as i32;
            } else {
                break;
            }
        }
        (row as i64 + delta) as i32
    }

    pub(crate) fn set_rope_rows(&self, ws: &Qwen4Workspace, rows: impl Iterator<Item = (usize, usize)> + Clone) -> Result<(), String> {
        let on = !self.mrope_spans.iter().all(|v| v.is_empty())
            && rows.clone().any(|(s, _)| !self.mrope_spans[s].is_empty());
        if on {
            let v: Vec<i32> = rows.map(|(s, r)| self.rope_row(s, r)).collect();
            ws.rope_pos.copy_from_host(&v).map_err(|e| format!("rope_pos: {e}"))?;
        }
        ws.mrope.set(on);
        Ok(())
    }

    fn alloc_image_rope(&mut self, rt: &mut Runtime, n: usize) -> Result<usize, String> {
        let mut used: Vec<(usize, usize)> =
            self.mrope_spans.iter().flatten().map(|sp| (sp.off, sp.off + sp.end - sp.start)).collect();
        used.sort_unstable();
        let mut at = 0usize;
        for &(a, b) in &used {
            if a >= at + n {
                break;
            }
            at = at.max(b);
        }
        if at + n > self.img_rope_cap {
            let mut cap = self.img_rope_cap.max(1);
            while at + n > cap {
                cap *= 2;
            }
            self.rope = self.rope.grown(&rt.stream, cap)?;
            self.img_rope_cap = cap;
            rt.drop_graphs();
            if mrope_trace() {
                eprintln!("[mrope] image pool grown to {cap} rows");
            }
        }
        if mrope_trace() {
            eprintln!("[mrope] {n} image rows at pool row {at} of {}", self.img_rope_cap);
        }
        Ok(at)
    }

    fn is_vision_placeholder(&self, tok: u32) -> bool {
        Some(tok as u64) == self.image_token_id || Some(tok as u64) == self.video_token_id
    }

    fn plan_image_rope(&mut self, rt: &mut Runtime, tokens: &[u32], groups: &[Group], images: &[ImageInput]) -> Result<(), String> {
        self.image_token_id.ok_or("the checkpoint has no image_token_id")?;
        let merge = self.vision.as_ref().ok_or("images but no vision tower")?.cfg.spatial_merge_size.max(1);
        if self.img_rope_base == 0 {
            return Err("images but the rotary table has no image region".into());
        }
        let t = tokens.len();
        let mut at: Vec<(usize, usize)> = vec![(0, 0); t];
        for g in groups {
            let base = self.state.seq_len[g.slot];
            for i in 0..g.len {
                at[g.start + i] = (g.slot, base + i);
            }
        }
        let rd = self.rope.rotary_dim;
        let mut next = 0usize;
        let mut r = 0usize;
        while r < t {
            if !self.is_vision_placeholder(tokens[r]) {
                r += 1;
                continue;
            }
            let kind = tokens[r];
            let img = images.get(next).ok_or("more image placeholders than images")?;
            next += 1;
            let (lt, lh, lw) = (img.grid[0] as usize, img.grid[1] as usize / merge, img.grid[2] as usize / merge);
            let n = lt * lh * lw;
            let (slot, row0) = at[r];
            if n == 0 || r + n > t || (r..r + n).any(|i| tokens[i] != kind || at[i] != (slot, row0 + i - r)) {
                return Err(format!("image {} does not cover {n} contiguous placeholder rows of one sequence", next - 1));
            }
            let s0 = self.rope_row(slot, row0) as i64;
            let pos: Vec<[i64; 3]> = (0..n)
                .map(|k| [s0 + (k / (lh * lw)) as i64, s0 + ((k / lw) % lh) as i64, s0 + (k % lw) as i64])
                .collect();
            let (cos, sin) = crate::rope::mrope_rows(&self.cfg, &pos);
            let pool = self.alloc_image_rope(rt, n)?;
            let off = (self.img_rope_base + pool) * rd * 4;
            for (buf, host) in [(&self.rope.cos, &cos), (&self.rope.sin, &sin)] {
                tenyak_cuda::memcpy_async(
                    unsafe { (buf.as_ptr() as *mut u8).add(off) } as *mut c_void,
                    host.as_ptr() as *const c_void,
                    host.len() * 4,
                    MEMCPY_HOST_TO_DEVICE,
                    &rt.stream,
                )
                .map_err(|e| format!("mrope rows: {e}"))?;
            }
            rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
            let delta_after = s0 + lh.max(lw) as i64 - (row0 + n) as i64;
            self.mrope_spans[slot].push(MropeSpan { start: row0, end: row0 + n, delta_after, off: pool });
            r += n;
        }
        if next != images.len() {
            return Err(format!("{} images but {next} placeholder runs", images.len()));
        }
        Ok(())
    }

    fn splice_images(
        &mut self,
        rt: &Runtime,
        tokens: &[u32],
        images: &[ImageInput],
        t: usize,
        h: usize,
    ) -> Result<(), String> {
        self.image_token_id
            .ok_or("the checkpoint has no image_token_id")?;
        let positions: Vec<usize> = tokens
            .iter()
            .enumerate()
            .filter(|(_, &tok)| self.is_vision_placeholder(tok))
            .map(|(i, _)| i)
            .collect();
        let tower = self
            .vision
            .as_mut()
            .ok_or("forward called with images but enable_vision() was never called")?;

        let mut want = 0usize;
        for img in images {
            want += tower.cfg.merged_per_image(&img.grid);
        }
        if positions.len() != want {
            return Err(format!(
                "the prompt carries {} image placeholder tokens but the images produce {want} merged tokens",
                positions.len()
            ));
        }

        let need = want.max(1) * h * 2;
        if self.vision_out.as_ref().is_none_or(|b| b.bytes() < need) {
            let table = tenyak_cuda::bufspec::BufTable::from_rows(
                "qwen4 vision_out",
                [tenyak_cuda::bufspec::BufRow::device("vision_out", need)],
            );
            let mut cur = table.cursor().map_err(|e| e.to_string())?;
            let buf = cur.alloc_device("vision_out", None).map_err(|e| match e {
                tenyak_cuda::bufspec::BufAllocError::Cuda { row, code } => {
                    format!("vision output buffer: {code} ({} bytes)", row.spec.bytes)
                }
                other => other.to_string(),
            })?;
            cur.finish().map_err(|e| e.to_string())?;
            self.vision_out = Some(buf);
        }
        let out = self.vision_out.as_mut().expect("vision_out");

        let mut cursor = 0usize;
        for img in images {
            let rows = tower
                .encode_into(&rt.stream, &img.pixel_values, &[img.grid], out)
                .map_err(|e| format!("vision encode: {e}"))?;
            let dst_rows = &positions[cursor..cursor + rows];
            splice_image_embeddings_device(&rt.stream, out, dst_rows, &mut self.ws.emb, h)
                .map_err(|e| format!("vision splice: {e}"))?;
            cursor += rows;
        }
        if cursor != positions.len() {
            return Err(format!(
                "vision produced {cursor} tokens for {} placeholders",
                positions.len()
            ));
        }
        debug_assert!(positions.iter().all(|&p| p < t));
        Ok(())
    }

    fn forward_impl_inner(
        &mut self,
        rt: &mut Runtime,
        tokens: &[u32],
        slots: &[usize],
        rows: &[usize],
        images: &[ImageInput],
    ) -> Result<Vec<f32>, String> {
        let t = tokens.len();
        if t == 0 {
            return Err("empty token list".into());
        }
        if t > self.ws.max_tokens {
            return Err(format!("{} tokens exceeds max_tokens {}", t, self.ws.max_tokens));
        }
        let groups = Engine::groups(t, slots)?;
        rt.cap_slot = groups[0].slot;
        for g in &groups {
            rt.last_rows[g.slot] = g.len;
            rt.last_off[g.slot] = g.start;
        }
        for g in &groups {
            if g.slot >= self.state.slots {
                return Err(format!("slot {} out of range {}", g.slot, self.state.slots));
            }
            let end = self.state.seq_len[g.slot] + g.len;
            if end > self.state.max_len {
                return Err(format!(
                    "sequence length {} exceeds max_len {}",
                    end, self.state.max_len
                ));
            }
        }
        if self.state.paged {
            let qsa_bank_head = self.drafter.qsa_bank();
            let banks: &[&crate::state::KvBank] = match qsa_bank_head {
                Some(h) => &[&self.state.qsa, h],
                None => &[&self.state.qsa],
            };
            for g in &groups {
                rt.kv_ensure_banks(
                    banks,
                    self.state.slots,
                    true,
                    g.slot,
                    self.state.seq_len[g.slot] + g.len,
                )?;
            }
        }
        if rows.is_empty() {
            return Err("no logits rows requested".into());
        }
        if rows.len() > self.ws.logits_rows {
            return Err(format!(
                "{} logits rows requested, workspace holds {}",
                rows.len(),
                self.ws.logits_rows
            ));
        }
        if let Some(bad) = rows.iter().find(|&&r| r >= t) {
            return Err(format!("logits row {bad} out of range for {t} tokens"));
        }
        let nrows = rows.len();
        let vocab = self.cfg.vocab_size;

        // ---- inputs ----------------------------------------------------
        let ids: Vec<i32> = tokens.iter().map(|x| *x as i32).collect();
        let mut positions: Vec<i32> = Vec::with_capacity(t);
        for g in &groups {
            let base = self.state.seq_len[g.slot];
            positions.extend((base..base + g.len).map(|p| p as i32));
        }
        let slot_ids: Vec<i32> = slots.iter().map(|s| *s as i32).collect();
        let gstart: Vec<i32> = groups.iter().map(|g| g.start as i32).collect();
        let gslot: Vec<i32> = groups.iter().map(|g| g.slot as i32).collect();
        self.ws.token_ids.copy_from_host(&ids).map_err(|e| format!("ids: {e}"))?;
        self.ws.positions.copy_from_host(&positions).map_err(|e| format!("pos: {e}"))?;
        self.ws.slots.copy_from_host(&slot_ids).map_err(|e| format!("slots: {e}"))?;
        self.ws.group_start.copy_from_host(&gstart).map_err(|e| format!("group_start: {e}"))?;
        self.ws.group_slot.copy_from_host(&gslot).map_err(|e| format!("group_slot: {e}"))?;
        let ridx: Vec<i32> = rows.iter().map(|r| *r as i32).collect();
        self.ws.row_idx.copy_from_host(&ridx).map_err(|e| format!("row_idx: {e}"))?;

        // ---- rotary rows (M-RoPE once a sequence has an image) -----------
        for g in &groups {
            let base = self.state.seq_len[g.slot];
            self.mrope_spans[g.slot].retain(|sp| sp.end <= base);
        }
        if !images.is_empty() && mrope_enabled() {
            self.plan_image_rope(rt, tokens, &groups, images)?;
        }
        {
            let seq_len = &self.state.seq_len;
            let pairs = groups.iter().flat_map(|g| (0..g.len).map(move |i| (g.slot, seq_len[g.slot] + i)));
            self.set_rope_rows(&self.ws, pairs)?;
        }

        // ---- host half of the PLE layers -------------------------------
        for l in 0..self.w.layers.len().min(self.max_layers) {
            if self.w.layers[l].ple.is_some() {
                self.ple_host(rt, &groups, tokens, l, t)?;
            }
        }

        // ---- device pass: eager, or captured once and replayed ----------
        let key = GraphKey {
            t,
            ngroups: groups.len(),
            gdn_chunked: gdn_chunked(&groups),
            nrows,
            rec: rt.recording,
            mrope: self.ws.mrope.get(),
        };
        let graphable = rt.graph_max_t > 0
            && t <= rt.graph_max_t
            && images.is_empty()
            && !rt.capture
            && !rt.trace
            && !rt.gpuprof
            && self.max_layers >= self.w.layers.len()
            && self.inject_qsa_dir.is_none()
            && self.inject_qsa_file.is_none()
            && self.inject_router_dir.is_none()
            && !moe_zero_force();
        let mut done = false;
        if graphable {
            if let Some(g) = rt.graphs.get(&key) {
                g.launch(&rt.stream).map_err(|e| format!("graph launch: {e}"))?;
                done = true;
                rt.graph_stats.hits += 1;
            } else if !rt.graph_failed.contains(&key)
                && rt.graph_seen.get(&key).copied().unwrap_or(0) >= 1
                && !rt.store.warming()
                && rt.store.all_resident()
                && self.coded.settled()
            {
                rt.stream.begin_capture().map_err(|e| format!("graph begin: {e}"))?;
                let r = self.device_pass(rt, tokens, images, &groups, t, nrows);
                match (r, rt.stream.end_capture()) {
                    (Ok(_), Ok(g)) => {
                        rt.graph_make_room();
                        g.launch(&rt.stream).map_err(|e| format!("graph launch: {e}"))?;
                        rt.graphs.insert(key.clone(), g);
                        done = true;
                        rt.graph_stats.captures += 1;
                    }
                    (r, g) => {
                        eprintln!(
                            "[tenyak] graph capture for T={t} failed ({}), running it eagerly",
                            match (&r, &g) {
                                (Err(e), _) => e.clone(),
                                (_, Err(e)) => format!("cuda {e}"),
                                _ => String::new(),
                            }
                        );
                        rt.graph_failed.insert(key.clone());
                        rt.graph_stats.capture_failures += 1;
                    }
                }
            } else {
                *rt.graph_seen.entry(key.clone()).or_insert(0) += 1;
                rt.graph_stats.misses_eager += 1;
            }
        } else {
            rt.graph_stats.eager_steps_ungraphable += 1;
        }
        if !done && self.device_pass(rt, tokens, images, &groups, t, nrows)? {
            // stopped early (TENYAK_CHECK=max-layers): the weights it did read still get their coded copy, so a
            // truncated check (decodecheck on 3 layers) exercises the coded kernels too
            rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
            rt.store.release_expert_warmer();
            {
                let slots = self.state.slots;
                let mut ctx = crate::coded::LateCtx {
                    plan: &mut rt.memory_plan,
                    store: &rt.store,
                    state: &self.state,
                    drafter: &self.drafter,
                    slots,
                };
                self.coded.advance(&mut ctx);
            }
            return Ok(Vec::new());
        }
        if self.state.paged && !done {
            let ends: Vec<(usize, usize)> = groups.iter().map(|g| (g.slot, self.state.seq_len[g.slot] + g.len)).collect();
            let qsa_bank_head = self.drafter.qsa_bank();
            let banks: &[&crate::state::KvBank] = match qsa_bank_head {
                Some(h) => &[&self.state.qsa, h],
                None => &[&self.state.qsa],
            };
            for (slot, end) in ends {
                let len = end - self.state.seq_len[slot];
                rt.kv_map_ahead_banks(
                    banks,
                    self.state.slots,
                    self.state.max_len,
                    true,
                    slot,
                    end,
                    len,
                )?;
            }
        }
        rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
        rt.store.release_expert_warmer();
        {
            let slots = self.state.slots;
            let mut ctx = crate::coded::LateCtx {
                plan: &mut rt.memory_plan,
                store: &rt.store,
                state: &self.state,
                drafter: &self.drafter,
                slots,
            };
            self.coded.advance(&mut ctx);
        }

        // ---- host-side bookkeeping -------------------------------------
        for g in &groups {
            self.state.seq_len[g.slot] += g.len;
        }

        let logits_ptr = self.ws.logits.as_ptr() as *const c_void;
        rt.download_bf16_logits_ptr(logits_ptr, nrows * vocab, "logits d2h")
    }

    /// Everything a forward call queues on the stream, from the embedding
    /// gather to the LM head.  Inputs must already be in the workspace (and
    /// the PLE rows in pinned staging); nothing here touches the host, so the
    /// whole pass can be recorded into a CUDA graph.  Returns `true` when
    /// `TENYAK_CHECK=max-layers` stopped it early.
    fn device_pass(
        &mut self,
        rt: &Runtime,
        tokens: &[u32],
        images: &[ImageInput],
        groups: &[Group],
        t: usize,
        nrows: usize,
    ) -> Result<bool, String> {
        let h = self.cfg.hidden_size;
        let hc = self.cfg.hc_count;
        let hdim = hc * h;
        let low = self.cfg.hc_lowrank;
        let eps = self.cfg.rms_norm_eps;
        let vocab = self.cfg.vocab_size;

        // ---- embedding: [T, h] -> [T, hc*h] -----------------------------
        let emb = rt.store.device_ptr(self.w.embed_tokens.data_id())?;
        ops::gather_rows(
            &rt.stream,
            emb as *const c_void,
            self.ws.token_ids.as_ptr() as *const c_void,
            self.ws.emb.as_ptr(),
            t,
            h,
        )
        .map_err(|e| format!("embed: {e}"))?;
        if !images.is_empty() {
            self.splice_images(rt, tokens, images, t, h)?;
        }
        ops::repeat_streams(&rt.stream, self.ws.emb.as_ptr() as *const c_void, self.ws.hidden.as_ptr(), t, h, hc)
            .map_err(|e| format!("repeat: {e}"))?;
        rt.cap("embed_tokens.out", self.ws.emb.as_ptr(), t * h);

        let t0 = std::time::Instant::now();
        rt.mark("embed", &t0);
        let dflash_r0 = if groups.len() == 1 { t.saturating_sub(crate::dflash::WINDOW) } else { 0 };
        // ---- layers ----------------------------------------------------
        let mut gi = 0usize; // DeltaNet layer index
        let mut qi = 0usize; // QSA layer index
        let mut inv_ready = false;
        let hc_inv = self.ws.hc_inv.as_ptr() as *mut f32;
        for l in 0..self.w.layers.len() {
            let lw = self.w.layers[l];
            rt.cap(&format!("layer.{l}.hidden_in"), self.ws.hidden.as_ptr(), t * hdim);

            if lw.ple.is_some() {
                rt.gmark(Stage::Other);
                self.ple_device(rt, groups, l, t, hdim, h, hc)?;
                inv_ready = false;
                rt.gmark(Stage::NgramUpload);
                rt.mark(&format!("layer {l} ple"), &t0);
                rt.cap(&format!("layer.{l}.post_ple"), self.ws.hidden.as_ptr(), t * hdim);
            }

            rt.gmark(Stage::Other);
            hyper_connection(
                &rt.lt, &rt.stream, &rt.store, &lw.attn_hc, self.coded.hc(&lw.attn_hc),
                self.ws.hidden.as_ptr() as *const c_void,
                self.ws.normed.as_ptr(), self.ws.lowrank.as_ptr(), self.ws.mix_w.as_ptr(),
                self.ws.mixed.as_ptr(), self.ws.inj.as_ptr(),
                t, hdim, h, hc, low, eps, hc_inv, inv_ready,
            )?;

            rt.gmark(Stage::HyperConn);
            rt.mark(&format!("layer {l} attn hc"), &t0);
            rt.cap(&format!("hc.{l}.attn_mixed"), self.ws.mixed.as_ptr(), t * h);
            if self.drafter.is_dflash() {
                self.dflash_tap(rt, l, dflash_r0, t)?;
            }
            rt.cap(&format!("hc.{l}.attn_low"), self.ws.lowrank.as_ptr(), t * low);
            if !crate::hc::fused(t, h, hc, low) && !crate::hc::small(t, h, hc, low) {
                rt.cap(&format!("hc.{l}.attn_normed"), self.ws.normed.as_ptr(), t * hdim);
                rt.cap(&format!("hc.{l}.attn_mixw"), self.ws.mix_w.as_ptr(), t * hdim);
            }
            if let Some(gdn) = &lw.gdn {
                let params = self.gdn_params[l].as_ref().unwrap().as_ptr();
                rt.gmark(Stage::Other);
                self.gdn_block(rt, gdn, params, groups, l, gi, t, h)?;
                rt.gmark(Stage::DeltaNet);
                gi += 1;
                rt.mark(&format!("layer {l} gdn"), &t0);
            } else {
                rt.gmark(Stage::Other);
                self.qsa_block(
                    rt,
                    &self.ws,
                    &self.state.qsa_state(qi),
                    lw.qsa.as_ref().unwrap(),
                    &l.to_string(),
                    self.inject_qsa_dir.as_deref(),
                    t,
                    h,
                )?;
                self.record_qsa(rt, qi, t)?;
                qi += 1;
                rt.mark(&format!("layer {l} qsa"), &t0);
            }
            rt.gmark(Stage::Other);
            inv_ready = crate::hc::post(
                &rt.stream,
                self.ws.hidden.as_ptr() as *const c_void,
                self.ws.block_out.as_ptr() as *const c_void,
                self.ws.inj.as_ptr() as *const c_void,
                self.ws.hidden.as_ptr(),
                hc_inv, t, h, hc, low, eps,
            )
            .map_err(|e| format!("attn {e}"))?;
            rt.gmark(Stage::HcPost);
            rt.cap(&format!("layer.{l}.post_attn"), self.ws.hidden.as_ptr(), t * hdim);

            rt.gmark(Stage::Other);
            hyper_connection(
                &rt.lt, &rt.stream, &rt.store, &lw.mlp_hc, self.coded.hc(&lw.mlp_hc),
                self.ws.hidden.as_ptr() as *const c_void,
                self.ws.normed.as_ptr(), self.ws.lowrank.as_ptr(), self.ws.mix_w.as_ptr(),
                self.ws.mixed.as_ptr(), self.ws.inj.as_ptr(),
                t, hdim, h, hc, low, eps, hc_inv, inv_ready,
            )?;

            rt.gmark(Stage::HyperConn);
            rt.mark(&format!("layer {l} mlp hc"), &t0);
            rt.cap(&format!("hc.{l}.mlp_mixed"), self.ws.mixed.as_ptr(), t * h);
            rt.cap(&format!("hc.{l}.mlp_low"), self.ws.lowrank.as_ptr(), t * low);
            rt.gmark(Stage::Other);
            self.moe_block(
                rt,
                &self.ws,
                &lw.moe,
                &l.to_string(),
                self.inject_router_dir.as_deref(),
                t,
                h,
            )?;
            rt.gmark(Stage::Moe);
            rt.cap(&format!("layer.{l}.mlp_out"), self.ws.block_out.as_ptr(), t * h);
            rt.mark(&format!("layer {l} moe"), &t0);
            if self.cfg.is_full_attention(l) {
                rt.cap_i32(&format!("qsa.{l}.topk_indices"), self.ws.idx_out.as_ptr(), t * (self.cfg.indexer_budget + self.cfg.indexer_compress_ratio - 1));
            }
            rt.gmark(Stage::Other);
            inv_ready = crate::hc::post(
                &rt.stream,
                self.ws.hidden.as_ptr() as *const c_void,
                self.ws.block_out.as_ptr() as *const c_void,
                self.ws.inj.as_ptr() as *const c_void,
                self.ws.hidden.as_ptr(),
                hc_inv, t, h, hc, low, eps,
            )
            .map_err(|e| format!("mlp {e}"))?;
            rt.gmark(Stage::HcPost);
            rt.cap(&format!("layer.{l}.hidden_out"), self.ws.hidden.as_ptr(), t * hdim);
            if l + 1 >= self.max_layers {
                rt.mark("stopping early (TENYAK_CHECK=max-layers)", &t0);
                return Ok(true);
            }
        }

        if self.drafter.is_dflash() {
            self.dflash_ctx(rt, dflash_r0, t)?;
        }

        // ---- final mixer + head ----------------------------------------
        hyper_connection(
            &rt.lt, &rt.stream, &rt.store, &self.w.final_hc, self.coded.hc(&self.w.final_hc),
            self.ws.hidden.as_ptr() as *const c_void,
            self.ws.normed.as_ptr(), self.ws.lowrank.as_ptr(), self.ws.mix_w.as_ptr(),
            self.ws.mixed.as_ptr(), self.ws.inj.as_ptr(),
            t, hdim, h, hc, low, eps, hc_inv, inv_ready,
        )?;

        rt.cap("final_hidden_state", self.ws.mixed.as_ptr(), t * h);
        ops::gather_rows(
            &rt.stream,
            self.ws.mixed.as_ptr() as *const c_void,
            self.ws.row_idx.as_ptr() as *const c_void,
            self.ws.logits_in.as_ptr(),
            nrows,
            h,
        )
        .map_err(|e| format!("logits gather: {e}"))?;
        rt.gmark(Stage::Other);
        let head = rt.store.device_ptr(self.w.lm_head.data_id())?;
        self.gemm_w(
            rt,
            self.ws.logits_in.as_ptr() as *const c_void,
            self.w.lm_head.data_id(),
            head as *const c_void,
            self.ws.logits.as_ptr(),
            nrows,
            vocab,
            h,
        )
        .map_err(|e| format!("lm_head: {e}"))?;
        rt.gmark(Stage::LmHead);
        Ok(false)
    }

    pub(crate) fn logits_of_rows(&mut self, rt: &mut Runtime, rows: &[usize], out: &mut Vec<u16>) -> Result<(), String> {
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        out.clear();
        out.resize(rows.len() * vocab, 0);
        if rows.is_empty() {
            return Ok(());
        }
        if let Some(bad) = rows.iter().find(|&&r| r >= self.ws.max_tokens) {
            return Err(format!("logits row {bad} out of range"));
        }
        let head = rt.store.device_ptr(self.w.lm_head.data_id())?;
        let _ = rt.ensure_extra_logits(h, vocab)?;
        let x = rt.extra_logits.as_ref().expect("allocated above");
        for (c, chunk) in rows.chunks(EXTRA_LOGITS_ROWS).enumerate() {
            let n = chunk.len();
            let idx: Vec<i32> = chunk.iter().map(|&r| r as i32).collect();
            x.idx.copy_from_host(&idx).map_err(|e| format!("prompt logits rows: {e}"))?;
            ops::gather_rows(&rt.stream, self.ws.mixed.as_ptr() as *const c_void, x.idx.as_ptr() as *const c_void, x.input.as_ptr(), n, h)
                .map_err(|e| format!("prompt logits gather: {e}"))?;
            rt.lt
                .gemm_bf16_raw(&rt.stream, x.input.as_ptr() as *const c_void, head as *const c_void, x.out.as_ptr(), n, vocab, h)
                .map_err(|e| format!("prompt lm_head: {e}"))?;
            rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
            let base = c * EXTRA_LOGITS_ROWS * vocab;
            x.out.copy_to_host(&mut out[base..base + n * vocab]).map_err(|e| format!("prompt logits d2h: {e}"))?;
        }
        Ok(())
    }

    // ------------------------------------------------------------ blocks

    /// Host half of a PLE layer: hash the n-gram ids and gather their rows
    /// into this layer's pinned staging.  Advances the slots' n-gram contexts.
    fn ple_host(&mut self, rt: &Runtime, groups: &[Group], tokens: &[u32], layer: usize, t: usize) -> Result<(), String> {
        let cfg = &self.cfg;
        let hasher = self.hashers[layer].as_ref().ok_or("no hasher")?;
        let table = rt.store.ngram.as_ref().ok_or("no n-gram table")?;
        let heads = hasher.ngram_heads;
        let row_bytes = table.row_bytes;

        let t_hash = std::time::Instant::now();
        let mut rows = Vec::with_capacity(t * heads);
        for g in groups {
            let ctx = self.state.ngram_ctx[g.slot].clone();
            let ids: Vec<u64> = tokens[g.start..g.start + g.len]
                .iter()
                .map(|x| *x as u64)
                .collect();
            hasher.rows(&ctx, &ids, &mut rows);
            self.state.ngram_ctx[g.slot] = hasher.next_context(&ctx, &ids);
        }
        if !rt.gpuprof {
            rt.prof(Stage::NgramHash, t_hash.elapsed());
        }

        let nbytes = t * heads * row_bytes;
        let ple_idx = cfg.ple_index_for_layer(layer).ok_or("not a PLE layer")?;
        let stage = unsafe { (self.pinned.host_ptr() as *mut u8).add(ple_idx * self.pinned_stride) };
        let dst = unsafe { std::slice::from_raw_parts_mut(stage, nbytes) };
        let t_gather = std::time::Instant::now();
        rt.store.gather_ngram_rows(&rows, dst)?;
        if !rt.gpuprof {
            rt.prof(Stage::NgramGather, t_gather.elapsed());
        }
        Ok(())
    }

    /// Device half of a PLE layer: upload the staged rows and apply the layer.
    fn ple_device(&self, rt: &Runtime, groups: &[Group], layer: usize, t: usize, hdim: usize, h: usize, hc: usize) -> Result<(), String> {
        let cfg = &self.cfg;
        let pe = cfg.ple_embed_dim();
        let hasher = self.hashers[layer].as_ref().ok_or("no hasher")?;
        let table = rt.store.ngram.as_ref().ok_or("no n-gram table")?;
        let nbytes = t * hasher.ngram_heads * table.row_bytes;
        let ple_idx = cfg.ple_index_for_layer(layer).ok_or("not a PLE layer")?;
        let stage = unsafe { (self.pinned.host_ptr() as *mut u8).add(ple_idx * self.pinned_stride) };
        let emb: *const c_void = if t <= PLE_MAPPED_MAX_T {
            unsafe { (self.pinned.device_ptr() as *const u8).add(ple_idx * self.pinned_stride) as *const c_void }
        } else {
            let t_up = std::time::Instant::now();
            tenyak_cuda::memcpy_async(
                self.ws.ple_emb.as_ptr(),
                stage as *const c_void,
                nbytes,
                MEMCPY_HOST_TO_DEVICE,
                &rt.stream,
            )
            .map_err(|e| format!("ple emb: {e}"))?;
            if !rt.gpuprof {
                rt.prof(Stage::NgramUpload, t_up.elapsed());
            }
            self.ws.ple_emb.as_ptr() as *const c_void
        };

        let ple = self.w.layers[layer].ple.unwrap();
        let w_key = rt.store.device_ptr(ple.key_proj.data_id())?;
        let w_val = rt.store.device_ptr(ple.value_proj.data_id())?;
        let w_nk = rt.store.device_ptr(ple.norm_key)?;
        let w_nq = rt.store.device_ptr(ple.norm_query)?;
        let w_nc = rt.store.device_ptr(ple.norm_conv)?;
        let w_conv = rt.store.device_ptr(ple.conv)?;
        let s = &rt.stream;

        self.gemm_w(rt, emb, ple.key_proj.data_id(), w_key as *const c_void, self.ws.ple_key.as_ptr(), t, hdim, pe)
            .map_err(|e| format!("ple key: {e}"))?;
        self.gemm_w(rt, emb, ple.value_proj.data_id(), w_val as *const c_void, self.ws.ple_val.as_ptr(), t, h, pe)
            .map_err(|e| format!("ple value: {e}"))?;
        ops::rmsnorm_grouped(s, self.ws.ple_key.as_ptr() as *const c_void, w_nk as *const c_void, self.ws.ple_key.as_ptr(), t, hdim, h, cfg.rms_norm_eps)
            .map_err(|e| format!("ple norm_key: {e}"))?;
        ops::rmsnorm_grouped(s, self.ws.hidden.as_ptr() as *const c_void, w_nq as *const c_void, self.ws.normed.as_ptr(), t, hdim, h, cfg.rms_norm_eps)
            .map_err(|e| format!("ple norm_query: {e}"))?;
        ops::ple_gate(
            s,
            self.ws.ple_key.as_ptr() as *const c_void,
            self.ws.normed.as_ptr() as *const c_void,
            self.ws.ple_val.as_ptr() as *const c_void,
            self.ws.ple_gated.as_ptr(),
            t, hc, h,
        )
        .map_err(|e| format!("ple gate: {e}"))?;
        ops::rmsnorm_grouped(s, self.ws.ple_gated.as_ptr() as *const c_void, w_nc as *const c_void, self.ws.ple_gated_n.as_ptr(), t, hdim, h, cfg.rms_norm_eps)
            .map_err(|e| format!("ple norm_conv: {e}"))?;
        self.record_ple(rt, ple_idx, t)?;

        ops::causal_conv1d_dilated_slots(
            s,
            self.ws.ple_gated_n.as_ptr() as *const c_void,
            w_conv as *const c_void,
            self.state.ple_conv_layer(ple_idx),
            self.ws.group_start.as_ptr() as *const i32,
            self.ws.group_slot.as_ptr() as *const i32,
            self.ws.ple_conv_out.as_ptr(),
            t, hdim, cfg.ple_conv_kernel_size, cfg.ngram_size, true,
            groups.len(),
        )
        .map_err(|e| format!("ple conv: {e}"))?;
        ops::add(s, self.ws.ple_gated.as_ptr() as *const c_void, self.ws.ple_conv_out.as_ptr() as *const c_void, self.ws.ple_gated.as_ptr(), t * hdim)
            .map_err(|e| format!("ple add: {e}"))?;
        ops::add(s, self.ws.hidden.as_ptr() as *const c_void, self.ws.ple_gated.as_ptr() as *const c_void, self.ws.hidden.as_ptr(), t * hdim)
            .map_err(|e| format!("ple residual: {e}"))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn gdn_block(&self, rt: &Runtime, gdn: &GdnWeights, params: *mut c_void, groups: &[Group], l: usize, gi: usize, t: usize, h: usize) -> Result<(), String> {
        let cfg = &self.cfg;
        let s = &rt.stream;
        let hv = cfg.linear_num_value_heads;
        let hk = cfg.linear_num_key_heads;
        let dk = cfg.linear_key_head_dim;
        let dv = cfg.linear_value_head_dim;
        let key_dim = dk * hk;
        let val_dim = dv * hv;
        let conv_dim = key_dim * 2 + val_dim;

        let wqkv = rt.store.device_ptr(gdn.in_proj_qkv.data_id())?;
        let wz = rt.store.device_ptr(gdn.in_proj_z.data_id())?;
        let wb = rt.store.device_ptr(gdn.in_proj_b.data_id())?;
        let wa = rt.store.device_ptr(gdn.in_proj_a.data_id())?;
        let wconv = rt.store.device_ptr(gdn.conv)?;
        let wnorm = rt.store.device_ptr(gdn.norm)?;
        let wout = rt.store.device_ptr(gdn.out_proj.data_id())?;

        self.gemm_w(rt, self.ws.mixed.as_ptr() as *const c_void, gdn.in_proj_qkv.data_id(), wqkv as *const c_void, self.ws.qkv.as_ptr(), t, conv_dim, h)
            .map_err(|e| format!("qkv: {e}"))?;
        self.gemm_w(rt, self.ws.mixed.as_ptr() as *const c_void, gdn.in_proj_z.data_id(), wz as *const c_void, self.ws.z.as_ptr(), t, val_dim, h)
            .map_err(|e| format!("z: {e}"))?;
        rt.lt.gemm_bf16_raw(s, self.ws.mixed.as_ptr() as *const c_void, wb as *const c_void, self.ws.b.as_ptr(), t, hv, h)
            .map_err(|e| format!("b: {e}"))?;
        rt.lt.gemm_bf16_raw(s, self.ws.mixed.as_ptr() as *const c_void, wa as *const c_void, self.ws.a.as_ptr(), t, hv, h)
            .map_err(|e| format!("a: {e}"))?;
        self.record_gdn(rt, gi, t)?;

        rt.cap(&format!("deltanet.{l}.qkv"), self.ws.qkv.as_ptr(), t * conv_dim);
        rt.cap(&format!("deltanet.{l}.z"), self.ws.z.as_ptr(), t * val_dim);
        rt.cap(&format!("deltanet.{l}.b"), self.ws.b.as_ptr(), t * hv);
        rt.cap(&format!("deltanet.{l}.a"), self.ws.a.as_ptr(), t * hv);

        let conv_state = self.state.gdn_conv_layer(gi);
        ops::conv1d_split3(
            s,
            self.ws.qkv.as_ptr() as *const c_void,
            wconv as *const c_void,
            conv_state,
            self.ws.group_start.as_ptr() as *const i32,
            self.ws.group_slot.as_ptr() as *const i32,
            self.ws.gdn_q.as_ptr(),
            self.ws.gdn_k.as_ptr(),
            self.ws.gdn_v.as_ptr(),
            t, key_dim, key_dim, val_dim, cfg.linear_conv_kernel_dim, true,
            groups.len(),
        )
        .map_err(|e| format!("gdn conv: {e}"))?;
        if rt.capture {
            let (q, k, v) = (
                rt.download_bf16(self.ws.gdn_q.as_ptr(), t * key_dim),
                rt.download_bf16(self.ws.gdn_k.as_ptr(), t * key_dim),
                rt.download_bf16(self.ws.gdn_v.as_ptr(), t * val_dim),
            );
            let mut cat = Vec::with_capacity(t * conv_dim);
            for r in 0..t {
                cat.extend_from_slice(&q[r * key_dim..(r + 1) * key_dim]);
                cat.extend_from_slice(&k[r * key_dim..(r + 1) * key_dim]);
                cat.extend_from_slice(&v[r * val_dim..(r + 1) * val_dim]);
            }
            rt.captures.borrow_mut().push((format!("deltanet.{l}.conv"), cat));
        }
        rt.cap(&format!("deltanet.{l}.q"), self.ws.gdn_q.as_ptr(), t * key_dim);
        rt.cap(&format!("deltanet.{l}.k"), self.ws.gdn_k.as_ptr(), t * key_dim);
        rt.cap(&format!("deltanet.{l}.v"), self.ws.gdn_v.as_ptr(), t * val_dim);

        let state_ptr = self.state.gdn_state_layer(gi);
        let a_log = params as *const f32;
        let dt_bias = unsafe { (params as *const f32).add(hv) };
        let slot_ptr = self.ws.slots.as_ptr() as *const i32;

        let chunked = gdn_chunked(groups);
        let snap: *mut f32 = if rt.recording {
            let snap_buf = rt
                .snap_buf
                .as_ref()
                .ok_or("a recording forward must be short sequences with a snapshot each")?;
            if chunked || groups.len() * rt.snap_seg > snap_buf.bytes() {
                return Err("a recording forward must be short sequences with a snapshot each".into());
            }
            unsafe { snap_buf.as_ptr().add(gi * self.state.gdn_state_bytes()) as *mut f32 }
        } else {
            std::ptr::null_mut()
        };
        if !chunked {
            kernels::gdn_recurrent_snap(
                s,
                self.ws.gdn_q.as_ptr() as *const c_void,
                self.ws.gdn_k.as_ptr() as *const c_void,
                self.ws.gdn_v.as_ptr() as *const c_void,
                self.ws.a.as_ptr() as *const c_void,
                self.ws.b.as_ptr() as *const c_void,
                a_log, dt_bias, slot_ptr, state_ptr,
                self.ws.core.as_ptr(),
                snap,
                rt.snap_seg / 4,
                self.gdn_ws.as_ptr(), self.gdn_ws.bytes(),
                t, hk, hv, dk, dv,
            )
            .map_err(|e| format!("gdn recurrent: {e}"))?;
        } else {
            kernels::gdn_chunk(
                s,
                self.ws.gdn_q.as_ptr() as *const c_void,
                self.ws.gdn_k.as_ptr() as *const c_void,
                self.ws.gdn_v.as_ptr() as *const c_void,
                self.ws.a.as_ptr() as *const c_void,
                self.ws.b.as_ptr() as *const c_void,
                a_log, dt_bias, slot_ptr, state_ptr,
                self.ws.core.as_ptr(),
                self.gdn_ws.as_ptr(), self.gdn_ws.bytes(),
                t, hk, hv, dk, dv, gdn_chunk_rows() as usize,
            )
            .map_err(|e| format!("gdn chunk: {e}"))?;
        }

        let cap_slot = groups[0].slot;
        rt.cap(
            &format!("deltanet.{l}.conv_state"),
            self.state.gdn_conv(gi, cap_slot),
            conv_dim * (cfg.linear_conv_kernel_dim - 1),
        );
        rt.cap_f32(
            &format!("deltanet.{l}.recurrent_state"),
            self.state.gdn_state(gi, cap_slot) as *mut c_void,
            hv * dk * dv,
        );
        rt.cap(&format!("deltanet.{l}.core"), self.ws.core.as_ptr(), t * val_dim);
        rt.cap(&format!("deltanet.{l}.gate"), self.ws.z.as_ptr(), t * val_dim);

        ops::norm_gated(
            s,
            self.ws.core.as_ptr() as *const c_void,
            wnorm as *const c_void,
            self.ws.z.as_ptr() as *const c_void,
            self.ws.core.as_ptr(),
            t * hv, dv, cfg.rms_norm_eps, self.gate_act,
        )
        .map_err(|e| format!("gdn norm: {e}"))?;
        rt.cap(&format!("deltanet.{l}.norm_out"), self.ws.core.as_ptr(), t * val_dim);

        self.gemm_w(rt, self.ws.core.as_ptr() as *const c_void, gdn.out_proj.data_id(), wout as *const c_void, self.ws.block_out.as_ptr(), t, h, val_dim)
            .map_err(|e| format!("gdn out: {e}"))?;
        rt.cap(&format!("deltanet.{l}.out"), self.ws.block_out.as_ptr(), t * h);
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn qsa_block(
        &self,
        rt: &Runtime,
        ws: &Qwen4Workspace,
        st: &QsaState,
        qsa: &QsaWeights,
        tag: &str,
        inject: Option<&str>,
        t: usize,
        h: usize,
    ) -> Result<(), String> {
        let cfg = &self.cfg;
        let s = &rt.stream;
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim();
        let rd = cfg.rotary_dim();
        let idx_h = cfg.indexer_n_heads.ok_or("indexer_n_heads missing")?;
        let idx_kv = cfg.indexer_kv_heads;
        let idx_d = cfg.indexer_head_dim;
        let budget = cfg.indexer_budget;
        let ratio = cfg.indexer_compress_ratio;
        let width = budget + ratio - 1;

        let wq = rt.store.device_ptr(qsa.q_proj.data_id())?;
        let wk = rt.store.device_ptr(qsa.k_proj.data_id())?;
        let wv = rt.store.device_ptr(qsa.v_proj.data_id())?;
        let wo = rt.store.device_ptr(qsa.o_proj.data_id())?;
        let wqn = rt.store.device_ptr(qsa.q_norm)?;
        let wkn = rt.store.device_ptr(qsa.k_norm)?;
        let widx = rt.store.device_ptr(qsa.index_qk_proj.data_id())?;
        let wiq = rt.store.device_ptr(qsa.index_q_norm)?;
        let wik = rt.store.device_ptr(qsa.index_k_norm)?;

        self.gemm_w(rt, ws.mixed.as_ptr() as *const c_void, qsa.q_proj.data_id(), wq as *const c_void, ws.q.as_ptr(), t, nh * hd * 2, h)
            .map_err(|e| format!("q_proj: {e}"))?;
        rt.lt.gemm_bf16_raw(s, ws.mixed.as_ptr() as *const c_void, wk as *const c_void, ws.k.as_ptr(), t, nkv * hd, h)
            .map_err(|e| format!("k_proj: {e}"))?;
        rt.lt.gemm_bf16_raw(s, ws.mixed.as_ptr() as *const c_void, wv as *const c_void, ws.v.as_ptr(), t, nkv * hd, h)
            .map_err(|e| format!("v_proj: {e}"))?;
        kernels::qsa_q_prep(
            s, ws.q.as_ptr() as *const c_void, wqn as *const c_void, ws.attn.as_ptr(),
            self.rope.cos.as_ptr() as *const f32, self.rope.sin.as_ptr() as *const f32,
            ws.rope_rows(), t, nh, hd, rd, cfg.rms_norm_eps,
        )
        .map_err(|e| format!("q prep: {e}"))?;
        kernels::qsa_norm_heads(s, ws.k.as_ptr() as *const c_void, wkn as *const c_void, ws.k.as_ptr(), t, nkv, hd, cfg.rms_norm_eps)
            .map_err(|e| format!("k_norm: {e}"))?;
        kernels::qsa_rope_qk(
            s, ws.attn.as_ptr(), ws.k.as_ptr(),
            self.rope.cos.as_ptr() as *const f32, self.rope.sin.as_ptr() as *const f32,
            ws.rope_rows(), t, 0, nkv, hd, rd,
        )
        .map_err(|e| format!("rope: {e}"))?;

        let tq = std::time::Instant::now();
        rt.mark("qsa qkv+norm+rope", &tq);
        rt.lt
            .gemm_bf16_raw(s, ws.mixed.as_ptr() as *const c_void, widx as *const c_void, ws.idx_qk.as_ptr(), t, (idx_h + idx_kv) * idx_d, h)
            .map_err(|e| format!("index_qk: {e}"))?;
        rt.mark("qsa index_qk", &tq);
        rt.cap(
            &format!("qsa.{tag}.idx_qk"),
            ws.idx_qk.as_ptr(),
            t * (idx_h + idx_kv) * idx_d,
        );

        let slots = self.state.slots;
        let max_groups = self.state.max_groups;
        let inject_path: Option<String> = match (inject, &self.inject_qsa_file) {
            (Some(dir), _) => Some(format!("{dir}/qsa.{tag}.i32")),
            (None, Some(p)) => Some(p.clone()),
            (None, None) => None,
        };
        if let Some(path) = &inject_path {
            let bytes = std::fs::read(path).map_err(|e| format!("indexer injection {path}: {e}"))?;
            let want = t * width * 4;
            if bytes.len() != want {
                return Err(format!(
                    "indexer injection {path}: {} bytes, expected {want} (T={t}, width={width})",
                    bytes.len()
                ));
            }
            ws.idx_out.copy_from_host(&bytes).map_err(|e| format!("idx inject: {e}"))?;
        } else {
            let t_idx = std::time::Instant::now();
            rt.gmark(Stage::Other);
            kernels::qsa_indexer(
                s,
                ws.idx_qk.as_ptr() as *const c_void,
                wiq as *const c_void,
                wik as *const c_void,
                self.rope.cos.as_ptr() as *const f32,
                self.rope.sin.as_ptr() as *const f32,
                ws.slots.as_ptr() as *const i32,
                ws.positions.as_ptr() as *const i32,
                ws.rope_rows(),
                st.idx_k,
                st.idx_tail,
                st.idx_tail_pos,
                st.idx_tail_len,
                st.idx_ngroups,
                ws.idx_out.as_ptr() as *mut i32,
                self.qsa_ws.as_ptr(), self.qsa_ws.bytes(),
                t, slots, max_groups, idx_h, idx_kv, idx_d, rd, budget, ratio, cfg.rms_norm_eps,
            )
            .map_err(|e| format!("indexer: {e}"))?;
            if !rt.gpuprof {
                rt.prof(Stage::Indexer, t_idx.elapsed());
            }
            rt.gmark(Stage::Indexer);
        }
        rt.mark(
            if inject_path.is_some() { "qsa indexer (injected)" } else { "qsa indexer" },
            &tq,
        );

        let t_attn = std::time::Instant::now();
        let gate = unsafe { (ws.q.as_ptr() as *const u16).add(hd) } as *const c_void;
        kernels::qsa_attention_gated_kv(
            s,
            ws.attn.as_ptr() as *const c_void,
            ws.k.as_ptr() as *const c_void,
            ws.v.as_ptr() as *const c_void,
            ws.idx_out.as_ptr() as *const i32,
            st.kv_k,
            st.kv_v,
            ws.slots.as_ptr() as *const i32,
            ws.positions.as_ptr() as *const i32,
            st.kv_len,
            ws.attn.as_ptr(),
            t, slots, self.state.max_len, nh, nkv, hd, width,
            gate, 2 * hd,
            st.kv_dtype, st.kv_slot,
            self.qsa_ws.as_ptr(), self.qsa_ws.bytes(),
        )
        .map_err(|e| format!("attention: {e}"))?;
        if !rt.gpuprof {
            rt.prof(Stage::QsaAttention, t_attn.elapsed());
        }
        rt.gmark(Stage::QsaAttention);
        rt.mark("qsa attention", &tq);

        if st.kv_dtype == KvDtype::Bf16 {
            let per_slot = self.state.kv_rows(rt.cap_slot).min(self.state.max_len) * nkv * hd;
            let slot_off = |p: *mut c_void| unsafe { (p as *mut u8).add(rt.cap_slot * per_slot * 2) as *mut c_void };
            rt.cap(&format!("qsa.{tag}.keys"), slot_off(st.kv_k), per_slot);
            rt.cap(&format!("qsa.{tag}.values"), slot_off(st.kv_v), per_slot);
        }

        self.gemm_w(rt, ws.attn.as_ptr() as *const c_void, qsa.o_proj.data_id(), wo as *const c_void, ws.block_out.as_ptr(), t, h, nh * hd)
            .map_err(|e| format!("o_proj: {e}"))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn moe_block(
        &self,
        rt: &Runtime,
        ws: &Qwen4Workspace,
        moe: &Qwen4MoeWeights,
        tag: &str,
        inject: Option<&str>,
        t: usize,
        h: usize,
    ) -> Result<(), String> {
        let cfg = &self.cfg;
        let s = &rt.stream;
        let e = cfg.num_experts;
        let k = cfg.num_experts_per_tok;
        let i = cfg.moe_intermediate_size;
        let si = cfg.shared_expert_intermediate_size;

        let wr = rt.store.device_ptr(moe.router.data_id())?;
        let wgu = rt.store.base_ptr(moe.gate_up_proj.data_id())?;
        let wd = rt.store.base_ptr(moe.down_proj.data_id())?;
        let wsg = rt.store.device_ptr(moe.shared_gate_proj.data_id())?;
        let wsu = rt.store.device_ptr(moe.shared_up_proj.data_id())?;
        let wsd = rt.store.device_ptr(moe.shared_down_proj.data_id())?;
        let wgate = rt.store.device_ptr(moe.shared_gate.data_id())?;
        let fp8 = match expert_scale_pair(moe.gate_up_proj, moe.down_proj)
            .map_err(|e| format!("moe.{tag}: {e}"))?
        {
            None => None,
            Some((gate_up_scale, down_scale)) => Some(kernels::Fp8Scales {
                gate_up: rt.store.device_ptr(gate_up_scale)? as *const f32,
                down: rt.store.device_ptr(down_scale)? as *const f32,
            }),
        };

        rt.lt
            .gemm_bf16_raw(s, ws.mixed.as_ptr() as *const c_void, wr as *const c_void, ws.router_logits.as_ptr(), t, e, h)
            .map_err(|e| format!("router: {e}"))?;

        let router_dir = inject.map(|d| d.to_string());
        if let Some(dir) = &router_dir {
            let ipath = format!("{dir}/router.{tag}.idx.i32");
            let wpath = format!("{dir}/router.{tag}.w.bf16");
            let idx = std::fs::read(&ipath).map_err(|er| format!("{ipath}: {er}"))?;
            let wts = std::fs::read(&wpath).map_err(|er| format!("{wpath}: {er}"))?;
            if idx.len() != t * k * 4 || wts.len() != t * k * 2 {
                return Err(format!(
                    "router injection layer {tag}: idx {} bytes (want {}), w {} bytes (want {})",
                    idx.len(),
                    t * k * 4,
                    wts.len(),
                    t * k * 2
                ));
            }
            ws.route_idx.copy_from_host(&idx).map_err(|er| format!("route_idx inject: {er}"))?;
            ws.route_w_bf16.copy_from_host(&wts).map_err(|er| format!("route_w inject: {er}"))?;
        } else {
            kernels::moe_route(
                s,
                ws.router_logits.as_ptr() as *const c_void,
                ws.route_w.as_ptr() as *mut f32,
                ws.route_w_bf16.as_ptr(),
                ws.route_idx.as_ptr() as *mut i32,
                t, e, k, cfg.norm_topk_prob,
            )
            .map_err(|e| format!("route: {e}"))?;
        }
        if !(rt.store.is_resident(moe.gate_up_proj.data_id())
            && rt.store.is_resident(moe.down_proj.data_id()))
        {
            let mut idx = vec![0i32; t * k];
            ws.route_idx.copy_to_host(&mut idx).map_err(|e| format!("route_idx d2h: {e}"))?;
            let mut used = vec![false; e];
            for &x in &idx {
                if x >= 0 && (x as usize) < e {
                    used[x as usize] = true;
                }
            }
            let which: Vec<usize> = (0..e).filter(|&x| used[x]).collect();
            rt.store.ensure_slices(moe.gate_up_proj.data_id(), &which)?;
            rt.store.ensure_slices(moe.down_proj.data_id(), &which)?;
        }
        if t <= moe_decode_max_t() && kernels::moe_decode_ok(t, k, h, i, si)
            && kernels::moe_decode_workspace_bytes(t, k, i, si) <= self.moe_ws.bytes()
        {
            let (dbg_e, dbg_s) = if rt.capture {
                (ws.expert_out.as_ptr(), ws.sh_out.as_ptr())
            } else {
                (std::ptr::null_mut(), std::ptr::null_mut())
            };
            match fp8 {
                None => kernels::moe_decode(
                    s,
                    ws.mixed.as_ptr() as *const c_void,
                    ws.route_idx.as_ptr() as *const i32,
                    ws.route_w_bf16.as_ptr() as *const c_void,
                    wgu as *const c_void,
                    wd as *const c_void,
                    wsg as *const c_void,
                    wsu as *const c_void,
                    wsd as *const c_void,
                    wgate as *const c_void,
                    ws.block_out.as_ptr(),
                    dbg_e,
                    dbg_s,
                    self.moe_ws.as_ptr(),
                    self.moe_ws.bytes(),
                    t, k, h, i, si,
                ),
                Some(sc) => kernels::moe_decode_fp8(
                    s,
                    ws.mixed.as_ptr() as *const c_void,
                    ws.route_idx.as_ptr() as *const i32,
                    ws.route_w_bf16.as_ptr() as *const c_void,
                    wgu as *const c_void,
                    wd as *const c_void,
                    sc,
                    wsg as *const c_void,
                    wsu as *const c_void,
                    wsd as *const c_void,
                    wgate as *const c_void,
                    ws.block_out.as_ptr(),
                    dbg_e,
                    dbg_s,
                    self.moe_ws.as_ptr(),
                    self.moe_ws.bytes(),
                    t, k, h, i, si,
                ),
            }
            .map_err(|e| format!("moe decode: {e}"))?;
            rt.cap(&format!("moe.{tag}.experts"), ws.expert_out.as_ptr(), t * h);
            rt.cap(&format!("router.{tag}.logits"), ws.router_logits.as_ptr(), t * cfg.num_experts);
            rt.cap_i32(&format!("router.{tag}.topk_indices"), ws.route_idx.as_ptr(), t * cfg.num_experts_per_tok);
            rt.cap(&format!("router.{tag}.topk_weights"), ws.route_w_bf16.as_ptr(), t * cfg.num_experts_per_tok);
            rt.cap(&format!("moe.{tag}.shared_expert"), ws.sh_out.as_ptr(), t * h);
            return Ok(());
        }
        if moe_zero_force() {
            tenyak_cuda::memset(self.moe_ws.as_ptr(), 0, self.moe_ws.bytes())
                .map_err(|e| format!("zero moe_ws: {e}"))?;
        }
        rt.lt
            .gemm_bf16_raw(s, ws.mixed.as_ptr() as *const c_void, wsg as *const c_void, ws.sh_gate.as_ptr(), t, si, h)
            .map_err(|e| format!("shared gate: {e}"))?;
        rt.lt
            .gemm_bf16_raw(s, ws.mixed.as_ptr() as *const c_void, wsu as *const c_void, ws.sh_up.as_ptr(), t, si, h)
            .map_err(|e| format!("shared up: {e}"))?;
        ops::silu_mul(
            s,
            ws.sh_gate.as_ptr() as *const c_void,
            ws.sh_up.as_ptr() as *const c_void,
            ws.sh_gate.as_ptr(),
            t * si,
        )
        .map_err(|e| format!("shared silu: {e}"))?;
        rt.lt
            .gemm_bf16_raw(s, ws.sh_gate.as_ptr() as *const c_void, wsd as *const c_void, ws.sh_out.as_ptr(), t, h, si)
            .map_err(|e| format!("shared down: {e}"))?;
        rt.lt
            .gemm_bf16_raw(s, ws.mixed.as_ptr() as *const c_void, wgate as *const c_void, ws.sh_gate_sig.as_ptr(), t, 1, h)
            .map_err(|e| format!("shared expert gate: {e}"))?;
        rt.cap(&format!("moe.{tag}.shared_expert"), ws.sh_out.as_ptr(), t * h);

        let dbg_e = if rt.capture { ws.expert_out.as_ptr() } else { std::ptr::null_mut() };
        match fp8 {
            None => kernels::moe_experts_shared(
                s,
                ws.mixed.as_ptr() as *const c_void,
                ws.route_w_bf16.as_ptr() as *const c_void,
                ws.route_idx.as_ptr() as *const i32,
                wgu as *const c_void,
                wd as *const c_void,
                ws.block_out.as_ptr(),
                self.moe_ws.as_ptr(), self.moe_ws.bytes(),
                t, e, k, h, i,
                ws.sh_out.as_ptr() as *const c_void,
                ws.sh_gate_sig.as_ptr() as *const c_void,
                dbg_e,
            ),
            Some(sc) => kernels::moe_experts_fp8(
                s,
                ws.mixed.as_ptr() as *const c_void,
                ws.route_w_bf16.as_ptr() as *const c_void,
                ws.route_idx.as_ptr() as *const i32,
                wgu as *const c_void,
                wd as *const c_void,
                sc,
                ws.block_out.as_ptr(),
                self.moe_ws.as_ptr(), self.moe_ws.bytes(),
                t, e, k, h, i,
                ws.sh_out.as_ptr() as *const c_void,
                ws.sh_gate_sig.as_ptr() as *const c_void,
                dbg_e,
            ),
        }
        .map_err(|e| format!("experts: {e}"))?;

        rt.cap(&format!("moe.{tag}.experts"), ws.expert_out.as_ptr(), t * h);
        rt.cap(
            &format!("router.{tag}.logits"),
            ws.router_logits.as_ptr(),
            t * cfg.num_experts,
        );
        rt.cap_i32(
            &format!("router.{tag}.topk_indices"),
            ws.route_idx.as_ptr(),
            t * cfg.num_experts_per_tok,
        );
        rt.cap(
            &format!("router.{tag}.topk_weights"),
            ws.route_w_bf16.as_ptr(),
            t * cfg.num_experts_per_tok,
        );
        Ok(())
    }
}

/// One sequence's part of a replay (see [`Qwen4Runner::replay_multi`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct ReplaySeg {
    pub slot: usize,
    /// Position of the first replayed row.
    pub pos0: usize,
    /// Its row in the recorded forward.
    pub r0: usize,
    pub n: usize,
}

/// Speculative verify: recording the stateful ops' inputs, and replaying
/// them on the accepted rows (see [`crate::mtp::SpecRecord`]).
impl Qwen4Runner {
    fn record_rows(&self, rt: &Runtime, dst: *mut c_void, src: *const c_void, row_bytes: usize, t: usize) -> Result<(), String> {
        let rec = self.spec_rec.as_ref().ok_or("recording without a record buffer")?;
        if t > rec.rows {
            return Err(format!("a recorded forward of {t} rows, but the record holds {}", rec.rows));
        }
        tenyak_cuda::memcpy_async(dst, src, t * row_bytes, MEMCPY_DEVICE_TO_DEVICE, &rt.stream)
            .map_err(|e| format!("spec record: {e}"))
    }

    fn record_gdn(&self, rt: &Runtime, gi: usize, t: usize) -> Result<(), String> {
        if !rt.recording {
            return Ok(());
        }
        let rec = self.spec_rec.as_ref().ok_or("recording without a record buffer")?;
        let (qkv, a, b) = rec.gdn(gi);
        self.record_rows(rt, qkv, self.ws.qkv.as_ptr() as *const c_void, rec.conv_dim * 2, t)?;
        self.record_rows(rt, a, self.ws.a.as_ptr() as *const c_void, rec.hv * 2, t)?;
        self.record_rows(rt, b, self.ws.b.as_ptr() as *const c_void, rec.hv * 2, t)
    }

    fn record_qsa(&self, rt: &Runtime, qi: usize, t: usize) -> Result<(), String> {
        if !rt.recording {
            return Ok(());
        }
        let rec = self.spec_rec.as_ref().ok_or("recording without a record buffer")?;
        self.record_rows(rt, rec.qsa(qi), self.ws.idx_qk.as_ptr() as *const c_void, rec.idx_w * 2, t)
    }

    fn record_ple(&self, rt: &Runtime, pi: usize, t: usize) -> Result<(), String> {
        if !rt.recording {
            return Ok(());
        }
        let rec = self.spec_rec.as_ref().ok_or("recording without a record buffer")?;
        self.record_rows(rt, rec.ple(pi), self.ws.ple_gated_n.as_ptr() as *const c_void, rec.hdim * 2, t)
    }

    pub(crate) fn ensure_spec_record(&mut self, rt: &mut Runtime, rows: usize) -> Result<(), String> {
        if self.spec_rec.as_ref().map(|r| r.rows >= rows).unwrap_or(false) {
            return Ok(());
        }
        rt.drop_recording_graphs();
        self.spec_rec = Some(crate::mtp::SpecRecord::new(&self.cfg, rows.max(8))?);
        Ok(())
    }

    pub(crate) fn replay_stateful(&mut self, rt: &Runtime, slot: usize, l0: usize, r0: usize, n: usize) -> Result<(), String> {
        self.replay_multi(rt, &[ReplaySeg { slot, pos0: l0 + r0, r0, n }])
    }

    pub(crate) fn replay_multi(&mut self, rt: &Runtime, segs: &[ReplaySeg]) -> Result<(), String> {
        let segs: Vec<ReplaySeg> = segs.iter().copied().filter(|g| g.n > 0).collect();
        if segs.is_empty() {
            return Ok(());
        }
        let rec = self.spec_rec.as_ref().ok_or("no recorded forward to replay")?;
        for g in &segs {
            if g.r0 + g.n > rec.rows {
                return Err(format!("replay of rows {}..{} but the record holds {}", g.r0, g.r0 + g.n, rec.rows));
            }
            if g.n > GDN_RECURRENT_MAX_ROWS {
                return Err(format!("replay of {} rows: the recurrent kernel takes at most {GDN_RECURRENT_MAX_ROWS}", g.n));
            }
        }
        let n: usize = segs.iter().map(|g| g.n).sum();
        let cfg = &self.cfg;
        let s = &rt.stream;
        s.sync().map_err(|e| format!("sync: {e}"))?;
        let mut positions: Vec<i32> = Vec::with_capacity(n);
        let mut slot_ids: Vec<i32> = Vec::with_capacity(n);
        let mut gstart: Vec<i32> = Vec::with_capacity(segs.len());
        let mut gslot: Vec<i32> = Vec::with_capacity(segs.len());
        for g in &segs {
            gstart.push(positions.len() as i32);
            gslot.push(g.slot as i32);
            positions.extend((g.pos0..g.pos0 + g.n).map(|p| p as i32));
            slot_ids.extend(std::iter::repeat_n(g.slot as i32, g.n));
        }
        let kv_lens: Vec<i32> = segs.iter().map(|g| (g.pos0 + g.n) as i32).collect();
        self.ws.positions.copy_from_host(&positions).map_err(|e| format!("pos: {e}"))?;
        self.ws.slots.copy_from_host(&slot_ids).map_err(|e| format!("slots: {e}"))?;
        self.ws.group_start.copy_from_host(&gstart).map_err(|e| format!("group_start: {e}"))?;
        self.ws.group_slot.copy_from_host(&gslot).map_err(|e| format!("group_slot: {e}"))?;
        self.set_rope_rows(&self.ws, segs.iter().flat_map(|g| (g.pos0..g.pos0 + g.n).map(move |p| (g.slot, p))))?;
        let ngroups = segs.len();

        let hv = cfg.linear_num_value_heads;
        let hk = cfg.linear_num_key_heads;
        let dk = cfg.linear_key_head_dim;
        let dv = cfg.linear_value_head_dim;
        let key_dim = dk * hk;
        let val_dim = dv * hv;
        let conv_dim = key_dim * 2 + val_dim;
        let hdim = cfg.hc_count * cfg.hidden_size;
        let rd = cfg.rotary_dim();
        let idx_h = cfg.indexer_n_heads.ok_or("indexer_n_heads missing")?;
        let idx_kv = cfg.indexer_kv_heads;
        let idx_d = cfg.indexer_head_dim;
        let budget = cfg.indexer_budget;
        let ratio = cfg.indexer_compress_ratio;
        let slots = self.state.slots;
        let max_groups = self.state.max_groups;

        let copy = |dst: *mut c_void, src: *mut c_void, row_bytes: usize| -> Result<(), String> {
            let mut at = 0usize;
            for g in &segs {
                let from = unsafe { (src as *const u8).add(g.r0 * row_bytes) } as *const c_void;
                let to = unsafe { (dst as *mut u8).add(at * row_bytes) } as *mut c_void;
                tenyak_cuda::memcpy_async(to, from, g.n * row_bytes, MEMCPY_DEVICE_TO_DEVICE, s)
                    .map_err(|e| format!("replay copy: {e}"))?;
                at += g.n;
            }
            Ok(())
        };

        let (mut gi, mut qi) = (0usize, 0usize);
        for l in 0..self.w.layers.len() {
            let lw = self.w.layers[l];
            if let Some(ple) = lw.ple {
                let pi = cfg.ple_index_for_layer(l).ok_or("not a PLE layer")?;
                let w_conv = rt.store.device_ptr(ple.conv)?;
                copy(self.ws.ple_gated_n.as_ptr(), rec.ple(pi), rec.hdim * 2)?;
                ops::causal_conv1d_dilated_slots(
                    s,
                    self.ws.ple_gated_n.as_ptr() as *const c_void,
                    w_conv as *const c_void,
                    self.state.ple_conv_layer(pi),
                    self.ws.group_start.as_ptr() as *const i32,
                    self.ws.group_slot.as_ptr() as *const i32,
                    self.ws.ple_conv_out.as_ptr(),
                    n, hdim, cfg.ple_conv_kernel_size, cfg.ngram_size, true,
                    ngroups,
                )
                .map_err(|e| format!("replay ple conv: {e}"))?;
            }
            if let Some(gdn) = &lw.gdn {
                let (qkv, a, b) = rec.gdn(gi);
                copy(self.ws.qkv.as_ptr(), qkv, conv_dim * 2)?;
                copy(self.ws.a.as_ptr(), a, hv * 2)?;
                copy(self.ws.b.as_ptr(), b, hv * 2)?;
                let wconv = rt.store.device_ptr(gdn.conv)?;
                ops::conv1d_split3(
                    s,
                    self.ws.qkv.as_ptr() as *const c_void,
                    wconv as *const c_void,
                    self.state.gdn_conv_layer(gi),
                    self.ws.group_start.as_ptr() as *const i32,
                    self.ws.group_slot.as_ptr() as *const i32,
                    self.ws.gdn_q.as_ptr(),
                    self.ws.gdn_k.as_ptr(),
                    self.ws.gdn_v.as_ptr(),
                    n, key_dim, key_dim, val_dim, cfg.linear_conv_kernel_dim, true,
                    ngroups,
                )
                .map_err(|e| format!("replay gdn conv: {e}"))?;
                let params = self.gdn_params[l].as_ref().ok_or("no gdn params")?.as_ptr();
                let a_log = params as *const f32;
                let dt_bias = unsafe { (params as *const f32).add(hv) };
                kernels::gdn_recurrent(
                    s,
                    self.ws.gdn_q.as_ptr() as *const c_void,
                    self.ws.gdn_k.as_ptr() as *const c_void,
                    self.ws.gdn_v.as_ptr() as *const c_void,
                    self.ws.a.as_ptr() as *const c_void,
                    self.ws.b.as_ptr() as *const c_void,
                    a_log, dt_bias, self.ws.slots.as_ptr() as *const i32,
                    self.state.gdn_state_layer(gi),
                    self.ws.core.as_ptr(),
                    self.gdn_ws.as_ptr(), self.gdn_ws.bytes(),
                    n, hk, hv, dk, dv,
                )
                .map_err(|e| format!("replay gdn recurrent: {e}"))?;
                gi += 1;
            } else {
                let qsa = lw.qsa.as_ref().ok_or("no qsa weights")?;
                let wiq = rt.store.device_ptr(qsa.index_q_norm)?;
                let wik = rt.store.device_ptr(qsa.index_k_norm)?;
                let st = self.state.qsa_state(qi);
                copy(self.ws.idx_qk.as_ptr(), rec.qsa(qi), rec.idx_w * 2)?;
                kernels::qsa_indexer(
                    s,
                    self.ws.idx_qk.as_ptr() as *const c_void,
                    wiq as *const c_void,
                    wik as *const c_void,
                    self.rope.cos.as_ptr() as *const f32,
                    self.rope.sin.as_ptr() as *const f32,
                    self.ws.slots.as_ptr() as *const i32,
                    self.ws.positions.as_ptr() as *const i32,
                    self.ws.rope_rows(),
                    st.idx_k,
                    st.idx_tail,
                    st.idx_tail_pos,
                    st.idx_tail_len,
                    st.idx_ngroups,
                    self.ws.idx_out.as_ptr() as *mut i32,
                    self.qsa_ws.as_ptr(), self.qsa_ws.bytes(),
                    n, slots, max_groups, idx_h, idx_kv, idx_d, rd, budget, ratio, cfg.rms_norm_eps,
                )
                .map_err(|e| format!("replay indexer: {e}"))?;
                for (g, kv_len) in segs.iter().zip(&kv_lens) {
                    let p = unsafe { st.kv_len.add(g.slot) } as *mut c_void;
                    tenyak_cuda::memcpy_async(p, kv_len as *const i32 as *const c_void, 4, MEMCPY_HOST_TO_DEVICE, s)
                        .map_err(|e| format!("replay kv_len: {e}"))?;
                }
                qi += 1;
            }
        }
        s.sync().map_err(|e| format!("sync: {e}"))?;
        Ok(())
    }

    pub(crate) fn ngram_ctx_after(&self, ctx: &[u64], tokens: &[u32]) -> Vec<u64> {
        let Some(layer) = (0..self.cfg.num_hidden_layers).find(|&l| self.cfg.ple_index_for_layer(l).is_some()) else {
            return ctx.to_vec();
        };
        let Some(hasher) = self.hashers[layer].as_ref() else { return ctx.to_vec() };
        let ids: Vec<u64> = tokens.iter().map(|x| *x as u64).collect();
        hasher.next_context(ctx, &ids)
    }
}
