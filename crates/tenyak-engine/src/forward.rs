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
    bf16_to_f32, kernels, ops, DeviceBuf, GraphExec, Lt, PinnedBuf, Stream,
    MEMCPY_DEVICE_TO_DEVICE, MEMCPY_HOST_TO_DEVICE,
};
use tenyak_cuda::kernels::KvDtype;
use tenyak_model::{Config, ModelStore, NgramHasher, TextConfig};

use crate::hc::hyper_connection;
use crate::profile::{Profile, Stage};
use crate::rope::RopeTable;
use crate::vision::{splice_image_embeddings_device, Grid, VisionTower};
use crate::state::{QsaState, StatePool};
use crate::weights::{ExpertFormat, GdnWeights, MoeWeights, QsaWeights, Weights};
use crate::workspace::Workspace;

/// Longest DeltaNet segment that still takes the recurrent kernel.
///
/// The chunked kernel pads to C=64 tokens, so above this the padding is a
/// smaller fraction of the work and the chunked path's parallelism wins.  An MTP
/// verify (k+1 rows of one slot) and a plain decode step are both well under it.
const GDN_RECURRENT_MAX_ROWS: usize = 16;

/// Largest row count that takes the fused small-T MoE path (`moe_decode`).
fn moe_decode_max_t() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("TENYAK_MOE_DECODE_MAX_T")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16)
    })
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
    *V.get_or_init(|| std::env::var("TENYAK_MOE_ZERO").as_deref() == Ok("force"))
}

fn mrope_enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("TENYAK_MROPE").as_deref() != Ok("0"))
}

fn mrope_trace() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("TENYAK_MROPE_TRACE").is_some())
}

fn logits_threads() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("TENYAK_LOGITS_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1)
    })
}

/// One sequence's run of rows inside a batched call.
///
/// A batched call lays its tokens out as `[group 0 rows][group 1 rows]...`, and
/// every group belongs to exactly one slot.  `start` is the group's first row
/// and `len` its row count, so `start..start + len` is the group's slice of every
/// per-token buffer.
#[derive(Clone, Copy, Debug)]
pub struct Group {
    pub slot: usize,
    pub start: usize,
    pub len: usize,
}

/// What a captured device pass depends on besides device memory: every kernel
/// argument and launch shape is a function of these (token ids, positions,
/// slots and logits rows are uploaded to fixed buffers before the launch).
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct GraphKey {
    t: usize,
    lens: Vec<usize>,
    nrows: usize,
    /// Whether the pass records its stateful inputs (a speculative verify).
    rec: bool,
    /// Whether the rotary rows come from `rope_pos` (M-RoPE after an image)
    /// rather than the positions: the kernels are given a different pointer.
    mrope: bool,
}

/// One image in a sequence, for M-RoPE: its placeholder rows `start..end`
/// have their own rotary rows, and every text row after it sits at
/// `row + delta_after` (upstream's `get_rope_index`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MropeSpan {
    pub start: usize,
    pub end: usize,
    pub delta_after: i64,
    /// where this image's rows sit in the rotary table's image pool
    pub off: usize,
}

/// One image handed to a forward call.
///
/// `pixel_values` is the image processor's output: one row per patch, each row
/// holding `in_channels * temporal_patch_size * patch_size * patch_size` values
/// in `(channel, temporal, patch_h, patch_w)` order.  `grid` is that image's
/// `(t, h, w)` patch grid.  The engine does not implement the processor; see
/// `crate::vision`'s module docs.
/// How much of a slot's state [`Engine::claim_sequence`] clears.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotReset {
    /// Everything, as [`Engine::new_sequence`] does.
    All,
    /// Only what is not addressed by position (see
    /// [`crate::state::StatePool::reset_slot_state`]).
    State,
    /// Nothing: the slot resumes where it was (a prefix-cache hit).
    Keep,
}

#[derive(Debug, Clone)]
pub struct ImageInput {
    pub pixel_values: Vec<f32>,
    pub grid: Grid,
}

pub struct Engine {
    pub cfg: TextConfig,
    pub store: Arc<ModelStore>,
    pub w: Weights,
    pub stream: Stream,
    pub lt: Rc<Lt>,
    pub rope: RopeTable,
    pub ws: Workspace,
    pub state: StatePool,
    /// Per layer, `Some` on PLE layers.
    hashers: Vec<Option<NgramHasher>>,
    /// Per DeltaNet layer: fp32 `[2 * Hv]`, `A_log` then `dt_bias`.
    gdn_params: Vec<Option<DeviceBuf>>,
    moe_ws: DeviceBuf,
    gdn_ws: DeviceBuf,
    qsa_ws: DeviceBuf,
    pinned: PinnedBuf,
    /// Bytes of `pinned` per PLE layer: each layer's n-gram rows are gathered
    /// before any kernel is launched, so they need separate staging.
    pinned_stride: usize,
    /// Replayable device passes, keyed by the call's shape (see `GraphKey`).
    graphs: HashMap<GraphKey, GraphExec>,
    /// How often each shape ran eagerly; a shape is captured on its second
    /// call, once the first has resolved every cuBLASLt plan, promoted every
    /// weight and sized every lazily allocated workspace.
    graph_seen: HashMap<GraphKey, u32>,
    /// Shapes whose capture failed; they stay eager.
    graph_failed: HashSet<GraphKey>,
    /// `TENYAK_GRAPH_MAX_T`: largest call (in tokens) that is graphed; 0 turns
    /// graphs off.
    graph_max_t: usize,
    /// Activation the DeltaNet gated RMSNorm applies to its gate, from the
    /// config's `output_gate_type` ("sigmoid" for Qwen4-35B-A3B).
    gate_act: ops::GateActivation,
    /// Verification only: when set, `forward` downloads named intermediates.
    /// Debug: sync after each stage and print how long it took.
    trace: bool,
    /// Stage profile, when `TENYAK_PROFILE` is set.  Never synchronises the
    /// stream, so it is safe to leave on inside a benchmark.
    profile: Option<Arc<Profile>>,
    /// `TENYAK_GPUPROF`: synchronise at every stage boundary so the profile
    /// reports real GPU time instead of host launch time.
    gpuprof: bool,
    /// Moving cursor for `gmark`.
    cursor: RefCell<std::time::Instant>,
    /// Debug: stop after this many layers.
    max_layers: usize,
    capture: bool,
    captures: RefCell<Vec<(String, Vec<f32>)>>,
    captures_i: RefCell<Vec<(String, Vec<i64>)>>,
    /// Verification only: replace the indexer's selection with a recording.
    /// `<dir>/qsa.<layer>.i32` per sparse-attention layer.
    inject_qsa_dir: Option<String>,
    /// Same, for a model with a single sparse-attention layer.
    inject_qsa_file: Option<String>,
    /// Verification only: replace the router's decision with a recording,
    /// `<dir>/router.<layer>.idx.i32` + `<dir>/router.<layer>.w.bf16`.
    inject_router_dir: Option<String>,
    /// Verification only: the injection directory for the MTP head's layer.
    pub(crate) inject_mtp_dir: Option<String>,
    /// The slot the current call's captures report on (verification runs one
    /// slot at a time).
    cap_slot: usize,
    /// Active speculative drafter (`None`, MTP head, or DFlash2).
    pub drafter: crate::spec::Drafter,
    /// Pinned host staging for the logits D2H, grown on demand and reused
    /// across calls (issue #35).  Sized for `nrows * vocab` bf16 values.
    pub(crate) logits_stage: tenyak_cuda::PinnedBuf,
    /// Per slot: how many rows the last forward covered.
    pub last_rows: Vec<usize>,
    /// Per slot: the row of the last forward's output where its rows start
    /// (its group's offset in that call's batch).
    pub last_off: Vec<usize>,
    /// M-RoPE: each slot's image spans, in row order.  Empty for a text-only
    /// sequence, whose rotary rows are its positions.
    pub(crate) mrope_spans: Vec<Vec<MropeSpan>>,
    /// First row of the rotary table's image region (`slots * max_len` rows
    /// after the plain table); 0 until [`Engine::enable_vision`].
    img_rope_base: usize,
    /// rows in the image pool after `img_rope_base` (grows on demand)
    img_rope_cap: usize,
    /// The buffer a speculative step's state snapshots are taken in, one
    /// `snap_seg` bytes apart per sequence of the verify.  It is allocated
    /// once (and grown when a verify carries more sequences): `cudaMalloc`/
    /// `cudaFree` of the recurrent state costs more than the copy itself.
    pub(crate) snap_buf: DeviceBuf,
    /// Bytes of one sequence's snapshot in `snap_buf`, rounded to 256.
    pub(crate) snap_seg: usize,
    /// The vision tower, once [`Engine::enable_vision`] has built it.
    pub vision: Option<VisionTower>,
    /// The checkpoint's `vision_config`, kept from `Engine::new`.
    vision_config: Option<tenyak_model::VisionConfig>,
    /// The token id that marks an image placeholder row, from the config's
    /// `image_token_id`.
    pub(crate) image_token_id: Option<u64>,
    /// The token id that marks a video placeholder row (`video_token_id`).  A
    /// video reaches the engine as one [`ImageInput`] of grid `(1, h, w)` per
    /// frame pair, whose placeholder rows carry this id instead.
    pub(crate) video_token_id: Option<u64>,
    /// Scratch for the merged image embeddings, grown on demand.
    vision_out: Option<DeviceBuf>,
    /// Where the speculative steps' wall clock went, when
    /// `reset_spec_timing` has been called.
    pub(crate) spec_timing: Option<crate::mtp::SpecTiming>,
    /// The stateful ops' inputs of the last recorded forward (see
    /// [`crate::mtp::SpecRecord`]), allocated by the first speculative step.
    pub(crate) spec_rec: Option<crate::mtp::SpecRecord>,
    /// Whether the next forward records into `spec_rec`.
    pub(crate) recording: bool,
    /// A speculative step that stops its sequence still rolls back to the
    /// committed rows and syncs the MTP head, so the slot's state is the
    /// state after exactly the fed tokens (the prefix cache resumes from it).
    /// Off: the state is left as the verify left it, the slot being freed.
    pub spec_settle: bool,
    /// Buffers of [`Engine::logits_of_rows`] (prompt logprobs), allocated on
    /// its first use: requests that never ask cost nothing.
    extra_logits: Option<ExtraLogits>,
    /// The pooled KV cache's budget in bytes (`None`: the dense layout, all
    /// of `slots x max_len` allocated up front); see [`crate::kvpool`].
    pub(crate) kv_budget: Option<usize>,
    /// Set by [`Engine::set_kv_budget`] when the new budget is below what is
    /// already mapped, or below the previous budget while a sequence holds a
    /// slot (so `kv_used() + kv_reserved()` may exceed it): the budget
    /// invariants are then not assertable.
    pub(crate) kv_budget_shrunk: bool,
    pub(crate) kv_stats: crate::kvpool::KvStats,
    /// Per slot: how far a call may back pages ahead of what it writes,
    /// while its kernels run (see [`Engine::set_kv_ahead`]).
    pub(crate) kv_ahead: Vec<usize>,
    /// Verification only: an injected failure in [`Engine::copy_prefix_parts`].
    pub(crate) copy_fault: Cell<crate::prefix::CopyFault>,
    pub(crate) copy_fault_calls: Cell<u32>,
    /// Verification only: an injected failure in [`Engine::prefix_restore`].
    pub(crate) restore_fault: Cell<crate::prefix::RestoreFault>,
    pub(crate) restore_fault_calls: Cell<u32>,
}

/// Rows of logits per `lm_head` GEMM in [`Engine::logits_of_rows`].
///
/// Each GEMM reads the whole 1 GB head, so the chunk is large enough that the
/// read is amortised (256 rows: ~4 ms of the head per 256 rows) and small
/// enough to keep the buffers modest (124 MB of bf16 logits).
pub const EXTRA_LOGITS_ROWS: usize = 256;

struct ExtraLogits {
    /// bf16 `[EXTRA_LOGITS_ROWS, hidden]`, the gathered rows.
    input: DeviceBuf,
    /// i32 `[EXTRA_LOGITS_ROWS]`.
    idx: DeviceBuf,
    /// bf16 `[EXTRA_LOGITS_ROWS, vocab]`.
    out: DeviceBuf,
}

impl Drop for Engine {
    /// Background promoters hold the store; stop them so it is freed with
    /// the engine instead of after warm-up finishes.
    fn drop(&mut self) {
        self.store.stop_warmers();
    }
}

/// The largest call whose PLE layer reads the staged n-gram rows straight from
/// mapped pinned memory instead of copying them to the device first.
const PLE_MAPPED_MAX_T: usize = 8;

/// Capture mode only: `TENYAK_CAP_ONLY=a,b,...` keeps just the named captures
/// (exact names), so a long sequence can dump a few tensors without syncing
/// and downloading every stage.
fn cap_wanted(name: &str) -> bool {
    static ONLY: std::sync::OnceLock<Option<Vec<String>>> = std::sync::OnceLock::new();
    match ONLY.get_or_init(|| {
        std::env::var("TENYAK_CAP_ONLY").ok().map(|v| v.split(',').map(|s| s.trim().to_string()).collect())
    }) {
        Some(list) => list.iter().any(|n| n == name),
        None => true,
    }
}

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
    /// stay bf16.
    pub fn with_kv_options(
        model_dir: &Path,
        max_tokens: usize,
        slots: usize,
        max_len: usize,
        logits_rows: usize,
        kv_cache: Option<usize>,
        kv_dtype: KvDtype,
    ) -> Result<Self, String> {
        let full_cfg = Config::load(model_dir)?;
        let image_token_id = full_cfg.image_token_id;
        let video_token_id = full_cfg.video_token_id;
        let vision_config = full_cfg.vision_config;
        let cfg = full_cfg.text_config;
        let include_mtp = crate::mtp_head_wanted();
        let store = Arc::new(ModelStore::open_with_options(
            model_dir,
            tenyak_model::StoreOptions { include_mtp },
        )?);
        // Cold start: warm the weights in the background with a *bounded*
        // read-ahead.  `TENYAK_WARM` selects the mode:
        //   0     no background warming at all (promote strictly on demand)
        //   1     bounded-window prefetch + promote (default)
        //   2     unbounded prefault of everything -- the control; measurably
        //         slower than 1 on this box, see `spawn_warmer_with_prefetch`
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
        match warm_mode {
            0 => {}
            1 => {
                store.spawn_warmer_with_prefetch(warm_threads, warm_window);
            }
            _ => {
                store.spawn_prefaulter(warm_threads);
            }
        }
        // Release the warmer immediately rather than after the first forward.
        //
        // Gating it until the first forward was tried and is measurably worse:
        // an 8-token prompt then took 83.5 s to its first chunk against 27.8 s
        // with the warmer running, because the first forward promoted serially
        // at 0.89 GB/s while the disk does 10.78 GB/s across threads.
        //
        // The reason a short prompt cannot be fast is structural, not a
        // scheduling choice: each layer's routed experts are ONE tensor of
        // shape [256, 1024, 2048], so touching a single expert promotes all
        // 256 of them.  An 8-token prompt promoted 1338 tensors / 67.69 GiB --
        // the entire checkpoint.  Until the store can promote a sub-range of an
        // expert tensor, every first token costs the whole weight set, and
        // parallel warming is the only lever.  See docs/BENCH.md.
        store.release_warmer();
        let w = Weights::resolve(store.clone(), &cfg)?;
        let stream = Stream::new().map_err(|e| format!("stream: {e}"))?;
        let lt = Rc::new(Lt::new(64).ok_or("cuBLASLt init failed")?);
        let max_len = if kv_cache.is_some() { StatePool::paged_layout(&cfg, max_len).0 } else { max_len };
        let rope = RopeTable::new(&cfg, &stream, max_len)?;
        let ws = Workspace::new(&cfg, max_tokens, logits_rows)?;
        let state = match kv_cache {
            Some(_) => StatePool::new_paged(&cfg, slots, max_len, kv_dtype)?,
            None => StatePool::new(&cfg, slots, max_len, kv_dtype)?,
        };

        // Cap the background warmer so it cannot spend memory the state pool
        // and workspace already claimed.
        //
        // This is not hypothetical: 4 x 512k allocates 41.49 GiB of state plus
        // 1.83 GiB of workspace, and the warmer then tried to make all 67.7 GiB
        // of weights resident in a 121.7 GiB pool with ~10 GiB of slack.  It
        // died with `cudaMalloc: out of memory` from the warmer thread on layer
        // 22, and the whole run was lost.
        //
        // The margin covers the CUDA context, the n-gram staging buffer, the
        // MoE/GDN/QSA workspaces allocated below, and the transient
        // double-counting of a copy in flight.  `cudaMalloc` on GB10 commits
        // physical RAM eagerly, so an over-estimate here is a real OOM and not
        // a reservation.
        if let Ok(info) = tenyak_cuda::device_info() {
            let margin = 8usize << 30;
            // (a pooled KV cache: its whole budget, though it fills on demand)
            let claimed = state.device_bytes() + kv_cache.unwrap_or(0) + ws.device_bytes() + margin;
            let budget = info.total_mem.saturating_sub(claimed) as u64;
            store.set_warm_budget(budget);
            if budget < store.warmable_bytes() {
                eprintln!(
                    "[engine] warm budget {:.1} GiB is below the {:.1} GiB of \\
                     warmable weights: the warmer will stop early and the rest \\
                     promotes on demand",
                    budget as f64 / 1024.0 / 1024.0 / 1024.0,
                    store.warmable_bytes() as f64 / 1024.0 / 1024.0 / 1024.0
                );
            }
        }

        // PLE hashers
        let mut hashers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            hashers.push(match cfg.ple_index_for_layer(l) {
                Some(idx) => Some(NgramHasher::from_store(&store, &cfg, l, idx)?),
                None => None,
            });
        }

        // A_log / dt_bias are bf16 in the checkpoint but the kernels want fp32
        let hv = cfg.linear_num_value_heads;
        let mut gdn_params = Vec::with_capacity(cfg.num_hidden_layers);
        for lw in &w.layers {
            gdn_params.push(match lw.gdn {
                None => None,
                Some(g) => {
                    let read = |id: usize| -> Vec<f32> {
                        store
                            .host_bytes(id)
                            .as_chunks::<2>()
                            .0
                            .iter()
                            .map(|c| bf16_to_f32(u16::from_le_bytes(*c)))
                            .collect()
                    };
                    let mut v = read(g.a_log);
                    v.extend(read(g.dt_bias));
                    assert_eq!(v.len(), 2 * hv);
                    let b = DeviceBuf::new(v.len() * 4).map_err(|e| format!("gdn params: {e}"))?;
                    b.copy_from_host(&v).map_err(|e| format!("gdn params: {e}"))?;
                    Some(b)
                }
            });
        }

        let gate_act = ops::GateActivation::from_name(cfg.output_gate()).ok_or_else(|| {
            format!("unsupported output_gate_type {:?}", cfg.output_gate())
        })?;

        let moe_bytes = kernels::moe_workspace_bytes(
            max_tokens,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.hidden_size,
            cfg.moe_intermediate_size,
        );
        // The chunk path's pre-pass writes 10*C scales and two C*C UT matrices
        // per (chunk, value head), so the workspace is sized by all three.
        // Chunks restart at every segment: a call packing `slots` sequences has
        // up to ceil(max_tokens/64) + slots - 1 of them.
        let gdn_bytes = kernels::gdn_chunk_workspace_bytes_ex(
            max_tokens + 64 * slots,
            cfg.linear_num_value_heads,
            64,
        );
        let qsa_idx_bytes = kernels::qsa_indexer_workspace_bytes(max_tokens, slots, state.max_groups);
        let qsa_attn_bytes = kernels::qsa_attention_workspace_bytes(
            max_tokens,
            slots,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.head_dim(),
            cfg.indexer_budget + cfg.indexer_compress_ratio - 1,
        );
        let qsa_bytes = qsa_idx_bytes.max(qsa_attn_bytes);
        let moe_ws = DeviceBuf::new(moe_bytes.max(256)).map_err(|e| format!("moe ws: {e}"))?;
        let gdn_ws = DeviceBuf::new(gdn_bytes.max(256)).map_err(|e| format!("gdn ws: {e}"))?;
        let qsa_ws = DeviceBuf::new(qsa_bytes.max(256)).map_err(|e| format!("qsa ws: {e}"))?;

        let ngram_row_bytes = store.ngram.as_ref().map(|t| t.row_bytes).unwrap_or(0);
        let pinned_stride = max_tokens * cfg.ngram_heads() * ngram_row_bytes;
        let n_ple = cfg.ple_layer_ids.len().max(1);
        let pinned = PinnedBuf::new((pinned_stride * n_ple).max(4096)).map_err(|e| format!("pinned: {e}"))?;

        stream.sync().map_err(|e| format!("sync: {e}"))?;
        // The MTP head, when the checkpoint has one.  Its workspace holds the
        // activations of the head's own layer; `max_rows` is how many rows it
        // may process in one call (the draft steps are one row each, the
        // context fill after a prefill is chunked).
        //
        // With the DFlash2 drafter the head is never read, so it is not built:
        // that is 1.35 GiB of KV rows, a 0.56 GiB workspace and a 363 MiB
        // `reset_slot` memset per new sequence, all for nothing.
        // `crate::mtp_head_wanted()` is the gate; `TENYAK_MTP=1` forces
        // it back on.
        let drafter = match &w.mtp {
            None => crate::spec::Drafter::None,
            Some(_) if !include_mtp => crate::spec::Drafter::None,
            Some(mw) => {
                // The context fill after a prefill runs the head over every
                // prompt row in chunks of `max_rows`, and each chunk reads the
                // routed experts it touches: at 256 rows an 8192-token prompt
                // took 32 chunks (~240 ms of TTFT), at 2048 it takes 4.
                let max_rows = max_tokens.clamp(8, 2048);
                // The head keeps the indexer bookkeeping of the last
                // `snap_rows` rows, so a rejection can rewind it.  It must
                // hold a whole draft's rows — the draft writes `k` rows and
                // the rewind may target any of them — plus one, or a row
                // would overwrite the snapshot of a row still needed.
                let snap_rows = max_rows;
                crate::spec::Drafter::Mtp(Box::new(crate::mtp::MtpHead::new(
                    *mw,
                    &cfg,
                    slots,
                    state.max_len,
                    state.max_groups,
                    state.paged,
                    state.kv_dtype,
                    max_rows,
                    snap_rows,
                )?))
            }
        };
        let snap_seg = state.snapshot_bytes(0).max(4).next_multiple_of(256);
        let snap_buf = DeviceBuf::new(snap_seg)
            .map_err(|e| format!("snapshot buffer: {e}"))?;
        Ok(Self {
            logits_stage: tenyak_cuda::PinnedBuf::new(4096)
                .map_err(|e| format!("logits staging: {e}"))?,
            cfg,
            store,
            w,
            stream,
            lt,
            rope,
            ws,
            state,
            hashers,
            gdn_params,
            moe_ws,
            gdn_ws,
            qsa_ws,
            pinned,
            pinned_stride,
            graphs: HashMap::new(),
            graph_seen: HashMap::new(),
            graph_failed: HashSet::new(),
            graph_max_t: std::env::var("TENYAK_GRAPH_MAX_T")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(64),
            gate_act,
            trace: std::env::var("TENYAK_TRACE").is_ok(),
            profile: Self::profile_from_env(),
            gpuprof: std::env::var("TENYAK_GPUPROF").is_ok(),
            cursor: RefCell::new(std::time::Instant::now()),
            max_layers: std::env::var("TENYAK_MAX_LAYERS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(usize::MAX),
            capture: false,
            captures: RefCell::new(Vec::new()),
            captures_i: RefCell::new(Vec::new()),
            inject_qsa_dir: std::env::var("TENYAK_QSA_IDX_DIR").ok(),
            inject_qsa_file: std::env::var("TENYAK_QSA_IDX").ok(),
            inject_router_dir: std::env::var("TENYAK_ROUTER_DIR").ok(),
            inject_mtp_dir: None,
            cap_slot: 0,
            drafter,
            last_rows: vec![0; slots],
            last_off: vec![0; slots],
            mrope_spans: vec![Vec::new(); slots],
            img_rope_base: 0,
            img_rope_cap: 0,
            snap_buf,
            snap_seg,
            vision: None,
            vision_config,
            image_token_id,
            video_token_id,
            vision_out: None,
            spec_timing: None,
            spec_rec: None,
            recording: false,
            spec_settle: false,
            extra_logits: None,
            kv_budget: kv_cache,
            kv_budget_shrunk: false,
            kv_stats: Default::default(),
            kv_ahead: vec![usize::MAX; slots],
            copy_fault: Cell::new(crate::prefix::CopyFault::None),
            copy_fault_calls: Cell::new(0),
            restore_fault: Cell::new(crate::prefix::RestoreFault::None),
            restore_fault_calls: Cell::new(0),
        })
    }

    /// Build the vision tower for this checkpoint.
    ///
    /// The tower is opt-in because it allocates its own workspace and a second
    /// cuBLASLt handle; a text-only run should not pay for either.  `max_patches`
    /// is the largest `t * h * w` a single call will encode.
    pub fn enable_vision(&mut self, max_patches: usize) -> Result<(), String> {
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
        let tower = VisionTower::new_with_lt(&self.store, &vcfg, max_patches, self.lt.clone())?;
        self.vision = Some(tower);
        // image tokens get their own rotary rows, from a pool shared by the
        // slots: room for one largest image per slot to start with, doubled
        // if more image tokens are live at once (512 bytes a row, so sizing
        // it by slots x max_len would cost 1 GiB at 4 x 512k)
        let merge = self.vision.as_ref().unwrap().cfg.spatial_merge_size.max(1);
        let mut cap = self.state.slots * (max_patches.max(1) / (merge * merge)).max(1);
        // TENYAK_MROPE_POOL=N starts it at N rows (tests the growth path)
        if let Some(n) = std::env::var("TENYAK_MROPE_POOL").ok().and_then(|v| v.parse().ok()) {
            cap = n;
        }
        let max_pos = self.rope.max_pos;
        self.rope = self.rope.grown(&self.stream, cap)?;
        self.img_rope_base = max_pos;
        self.img_rope_cap = cap;
        self.graphs.clear();
        Ok(())
    }

    /// The rotary-table row of `slot`'s row `row`: its own row for an image
    /// token, otherwise `row` shifted by the images before it.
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

    /// Upload the rotary rows of a call's `(slot, row)` pairs into
    /// `ws.rope_pos` when any of them needs M-RoPE; otherwise the kernels read
    /// the positions, exactly as for text.
    pub(crate) fn set_rope_rows(&self, ws: &Workspace, rows: impl Iterator<Item = (usize, usize)> + Clone) -> Result<(), String> {
        let on = !self.mrope_spans.iter().all(|v| v.is_empty())
            && rows.clone().any(|(s, _)| !self.mrope_spans[s].is_empty());
        if on {
            let v: Vec<i32> = rows.map(|(s, r)| self.rope_row(s, r)).collect();
            ws.rope_pos.copy_from_host(&v).map_err(|e| format!("rope_pos: {e}"))?;
        }
        ws.mrope.set(on);
        Ok(())
    }

    /// Give each image of this call its M-RoPE rows (upstream's
    /// `get_vision_position_ids`): merged token `k` of an image whose first
    /// token sits at rotary position `s` has T/H/W positions
    /// `(s + k / (h*w), s + (k / w) % h, s + k % w)` over the merged grid, and
    /// the text after it continues at `s + max(h, w)`.
    /// `n` contiguous rows of the image pool (first fit among the live
    /// images' rows; the pool doubles, and the captured graphs that baked the
    /// old table in are dropped, when nothing fits).
    fn alloc_image_rope(&mut self, n: usize) -> Result<usize, String> {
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
            self.rope = self.rope.grown(&self.stream, cap)?;
            self.img_rope_cap = cap;
            self.graphs.clear();
            if mrope_trace() {
                eprintln!("[mrope] image pool grown to {cap} rows");
            }
        }
        if mrope_trace() {
            eprintln!("[mrope] {n} image rows at pool row {at} of {}", self.img_rope_cap);
        }
        Ok(at)
    }

    fn plan_image_rope(&mut self, tokens: &[u32], groups: &[Group], images: &[ImageInput]) -> Result<(), String> {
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
            let pool = self.alloc_image_rope(n)?;
            let off = (self.img_rope_base + pool) * rd * 4;
            for (buf, host) in [(&self.rope.cos, &cos), (&self.rope.sin, &sin)] {
                tenyak_cuda::memcpy_async(
                    unsafe { (buf.as_ptr() as *mut u8).add(off) } as *mut c_void,
                    host.as_ptr() as *const c_void,
                    host.len() * 4,
                    MEMCPY_HOST_TO_DEVICE,
                    &self.stream,
                )
                .map_err(|e| format!("mrope rows: {e}"))?;
            }
            // the host rows must outlive the copies
            self.stream.sync().map_err(|e| format!("sync: {e}"))?;
            let delta_after = s0 + lh.max(lw) as i64 - (row0 + n) as i64;
            self.mrope_spans[slot].push(MropeSpan { start: row0, end: row0 + n, delta_after, off: pool });
            r += n;
        }
        if next != images.len() {
            return Err(format!("{} images but {next} placeholder runs", images.len()));
        }
        Ok(())
    }

    /// Whether `tok` marks a row the vision tower fills: the checkpoint's
    /// `image_token_id` or `video_token_id`.
    pub fn is_vision_placeholder(&self, tok: u32) -> bool {
        Some(tok as u64) == self.image_token_id || Some(tok as u64) == self.video_token_id
    }

    /// The checkpoint's `video_token_id`, if it has one.
    pub fn video_token_id(&self) -> Option<u64> {
        self.video_token_id
    }

    /// The vision tower, if [`Engine::enable_vision`] has been called.
    pub fn vision(&self) -> Option<&VisionTower> {
        self.vision.as_ref()
    }

    /// The vision tower, mutable (verification: injections).
    pub fn vision_mut(&mut self) -> Option<&mut VisionTower> {
        self.vision.as_mut()
    }

    /// Encode `images` and write their embeddings over the `image_token_id`
    /// rows of the freshly gathered `[T, hidden]` embedding matrix.
    ///
    /// This is the whole text-side integration: upstream's
    /// `Qwen4MoeModel.get_image_features` produces one embedding per merged
    /// patch token, and `inputs_embeds.masked_scatter(image_token_mask, ...)`
    /// puts them at the placeholder rows in image order.  Doing it here — after
    /// `gather_rows` and before `repeat_streams` — means the hyper-connection
    /// expansion and every layer downstream see the image embeddings, and no
    /// host round-trip is needed.
    fn splice_images(
        &mut self,
        tokens: &[u32],
        images: &[ImageInput],
        t: usize,
        h: usize,
    ) -> Result<(), String> {
        self.image_token_id
            .ok_or("the checkpoint has no image_token_id")?;
        // The placeholder rows (image or video), in sequence order.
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

        // One scratch buffer big enough for every image in this call.
        let need = want.max(1) * h * 2;
        if self.vision_out.as_ref().is_none_or(|b| b.bytes() < need) {
            self.vision_out =
                Some(DeviceBuf::new(need).map_err(|e| format!("vision output buffer: {e}"))?);
        }
        let out = self.vision_out.as_mut().expect("vision_out");

        let mut cursor = 0usize;
        for img in images {
            let rows = tower
                .encode_into(&self.stream, &img.pixel_values, &[img.grid], out)
                .map_err(|e| format!("vision encode: {e}"))?;
            let dst_rows = &positions[cursor..cursor + rows];
            splice_image_embeddings_device(&self.stream, out, dst_rows, &mut self.ws.emb, h)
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

    /// Verification only: replace the indexer's selection with a recording.
    ///
    /// `dir` is read as `<dir>/qsa.<layer>.i32` for every sparse-attention
    /// layer; `file` is a single recording for a model with one such layer.
    /// Passing `None` for both restores the engine's own indexer, so one
    /// process can measure what a different selection actually changes.
    pub fn set_indexer_injection(&mut self, dir: Option<String>, file: Option<String>) {
        self.inject_qsa_dir = dir;
        self.inject_qsa_file = file;
    }

    /// Verification only: replace the router's decision with a recording read
    /// from `<dir>/router.<layer>.idx.i32` and `<dir>/router.<layer>.w.bf16`.
    pub fn set_router_injection(&mut self, dir: Option<String>) {
        self.inject_router_dir = dir;
    }

    /// Verification only: replace the MTP head's router and indexer decisions
    /// with the recordings in `dir` (`router.mtp.*` and `qsa.mtp.i32`).
    pub fn set_mtp_injection(&mut self, dir: Option<String>) {
        self.inject_mtp_dir = dir;
    }

    /// Verification only: download named intermediates during `forward`.
    pub fn set_capture(&mut self, on: bool) {
        self.capture = on;
        if !on {
            self.captures.borrow_mut().clear();
            self.captures_i.borrow_mut().clear();
        }
    }

    pub fn take_captures(&mut self) -> (Vec<(String, Vec<f32>)>, Vec<(String, Vec<i64>)>) {
        (
            std::mem::take(&mut *self.captures.borrow_mut()),
            std::mem::take(&mut *self.captures_i.borrow_mut()),
        )
    }

    pub(crate) fn cap(&self, name: &str, p: *mut c_void, n: usize) {
        if !self.capture || !cap_wanted(name) {
            return;
        }
        self.stream.sync().expect("capture sync");
        let mut bits = vec![0u16; n];
        // copy_to_host works on whole buffers, so use the raw shim for slices
        unsafe {
            let rc = tenyak_cuda::device_to_host(
                bits.as_mut_ptr() as *mut c_void,
                p as *const c_void,
                n * 2,
            );
            assert_eq!(rc, 0, "capture {name}");
        }
        self.captures
            .borrow_mut()
            .push((name.to_string(), bits.into_iter().map(bf16_to_f32).collect()));
    }

    /// Download `n` bf16 values as f32 (capture mode only).
    fn download_bf16(&self, p: *mut c_void, n: usize) -> Vec<f32> {
        self.stream.sync().expect("capture sync");
        let mut bits = vec![0u16; n];
        unsafe {
            let rc = tenyak_cuda::device_to_host(
                bits.as_mut_ptr() as *mut c_void,
                p as *const c_void,
                n * 2,
            );
            assert_eq!(rc, 0, "download");
        }
        bits.into_iter().map(bf16_to_f32).collect()
    }

    fn cap_f32(&self, name: &str, p: *mut c_void, n: usize) {
        if !self.capture || !cap_wanted(name) {
            return;
        }
        self.stream.sync().expect("capture sync");
        let mut v = vec![0f32; n];
        unsafe {
            let rc = tenyak_cuda::device_to_host(
                v.as_mut_ptr() as *mut c_void,
                p as *const c_void,
                n * 4,
            );
            assert_eq!(rc, 0, "capture {name}");
        }
        self.captures.borrow_mut().push((name.to_string(), v));
    }

    pub(crate) fn cap_i32(&self, name: &str, p: *mut c_void, n: usize) {
        if !self.capture || !cap_wanted(name) {
            return;
        }
        self.stream.sync().expect("capture sync");
        let mut v = vec![0i32; n];
        unsafe {
            let rc = tenyak_cuda::device_to_host(
                v.as_mut_ptr() as *mut c_void,
                p as *const c_void,
                n * 4,
            );
            assert_eq!(rc, 0, "capture {name}");
        }
        self.captures_i
            .borrow_mut()
            .push((name.to_string(), v.into_iter().map(|x| x as i64).collect()));
    }

    fn mark(&self, what: &str, t0: &std::time::Instant) {
        if self.trace {
            let _ = self.stream.sync();
            eprintln!(
                "[trace] {:>9.2} ms  {}",
                t0.elapsed().as_secs_f64() * 1e3,
                what
            );
        }
    }

    /// Accumulate `dt` into the named stage of the profile, when one is on.
    ///
    /// Unlike [`Engine::mark`] this never synchronises the stream, so it is
    /// safe to leave in a benchmark: the stage boundaries it measures are
    /// host-side (a gather, a blocking copy, a launch sequence) and the total
    /// still adds up to the wall time of the call.
    #[inline]
    pub fn prof(&self, stage: Stage, dt: std::time::Duration) {
        if let Some(p) = &self.profile {
            p.add(stage, dt);
        }
    }

    /// Attribute everything launched since the previous `gmark` to `stage`,
    /// synchronising the stream so the measurement is real GPU time.
    ///
    /// Only active under `TENYAK_GPUPROF`, because the sync serialises the
    /// pipeline and costs throughput.  Without it a profile only sees host-side
    /// time, and the host returns from a forward long before the GPU has
    /// finished the kernels it queued -- which is how a 73 s prefill can look
    /// like 4 s of work.
    fn gmark(&self, stage: Stage) {
        if !self.gpuprof {
            return;
        }
        let _ = self.stream.sync();
        let mut cur = self.cursor.borrow_mut();
        let now = std::time::Instant::now();
        self.prof(stage, now.duration_since(*cur));
        *cur = now;
    }

    /// Start a profile, or `None` when `TENYAK_PROFILE` is unset.
    fn profile_from_env() -> Option<Arc<Profile>> {
        std::env::var("TENYAK_PROFILE").ok().map(|_| Arc::new(Profile::default()))
    }

    /// The accumulated stage profile, if one is running.
    pub fn profile(&self) -> Option<Arc<Profile>> {
        self.profile.clone()
    }

    /// Largest call (in tokens) that is recorded into a CUDA graph and
    /// replayed; 0 turns graphs off.  Dropping the limit also drops the
    /// graphs already captured.
    pub fn set_graph_max_t(&mut self, max_t: usize) {
        self.graph_max_t = max_t;
        self.graphs.clear();
        self.graph_seen.clear();
        self.graph_failed.clear();
    }

    /// How many device passes are currently held as graphs.
    pub fn graph_count(&self) -> usize {
        self.graphs.len()
    }

    pub fn eos(&self) -> u64 {
        self.cfg.eos_token_id().unwrap_or(0)
    }

    /// Start a sequence in a free slot.
    pub fn new_sequence(&mut self) -> Result<usize, String> {
        let slot = self
            .state
            .alloc_slot(self.eos())
            .ok_or("no free sequence slot")?;
        // a pooled KV cache: a new sequence starts with at most the first
        // page of each buffer and layer (what a free slot keeps, see
        // `kvpool`); the forward maps the rest as it writes
        let res: Result<(), String> = (|| {
            self.kv_release(slot, Some(0))?;
            self.state.reset_slot(slot)?;
            // The active drafter may keep its own per-slot rows/counters (e.g.
            // MTP), so clear it with the trunk's state.
            self.drafter.reset_slot(slot, true)?;
            Ok(())
        })();
        if let Err(e) = res {
            // the slot was taken: give it back, or it is never reusable
            self.state.free_slot(slot);
            return Err(e);
        }
        self.last_rows[slot] = 0;
        Ok(slot)
    }

    /// Release a slot so another sequence can use it.  The caller must not use
    /// `slot` again without calling `new_sequence`.
    pub fn free_sequence(&mut self, slot: usize) {
        self.state.free_slot(slot);
    }

    /// Start a sequence in a chosen free slot (the prefix cache's admission),
    /// clearing as much of its state as `reset` says.
    pub fn claim_sequence(&mut self, slot: usize, reset: SlotReset) -> Result<(), String> {
        if slot >= self.state.slots {
            return Err(format!("slot {slot} out of range {}", self.state.slots));
        }
        self.state.claim_slot(slot, self.eos(), reset == SlotReset::Keep)?;
        let res: Result<(), String> = match reset {
            SlotReset::All => (|| {
                self.state.reset_slot(slot)?;
                self.drafter.reset_slot(slot, true)?;
                Ok(())
            })(),
            SlotReset::State => (|| {
                self.state.reset_slot_state(slot)?;
                self.drafter.reset_slot(slot, false)?;
                Ok(())
            })(),
            SlotReset::Keep => return Ok(()),
        };
        if let Err(e) = res {
            // the slot was taken: give it back, or it is never reusable
            self.state.free_slot(slot);
            return Err(e);
        }
        self.mrope_spans[slot].clear();
        self.last_rows[slot] = 0;
        Ok(())
    }

    /// Release a slot but keep its length and state, so the prefix cache can
    /// resume it ([`Engine::claim_sequence`] with [`SlotReset::Keep`]).
    pub fn release_sequence(&mut self, slot: usize) {
        self.state.in_use[slot] = false;
    }

    /// Run `tokens` for the sequence in `slot` and return the logits of the
    /// last `logits_rows` positions (row-major, `[rows, vocab]`).
    pub fn forward(&mut self, slot: usize, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.forward_with_images(slot, tokens, &[])
    }

    /// `forward`, with images whose embeddings replace the `image_token_id`
    /// rows of the embedding matrix.
    ///
    /// `images` must be in the same order as the images appear in the prompt,
    /// and the prompt must carry exactly one `image_token_id` placeholder per
    /// merged patch token (`t * h * w / spatial_merge_size^2` per image).
    /// Requires [`Engine::enable_vision`].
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
        let first = t.saturating_sub(self.ws.logits_rows);
        let rows: Vec<usize> = (first..t).collect();
        let slots = vec![slot; t];
        self.forward_impl(tokens, &slots, &rows, images)
    }

    /// Run one batched step over several sequences at once.
    ///
    /// `tokens[i]` belongs to the sequence in slot `slots[i]`, and each slot's
    /// tokens must be contiguous.  The usual shapes are
    ///
    /// * **decode**: one token per live slot — the whole batch is one call, so
    ///   the MoE weights and every dense projection are read once for all
    ///   streams instead of once per stream;
    /// * **prefill**: several sequences of different lengths, or one sequence's
    ///   chunk, in the same call.
    ///
    /// Returns one logits row per sequence: the last position of each group,
    /// in group order (`[n_groups, vocab]`).
    pub fn forward_batch(&mut self, tokens: &[u32], slots: &[usize]) -> Result<Vec<f32>, String> {
        self.forward_batch_with_images(tokens, slots, &[])
    }

    /// Queue readahead for the n-gram rows `tokens` will need, without
    /// advancing any state.
    ///
    /// Call this with the *next* chunk's tokens while the current chunk is still
    /// computing: the pages land in the page cache during the GPU work, so the
    /// next gather's page faults are minor instead of major.  On a long prefill
    /// this is the difference between the 38 GiB n-gram table's disk reads being
    /// hidden under compute and being paid in full.
    ///
    /// Safe to call with tokens that are never fed to the model — it only
    /// touches the page cache.  A no-op on a checkpoint with no n-gram table.
    pub fn prefetch_ngram(&self, slot: usize, tokens: &[u32]) {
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
        self.store.prefault_ngram_rows(&rows);
    }

    /// `forward_batch`, with images.  See [`Engine::forward_with_images`].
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

    /// `forward_batch_with_images` returning the logits of `rows` (in that
    /// order) instead of each sequence's last row.  For verification.
    pub fn forward_rows_with_images(
        &mut self,
        tokens: &[u32],
        slots: &[usize],
        rows: &[usize],
        images: &[ImageInput],
    ) -> Result<Vec<f32>, String> {
        self.forward_impl(tokens, slots, rows, images)
    }

    /// Split `slots` into contiguous per-slot runs.  A slot may not appear twice:
    /// its rows have to be adjacent for the stateful kernels (conv, DeltaNet,
    /// indexer) to walk them in order.
    fn groups(t: usize, slots: &[usize]) -> Result<Vec<Group>, String> {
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

    /// The batched forward pass.  `rows` selects which token positions get a
    /// logits row, in the order returned.
    fn forward_impl(
        &mut self,
        tokens: &[u32],
        slots: &[usize],
        rows: &[usize],
        images: &[ImageInput],
    ) -> Result<Vec<f32>, String> {
        let t_call = std::time::Instant::now();
        let promote0 = self.store.promote_ns();
        *self.cursor.borrow_mut() = t_call;
        let result = self.forward_impl_inner(tokens, slots, rows, images);
        // First-touch weight promotion blocks on the disk, so it is reported
        // separately: it is what makes a cold call cost tens of seconds.
        self.prof(
            Stage::WeightPromote,
            std::time::Duration::from_nanos(self.store.promote_ns().saturating_sub(promote0)),
        );
        self.gmark(Stage::Other);
        if let Some(p) = &self.profile {
            p.count();
            p.add_total(t_call.elapsed());
        }
        result
    }

    fn forward_impl_inner(
        &mut self,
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
        let groups = Self::groups(t, slots)?;
        // The captures report one slot's state (verification runs one slot),
        // and the MTP head needs to know how many rows this call covered.
        self.cap_slot = groups[0].slot;
        for g in &groups {
            self.last_rows[g.slot] = g.len;
            self.last_off[g.slot] = g.start;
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
        // A pooled KV cache: back the rows this call writes (and the slack
        // the speculative steps' extra rows use) before anything is queued,
        // so a graph replay only ever sees mapped pages.
        if self.state.paged {
            for g in &groups {
                self.kv_ensure(g.slot, self.state.seq_len[g.slot] + g.len)?;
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
        // A sequence that restarts or was cut back below an image forgets it.
        for g in &groups {
            let base = self.state.seq_len[g.slot];
            self.mrope_spans[g.slot].retain(|sp| sp.end <= base);
        }
        // TENYAK_MROPE=0: plain positions for image tokens too (the old,
        // non-upstream behaviour; for A/B checks only)
        if !images.is_empty() && mrope_enabled() {
            self.plan_image_rope(tokens, &groups, images)?;
        }
        {
            let seq_len = &self.state.seq_len;
            let pairs = groups.iter().flat_map(|g| (0..g.len).map(move |i| (g.slot, seq_len[g.slot] + i)));
            self.set_rope_rows(&self.ws, pairs)?;
        }

        // ---- host half of the PLE layers -------------------------------
        // The n-gram rows are hashed and gathered into pinned staging before
        // any kernel is queued, so the device pass below is pure GPU work that
        // can be recorded into a graph and replayed.
        for l in 0..self.w.layers.len().min(self.max_layers) {
            if self.w.layers[l].ple.is_some() {
                self.ple_host(&groups, tokens, l, t)?;
            }
        }

        // ---- device pass: eager, or captured once and replayed ----------
        let key = GraphKey {
            t,
            lens: groups.iter().map(|g| g.len).collect(),
            nrows,
            rec: self.recording,
            mrope: self.ws.mrope.get(),
        };
        let graphable = self.graph_max_t > 0
            && t <= self.graph_max_t
            && images.is_empty()
            && !self.capture
            && !self.trace
            && !self.gpuprof
            && self.max_layers >= self.w.layers.len()
            && self.inject_qsa_dir.is_none()
            && self.inject_qsa_file.is_none()
            && self.inject_router_dir.is_none()
            && !moe_zero_force();
        let mut done = false;
        if graphable {
            if let Some(g) = self.graphs.get(&key) {
                g.launch(&self.stream).map_err(|e| format!("graph launch: {e}"))?;
                done = true;
            } else if !self.graph_failed.contains(&key)
                && self.graph_seen.get(&key).copied().unwrap_or(0) >= 1
                && !self.store.warming()
                && self.store.all_resident()
            {
                self.stream.begin_capture().map_err(|e| format!("graph begin: {e}"))?;
                let r = self.device_pass(tokens, images, &groups, t, nrows);
                match (r, self.stream.end_capture()) {
                    (Ok(_), Ok(g)) => {
                        if self.graphs.len() >= 64 {
                            self.graphs.clear();
                        }
                        g.launch(&self.stream).map_err(|e| format!("graph launch: {e}"))?;
                        self.graphs.insert(key.clone(), g);
                        done = true;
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
                        self.graph_failed.insert(key.clone());
                    }
                }
            } else {
                *self.graph_seen.entry(key.clone()).or_insert(0) += 1;
            }
        }
        if !done && self.device_pass(tokens, images, &groups, t, nrows)? {
            return Ok(Vec::new());
        }
        // A pooled KV cache: back the next call's rows while this one runs
        // (mapping does not wait for the GPU), so a chunked prefill does not
        // pay for its pages on the critical path.  Only after an eager pass
        // (every prefill chunk past `graph_max_t`), never beside a graph
        // replay, and only pages no queued kernel addresses.
        if self.state.paged && !done {
            let ends: Vec<(usize, usize)> = groups.iter().map(|g| (g.slot, self.state.seq_len[g.slot] + g.len)).collect();
            for (slot, end) in ends {
                let len = end - self.state.seq_len[slot];
                self.kv_map_ahead(slot, end, len)?;
            }
        }
        self.stream.sync().map_err(|e| format!("sync: {e}"))?;
        // the first pass has its experts: background promotion may take the rest
        self.store.release_expert_warmer();

        // ---- host-side bookkeeping -------------------------------------
        // (the n-gram context was advanced in `ple`)
        for g in &groups {
            self.state.seq_len[g.slot] += g.len;
        }

        // The logits D2H used to allocate a fresh zeroed `vec![0u16; nrows *
        // vocab]` (15.9 MB at 32 rows) and copy into it through pageable
        // memory, then widen it into a second 31.8 MB `Vec`.  Both the
        // allocation and the pageable copy are avoidable: keep one pinned
        // staging buffer on the engine and reuse it, and widen in parallel --
        // this is the bulk of the `other` stage, which is 17.8 ms of a 170 ms
        // B=32 step.
        let logits_ptr = self.ws.logits.as_ptr() as *const c_void;
        self.download_bf16_logits_ptr(logits_ptr, nrows * vocab, "logits d2h")
    }

    /// Copy `need` bf16 values from device pointer `src` through the reusable
    /// pinned host staging buffer and widen them to `Vec<f32>`.
    pub(crate) fn download_bf16_logits_ptr(
        &mut self,
        src: *const c_void,
        need: usize,
        label: &'static str,
    ) -> Result<Vec<f32>, String> {
        if self.logits_stage.bytes() < need * 2 {
            self.logits_stage = tenyak_cuda::PinnedBuf::new(need * 2)
                .map_err(|e| format!("logits staging: {e}"))?;
        }
        // SAFETY: `host_slice_mut` is given a length that fits the buffer, which
        // was just grown to at least `need * 2` bytes; `src` points to at least
        // `need * 2` bytes of device memory.
        let bits = unsafe { self.logits_stage.host_slice_mut::<u16>(need) };
        let rc = unsafe { tenyak_cuda::device_to_host(bits.as_mut_ptr() as *mut c_void, src, need * 2) };
        if rc != 0 {
            return Err(format!("{label}: cuda {rc}"));
        }

        let mut out = vec![0f32; need];
        // Widening is pure arithmetic on disjoint slices, so it parallelises
        // exactly.  `TENYAK_LOGITS_THREADS` A/Bs the widening fan-out (default 1).
        let threads = logits_threads().min(need / 65536).max(1);
        if threads <= 1 {
            for (o, b) in out.iter_mut().zip(bits.iter()) {
                *o = bf16_to_f32(*b);
            }
        } else {
            let per = need.div_ceil(threads);
            std::thread::scope(|scope| {
                let mut rest_out = &mut out[..];
                let mut rest_bits = &bits[..];
                while !rest_out.is_empty() {
                    let n = per.min(rest_out.len());
                    let (o_head, o_tail) = rest_out.split_at_mut(n);
                    let (b_head, b_tail) = rest_bits.split_at(n);
                    rest_out = o_tail;
                    rest_bits = b_tail;
                    scope.spawn(move || {
                        for (o, b) in o_head.iter_mut().zip(b_head.iter()) {
                            *o = bf16_to_f32(*b);
                        }
                    });
                }
            });
        }
        Ok(out)
    }

    /// Everything a forward call queues on the stream, from the embedding
    /// gather to the LM head.  Inputs must already be in the workspace (and
    /// the PLE rows in pinned staging); nothing here touches the host, so the
    /// whole pass can be recorded into a CUDA graph.  Returns `true` when
    /// `TENYAK_MAX_LAYERS` stopped it early.
    fn device_pass(
        &mut self,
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
        let emb = self.store.device_ptr(self.w.embed_tokens)?;
        ops::gather_rows(
            &self.stream,
            emb as *const c_void,
            self.ws.token_ids.as_ptr() as *const c_void,
            self.ws.emb.as_ptr(),
            t,
            h,
        )
        .map_err(|e| format!("embed: {e}"))?;
        // Images: overwrite the placeholder rows of the [T, h] embedding matrix
        // before it is expanded into the hyper-connection streams, so every
        // layer downstream sees the image embeddings.
        if !images.is_empty() {
            self.splice_images(tokens, images, t, h)?;
        }
        ops::repeat_streams(&self.stream, self.ws.emb.as_ptr() as *const c_void, self.ws.hidden.as_ptr(), t, h, hc)
            .map_err(|e| format!("repeat: {e}"))?;
        self.cap("embed_tokens.out", self.ws.emb.as_ptr(), t * h);

        let t0 = std::time::Instant::now();
        self.mark("embed", &t0);
        // The DFlash2 context ring only needs a sequence's last WINDOW
        // positions; a single-sequence call keeps just those rows.
        let dflash_r0 = if groups.len() == 1 { t.saturating_sub(crate::dflash::WINDOW) } else { 0 };
        // ---- layers ----------------------------------------------------
        let mut gi = 0usize; // DeltaNet layer index
        let mut qi = 0usize; // QSA layer index
        // whether ws.hc_inv holds the stats of ws.hidden (see hc::post)
        let mut inv_ready = false;
        let hc_inv = self.ws.hc_inv.as_ptr() as *mut f32;
        for l in 0..self.w.layers.len() {
            let lw = self.w.layers[l];
            self.cap(&format!("layer.{l}.hidden_in"), self.ws.hidden.as_ptr(), t * hdim);

            if lw.ple.is_some() {
                self.gmark(Stage::Other);
                self.ple_device(groups, l, t, hdim, h, hc)?;
                inv_ready = false;
                self.gmark(Stage::NgramUpload);
                self.mark(&format!("layer {l} ple"), &t0);
                // upstream feeds the hyper-connection the *post-PLE* state, so
                // this — not `hidden_in` — is its input
                self.cap(&format!("layer.{l}.post_ple"), self.ws.hidden.as_ptr(), t * hdim);
            }

            self.gmark(Stage::Other);
            hyper_connection(
                &self.lt, &self.stream, &self.store, &lw.attn_hc,
                self.ws.hidden.as_ptr() as *const c_void,
                self.ws.normed.as_ptr(), self.ws.lowrank.as_ptr(), self.ws.mix_w.as_ptr(),
                self.ws.mixed.as_ptr(), self.ws.inj.as_ptr(),
                t, hdim, h, hc, low, eps, hc_inv, inv_ready,
            )?;

            self.gmark(Stage::HyperConn);
            self.mark(&format!("layer {l} attn hc"), &t0);
            // The hyper-connection output is what the attention block (and the
            // QSA indexer's projection) consumes.  Its stage buffers are still
            // live here — the next hyper-connection call is the MLP one — so
            // capture them to bisect a mismatch against upstream stage by stage.
            self.cap(&format!("hc.{l}.attn_mixed"), self.ws.mixed.as_ptr(), t * h);
            if self.drafter.is_dflash() {
                self.dflash_tap(l, dflash_r0, t)?;
            }
            self.cap(&format!("hc.{l}.attn_low"), self.ws.lowrank.as_ptr(), t * low);
            // the fused path never materialises these
            if !crate::hc::fused(t, h, hc, low) && !crate::hc::small(t, h, hc, low) {
                self.cap(&format!("hc.{l}.attn_normed"), self.ws.normed.as_ptr(), t * hdim);
                self.cap(&format!("hc.{l}.attn_mixw"), self.ws.mix_w.as_ptr(), t * hdim);
            }
            if let Some(gdn) = &lw.gdn {
                let params = self.gdn_params[l].as_ref().unwrap().as_ptr();
                self.gmark(Stage::Other);
                self.gdn_block(gdn, params, groups, l, gi, t, h)?;
                self.gmark(Stage::DeltaNet);
                gi += 1;
                self.mark(&format!("layer {l} gdn"), &t0);
            } else {
                self.gmark(Stage::Other);
                self.qsa_block(
                    &self.ws,
                    &self.state.qsa_state(qi),
                    lw.qsa.as_ref().unwrap(),
                    &l.to_string(),
                    self.inject_qsa_dir.as_deref(),
                    t,
                    h,
                )?;
                self.record_qsa(qi, t)?;
                qi += 1;
                self.mark(&format!("layer {l} qsa"), &t0);
            }
            self.gmark(Stage::Other);
            inv_ready = crate::hc::post(
                &self.stream,
                self.ws.hidden.as_ptr() as *const c_void,
                self.ws.block_out.as_ptr() as *const c_void,
                self.ws.inj.as_ptr() as *const c_void,
                self.ws.hidden.as_ptr(),
                hc_inv, t, h, hc, low, eps,
            )
            .map_err(|e| format!("attn {e}"))?;
            self.gmark(Stage::HcPost);
            self.cap(&format!("layer.{l}.post_attn"), self.ws.hidden.as_ptr(), t * hdim);

            self.gmark(Stage::Other);
            hyper_connection(
                &self.lt, &self.stream, &self.store, &lw.mlp_hc,
                self.ws.hidden.as_ptr() as *const c_void,
                self.ws.normed.as_ptr(), self.ws.lowrank.as_ptr(), self.ws.mix_w.as_ptr(),
                self.ws.mixed.as_ptr(), self.ws.inj.as_ptr(),
                t, hdim, h, hc, low, eps, hc_inv, inv_ready,
            )?;

            self.gmark(Stage::HyperConn);
            self.mark(&format!("layer {l} mlp hc"), &t0);
            self.cap(&format!("hc.{l}.mlp_mixed"), self.ws.mixed.as_ptr(), t * h);
            self.cap(&format!("hc.{l}.mlp_low"), self.ws.lowrank.as_ptr(), t * low);
            self.gmark(Stage::Other);
            self.moe_block(
                &self.ws,
                &lw.moe,
                &l.to_string(),
                self.inject_router_dir.as_deref(),
                t,
                h,
            )?;
            self.gmark(Stage::Moe);
            self.cap(&format!("layer.{l}.mlp_out"), self.ws.block_out.as_ptr(), t * h);
            self.mark(&format!("layer {l} moe"), &t0);
            // Only meaningful on the sparse-attention layers: on the linear
            // ones `idx_out` still holds the previous layer's selection, and
            // capturing it would publish stale bytes under a real-looking name.
            if self.cfg.is_full_attention(l) {
                self.cap_i32(&format!("qsa.{l}.topk_indices"), self.ws.idx_out.as_ptr(), t * (self.cfg.indexer_budget + self.cfg.indexer_compress_ratio - 1));
            }
            self.gmark(Stage::Other);
            inv_ready = crate::hc::post(
                &self.stream,
                self.ws.hidden.as_ptr() as *const c_void,
                self.ws.block_out.as_ptr() as *const c_void,
                self.ws.inj.as_ptr() as *const c_void,
                self.ws.hidden.as_ptr(),
                hc_inv, t, h, hc, low, eps,
            )
            .map_err(|e| format!("mlp {e}"))?;
            self.gmark(Stage::HcPost);
            self.cap(&format!("layer.{l}.hidden_out"), self.ws.hidden.as_ptr(), t * hdim);
            if l + 1 >= self.max_layers {
                self.mark("stopping early (TENYAK_MAX_LAYERS)", &t0);
                return Ok(true);
            }
        }

        if self.drafter.is_dflash() {
            self.dflash_ctx(dflash_r0, t)?;
        }

        // ---- final mixer + head ----------------------------------------
        hyper_connection(
            &self.lt, &self.stream, &self.store, &self.w.final_hc,
            self.ws.hidden.as_ptr() as *const c_void,
            self.ws.normed.as_ptr(), self.ws.lowrank.as_ptr(), self.ws.mix_w.as_ptr(),
            self.ws.mixed.as_ptr(), self.ws.inj.as_ptr(),
            t, hdim, h, hc, low, eps, hc_inv, inv_ready,
        )?;

        self.cap("final_hidden_state", self.ws.mixed.as_ptr(), t * h);
        // Gather the requested rows into a contiguous `[nrows, h]` block so the
        // head is one GEMM no matter which positions the caller wants.
        ops::gather_rows(
            &self.stream,
            self.ws.mixed.as_ptr() as *const c_void,
            self.ws.row_idx.as_ptr() as *const c_void,
            self.ws.logits_in.as_ptr(),
            nrows,
            h,
        )
        .map_err(|e| format!("logits gather: {e}"))?;
        self.gmark(Stage::Other);
        let head = self.store.device_ptr(self.w.lm_head)?;
        self.lt
            .gemm_bf16_raw(
                &self.stream,
                self.ws.logits_in.as_ptr() as *const c_void,
                head as *const c_void,
                self.ws.logits.as_ptr(),
                nrows,
                vocab,
                h,
            )
            .map_err(|e| format!("lm_head: {e}"))?;
        self.gmark(Stage::LmHead);
        Ok(false)
    }

    /// The logits of `rows` of the last forward call (row indices into that
    /// call's tokens), as bf16 bits `[rows.len(), vocab]` — the same values
    /// the call's own logits rows have, for any row.
    ///
    /// The head is applied to the final hidden states the last forward left
    /// in the workspace, at most [`EXTRA_LOGITS_ROWS`] rows per GEMM, so this
    /// must run before the next forward.  The scheduler uses it for prompt
    /// logprobs: only the requests that ask pay for it.
    pub fn logits_of_rows(&mut self, rows: &[usize], out: &mut Vec<u16>) -> Result<(), String> {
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
        if self.extra_logits.is_none() {
            let n = EXTRA_LOGITS_ROWS;
            let b = |bytes: usize, what: &str| DeviceBuf::new(bytes).map_err(|e| format!("alloc {what} ({bytes} bytes): {e}"));
            self.extra_logits = Some(ExtraLogits {
                input: b(n * h * 2, "prompt logits input")?,
                idx: b(n * 4, "prompt logits rows")?,
                out: b(n * vocab * 2, "prompt logits")?,
            });
        }
        let x = self.extra_logits.as_ref().expect("allocated above");
        let head = self.store.device_ptr(self.w.lm_head)?;
        for (c, chunk) in rows.chunks(EXTRA_LOGITS_ROWS).enumerate() {
            let n = chunk.len();
            let idx: Vec<i32> = chunk.iter().map(|&r| r as i32).collect();
            x.idx.copy_from_host(&idx).map_err(|e| format!("prompt logits rows: {e}"))?;
            ops::gather_rows(&self.stream, self.ws.mixed.as_ptr() as *const c_void, x.idx.as_ptr() as *const c_void, x.input.as_ptr(), n, h)
                .map_err(|e| format!("prompt logits gather: {e}"))?;
            self.lt
                .gemm_bf16_raw(&self.stream, x.input.as_ptr() as *const c_void, head as *const c_void, x.out.as_ptr(), n, vocab, h)
                .map_err(|e| format!("prompt lm_head: {e}"))?;
            self.stream.sync().map_err(|e| format!("sync: {e}"))?;
            let base = c * EXTRA_LOGITS_ROWS * vocab;
            x.out.copy_to_host(&mut out[base..base + n * vocab]).map_err(|e| format!("prompt logits d2h: {e}"))?;
        }
        Ok(())
    }

    /// Greedy next token.
    pub fn greedy(&mut self, slot: usize, tokens: &[u32]) -> Result<u32, String> {
        let logits = self.forward(slot, tokens)?;
        let v = self.cfg.vocab_size;
        Ok(crate::pick::argmax(&logits[logits.len() - v..]))
    }

    // ------------------------------------------------------------ blocks

    /// Host half of a PLE layer: hash the n-gram ids and gather their rows
    /// into this layer's pinned staging.  Advances the slots' n-gram contexts.
    fn ple_host(&mut self, groups: &[Group], tokens: &[u32], layer: usize, t: usize) -> Result<(), String> {
        let cfg = &self.cfg;
        let hasher = self.hashers[layer].as_ref().ok_or("no hasher")?;
        let table = self.store.ngram.as_ref().ok_or("no n-gram table")?;
        let heads = hasher.ngram_heads;
        let row_bytes = table.row_bytes;

        // Row ids on the host, then gather the rows out of the page cache.
        // Each group hashes against its own slot's n-gram context, so the ids
        // come out in row order across the whole batch.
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
        // In GPU-profiling mode `gmark` already attributes this interval, and
        // attributing it here as well would double-count it.
        if !self.gpuprof {
            self.prof(Stage::NgramHash, t_hash.elapsed());
        }

        let nbytes = t * heads * row_bytes;
        let ple_idx = cfg.ple_index_for_layer(layer).ok_or("not a PLE layer")?;
        let stage = unsafe { (self.pinned.host_ptr() as *mut u8).add(ple_idx * self.pinned_stride) };
        let dst = unsafe { std::slice::from_raw_parts_mut(stage, nbytes) };
        // Batched and multi-threaded: each row is a 256-byte read at a random
        // offset in a 38 GiB table, so a cold gather is latency-bound and one
        // thread can only keep one read in flight.  See `ModelStore`'s module
        // docs for what readahead amplification cost before this was fixed.
        let t_gather = std::time::Instant::now();
        self.store.gather_ngram_rows(&rows, dst)?;
        if !self.gpuprof {
            self.prof(Stage::NgramGather, t_gather.elapsed());
        }
        Ok(())
    }

    /// Device half of a PLE layer: upload the staged rows and apply the layer.
    fn ple_device(&self, groups: &[Group], layer: usize, t: usize, hdim: usize, h: usize, hc: usize) -> Result<(), String> {
        let cfg = &self.cfg;
        let pe = cfg.ple_embed_dim();
        let hasher = self.hashers[layer].as_ref().ok_or("no hasher")?;
        let table = self.store.ngram.as_ref().ok_or("no n-gram table")?;
        let nbytes = t * hasher.ngram_heads * table.row_bytes;
        let ple_idx = cfg.ple_index_for_layer(layer).ok_or("not a PLE layer")?;
        let stage = unsafe { (self.pinned.host_ptr() as *mut u8).add(ple_idx * self.pinned_stride) };
        // A decode-sized call reads the staged rows in place: the staging is
        // mapped pinned memory (one DRAM on this machine), and a copy node in
        // the middle of the decode graph costs ~140 us of idle GPU (the copy
        // engine round trip, and the PDL chain is broken around it).  A
        // prefill chunk's GEMMs re-read their input many times, so it still
        // gets a device copy.
        let emb: *const c_void = if t <= PLE_MAPPED_MAX_T {
            unsafe { (self.pinned.device_ptr() as *const u8).add(ple_idx * self.pinned_stride) as *const c_void }
        } else {
            let t_up = std::time::Instant::now();
            tenyak_cuda::memcpy_async(
                self.ws.ple_emb.as_ptr(),
                stage as *const c_void,
                nbytes,
                MEMCPY_HOST_TO_DEVICE,
                &self.stream,
            )
            .map_err(|e| format!("ple emb: {e}"))?;
            if !self.gpuprof {
                self.prof(Stage::NgramUpload, t_up.elapsed());
            }
            self.ws.ple_emb.as_ptr() as *const c_void
        };

        let ple = self.w.layers[layer].ple.unwrap();
        let w_key = self.store.device_ptr(ple.key_proj)?;
        let w_val = self.store.device_ptr(ple.value_proj)?;
        let w_nk = self.store.device_ptr(ple.norm_key)?;
        let w_nq = self.store.device_ptr(ple.norm_query)?;
        let w_nc = self.store.device_ptr(ple.norm_conv)?;
        let w_conv = self.store.device_ptr(ple.conv)?;
        let s = &self.stream;

        self.lt
            .gemm_bf16_raw(s, emb, w_key as *const c_void, self.ws.ple_key.as_ptr(), t, hdim, pe)
            .map_err(|e| format!("ple key: {e}"))?;
        self.lt
            .gemm_bf16_raw(s, emb, w_val as *const c_void, self.ws.ple_val.as_ptr(), t, h, pe)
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
        self.record_ple(ple_idx, t)?;

        // the dilated conv state is [n_ple, slots, hdim, (k-1)*dilation]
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

    fn gdn_block(&self, gdn: &GdnWeights, params: *mut c_void, groups: &[Group], l: usize, gi: usize, t: usize, h: usize) -> Result<(), String> {
        let cfg = &self.cfg;
        let s = &self.stream;
        let hv = cfg.linear_num_value_heads;
        let hk = cfg.linear_num_key_heads;
        let dk = cfg.linear_key_head_dim;
        let dv = cfg.linear_value_head_dim;
        let key_dim = dk * hk;
        let val_dim = dv * hv;
        let conv_dim = key_dim * 2 + val_dim;

        let wqkv = self.store.device_ptr(gdn.in_proj_qkv)?;
        let wz = self.store.device_ptr(gdn.in_proj_z)?;
        let wb = self.store.device_ptr(gdn.in_proj_b)?;
        let wa = self.store.device_ptr(gdn.in_proj_a)?;
        let wconv = self.store.device_ptr(gdn.conv)?;
        let wnorm = self.store.device_ptr(gdn.norm)?;
        let wout = self.store.device_ptr(gdn.out_proj)?;

        self.lt.gemm_bf16_raw(s, self.ws.mixed.as_ptr() as *const c_void, wqkv as *const c_void, self.ws.qkv.as_ptr(), t, conv_dim, h)
            .map_err(|e| format!("qkv: {e}"))?;
        self.lt.gemm_bf16_raw(s, self.ws.mixed.as_ptr() as *const c_void, wz as *const c_void, self.ws.z.as_ptr(), t, val_dim, h)
            .map_err(|e| format!("z: {e}"))?;
        self.lt.gemm_bf16_raw(s, self.ws.mixed.as_ptr() as *const c_void, wb as *const c_void, self.ws.b.as_ptr(), t, hv, h)
            .map_err(|e| format!("b: {e}"))?;
        self.lt.gemm_bf16_raw(s, self.ws.mixed.as_ptr() as *const c_void, wa as *const c_void, self.ws.a.as_ptr(), t, hv, h)
            .map_err(|e| format!("a: {e}"))?;
        self.record_gdn(gi, t)?;

        self.cap(&format!("deltanet.{l}.qkv"), self.ws.qkv.as_ptr(), t * conv_dim);
        self.cap(&format!("deltanet.{l}.z"), self.ws.z.as_ptr(), t * val_dim);
        self.cap(&format!("deltanet.{l}.b"), self.ws.b.as_ptr(), t * hv);
        self.cap(&format!("deltanet.{l}.a"), self.ws.a.as_ptr(), t * hv);

        // depthwise causal conv over the concatenated channels, fused with the
        // q|k|v split; one launch for every stream in the batch, each with its
        // own history.  `qkv` keeps the pre-conv projection.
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
        // `deltanet.{l}.conv` in the goldens is the conv output *before* SiLU,
        // stored channel-major; forwardcheck applies SiLU and transposes.  The
        // capture is the [T, q|k|v] concatenation the unfused kernel produced.
        if self.capture {
            let (q, k, v) = (
                self.download_bf16(self.ws.gdn_q.as_ptr(), t * key_dim),
                self.download_bf16(self.ws.gdn_k.as_ptr(), t * key_dim),
                self.download_bf16(self.ws.gdn_v.as_ptr(), t * val_dim),
            );
            let mut cat = Vec::with_capacity(t * conv_dim);
            for r in 0..t {
                cat.extend_from_slice(&q[r * key_dim..(r + 1) * key_dim]);
                cat.extend_from_slice(&k[r * key_dim..(r + 1) * key_dim]);
                cat.extend_from_slice(&v[r * val_dim..(r + 1) * val_dim]);
            }
            self.captures.borrow_mut().push((format!("deltanet.{l}.conv"), cat));
        }
        self.cap(&format!("deltanet.{l}.q"), self.ws.gdn_q.as_ptr(), t * key_dim);
        self.cap(&format!("deltanet.{l}.k"), self.ws.gdn_k.as_ptr(), t * key_dim);
        self.cap(&format!("deltanet.{l}.v"), self.ws.gdn_v.as_ptr(), t * val_dim);

        let state_ptr = self.state.gdn_state_layer(gi);
        let a_log = params as *const f32;
        let dt_bias = unsafe { (params as *const f32).add(hv) };
        let slot_ptr = self.ws.slots.as_ptr() as *const i32;

        // One launch for the whole batch: both kernels build their segments from
        // the per-token slot ids and walk each segment in order.
        //
        // The recurrent path is not only for single-token decode.  The chunked
        // kernel pads every segment to C=64 tokens and runs one block per SM, so
        // a short segment pays for 64 rows of work.  That is exactly an MTP
        // verify: k+1 rows of one slot, which under `groups.len() == t` took the
        // chunked path for all 30 DeltaNet layers.  The recurrent kernel walks
        // any segment length row by row, so it is the right choice whenever the
        // longest segment is short.
        let max_seg = groups.iter().map(|g| g.len).max().unwrap_or(0);
        // A recording forward is a speculative verify, which has left the
        // snapshot of its sequences' DeltaNet states to this kernel: the state
        // it loads is the state before the verify.  Sequence `i` of the call
        // snapshots at `snap_buf + i * snap_seg`.
        let snap: *mut f32 = if self.recording {
            if max_seg > GDN_RECURRENT_MAX_ROWS || groups.len() * self.snap_seg > self.snap_buf.bytes() {
                return Err("a recording forward must be short sequences with a snapshot each".into());
            }
            unsafe { self.snap_buf.as_ptr().add(gi * self.state.gdn_state_bytes()) as *mut f32 }
        } else {
            std::ptr::null_mut()
        };
        if max_seg <= GDN_RECURRENT_MAX_ROWS {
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
                self.snap_seg / 4,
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

        // Captures report the first group's state (verification runs one slot).
        let cap_slot = groups[0].slot;
        self.cap(
            &format!("deltanet.{l}.conv_state"),
            self.state.gdn_conv(gi, cap_slot),
            conv_dim * (cfg.linear_conv_kernel_dim - 1),
        );
        self.cap_f32(
            &format!("deltanet.{l}.recurrent_state"),
            self.state.gdn_state(gi, cap_slot) as *mut c_void,
            hv * dk * dv,
        );
        self.cap(&format!("deltanet.{l}.core"), self.ws.core.as_ptr(), t * val_dim);
        self.cap(&format!("deltanet.{l}.gate"), self.ws.z.as_ptr(), t * val_dim);

        ops::norm_gated(
            s,
            self.ws.core.as_ptr() as *const c_void,
            wnorm as *const c_void,
            self.ws.z.as_ptr() as *const c_void,
            self.ws.core.as_ptr(),
            t * hv, dv, cfg.rms_norm_eps, self.gate_act,
        )
        .map_err(|e| format!("gdn norm: {e}"))?;
        self.cap(&format!("deltanet.{l}.norm_out"), self.ws.core.as_ptr(), t * val_dim);

        self.lt
            .gemm_bf16_raw(s, self.ws.core.as_ptr() as *const c_void, wout as *const c_void, self.ws.block_out.as_ptr(), t, h, val_dim)
            .map_err(|e| format!("gdn out: {e}"))?;
        self.cap(&format!("deltanet.{l}.out"), self.ws.block_out.as_ptr(), t * h);
        Ok(())
    }

    pub(crate) fn qsa_block(
        &self,
        ws: &Workspace,
        st: &QsaState,
        qsa: &QsaWeights,
        tag: &str,
        inject: Option<&str>,
        t: usize,
        h: usize,
    ) -> Result<(), String> {
        let cfg = &self.cfg;
        let s = &self.stream;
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

        let wq = self.store.device_ptr(qsa.q_proj)?;
        let wk = self.store.device_ptr(qsa.k_proj)?;
        let wv = self.store.device_ptr(qsa.v_proj)?;
        let wo = self.store.device_ptr(qsa.o_proj)?;
        let wqn = self.store.device_ptr(qsa.q_norm)?;
        let wkn = self.store.device_ptr(qsa.k_norm)?;
        let widx = self.store.device_ptr(qsa.index_qk_proj)?;
        let wiq = self.store.device_ptr(qsa.index_q_norm)?;
        let wik = self.store.device_ptr(qsa.index_k_norm)?;

        // q_proj emits [T, nh, 2*hd]: query first, gate second
        self.lt.gemm_bf16_raw(s, ws.mixed.as_ptr() as *const c_void, wq as *const c_void, ws.q.as_ptr(), t, nh * hd * 2, h)
            .map_err(|e| format!("q_proj: {e}"))?;
        self.lt.gemm_bf16_raw(s, ws.mixed.as_ptr() as *const c_void, wk as *const c_void, ws.k.as_ptr(), t, nkv * hd, h)
            .map_err(|e| format!("k_proj: {e}"))?;
        self.lt.gemm_bf16_raw(s, ws.mixed.as_ptr() as *const c_void, wv as *const c_void, ws.v.as_ptr(), t, nkv * hd, h)
            .map_err(|e| format!("v_proj: {e}"))?;
        // the query half: split + q_norm + rope in one pass into `attn`; the
        // gate half stays in `q` for the attention epilogue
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
        self.mark("qsa qkv+norm+rope", &tq);
        // indexer: which KV positions may be attended
        self.lt
            .gemm_bf16_raw(s, ws.mixed.as_ptr() as *const c_void, widx as *const c_void, ws.idx_qk.as_ptr(), t, (idx_h + idx_kv) * idx_d, h)
            .map_err(|e| format!("index_qk: {e}"))?;
        self.mark("qsa index_qk", &tq);
        self.cap(
            &format!("qsa.{tag}.idx_qk"),
            ws.idx_qk.as_ptr(),
            t * (idx_h + idx_kv) * idx_d,
        );

        let slots = self.state.slots;
        let max_groups = self.state.max_groups;
        // Verification aid: replace the indexer's output with a recorded
        // selection (int32 [T][width], row-major).  This lets the sparse-attention
        // kernel, the final mixer and the LM head be checked against the goldens
        // while the indexer itself is being fixed.  The indexer is then skipped
        // entirely, so the recording must match this call's T.
        //
        //   TENYAK_QSA_IDX=<file>       one file, for a model with one QSA layer
        //   TENYAK_QSA_IDX_DIR=<dir>    `<dir>/qsa.<layer>.i32` per QSA layer,
        //                               which is what a 40-layer dump needs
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
        self.gmark(Stage::Other);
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
        if !self.gpuprof {
            self.prof(Stage::Indexer, t_idx.elapsed());
        }
        self.gmark(Stage::Indexer);
        }
        self.mark(
            if inject_path.is_some() { "qsa indexer (injected)" } else { "qsa indexer" },
            &tq,
        );

        // sparse attention over the selected positions
        let t_attn = std::time::Instant::now();
        // attn * sigmoid(gate), the gate read from q_proj's output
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
        if !self.gpuprof {
            self.prof(Stage::QsaAttention, t_attn.elapsed());
        }
        self.gmark(Stage::QsaAttention);
        self.mark("qsa attention", &tq);

        // Captures report the first group's cache (verification runs one slot);
        // `st` points at slot 0 of this layer and the slots are contiguous.
        // (a pooled cache: only the rows that are backed)
        // (a quantised cache is not bf16: its rows are not captured)
        if st.kv_dtype == KvDtype::Bf16 {
            let per_slot = self.state.kv_rows(self.cap_slot).min(self.state.max_len) * nkv * hd;
            let slot_off = |p: *mut c_void| unsafe { (p as *mut u8).add(self.cap_slot * per_slot * 2) as *mut c_void };
            self.cap(&format!("qsa.{tag}.keys"), slot_off(st.kv_k), per_slot);
            self.cap(&format!("qsa.{tag}.values"), slot_off(st.kv_v), per_slot);
        }


        self.lt
            .gemm_bf16_raw(s, ws.attn.as_ptr() as *const c_void, wo as *const c_void, ws.block_out.as_ptr(), t, h, nh * hd)
            .map_err(|e| format!("o_proj: {e}"))?;
        Ok(())
    }

    pub(crate) fn moe_block(
        &self,
        ws: &Workspace,
        moe: &MoeWeights,
        tag: &str,
        inject: Option<&str>,
        t: usize,
        h: usize,
    ) -> Result<(), String> {
        let cfg = &self.cfg;
        let s = &self.stream;
        let e = cfg.num_experts;
        let k = cfg.num_experts_per_tok;
        let i = cfg.moe_intermediate_size;
        let si = cfg.shared_expert_intermediate_size;

        let wr = self.store.device_ptr(moe.router)?;
        // the reserved ranges: while the store is still promoting, only the
        // experts this call routes to are made resident (below, after routing)
        let wgu = self.store.base_ptr(moe.gate_up_proj)?;
        let wd = self.store.base_ptr(moe.down_proj)?;
        let wsg = self.store.device_ptr(moe.shared_gate_proj)?;
        let wsu = self.store.device_ptr(moe.shared_up_proj)?;
        let wsd = self.store.device_ptr(moe.shared_down_proj)?;
        let wgate = self.store.device_ptr(moe.shared_gate)?;
        // FP8 experts: their block scales (small; resident with the dense weights)
        let fp8 = match moe.format {
            ExpertFormat::Bf16 => None,
            ExpertFormat::Fp8Block { gate_up_scale, down_scale } => Some(kernels::Fp8Scales {
                gate_up: self.store.device_ptr(gate_up_scale)? as *const f32,
                down: self.store.device_ptr(down_scale)? as *const f32,
            }),
        };

        self.lt
            .gemm_bf16_raw(s, ws.mixed.as_ptr() as *const c_void, wr as *const c_void, ws.router_logits.as_ptr(), t, e, h)
            .map_err(|e| format!("router: {e}"))?;

        // Verification aid, the router analogue of TENYAK_QSA_IDX_DIR:
        // `TENYAK_ROUTER_DIR=<dir>` replaces the routing decision with a
        // recorded one — `router.<l>.idx.i32` (int32 [T][K]) and
        // `router.<l>.w.bf16` (bf16 [T][K]).
        //
        // This is needed because the router's top-k over 256 experts has many
        // *exact* bf16 ties, and upstream's `torch.topk` breaks them in an
        // unspecified order.  A tie-flip changes one token's expert sum by that
        // expert's whole contribution, so comparing a routed sum against the
        // goldens cannot distinguish "wrong kernel" from "different but equally
        // valid tie-break".  Injecting the recorded decision verifies the expert
        // path exactly, and the router itself is checked separately against its
        // own logits.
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
        // Boot: some experts may not be resident yet.  Read the routing back
        // and promote the experts it uses before any kernel reads them (the
        // expert kernels touch only routed experts' weights).  Never reached
        // in a graph capture: capture waits for `all_resident`.
        if !(self.store.is_resident(moe.gate_up_proj) && self.store.is_resident(moe.down_proj)) {
            let mut idx = vec![0i32; t * k];
            ws.route_idx.copy_to_host(&mut idx).map_err(|e| format!("route_idx d2h: {e}"))?;
            let mut used = vec![false; e];
            for &x in &idx {
                if x >= 0 && (x as usize) < e {
                    used[x as usize] = true;
                }
            }
            let which: Vec<usize> = (0..e).filter(|&x| used[x]).collect();
            self.store.ensure_slices(moe.gate_up_proj, &which)?;
            self.store.ensure_slices(moe.down_proj, &which)?;
        }
        // Small T: routed + shared experts in two fused launches (see
        // `k_moed_up` / `k_moed_down`).  `TENYAK_MOE_DECODE_MAX_T` (default 16)
        // bounds it.  Each (token, expert) pair reads its expert's weights, but
        // the pairs of one row tile run together, so an expert several rows
        // share mostly comes from L2: at 5..16 rows this beats the grouped
        // GEMM by 2-3 ms per forward.
        if t <= moe_decode_max_t() && kernels::moe_decode_ok(t, k, h, i, si)
            && kernels::moe_decode_workspace_bytes(t, k, i, si) <= self.moe_ws.bytes()
        {
            let (dbg_e, dbg_s) = if self.capture {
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
            self.cap(&format!("moe.{tag}.experts"), ws.expert_out.as_ptr(), t * h);
            self.cap(&format!("router.{tag}.logits"), ws.router_logits.as_ptr(), t * cfg.num_experts);
            self.cap_i32(&format!("router.{tag}.topk_indices"), ws.route_idx.as_ptr(), t * cfg.num_experts_per_tok);
            self.cap(&format!("router.{tag}.topk_weights"), ws.route_w_bf16.as_ptr(), t * cfg.num_experts_per_tok);
            self.cap(&format!("moe.{tag}.shared_expert"), ws.sh_out.as_ptr(), t * h);
            return Ok(());
        }
        // `ty_moe_experts` used to read workspace state that had to be zero on
        // entry: with a workspace left over from a previous call, a T=1 decode
        // step after a T=48 prefill produced a routed-expert sum wrong by ~20x
        // the reference magnitude.  The kernel no longer depends on it, so the
        // memset is off; `TENYAK_MOE_ZERO=force` reinstates it to reproduce the
        // old behaviour.
        if moe_zero_force() {
            tenyak_cuda::memset(self.moe_ws.as_ptr(), 0, self.moe_ws.bytes())
                .map_err(|e| format!("zero moe_ws: {e}"))?;
        }
        // shared expert: down(silu(gate) * up), and its gate logit; the gate
        // (sigmoid, product) and the add to the routed sum are the epilogue
        // of the experts' last pass
        self.lt
            .gemm_bf16_raw(s, ws.mixed.as_ptr() as *const c_void, wsg as *const c_void, ws.sh_gate.as_ptr(), t, si, h)
            .map_err(|e| format!("shared gate: {e}"))?;
        self.lt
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
        self.lt
            .gemm_bf16_raw(s, ws.sh_gate.as_ptr() as *const c_void, wsd as *const c_void, ws.sh_out.as_ptr(), t, h, si)
            .map_err(|e| format!("shared down: {e}"))?;
        self.lt
            .gemm_bf16_raw(s, ws.mixed.as_ptr() as *const c_void, wgate as *const c_void, ws.sh_gate_sig.as_ptr(), t, 1, h)
            .map_err(|e| format!("shared expert gate: {e}"))?;
        self.cap(&format!("moe.{tag}.shared_expert"), ws.sh_out.as_ptr(), t * h);

        let dbg_e = if self.capture { ws.expert_out.as_ptr() } else { std::ptr::null_mut() };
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

        self.cap(&format!("moe.{tag}.experts"), ws.expert_out.as_ptr(), t * h);
        // the router's own logits and its decision, captured for the check
        // (`router.<layer>.*` for the trunk, `router.mtp.*` for the head)
        self.cap(
            &format!("router.{tag}.logits"),
            ws.router_logits.as_ptr(),
            t * cfg.num_experts,
        );
        self.cap_i32(
            &format!("router.{tag}.topk_indices"),
            ws.route_idx.as_ptr(),
            t * cfg.num_experts_per_tok,
        );
        self.cap(
            &format!("router.{tag}.topk_weights"),
            ws.route_w_bf16.as_ptr(),
            t * cfg.num_experts_per_tok,
        );
        Ok(())
    }
}

/// One sequence's part of a replay (see [`Engine::replay_multi`]).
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
impl Engine {
    fn record_rows(&self, dst: *mut c_void, src: *const c_void, row_bytes: usize, t: usize) -> Result<(), String> {
        let rec = self.spec_rec.as_ref().ok_or("recording without a record buffer")?;
        if t > rec.rows {
            return Err(format!("a recorded forward of {t} rows, but the record holds {}", rec.rows));
        }
        tenyak_cuda::memcpy_async(dst, src, t * row_bytes, MEMCPY_DEVICE_TO_DEVICE, &self.stream)
            .map_err(|e| format!("spec record: {e}"))
    }

    fn record_gdn(&self, gi: usize, t: usize) -> Result<(), String> {
        if !self.recording {
            return Ok(());
        }
        let rec = self.spec_rec.as_ref().ok_or("recording without a record buffer")?;
        let (qkv, a, b) = rec.gdn(gi);
        self.record_rows(qkv, self.ws.qkv.as_ptr() as *const c_void, rec.conv_dim * 2, t)?;
        self.record_rows(a, self.ws.a.as_ptr() as *const c_void, rec.hv * 2, t)?;
        self.record_rows(b, self.ws.b.as_ptr() as *const c_void, rec.hv * 2, t)
    }

    fn record_qsa(&self, qi: usize, t: usize) -> Result<(), String> {
        if !self.recording {
            return Ok(());
        }
        let rec = self.spec_rec.as_ref().ok_or("recording without a record buffer")?;
        self.record_rows(rec.qsa(qi), self.ws.idx_qk.as_ptr() as *const c_void, rec.idx_w * 2, t)
    }

    fn record_ple(&self, pi: usize, t: usize) -> Result<(), String> {
        if !self.recording {
            return Ok(());
        }
        let rec = self.spec_rec.as_ref().ok_or("recording without a record buffer")?;
        self.record_rows(rec.ple(pi), self.ws.ple_gated_n.as_ptr() as *const c_void, rec.hdim * 2, t)
    }

    /// Make sure the record holds `rows` rows.
    /// Forget every captured graph (they are re-captured on demand).
    pub(crate) fn drop_graphs(&mut self) {
        self.graphs.clear();
    }

    /// Make sure `snap_buf` holds `n` per-sequence snapshots.
    pub(crate) fn ensure_snap_segments(&mut self, n: usize) -> Result<(), String> {
        let want = n.max(1) * self.snap_seg;
        if self.snap_buf.bytes() >= want {
            return Ok(());
        }
        // recording graphs captured with the old buffer would write into freed memory
        self.graphs.retain(|k, _| !k.rec);
        self.stream.sync().map_err(|e| format!("sync: {e}"))?;
        self.snap_buf = DeviceBuf::new(want).map_err(|e| format!("snapshot buffer: {e}"))?;
        Ok(())
    }

    /// A batched forward that returns the logits of the call's rows `rows`
    /// (indices into `tokens`), in that order.
    pub(crate) fn forward_rows(&mut self, tokens: &[u32], slots: &[usize], rows: &[usize]) -> Result<Vec<f32>, String> {
        self.forward_impl(tokens, slots, rows, &[])
    }

    pub(crate) fn ensure_spec_record(&mut self, rows: usize) -> Result<(), String> {
        if self.spec_rec.as_ref().map(|r| r.rows >= rows).unwrap_or(false) {
            return Ok(());
        }
        // graphs captured with the old buffer would write into freed memory
        self.graphs.retain(|k, _| !k.rec);
        self.spec_rec = Some(crate::mtp::SpecRecord::new(&self.cfg, rows.max(8))?);
        Ok(())
    }

    /// Advance `slot`'s state by the recorded rows `r0..r0 + n` of the last
    /// recorded forward, which started at position `l0`: the DeltaNet conv and
    /// recurrence, the PLE conv, the indexer's compression groups and the KV
    /// length.  The slot's state must be the one before row `r0`; `seq_len`
    /// and the n-gram context are the caller's.
    pub(crate) fn replay_stateful(&mut self, slot: usize, l0: usize, r0: usize, n: usize) -> Result<(), String> {
        self.replay_multi(&[ReplaySeg { slot, pos0: l0 + r0, r0, n }])
    }

    /// [`Engine::replay_stateful`] for several sequences of one recorded
    /// forward at once: segment `i` advances `segs[i].slot` by the recorded
    /// rows `r0..r0 + n`, at positions `pos0..pos0 + n`.  Their rows are
    /// gathered into one contiguous batch, so the sequential ops run once for
    /// all of them.
    pub(crate) fn replay_multi(&mut self, segs: &[ReplaySeg]) -> Result<(), String> {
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
        let s = &self.stream;
        // the forward that recorded has finished, so its inputs may be overwritten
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
        // kv_len = max(pos) + 1 per sequence, uploaded per QSA layer below;
        // the host values must outlive the async copies (synced at the end)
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

        // gather each segment's recorded rows into one contiguous batch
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
                let w_conv = self.store.device_ptr(ple.conv)?;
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
                let wconv = self.store.device_ptr(gdn.conv)?;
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
                let wiq = self.store.device_ptr(qsa.index_q_norm)?;
                let wik = self.store.device_ptr(qsa.index_k_norm)?;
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
                // the attention kernel keeps kv_len = max(pos) + 1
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

    /// The n-gram context of `slot` advanced by `tokens` (the PLE hashers all
    /// share one context).
    pub(crate) fn ngram_ctx_after(&self, ctx: &[u64], tokens: &[u32]) -> Vec<u64> {
        let Some(layer) = (0..self.cfg.num_hidden_layers).find(|&l| self.cfg.ple_index_for_layer(l).is_some()) else {
            return ctx.to_vec();
        };
        let Some(hasher) = self.hashers[layer].as_ref() else { return ctx.to_vec() };
        let ids: Vec<u64> = tokens.iter().map(|x| *x as u64).collect();
        hasher.next_context(ctx, &ids)
    }
}
