//! NemoChonk text trunk. One GPU workspace serves all blocks and slots.

use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

use tenyak_cuda::bufspec::{BufBacking, BufRow, BufTable};
use tenyak_cuda::nemochonk::{self, ResidualRead, ResidualWrite};
use tenyak_cuda::{ops, DeviceBuf, Event, Stream};
use tenyak_model::config::ArchConfig;
use tenyak_model::nemochonk::{NemoConfig as C, NemoFfn, NemoMixer};
use tenyak_model::{ModelConfig, ModelStore};

use super::cuda;
use super::{
    ffn::{FfnWeights, FfnWorkspace},
    mtp::{self, NemoMtp},
    gdp::{self, GdpBanks, GdpDecodeBanks, GdpPrefillWorkspace, GdpWeights, GdpWorkspace},
    head::{HeadWeights, HeadWorkspace, ScreenWorkspace},
    moe::{MoeWeights, MoeWorkspace},
    sparse::{SparseWeights, SparseWorkspace},
    vision::NemoVisionTower,
    SparsePlan, StatePlan, StatePool,
};
use crate::coded::{coded_mode, CodedLabel, CodedMode, CodedSource, CodedState};
use crate::profile::Stage;
use crate::state::PrefixState;
use crate::runner::{DraftVocabPolicy, GraphKey, Group, ImageInput, Runtime, EXTRA_LOGITS_ROWS};
use crate::spec::ActiveDrafter;
use crate::spec_tree::DraftTree;
use crate::{Engine, KvDtype, ROW_INVARIANT_MAX_T};

#[path = "replay.rs"]
mod replay;

const SCORE_BYTES: usize = 128 << 20;

pub(crate) fn capacity(max_tokens: usize) -> usize {
    max_tokens.min(super::gdp::MAX_CHUNK_ROWS)
}

struct Read {
    logit: usize,
    norm: usize,
}
struct Write {
    logit: usize,
    retention: usize,
}

fn id(store: &ModelStore, weight: &str) -> Result<usize, String> {
    store.require(weight).map(|w| w.id)
}

impl Read {
    fn resolve(store: &ModelStore, logit: &str, norm: &str) -> Result<Self, String> {
        Ok(Self {
            logit: id(store, logit)?,
            norm: id(store, norm)?,
        })
    }

    fn launch(&self, rt: &Runtime, output: *mut c_void) -> Result<ResidualRead, String> {
        Ok(ResidualRead {
            logit: rt.store.device_ptr(self.logit)?,
            weight: rt.store.device_ptr(self.norm)?,
            output,
            mix_capture: ptr::null_mut(),
        })
    }
}

impl Write {
    fn resolve(store: &ModelStore, connection: &str) -> Result<Self, String> {
        Ok(Self {
            logit: id(store, &format!("{connection}.writer.write_logit"))?,
            retention: id(
                store,
                &format!("{connection}.writer.discount.retention_logit"),
            )?,
        })
    }

    fn launch(
        &self,
        rt: &Runtime,
        update: *const c_void,
        extra: *const c_void,
    ) -> Result<ResidualWrite, String> {
        Ok(ResidualWrite {
            logit: rt.store.device_ptr(self.logit)?,
            retention_logit: rt.store.device_ptr(self.retention)?,
            update,
            extra,
        })
    }
}

struct Block {
    mixer_read: Read,
    mixer_write: Write,
    shortcut: Option<Read>,
    ffn: Option<(Read, Write)>,
    gdp: Option<GdpWeights>,
    sparse: Option<SparseWeights>,
    moe: Option<MoeWeights>,
    ffn_w: Option<FfnWeights>,
    expert_table: Option<DeviceBuf>,
}

/// Plan from the store's tensor metadata without resolving device weights.
pub(crate) fn plan_coded(store: &ModelStore, cfg: &C, mode: CodedMode) -> CodedState {
    let mut sources = Vec::new();
    if mode != CodedMode::Off {
        let mut add = |name: &str, plain_decode: bool| {
            if let Some(info) = store.tensor(name) {
                if let [n, k] = info.shape.as_slice() {
                    sources.push((
                        CodedLabel { key: info.id, plain_decode },
                        CodedSource::StoreRows {
                            id: info.id,
                            n: *n,
                            k: *k,
                            row_offset: 0,
                        },
                    ));
                }
            }
        };
        add("output.weight", true);
        for block in &cfg.blocks {
            let l = block.sublayer;
            if block.mixer == NemoMixer::Gdp {
                add(&format!("layers.{l}.attention.input.weight"), true);
                add(&format!("layers.{l}.attention.wo.weight"), true);
            }
            if block.ffn == Some(NemoFfn::Moe) {
                add(&format!("layers.{l}.moe_input.weight"), true);
                add(&format!("layers.{l}.routed_expert_up_proj.weight"), true);
            }
        }
        if cfg.mtp_layers > 0 {
            add("mtp_layers.0.moe_input.weight", false);
            add("mtp_layers.0.routed_expert_up_proj.weight", false);
        }
    }
    CodedState::from_sources(sources, store, mode)
}

pub(crate) struct Workspace {
    pub max_tokens: usize,
    pub logits_rows: usize,
    ids: DeviceBuf,
    slots: DeviceBuf,
    positions: DeviceBuf,
    banks: DeviceBuf,
    groups: DeviceBuf,
    streams: DeviceBuf,
    input: DeviceBuf,
    shortcut: DeviceBuf,
    update: DeviceBuf,
    pub(crate) hidden: DeviceBuf,
    pub(crate) logits: DeviceBuf,
    gdp: Option<(GdpWorkspace, GdpPrefillWorkspace)>,
    pub(crate) sparse: Option<SparseWorkspace>,
    pub(crate) ffn: Option<FfnWorkspace>,
    pub(crate) moe: Option<MoeWorkspace>,
    pub(crate) head: HeadWorkspace,
    record: Option<DeviceBuf>,
    bytes: usize,
}

fn trunk_rows(cfg: &C, max_tokens: usize, logits_rows: usize) -> BufTable {
    let h = cfg.hidden * 2;
    BufTable::from_rows(
        "nemochonk trunk",
        [
            BufRow::device("ids", max_tokens * 4),
            BufRow::device("slots", max_tokens * 4),
            BufRow::device("positions", max_tokens * 4),
            BufRow::device("banks", max_tokens * 4),
            BufRow::device("groups", (max_tokens + 1) * 4),
            BufRow::device("streams", max_tokens * C::STREAMS * h),
            BufRow::device("input", max_tokens * h),
            BufRow::device("shortcut", max_tokens * h),
            BufRow::device("update", max_tokens * h),
            BufRow::device("hidden", max_tokens * h),
            BufRow::device("logits", logits_rows.max(EXTRA_LOGITS_ROWS) * cfg.vocab * 4),
        ],
    )
}

pub(crate) fn record_rows() -> usize {
    ROW_INVARIANT_MAX_T
}

fn record_bytes(cfg: &C) -> usize {
    let layers = cfg
        .blocks
        .iter()
        .filter(|b| b.mixer == NemoMixer::Gdp)
        .count();
    layers * record_rows() * gdp::PROJECTION * 2
}

fn record_table(cfg: &C) -> BufTable {
    BufTable::from_rows(
        "nemochonk verify record",
        [BufRow::device("record", record_bytes(cfg).max(4))],
    )
}

pub(crate) fn workspace_tables(
    cfg: &C,
    max_tokens: usize,
    max_len: usize,
    logits_rows: usize,
    with_record: bool,
    screen: bool,
) -> Vec<BufTable> {
    let mut tables = vec![
        trunk_rows(cfg, max_tokens, logits_rows),
        HeadWorkspace::specs(logits_rows.max(EXTRA_LOGITS_ROWS), cfg.hidden, cfg.vocab),
    ];
    if screen && ScreenWorkspace::supported(cfg.hidden, cfg.vocab) {
        tables.push(ScreenWorkspace::specs(
            logits_rows.max(EXTRA_LOGITS_ROWS),
            cfg.hidden,
            cfg.vocab,
        ));
    }
    if cfg.blocks.iter().any(|b| b.mixer == NemoMixer::Gdp) {
        tables.extend([
            GdpWorkspace::specs(max_tokens),
            GdpPrefillWorkspace::specs(max_tokens),
        ]);
    }
    if cfg.attention_layers().next().is_some() {
        tables.push(SparseWorkspace::specs(
            max_tokens,
            cfg.hidden,
            max_len,
            cfg.index_topk,
            SCORE_BYTES,
        ));
    }
    if cfg.blocks.iter().any(|b| b.ffn.is_some()) {
        tables.push(FfnWorkspace::specs(
            max_tokens,
            cfg.hidden,
            cfg.dense.max(cfg.expert_hidden),
        ));
    }
    let moe_layers = cfg
        .blocks
        .iter()
        .filter(|b| b.ffn == Some(NemoFfn::Moe))
        .count();
    if moe_layers > 0 {
        tables.push(MoeWorkspace::specs(cfg, max_tokens));
        tables.push(BufTable::from_rows(
            "nemochonk expert tables",
            (0..moe_layers)
                .map(|i| BufRow::device_at("table", i, cfg.experts * 4 * size_of::<u64>())),
        ));
    }
    if with_record && record_bytes(cfg) > 0 {
        tables.push(record_table(cfg));
    }
    tables
}

impl Workspace {
    fn new(
        cfg: &C,
        max_tokens: usize,
        max_len: usize,
        logits_rows: usize,
        with_record: bool,
        screen: bool,
    ) -> Result<Self, String> {
        let table = trunk_rows(cfg, max_tokens, logits_rows);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let mut alloc = |name| cur.alloc_device(name, None).map_err(|e| e.to_string());
        let ws = Self {
            max_tokens,
            logits_rows,
            ids: alloc("ids")?,
            slots: alloc("slots")?,
            positions: alloc("positions")?,
            banks: alloc("banks")?,
            groups: alloc("groups")?,
            streams: alloc("streams")?,
            input: alloc("input")?,
            shortcut: alloc("shortcut")?,
            update: alloc("update")?,
            hidden: alloc("hidden")?,
            logits: alloc("logits")?,
            gdp: cfg
                .blocks
                .iter()
                .any(|b| b.mixer == NemoMixer::Gdp)
                .then(|| {
                    Ok::<_, String>((
                        GdpWorkspace::new(max_tokens)?,
                        GdpPrefillWorkspace::new(max_tokens)?,
                    ))
                })
                .transpose()?,
            sparse: cfg
                .attention_layers()
                .next()
                .map(|_| {
                    SparseWorkspace::new(
                        max_tokens,
                        cfg.hidden,
                        max_len,
                        cfg.index_topk,
                        SCORE_BYTES,
                    )
                })
                .transpose()?,
            ffn: cfg
                .blocks
                .iter()
                .any(|b| b.ffn.is_some())
                .then(|| {
                    FfnWorkspace::new(max_tokens, cfg.hidden, cfg.dense.max(cfg.expert_hidden))
                })
                .transpose()?,
            moe: cfg
                .blocks
                .iter()
                .any(|b| b.ffn == Some(NemoFfn::Moe))
                .then(|| MoeWorkspace::new(cfg, max_tokens))
                .transpose()?,
            head: HeadWorkspace::new(
                logits_rows.max(EXTRA_LOGITS_ROWS),
                cfg.hidden,
                cfg.vocab,
                screen,
            )?,
            record: (with_record && record_bytes(cfg) > 0)
                .then(|| {
                    let table = record_table(cfg);
                    let mut cur = table.cursor().map_err(|e| e.to_string())?;
                    let buf = cur
                        .alloc_device("record", None)
                        .map_err(|e| e.to_string())?;
                    cur.finish().map_err(|e| e.to_string())?;
                    Ok::<_, String>(buf)
                })
                .transpose()?,
            bytes: workspace_tables(cfg, max_tokens, max_len, logits_rows, with_record, screen)
                .iter()
                .map(|t| {
                    t.total(BufBacking::Device)
                        .expect("NemoChonk workspace bytes")
                })
                .sum(),
        };
        cur.finish().map_err(|e| e.to_string())?;
        Ok(ws)
    }

    pub(crate) fn device_bytes(&self) -> usize {
        self.bytes
    }

    /// Load the cuBLASLt kernels and CUDA modules the first prefill would
    /// otherwise load lazily (~0.2 s).  The operands are workspace buffers no
    /// request has used yet, and nothing reads the results.
    fn warmup(
        &self,
        cfg: &C,
        stream: &tenyak_cuda::Stream,
        lt: &tenyak_cuda::Lt,
    ) -> Result<(), String> {
        let (Some((gdp, prefill)), Some(moe)) = (&self.gdp, &self.moe) else {
            return Ok(());
        };
        let (rows, h) = (self.max_tokens, cfg.hidden);
        let gdp_out = C::GDP_HEADS * C::GDP_V;
        let stacked = moe.experts + moe.latent;
        // The GDP prefill buffer stands in for every weight.  Tiny check models
        // are narrower than these operands and need no warm-up.
        let weight = prefill.expanded_ptr();
        let widest = gdp::PROJECTION.max(gdp_out).max(stacked) * h * 2;
        if gdp_out.max(moe.latent) > h || prefill.expanded_bytes() < widest {
            return Ok(());
        }
        let at = |e| format!("NemoChonk warm-up: CUDA error {e}");
        let (a, update) = (self.shortcut.as_ptr(), self.update.as_ptr());
        for (out, n, k) in [
            (gdp.projection_mut(), gdp::PROJECTION, h),
            (update, h, gdp_out),
            (update, h, moe.latent),
        ] {
            lt.gemm_bf16_raw(stream, a, weight, out, rows, n, k)
                .map_err(at)?;
        }
        let router = moe.stacked_tmp.as_ptr() as *mut f32;
        lt.gemm_bf16_f32(stream, a, weight, router, rows, stacked, h)
            .map_err(at)?;
        moe.warmup(stream)?;
        nemochonk::residual(
            stream,
            self.streams.as_ptr(),
            None,
            ResidualRead {
                logit: a as *const c_void,
                weight: a as *const c_void,
                output: self.input.as_ptr(),
                mix_capture: ptr::null_mut(),
            },
            None,
            1,
            h,
        )
        .map_err(at)?;
        stream.sync().map_err(at)
    }
}

pub struct NemoRunner {
    pub(crate) cfg: C,
    blocks: Vec<Block>,
    pub(crate) embed: usize,
    readout: Read,
    head: HeadWeights,
    expert_tables_ready: bool,
    pub(crate) capture_stream_tail: bool,
    last_rows: usize,
    pub(crate) state: StatePool,
    pub(crate) ws: Workspace,
    pub(crate) drafter: ActiveDrafter,
    pub(crate) coded: CodedState,
    moe_stream: Stream,
    moe_start_ev: Event,
    moe_done_ev: Event,
    pub(crate) vision: Option<NemoVisionTower>,
    vision_config: Option<tenyak_model::NemoVisionConfig>,
    pub(crate) image_token_id: Option<u64>,
    pub(crate) vision_out: Option<DeviceBuf>,
    /// Per slot, `(token index in the sequence's last chunk, image embedding
    /// row)` for the `[IMG]` tokens of the last forward (consumed by the MTP
    /// prefill sync before the next forward).
    pub(crate) image_sync: Vec<Vec<(usize, usize)>>,
}

impl NemoRunner {
    pub(crate) fn image_sync_for(&self, slot: usize) -> &[(usize, usize)] {
        self.image_sync.get(slot).map_or(&[], |v| v.as_slice())
    }
}

fn vision_out_row(bytes: usize) -> Result<DeviceBuf, String> {
    let table = BufTable::from_rows(
        "nemochonk vision_out",
        [BufRow::device("vision_out", bytes.max(256))],
    );
    let mut cur = table.cursor().map_err(|e| e.to_string())?;
    let buf = crate::vision::alloc(&mut cur, "vision_out", "nemochonk vision_out")?;
    cur.finish().map_err(|e| e.to_string())?;
    Ok(buf)
}

#[derive(Clone, Copy)]
struct Batch {
    start: usize,
    rows: usize,
    /// Contiguous prefill uses an explicit cache origin. Decode reads the
    /// staged slot, position, bank and group arrays, which may change on
    /// graph replay.
    origin: Option<(usize, usize)>,
    max_vis: usize,
    ngroups: usize,
    tree: Option<TreeExec>,
}

/// Fixed tree metadata for the short-context two-leaf verifier.
#[derive(Clone, Copy)]
struct TreeExec {
    base: usize,
    primary_len: usize,
    alt_row: usize,
}

impl NemoRunner {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        model: &ModelConfig,
        store: &ModelStore,
        max_tokens: usize,
        slots: usize,
        max_len: usize,
        logits_rows: usize,
        paged: bool,
        kv_dtype: KvDtype,
        include_mtp: bool,
        stream: &tenyak_cuda::Stream,
        lt: &tenyak_cuda::Lt,
        plan: &crate::memplan::MemoryPlan,
    ) -> Result<Self, String> {
        let ArchConfig::NemoChonk(cfg) = &model.arch else {
            unreachable!()
        };
        let vision_config = match &model.vision {
            Some(tenyak_model::VisionArchConfig::Nemo(v)) => Some(v.clone()),
            Some(_) => return Err("NemoChonk runner received a non-NemoChonk vision_config".into()),
            None => None,
        };
        let image_token_id = model.image_token_id;
        if max_tokens == 0 || logits_rows == 0 {
            return Err("NemoChonk needs nonzero row budgets".into());
        }
        let max_tokens = capacity(max_tokens);
        let mtp_built = include_mtp
            && cfg.mtp_layers > 0
            && store.tensor("mtp_linear.weight").is_some();
        let granularity = if paged {
            let g = tenyak_cuda::VmmRange::granularity();
            if g == 0 {
                return Err("kv_k: the CUDA virtual memory API is not available".into());
            }
            g
        } else {
            1
        };
        let state = StatePool::build(
            cfg,
            &StatePlan::with_granularity(cfg, slots, max_len, paged, kv_dtype, granularity)?,
        )?;
        let mtp_sparse = if mtp_built {
            Some(SparsePlan::new(
                slots,
                max_len,
                cfg.mtp_layers,
                paged,
                kv_dtype,
                granularity,
            )?)
        } else {
            None
        };
        let screen = plan.nemo_screen();
        let ws = Workspace::new(cfg, max_tokens, max_len, logits_rows, mtp_built, screen)?;
        ws.warmup(cfg, stream, lt)?;
        let mut coded = plan_coded(store, cfg, coded_mode());
        if !plan.effective().dense_coded {
            coded.disable_silent();
        }
        coded.arm_slab_report();
        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        for block in &cfg.blocks {
            let l = block.sublayer;
            let attn = format!("layers.{l}.attention_connection");
            let is_moe = block.ffn == Some(NemoFfn::Moe);
            let ffn = match block.ffn {
                Some(NemoFfn::Moe) => Some(l),
                Some(NemoFfn::Dense(f)) => Some(f),
                None => None,
            }
            .map(|f| {
                let conn = format!("layers.{f}.ffn_connection");
                Ok::<_, String>((
                    Read::resolve(
                        store,
                        &format!("{conn}.reader.read_logit"),
                        &format!("layers.{f}.ffn_norm.weight"),
                    )?,
                    Write::resolve(store, &conn)?,
                ))
            })
            .transpose()?;
            let (gdp, sparse) = match block.mixer {
                NemoMixer::Gdp => (Some(GdpWeights::resolve(store, l)?), None),
                NemoMixer::Sparse => (
                    None,
                    Some(SparseWeights::resolve(
                        store,
                        &format!("layers.{l}.attention"),
                    )?),
                ),
            };
            let moe_w = is_moe
                .then(|| MoeWeights::resolve(store, &format!("layers.{l}"), cfg))
                .transpose()?;
            let ffn_w = match block.ffn {
                Some(NemoFfn::Dense(f)) => Some(FfnWeights::resolve(
                    store,
                    &format!("layers.{f}.ffn.ffn"),
                )?),
                Some(NemoFfn::Moe) => Some(FfnWeights::resolve(
                    store,
                    &format!("layers.{l}.shared_experts"),
                )?),
                None => None,
            };
            blocks.push(Block {
                mixer_read: Read::resolve(
                    store,
                    &format!("{attn}.reader.read_logit"),
                    &format!("layers.{l}.attention_norm.weight"),
                )?,
                mixer_write: Write::resolve(store, &attn)?,
                shortcut: is_moe
                    .then(|| {
                        Read::resolve(
                            store,
                            &format!("layers.{l}.shortcut_moe_reader.read_logit"),
                            &format!("layers.{l}.shortcut_moe_pre_norm.weight"),
                        )
                    })
                    .transpose()?,
                ffn,
                gdp,
                sparse,
                moe: moe_w,
                ffn_w,
                expert_table: is_moe
                    .then(|| {
                        cuda("", 
                            "expert table allocation",
                            DeviceBuf::new(cfg.experts * 4 * size_of::<u64>()),
                        )
                    })
                    .transpose()?,
            });
        }
        let drafter = match mtp_sparse {
            Some(plan) => ActiveDrafter::new(NemoMtp::new(
                cfg,
                store,
                slots,
                mtp::max_rows(max_tokens),
                plan,
                lt,
                stream,
            )?),
            None => ActiveDrafter::default(),
        };
        if let Ok(info) = tenyak_cuda::device_info() {
            let claimed = plan.layout.warm_claim_without_slab as usize
                + coded.planned_bytes_dense();
            let budget = info.total_mem.saturating_sub(claimed) as u64;
            store.set_warm_budget(budget);
        }
        let moe_stream = Stream::new_nonblocking()
            .map_err(|e| format!("NemoChonk MoE side stream: CUDA error {e}"))?;
        let moe_start_ev =
            Event::new().map_err(|e| format!("NemoChonk MoE start event: CUDA error {e}"))?;
        let moe_done_ev =
            Event::new().map_err(|e| format!("NemoChonk MoE done event: CUDA error {e}"))?;
        Ok(Self {
            cfg: (**cfg).clone(),
            blocks,
            readout: Read::resolve(store, "wide_residual_readout.read_logit", "norm.weight")?,
            head: HeadWeights::resolve(store)?,
            embed: id(store, "tok_embeddings.weight")?,
            state,
            ws,
            drafter,
            coded,
            moe_stream,
            moe_start_ev,
            moe_done_ev,
            expert_tables_ready: false,
            capture_stream_tail: false,
            last_rows: 0,
            vision: None,
            vision_config,
            image_token_id,
            vision_out: None,
            image_sync: vec![Vec::new(); slots],
        })
    }

    pub(crate) fn enable_vision(
        &mut self,
        rt: &mut Runtime,
        max_patches: usize,
    ) -> Result<(), String> {
        if max_patches == 0 {
            return Err("enable_vision: max_patches must be > 0".into());
        }
        let vcfg = self
            .vision_config
            .clone()
            .ok_or("the checkpoint has no NemoChonk vision_config")?;
        if vcfg.text_hidden_size != self.cfg.hidden {
            return Err(format!(
                "vision text_hidden_size {} != text hidden_size {}",
                vcfg.text_hidden_size, self.cfg.hidden
            ));
        }
        let tower = NemoVisionTower::load_with_lt(
            Arc::clone(&rt.store),
            &vcfg,
            max_patches,
            rt.lt.clone(),
        )?;
        let out_bytes = max_patches
            .div_ceil(vcfg.spatial_merge_size * vcfg.spatial_merge_size)
            .max(1)
            * self.cfg.hidden
            * 2;
        let vision_out = vision_out_row(out_bytes)?;
        self.vision = Some(tower);
        self.vision_out = Some(vision_out);
        rt.drop_graphs();
        Ok(())
    }

    /// Verify-forward cost in milliseconds at 8k context, measured on the real
    /// checkpoint for 1, 2, 4, 8 and 16 rows (linear between those points).
    pub(crate) fn step_cost(&self, rows: usize) -> f64 {
        const ROWS: [usize; 5] = [1, 2, 4, 8, 16];
        const MS: [f64; 5] = [36.292, 40.799, 45.695, 56.188, 72.754];
        if rows <= ROWS[0] {
            return MS[0];
        }
        for i in 1..ROWS.len() {
            if rows <= ROWS[i] {
                let frac = (rows - ROWS[i - 1]) as f64 / (ROWS[i] - ROWS[i - 1]) as f64;
                return MS[i - 1] + frac * (MS[i] - MS[i - 1]);
            }
        }
        let slope = (MS[4] - MS[3]) / (ROWS[4] - ROWS[3]) as f64;
        MS[4] + (rows - ROWS[4]) as f64 * slope
    }

    pub(crate) fn draft_vocab_policy(&self) -> DraftVocabPolicy {
        DraftVocabPolicy {
            draft_prefix: mtp::DRAFT_PREFIX,
            special_first: self.cfg.vocab as u32,
            unpadded_vocab: self.cfg.vocab,
        }
    }

    /// What a stored prefix depends on: config fields, block pattern, shard
    /// manifest, KV geometry, the drafter and its aux bank.
    pub(crate) fn prefix_fingerprint(&self, rt: &Runtime) -> [u8; 32] {
        let mut h = crate::fingerprint::base(rt.common_cfg.arch, &rt.model_cfg.quant, &rt.store.dir);
        let c = &self.cfg;
        for v in [
            c.hidden,
            c.dense,
            c.vocab,
            c.experts,
            c.expert_topk,
            c.expert_hidden,
            c.expert_latent,
            c.index_topk,
            c.mtp_layers,
            c.vision_layers,
            c.max_context,
        ] {
            h.update_u64(v as u64);
        }
        h.update_u64(c.blocks.len() as u64);
        for b in &c.blocks {
            h.update_u64(b.sublayer as u64);
            h.update_u64(match b.mixer {
                NemoMixer::Gdp => 0,
                NemoMixer::Sparse => 1,
            });
            let ffn = match b.ffn {
                None => (0, 0),
                Some(NemoFfn::Dense(l)) => (1, l as u64),
                Some(NemoFfn::Moe) => (2, 0),
            };
            h.update_u64(ffn.0);
            h.update_u64(ffn.1);
        }
        crate::fingerprint::shard_manifest(&mut h, &rt.store.shards);
        let (range_count, pieces) = if self.state.slots == 0 {
            (0, None)
        } else {
            let sizes: Vec<usize> = self
                .state
                .pieces_at(0)
                .into_iter()
                .chain(self.drafter.prefix_pieces(0))
                .map(|p| p.1)
                .collect();
            let aux = crate::runner::aux_ranges(&self.drafter, 0, 0, 0).len();
            (
                self.state.kv_ranges(0, 0).len() + self.state.idx_ranges(0, 0).len() + aux,
                Some(sizes),
            )
        };
        crate::fingerprint::kv_geometry(
            &mut h,
            self.state.plan.sparse.dtype,
            self.state.plan.sparse.kv_row,
            range_count,
            self.prefix_kv_token_bytes(),
            pieces.as_deref(),
        );
        if self.drafter.is::<NemoMtp>() {
            h.update_u64(1);
            h.update_u64(c.mtp_layers as u64);
            h.update_u64(c.mtp_depth as u64);
        } else {
            h.update_u64(0);
        }
        crate::fingerprint::aux_banks(&mut h, &self.drafter.aux_layout());
        h.finish()
    }

    pub(crate) fn prefix_kv_token_bytes(&self) -> usize {
        let mut per = PrefixState::kv_token_bytes(&self.state);
        if let Some(mtp) = self.drafter.get::<NemoMtp>() {
            per += mtp.state.kv_token_bytes();
        }
        per
    }

    pub(crate) fn gdp_layer_count(&self) -> usize {
        self.cfg
            .blocks
            .iter()
            .filter(|b| b.mixer == NemoMixer::Gdp)
            .count()
    }

    fn advance_coded(&mut self, rt: &mut crate::runner::Runtime) {
        self.coded.advance(&mut crate::coded::LateCtx {
            plan: &mut rt.memory_plan,
            store: &rt.store,
            trunk_bank: &self.state.sparse,
            drafter_bank: self.drafter.kv_bank(),
            slots: self.state.slots,
        });
    }

    pub(crate) fn has_record(&self) -> bool {
        self.ws.record.is_some()
    }

    fn record_projection(&self, rt: &Runtime, gdp_index: usize, rows: usize) -> Result<(), String> {
        let record = self
            .ws
            .record
            .as_ref()
            .ok_or("NemoChonk verify record is not allocated")?;
        let ws = &self.ws.gdp.as_ref().ok_or("no GDP workspace")?.0;
        if rows > record_rows() {
            return Err(format!(
                "NemoChonk verify record holds {} rows, got {rows}",
                record_rows()
            ));
        }
        let bytes = rows * gdp::PROJECTION * 2;
        let per_layer = record_rows() * gdp::PROJECTION * 2;
        let dst = unsafe {
            (record.as_ptr() as *mut u8).add(gdp_index * per_layer) as *mut c_void
        };
        crate::state::copy_device_to_device(&rt.stream, dst, ws.projection_ptr(), bytes)
    }

    /// Upload the replay's slot, bank and group arrays once for a sequence;
    /// every GDP layer's replay reads the same arrays.
    pub(crate) fn upload_replay_rows(
        &self,
        rows: usize,
        slot: usize,
        input_bank: usize,
    ) -> Result<(), String> {
        let slots = vec![slot as i32; rows];
        let banks = vec![input_bank as i32; rows];
        let groups = [0i32, rows as i32];
        self.ws
            .slots
            .copy_from_host(&slots)
            .map_err(|e| e.to_string())?;
        self.ws
            .banks
            .copy_from_host(&banks)
            .map_err(|e| e.to_string())?;
        self.ws
            .groups
            .copy_from_host(&groups)
            .map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Replay one GDP layer's conv and state kernels over accepted rows of its
    /// recorded projection.
    pub(crate) fn replay_gdp(
        &self,
        rt: &Runtime,
        gdp_index: usize,
        row_off: usize,
        rows: usize,
    ) -> Result<(), String> {
        let record = self
            .ws
            .record
            .as_ref()
            .ok_or("NemoChonk verify record is not allocated")?;
        if rows > record_rows() || row_off + rows > record_rows() {
            return Err(format!(
                "NemoChonk replay rows {row_off}+{rows} outside record of {}",
                record_rows()
            ));
        }
        let per_layer = record_rows() * gdp::PROJECTION * 2;
        let proj = unsafe {
            (record.as_ptr() as *const u8)
                .add(gdp_index * per_layer + row_off * gdp::PROJECTION * 2)
                .cast::<c_void>()
        };
        let weights = self
            .blocks
            .iter()
            .filter(|b| b.gdp.is_some())
            .nth(gdp_index)
            .and_then(|b| b.gdp.as_ref())
            .ok_or("NemoChonk GDP layer index out of range")?;
        let (workspace, _) = self.ws.gdp.as_ref().ok_or("no GDP workspace")?;
        let state = GdpDecodeBanks {
            conv: [
                self.state.conv_base(gdp_index, 0),
                self.state.conv_base(gdp_index, 1),
            ],
            state: [
                self.state.gdp_base(gdp_index, 0),
                self.state.gdp_base(gdp_index, 1),
            ],
        };
        workspace.replay(
            &rt.stream,
            &rt.store,
            weights,
            state,
            self.ws.slots.as_ptr().cast(),
            self.ws.banks.as_ptr().cast(),
            self.ws.groups.as_ptr().cast(),
            1,
            proj,
            rows,
        )
    }

    fn residual(
        &self,
        rt: &Runtime,
        rows: usize,
        write: Option<ResidualWrite>,
        first: &Read,
        second: Option<&Read>,
        output: *mut c_void,
    ) -> Result<(), String> {
        cuda("", 
            "residual",
            nemochonk::residual(
                &rt.stream,
                self.ws.streams.as_ptr(),
                write,
                first.launch(rt, output)?,
                second
                    .map(|r| r.launch(rt, self.ws.shortcut.as_ptr()))
                    .transpose()?,
                rows,
                self.cfg.hidden,
            ),
        )
    }

    fn next_reads(
        &self,
        rt: &Runtime,
        batch: Batch,
        next: usize,
        write: Option<ResidualWrite>,
    ) -> Result<(), String> {
        if let Some(block) = self.blocks.get(next) {
            self.residual(
                rt,
                batch.rows,
                write,
                &block.mixer_read,
                block.shortcut.as_ref(),
                self.ws.input.as_ptr(),
            )
        } else {
            let output = self
                .ws
                .hidden
                .as_ptr()
                .wrapping_byte_add(batch.start * self.cfg.hidden * 2);
            self.residual(rt, batch.rows, write, &self.readout, None, output)
        }
    }

    fn cap(&self, rt: &Runtime, name: &str, data: *mut c_void, n: usize) {
        if !self.capture_stream_tail {
            rt.cap(name, data, n);
        } else if name.contains(".streams_after_") {
            let width = self.cfg.hidden * C::STREAMS;
            rt.cap(name, data.wrapping_byte_add((n - width) * 2), width);
        }
    }

    fn mixer(&self, rt: &Runtime, batch: Batch, index: usize, bank: usize) -> Result<(), String> {
        let s = &rt.stream;
        let h = self.cfg.hidden;
        let t = batch.rows;
        let spec = &self.cfg.blocks[index];
        let block = &self.blocks[index];
        let input = self.ws.input.as_ptr();
        let update = self.ws.update.as_ptr();
        let slots = self
            .ws
            .slots
            .as_ptr()
            .wrapping_byte_add(batch.start * 4)
            .cast();
        let positions = self
            .ws
            .positions
            .as_ptr()
            .wrapping_byte_add(batch.start * 4)
            .cast();
        let banks = self
            .ws
            .banks
            .as_ptr()
            .wrapping_byte_add(batch.start * 4)
            .cast();
        let groups = self.ws.groups.as_ptr().cast();
        match spec.mixer {
            NemoMixer::Gdp => {
                let (workspace, prefill) = self.ws.gdp.as_ref().unwrap();
                let weights = block.gdp.as_ref().unwrap();
                if let Some((slot, _)) = batch.origin {
                    let live = self.state.live_bank(slot);
                    let state = GdpBanks {
                        conv_in: self.state.conv_bank(bank, slot, live),
                        conv_out: self.state.conv_bank(bank, slot, 1 - live),
                        input: self.state.gdp_bank(bank, slot, live).cast(),
                        output: self.state.gdp_bank(bank, slot, 1 - live).cast(),
                    };
                    workspace.prefill(
                        s,
                        &rt.lt,
                        &rt.store,
                        weights,
                        prefill,
                        state,
                        input,
                        update,
                        t,
                        h,
                        None,
                    )?;
                } else {
                    let state = GdpDecodeBanks {
                        conv: [
                            self.state.conv_base(bank, 0),
                            self.state.conv_base(bank, 1),
                        ],
                        state: [
                            self.state.gdp_base(bank, 0),
                            self.state.gdp_base(bank, 1),
                        ],
                    };
                    if let Some(tree) = batch.tree {
                        workspace.decode_tree(
                            s,
                            &rt.store,
                            weights,
                            Some((rt.lt.as_ref(), &self.coded)),
                            state,
                            slots,
                            banks,
                            input,
                            update,
                            t,
                            h,
                            tree.primary_len,
                            tree.alt_row,
                            None,
                        )?;
                    } else {
                        workspace.decode(
                            s,
                            &rt.store,
                            weights,
                            Some((rt.lt.as_ref(), &self.coded)),
                            state,
                            slots,
                            banks,
                            groups,
                            batch.ngroups,
                            input,
                            update,
                            t,
                            h,
                            None,
                        )?;
                    }
                    if rt.recording {
                        self.record_projection(rt, bank, t)?;
                    }
                }
                rt.gmark(Stage::DeltaNet);
            }
            NemoMixer::Sparse => {
                let ws = self.ws.sparse.as_ref().unwrap();
                let weights = block.sparse.as_ref().unwrap();
                let state = self.state.sparse_state(bank, 0);
                if let Some((slot, pos)) = batch.origin {
                    ws.prefill(s, &rt.store, weights, state, slot, input, update, pos, t)?;
                } else if let Some(tree) = batch.tree {
                    ws.decode_tree(
                        s,
                        &rt.store,
                        weights,
                        state,
                        input,
                        update,
                        t,
                        slots,
                        positions,
                        tree.base,
                        batch.max_vis,
                    )?;
                } else {
                    ws.decode(
                        s,
                        &rt.store,
                        weights,
                        state,
                        input,
                        update,
                        t,
                        slots,
                        positions,
                        batch.max_vis,
                    )?;
                }
                rt.gmark(Stage::QsaAttention);
            }
        }
        Ok(())
    }

    fn max_vis(&self, visible: usize) -> usize {
        if visible <= self.cfg.index_topk {
            self.cfg.index_topk.min(self.state.max_len)
        } else {
            visible.next_power_of_two().min(self.state.max_len)
        }
    }

    fn fill_expert_table(&self, rt: &Runtime, i: usize) -> Result<(), String> {
        let block = &self.blocks[i];
        if let (Some(table), Some(weights)) = (&block.expert_table, &block.moe) {
            MoeWorkspace::fill_table(&rt.store, weights, table)?;
        }
        Ok(())
    }

    #[inline]
    fn block(
        &self,
        rt: &Runtime,
        batch: Batch,
        i: usize,
        bank: usize,
        shortcut: *mut c_void,
    ) -> Result<(), String> {
        let s = &rt.stream;
        let h = self.cfg.hidden;
        let t = batch.rows;
        let input = self.ws.input.as_ptr();
        let update = self.ws.update.as_ptr();
        let spec = &self.cfg.blocks[i];
        let block = &self.blocks[i];
        let overlap_moe = batch.origin.is_none()
            && matches!(spec.ffn, Some(NemoFfn::Moe))
            && self.ws.moe.is_some()
            && shortcut != input;
        if overlap_moe {
            let moe = self.ws.moe.as_ref().unwrap();
            let weights = block.moe.as_ref().unwrap();
            let table = block.expert_table.as_ref().unwrap();
            let coded_input = self.coded.get(weights.input);
            let coded_up = self.coded.get(weights.up).map(|cm| (rt.lt.as_ref(), cm));
            self.moe_start_ev
                .record(s)
                .map_err(|e| format!("NemoChonk MoE start record: CUDA error {e}"))?;
            self.moe_stream
                .wait_event(&self.moe_start_ev)
                .map_err(|e| format!("NemoChonk MoE stream wait: CUDA error {e}"))?;
            let moe_res = moe.routed_decode(
                &self.moe_stream,
                &rt.store,
                weights,
                coded_input,
                coded_up,
                table,
                shortcut,
                t,
            );
            let done_res = self
                .moe_done_ev
                .record(&self.moe_stream)
                .map_err(|e| format!("NemoChonk MoE done record: CUDA error {e}"));
            if let Err(e) = moe_res.and(done_res) {
                let _ = self.moe_done_ev.record(&self.moe_stream);
                let _ = s.wait_event(&self.moe_done_ev);
                return Err(e);
            }
        }
        let main_res = (|| -> Result<(), String> {
            self.mixer(rt, batch, i, bank)?;
            self.cap(rt, &format!("block.{i}.mixer_out"), update, t * h);
            let mixer_write = Some(block.mixer_write.launch(rt, update, ptr::null())?);
            if let Some((ffn_read, ffn_write)) = &block.ffn {
                self.residual(rt, t, mixer_write, ffn_read, None, input)?;
                self.cap(
                    rt,
                    &format!("block.{i}.streams_after_mixer"),
                    self.ws.streams.as_ptr(),
                    t * C::STREAMS * h,
                );
                self.cap(rt, &format!("block.{i}.ffn_input"), input, t * h);
                let extra = match spec.ffn.expect("FFN connection") {
                    NemoFfn::Dense(_) => ptr::null_mut(),
                    NemoFfn::Moe => {
                        let moe = self.ws.moe.as_ref().unwrap();
                        if !overlap_moe {
                            let weights = block.moe.as_ref().unwrap();
                            let table = block.expert_table.as_ref().unwrap();
                            if batch.origin.is_some() {
                                moe.routed_prefill(
                                    s,
                                    &rt.lt,
                                    &rt.store,
                                    weights,
                                    table,
                                    shortcut,
                                    t,
                                )?;
                            } else {
                                let coded_input = self.coded.get(weights.input);
                                let coded_up =
                                    self.coded.get(weights.up).map(|cm| (rt.lt.as_ref(), cm));
                                moe.routed_decode(
                                    s,
                                    &rt.store,
                                    weights,
                                    coded_input,
                                    coded_up,
                                    table,
                                    shortcut,
                                    t,
                                )?;
                            }
                        }
                        moe.routed_out.as_ptr()
                    }
                };
                let weights = block.ffn_w.as_ref().unwrap();
                let ffn = self.ws.ffn.as_ref().unwrap();
                if batch.origin.is_some() {
                    ffn.prefill(s, &rt.store, weights, input, update, t)?;
                } else {
                    ffn.decode(s, &rt.store, weights, input, update, t)?;
                }
                if overlap_moe {
                    s.wait_event(&self.moe_done_ev)
                        .map_err(|e| format!("NemoChonk MoE join wait: CUDA error {e}"))?;
                }
                if matches!(spec.ffn, Some(NemoFfn::Moe)) && !self.capture_stream_tail {
                    let moe = self.ws.moe.as_ref().unwrap();
                    rt.cap_f32(
                        &format!("block.{i}.router_logits"),
                        moe.router_logits.as_ptr(),
                        t * self.cfg.experts,
                    );
                    rt.cap_i32(
                        &format!("block.{i}.topk_ids"),
                        moe.topk_ids.as_ptr(),
                        t * self.cfg.expert_topk,
                    );
                    rt.cap_f32(
                        &format!("block.{i}.topk_weights"),
                        moe.topk_weights.as_ptr(),
                        t * self.cfg.expert_topk,
                    );
                    self.cap(
                        rt,
                        &format!("block.{i}.routed_input"),
                        moe.latent_in.as_ptr(),
                        t * self.cfg.expert_latent,
                    );
                    rt.cap_f32(
                        &format!("block.{i}.routed_weighted"),
                        moe.latent_sum.as_ptr(),
                        t * self.cfg.expert_latent,
                    );
                    self.cap(
                        rt,
                        &format!("block.{i}.routed_output"),
                        moe.routed_out.as_ptr(),
                        t * h,
                    );
                }
                rt.gmark(Stage::Moe);
                let capture = if extra.is_null() {
                    "mlp_output"
                } else {
                    "shared_output"
                };
                self.cap(rt, &format!("block.{i}.{capture}"), update, t * h);
                self.next_reads(rt, batch, i + 1, Some(ffn_write.launch(rt, update, extra)?))?;
                self.cap(
                    rt,
                    &format!("block.{i}.streams_after_ffn"),
                    self.ws.streams.as_ptr(),
                    t * C::STREAMS * h,
                );
            } else {
                self.next_reads(rt, batch, i + 1, mixer_write)?;
                self.cap(
                    rt,
                    &format!("block.{i}.streams_after_mixer"),
                    self.ws.streams.as_ptr(),
                    t * C::STREAMS * h,
                );
            }
            Ok(())
        })();
        if let Err(e) = main_res {
            if overlap_moe {
                let _ = s.wait_event(&self.moe_done_ev);
            }
            return Err(e);
        }
        Ok(())
    }

    fn trunk(
        &self,
        rt: &Runtime,
        batch: Batch,
        splice: Option<(&[usize], *const c_void)>,
    ) -> Result<(), String> {
        let s = &rt.stream;
        let h = self.cfg.hidden;
        let t = batch.rows;
        let ids = self.ws.ids.as_ptr().wrapping_byte_add(batch.start * 4);
        let input = self.ws.input.as_ptr();
        cuda("", 
            "embedding",
            ops::gather_rows(s, rt.store.device_ptr(self.embed)?, ids, input, t, h),
        )?;
        if let Some((positions, embeds)) = splice {
            unsafe {
                crate::vision::splice_image_embeddings_device_ptr(s, embeds, positions, input, h)?;
            }
        }
        self.cap(rt, "embedding", input, t * h);
        cuda("", 
            "embedding streams",
            ops::repeat_streams(s, input, self.ws.streams.as_ptr(), t, h, C::STREAMS),
        )?;
        self.next_reads(rt, batch, 0, None)?;
        let (mut gdp_index, mut sparse_index) = (0, 0);
        for (i, (spec, block)) in self.cfg.blocks.iter().zip(&self.blocks).enumerate() {
            self.cap(rt, &format!("block.{i}.entry.mixer_normed"), input, t * h);
            if block.shortcut.is_some() {
                self.cap(
                    rt,
                    &format!("block.{i}.entry.shortcut_normed"),
                    self.ws.shortcut.as_ptr(),
                    t * h,
                );
            }
            let bank = match spec.mixer {
                NemoMixer::Gdp => {
                    let bank = gdp_index;
                    gdp_index += 1;
                    bank
                }
                NemoMixer::Sparse => {
                    let bank = sparse_index;
                    sparse_index += 1;
                    bank
                }
            };
            self.block(rt, batch, i, bank, self.ws.shortcut.as_ptr())?;
        }
        self.cap(
            rt,
            "final_hidden",
            self.ws
                .hidden
                .as_ptr()
                .wrapping_byte_add(batch.start * h * 2),
            t * h,
        );
        Ok(())
    }

    fn project(&self, rt: &Runtime, rows: usize, decode: bool, greedy: bool) -> Result<(), String> {
        self.ws.head.project(
            &rt.stream,
            &rt.lt,
            &rt.store,
            &self.head,
            decode.then(|| self.coded.get(self.head.weight)).flatten(),
            self.ws.hidden.as_ptr(),
            rows,
            self.ws.logits.as_ptr().cast(),
            greedy,
        )?;
        rt.gmark(Stage::LmHead);
        rt.cap_f32("logits", self.ws.logits.as_ptr(), rows * self.cfg.vocab);
        Ok(())
    }

    pub(crate) fn forward_impl_inner(
        &mut self,
        rt: &mut Runtime,
        tokens: &[u32],
        slots: &[usize],
        rows: &[usize],
        images: &[ImageInput],
    ) -> Result<Vec<f32>, String> {
        let t = tokens.len();
        if t == 0 || t > self.ws.max_tokens {
            return Err(format!(
                "{t} tokens outside NemoChonk workspace of 1..={}",
                self.ws.max_tokens
            ));
        }
        if rows.is_empty() || rows.len() > self.ws.logits_rows || rows.iter().any(|&r| r >= t) {
            return Err("NemoChonk invalid logits rows".into());
        }
        if tokens.iter().any(|&id| id as usize >= self.cfg.vocab) {
            return Err("NemoChonk token outside vocabulary".into());
        }
        let h_embed = self.cfg.hidden;
        for map in &mut self.image_sync {
            map.clear();
        }
        let mut img_positions: Vec<usize> = Vec::new();
        let mut embeds_ptr: *const c_void = ptr::null();
        if !images.is_empty() {
            if self.vision.is_none() {
                return Err(
                    "forward called with images but enable_vision() was never called".into(),
                );
            }
            let image_token_id = self
                .image_token_id
                .ok_or("the checkpoint has no image_token_id")? as u32;
            img_positions = tokens
                .iter()
                .enumerate()
                .filter(|&(_, &tok)| tok == image_token_id)
                .map(|(i, _)| i)
                .collect();
            let mut total_img_tokens = 0usize;
            let mut total_patches = 0usize;
            for img in images {
                let rows = img.grid[1] as usize;
                let cols = img.grid[2] as usize;
                if img.grid[0] != 1
                    || rows == 0
                    || cols == 0
                    || !rows.is_multiple_of(2)
                    || !cols.is_multiple_of(2)
                {
                    return Err(format!(
                        "NemoChonk vision image grid {:?} is not a single-frame even patch grid",
                        img.grid
                    ));
                }
                total_patches = total_patches
                    .checked_add(rows * cols)
                    .ok_or("NemoChonk vision image patch count overflows")?;
                total_img_tokens += (rows / 2) * (cols / 2);
            }
            if img_positions.len() != total_img_tokens {
                return Err(format!(
                    "the prompt carries {} image placeholder tokens but the images produce {total_img_tokens} merged tokens",
                    img_positions.len()
                ));
            }
            let need = total_img_tokens.max(1) * h_embed * 2;
            if self.vision_out.as_ref().is_none_or(|b| b.bytes() < need) {
                self.vision_out = Some(vision_out_row(need)?);
            }
            let (vision_slot, out_slot) = (&mut self.vision, &mut self.vision_out);
            let vision = vision_slot.as_mut().expect("checked above");
            let vision_out = out_slot.as_mut().expect("allocated above");
            let written = if total_patches <= vision.max_patches() {
                vision.encode_into(&rt.stream, images, vision_out)?
            } else {
                let mut cursor = 0usize;
                for img in images {
                    let dst = unsafe {
                        (vision_out.as_ptr() as *mut u8).add(cursor * h_embed * 2)
                    } as *mut c_void;
                    let cap_tokens = total_img_tokens - cursor;
                    let written = vision.encode_into_ptr(
                        &rt.stream,
                        std::slice::from_ref(img),
                        dst,
                        cap_tokens,
                    )?;
                    cursor += written;
                }
                cursor
            };
            if written != total_img_tokens {
                return Err(format!(
                    "vision produced {written} tokens for {total_img_tokens} image placeholders"
                ));
            }
            embeds_ptr = vision_out.as_ptr() as *const c_void;
        }
        let groups = Engine::groups(t, slots)?;
        if !img_positions.is_empty() {
            let mut starts = vec![0usize; self.image_sync.len()];
            for g in &groups {
                if let Some(s) = starts.get_mut(g.slot) {
                    *s = g.start;
                }
            }
            for (ord, &p) in img_positions.iter().enumerate() {
                let slot = slots[p];
                let start = starts.get(slot).copied().unwrap_or(0);
                self.image_sync[slot].push((p - start, ord));
            }
        }
        let mut positions = Vec::with_capacity(t);
        for g in &groups {
            let start = *self
                .state
                .seq_len
                .get(g.slot)
                .ok_or_else(|| format!("slot {} out of range", g.slot))?;
            if start + g.len > self.state.max_len {
                return Err(format!(
                    "NemoChonk slot {} exceeds context {}",
                    g.slot, self.state.max_len
                ));
            }
            positions.extend((start..start + g.len).map(|p| p as i32));
        }
        for g in &groups {
            let end = self.state.seq_len[g.slot] + g.len;
            let trunk: &dyn crate::kvpool::KvPages = &self.state;
            match self.drafter.kv_bank() {
                Some(h) => rt.kv_ensure_banks(
                    &[trunk, h as &dyn crate::kvpool::KvPages],
                    self.state.slots,
                    self.state.paged,
                    g.slot,
                    end,
                )?,
                None => rt.kv_ensure_banks(
                    &[trunk],
                    self.state.slots,
                    self.state.paged,
                    g.slot,
                    end,
                )?,
            }
        }
        rt.cap_slot = groups[0].slot;
        let decode = t <= ROW_INVARIANT_MAX_T;
        if !self.expert_tables_ready {
            for i in 0..self.blocks.len() {
                self.fill_expert_table(rt, i)?;
            }
            self.expert_tables_ready = true;
        }
        cuda("", "token upload", self.ws.ids.copy_from_host(tokens))?;
        let slot_ids: Vec<i32> = slots.iter().map(|&x| x as i32).collect();
        cuda("", "slot upload", self.ws.slots.copy_from_host(&slot_ids))?;
        let bank_ids: Vec<i32> = slots
            .iter()
            .map(|&s| self.state.live_bank(s) as i32)
            .collect();
        cuda("", "bank upload", self.ws.banks.copy_from_host(&bank_ids))?;
        let mut group_starts = Vec::with_capacity(groups.len() + 1);
        group_starts.push(0i32);
        for g in &groups {
            group_starts.push((g.start + g.len) as i32);
        }
        cuda("", "group upload", self.ws.groups.copy_from_host(&group_starts))?;
        cuda("", 
            "position upload",
            self.ws.positions.copy_from_host(&positions),
        )?;
        self.ws.head.stage_rows(rows)?;
        if decode {
            let visible = self.max_vis((*positions.iter().max().unwrap() + 1) as usize);
            let batch = Batch {
                start: 0,
                rows: t,
                origin: None,
                max_vis: visible,
                ngroups: groups.len(),
                tree: None,
            };
            let key = GraphKey {
                t,
                ngroups: groups.len(),
                gdn_chunked: false,
                nrows: rows.len(),
                rec: rt.recording,
                mrope: false,
                context_bucket: visible,
            };
            let splice = (!img_positions.is_empty())
                .then_some((img_positions.as_slice(), embeds_ptr));
            rt.graph_pass(
                "NemoChonk",
                key,
                images.is_empty(),
                self.expert_tables_ready && self.coded.settled(),
                |rt| {
                    self.trunk(rt, batch, splice)?;
                    Ok(false)
                },
            )?;
            // The head is outside the graph so the greedy screen path never
            // mixes captured and eager head launches under one graph key.
            self.project(rt, rows.len(), true, rt.greedy_screen)?;
        } else {
            // The prefill path takes slot and position as host arguments, so
            // it is never graphable; still go through graph_pass so its pass
            // is counted as ungraphable in the graph statistics.
            let key = GraphKey {
                t,
                ngroups: groups.len(),
                gdn_chunked: false,
                nrows: rows.len(),
                rec: rt.recording,
                mrope: false,
                context_bucket: 0,
            };
            let img_positions_ref = &img_positions;
            let embeds_base = embeds_ptr;
            let hidden = self.cfg.hidden;
            rt.graph_pass("NemoChonk", key, false, false, |rt| {
                for &Group { slot, start, len } in &groups {
                    let pos = positions[start] as usize;
                    let before = img_positions_ref.partition_point(|&p| p < start);
                    let local: Vec<usize> = img_positions_ref
                        .iter()
                        .filter(|&&p| p >= start && p < start + len)
                        .map(|&p| p - start)
                        .collect();
                    let splice = if local.is_empty() {
                        None
                    } else {
                        let emb = unsafe {
                            crate::vision::at(embeds_base as *mut c_void, before * hidden * 2)
                        } as *const c_void;
                        Some((local.as_slice(), emb))
                    };
                    self.trunk(
                        rt,
                        Batch {
                            start,
                            rows: len,
                            origin: Some((slot, pos)),
                            max_vis: self.max_vis(pos + len),
                            ngroups: 1,
                            tree: None,
                        },
                        splice,
                    )?;
                }
                self.project(rt, rows.len(), false, rt.greedy_screen)?;
                Ok(false)
            })?;
        }
        cuda("", "forward sync", rt.stream.sync())?;
        rt.store.release_expert_warmer();
        self.advance_coded(rt);
        for g in &groups {
            self.state.seq_len[g.slot] += g.len;
            self.state.flip_live_bank(g.slot);
            rt.last_rows[g.slot] = g.len;
            rt.last_off[g.slot] = g.start;
        }
        self.last_rows = t;
        rt.download_f32_logits_ptr(
            self.ws.logits.as_ptr(),
            rows.len() * self.cfg.vocab,
            "NemoChonk logits",
        )
    }

    /// Run one exact tree verify forward (short-context two-leaf shape).
    pub(crate) fn forward_tree_verify(
        &mut self,
        rt: &mut Runtime,
        tree: &DraftTree,
        slot: usize,
        base: usize,
    ) -> Result<Vec<f32>, String> {
        let t = tree.len();
        if !(3..=ROW_INVARIANT_MAX_T).contains(&t) {
            return Err(format!("NemoChonk tree verify rows {t} outside 3..={ROW_INVARIANT_MAX_T}"));
        }
        if self.state.paged {
            return Err("NemoChonk tree verify does not support a paged KV cache".into());
        }
        if t > self.ws.max_tokens {
            return Err(format!(
                "NemoChonk tree verify rows {t} exceed token workspace {}",
                self.ws.max_tokens
            ));
        }
        if base + t > self.state.max_len {
            return Err(format!("NemoChonk tree verify exceeds context {}", self.state.max_len));
        }
        if base + t > self.cfg.index_topk && base < self.cfg.index_topk {
            return Err(format!(
                "NemoChonk tree verify {base}+{t} straddles the top-k boundary {}",
                self.cfg.index_topk
            ));
        }
        let tokens = tree.tokens();
        if tokens.iter().any(|&id| id as usize >= self.cfg.vocab) {
            return Err("NemoChonk tree token outside vocabulary".into());
        }
        let groups = Engine::groups(t, &vec![slot; t])?;
        if groups.len() != 1 || groups[0].start != 0 || groups[0].len != t {
            return Err("NemoChonk tree verify needs one contiguous slot group".into());
        }
        if !self.expert_tables_ready {
            for i in 0..self.blocks.len() {
                self.fill_expert_table(rt, i)?;
            }
            self.expert_tables_ready = true;
        }
        rt.cap_slot = slot;
        for map in &mut self.image_sync {
            map.clear();
        }
        let positions: Vec<i32> = (0..t).map(|r| (base + r) as i32).collect();
        let masks: Vec<i32> = (0..t).map(|r| tree.ancestors(r) as i32).collect();
        let slots: Vec<i32> = vec![slot as i32; t];
        let bank = self.state.live_bank(slot) as i32;
        let banks: Vec<i32> = vec![bank; t];
        let group_starts = [0i32, t as i32];
        if let Some(ws) = &self.ws.sparse {
            ws.set_tree_masks(&rt.stream, &masks)?;
        }
        cuda("", "tree token upload", self.ws.ids.copy_from_host(tokens))?;
        cuda("", "tree slot upload", self.ws.slots.copy_from_host(&slots))?;
        cuda("", "tree bank upload", self.ws.banks.copy_from_host(&banks))?;
        cuda("", "tree group upload", self.ws.groups.copy_from_host(&group_starts))?;
        cuda("", "tree position upload", self.ws.positions.copy_from_host(&positions))?;
        self.ws.head.stage_rows(&(0..t).collect::<Vec<_>>())?;
        let meta = tree.primary_len();
        let alt_row = tree.alt_row();
        let batch = Batch {
            start: 0,
            rows: t,
            origin: None,
            max_vis: base + t,
            ngroups: 1,
            tree: Some(TreeExec {
                base,
                primary_len: meta,
                alt_row,
            }),
        };
        self.trunk(rt, batch, None)?;
        self.project(rt, t, true, false)?;
        cuda("", "tree forward sync", rt.stream.sync())?;
        rt.store.release_expert_warmer();
        self.advance_coded(rt);
        self.state.seq_len[slot] += t;
        self.state.flip_live_bank(slot);
        rt.last_rows[slot] = t;
        rt.last_off[slot] = 0;
        self.last_rows = t;
        rt.download_f32_logits_ptr(
            self.ws.logits.as_ptr(),
            t * self.cfg.vocab,
            "NemoChonk tree logits",
        )
    }

    /// Settle a tree verify to the winning root-to-leaf path: replay its GDP
    /// projections, compact accepted KV rows, and compact hidden rows for MTP.
    pub(crate) fn settle_tree_verify(
        &mut self,
        rt: &mut Runtime,
        tree: &DraftTree,
        slot: usize,
        base: usize,
        path: &[usize],
    ) -> Result<(), String> {
        if path.is_empty() || path[0] != 0 || path.iter().any(|&r| r >= tree.len()) {
            return Err("NemoChonk tree settle: invalid winning path".into());
        }
        let input_bank = 1 - self.state.live_bank(slot);
        let rows = path.len();
        let layers = self
            .blocks
            .iter()
            .filter(|b| b.gdp.is_some())
            .count();
        let record = self
            .ws
            .record
            .as_ref()
            .ok_or("NemoChonk tree settle: verify record is missing")?;
        let per_layer = record_rows() * gdp::PROJECTION * 2;
        let (workspace, _) = self
            .ws
            .gdp
            .as_ref()
            .ok_or("NemoChonk tree settle: no GDP workspace")?;
        self.upload_replay_rows(rows, slot, input_bank)?;
        let contiguous = path.iter().enumerate().all(|(i, &r)| i == r);
        for layer in 0..layers {
            if contiguous {
                self.replay_gdp(rt, layer, 0, rows)?;
                continue;
            }
            for (dst_row, &src_row) in path.iter().enumerate() {
                let src = unsafe {
                    (record.as_ptr() as *const u8)
                        .add(layer * per_layer + src_row * gdp::PROJECTION * 2)
                        .cast::<c_void>()
                };
                let dst = unsafe {
                    (workspace.projection_mut() as *mut u8)
                        .add(dst_row * gdp::PROJECTION * 2)
                        .cast::<c_void>()
                };
                crate::state::copy_device_to_device(
                    &rt.stream,
                    dst,
                    src,
                    gdp::PROJECTION * 2,
                )?;
            }
            let weights = self
                .blocks
                .iter()
                .filter_map(|b| b.gdp.as_ref())
                .nth(layer)
                .ok_or("NemoChonk tree settle: GDP layer index out of range")?;
            let state = GdpDecodeBanks {
                conv: [
                    self.state.conv_base(layer, 0),
                    self.state.conv_base(layer, 1),
                ],
                state: [
                    self.state.gdp_base(layer, 0),
                    self.state.gdp_base(layer, 1),
                ],
            };
            workspace.replay(
                &rt.stream,
                &rt.store,
                weights,
                state,
                self.ws.slots.as_ptr().cast(),
                self.ws.banks.as_ptr().cast(),
                self.ws.groups.as_ptr().cast(),
                1,
                workspace.projection_ptr(),
                rows,
            )?;
        }
        let sparse_layers = self.cfg.attention_layers().count();
        for layer in 0..sparse_layers {
            for (dst_local, &src_local) in path.iter().enumerate() {
                if src_local != dst_local {
                    self.state.copy_sparse_row(
                        &rt.stream,
                        layer,
                        slot,
                        base + dst_local,
                        base + src_local,
                    )?;
                }
            }
        }
        let h = self.cfg.hidden;
        for (dst_row, &src_row) in path.iter().enumerate() {
            if src_row != dst_row {
                let src = unsafe { (self.ws.hidden.as_ptr() as *const u8).add(src_row * h * 2) };
                let dst = unsafe { (self.ws.hidden.as_ptr() as *mut u8).add(dst_row * h * 2) };
                crate::state::copy_device_to_device(&rt.stream, dst.cast(), src.cast(), h * 2)?;
            }
        }
        self.state.seq_len[slot] = base + rows;
        rt.last_rows[slot] = rows;
        rt.last_off[slot] = 0;
        self.last_rows = rows;
        cuda("", "tree settle sync", rt.stream.sync())?;
        Ok(())
    }

    pub(crate) fn logits_of_rows(
        &self,
        rt: &mut Runtime,
        rows: &[usize],
        out: &mut Vec<u16>,
    ) -> Result<(), String> {
        if rows.iter().any(|&row| row >= self.last_rows) {
            return Err("NemoChonk prompt logit row out of range".into());
        }
        out.clear();
        for batch in rows.chunks(EXTRA_LOGITS_ROWS) {
            self.ws.head.stage_rows(batch)?;
            self.project(rt, batch.len(), false, false)?;
            cuda("", "prompt logits sync", rt.stream.sync())?;
            let f32s = rt.download_f32_logits_ptr(
                self.ws.logits.as_ptr(),
                batch.len() * self.cfg.vocab,
                "NemoChonk prompt logits",
            )?;
            out.extend(f32s.into_iter().map(tenyak_cuda::f32_to_bf16));
        }
        Ok(())
    }
}
