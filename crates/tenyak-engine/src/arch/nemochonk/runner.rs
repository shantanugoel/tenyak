//! Batch 1 text trunk. One GPU workspace serves all blocks and slots.

use std::ffi::c_void;
use std::ptr;

use tenyak_cuda::bufspec::{BufBacking, BufRow, BufTable};
use tenyak_cuda::nemochonk::{self, ResidualRead, ResidualWrite};
use tenyak_cuda::{ops, DeviceBuf};
use tenyak_model::config::ArchConfig;
use tenyak_model::nemochonk::{NemoConfig as C, NemoFfn, NemoMixer};
use tenyak_model::{ModelConfig, ModelStore};

use super::{
    ffn::{FfnWeights, FfnWorkspace},
    gdp::{GdpBanks, GdpPrefillWorkspace, GdpWeights, GdpWorkspace},
    head::{HeadWeights, HeadWorkspace},
    moe::{MoeWeights, MoeWorkspace},
    sparse::{SparseWeights, SparseWorkspace},
    StatePlan, StatePool,
};
use crate::profile::Stage;
use crate::runner::{DraftVocabPolicy, GraphKey, Group, ImageInput, Runtime, EXTRA_LOGITS_ROWS};
use crate::spec::ActiveDrafter;
use crate::{Engine, KvDtype, ROW_INVARIANT_MAX_T};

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
    expert_table: Option<DeviceBuf>,
}

pub(crate) struct ReplayBlock {
    pub streams_after_mixer: Vec<f32>,
    pub streams_after_ffn: Option<Vec<f32>>,
    pub selected: Option<Vec<i32>>,
}

pub(crate) struct Workspace {
    pub max_tokens: usize,
    pub logits_rows: usize,
    ids: DeviceBuf,
    slots: DeviceBuf,
    positions: DeviceBuf,
    streams: DeviceBuf,
    input: DeviceBuf,
    shortcut: DeviceBuf,
    update: DeviceBuf,
    hidden: DeviceBuf,
    logits: DeviceBuf,
    gdp: Option<(GdpWorkspace, GdpPrefillWorkspace)>,
    sparse: Option<SparseWorkspace>,
    ffn: Option<FfnWorkspace>,
    moe: Option<MoeWorkspace>,
    head: HeadWorkspace,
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
            BufRow::device("streams", max_tokens * C::STREAMS * h),
            BufRow::device("input", max_tokens * h),
            BufRow::device("shortcut", max_tokens * h),
            BufRow::device("update", max_tokens * h),
            BufRow::device("hidden", max_tokens * h),
            BufRow::device("logits", logits_rows.max(EXTRA_LOGITS_ROWS) * cfg.vocab * 4),
        ],
    )
}

pub(crate) fn workspace_tables(
    cfg: &C,
    max_tokens: usize,
    max_len: usize,
    logits_rows: usize,
) -> Vec<BufTable> {
    let mut tables = vec![
        trunk_rows(cfg, max_tokens, logits_rows),
        HeadWorkspace::specs(logits_rows.max(EXTRA_LOGITS_ROWS), cfg.hidden),
    ];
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
    tables
}

impl Workspace {
    fn new(cfg: &C, max_tokens: usize, max_len: usize, logits_rows: usize) -> Result<Self, String> {
        let table = trunk_rows(cfg, max_tokens, logits_rows);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let mut alloc = |name| cur.alloc_device(name, None).map_err(|e| e.to_string());
        let ws = Self {
            max_tokens,
            logits_rows,
            ids: alloc("ids")?,
            slots: alloc("slots")?,
            positions: alloc("positions")?,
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
            head: HeadWorkspace::new(logits_rows.max(EXTRA_LOGITS_ROWS), cfg.hidden)?,
            bytes: workspace_tables(cfg, max_tokens, max_len, logits_rows)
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
}

pub struct NemoRunner {
    cfg: C,
    blocks: Vec<Block>,
    embed: usize,
    readout: Read,
    expert_tables_ready: bool,
    pub(crate) capture_stream_tail: bool,
    last_rows: usize,
    pub(crate) state: StatePool,
    pub(crate) ws: Workspace,
    pub(crate) drafter: ActiveDrafter,
}

#[derive(Clone, Copy)]
struct Batch {
    start: usize,
    rows: usize,
    /// Contiguous prefill uses an explicit cache origin. Decode reads the
    /// staged slot and position arrays, which may change on graph replay.
    origin: Option<(usize, usize)>,
    max_vis: usize,
}

fn cuda<T>(op: &str, r: tenyak_cuda::CudaResult<T>) -> Result<T, String> {
    r.map_err(|e| format!("NemoChonk {op}: CUDA error {e}"))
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
    ) -> Result<Self, String> {
        let ArchConfig::NemoChonk(cfg) = &model.arch else {
            unreachable!()
        };
        if max_tokens == 0 || logits_rows == 0 {
            return Err("NemoChonk needs nonzero row budgets".into());
        }
        let max_tokens = capacity(max_tokens);
        let state = StatePool::build(cfg, &StatePlan::new(cfg, slots, max_len, paged, kv_dtype)?)?;
        let ws = Workspace::new(cfg, max_tokens, max_len, logits_rows)?;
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
                expert_table: is_moe
                    .then(|| {
                        cuda(
                            "expert table allocation",
                            DeviceBuf::new(cfg.experts * 4 * size_of::<u64>()),
                        )
                    })
                    .transpose()?,
            });
        }
        Ok(Self {
            cfg: (**cfg).clone(),
            blocks,
            readout: Read::resolve(store, "wide_residual_readout.read_logit", "norm.weight")?,
            embed: id(store, "tok_embeddings.weight")?,
            state,
            ws,
            drafter: ActiveDrafter::default(),
            expert_tables_ready: false,
            capture_stream_tail: false,
            last_rows: 0,
        })
    }

    pub(crate) fn step_cost(&self, rows: usize) -> f64 {
        1.0 + rows as f64 * 0.1
    }

    pub(crate) fn draft_vocab_policy(&self) -> DraftVocabPolicy {
        DraftVocabPolicy {
            draft_prefix: 0,
            special_first: 0,
            unpadded_vocab: self.cfg.vocab,
        }
    }

    /// Checkpoint identity for benchmark provenance. NemoChonk has no prefix
    /// store yet, so this hashes the checkpoint rather than a stored snapshot:
    /// config fields, block pattern, shard manifest, KV geometry and the
    /// (currently empty) drafter and aux-bank tags.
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
        crate::fingerprint::kv_geometry(
            &mut h,
            self.state.plan.dtype,
            self.state.plan.kv_row,
            0,
            self.state.per_token_bytes(),
            None,
        );
        h.update_u64(0); // no drafter in Batch 1
        crate::fingerprint::aux_banks(&mut h, &[]);
        h.finish()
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
        cuda(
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
        let sub = spec.sublayer;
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
        match spec.mixer {
            NemoMixer::Gdp => {
                let (workspace, prefill) = self.ws.gdp.as_ref().unwrap();
                let weights = GdpWeights::resolve(&rt.store, sub)?;
                if let Some((slot, pos)) = batch.origin {
                    let banks = [
                        self.state.gdp_input(bank, slot),
                        self.state.gdp_output(bank, slot),
                    ];
                    let state = GdpBanks {
                        conv: self.state.conv(bank, slot),
                        input: banks[pos % 2],
                        output: banks[(pos + t) % 2],
                    };
                    workspace.prefill_slot(
                        s, &rt.lt, &weights, prefill, state, input, update, t, h, None,
                    )?;
                } else {
                    let state = GdpBanks {
                        conv: self.state.conv(bank, 0),
                        input: self.state.gdp_input(bank, 0),
                        output: self.state.gdp_output(bank, 0),
                    };
                    workspace.decode_slots(
                        s, &weights, state, slots, positions, input, update, t, h, None,
                    )?;
                }
                rt.gmark(Stage::DeltaNet);
            }
            NemoMixer::Sparse => {
                let ws = self.ws.sparse.as_ref().unwrap();
                let weights = SparseWeights::resolve(&rt.store, sub, &self.cfg)?;
                let state = self.state.sparse_layer(bank);
                if let Some((slot, pos)) = batch.origin {
                    ws.prefill(s, &rt.lt, &weights, state, slot, input, update, pos, t)?;
                } else {
                    ws.decode(
                        s,
                        &rt.lt,
                        &weights,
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

    /// Replay the mixer on the exact inputs captured by a different partition.
    pub(crate) fn replay_mixer(
        &self,
        rt: &Runtime,
        index: usize,
        bank: usize,
        slot: usize,
        pos: usize,
        input: &[u16],
        prefill: bool,
    ) -> Result<Vec<f32>, String> {
        let rows = input.len() / self.cfg.hidden;
        assert_eq!(input.len(), rows * self.cfg.hidden);
        cuda("check mixer input", self.ws.input.copy_from_host(input))?;
        if !prefill {
            assert_eq!(rows, 1);
            cuda("check slot", self.ws.slots.copy_from_host(&[slot as i32]))?;
            cuda(
                "check position",
                self.ws.positions.copy_from_host(&[pos as i32]),
            )?;
        }
        self.mixer(
            rt,
            Batch {
                start: 0,
                rows,
                origin: prefill.then_some((slot, pos)),
                max_vis: pos + rows,
            },
            index,
            bank,
        )?;
        Ok(rt.download_bf16(self.ws.update.as_ptr(), input.len()))
    }

    /// Replay one block's full wiring (both entry reads, mixer, mixer write,
    /// FFN read, FFN/MoE, FFN write) on captured input streams.  Test-only:
    /// `wrong_shortcut` feeds the router and experts the post-mixer read instead
    /// of the block-entry shortcut read (the check's negative control).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn replay_block(
        &self,
        rt: &Runtime,
        index: usize,
        bank: usize,
        slot: usize,
        pos: usize,
        input: &[u16],
        prefill: bool,
        wrong_shortcut: bool,
    ) -> Result<ReplayBlock, String> {
        let h = self.cfg.hidden;
        let width = C::STREAMS * h;
        let rows = input.len() / width;
        assert_eq!(input.len(), rows * width);
        let streams = self.ws.streams.as_ptr();
        cuda("replay streams", self.ws.streams.copy_from_host(input))?;
        if !prefill {
            assert_eq!(rows, 1);
            cuda("replay slot", self.ws.slots.copy_from_host(&[slot as i32]))?;
            cuda("replay position", self.ws.positions.copy_from_host(&[pos as i32]))?;
        }
        let block = &self.blocks[index];
        let spec = &self.cfg.blocks[index];
        self.residual(
            rt,
            rows,
            None,
            &block.mixer_read,
            block.shortcut.as_ref(),
            self.ws.input.as_ptr(),
        )?;
        let visible = pos + rows;
        let max_vis = if visible <= self.cfg.index_topk {
            self.cfg.index_topk.min(self.state.max_len)
        } else {
            visible.next_power_of_two().min(self.state.max_len)
        };
        let batch = Batch {
            start: 0,
            rows,
            origin: prefill.then_some((slot, pos)),
            max_vis,
        };
        self.mixer(rt, batch, index, bank)?;
        let selected = if spec.mixer == NemoMixer::Sparse {
            cuda("replay sync", rt.stream.sync())?;
            let mut v = vec![0i32; rows * self.cfg.index_topk];
            self.ws
                .sparse
                .as_ref()
                .unwrap()
                .selected
                .copy_to_host(&mut v)
                .map_err(|e| format!("NemoChonk replay selected: {e}"))?;
            Some(v)
        } else {
            None
        };
        let mixer_write = Some(block.mixer_write.launch(rt, self.ws.update.as_ptr(), ptr::null())?);
        if let Some((ffn_read, ffn_write)) = &block.ffn {
            self.residual(
                rt,
                rows,
                mixer_write,
                ffn_read,
                None,
                self.ws.input.as_ptr(),
            )?;
            let streams_after_mixer = rt.download_bf16(streams, rows * width);
            let (prefix, extra) = match spec.ffn.expect("FFN connection") {
                NemoFfn::Dense(ffn) => (format!("layers.{ffn}.ffn.ffn"), ptr::null_mut()),
                NemoFfn::Moe => {
                    let moe = self.ws.moe.as_ref().unwrap();
                    let weights = MoeWeights::resolve(&rt.store, spec.sublayer, &self.cfg)?;
                    let table = block.expert_table.as_ref().unwrap();
                    MoeWorkspace::fill_table_into(&weights, table)?;
                    let shortcut = if wrong_shortcut {
                        self.ws.input.as_ptr()
                    } else {
                        self.ws.shortcut.as_ptr()
                    };
                    if prefill {
                        moe.routed_prefill(&rt.stream, &rt.lt, &weights, shortcut, rows)?;
                    } else {
                        moe.routed_decode_table(
                            &rt.stream,
                            &weights,
                            table,
                            shortcut,
                            rows,
                        )?;
                    }
                    (format!("layers.{}.shared_experts", spec.sublayer), moe.routed_out.as_ptr())
                }
            };
            let weights = FfnWeights::resolve(&rt.store, &prefix)?;
            let ffn = self.ws.ffn.as_ref().unwrap();
            if prefill {
                ffn.prefill(
                    &rt.stream,
                    &weights,
                    self.ws.input.as_ptr(),
                    self.ws.update.as_ptr(),
                    rows,
                )?;
            } else {
                ffn.decode(
                    &rt.stream,
                    &weights,
                    self.ws.input.as_ptr(),
                    self.ws.update.as_ptr(),
                    rows,
                )?;
            }
            self.next_reads(
                rt,
                batch,
                index + 1,
                Some(ffn_write.launch(rt, self.ws.update.as_ptr(), extra)?),
            )?;
            let streams_after_ffn = rt.download_bf16(streams, rows * width);
            Ok(ReplayBlock {
                streams_after_mixer,
                streams_after_ffn: Some(streams_after_ffn),
                selected,
            })
        } else {
            self.next_reads(rt, batch, index + 1, mixer_write)?;
            let streams_after_ffn = None;
            let streams_after_mixer = rt.download_bf16(streams, rows * width);
            Ok(ReplayBlock {
                streams_after_mixer,
                streams_after_ffn,
                selected,
            })
        }
    }

    /// The final wide-residual readout and head on captured last streams.
    pub(crate) fn replay_tail(
        &self,
        rt: &Runtime,
        streams: &[u16],
        rows: usize,
    ) -> Result<(Vec<f32>, Vec<f32>), String> {
        let h = self.cfg.hidden;
        assert_eq!(streams.len(), rows * C::STREAMS * h);
        cuda("replay tail streams", self.ws.streams.copy_from_host(streams))?;
        let hidden = self.ws.hidden.as_ptr();
        self.residual(rt, rows, None, &self.readout, None, hidden)?;
        let hidden_vals = rt.download_bf16(hidden, rows * h);
        let idx: Vec<usize> = (0..rows).collect();
        self.ws.head.stage_rows(&idx)?;
        let weights = HeadWeights::resolve(&rt.store)?;
        self.ws.head.project(
            &rt.stream,
            &rt.lt,
            &weights,
            hidden,
            rows,
            self.ws.logits.as_ptr().cast(),
        )?;
        cuda("replay tail sync", rt.stream.sync())?;
        let mut logits = vec![0f32; rows * self.cfg.vocab];
        let rc = unsafe {
            tenyak_cuda::device_to_host(
                logits.as_mut_ptr().cast(),
                self.ws.logits.as_ptr(),
                rows * self.cfg.vocab * 4,
            )
        };
        if rc != 0 {
            return Err(format!("NemoChonk replay logits: CUDA error {rc}"));
        }
        Ok((hidden_vals, logits))
    }

    fn trunk(&self, rt: &Runtime, batch: Batch) -> Result<(), String> {
        let s = &rt.stream;
        let h = self.cfg.hidden;
        let t = batch.rows;
        let ids = self.ws.ids.as_ptr().wrapping_byte_add(batch.start * 4);
        let input = self.ws.input.as_ptr();
        let update = self.ws.update.as_ptr();
        cuda(
            "embedding",
            ops::gather_rows(s, rt.store.device_ptr(self.embed)?, ids, input, t, h),
        )?;
        self.cap(rt, "embedding", input, t * h);
        cuda(
            "embedding streams",
            ops::repeat_streams(s, input, self.ws.streams.as_ptr(), t, h, C::STREAMS),
        )?;
        self.next_reads(rt, batch, 0, None)?;
        let (mut gdp_index, mut sparse_index) = (0, 0);
        for (i, (spec, block)) in self.cfg.blocks.iter().zip(&self.blocks).enumerate() {
            let sub = spec.sublayer;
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
                let (prefix, extra) = match spec.ffn.expect("FFN connection") {
                    NemoFfn::Dense(ffn) => (format!("layers.{ffn}.ffn.ffn"), ptr::null_mut()),
                    NemoFfn::Moe => {
                        let moe = self.ws.moe.as_ref().unwrap();
                        let weights = MoeWeights::resolve(&rt.store, sub, &self.cfg)?;
                        let shortcut = self.ws.shortcut.as_ptr();
                        if batch.origin.is_some() {
                            moe.routed_prefill(s, &rt.lt, &weights, shortcut, t)?;
                        } else {
                            moe.routed_decode_table(
                                s,
                                &weights,
                                block.expert_table.as_ref().unwrap(),
                                shortcut,
                                t,
                            )?;
                        }
                        if !self.capture_stream_tail {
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
                        (
                            format!("layers.{sub}.shared_experts"),
                            moe.routed_out.as_ptr(),
                        )
                    }
                };
                let weights = FfnWeights::resolve(&rt.store, &prefix)?;
                let ffn = self.ws.ffn.as_ref().unwrap();
                if batch.origin.is_some() {
                    ffn.prefill(s, &weights, input, update, t)?;
                } else {
                    ffn.decode(s, &weights, input, update, t)?;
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

    fn project(&self, rt: &Runtime, rows: usize) -> Result<(), String> {
        self.ws.head.project(
            &rt.stream,
            &rt.lt,
            &HeadWeights::resolve(&rt.store)?,
            self.ws.hidden.as_ptr(),
            rows,
            self.ws.logits.as_ptr().cast(),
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
        if !images.is_empty() {
            return Err("NemoChonk supports text inputs in Batch 1".into());
        }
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
        let groups = Engine::groups(t, slots)?;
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
            rt.kv_ensure_banks(
                &[&self.state],
                self.state.slots,
                self.state.paged,
                g.slot,
                self.state.seq_len[g.slot] + g.len,
            )?;
        }
        rt.cap_slot = groups[0].slot;
        let max_vis = |pos: usize| {
            if pos <= self.cfg.index_topk {
                self.cfg.index_topk.min(self.state.max_len)
            } else {
                pos.next_power_of_two().min(self.state.max_len)
            }
        };
        let decode = t <= ROW_INVARIANT_MAX_T && groups.len() == t;
        if (decode || groups.iter().any(|g| g.len == 1)) && !self.expert_tables_ready {
            for (spec, block) in self.cfg.blocks.iter().zip(&self.blocks) {
                if let Some(table) = &block.expert_table {
                    MoeWorkspace::fill_table_into(
                        &MoeWeights::resolve(&rt.store, spec.sublayer, &self.cfg)?,
                        table,
                    )?;
                }
            }
            self.expert_tables_ready = true;
        }
        cuda("token upload", self.ws.ids.copy_from_host(tokens))?;
        let slot_ids: Vec<_> = slots.iter().map(|&x| x as i32).collect();
        cuda("slot upload", self.ws.slots.copy_from_host(&slot_ids))?;
        cuda(
            "position upload",
            self.ws.positions.copy_from_host(&positions),
        )?;
        self.ws.head.stage_rows(rows)?;
        if decode {
            let visible = max_vis((*positions.iter().max().unwrap() + 1) as usize);
            let batch = Batch {
                start: 0,
                rows: t,
                origin: None,
                max_vis: visible,
            };
            let key = GraphKey {
                t,
                ngroups: groups.len(),
                gdn_chunked: false,
                nrows: rows.len(),
                rec: false,
                mrope: false,
                context_bucket: visible,
            };
            rt.graph_pass("NemoChonk", key, true, self.expert_tables_ready, |rt| {
                self.trunk(rt, batch)?;
                self.project(rt, rows.len())?;
                Ok(false)
            })?;
        } else {
            for &Group { slot, start, len } in &groups {
                let pos = positions[start] as usize;
                self.trunk(
                    rt,
                    Batch {
                        start,
                        rows: len,
                        origin: (len > 1).then_some((slot, pos)),
                        max_vis: max_vis(pos + len),
                    },
                )?;
            }
            self.project(rt, rows.len())?;
        }
        cuda("forward sync", rt.stream.sync())?;
        rt.store.release_expert_warmer();
        for g in &groups {
            self.state.seq_len[g.slot] += g.len;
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
            self.project(rt, batch.len())?;
            cuda("prompt logits sync", rt.stream.sync())?;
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
