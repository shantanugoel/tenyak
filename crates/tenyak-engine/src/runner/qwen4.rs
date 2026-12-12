//! Qwen4-35B-A3B model runner (hybrid DeltaNet + QSA + PLE + MoE).

use std::os::raw::c_void;
use std::os::unix::ffi::OsStrExt;
use std::sync::Arc;

use tenyak_cuda::kernels::{self, KvDtype};
use tenyak_cuda::{bf16_to_f32, ops, DeviceBuf, PinnedBuf, Stream};
use tenyak_model::{ModelArch, ModelConfig, ModelStore, NgramHasher, QuantScheme, TextConfig};

use crate::prefixdisk::Sha256;
use crate::rope::RopeTable;
use crate::runner::{decode_u32_slice, encode_u32_slice, DraftVocabPolicy, MropeSpan, Runtime};
use crate::spec::Drafter;
use crate::state::StatePool;
use crate::vision::VisionTower;
use crate::weights::{ExpertFormat, Weights};
use crate::workspace::Workspace;

/// Architecture-specific state and workspaces for Qwen4-MoE.
pub struct Qwen4Runner {
    pub cfg: TextConfig,
    /// Lossless 12-bit coded copies of the decode weights (`TENYAK_CODED`).  Declared before `w`
    /// on purpose: fields drop in order, and the packer's side stream may still be reading the
    /// raw weights, which `w` (the last owner of the store) frees or, from a holder, unmaps.
    pub(crate) coded: crate::coded::CodedState,
    pub w: Weights,
    pub rope: RopeTable,
    pub ws: Workspace,
    pub state: StatePool,
    /// Per layer, `Some` on PLE layers.
    pub(crate) hashers: Vec<Option<NgramHasher>>,
    /// Per DeltaNet layer: fp32 `[2 * Hv]`, `A_log` then `dt_bias`.
    pub(crate) gdn_params: Vec<Option<DeviceBuf>>,
    pub(crate) moe_ws: DeviceBuf,
    pub(crate) gdn_ws: DeviceBuf,
    pub(crate) qsa_ws: DeviceBuf,
    pub(crate) pinned: PinnedBuf,
    /// Bytes of `pinned` per PLE layer: each layer's n-gram rows are gathered
    /// before any kernel is launched, so they need separate staging.
    pub(crate) pinned_stride: usize,
    /// Activation the DeltaNet gated RMSNorm applies to its gate.
    pub(crate) gate_act: ops::GateActivation,
    /// Debug: stop after this many layers.
    pub(crate) max_layers: usize,
    /// Verification only: replace the indexer's selection with a recording.
    pub(crate) inject_qsa_dir: Option<String>,
    /// Same, for a model with a single sparse-attention layer.
    pub(crate) inject_qsa_file: Option<String>,
    /// Verification only: replace the router's decision with a recording.
    pub(crate) inject_router_dir: Option<String>,
    /// Verification only: the injection directory for the MTP head's layer.
    pub(crate) inject_mtp_dir: Option<String>,
    /// Active speculative drafter (`None`, MTP head, or DFlash2).
    pub drafter: Drafter,
    /// M-RoPE: each slot's image spans, in row order.
    pub(crate) mrope_spans: Vec<Vec<MropeSpan>>,
    /// First row of the rotary table's image region; 0 until `enable_vision`.
    pub(crate) img_rope_base: usize,
    /// Rows in the image pool after `img_rope_base`.
    pub(crate) img_rope_cap: usize,
    /// The vision tower, once `enable_vision` has built it.
    pub vision: Option<VisionTower>,
    /// The checkpoint's `vision_config`, kept from engine creation.
    pub(crate) vision_config: Option<tenyak_model::VisionConfig>,
    /// The token id that marks an image placeholder row.
    pub(crate) image_token_id: Option<u64>,
    /// The token id that marks a video placeholder row.
    pub(crate) video_token_id: Option<u64>,
    /// Scratch for the merged image embeddings, grown on demand.
    pub(crate) vision_out: Option<DeviceBuf>,
    /// The stateful ops' inputs of the last recorded forward.
    pub(crate) spec_rec: Option<crate::mtp::SpecRecord>,
}

impl Qwen4Runner {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        model_cfg: &ModelConfig,
        store: &Arc<ModelStore>,
        stream: &Stream,
        max_tokens: usize,
        slots: usize,
        max_len: usize,
        logits_rows: usize,
        kv_cache: Option<usize>,
        kv_dtype: KvDtype,
        include_mtp: bool,
    ) -> Result<Self, String> {
        let cfg = model_cfg
            .as_qwen4()
            .ok_or("Qwen4Runner requires a Qwen4Moe ModelConfig")?
            .clone();
        let vision_config = match &model_cfg.vision {
            Some(tenyak_model::VisionArchConfig::Qwen4(vc)) => Some(vc.clone()),
            Some(_) => return Err("Qwen4Runner received non-Qwen4 vision_config".into()),
            None => None,
        };
        let image_token_id = model_cfg.image_token_id;
        let video_token_id = model_cfg.video_token_id;

        let w = Weights::resolve(store.clone(), &cfg)?;
        // the coded copy of the decode weights (#60): planned from shapes alone, packed after the first forward
        let mut coded = crate::coded::CodedState::new(&w, store, crate::coded::coded_mode());
        let max_len = if kv_cache.is_some() {
            StatePool::paged_layout(&cfg, max_len).0
        } else {
            max_len
        };
        let rope = RopeTable::new(&cfg, stream, max_len)?;
        let ws = Workspace::new(&cfg, max_tokens, logits_rows)?;
        let state = match kv_cache {
            Some(_) => StatePool::new_paged(&cfg, slots, max_len, kv_dtype)?,
            None => StatePool::new(&cfg, slots, max_len, kv_dtype)?,
        };

        // Cap the background warmer so it cannot spend memory the state pool
        // and workspace already claimed.
        if let Ok(info) = tenyak_cuda::device_info() {
            let margin = 8usize << 30;
            let base_claimed = state.device_bytes() + kv_cache.unwrap_or(0) + ws.device_bytes() + margin;
            // the coded slab (#60) must not come out of the warmer's budget or the box's margin:
            // if it would, coding is off for this run, decided here before anything is reduced
            // (weights imported from a holder are resident in the holder: only the margin check applies)
            let (warmable, resident) = if store.is_imported() {
                (0, 0)
            } else {
                (store.warmable_bytes(), store.resident_bytes())
            };
            if let Some(why) = crate::coded::headroom_verdict(
                info.total_mem as u64,
                base_claimed as u64,
                warmable,
                resident,
                coded.planned_bytes() as u64,
                crate::memguard::mem_available(),
            ) {
                coded.disable(&why);
            }
            let claimed = base_claimed + coded.planned_bytes();
            let budget = info.total_mem.saturating_sub(claimed) as u64;
            store.set_warm_budget(budget);
            if budget < store.warmable_bytes() {
                eprintln!(
                    "[engine] warm budget {:.1} GiB is below the {:.1} GiB of \
                     warmable weights: the warmer will stop early and the rest \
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
                Some(idx) => Some(NgramHasher::from_store(store, &cfg, l, idx)?),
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

        let gate_act = ops::GateActivation::from_name(cfg.output_gate())
            .ok_or_else(|| format!("unsupported output_gate_type {:?}", cfg.output_gate()))?;

        let moe_bytes = kernels::moe_workspace_bytes(
            max_tokens,
            cfg.num_experts,
            cfg.num_experts_per_tok,
            cfg.hidden_size,
            cfg.moe_intermediate_size,
        );
        let gdn_bytes = kernels::gdn_chunk_workspace_bytes_ex(
            max_tokens + 64 * slots,
            cfg.linear_num_value_heads,
            64,
        );
        let qsa_idx_bytes =
            kernels::qsa_indexer_workspace_bytes(max_tokens, slots, state.max_groups);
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
        let pinned =
            PinnedBuf::new((pinned_stride * n_ple).max(4096)).map_err(|e| format!("pinned: {e}"))?;

        stream.sync().map_err(|e| format!("sync: {e}"))?;

        let drafter = match &w.mtp {
            None => Drafter::None,
            Some(_) if !include_mtp => Drafter::None,
            Some(mw) => {
                let max_rows = max_tokens.clamp(8, 2048);
                let snap_rows = max_rows;
                Drafter::Mtp(Box::new(crate::mtp::MtpHead::new(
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

        Ok(Self {
            cfg,
            w,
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
            gate_act,
            max_layers: std::env::var("TENYAK_MAX_LAYERS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(usize::MAX),
            inject_qsa_dir: std::env::var("TENYAK_QSA_IDX_DIR").ok(),
            inject_qsa_file: std::env::var("TENYAK_QSA_IDX").ok(),
            inject_router_dir: std::env::var("TENYAK_ROUTER_DIR").ok(),
            inject_mtp_dir: None,
            drafter,
            coded,
            mrope_spans: vec![Vec::new(); slots],
            img_rope_base: 0,
            img_rope_cap: 0,
            vision: None,
            vision_config,
            image_token_id,
            video_token_id,
            vision_out: None,
            spec_rec: None,
        })
    }

    /// Decode cost model in milliseconds for a `t`-row step:
    /// `A + B * E[distinct experts per layer]`, routing 8 of 256 experts
    /// (`TENYAK_SPEC_COST=A,B`, default `22.9,1.08`).
    pub fn step_cost(&self, t: usize) -> f64 {
        static AB: std::sync::OnceLock<(f64, f64)> = std::sync::OnceLock::new();
        let (a, b) = *AB.get_or_init(|| {
            std::env::var("TENYAK_SPEC_COST")
                .ok()
                .and_then(|v| {
                    let mut p = v.split(',').map(|x| x.trim().parse::<f64>());
                    Some((p.next()?.ok()?, p.next()?.ok()?))
                })
                .unwrap_or((22.9, 1.08))
        });
        a + b * 256.0 * (1.0 - (31.0f64 / 32.0).powi(t as i32))
    }

    /// Qwen4 draft vocabulary prefix truncation policy.
    pub fn draft_vocab_policy(&self) -> DraftVocabPolicy {
        DraftVocabPolicy {
            draft_prefix: 65536,
            special_first: 248044,
            unpadded_vocab: self.cfg.vocab_size,
        }
    }

    /// Serialize Qwen4's host-side n-gram context for `slot`.
    pub fn capture_point_meta(&self, slot: usize) -> Vec<u8> {
        let u32s: Vec<u32> = self.state.ngram_ctx[slot].iter().map(|&x| x as u32).collect();
        encode_u32_slice(&u32s)
    }

    /// Restore Qwen4's host-side n-gram context for `slot` from bytes written
    /// by [`Self::capture_point_meta`].
    pub fn restore_point_meta(&mut self, slot: usize, meta: &[u8]) {
        self.state.ngram_ctx[slot] = decode_u32_slice(meta)
            .into_iter()
            .map(|x| x as u64)
            .collect();
    }

    /// Compute a 256-bit fingerprint identifying this checkpoint, weight
    /// format, quant scheme, KV dtype/layout, and active drafter state.
    pub fn prefix_fingerprint(&self, rt: &Runtime) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"tenyak-prefix-store-fingerprint-v2\0");
        h.update_u64(crate::prefixdisk::FORMAT_VERSION as u64);
        h.update_u64(match rt.common_cfg.arch {
            ModelArch::Qwen4Moe => 0,
            ModelArch::Inkling2Loop => 1,
        });
        h.update_u64(match &rt.model_cfg.quant {
            QuantScheme::None => 0,
            QuantScheme::Fp8Block128 => 1,
            QuantScheme::Inkling2Mixed(_) => 2,
        });

        // 1. Checkpoint config files raw bytes + core TextConfig fields.
        for name in ["config.json", "hf_quant_config.json"] {
            let path = rt.store.dir.join(name);
            if let Ok(bytes) = std::fs::read(&path) {
                h.update_u64(bytes.len() as u64);
                h.update(&bytes);
            } else {
                h.update_u64(0);
            }
        }
        let c = &self.cfg;
        for v in [
            c.hidden_size,
            c.num_hidden_layers,
            c.head_dim(),
            c.num_attention_heads,
            c.num_key_value_heads,
            c.linear_num_key_heads,
            c.linear_num_value_heads,
            c.linear_key_head_dim,
            c.linear_value_head_dim,
            c.vocab_size,
            c.hc_count,
            c.hc_lowrank,
            c.indexer_n_heads.unwrap_or(0),
            c.indexer_kv_heads,
            c.indexer_head_dim,
            c.indexer_compress_ratio,
            c.indexer_budget,
            c.num_experts,
            c.num_experts_per_tok,
        ] {
            h.update_u64(v as u64);
        }

        // 2. Weight shard manifest.
        h.update_u64(rt.store.shards.len() as u64);
        for sh in &rt.store.shards {
            let name = sh.path.file_name().map(|s| s.as_bytes()).unwrap_or(b"");
            h.update_u64(name.len() as u64);
            h.update(name);
            h.update_u64(sh.mmap.len() as u64);
            h.update_u64(sh.header.data_start as u64);
            let hdr_end = sh.header.data_start.min(sh.mmap.len());
            h.update(&sh.mmap[..hdr_end]);
            let payload = &sh.mmap[hdr_end..];
            let head = payload.len().min(4096);
            h.update(&payload[..head]);
            if payload.len() > 4096 {
                h.update(&payload[payload.len() - 4096..]);
            }
        }

        // 3. Weight format per layer (FP8 vs BF16) + n-gram FP8 decode flag.
        h.update_u64(self.w.layers.len() as u64);
        for l in &self.w.layers {
            let is_fp8 = matches!(l.moe.format, ExpertFormat::Fp8Block { .. }) as u64;
            h.update_u64(is_fp8);
        }
        let ngram_fp8 = rt.store.ngram.as_ref().is_some_and(|n| n.decode.is_some()) as u64;
        h.update_u64(ngram_fp8);

        // 4. KV cache format and exact range/snapshot geometry.
        h.update_u64(self.state.kv_dtype.code() as u64);
        h.update_u64(self.state.kv_row as u64);
        let range_count = if self.state.slots == 0 {
            0
        } else {
            self.prefix_store_ranges(0, 0, 0).len()
        };
        h.update_u64(range_count as u64);
        h.update_u64(self.prefix_kv_token_bytes() as u64);
        let pieces = if self.state.slots > 0 {
            self.prefix_pieces(0)
        } else {
            Vec::new()
        };
        let snap_bytes: usize = pieces.iter().map(|p| p.1).sum();
        h.update_u64(snap_bytes as u64);
        if self.state.slots > 0 {
            h.update_u64(pieces.len() as u64);
            for &(_, n) in &pieces {
                h.update_u64(n as u64);
            }
        }

        // 5. Active drafter identity (MTP head weight format or DFlash2 checkpoint identity).
        match self.drafter.mtp() {
            Some(m) => {
                h.update_u64(1);
                h.update_u64(matches!(m.w.moe.format, ExpertFormat::Fp8Block { .. }) as u64);
            }
            None => h.update_u64(0),
        }
        match self.drafter.dflash() {
            Some(df) => {
                let (file_len, hdr_hash, block, fp8) = df.fingerprint();
                h.update_u64(1);
                h.update_u64(file_len);
                h.update_u64(hdr_hash);
                h.update_u64(block as u64);
                h.update_u64(fp8 as u64);
            }
            None => h.update_u64(0),
        }

        h.finish()
    }

    pub(crate) fn prefix_pieces(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        let mut v = self.state.pieces(slot);
        v.extend(self.drafter.prefix_pieces(slot));
        v
    }

    pub fn prefix_kv_token_bytes(&self) -> usize {
        let mut per_row = self.state.n_full * 2 * self.state.kv_row;
        if let Some(m) = self.drafter.mtp() {
            per_row += 2 * m.state.kv_row;
        }
        per_row
    }

    pub(crate) fn prefix_store_ranges(
        &self,
        slot: usize,
        r: usize,
        head_rows: usize,
    ) -> Vec<(*mut c_void, usize, crate::prefixstore::Part)> {
        use crate::prefixstore::Part;
        let mut v: Vec<(*mut c_void, usize, Part)> = Vec::new();
        v.extend(self.state.positional(slot, r, false).into_iter().map(|(p, n)| (p, n, Part::Kv)));
        v.extend(self.state.pooled_keys(slot, r).into_iter().map(|(p, n)| (p, n, Part::Idx)));
        if let Some(bank) = self.drafter.qsa_bank() {
            v.extend(bank.positional(slot, head_rows, true, true).into_iter().map(|(p, n)| (p, n, Part::Head)));
        }
        v
    }
}
