//! Qwen4-35B-A3B model runner (hybrid DeltaNet + QSA + PLE + MoE).

use std::os::raw::c_void;
use std::path::Path;
use std::sync::Arc;

use tenyak_cuda::bufspec::{check_drift, BufBacking, BufObservation};
use knobs::Ns;
use tenyak_cuda::kernels::KvDtype;
use tenyak_cuda::{bf16_to_f32, ops, DeviceBuf, PinnedBuf, Stream, VmmRange};
use tenyak_model::{ModelConfig, ModelStore, NgramHasher, TextConfig};

use crate::rope::RopeTable;
use crate::runner::{decode_u32_slice, encode_u32_slice, DraftVocabPolicy, MropeSpan, Runtime};
use crate::spec::Drafter;
use crate::state::{StatePlan, StatePool};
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
    /// Refuse a configuration whose state, workspaces, drafter, KV budget and
    /// not-yet-resident weights do not fit `MemAvailable`, before any of it
    /// is allocated (issues #55 and #86).  `Engine` calls this before it
    /// starts the weight warmers, so nothing is in flight; weights already
    /// mapped from a `tenyak-hold` holder count as resident.
    ///
    /// The plan is arithmetic (`memplan::Qwen4Plan`: the allocators build from
    /// the same functions), so it touches the GPU for nothing but the VMM
    /// granularity of a pooled cache.  A pooled cache counts its
    /// `--kv-cache-gb` budget, or all slots at `--max-len` when the pool cannot
    /// reach the cap (`Qwen4Plan::kv_pool_max`).  `dflash` is the DFlash2
    /// directory the server will attach once the engine is up (its drafter is
    /// allocated then, not here).  Not counted, as in `memplan`: the prefix
    /// cache and store (their own guard, `PrefixCache::new`), the vision tower
    /// and the CUDA context (the margin).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_memory(
        model_cfg: &ModelConfig,
        store: &Arc<ModelStore>,
        max_tokens: usize,
        slots: usize,
        max_len: usize,
        logits_rows: usize,
        kv_cache: Option<usize>,
        kv_dtype: KvDtype,
        include_mtp: bool,
        dflash: Option<&Path>,
    ) -> Result<(), String> {
        use crate::coded::{coded_mode, CodedMode, CodedState};
        use crate::memplan::{qwen4_fit, qwen4_what, Qwen4Plan, Qwen4PlanArgs};
        if crate::memguard::skip_requested() {
            return Ok(());
        }
        let tc = model_cfg.as_qwen4().ok_or("Qwen4Runner requires a Qwen4Moe ModelConfig")?;
        let paged = kv_cache.is_some();
        let plan = Qwen4Plan::new(
            tc,
            &Qwen4PlanArgs {
                slots,
                max_len,
                max_tokens,
                logits_rows,
                paged,
                kv_dtype,
                // `memplan`'s rule: conservative against `w.mtp.is_some()`
                mtp: include_mtp && tc.mtp_num_hidden_layers.unwrap_or(0) > 0,
                dflash,
                ngram_row_bytes: store.ngram.as_ref().map(|t| t.row_bytes).unwrap_or(0),
                granularity: if paged { VmmRange::granularity() } else { 1 },
            },
        )?;
        // The coded copy of the decode weights (#60): metadata only.  Weights that
        // do not resolve fail `build` with their own message right after.
        let mode = coded_mode();
        let coded = if mode == CodedMode::Off {
            0
        } else {
            Weights::resolve(store.clone(), tc)
                .map(|w| CodedState::new(&w, store, tc, mode).planned_bytes() as u64)
                .unwrap_or(0)
        };
        let kv = kv_cache.unwrap_or(0) as u64;
        let weights = store.warmable_bytes().saturating_sub(store.resident_bytes());
        let what = qwen4_what(&plan, slots, max_len, kv, coded, weights);
        qwen4_fit(&plan, kv, coded, weights, crate::memguard::mem_available(), false, &what).map(|_| ())
    }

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
        let mut coded = crate::coded::CodedState::new(&w, store, &cfg, crate::coded::coded_mode());
        let max_len = if kv_cache.is_some() {
            StatePool::paged_layout(&cfg, max_len).0
        } else {
            max_len
        };
        // one plan, bound once: the pool is built from it, and #113 clamps the
        // warm budget below with it
        let state_plan = StatePlan::new(&cfg, slots, max_len, kv_cache.is_some(), kv_dtype)?;
        let rope = RopeTable::new(&cfg, stream, max_len)?;
        let ws = Workspace::new(&cfg, max_tokens, logits_rows)?;
        let state = StatePool::build_from(&cfg, &state_plan)?;

        // Cap the background warmer so it cannot spend memory the state pool
        // and workspace already claimed.
        if let Ok(info) = tenyak_cuda::device_info() {
            let margin = 8usize << 30;
            // #113: clamp with kv_counted_for(&state_plan, include_mtp && w.mtp.is_some(), ...)
            let base_claimed = state.device_bytes() + kv_cache.unwrap_or(0) + ws.device_bytes() + margin;
            // the coded slab (#60) must not come out of the warmer's budget or the box's margin:
            // if it would, coding (or just its HC part) is off for this run, decided here before anything is reduced
            // (weights imported from a holder are resident in the holder: only the margin check applies)
            let (warmable, resident) = if store.is_imported() {
                (0, 0)
            } else {
                (store.warmable_bytes(), store.resident_bytes())
            };
            // the hyper-connection part (#71) goes first, under its own 8 GiB floor, and never takes the
            // dense copy with it
            coded.fit(info.total_mem as u64, base_claimed as u64, warmable, resident, crate::memguard::mem_available());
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

        // The runner's own buffers, in the order they are allocated below
        // (`crate::memplan::forward_rows`): the DeltaNet layers' fp32
        // `A_log`/`dt_bias` pairs, the MoE scratch, the GDN chunk pre-pass, the
        // shared QSA workspace and the pinned n-gram staging.
        let ngram_row_bytes = store.ngram.as_ref().map(|t| t.row_bytes).unwrap_or(0);
        let gdn_layers: Vec<usize> = w
            .layers
            .iter()
            .enumerate()
            .filter(|(_, lw)| lw.gdn.is_some())
            .map(|(l, _)| l)
            .collect();
        let rows = crate::memplan::forward_rows(&cfg, max_tokens, slots, state.max_groups, ngram_row_bytes, &gdn_layers);
        let mut cur = rows.cursor().map_err(|e| e.to_string())?;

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
        for (l, lw) in w.layers.iter().enumerate() {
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
                    let bytes = cur.next_device("gdn_params", Some(l)).map_err(|e| e.to_string())?;
                    let b = DeviceBuf::new(bytes).map_err(|e| format!("gdn params: {e}"))?;
                    b.copy_from_host(&v).map_err(|e| format!("gdn params: {e}"))?;
                    Some(b)
                }
            });
        }

        let gate_act = ops::GateActivation::from_name(cfg.output_gate())
            .ok_or_else(|| format!("unsupported output_gate_type {:?}", cfg.output_gate()))?;

        // the same sizes `memplan` and `check_memory` plan with (already `.max(256)`)
        let moe_ws = DeviceBuf::new(cur.next_device("moe_ws", None).map_err(|e| e.to_string())?)
            .map_err(|e| format!("moe ws: {e}"))?;
        let gdn_ws = DeviceBuf::new(cur.next_device("gdn_ws", None).map_err(|e| e.to_string())?)
            .map_err(|e| format!("gdn ws: {e}"))?;
        let qsa_ws = DeviceBuf::new(cur.next_device("qsa_ws", None).map_err(|e| e.to_string())?)
            .map_err(|e| format!("qsa ws: {e}"))?;

        let pinned_stride = max_tokens * cfg.ngram_heads() * ngram_row_bytes;
        let pinned = PinnedBuf::new(cur.next_pinned("pinned", None).map_err(|e| e.to_string())?)
            .map_err(|e| format!("pinned: {e}"))?;
        cur.finish().map_err(|e| e.to_string())?;
        // and what was allocated must be exactly what the table asked for
        let mut observed = Vec::with_capacity(rows.len());
        for (l, b) in gdn_params.iter().enumerate() {
            if let Some(b) = b {
                observed.push(BufObservation::root("gdn_params", Some(l), BufBacking::Device, b.bytes(), b.as_ptr()));
            }
        }
        for (name, b) in [("moe_ws", &moe_ws), ("gdn_ws", &gdn_ws), ("qsa_ws", &qsa_ws)] {
            observed.push(BufObservation::root(name, None, BufBacking::Device, b.bytes(), b.as_ptr()));
        }
        observed.push(BufObservation::root("pinned", None, BufBacking::Pinned, pinned.bytes(), pinned.device_ptr()));
        check_drift("qwen4 runner", rows.rows(), &observed).map_err(|e| e.to_string())?;

        stream.sync().map_err(|e| format!("sync: {e}"))?;

        let drafter = match &w.mtp {
            None => Drafter::None,
            Some(_) if !include_mtp => Drafter::None,
            Some(mw) => {
                let max_rows = crate::memplan::mtp_rows(max_tokens);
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
            max_layers: knobs::ns::value(Ns::Check, "max-layers")
                .and_then(|v| v.parse().ok())
                .unwrap_or(usize::MAX),
            inject_qsa_dir: knobs::ns::value(Ns::Check, "qsa-idx-dir").map(str::to_string),
            inject_qsa_file: knobs::ns::value(Ns::Check, "qsa-idx").map(str::to_string),
            inject_router_dir: knobs::ns::value(Ns::Check, "router-dir").map(str::to_string),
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
        let mut h = crate::fingerprint::base(rt.common_cfg.arch, &rt.model_cfg.quant, &rt.store.dir);

        // 1. Checkpoint config files raw bytes (in `base`) + core TextConfig fields.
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
        crate::fingerprint::shard_manifest(&mut h, &rt.store.shards);

        // 3. Weight format per layer (FP8 vs BF16) + n-gram FP8 decode flag.
        h.update_u64(self.w.layers.len() as u64);
        for l in &self.w.layers {
            let is_fp8 = matches!(l.moe.format, ExpertFormat::Fp8Block { .. }) as u64;
            h.update_u64(is_fp8);
        }
        let ngram_fp8 = rt.store.ngram.as_ref().is_some_and(|n| n.decode.is_some()) as u64;
        h.update_u64(ngram_fp8);

        // 4. KV cache format and exact range/snapshot geometry.
        let (range_count, pieces) = if self.state.slots == 0 {
            (0, None)
        } else {
            let sizes: Vec<usize> = self.prefix_pieces(0).iter().map(|p| p.1).collect();
            (self.prefix_store_ranges(0, 0, 0).len(), Some(sizes))
        };
        crate::fingerprint::kv_geometry(
            &mut h,
            self.state.kv_dtype,
            self.state.kv_row,
            range_count,
            self.prefix_kv_token_bytes(),
            pieces.as_deref(),
        );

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
