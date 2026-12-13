//! Inkling-2-Mini model runner (24-layer / 48-visit looped hybrid SWA+Global
//! attention + Block Attention Residuals + Cross-Pass Messages + NVFP4/MXFP8 MoE).

use std::os::raw::c_void;
use std::os::unix::ffi::OsStrExt;
use std::rc::Rc;
use std::sync::Arc;

use tenyak_cuda::kernels::KvDtype;
use tenyak_cuda::{f32_to_bf16, inkling2, inkling2_mma, ops, DeviceBuf, Lt, Stream};
use tenyak_model::safetensors::Dtype;
use tenyak_model::{
    Inkling2QuantConfig, Inkling2TextConfig, ModelArch, ModelConfig, ModelStore, QuantFormat,
    QuantScheme, TensorId, VisionArchConfig, WeightMatrix,
};

use crate::dspark::DsparkDrafter;
use crate::forward::Engine;
use crate::prefixdisk::Sha256;
use crate::runner::{DraftVocabPolicy, GraphKey, ImageInput, Runtime, EXTRA_LOGITS_ROWS};
use crate::state::{copy_device_to_device, reset_poison, KvBank, Layered};
use crate::vision_inkling2::Inkling2VisionTower;

// Split-K partitions of a decode row's keys (at least 128 keys each; #52).
// 32..128 measured the same at 8k and 64k; 48 fills the 48 SMs with the 8 kv
// heads and keeps a 16-row workspace (9.6 MB) in L2.
const ATTN_DEC_MAX_SPLITS: usize = 48;
const SMALL_T_THRESHOLD: usize = crate::ROW_INVARIANT_MAX_T;

/// The KV formats Inkling2's global-attention cache can hold: bf16 and fp8 (issue #62).
/// The SWA rings and the DSpark drafter's KV are always bf16.  NVFP4 is refused: its
/// 16-element block amax does not fit the fused writer's lane-strided rows, and its quality
/// on Inkling is unmeasured.  Called at every entry (engine options, the memory plan, the
/// runner) so the refusal comes before any weights are opened.
pub(crate) fn inkling2_kv_dtype_ok(kv_dtype: KvDtype) -> Result<(), String> {
    match kv_dtype {
        KvDtype::Bf16 | KvDtype::Fp8 => Ok(()),
        KvDtype::Nvfp4 => Err(format!(
            "Inkling2 supports bf16 and fp8 KV caches (got {})",
            kv_dtype.name()
        )),
    }
}

/// Rows up to which the expert GEMMs use the GEMV-style decode kernels (`k_moed_*`) instead
/// of the tensor-core GEMM.  They read the packed experts once per row-group and are
/// memory-bound at decode, where the GEMM's 36 x 129 grid has only 288 live blocks (#66).
/// Default 16 = `ROW_INVARIANT_MAX_T`: every plain decode and every speculative verify batch takes
/// the same kernel, which is what keeps speculation bit-identical to plain decode.
/// `TENYAK_INKLING_MOED_MAX_T=0` restores the tensor-core path; values of 1..15 are refused
/// by `moed_max_t_check` (they would send a plain row and a verify row to different kernels).
const MOED_DEFAULT_MAX_T: usize = crate::ROW_INVARIANT_MAX_T;

fn moed_max_t() -> usize {
    static MAX_T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_T.get_or_init(|| {
        std::env::var("TENYAK_INKLING_MOED_MAX_T")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(MOED_DEFAULT_MAX_T)
    })
}

/// Refuses `TENYAK_INKLING_MOED_MAX_T` values in `1..15`.  Called at every entry, like
/// `inkling2_kv_dtype_ok`: engine options (before the weights are opened), the memory plan and
/// the runner.
pub(crate) fn inkling2_moed_max_t_ok() -> Result<(), String> {
    moed_max_t_check(moed_max_t())
}

fn moed_max_t_check(m: usize) -> Result<(), String> {
    if m != 0 && m < MOED_DEFAULT_MAX_T {
        return Err(format!(
            "TENYAK_INKLING_MOED_MAX_T={m}: use 0 (tensor-core experts) or >= {MOED_DEFAULT_MAX_T}; \
             a smaller value runs a speculative verify batch through a different expert kernel \
             than plain decode"
        ));
    }
    Ok(())
}

fn req_tensor(
    store: &ModelStore,
    name: &str,
    expected_shape: &[usize],
    expected_dtype: Dtype,
) -> Result<TensorId, String> {
    let info = store.require(name)?;
    if info.dtype != expected_dtype {
        return Err(format!(
            "{name}: expected dtype {:?}, got {:?}",
            expected_dtype, info.dtype
        ));
    }
    if info.shape != expected_shape {
        return Err(format!(
            "{name}: expected shape {:?}, got {:?}",
            expected_shape, info.shape
        ));
    }
    Ok(info.id)
}

fn check_matrix_info(
    store: &ModelStore,
    id: TensorId,
    expected_shape: &[usize],
    expected_dtype: Dtype,
    label: &str,
) -> Result<(), String> {
    let info = &store.infos()[id];
    if info.dtype != expected_dtype {
        return Err(format!(
            "{label} ({}): expected dtype {:?}, got {:?}",
            info.name, expected_dtype, info.dtype
        ));
    }
    if info.shape != expected_shape {
        return Err(format!(
            "{label} ({}): expected shape {:?}, got {:?}",
            info.name, expected_shape, info.shape
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(crate) struct ControllerWeights {
    pub down_weight: TensorId,
    pub forget_weight: TensorId,
    pub gain_weight: TensorId,
}

#[derive(Clone, Copy)]
pub(crate) struct LayerControllers {
    pub attn: ControllerWeights,
    pub k: ControllerWeights,
    pub v: ControllerWeights,
    pub mlp: ControllerWeights,
}

pub(crate) enum LayerSconvAndNorm {
    Local {
        k_sconv: TensorId,
        v_sconv: TensorId,
        attn_norm: TensorId,
    },
    Global {
        k_sconv_static_w: TensorId,
        k_sconv_weight_proj: TensorId,
        v_sconv_static_w: TensorId,
        v_sconv_weight_proj: TensorId,
        q_input_norm: TensorId,
        k_input_norm: TensorId,
        v_input_norm: TensorId,
        qkv_input_norm: usize, // index into packed device buffers
    },
}

pub(crate) struct Inkling2LayerWeights {
    pub is_global: bool,
    pub is_boundary: bool,
    pub nq: usize,
    pub nkv: usize,
    pub hd: usize,
    pub rel_extent: usize,
    pub window: usize,

    pub qrg_sink_w: DeviceBuf,
    pub kv_w: DeviceBuf,
    pub wo_ud: TensorId,
    pub q_l2_clip_scale: TensorId,
    pub rel_l2_clip_scale: TensorId,
    pub rel_logits_proj: TensorId,
    pub rel_proj_t: DeviceBuf,

    pub sconv_and_norm: LayerSconvAndNorm,
    pub attn_sconv: TensorId,
    pub mlp_norm: TensorId,
    pub mlp_sconv: TensorId,

    pub gate_weight: TensorId,
    pub gate_bias: Option<TensorId>,
    pub w13: WeightMatrix,
    pub w2: WeightMatrix,

    pub controllers: Option<LayerControllers>,
}

pub struct Inkling2Weights {
    pub embed: TensorId,
    pub embed_norm: TensorId,
    pub norm: TensorId,
    pub unembed: TensorId,
    pub attn_queries: Vec<Option<TensorId>>,
    pub mlp_queries: Vec<TensorId>,
    pub output_query: TensorId,
    pub cross_pass_queries: Option<TensorId>,
    pub cross_pass_kv_queries: Option<TensorId>,
    pub qkv_norms_packed: Vec<DeviceBuf>,
    pub(crate) layers: Vec<Inkling2LayerWeights>,
}

impl Inkling2Weights {
    pub fn resolve(
        store: &Arc<ModelStore>,
        cfg: &Inkling2TextConfig,
        qcfg: Option<&Inkling2QuantConfig>,
    ) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let l_num = cfg.num_hidden_layers;
        let vocab = cfg.vocab_size;
        let e = cfg.n_routed_experts;
        let i_dim = cfg.intermediate_size;
        let d_rel = cfg.d_rel;
        let k_sz = cfg.sconv_kernel_size;
        let core_start = cfg.loop_config.core_start;
        let core_end = cfg.loop_config.core_end;
        let l_core = core_end.saturating_sub(core_start);
        let gate_rank = cfg.loop_config.gate_rank;
        if gate_rank > 256 {
            return Err(format!(
                "Inkling2 requires loop_config.gate_rank <= 256 (got {gate_rank})"
            ));
        }

        let embed = req_tensor(store, "model.llm.embed.weight", &[vocab, h], Dtype::BF16)?;
        let embed_norm = req_tensor(store, "model.llm.embed_norm.weight", &[h], Dtype::BF16)?;
        let norm = req_tensor(store, "model.llm.norm.weight", &[h], Dtype::BF16)?;
        let unembed = req_tensor(store, "model.llm.unembed.weight", &[vocab, h], Dtype::BF16)?;

        let mut attn_queries = Vec::with_capacity(l_num);
        attn_queries.push(None);
        for l in 1..l_num {
            let name = format!("model.llm.attn_res.attn_queries.{}", l - 1);
            let shape: &[usize] = if cfg.is_global_layer(l) {
                &[3, h]
            } else {
                &[h]
            };
            attn_queries.push(Some(req_tensor(store, &name, shape, Dtype::F32)?));
        }

        let mut mlp_queries = Vec::with_capacity(l_num);
        for l in 0..l_num {
            let name = format!("model.llm.attn_res.mlp_queries.{l}");
            mlp_queries.push(req_tensor(store, &name, &[h], Dtype::F32)?);
        }
        let output_query = req_tensor(store, "model.llm.attn_res.output_query", &[h], Dtype::F32)?;

        let (cross_pass_queries, cross_pass_kv_queries) =
            if cfg.loop_config.num_passes > 1 && l_core > 0 {
                (
                    Some(req_tensor(
                        store,
                        "model.llm.middle_cycle_cross_pass_queries",
                        &[2 * l_core, h],
                        Dtype::F32,
                    )?),
                    Some(req_tensor(
                        store,
                        "model.llm.middle_cycle_cross_pass_kv_queries",
                        &[2 * l_core, h],
                        Dtype::F32,
                    )?),
                )
            } else {
                (None, None)
            };

        let mut qkv_norms_packed = Vec::new();
        let mut layers = Vec::with_capacity(l_num);

        for l in 0..l_num {
            let is_global = cfg.is_global_layer(l);
            let is_boundary = l.is_multiple_of(cfg.n_layers_per_attn_res_block.max(1));
            let (nq, nkv, hd, rel_extent, window) = if is_global {
                (
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                    cfg.rel_extent,
                    0,
                )
            } else {
                (
                    cfg.swa_num_attention_heads,
                    cfg.swa_num_key_value_heads,
                    cfg.swa_head_dim,
                    cfg.sliding_window_size,
                    cfg.sliding_window_size,
                )
            };
            let q_dim = nq * hd;
            let kv_dim = nkv * hd;
            let lp = format!("model.llm.layers.{l}");

            let wq_du = req_tensor(
                store,
                &format!("{lp}.attn.wq_du.weight"),
                &[q_dim, h],
                Dtype::BF16,
            )?;
            let wk_dv = req_tensor(
                store,
                &format!("{lp}.attn.wk_dv.weight"),
                &[kv_dim, h],
                Dtype::BF16,
            )?;
            let wv_dv = req_tensor(
                store,
                &format!("{lp}.attn.wv_dv.weight"),
                &[kv_dim, h],
                Dtype::BF16,
            )?;
            let wo_ud = req_tensor(
                store,
                &format!("{lp}.attn.wo_ud.weight"),
                &[h, q_dim],
                Dtype::BF16,
            )?;
            let gate_attn = req_tensor(
                store,
                &format!("{lp}.attn.gate_attn.weight"),
                &[q_dim, h],
                Dtype::BF16,
            )?;
            let attn_sink_proj = req_tensor(
                store,
                &format!("{lp}.attn.attn_sink_proj.weight"),
                &[nq, h],
                Dtype::BF16,
            )?;
            let wr_du = req_tensor(
                store,
                &format!("{lp}.attn.wr_du.weight"),
                &[nq * d_rel, h],
                Dtype::BF16,
            )?;
            let q_l2_clip_scale = req_tensor(
                store,
                &format!("{lp}.attn.q_l2_clip.scale"),
                &[nq, hd],
                Dtype::BF16,
            )?;
            let rel_l2_clip_scale = req_tensor(
                store,
                &format!("{lp}.attn.rel_l2_clip.scale"),
                &[nq, d_rel],
                Dtype::BF16,
            )?;
            let rel_logits_proj = req_tensor(
                store,
                &format!("{lp}.attn.rel_logits_proj.proj"),
                &[d_rel, rel_extent],
                Dtype::BF16,
            )?;

            // packed on the device from the resident weights, not from the
            // mmap (whose pages a holder or the warmer has evicted; #54)
            let qrg_sink_w = crate::weights::concat_resident(
                store,
                &[wq_du, wr_du, gate_attn, attn_sink_proj],
                256,
                "qrg_sink_w",
            )?;
            let kv_w = crate::weights::concat_resident(store, &[wk_dv, wv_dv], 256, "kv_w")?;

            let rel_src = &crate::weights::resident_bytes(store, rel_logits_proj, "rel_logits_proj")?;
            let mut rel_t_host = vec![0u8; rel_extent * d_rel * 2];
            for u in 0..d_rel {
                for d in 0..rel_extent {
                    let s_off = (u * rel_extent + d) * 2;
                    let d_off = (d * d_rel + u) * 2;
                    rel_t_host[d_off] = rel_src[s_off];
                    rel_t_host[d_off + 1] = rel_src[s_off + 1];
                }
            }
            let rel_proj_t = DeviceBuf::new(rel_t_host.len().max(256))
                .map_err(|e| format!("rel_proj_t alloc: {e}"))?;
            rel_proj_t
                .copy_from_host(&rel_t_host)
                .map_err(|e| format!("rel_proj_t copy: {e}"))?;

            let sconv_and_norm = if is_global {
                let k_sconv_static_w = req_tensor(
                    store,
                    &format!("{lp}.attn.k_sconv.static_w"),
                    &[k_sz, kv_dim],
                    Dtype::BF16,
                )?;
                let k_sconv_weight_proj = req_tensor(
                    store,
                    &format!("{lp}.attn.k_sconv.weight_proj"),
                    &[nkv * k_sz, h],
                    Dtype::BF16,
                )?;
                let v_sconv_static_w = req_tensor(
                    store,
                    &format!("{lp}.attn.v_sconv.static_w"),
                    &[k_sz, kv_dim],
                    Dtype::BF16,
                )?;
                let v_sconv_weight_proj = req_tensor(
                    store,
                    &format!("{lp}.attn.v_sconv.weight_proj"),
                    &[nkv * k_sz, h],
                    Dtype::BF16,
                )?;
                let q_input_norm = req_tensor(
                    store,
                    &format!("{lp}.q_input_norm.weight"),
                    &[h],
                    Dtype::BF16,
                )?;
                let k_input_norm = req_tensor(
                    store,
                    &format!("{lp}.k_input_norm.weight"),
                    &[h],
                    Dtype::BF16,
                )?;
                let v_input_norm = req_tensor(
                    store,
                    &format!("{lp}.v_input_norm.weight"),
                    &[h],
                    Dtype::BF16,
                )?;

                let packed_buf = crate::weights::concat_resident(
                    store,
                    &[q_input_norm, k_input_norm, v_input_norm],
                    0,
                    "qkv_input_norm",
                )?;
                let qkv_input_norm = qkv_norms_packed.len();
                qkv_norms_packed.push(packed_buf);

                LayerSconvAndNorm::Global {
                    k_sconv_static_w,
                    k_sconv_weight_proj,
                    v_sconv_static_w,
                    v_sconv_weight_proj,
                    q_input_norm,
                    k_input_norm,
                    v_input_norm,
                    qkv_input_norm,
                }
            } else {
                let k_sconv = req_tensor(
                    store,
                    &format!("{lp}.attn.k_sconv.weight"),
                    &[kv_dim, 1, k_sz],
                    Dtype::BF16,
                )?;
                let v_sconv = req_tensor(
                    store,
                    &format!("{lp}.attn.v_sconv.weight"),
                    &[kv_dim, 1, k_sz],
                    Dtype::BF16,
                )?;
                let attn_norm =
                    req_tensor(store, &format!("{lp}.attn_norm.weight"), &[h], Dtype::BF16)?;
                LayerSconvAndNorm::Local {
                    k_sconv,
                    v_sconv,
                    attn_norm,
                }
            };

            let attn_sconv = req_tensor(
                store,
                &format!("{lp}.attn_sconv.weight"),
                &[h, 1, k_sz],
                Dtype::BF16,
            )?;
            let mlp_norm = req_tensor(store, &format!("{lp}.mlp_norm.weight"), &[h], Dtype::BF16)?;
            let mlp_sconv = req_tensor(
                store,
                &format!("{lp}.mlp_sconv.weight"),
                &[h, 1, k_sz],
                Dtype::BF16,
            )?;

            let gate_weight = req_tensor(
                store,
                &format!("{lp}.mlp.gate.weight"),
                &[e, h],
                Dtype::BF16,
            )?;
            let gate_bias = if cfg.use_gate_bias {
                Some(req_tensor(
                    store,
                    &format!("{lp}.mlp.gate.bias"),
                    &[e],
                    Dtype::F32,
                )?)
            } else {
                None
            };

            let w13_name = format!("{lp}.mlp.experts.w13_weight");
            let w2_name = format!("{lp}.mlp.experts.w2_weight");
            let w13 = store.weight_matrix(&w13_name)?;
            let w2 = store.weight_matrix(&w2_name)?;

            Self::validate_expert_matrix(store, &w13_name, w13, e, 2 * i_dim, h, qcfg)?;
            Self::validate_expert_matrix(store, &w2_name, w2, e, h, i_dim, qcfg)?;

            let controllers = if l >= core_start && l < core_end && cfg.loop_config.num_passes > 1 {
                let load_ctrl = |sub: &str| -> Result<ControllerWeights, String> {
                    Ok(ControllerWeights {
                        down_weight: req_tensor(
                            store,
                            &format!("{lp}.controllers.{sub}.down_weight"),
                            &[gate_rank, 2 * h],
                            Dtype::BF16,
                        )?,
                        forget_weight: req_tensor(
                            store,
                            &format!("{lp}.controllers.{sub}.forget_weight"),
                            &[h, gate_rank],
                            Dtype::BF16,
                        )?,
                        gain_weight: req_tensor(
                            store,
                            &format!("{lp}.controllers.{sub}.gain_weight"),
                            &[h, gate_rank],
                            Dtype::BF16,
                        )?,
                    })
                };
                Some(LayerControllers {
                    attn: load_ctrl("attn")?,
                    k: load_ctrl("k")?,
                    v: load_ctrl("v")?,
                    mlp: load_ctrl("mlp")?,
                })
            } else {
                None
            };

            layers.push(Inkling2LayerWeights {
                is_global,
                is_boundary,
                nq,
                nkv,
                hd,
                rel_extent,
                window,
                qrg_sink_w,
                kv_w,
                wo_ud,
                q_l2_clip_scale,
                rel_l2_clip_scale,
                rel_logits_proj,
                rel_proj_t,
                sconv_and_norm,
                attn_sconv,
                mlp_norm,
                mlp_sconv,
                gate_weight,
                gate_bias,
                w13,
                w2,
                controllers,
            });
        }

        Ok(Self {
            embed,
            embed_norm,
            norm,
            unembed,
            attn_queries,
            mlp_queries,
            output_query,
            cross_pass_queries,
            cross_pass_kv_queries,
            qkv_norms_packed,
            layers,
        })
    }

    pub fn device_bytes(&self) -> usize {
        let packed_norms: usize = self.qkv_norms_packed.iter().map(|b| b.bytes()).sum();
        let layer_packed: usize = self
            .layers
            .iter()
            .map(|l| l.qrg_sink_w.bytes() + l.kv_w.bytes() + l.rel_proj_t.bytes())
            .sum();
        packed_norms + layer_packed
    }

    fn validate_expert_matrix(
        store: &ModelStore,
        name: &str,
        wm: WeightMatrix,
        e: usize,
        out_dim: usize,
        in_dim: usize,
        qcfg: Option<&Inkling2QuantConfig>,
    ) -> Result<(), String> {
        let expected_compute = qcfg
            .and_then(|q| q.group_for_tensor(name))
            .map(|g| g.compute_dtype.as_str());
        match wm.format {
            QuantFormat::Nvfp4 { scale, amax, denom } => {
                if let Some(exp) = expected_compute {
                    if exp != "nvfp4" {
                        return Err(format!(
                            "{name}: quant config specifies {exp}, checkpoint is nvfp4"
                        ));
                    }
                }
                if !in_dim.is_multiple_of(16) {
                    return Err(format!(
                        "{name}: NVFP4 in_dim {in_dim} must be divisible by 16"
                    ));
                }
                check_matrix_info(store, wm.data, &[e, out_dim, in_dim / 2], Dtype::U8, "w_q")?;
                check_matrix_info(
                    store,
                    scale,
                    &[e, out_dim, in_dim / 16],
                    Dtype::F8E4M3,
                    "w_s",
                )?;
                check_matrix_info(store, amax, &[e], Dtype::F32, "w_amax")?;
                check_matrix_info(store, denom, &[1], Dtype::F32, "w_denom")?;
            }
            QuantFormat::Mxfp8 { scale } => {
                if let Some(exp) = expected_compute {
                    if exp != "mxfp8" {
                        return Err(format!(
                            "{name}: quant config specifies {exp}, checkpoint is mxfp8"
                        ));
                    }
                }
                if !in_dim.is_multiple_of(32) {
                    return Err(format!(
                        "{name}: MXFP8 in_dim {in_dim} must be divisible by 32"
                    ));
                }
                check_matrix_info(store, wm.data, &[e, out_dim, in_dim], Dtype::F8E4M3, "w_q")?;
                check_matrix_info(store, scale, &[e, out_dim, in_dim / 32], Dtype::U8, "w_s")?;
            }
            other => {
                return Err(format!(
                    "{name}: unsupported Inkling2 expert QuantFormat {other:?} (expected Nvfp4 or Mxfp8)"
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(crate) enum VisitKv {
    Global(usize),
    Swa(usize),
}

pub struct Inkling2StatePool {
    pub slots: usize,
    pub max_len: usize,
    pub ring_cap: usize,
    pub paged: bool,
    pub kv_dtype: KvDtype,

    pub global_kv: KvBank,
    pub swa_k: Layered,
    pub swa_v: Layered,

    pub global_k_sconv: Layered,
    pub global_v_sconv: Layered,
    pub swa_k_sconv: Layered,
    pub swa_v_sconv: Layered,
    pub attn_sconv: Layered,
    pub mlp_sconv: Layered,

    pub(crate) visit_kv: Vec<VisitKv>,
    pub num_global_visits: usize,
    pub num_swa_visits: usize,
    pub num_visits: usize,

    pub seq_len: Vec<usize>,
    pub in_use: Vec<bool>,
}

/// The sizes [`Inkling2StatePool::build`] allocates, computed without
/// allocating anything.  `build` derives every buffer from this, so a plan and
/// the pool it describes cannot drift apart; `memplan` and the startup memory
/// guard use it to refuse a configuration before it is allocated (a dense
/// 4 x 1M pool is ~128 GiB and is zeroed on allocation, which got the process
/// OOM-killed before it could report anything; issue #55).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inkling2StatePlan {
    pub slots: usize,
    /// `max_len` after the paged layout's rounding.
    pub max_len: usize,
    pub paged: bool,
    pub num_global_visits: usize,
    pub num_swa_visits: usize,
    pub num_visits: usize,
    pub ring_cap: usize,
    /// Bytes of one global visit's K (or V) cache row.
    pub kv_row: usize,
    /// Bytes of one `(visit, slot)` slice of the global K (or V) cache.
    pub kv_slice: usize,
    /// Per-slot slice sizes of the fixed-size buffers.
    pub swa_kv_slice: usize,
    pub global_sconv_slice: usize,
    pub swa_sconv_slice: usize,
    pub hidden_sconv_slice: usize,
}

impl Inkling2StatePlan {
    pub fn new(
        cfg: &Inkling2TextConfig,
        slots: usize,
        max_len: usize,
        paged: bool,
        kv_dtype: KvDtype,
    ) -> Result<Self, String> {
        inkling2_kv_dtype_ok(kv_dtype)?;
        inkling2_moed_max_t_ok()?;
        let visits = cfg.effective_visits();
        let num_global_visits = visits.iter().filter(|&&(_, p, _)| cfg.is_global_layer(p)).count();
        let num_swa_visits = visits.len() - num_global_visits;
        let glob_nkv = cfg.num_key_value_heads;
        let glob_hd = cfg.head_dim;
        let swa_kv_dim = cfg.swa_num_key_value_heads * cfg.swa_head_dim;
        let kv_row = crate::state::kv_row_bytes(glob_nkv, glob_hd, kv_dtype)?;
        let max_len = if paged { KvBank::paged_max_len(glob_nkv, glob_hd, max_len) } else { max_len };
        let ring_cap = cfg.sliding_window_size + 32;
        let conv_hist = cfg.sconv_kernel_size.saturating_sub(1);
        Ok(Self {
            slots,
            max_len,
            paged,
            num_global_visits,
            num_swa_visits,
            num_visits: visits.len(),
            ring_cap,
            kv_row,
            kv_slice: crate::state::kv_slice_bytes(max_len, kv_row, paged),
            swa_kv_slice: ring_cap * swa_kv_dim * 2,
            global_sconv_slice: conv_hist * glob_nkv * glob_hd * 4,
            swa_sconv_slice: conv_hist * swa_kv_dim * 4,
            hidden_sconv_slice: conv_hist * cfg.hidden_size * 4,
        })
    }

    /// Per-slot bytes that do not grow with the context: the SWA rings, every
    /// sconv history and the global bank's `kv_len`.
    pub fn fixed_per_slot(&self) -> usize {
        2 * self.num_swa_visits * (self.swa_kv_slice + self.swa_sconv_slice)
            + 2 * self.num_global_visits * self.global_sconv_slice
            + 2 * self.num_visits * self.hidden_sconv_slice
    }

    /// Bytes per token of context, over every global visit (K and V).
    pub fn per_token(&self) -> usize {
        self.num_global_visits * 2 * self.kv_row
    }

    /// Bytes of the global K/V rows at `max_len` for every slot.
    pub fn kv_bytes(&self) -> usize {
        2 * self.num_global_visits * self.slots * self.kv_slice
    }

    /// Bytes `build` commits up front: everything, except that a paged pool
    /// backs its KV rows only as they are used (they come out of the
    /// `--kv-cache-gb` budget instead).
    pub fn device_bytes(&self) -> usize {
        let kv_len = self.num_global_visits * self.slots * 4;
        let fixed = self.slots * self.fixed_per_slot() + kv_len;
        if self.paged { fixed } else { fixed + self.kv_bytes() }
    }
}

impl Inkling2StatePool {
    /// The sizes `build` would allocate, without allocating.
    pub fn plan(
        cfg: &Inkling2TextConfig,
        slots: usize,
        max_len: usize,
        paged: bool,
        kv_dtype: KvDtype,
    ) -> Result<Inkling2StatePlan, String> {
        Inkling2StatePlan::new(cfg, slots, max_len, paged, kv_dtype)
    }

    pub fn build(
        cfg: &Inkling2TextConfig,
        slots: usize,
        max_len: usize,
        paged: bool,
        kv_dtype: KvDtype,
    ) -> Result<Self, String> {
        let plan = Inkling2StatePlan::new(cfg, slots, max_len, paged, kv_dtype)?;
        let visits = cfg.effective_visits();
        let mut visit_kv = Vec::with_capacity(visits.len());
        let mut num_global_visits = 0usize;
        let mut num_swa_visits = 0usize;
        for &(_, phys, _) in &visits {
            if cfg.is_global_layer(phys) {
                visit_kv.push(VisitKv::Global(num_global_visits));
                num_global_visits += 1;
            } else {
                visit_kv.push(VisitKv::Swa(num_swa_visits));
                num_swa_visits += 1;
            }
        }

        let ring_cap = plan.ring_cap;
        let global_kv = KvBank::new_dense(
            slots,
            max_len,
            num_global_visits,
            cfg.num_key_value_heads,
            cfg.head_dim,
            kv_dtype,
            paged,
        )?;
        let actual_max_len = global_kv.max_len;

        let swa_k = Layered::new(num_swa_visits, slots, plan.swa_kv_slice, "swa_k")?;
        let swa_v = Layered::new(num_swa_visits, slots, plan.swa_kv_slice, "swa_v")?;
        let global_k_sconv =
            Layered::new(num_global_visits, slots, plan.global_sconv_slice, "global_k_sconv")?;
        let global_v_sconv =
            Layered::new(num_global_visits, slots, plan.global_sconv_slice, "global_v_sconv")?;
        let swa_k_sconv = Layered::new(num_swa_visits, slots, plan.swa_sconv_slice, "swa_k_sconv")?;
        let swa_v_sconv = Layered::new(num_swa_visits, slots, plan.swa_sconv_slice, "swa_v_sconv")?;
        let attn_sconv = Layered::new(visits.len(), slots, plan.hidden_sconv_slice, "attn_sconv")?;
        let mlp_sconv = Layered::new(visits.len(), slots, plan.hidden_sconv_slice, "mlp_sconv")?;

        let pool = Self {
            slots,
            max_len: actual_max_len,
            ring_cap,
            paged,
            kv_dtype,
            global_kv,
            swa_k,
            swa_v,
            global_k_sconv,
            global_v_sconv,
            swa_k_sconv,
            swa_v_sconv,
            attn_sconv,
            mlp_sconv,
            visit_kv,
            num_global_visits,
            num_swa_visits,
            num_visits: visits.len(),
            seq_len: vec![0; slots],
            in_use: vec![false; slots],
        };
        // The plan is what memplan and the startup guard trust; it must be
        // exactly what was allocated.
        if pool.max_len != plan.max_len
            || pool.device_bytes() != plan.device_bytes()
            || pool.per_slot_bytes() != (plan.fixed_per_slot(), plan.per_token())
        {
            return Err(format!(
                "inkling2 state plan drifted from the pool: plan {} B / max_len {} / ({}, {}), pool {} B / max_len {} / {:?}",
                plan.device_bytes(),
                plan.max_len,
                plan.fixed_per_slot(),
                plan.per_token(),
                pool.device_bytes(),
                pool.max_len,
                pool.per_slot_bytes()
            ));
        }
        Ok(pool)
    }

    pub fn alloc_slot(&mut self) -> Option<usize> {
        let slot = self.in_use.iter().position(|u| !*u)?;
        self.in_use[slot] = true;
        self.seq_len[slot] = 0;
        Some(slot)
    }

    pub fn claim_slot(&mut self, slot: usize, keep: bool) -> Result<(), String> {
        if self.in_use[slot] {
            return Err(format!("slot {slot} is in use"));
        }
        self.in_use[slot] = true;
        if !keep {
            self.seq_len[slot] = 0;
        }
        Ok(())
    }

    pub fn free_slot(&mut self, slot: usize) {
        self.in_use[slot] = false;
        self.seq_len[slot] = 0;
    }

    pub fn reset_slot(&self, slot: usize) -> Result<(), String> {
        for (l, positional) in [
            (&self.swa_k, true),
            (&self.swa_v, true),
            (&self.global_k_sconv, false),
            (&self.global_v_sconv, false),
            (&self.swa_k_sconv, false),
            (&self.swa_v_sconv, false),
            (&self.attn_sconv, false),
            (&self.mlp_sconv, false),
        ] {
            if l.per == 0 || l.layers == 0 {
                continue;
            }
            let value = if reset_poison(positional) { 0xFF } else { 0 };
            for layer in 0..l.layers {
                tenyak_cuda::memset(l.at(layer, slot), value, l.per)
                    .map_err(|e| format!("reset inkling2 slot {slot}: {e}"))?;
            }
        }
        self.global_kv.reset_slot(slot)
    }

    pub fn reset_slot_state(&self, slot: usize) -> Result<(), String> {
        for l in [
            &self.swa_k,
            &self.swa_v,
            &self.global_k_sconv,
            &self.global_v_sconv,
            &self.swa_k_sconv,
            &self.swa_v_sconv,
            &self.attn_sconv,
            &self.mlp_sconv,
        ] {
            if l.per == 0 || l.layers == 0 {
                continue;
            }
            for layer in 0..l.layers {
                tenyak_cuda::memset(l.at(layer, slot), 0, l.per)
                    .map_err(|e| format!("reset inkling2 slot state {slot}: {e}"))?;
            }
        }
        self.global_kv.reset_slot_state(slot)
    }

    pub fn device_bytes(&self) -> usize {
        self.global_kv.device_bytes()
            + self.swa_k.bytes()
            + self.swa_v.bytes()
            + self.global_k_sconv.bytes()
            + self.global_v_sconv.bytes()
            + self.swa_k_sconv.bytes()
            + self.swa_v_sconv.bytes()
            + self.attn_sconv.bytes()
            + self.mlp_sconv.bytes()
    }

    pub fn per_slot_bytes(&self) -> (usize, usize) {
        let fixed = self.global_kv.fixed_per_slot_bytes()
            + self.swa_k.layers * self.swa_k.per
            + self.swa_v.layers * self.swa_v.per
            + self.global_k_sconv.layers * self.global_k_sconv.per
            + self.global_v_sconv.layers * self.global_v_sconv.per
            + self.swa_k_sconv.layers * self.swa_k_sconv.per
            + self.swa_v_sconv.layers * self.swa_v_sconv.per
            + self.attn_sconv.layers * self.attn_sconv.per
            + self.mlp_sconv.layers * self.mlp_sconv.per;
        (fixed, self.global_kv.per_token_bytes())
    }

    pub(crate) fn prefix_pieces(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        let mut v = Vec::with_capacity(
            self.num_swa_visits * 4 + self.num_global_visits * 3 + self.num_visits * 2,
        );
        for l in 0..self.swa_k.layers {
            v.push((self.swa_k.at(l, slot), self.swa_k.per));
            v.push((self.swa_v.at(l, slot), self.swa_v.per));
        }
        for l in 0..self.global_k_sconv.layers {
            v.push((self.global_k_sconv.at(l, slot), self.global_k_sconv.per));
            v.push((self.global_v_sconv.at(l, slot), self.global_v_sconv.per));
        }
        for l in 0..self.swa_k_sconv.layers {
            v.push((self.swa_k_sconv.at(l, slot), self.swa_k_sconv.per));
            v.push((self.swa_v_sconv.at(l, slot), self.swa_v_sconv.per));
        }
        for l in 0..self.attn_sconv.layers {
            v.push((self.attn_sconv.at(l, slot), self.attn_sconv.per));
            v.push((self.mlp_sconv.at(l, slot), self.mlp_sconv.per));
        }
        self.global_kv.append_running_pieces(slot, &mut v);
        v
    }

    pub(crate) fn positional_ranges(&self, slot: usize, r: usize) -> Vec<(*mut c_void, usize)> {
        self.global_kv.positional(slot, r, true, false)
    }
}

pub struct Inkling2Workspace {
    pub max_tokens: usize,
    pub logits_rows: usize,
    pub max_tiles_cap: usize,

    pub token_ids: DeviceBuf,
    pub positions: DeviceBuf,
    pub slots: DeviceBuf,
    pub row_idx: DeviceBuf,

    pub partial: DeviceBuf,
    pub pre_loop_partial: DeviceBuf,
    pub blocks: [DeviceBuf; 4],
    pub pre_loop_blocks: Vec<DeviceBuf>,
    pub residual_f32: DeviceBuf,

    pub prev_pass_b: DeviceBuf,
    pub prev_pass_partial: DeviceBuf,
    pub layer_msgs: DeviceBuf,
    pub u_qkv_f32: DeviceBuf,
    pub u_mlp_f32: DeviceBuf,
    pub msg_cat_bf16: DeviceBuf,
    pub msg_low_bf16: DeviceBuf,
    pub msg_tmp_f32: DeviceBuf,

    pub x_qkv: DeviceBuf,
    pub qrg_sink: DeviceBuf,
    pub kv_raw: DeviceBuf,
    pub q: DeviceBuf,
    pub k_raw: DeviceBuf,
    pub v_raw: DeviceBuf,
    pub k: DeviceBuf,
    pub v: DeviceBuf,
    pub dyn_w: DeviceBuf,
    pub r: DeviceBuf,
    pub gate_attn: DeviceBuf,
    pub sink: DeviceBuf,
    pub rel_logits_f32: DeviceBuf,
    pub attn_dec_ws: DeviceBuf,
    pub attn_out: DeviceBuf,
    pub attn_proj: DeviceBuf,

    pub x_mlp: DeviceBuf,
    pub router_logits_f32: DeviceBuf,
    pub router_w_f32: DeviceBuf,
    pub router_idx: DeviceBuf,

    // MoE workspace
    pub x_q: DeviceBuf,
    pub x_s: DeviceBuf,
    pub x_amax: DeviceBuf,
    pub mid_bf16: DeviceBuf,
    pub mid_q: DeviceBuf,
    pub mid_s: DeviceBuf,
    pub mid_amax: DeviceBuf,
    pub dst2src: DeviceBuf,
    pub src2dst: DeviceBuf,
    pub pair_token: DeviceBuf,
    pub tile_expert: DeviceBuf,
    pub tile_start: DeviceBuf,
    pub tile_count: DeviceBuf,
    pub w13_out: DeviceBuf,
    pub w2_out: DeviceBuf,
    pub moe_out: DeviceBuf,

    pub final_norm: DeviceBuf,
    pub logits_in: DeviceBuf,
    pub logits_f32: DeviceBuf,
}

fn alloc(bytes: usize, what: &str) -> Result<DeviceBuf, String> {
    DeviceBuf::new(bytes.max(256))
        .map_err(|e| format!("alloc inkling2 {what} ({bytes} bytes): {e}"))
}

impl Inkling2Workspace {
    pub fn new(
        cfg: &Inkling2TextConfig,
        max_tokens: usize,
        logits_rows: usize,
        num_pre_loop_blocks: usize,
    ) -> Result<Self, String> {
        let t = max_tokens;
        let h = cfg.hidden_size;
        let e = cfg.n_routed_experts;
        let top_k = cfg.num_experts_per_tok;
        let i_dim = cfg.intermediate_size;
        let v_unpad = cfg.unpadded_vocab_size();
        let l_core = cfg
            .loop_config
            .core_end
            .saturating_sub(cfg.loop_config.core_start);
        let gate_rank = cfg.loop_config.gate_rank;

        let max_nq = cfg.num_attention_heads.max(cfg.swa_num_attention_heads);
        let max_nkv = cfg.num_key_value_heads.max(cfg.swa_num_key_value_heads);
        let max_hd = cfg.head_dim.max(cfg.swa_head_dim);
        let max_rel_ext = cfg.rel_extent.max(cfg.sliding_window_size);
        let max_q_dim = max_nq * max_hd;
        let max_kv_dim = max_nkv * max_hd;
        let max_qrg_dim = 2 * max_q_dim + max_nq * cfg.d_rel + max_nq;
        let small_t = t.min(SMALL_T_THRESHOLD);
        let moed_t = t.min(moed_max_t());

        let max_tiles_cap = inkling2_mma::moe_max_tiles(t.min(255), e, top_k, 16).max(
            inkling2_mma::moe_max_tiles(t, e, top_k, inkling2_mma::moe_tile_bm(t)),
        );
        let attn_dec_bytes =
            inkling2::attn_decode_workspace_bytes(small_t, max_nq, max_hd, ATTN_DEC_MAX_SPLITS);

        let mut pre_loop_blocks = Vec::with_capacity(num_pre_loop_blocks);
        for b in 0..num_pre_loop_blocks {
            pre_loop_blocks.push(alloc(t * h * 2, &format!("pre_loop_block_{b}"))?);
        }

        let has_loop = cfg.loop_config.num_passes > 1 && l_core > 0;

        let ws = Self {
            max_tokens: t,
            logits_rows,
            max_tiles_cap,

            token_ids: alloc(t * 4, "token_ids")?,
            positions: alloc(t * 4, "positions")?,
            slots: alloc(t * 4, "slots")?,
            row_idx: alloc(logits_rows * 4, "row_idx")?,

            partial: alloc(t * h * 2, "partial")?,
            pre_loop_partial: alloc(t * h * 2, "pre_loop_partial")?,
            blocks: [
                alloc(t * h * 2, "block_0")?,
                alloc(t * h * 2, "block_1")?,
                alloc(t * h * 2, "block_2")?,
                alloc(t * h * 2, "block_3")?,
            ],
            pre_loop_blocks,
            residual_f32: alloc(t * h * 4, "residual_f32")?,

            prev_pass_b: alloc(if has_loop { t * h * 2 } else { 0 }, "prev_pass_b")?,
            prev_pass_partial: alloc(if has_loop { t * h * 2 } else { 0 }, "prev_pass_partial")?,
            layer_msgs: alloc(if has_loop { 4 * t * h * 4 } else { 0 }, "layer_msgs")?,
            u_qkv_f32: alloc(3 * t * h * 4, "u_qkv_f32")?,
            u_mlp_f32: alloc(t * h * 4, "u_mlp_f32")?,
            msg_cat_bf16: alloc(t * 2 * h * 2, "msg_cat_bf16")?,
            msg_low_bf16: alloc(t * gate_rank * 2, "msg_low_bf16")?,
            msg_tmp_f32: alloc(
                if has_loop { small_t * (h + 64) * 4 } else { 0 },
                "msg_tmp_f32",
            )?,

            x_qkv: alloc(3 * t * h * 2, "x_qkv")?,
            qrg_sink: alloc(t * max_qrg_dim * 2, "qrg_sink")?,
            kv_raw: alloc(t * 2 * max_kv_dim * 2, "kv_raw")?,
            q: alloc(t * max_q_dim * 2, "q")?,
            k_raw: alloc(t * max_kv_dim * 2, "k_raw")?,
            v_raw: alloc(t * max_kv_dim * 2, "v_raw")?,
            k: alloc(t * max_kv_dim * 2, "k")?,
            v: alloc(t * max_kv_dim * 2, "v")?,
            dyn_w: alloc(t * max_nkv * 4 * 2, "dyn_w")?,
            r: alloc(t * max_nq * cfg.d_rel * 2, "r")?,
            gate_attn: alloc(t * max_q_dim * 2, "gate_attn")?,
            sink: alloc(t * max_nq * 2, "sink")?,
            rel_logits_f32: alloc(small_t * max_nq * max_rel_ext * 4, "rel_logits_f32")?,
            attn_dec_ws: alloc(attn_dec_bytes, "attn_dec_ws")?,
            attn_out: alloc(t * max_q_dim * 2, "attn_out")?,
            attn_proj: alloc(t * h * 2, "attn_proj")?,

            x_mlp: alloc(t * h * 2, "x_mlp")?,
            router_logits_f32: alloc(t * e * 4, "router_logits_f32")?,
            router_w_f32: alloc(t * top_k * 4, "router_w_f32")?,
            router_idx: alloc(t * top_k * 4, "router_idx")?,

            x_q: alloc(t * h, "x_q")?,
            x_s: alloc(t * (h / 16), "x_s")?,
            x_amax: alloc(t * 4, "x_amax")?,
            mid_bf16: alloc(moed_t * top_k * i_dim * 2, "mid_bf16")?,
            mid_q: alloc(t * top_k * i_dim, "mid_q")?,
            mid_s: alloc(t * top_k * (i_dim / 16), "mid_s")?,
            mid_amax: alloc(t * top_k * 4, "mid_amax")?,
            dst2src: alloc(t * top_k * 4, "dst2src")?,
            src2dst: alloc(t * top_k * 4, "src2dst")?,
            pair_token: alloc(t * top_k * 4, "pair_token")?,
            tile_expert: alloc(max_tiles_cap * 4, "tile_expert")?,
            tile_start: alloc(max_tiles_cap * 4, "tile_start")?,
            tile_count: alloc(max_tiles_cap * 4, "tile_count")?,
            w13_out: alloc(
                if t > moed_max_t() {
                    t * top_k * 2 * i_dim * 2
                } else {
                    0
                },
                "w13_out",
            )?,
            w2_out: alloc(
                if t > moed_max_t() {
                    t * top_k * h * 2
                } else {
                    0
                },
                "w2_out",
            )?,
            moe_out: alloc(t * h * 2, "moe_out")?,

            final_norm: alloc(t * h * 2, "final_norm")?,
            logits_in: alloc(logits_rows * h * 2, "logits_in")?,
            logits_f32: alloc(logits_rows * v_unpad * 4, "logits_f32")?,
        };
        let planned = Self::plan_bytes(cfg, max_tokens, logits_rows, num_pre_loop_blocks);
        if ws.device_bytes() != planned {
            return Err(format!(
                "inkling2 workspace plan drifted: planned {planned} B, allocated {} B",
                ws.device_bytes()
            ));
        }
        Ok(ws)
    }

    /// The bytes [`Self::new`] allocates, computed without allocating
    /// (`memplan` and the startup memory guard; issue #55).  `new` checks its
    /// own total against this, so the two cannot drift apart unnoticed.
    pub fn plan_bytes(
        cfg: &Inkling2TextConfig,
        max_tokens: usize,
        logits_rows: usize,
        num_pre_loop_blocks: usize,
    ) -> usize {
        let t = max_tokens;
        let h = cfg.hidden_size;
        let e = cfg.n_routed_experts;
        let top_k = cfg.num_experts_per_tok;
        let i_dim = cfg.intermediate_size;
        let v_unpad = cfg.unpadded_vocab_size();
        let l_core = cfg
            .loop_config
            .core_end
            .saturating_sub(cfg.loop_config.core_start);
        let gate_rank = cfg.loop_config.gate_rank;

        let max_nq = cfg.num_attention_heads.max(cfg.swa_num_attention_heads);
        let max_nkv = cfg.num_key_value_heads.max(cfg.swa_num_key_value_heads);
        let max_hd = cfg.head_dim.max(cfg.swa_head_dim);
        let max_rel_ext = cfg.rel_extent.max(cfg.sliding_window_size);
        let max_q_dim = max_nq * max_hd;
        let max_kv_dim = max_nkv * max_hd;
        let max_qrg_dim = 2 * max_q_dim + max_nq * cfg.d_rel + max_nq;
        let small_t = t.min(SMALL_T_THRESHOLD);
        let moed_t = t.min(moed_max_t());

        let max_tiles_cap = inkling2_mma::moe_max_tiles(t.min(255), e, top_k, 16).max(
            inkling2_mma::moe_max_tiles(t, e, top_k, inkling2_mma::moe_tile_bm(t)),
        );
        let attn_dec_bytes =
            inkling2::attn_decode_workspace_bytes(small_t, max_nq, max_hd, ATTN_DEC_MAX_SPLITS);

        let has_loop = cfg.loop_config.num_passes > 1 && l_core > 0;
        let a = |b: usize| b.max(256);
        let mut sum = num_pre_loop_blocks * a(t * h * 2);
        sum += a(t * 4);
        sum += a(t * 4);
        sum += a(t * 4);
        sum += a(logits_rows * 4);
        sum += a(t * h * 2);
        sum += a(t * h * 2);
        sum += a(t * h * 2);
        sum += a(t * h * 2);
        sum += a(t * h * 2);
        sum += a(t * h * 2);
        sum += a(t * h * 4);
        sum += a(if has_loop { t * h * 2 } else { 0 });
        sum += a(if has_loop { t * h * 2 } else { 0 });
        sum += a(if has_loop { 4 * t * h * 4 } else { 0 });
        sum += a(3 * t * h * 4);
        sum += a(t * h * 4);
        sum += a(t * 2 * h * 2);
        sum += a(t * gate_rank * 2);
        sum += a(if has_loop { small_t * (h + 64) * 4 } else { 0 });
        sum += a(3 * t * h * 2);
        sum += a(t * max_qrg_dim * 2);
        sum += a(t * 2 * max_kv_dim * 2);
        sum += a(t * max_q_dim * 2);
        sum += a(t * max_kv_dim * 2);
        sum += a(t * max_kv_dim * 2);
        sum += a(t * max_kv_dim * 2);
        sum += a(t * max_kv_dim * 2);
        sum += a(t * max_nkv * 4 * 2);
        sum += a(t * max_nq * cfg.d_rel * 2);
        sum += a(t * max_q_dim * 2);
        sum += a(t * max_nq * 2);
        sum += a(small_t * max_nq * max_rel_ext * 4);
        sum += a(attn_dec_bytes);
        sum += a(t * max_q_dim * 2);
        sum += a(t * h * 2);
        sum += a(t * h * 2);
        sum += a(t * e * 4);
        sum += a(t * top_k * 4);
        sum += a(t * top_k * 4);
        sum += a(t * h);
        sum += a(t * (h / 16));
        sum += a(t * 4);
        sum += a(moed_t * top_k * i_dim * 2);
        sum += a(t * top_k * i_dim);
        sum += a(t * top_k * (i_dim / 16));
        sum += a(t * top_k * 4);
        sum += a(t * top_k * 4);
        sum += a(t * top_k * 4);
        sum += a(t * top_k * 4);
        sum += a(max_tiles_cap * 4);
        sum += a(max_tiles_cap * 4);
        sum += a(max_tiles_cap * 4);
        sum += a(if t > moed_max_t() { t * top_k * 2 * i_dim * 2 } else { 0 });
        sum += a(if t > moed_max_t() { t * top_k * h * 2 } else { 0 });
        sum += a(t * h * 2);
        sum += a(t * h * 2);
        sum += a(logits_rows * h * 2);
        sum += a(logits_rows * v_unpad * 4);
        sum
    }

    pub fn device_bytes(&self) -> usize {
        let mut sum: usize = [
            &self.token_ids,
            &self.positions,
            &self.slots,
            &self.row_idx,
            &self.partial,
            &self.pre_loop_partial,
            &self.residual_f32,
            &self.prev_pass_b,
            &self.prev_pass_partial,
            &self.layer_msgs,
            &self.u_qkv_f32,
            &self.u_mlp_f32,
            &self.msg_cat_bf16,
            &self.msg_low_bf16,
            &self.msg_tmp_f32,
            &self.x_qkv,
            &self.qrg_sink,
            &self.kv_raw,
            &self.q,
            &self.k_raw,
            &self.v_raw,
            &self.k,
            &self.v,
            &self.dyn_w,
            &self.r,
            &self.gate_attn,
            &self.sink,
            &self.rel_logits_f32,
            &self.attn_dec_ws,
            &self.attn_out,
            &self.attn_proj,
            &self.x_mlp,
            &self.router_logits_f32,
            &self.router_w_f32,
            &self.router_idx,
            &self.x_q,
            &self.x_s,
            &self.x_amax,
            &self.mid_bf16,
            &self.mid_q,
            &self.mid_s,
            &self.mid_amax,
            &self.dst2src,
            &self.src2dst,
            &self.pair_token,
            &self.tile_expert,
            &self.tile_start,
            &self.tile_count,
            &self.w13_out,
            &self.w2_out,
            &self.moe_out,
            &self.final_norm,
            &self.logits_in,
            &self.logits_f32,
        ]
        .iter()
        .filter(|b| b.is_owned())
        .map(|b| b.bytes())
        .sum();
        for b in &self.blocks {
            sum += b.bytes();
        }
        for b in &self.pre_loop_blocks {
            sum += b.bytes();
        }
        sum
    }
}

pub(crate) struct Inkling2ExtraLogits {
    pub input: DeviceBuf,
    pub idx: DeviceBuf,
    pub out: DeviceBuf,
    pub host: Vec<f32>,
}

pub(crate) struct VerifySconvRec {
    pub buf: DeviceBuf,
    pub cap_rows: usize,
    pub snap_buf: DeviceBuf,
    pub snap_slots: usize,
    pub desc_buf: DeviceBuf,
    pub n_convs: usize,
    pub max_c: usize,
    pub k_off: Vec<usize>,
    pub v_off: Vec<usize>,
    pub attn_off: Vec<usize>,
    pub mlp_off: Vec<usize>,
}

impl VerifySconvRec {
    fn new(
        cfg: &Inkling2TextConfig,
        visits: &[(usize, usize, usize)],
        state: &Inkling2StatePool,
        cap_rows: usize,
        snap_slots: usize,
        sconv_snap_bytes: usize,
    ) -> Result<Self, String> {
        let cap = cap_rows.max(1);
        let snap_slots = snap_slots.max(1);
        let h = cfg.hidden_size;
        let glob_c = cfg.num_key_value_heads * cfg.head_dim;
        let swa_c = cfg.swa_num_key_value_heads * cfg.swa_head_dim;
        let max_c = h.max(glob_c).max(swa_c);
        let mut k_off = Vec::with_capacity(visits.len());
        let mut v_off = Vec::with_capacity(visits.len());
        let mut attn_off = Vec::with_capacity(visits.len());
        let mut mlp_off = Vec::with_capacity(visits.len());
        let mut off = 0usize;
        for &(_, phys, _) in visits {
            let kv_dim = if cfg.is_global_layer(phys) {
                glob_c
            } else {
                swa_c
            };
            k_off.push(off);
            off += cap * kv_dim * 2;
            v_off.push(off);
            off += cap * kv_dim * 2;
            attn_off.push(off);
            off += cap * h * 2;
            mlp_off.push(off);
            off += cap * h * 2;
        }
        let buf = DeviceBuf::new(off.max(256))
            .map_err(|e| format!("inkling2 verify_sconv alloc ({off} bytes): {e}"))?;
        let snap_bytes = (snap_slots * sconv_snap_bytes).max(256);
        let snap_buf = DeviceBuf::new(snap_bytes)
            .map_err(|e| format!("inkling2 verify_sconv snap alloc ({snap_bytes} bytes): {e}"))?;

        let mut descs = Vec::with_capacity(visits.len() * 4);
        let mut snap_at = 0usize;
        for v in 0..visits.len() {
            let (kc, ks, k_per, vs, v_per) = match state.visit_kv[v] {
                VisitKv::Global(g_idx) => (
                    glob_c,
                    state.global_k_sconv.at(g_idx, 0) as *mut f32,
                    state.global_k_sconv.per,
                    state.global_v_sconv.at(g_idx, 0) as *mut f32,
                    state.global_v_sconv.per,
                ),
                VisitKv::Swa(s_idx) => (
                    swa_c,
                    state.swa_k_sconv.at(s_idx, 0) as *mut f32,
                    state.swa_k_sconv.per,
                    state.swa_v_sconv.at(s_idx, 0) as *mut f32,
                    state.swa_v_sconv.per,
                ),
            };
            let entries = [
                (ks, k_per, kc, k_off[v]),
                (vs, v_per, kc, v_off[v]),
                (
                    state.attn_sconv.at(v, 0) as *mut f32,
                    state.attn_sconv.per,
                    h,
                    attn_off[v],
                ),
                (
                    state.mlp_sconv.at(v, 0) as *mut f32,
                    state.mlp_sconv.per,
                    h,
                    mlp_off[v],
                ),
            ];
            for (state_base, per, c, hist_off) in entries {
                descs.push(inkling2::SconvDesc {
                    state_base,
                    hist_base: unsafe {
                        (buf.as_ptr() as *const u8).add(hist_off) as *const c_void
                    },
                    slot_stride_f32: (per / 4) as u64,
                    snap_off_f32: (snap_at / 4) as u32,
                    c: c as i32,
                });
                snap_at += per;
            }
        }
        let n_convs = descs.len();
        let desc_bytes = (n_convs * std::mem::size_of::<inkling2::SconvDesc>()).max(256);
        let desc_buf = DeviceBuf::new(desc_bytes)
            .map_err(|e| format!("inkling2 verify_sconv desc alloc ({desc_bytes} bytes): {e}"))?;
        let desc_slice = unsafe {
            std::slice::from_raw_parts(
                descs.as_ptr() as *const u8,
                n_convs * std::mem::size_of::<inkling2::SconvDesc>(),
            )
        };
        desc_buf
            .copy_from_host(desc_slice)
            .map_err(|e| format!("inkling2 verify_sconv desc copy: {e}"))?;

        Ok(Self {
            buf,
            cap_rows: cap,
            snap_buf,
            snap_slots,
            desc_buf,
            n_convs,
            max_c,
            k_off,
            v_off,
            attn_off,
            mlp_off,
        })
    }

    fn ptr(&self, off: usize) -> *mut c_void {
        unsafe { (self.buf.as_ptr() as *mut u8).add(off) as *mut c_void }
    }
}

pub struct Inkling2Runner {
    pub cfg: Inkling2TextConfig,
    pub w: Inkling2Weights,
    pub ws: Inkling2Workspace,
    pub state: Inkling2StatePool,
    pub vision: Option<Inkling2VisionTower>,
    vision_out: Option<DeviceBuf>,
    pub dspark: Option<DsparkDrafter>,
    pub(crate) verify_sconv: Option<VerifySconvRec>,
    pub(crate) visits: Vec<(usize, usize, usize)>,
    pub(crate) num_pre_loop_blocks: usize,
    pub(crate) image_token_id: Option<u64>,
    pub(crate) inject_router_dir: Option<String>,
    pub(crate) max_visits: usize,
    pub(crate) extra_logits: Option<Inkling2ExtraLogits>,
}

impl Inkling2Runner {
    /// Refuse a configuration whose state, workspace, drafter state, KV
    /// budget and not-yet-resident weights do not fit `MemAvailable`, before
    /// any of it is allocated (issue #55).  `Engine` calls this before it
    /// starts the weight warmers, so nothing is in flight; weights already
    /// mapped from a `tenyak-hold` holder count as resident.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn check_memory(
        model_cfg: &ModelConfig,
        store: &ModelStore,
        max_tokens: usize,
        slots: usize,
        max_len: usize,
        logits_rows: usize,
        kv_cache: Option<usize>,
        kv_dtype: KvDtype,
        include_mtp: bool,
    ) -> Result<(), String> {
        let cfg = model_cfg
            .as_inkling2()
            .ok_or("Inkling2Runner requires an Inkling2Loop ModelConfig")?;
        let paged = kv_cache.is_some();
        let n_block = cfg.n_layers_per_attn_res_block.max(1);
        let num_pre_loop_blocks = (0..cfg.loop_config.core_start)
            .filter(|l| l.is_multiple_of(n_block))
            .count();
        let state_plan = Inkling2StatePool::plan(cfg, slots, max_len, paged, kv_dtype)?;
        let state = state_plan.device_bytes();
        let ws = Inkling2Workspace::plan_bytes(cfg, max_tokens, logits_rows, num_pre_loop_blocks);
        let drafter = match (include_mtp, model_cfg.mtp.as_ref()) {
            (true, Some(m)) if store.index.contains_key("mtp.fuse_weight") => {
                crate::dspark::plan_state_bytes(m, slots, state_plan.max_len, paged).0
            }
            _ => 0,
        };
        let kv = kv_cache.unwrap_or(0);
        let weights = store.warmable_bytes().saturating_sub(store.resident_bytes());
        let g = |b: usize| crate::memguard::gib(b as u64);
        crate::memguard::check_fits(
            (state + ws + drafter + kv) as u64 + weights,
            &format!(
                "{slots} slots x {max_len} tokens (state {:.1} GiB, drafter state {:.1} GiB, workspace {:.1} GiB, KV budget {:.1} GiB, weights still to load {:.1} GiB)",
                g(state),
                g(drafter),
                g(ws),
                g(kv),
                crate::memguard::gib(weights)
            ),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        model_cfg: &ModelConfig,
        store: &Arc<ModelStore>,
        stream: &Stream,
        lt: Rc<Lt>,
        max_tokens: usize,
        slots: usize,
        max_len: usize,
        logits_rows: usize,
        kv_cache: Option<usize>,
        kv_dtype: KvDtype,
        include_mtp: bool,
    ) -> Result<Self, String> {
        let cfg = model_cfg
            .as_inkling2()
            .ok_or("Inkling2Runner requires an Inkling2Loop ModelConfig")?
            .clone();
        if cfg.sconv_kernel_size != 4 {
            return Err(format!(
                "Inkling2Runner requires sconv_kernel_size == 4 (got {})",
                cfg.sconv_kernel_size
            ));
        }
        if cfg.loop_config.gate_rank > 256 {
            return Err(format!(
                "Inkling2Runner requires loop_config.gate_rank <= 256 (got {})",
                cfg.loop_config.gate_rank
            ));
        }
        inkling2_kv_dtype_ok(kv_dtype)?;
        inkling2_moed_max_t_ok()?;

        let qcfg = match &model_cfg.quant {
            QuantScheme::Inkling2Mixed(q) => Some(q),
            QuantScheme::None => None,
            QuantScheme::Fp8Block128 => {
                return Err("Inkling2Loop does not support Qwen4 Fp8Block128 quant scheme".into())
            }
        };

        let visits = cfg.effective_visits();
        let core_start = cfg.loop_config.core_start;
        let core_end = cfg.loop_config.core_end;
        let n_block = cfg.n_layers_per_attn_res_block.max(1);

        let num_pre_loop_blocks = (0..core_start)
            .filter(|l| l.is_multiple_of(n_block))
            .count();
        let num_core_blocks = (core_start..core_end)
            .filter(|l| l.is_multiple_of(n_block))
            .count();
        let num_coda_blocks = (core_end..cfg.num_hidden_layers)
            .filter(|l| l.is_multiple_of(n_block))
            .count();
        let max_blocks = num_pre_loop_blocks + num_core_blocks + num_coda_blocks;
        if max_blocks > 4 {
            return Err(format!(
                "Inkling2Runner attn_res supports at most 4 block states (got {max_blocks})"
            ));
        }
        if cfg.loop_config.num_passes > 1 && num_core_blocks > 2 {
            return Err(format!(
                "Inkling2Runner cross_pass_msgs supports at most 1 previous loop block (got {})",
                num_core_blocks.saturating_sub(1)
            ));
        }

        let w = Inkling2Weights::resolve(store, &cfg, qcfg)?;
        crate::profile::load_mark("inkling2: weights resolved + packed");
        let paged = kv_cache.is_some();
        let ws = Inkling2Workspace::new(&cfg, max_tokens, logits_rows, num_pre_loop_blocks)?;
        crate::profile::load_mark("inkling2: workspace");
        let state = Inkling2StatePool::build(&cfg, slots, max_len, paged, kv_dtype)?;
        crate::profile::load_mark("inkling2: state pool");
        let dspark = if include_mtp {
            if let Some(mtp_cfg) = model_cfg.mtp.as_ref() {
                if store.index.contains_key("mtp.fuse_weight") {
                    Some(DsparkDrafter::load_with_lt(
                        Arc::clone(store),
                        &cfg,
                        mtp_cfg,
                        slots,
                        state.max_len,
                        max_tokens,
                        paged,
                        stream,
                        lt,
                    )?)
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        crate::profile::load_mark("inkling2: DSpark drafter");
        if let Ok(info) = tenyak_cuda::device_info() {
            let margin = 8usize << 30;
            let ds_bytes = dspark.as_ref().map_or(0, |d| {
                d.state_device_bytes() + d.ws_device_bytes() + d.weight_device_bytes()
            });
            let claimed = state.device_bytes()
                + kv_cache.unwrap_or(0)
                + ws.device_bytes()
                + w.device_bytes()
                + ds_bytes
                + margin;
            let budget = info.total_mem.saturating_sub(claimed) as u64;
            store.set_warm_budget(budget);
        }

        stream.sync().map_err(|e| format!("sync: {e}"))?;

        Ok(Self {
            cfg,
            w,
            ws,
            state,
            vision: None,
            vision_out: None,
            dspark,
            verify_sconv: None,
            visits,
            num_pre_loop_blocks,
            image_token_id: model_cfg.image_token_id,
            inject_router_dir: std::env::var("TENYAK_ROUTER_DIR").ok(),
            max_visits: std::env::var("TENYAK_MAX_LAYERS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(usize::MAX),
            extra_logits: None,
        })
    }

    pub fn enable_vision(&mut self, rt: &mut Runtime, max_patches: usize) -> Result<(), String> {
        if max_patches == 0 {
            return Err("enable_vision: max_patches must be > 0".into());
        }
        let vcfg = match &rt.model_cfg.vision {
            Some(VisionArchConfig::Inkling2(v)) => v.clone(),
            _ => return Err("the checkpoint has no Inkling2 vision_config".into()),
        };
        if vcfg.text_hidden_size != self.cfg.hidden_size {
            return Err(format!(
                "vision text_hidden_size {} != text hidden_size {}",
                vcfg.text_hidden_size, self.cfg.hidden_size
            ));
        }
        let merge = vcfg.adapter_merge_size.max(1);
        let max_tokens = max_patches.div_ceil(merge * merge).max(1);
        let tower = Inkling2VisionTower::load_with_lt(
            Arc::clone(&rt.store),
            &vcfg,
            max_tokens,
            rt.lt.clone(),
        )?;
        let out_bytes = max_tokens * self.cfg.hidden_size * 2;
        let vision_out = DeviceBuf::new(out_bytes.max(256))
            .map_err(|e| format!("inkling2 vision_out alloc: {e}"))?;
        self.vision = Some(tower);
        self.vision_out = Some(vision_out);
        rt.drop_graphs();
        Ok(())
    }

    /// Decode cost model in milliseconds for a `t`-row step, calibrated for
    /// E=128, top_k=8, 48 visits with grouped sm_121a MMA MoE for `t >= 1`
    /// (`TENYAK_SPEC_COST=A,B`, default `18.0,1.1`).
    pub fn step_cost(&self, t: usize) -> f64 {
        static AB: std::sync::OnceLock<(f64, f64)> = std::sync::OnceLock::new();
        let (a, b) = *AB.get_or_init(|| {
            std::env::var("TENYAK_SPEC_COST")
                .ok()
                .and_then(|v| {
                    let mut p = v.split(',').map(|x| x.trim().parse::<f64>());
                    Some((p.next()?.ok()?, p.next()?.ok()?))
                })
                .unwrap_or((18.0, 1.1))
        });
        let e = self.cfg.n_routed_experts as f64;
        let k = self.cfg.num_experts_per_tok as f64;
        let p_miss = ((e - k) / e).clamp(0.0, 1.0);
        a + b * e * (1.0 - p_miss.powi(t as i32))
    }

    pub fn draft_vocab_policy(&self) -> DraftVocabPolicy {
        DraftVocabPolicy {
            draft_prefix: self.cfg.unpadded_vocab_size(),
            special_first: 199998,
            unpadded_vocab: self.cfg.unpadded_vocab_size(),
        }
    }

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
            c.num_attention_heads,
            c.num_key_value_heads,
            c.head_dim,
            c.swa_num_attention_heads,
            c.swa_num_key_value_heads,
            c.swa_head_dim,
            c.sliding_window_size,
            c.d_rel,
            c.rel_extent,
            c.vocab_size,
            c.unpadded_vocab_size(),
            c.n_routed_experts,
            c.num_experts_per_tok,
            c.intermediate_size,
            c.loop_config.core_start,
            c.loop_config.core_end,
            c.loop_config.num_passes,
            c.loop_config.gate_rank,
        ] {
            h.update_u64(v as u64);
        }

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

        h.update_u64(self.w.layers.len() as u64);
        for l in &self.w.layers {
            let kind = match l.w13.format {
                QuantFormat::Nvfp4 { .. } => 1u64,
                QuantFormat::Mxfp8 { .. } => 2u64,
                _ => 0u64,
            };
            h.update_u64(kind);
        }

        h.update_u64(self.state.kv_dtype.code() as u64);
        h.update_u64(self.state.global_kv.kv_row as u64);
        let range_count = if self.state.slots == 0 {
            0
        } else {
            self.prefix_store_ranges(0, 0).len()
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

        match (&self.dspark, rt.model_cfg.mtp.as_ref()) {
            (Some(_), Some(mtp)) => {
                h.update_u64(1);
                h.update_u64(mtp.num_hidden_layers as u64);
                h.update_u64(mtp.block_size as u64);
                h.update_u64(mtp.markov_rank as u64);
                h.update_u64(mtp.target_layer_ids.len() as u64);
                for &id in &mtp.target_layer_ids {
                    h.update_u64(id as u64);
                }
                h.update_u64(mtp.local_layer_ids.len() as u64);
                for &id in &mtp.local_layer_ids {
                    h.update_u64(id as u64);
                }
            }
            _ => h.update_u64(0),
        }

        h.finish()
    }

    pub(crate) fn prefix_pieces(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        let mut v = self.state.prefix_pieces(slot);
        if let Some(ds) = &self.dspark {
            v.extend(ds.prefix_pieces(slot));
        }
        v
    }

    pub fn prefix_kv_token_bytes(&self) -> usize {
        let mut per = self.state.num_global_visits * 2 * self.state.global_kv.kv_row;
        if let Some(fk) = self.dspark.as_ref().and_then(|d| d.full_kv()) {
            per += fk.layers * 2 * fk.kv_row;
        }
        per
    }

    pub(crate) fn prefix_store_ranges(
        &self,
        slot: usize,
        r: usize,
    ) -> Vec<(*mut c_void, usize, crate::prefixstore::Part)> {
        use crate::prefixstore::Part;
        let mut v: Vec<(*mut c_void, usize, Part)> = self
            .state
            .positional_ranges(slot, r)
            .into_iter()
            .map(|(p, n)| (p, n, Part::Kv))
            .collect();
        if let Some(fk) = self.dspark.as_ref().and_then(|d| d.full_kv()) {
            v.extend(
                fk.positional(slot, r, true, false)
                    .into_iter()
                    .map(|(p, n)| (p, n, Part::Kv)),
            );
        }
        v
    }

    pub(crate) fn ensure_verify_sconv(
        &mut self,
        rt: &mut Runtime,
        rows: usize,
        slots: usize,
    ) -> Result<(), String> {
        let sconv_snap_bytes = self.sconv_snapshot_bytes();
        let need_slots = slots.max(1);
        if self.verify_sconv.as_ref().is_none_or(|r| r.cap_rows < rows) {
            let cap = rows.max(crate::scheduler::SPEC_MAX_ROWS);
            let prev_slots = self.verify_sconv.as_ref().map_or(1, |r| r.snap_slots);
            let snap_slots = need_slots.max(prev_slots);
            rt.drop_recording_graphs();
            rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
            self.verify_sconv = Some(VerifySconvRec::new(
                &self.cfg,
                &self.visits,
                &self.state,
                cap,
                snap_slots,
                sconv_snap_bytes,
            )?);
        } else if let Some(rec) = self.verify_sconv.as_mut() {
            if rec.snap_slots < need_slots {
                rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
                let snap_bytes = (need_slots * sconv_snap_bytes).max(256);
                rec.snap_buf = DeviceBuf::new(snap_bytes).map_err(|e| {
                    format!("inkling2 verify_sconv snap alloc ({snap_bytes} bytes): {e}")
                })?;
                rec.snap_slots = need_slots;
            }
        }
        Ok(())
    }

    pub fn sconv_snapshot_bytes(&self) -> usize {
        self.state.global_k_sconv.layers * self.state.global_k_sconv.per
            + self.state.global_v_sconv.layers * self.state.global_v_sconv.per
            + self.state.swa_k_sconv.layers * self.state.swa_k_sconv.per
            + self.state.swa_v_sconv.layers * self.state.swa_v_sconv.per
            + self.state.attn_sconv.layers * self.state.attn_sconv.per
            + self.state.mlp_sconv.layers * self.state.mlp_sconv.per
    }

    pub(crate) fn snapshot_sconv_at(
        &self,
        slot: usize,
        stream: &Stream,
        buf: &DeviceBuf,
        off: usize,
    ) -> Result<(), String> {
        let need = self.sconv_snapshot_bytes();
        if buf.bytes() < off + need {
            return Err(format!(
                "sconv snapshot of {need} bytes at {off} does not fit {}",
                buf.bytes()
            ));
        }
        if let Some(rec) = self.verify_sconv.as_ref() {
            let state_len = self.cfg.sconv_kernel_size.saturating_sub(1);
            unsafe {
                inkling2::sconv_snapshot_batched(
                    stream,
                    rec.desc_buf.as_ptr() as *const inkling2::SconvDesc,
                    rec.n_convs,
                    slot,
                    buf.as_ptr().add(off),
                    rec.max_c,
                    state_len,
                )
            }
            .map_err(|e| format!("sconv_snapshot_batched: cuda {e}"))?;
            return Ok(());
        }
        let mut at = off;
        for (v, _) in self.visits.iter().enumerate() {
            let (ks, vs) = match self.state.visit_kv[v] {
                VisitKv::Global(g_idx) => (
                    (
                        self.state.global_k_sconv.at(g_idx, slot),
                        self.state.global_k_sconv.per,
                    ),
                    (
                        self.state.global_v_sconv.at(g_idx, slot),
                        self.state.global_v_sconv.per,
                    ),
                ),
                VisitKv::Swa(s_idx) => (
                    (
                        self.state.swa_k_sconv.at(s_idx, slot),
                        self.state.swa_k_sconv.per,
                    ),
                    (
                        self.state.swa_v_sconv.at(s_idx, slot),
                        self.state.swa_v_sconv.per,
                    ),
                ),
            };
            let attn = (self.state.attn_sconv.at(v, slot), self.state.attn_sconv.per);
            let mlp = (self.state.mlp_sconv.at(v, slot), self.state.mlp_sconv.per);
            for (src, n) in [ks, vs, attn, mlp] {
                copy_device_to_device(stream, unsafe { buf.as_ptr().add(at) }, src, n)?;
                at += n;
            }
        }
        Ok(())
    }

    pub(crate) fn rollback_sconv(
        &self,
        slot: usize,
        stream: &Stream,
        pre_buf: &DeviceBuf,
        pre_off: usize,
        row_off: usize,
        committed: usize,
    ) -> Result<(), String> {
        let rec = self
            .verify_sconv
            .as_ref()
            .ok_or("rollback_sconv: missing verify_sconv record")?;
        let need = self.sconv_snapshot_bytes();
        if pre_buf.bytes() < pre_off + need {
            return Err(format!(
                "rollback_sconv: snapshot buffer {} too small for {pre_off} + {need}",
                pre_buf.bytes()
            ));
        }
        let state_len = self.cfg.sconv_kernel_size.saturating_sub(1);
        unsafe {
            inkling2::sconv_rollback_batched(
                stream,
                rec.desc_buf.as_ptr() as *const inkling2::SconvDesc,
                rec.n_convs,
                slot,
                pre_buf.as_ptr().add(pre_off) as *const c_void,
                rec.max_c,
                row_off,
                committed,
                state_len,
            )
        }
        .map_err(|e| format!("sconv_rollback_batched: cuda {e}"))?;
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
        let img_positions: Vec<usize> = if !images.is_empty() {
            if self.vision.is_none() {
                return Err(
                    "forward called with images but enable_vision() was never called".into(),
                );
            }
            let image_token_id =
                self.image_token_id
                    .ok_or("the checkpoint has no image_token_id")? as u32;
            let positions: Vec<usize> = tokens
                .iter()
                .enumerate()
                .filter(|&(_, &tok)| tok == image_token_id)
                .map(|(i, _)| i)
                .collect();
            let total_img_tokens: usize = images
                .iter()
                .map(|img| img.grid[0] as usize * img.grid[1] as usize * img.grid[2] as usize)
                .sum();
            if positions.len() != total_img_tokens {
                return Err(format!(
                    "the prompt carries {} image placeholder tokens but the images produce {total_img_tokens} merged tokens",
                    positions.len()
                ));
            }
            let h = self.cfg.hidden_size;
            let need = total_img_tokens.max(1) * h * 2;
            if self.vision_out.as_ref().is_none_or(|b| b.bytes() < need) {
                self.vision_out = Some(
                    DeviceBuf::new(need.max(256))
                        .map_err(|e| format!("inkling2 vision_out alloc: {e}"))?,
                );
            }
            let vision = self.vision.as_mut().expect("checked above");
            let vision_out = self.vision_out.as_mut().expect("allocated above");
            if total_img_tokens <= vision.max_tokens() {
                let written = vision.encode_into(&rt.stream, images, vision_out)?;
                debug_assert_eq!(written, total_img_tokens);
            } else {
                let mut cursor = 0usize;
                for img in images {
                    let dst = unsafe { (vision_out.as_ptr() as *mut u8).add(cursor * h * 2) }
                        as *mut c_void;
                    let cap_tokens = total_img_tokens - cursor;
                    let written = vision.encode_into_ptr(
                        &rt.stream,
                        std::slice::from_ref(img),
                        dst,
                        cap_tokens,
                    )?;
                    cursor += written;
                }
                debug_assert_eq!(cursor, total_img_tokens);
            }
            positions
        } else {
            Vec::new()
        };
        let t = tokens.len();
        if t == 0 {
            return Err("empty token list".into());
        }
        if t > self.ws.max_tokens {
            return Err(format!(
                "{} tokens exceeds max_tokens {}",
                t, self.ws.max_tokens
            ));
        }
        let groups = Engine::groups(t, slots)?;
        rt.cap_slot = groups[0].slot;
        for g in &groups {
            rt.last_rows[g.slot] = g.len;
            rt.last_off[g.slot] = g.start;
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
            let full_kv = self.dspark.as_ref().and_then(|d| d.full_kv());
            let banks: Vec<&KvBank> = match full_kv {
                Some(fk) => vec![&self.state.global_kv, fk],
                None => vec![&self.state.global_kv],
            };
            for g in &groups {
                rt.kv_ensure_banks(
                    &banks,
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
        let v_unpad = self.cfg.unpadded_vocab_size();

        if let Some(&bad) = tokens
            .iter()
            .find(|&&id| id as usize >= self.cfg.vocab_size)
        {
            return Err(format!(
                "token id {bad} out of range for vocab_size {}",
                self.cfg.vocab_size
            ));
        }

        let ids: Vec<i32> = tokens.iter().map(|x| *x as i32).collect();
        let mut positions: Vec<i32> = Vec::with_capacity(t);
        for g in &groups {
            let base = self.state.seq_len[g.slot];
            positions.extend((base..base + g.len).map(|p| p as i32));
        }
        let slot_ids: Vec<i32> = slots.iter().map(|s| *s as i32).collect();
        let ridx: Vec<i32> = rows.iter().map(|r| *r as i32).collect();
        self.ws
            .token_ids
            .copy_from_host(&ids)
            .map_err(|e| format!("ids: {e}"))?;
        self.ws
            .positions
            .copy_from_host(&positions)
            .map_err(|e| format!("pos: {e}"))?;
        self.ws
            .slots
            .copy_from_host(&slot_ids)
            .map_err(|e| format!("slots: {e}"))?;
        self.ws
            .row_idx
            .copy_from_host(&ridx)
            .map_err(|e| format!("row_idx: {e}"))?;

        let key = GraphKey {
            t,
            lens: groups.iter().map(|g| g.len).collect(),
            nrows,
            rec: rt.recording,
            mrope: false,
        };
        let graphable = images.is_empty()
            && rt.graph_max_t > 0
            && t <= rt.graph_max_t
            && !rt.capture
            && !rt.trace
            && !rt.gpuprof
            && self.max_visits >= self.visits.len()
            && self.inject_router_dir.is_none();
        let mut done = false;
        if graphable {
            if let Some(g) = rt.graphs.get(&key) {
                g.launch(&rt.stream)
                    .map_err(|e| format!("graph launch: {e}"))?;
                done = true;
                rt.graph_stats.hits += 1;
            } else if !rt.graph_failed.contains(&key)
                && rt.graph_seen.get(&key).copied().unwrap_or(0) >= 1
                && !rt.store.warming()
                && rt.store.all_resident()
            {
                rt.stream
                    .begin_capture()
                    .map_err(|e| format!("graph begin: {e}"))?;
                let r = self.device_pass(rt, t, nrows, &img_positions);
                match (r, rt.stream.end_capture()) {
                    (Ok(_), Ok(g)) => {
                        rt.graph_make_room();
                        g.launch(&rt.stream)
                            .map_err(|e| format!("graph launch: {e}"))?;
                        rt.graphs.insert(key.clone(), g);
                        done = true;
                        rt.graph_stats.captures += 1;
                    }
                    (r, g) => {
                        eprintln!(
                            "[tenyak] inkling2 graph capture for T={t} failed ({}), running eagerly",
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
        if !done && self.device_pass(rt, t, nrows, &img_positions)? {
            return Ok(Vec::new());
        }
        if self.state.paged && !done {
            let full_kv = self.dspark.as_ref().and_then(|d| d.full_kv());
            let banks: Vec<&KvBank> = match full_kv {
                Some(fk) => vec![&self.state.global_kv, fk],
                None => vec![&self.state.global_kv],
            };
            let ends: Vec<(usize, usize)> = groups
                .iter()
                .map(|g| (g.slot, self.state.seq_len[g.slot] + g.len))
                .collect();
            for (slot, end) in ends {
                let len = end - self.state.seq_len[slot];
                rt.kv_map_ahead_banks(
                    &banks,
                    self.state.slots,
                    self.state.max_len,
                    true,
                    slot,
                    end,
                    len,
                )?;
            }
        }
        if !rt.recording {
            if let Some(ds) = self.dspark.as_mut() {
                let last_row_per_seq: Vec<(usize, usize)> = groups
                    .iter()
                    .map(|g| (g.slot, g.start + g.len - 1))
                    .collect();
                ds.ingest_taps(
                    &rt.stream,
                    t,
                    self.ws.positions.as_ptr() as *const i32,
                    self.ws.slots.as_ptr() as *const i32,
                    &last_row_per_seq,
                )?;
            }
        }
        rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
        rt.store.release_expert_warmer();

        for g in &groups {
            self.state.seq_len[g.slot] += g.len;
        }

        rt.download_f32_logits_ptr(self.ws.logits_f32.as_ptr(), nrows * v_unpad, "logits d2h")
    }

    fn ensure_extra_logits(&mut self) -> Result<(), String> {
        if self.extra_logits.is_none() {
            let h = self.cfg.hidden_size;
            let v_unpad = self.cfg.unpadded_vocab_size();
            self.extra_logits = Some(Inkling2ExtraLogits {
                input: DeviceBuf::new(EXTRA_LOGITS_ROWS * h * 2)
                    .map_err(|e| format!("prompt logits input: {e}"))?,
                idx: DeviceBuf::new(EXTRA_LOGITS_ROWS * 4)
                    .map_err(|e| format!("prompt logits idx: {e}"))?,
                out: DeviceBuf::new(EXTRA_LOGITS_ROWS * v_unpad * 4)
                    .map_err(|e| format!("prompt logits out: {e}"))?,
                host: vec![0f32; EXTRA_LOGITS_ROWS * v_unpad],
            });
        }
        Ok(())
    }

    pub(crate) fn logits_of_rows(
        &mut self,
        rt: &mut Runtime,
        rows: &[usize],
        out: &mut Vec<u16>,
    ) -> Result<(), String> {
        let h = self.cfg.hidden_size;
        let v_unpad = self.cfg.unpadded_vocab_size();
        out.clear();
        out.resize(rows.len() * v_unpad, 0);
        if rows.is_empty() {
            return Ok(());
        }
        if let Some(bad) = rows.iter().find(|&&r| r >= self.ws.max_tokens) {
            return Err(format!("logits row {bad} out of range"));
        }
        let head = rt.store.device_ptr(self.w.unembed)?;
        let cap = self.cfg.final_logit_softcapping;
        self.ensure_extra_logits()?;
        let final_norm_ptr = self.ws.final_norm.as_ptr() as *const c_void;
        let extra = self.extra_logits.as_mut().expect("allocated above");

        for (c, chunk) in rows.chunks(EXTRA_LOGITS_ROWS).enumerate() {
            let n = chunk.len();
            let idx: Vec<i32> = chunk.iter().map(|&r| r as i32).collect();
            extra
                .idx
                .copy_from_host(&idx)
                .map_err(|e| format!("prompt logits idx: {e}"))?;
            ops::gather_rows(
                &rt.stream,
                final_norm_ptr,
                extra.idx.as_ptr() as *const c_void,
                extra.input.as_ptr(),
                n,
                h,
            )
            .map_err(|e| format!("prompt logits gather: {e}"))?;
            Self::compute_logits_f32_raw(
                rt,
                extra.input.as_ptr() as *const c_void,
                head as *const c_void,
                extra.out.as_ptr() as *mut f32,
                n,
                v_unpad,
                h,
                cap,
            )?;
            rt.stream.sync().map_err(|e| format!("sync: {e}"))?;
            let count = n * v_unpad;
            let rc = unsafe {
                tenyak_cuda::device_to_host(
                    extra.host.as_mut_ptr() as *mut c_void,
                    extra.out.as_ptr(),
                    count * 4,
                )
            };
            if rc != 0 {
                return Err(format!("prompt logits d2h: cuda {rc}"));
            }
            let base = c * EXTRA_LOGITS_ROWS * v_unpad;
            for (dst, &val) in out[base..base + count].iter_mut().zip(&extra.host[..count]) {
                *dst = f32_to_bf16(val);
            }
        }
        Ok(())
    }

    fn gemm_bf16_f32(
        &self,
        rt: &Runtime,
        x_bf16: *const c_void,
        w_bf16: *const c_void,
        out_f32: *mut f32,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        let aligned16 = (((x_bf16 as usize) | (w_bf16 as usize)) & 15) == 0;
        if m <= SMALL_T_THRESHOLD && k >= 8 && k.is_multiple_of(8) && aligned16 {
            inkling2::lm_head_f32_softcap(&rt.stream, x_bf16, w_bf16, out_f32, m, n, k, 0.0)
                .map_err(|e| format!("skinny gemm_bf16_f32: {e}"))
        } else {
            rt.lt
                .gemm_bf16_f32(&rt.stream, x_bf16, w_bf16, out_f32, m, n, k)
                .map_err(|e| format!("lt gemm_bf16_f32: {e}"))
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_logits_f32(
        &self,
        rt: &Runtime,
        x_bf16: *const c_void,
        w_bf16: *const c_void,
        out_f32: *mut f32,
        n: usize,
        v_unpad: usize,
        h: usize,
        cap: f32,
    ) -> Result<(), String> {
        Self::compute_logits_f32_raw(rt, x_bf16, w_bf16, out_f32, n, v_unpad, h, cap)
    }

    #[allow(clippy::too_many_arguments)]
    fn compute_logits_f32_raw(
        rt: &Runtime,
        x_bf16: *const c_void,
        w_bf16: *const c_void,
        out_f32: *mut f32,
        n: usize,
        v_unpad: usize,
        h: usize,
        cap: f32,
    ) -> Result<(), String> {
        if n <= SMALL_T_THRESHOLD {
            inkling2::lm_head_f32_softcap(&rt.stream, x_bf16, w_bf16, out_f32, n, v_unpad, h, cap)
                .map_err(|e| format!("lm_head_f32_softcap: {e}"))?;
        } else {
            rt.lt
                .gemm_bf16_f32(&rt.stream, x_bf16, w_bf16, out_f32, n, v_unpad, h)
                .map_err(|e| format!("lm_head gemm_bf16_f32: {e}"))?;
            inkling2::softcap_f32(&rt.stream, out_f32, n * v_unpad, cap)
                .map_err(|e| format!("softcap_f32: {e}"))?;
        }
        Ok(())
    }

    fn device_pass(
        &mut self,
        rt: &Runtime,
        t: usize,
        nrows: usize,
        img_positions: &[usize],
    ) -> Result<bool, String> {
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let core_start = self.cfg.loop_config.core_start;
        let core_end = self.cfg.loop_config.core_end;
        let l_core = core_end.saturating_sub(core_start);
        let num_passes = self.cfg.loop_config.num_passes;
        let s = &rt.stream;

        let emb = rt.store.device_ptr(self.w.embed)?;
        let emb_norm = rt.store.device_ptr(self.w.embed_norm)?;
        ops::gather_rows(
            s,
            emb as *const c_void,
            self.ws.token_ids.as_ptr() as *const c_void,
            self.ws.partial.as_ptr(),
            t,
            h,
        )
        .map_err(|e| format!("embed: {e}"))?;
        ops::rmsnorm(
            s,
            self.ws.partial.as_ptr() as *const c_void,
            emb_norm as *const c_void,
            self.ws.partial.as_ptr(),
            t,
            h,
            eps,
            false,
        )
        .map_err(|e| format!("embed_norm: {e}"))?;
        if !img_positions.is_empty() {
            let vision_out = self
                .vision_out
                .as_ref()
                .ok_or("vision_out missing when images were provided")?;
            crate::vision::splice_image_embeddings_device(
                s,
                vision_out,
                img_positions,
                &mut self.ws.partial,
                h,
            )?;
        }
        rt.cap("embed_out", self.ws.partial.as_ptr(), t * h);

        let mut num_blocks = 0usize;
        let mut pre_loop_saved = false;
        let mut prev_pass: Option<usize> = None;
        let mut has_prev_pass_b = false;

        for &(visit_idx, phys, pass_idx) in &self.visits {
            if !pre_loop_saved && phys == core_start && pass_idx == 0 {
                copy_device_to_device(
                    s,
                    self.ws.pre_loop_partial.as_ptr(),
                    self.ws.partial.as_ptr() as *const c_void,
                    t * h * 2,
                )?;
                for b in 0..self.num_pre_loop_blocks {
                    copy_device_to_device(
                        s,
                        self.ws.pre_loop_blocks[b].as_ptr(),
                        self.ws.blocks[b].as_ptr() as *const c_void,
                        t * h * 2,
                    )?;
                }
                pre_loop_saved = true;
            }

            if phys >= core_start && phys < core_end && pass_idx >= 1 && prev_pass != Some(pass_idx)
            {
                if !pre_loop_saved {
                    copy_device_to_device(
                        s,
                        self.ws.pre_loop_partial.as_ptr(),
                        self.ws.partial.as_ptr() as *const c_void,
                        t * h * 2,
                    )?;
                    pre_loop_saved = true;
                }
                if l_core > 0 {
                    let prev_idx = self.num_pre_loop_blocks + 1;
                    if num_blocks > prev_idx {
                        copy_device_to_device(
                            s,
                            self.ws.prev_pass_b.as_ptr(),
                            self.ws.blocks[prev_idx].as_ptr() as *const c_void,
                            t * h * 2,
                        )?;
                        has_prev_pass_b = true;
                    } else {
                        has_prev_pass_b = false;
                    }
                    copy_device_to_device(
                        s,
                        self.ws.prev_pass_partial.as_ptr(),
                        self.ws.partial.as_ptr() as *const c_void,
                        t * h * 2,
                    )?;
                }
                copy_device_to_device(
                    s,
                    self.ws.partial.as_ptr(),
                    self.ws.pre_loop_partial.as_ptr() as *const c_void,
                    t * h * 2,
                )?;
                for b in 0..self.num_pre_loop_blocks {
                    copy_device_to_device(
                        s,
                        self.ws.blocks[b].as_ptr(),
                        self.ws.pre_loop_blocks[b].as_ptr() as *const c_void,
                        t * h * 2,
                    )?;
                }
                num_blocks = self.num_pre_loop_blocks;
                prev_pass = Some(pass_idx);
            } else if phys >= core_end {
                prev_pass = None;
            } else if phys >= core_start && pass_idx == 0 {
                prev_pass = Some(0);
            }

            let loop_layer_idx = if pass_idx >= 1 && phys >= core_start && phys < core_end {
                Some(phys - core_start)
            } else {
                None
            };

            if let Some(ds) = &self.dspark {
                if let Some(tap_idx) = ds.tap_index(visit_idx) {
                    ds.capture_tap(s, self.ws.partial.as_ptr() as *const c_void, t, tap_idx)?;
                }
            }

            self.run_visit(
                rt,
                visit_idx,
                phys,
                loop_layer_idx,
                has_prev_pass_b,
                &mut num_blocks,
                t,
            )?;

            if visit_idx + 1 >= self.max_visits {
                return Ok(true);
            }
        }

        let out_q = rt.store.device_ptr(self.w.output_query)? as *const f32;
        let out_norm = rt.store.device_ptr(self.w.norm)?;
        let block_ptrs: Vec<*const c_void> = self.ws.blocks[..num_blocks]
            .iter()
            .map(|b| b.as_ptr() as *const c_void)
            .collect();
        inkling2::attn_res(
            s,
            &block_ptrs,
            self.ws.partial.as_ptr() as *const c_void,
            out_q,
            out_norm as *const c_void,
            self.ws.final_norm.as_ptr(),
            t,
            h,
            1,
            false,
            eps,
        )
        .map_err(|e| format!("final attn_res: {e}"))?;
        rt.cap("final_norm", self.ws.final_norm.as_ptr(), t * h);

        if let Some(ds) = &self.dspark {
            if let Some(tap_idx) = ds.tap_index(self.visits.len()) {
                ds.capture_tap(s, self.ws.final_norm.as_ptr() as *const c_void, t, tap_idx)?;
            }
        }

        ops::gather_rows(
            s,
            self.ws.final_norm.as_ptr() as *const c_void,
            self.ws.row_idx.as_ptr() as *const c_void,
            self.ws.logits_in.as_ptr(),
            nrows,
            h,
        )
        .map_err(|e| format!("logits gather: {e}"))?;

        let head = rt.store.device_ptr(self.w.unembed)?;
        let v_unpad = self.cfg.unpadded_vocab_size();
        self.compute_logits_f32(
            rt,
            self.ws.logits_in.as_ptr() as *const c_void,
            head as *const c_void,
            self.ws.logits_f32.as_ptr() as *mut f32,
            nrows,
            v_unpad,
            h,
            self.cfg.final_logit_softcapping,
        )?;
        let _ = num_passes;
        Ok(false)
    }

    fn run_msg_gate(
        &self,
        rt: &Runtime,
        h_f32: *const f32,
        m_f32: *const f32,
        ctrl: &ControllerWeights,
        norm_w: *const c_void,
        out_bf16: *mut c_void,
        t: usize,
    ) -> Result<(), String> {
        let h = self.cfg.hidden_size;
        let gate_rank = self.cfg.loop_config.gate_rank;
        let eps = self.cfg.rms_norm_eps;
        let s = &rt.stream;

        let down_w = rt.store.device_ptr(ctrl.down_weight)?;
        let forget_w = rt.store.device_ptr(ctrl.forget_weight)?;
        let gain_w = rt.store.device_ptr(ctrl.gain_weight)?;

        inkling2::msg_gate_prep(s, h_f32, m_f32, self.ws.msg_cat_bf16.as_ptr(), t, h, eps)
            .map_err(|e| format!("msg_gate_prep: {e}"))?;
        rt.lt
            .gemm_bf16_raw(
                s,
                self.ws.msg_cat_bf16.as_ptr() as *const c_void,
                down_w as *const c_void,
                self.ws.msg_low_bf16.as_ptr(),
                t,
                gate_rank,
                2 * h,
            )
            .map_err(|e| format!("msg_gate down: {e}"))?;
        inkling2::msg_gate_up_apply(
            s,
            h_f32,
            m_f32,
            self.ws.msg_low_bf16.as_ptr() as *const c_void,
            forget_w as *const c_void,
            gain_w as *const c_void,
            norm_w,
            out_bf16,
            self.ws.msg_tmp_f32.as_ptr() as *mut f32,
            t,
            h,
            gate_rank,
            eps,
        )
        .map_err(|e| format!("msg_gate_up_apply: {e}"))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_visit(
        &self,
        rt: &Runtime,
        v: usize,
        phys: usize,
        loop_layer_idx: Option<usize>,
        has_prev_pass_b: bool,
        num_blocks: &mut usize,
        t: usize,
    ) -> Result<(), String> {
        let lw = &self.w.layers[phys];
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let s = &rt.stream;
        let seq_ids = self.ws.slots.as_ptr() as *const i32;
        let positions = self.ws.positions.as_ptr() as *const i32;

        if let Some(l_idx) = loop_layer_idx {
            let q_mlp_q = rt.store.device_ptr(
                self.w
                    .cross_pass_queries
                    .ok_or("missing cross_pass_queries")?,
            )? as *const f32;
            let kv_q = rt.store.device_ptr(
                self.w
                    .cross_pass_kv_queries
                    .ok_or("missing cross_pass_kv_queries")?,
            )? as *const f32;
            let b_prev = if has_prev_pass_b {
                self.ws.prev_pass_b.as_ptr() as *const c_void
            } else {
                std::ptr::null()
            };
            inkling2::cross_pass_msgs_layer(
                s,
                b_prev,
                self.ws.prev_pass_partial.as_ptr() as *const c_void,
                q_mlp_q,
                kv_q,
                self.ws.layer_msgs.as_ptr() as *mut f32,
                t,
                h,
                l_idx,
                false,
                eps,
            )
            .map_err(|e| format!("v{v} cross_pass_msgs_layer: {e}"))?;
        }

        let x_q_ptr = self.ws.x_qkv.as_ptr();
        let x_k_ptr = unsafe { (self.ws.x_qkv.as_ptr() as *mut u8).add(t * h * 2) as *mut c_void };
        let x_v_ptr =
            unsafe { (self.ws.x_qkv.as_ptr() as *mut u8).add(2 * t * h * 2) as *mut c_void };

        let msg_ptr = |m: usize| -> *const f32 {
            debug_assert!(loop_layer_idx.is_some());
            let off_elems = m * t * h;
            unsafe { (self.ws.layer_msgs.as_ptr() as *const f32).add(off_elems) }
        };

        let block_ptrs: Vec<*const c_void> = self.ws.blocks[..*num_blocks]
            .iter()
            .map(|b| b.as_ptr() as *const c_void)
            .collect();

        // ---- 1. Attention input (x_q, x_k, x_v) -------------------------
        let (x_k_in, x_v_in): (*const c_void, *const c_void) = match &lw.sconv_and_norm {
            LayerSconvAndNorm::Local { attn_norm, .. } => {
                let norm_w = rt.store.device_ptr(*attn_norm)? as *const c_void;
                if phys == 0 {
                    ops::rmsnorm(
                        s,
                        self.ws.partial.as_ptr() as *const c_void,
                        norm_w,
                        x_q_ptr,
                        t,
                        h,
                        eps,
                        false,
                    )
                    .map_err(|e| format!("v{v} attn_norm: {e}"))?;
                    (x_q_ptr as *const c_void, x_q_ptr as *const c_void)
                } else {
                    let aq = rt
                        .store
                        .device_ptr(self.w.attn_queries[phys].ok_or("missing attn_query")?)?
                        as *const f32;
                    if loop_layer_idx.is_some() {
                        let ctrl = lw.controllers.as_ref().ok_or("missing controllers")?;
                        inkling2::attn_res(
                            s,
                            &block_ptrs,
                            self.ws.partial.as_ptr() as *const c_void,
                            aq,
                            std::ptr::null(),
                            self.ws.u_qkv_f32.as_ptr(),
                            t,
                            h,
                            1,
                            false,
                            eps,
                        )
                        .map_err(|e| format!("v{v} attn_res: {e}"))?;
                        let u_ptr = self.ws.u_qkv_f32.as_ptr() as *const f32;
                        self.run_msg_gate(rt, u_ptr, msg_ptr(0), &ctrl.attn, norm_w, x_q_ptr, t)?;
                        self.run_msg_gate(rt, u_ptr, msg_ptr(1), &ctrl.k, norm_w, x_k_ptr, t)?;
                        self.run_msg_gate(rt, u_ptr, msg_ptr(2), &ctrl.v, norm_w, x_v_ptr, t)?;
                        (x_k_ptr as *const c_void, x_v_ptr as *const c_void)
                    } else {
                        inkling2::attn_res(
                            s,
                            &block_ptrs,
                            self.ws.partial.as_ptr() as *const c_void,
                            aq,
                            norm_w,
                            x_q_ptr,
                            t,
                            h,
                            1,
                            false,
                            eps,
                        )
                        .map_err(|e| format!("v{v} attn_res: {e}"))?;
                        (x_q_ptr as *const c_void, x_q_ptr as *const c_void)
                    }
                }
            }
            LayerSconvAndNorm::Global {
                q_input_norm,
                k_input_norm,
                v_input_norm,
                qkv_input_norm,
                ..
            } => {
                let qn = rt.store.device_ptr(*q_input_norm)? as *const c_void;
                let kn = rt.store.device_ptr(*k_input_norm)? as *const c_void;
                let vn = rt.store.device_ptr(*v_input_norm)? as *const c_void;
                if phys == 0 {
                    let p_in = self.ws.partial.as_ptr() as *const c_void;
                    ops::rmsnorm(s, p_in, qn, x_q_ptr, t, h, eps, false)
                        .map_err(|e| format!("v{v} q_norm: {e}"))?;
                    ops::rmsnorm(s, p_in, kn, x_k_ptr, t, h, eps, false)
                        .map_err(|e| format!("v{v} k_norm: {e}"))?;
                    ops::rmsnorm(s, p_in, vn, x_v_ptr, t, h, eps, false)
                        .map_err(|e| format!("v{v} v_norm: {e}"))?;
                } else {
                    let aq = rt
                        .store
                        .device_ptr(self.w.attn_queries[phys].ok_or("missing attn_query")?)?
                        as *const f32;
                    if loop_layer_idx.is_some() {
                        let ctrl = lw.controllers.as_ref().ok_or("missing controllers")?;
                        inkling2::attn_res(
                            s,
                            &block_ptrs,
                            self.ws.partial.as_ptr() as *const c_void,
                            aq,
                            std::ptr::null(),
                            self.ws.u_qkv_f32.as_ptr(),
                            t,
                            h,
                            3,
                            false,
                            eps,
                        )
                        .map_err(|e| format!("v{v} global attn_res: {e}"))?;
                        let u_q = self.ws.u_qkv_f32.as_ptr() as *const f32;
                        let u_k = unsafe { u_q.add(t * h) };
                        let u_v = unsafe { u_q.add(2 * t * h) };
                        self.run_msg_gate(rt, u_q, msg_ptr(0), &ctrl.attn, qn, x_q_ptr, t)?;
                        self.run_msg_gate(rt, u_k, msg_ptr(1), &ctrl.k, kn, x_k_ptr, t)?;
                        self.run_msg_gate(rt, u_v, msg_ptr(2), &ctrl.v, vn, x_v_ptr, t)?;
                    } else {
                        let qkv_norm = self.w.qkv_norms_packed[*qkv_input_norm].as_ptr();
                        inkling2::attn_res(
                            s,
                            &block_ptrs,
                            self.ws.partial.as_ptr() as *const c_void,
                            aq,
                            qkv_norm as *const c_void,
                            x_q_ptr,
                            t,
                            h,
                            3,
                            false,
                            eps,
                        )
                        .map_err(|e| format!("v{v} global attn_res: {e}"))?;
                    }
                }
                (x_k_ptr as *const c_void, x_v_ptr as *const c_void)
            }
        };

        rt.cap(&format!("v{v}.attn_in"), x_q_ptr, t * h);

        // ---- 2. Attention projections + K/V short convs -----------------
        let nq = lw.nq;
        let nkv = lw.nkv;
        let hd = lw.hd;
        let d_rel = self.cfg.d_rel;
        let rel_extent = lw.rel_extent;
        let window = lw.window;

        let q_dim = nq * hd;
        let r_dim = nq * d_rel;
        let qrg_dim = 2 * q_dim + r_dim + nq;
        let kv_dim = nkv * hd;

        let x_q_c = x_q_ptr as *const c_void;
        rt.lt
            .gemm_bf16_raw(
                s,
                x_q_c,
                lw.qrg_sink_w.as_ptr() as *const c_void,
                self.ws.qrg_sink.as_ptr(),
                t,
                qrg_dim,
                h,
            )
            .map_err(|e| format!("v{v} qrg_sink: {e}"))?;

        let (q_ptr, r_ptr, gate_ptr, sink_ptr): (
            *mut c_void,
            *mut c_void,
            *mut c_void,
            *mut c_void,
        ) = if t == 1 && q_dim.is_multiple_of(8) && r_dim.is_multiple_of(8) {
            let base = self.ws.qrg_sink.as_ptr() as *mut u8;
            unsafe {
                (
                    base as *mut c_void,
                    base.add(q_dim * 2) as *mut c_void,
                    base.add((q_dim + r_dim) * 2) as *mut c_void,
                    base.add((2 * q_dim + r_dim) * 2) as *mut c_void,
                )
            }
        } else {
            inkling2::split_qrg_sink(
                s,
                self.ws.qrg_sink.as_ptr() as *const c_void,
                self.ws.q.as_ptr(),
                self.ws.r.as_ptr(),
                self.ws.gate_attn.as_ptr(),
                self.ws.sink.as_ptr(),
                t,
                q_dim,
                r_dim,
                nq,
            )
            .map_err(|e| format!("v{v} split_qrg_sink: {e}"))?;
            (
                self.ws.q.as_ptr(),
                self.ws.r.as_ptr(),
                self.ws.gate_attn.as_ptr(),
                self.ws.sink.as_ptr(),
            )
        };

        let (k_raw_ptr, v_raw_ptr): (*mut c_void, *mut c_void) = if x_k_in == x_v_in {
            rt.lt
                .gemm_bf16_raw(
                    s,
                    x_k_in,
                    lw.kv_w.as_ptr() as *const c_void,
                    self.ws.kv_raw.as_ptr(),
                    t,
                    2 * kv_dim,
                    h,
                )
                .map_err(|e| format!("v{v} kv: {e}"))?;
            if t == 1 && kv_dim.is_multiple_of(8) {
                let base = self.ws.kv_raw.as_ptr() as *mut u8;
                (base as *mut c_void, unsafe { base.add(kv_dim * 2) }
                    as *mut c_void)
            } else {
                inkling2::split_kv(
                    s,
                    self.ws.kv_raw.as_ptr() as *const c_void,
                    self.ws.k_raw.as_ptr(),
                    self.ws.v_raw.as_ptr(),
                    t,
                    kv_dim,
                )
                .map_err(|e| format!("v{v} split_kv: {e}"))?;
                (self.ws.k_raw.as_ptr(), self.ws.v_raw.as_ptr())
            }
        } else {
            let wk = lw.kv_w.as_ptr() as *const c_void;
            let wv =
                unsafe { (lw.kv_w.as_ptr() as *const u8).add(kv_dim * h * 2) } as *const c_void;
            rt.lt
                .gemm_bf16_raw(s, x_k_in, wk, self.ws.k_raw.as_ptr(), t, kv_dim, h)
                .map_err(|e| format!("v{v} wk: {e}"))?;
            rt.lt
                .gemm_bf16_raw(s, x_v_in, wv, self.ws.v_raw.as_ptr(), t, kv_dim, h)
                .map_err(|e| format!("v{v} wv: {e}"))?;
            (self.ws.k_raw.as_ptr(), self.ws.v_raw.as_ptr())
        };

        if rt.recording {
            let rec = self
                .verify_sconv
                .as_ref()
                .ok_or("recording forward without verify_sconv")?;
            copy_device_to_device(
                s,
                rec.ptr(rec.k_off[v]),
                k_raw_ptr as *const c_void,
                t * kv_dim * 2,
            )?;
            copy_device_to_device(
                s,
                rec.ptr(rec.v_off[v]),
                v_raw_ptr as *const c_void,
                t * kv_dim * 2,
            )?;
        }
        let visit_kv = self.state.visit_kv[v];
        match (&lw.sconv_and_norm, visit_kv) {
            (
                LayerSconvAndNorm::Local {
                    k_sconv, v_sconv, ..
                },
                VisitKv::Swa(s_idx),
            ) => {
                let kw = rt.store.device_ptr(*k_sconv)?;
                let vw = rt.store.device_ptr(*v_sconv)?;
                inkling2::sconv_static(
                    s,
                    k_raw_ptr as *const c_void,
                    kw as *const c_void,
                    std::ptr::null(),
                    self.ws.k.as_ptr(),
                    self.state.swa_k_sconv.at(s_idx, 0) as *mut f32,
                    seq_ids,
                    positions,
                    t,
                    kv_dim,
                    inkling2::sconv_out::BF16,
                )
                .map_err(|e| format!("v{v} k_sconv: {e}"))?;
                inkling2::sconv_static(
                    s,
                    v_raw_ptr as *const c_void,
                    vw as *const c_void,
                    std::ptr::null(),
                    self.ws.v.as_ptr(),
                    self.state.swa_v_sconv.at(s_idx, 0) as *mut f32,
                    seq_ids,
                    positions,
                    t,
                    kv_dim,
                    inkling2::sconv_out::BF16,
                )
                .map_err(|e| format!("v{v} v_sconv: {e}"))?;
            }
            (
                LayerSconvAndNorm::Global {
                    k_sconv_static_w,
                    k_sconv_weight_proj,
                    v_sconv_static_w,
                    v_sconv_weight_proj,
                    ..
                },
                VisitKv::Global(g_idx),
            ) => {
                let k_sw = rt.store.device_ptr(*k_sconv_static_w)?;
                let k_wp = rt.store.device_ptr(*k_sconv_weight_proj)?;
                let v_sw = rt.store.device_ptr(*v_sconv_static_w)?;
                let v_wp = rt.store.device_ptr(*v_sconv_weight_proj)?;

                rt.lt
                    .gemm_bf16_raw(
                        s,
                        x_k_in,
                        k_wp as *const c_void,
                        self.ws.dyn_w.as_ptr(),
                        t,
                        nkv * 4,
                        h,
                    )
                    .map_err(|e| format!("v{v} k_sconv weight_proj: {e}"))?;
                inkling2::sconv_dynamic(
                    s,
                    k_raw_ptr as *const c_void,
                    k_sw as *const c_void,
                    self.ws.dyn_w.as_ptr() as *const c_void,
                    std::ptr::null(),
                    self.ws.k.as_ptr(),
                    self.state.global_k_sconv.at(g_idx, 0) as *mut f32,
                    seq_ids,
                    positions,
                    t,
                    kv_dim,
                    nkv,
                    inkling2::sconv_out::BF16,
                )
                .map_err(|e| format!("v{v} k_sconv_dyn: {e}"))?;

                rt.lt
                    .gemm_bf16_raw(
                        s,
                        x_v_in,
                        v_wp as *const c_void,
                        self.ws.dyn_w.as_ptr(),
                        t,
                        nkv * 4,
                        h,
                    )
                    .map_err(|e| format!("v{v} v_sconv weight_proj: {e}"))?;
                inkling2::sconv_dynamic(
                    s,
                    v_raw_ptr as *const c_void,
                    v_sw as *const c_void,
                    self.ws.dyn_w.as_ptr() as *const c_void,
                    std::ptr::null(),
                    self.ws.v.as_ptr(),
                    self.state.global_v_sconv.at(g_idx, 0) as *mut f32,
                    seq_ids,
                    positions,
                    t,
                    kv_dim,
                    nkv,
                    inkling2::sconv_out::BF16,
                )
                .map_err(|e| format!("v{v} v_sconv_dyn: {e}"))?;
            }
            _ => return Err("mismatched layer/visit KV kind".into()),
        }

        // ---- 3. qkvr_prep + Attention -----------------------------------
        let q_scale = rt.store.device_ptr(lw.q_l2_clip_scale)?;
        let rel_scale = rt.store.device_ptr(lw.rel_l2_clip_scale)?;

        // The cache the visit reads, with its format and slot stride in bytes: the global
        // cache is bf16 or fp8 (`--kv-cache-dtype`, #62); the SWA rings are always bf16.
        let (kv_k_buf, kv_v_buf, ring_cap, kv_dtype, kv_slot_bytes) = match visit_kv {
            VisitKv::Global(g_idx) => (
                self.state.global_kv.kv_k_layer(g_idx),
                self.state.global_kv.kv_v_layer(g_idx),
                0usize,
                self.state.kv_dtype,
                self.state.global_kv.kv_slot_bytes() as i64,
            ),
            VisitKv::Swa(s_idx) => (
                self.state.swa_k.at(s_idx, 0),
                self.state.swa_v.at(s_idx, 0),
                self.state.ring_cap,
                KvDtype::Bf16,
                0i64,
            ),
        };

        let (prep_kv_k, prep_kv_v, prep_ring_cap, prep_dtype, prep_slot_bytes) =
            if lw.is_global || t <= SMALL_T_THRESHOLD {
                (kv_k_buf, kv_v_buf, ring_cap, kv_dtype, kv_slot_bytes)
            } else {
                // SWA prefill: K/V stay in the scratch workspace (committed to the ring after)
                (std::ptr::null_mut(), std::ptr::null_mut(), 0usize, KvDtype::Bf16, 0i64)
            };

        inkling2::qkvr_prep(
            s,
            q_ptr,
            self.ws.k.as_ptr(),
            self.ws.v.as_ptr(),
            r_ptr,
            q_scale as *const c_void,
            rel_scale as *const c_void,
            prep_kv_k,
            prep_kv_v,
            seq_ids,
            positions,
            t,
            nq,
            nkv,
            hd,
            d_rel,
            prep_ring_cap,
            prep_dtype,
            prep_slot_bytes,
            self.cfg.qk_l2_clip_threshold as f32,
            self.cfg.rel_l2_clip_threshold as f32,
            lw.is_global,
            self.cfg.log_scaling_n_floor as f32,
            self.cfg.log_scaling_alpha as f32,
            eps,
        )
        .map_err(|e| format!("v{v} qkvr_prep: {e}"))?;

        if t <= SMALL_T_THRESHOLD {
            let rel_proj = rt.store.device_ptr(lw.rel_logits_proj)?;
            inkling2::rel_logits_pos(
                s,
                r_ptr as *const c_void,
                rel_proj as *const c_void,
                positions,
                self.ws.rel_logits_f32.as_ptr() as *mut f32,
                t,
                nq,
                d_rel,
                rel_extent,
            )
            .map_err(|e| format!("v{v} rel_logits_pos: {e}"))?;
            inkling2::attn_decode(
                s,
                q_ptr as *const c_void,
                kv_k_buf as *const c_void,
                kv_v_buf as *const c_void,
                self.ws.rel_logits_f32.as_ptr() as *const c_void,
                sink_ptr as *const c_void,
                gate_ptr as *const c_void,
                self.ws.attn_out.as_ptr(),
                seq_ids,
                positions,
                self.ws.attn_dec_ws.as_ptr(),
                self.ws.attn_dec_ws.bytes(),
                t,
                nq,
                nkv,
                hd,
                rel_extent,
                window,
                ring_cap,
                kv_dtype,
                kv_slot_bytes,
                true,
                ATTN_DEC_MAX_SPLITS,
            )
            .map_err(|e| format!("v{v} attn_decode: {e}"))?;
        } else {
            let (ws_k, ws_v) = if lw.is_global {
                (std::ptr::null(), std::ptr::null())
            } else {
                (
                    self.ws.k.as_ptr() as *const c_void,
                    self.ws.v.as_ptr() as *const c_void,
                )
            };
            inkling2::attn_prefill(
                s,
                q_ptr as *const c_void,
                r_ptr as *const c_void,
                lw.rel_proj_t.as_ptr() as *const c_void,
                sink_ptr as *const c_void,
                gate_ptr as *const c_void,
                kv_k_buf as *const c_void,
                kv_v_buf as *const c_void,
                ws_k,
                ws_v,
                self.ws.attn_out.as_ptr(),
                seq_ids,
                positions,
                t,
                nq,
                nkv,
                hd,
                d_rel,
                rel_extent,
                window,
                ring_cap,
                kv_dtype,
                kv_slot_bytes,
                true,
            )
            .map_err(|e| format!("v{v} attn_prefill: {e}"))?;
            if !lw.is_global {
                inkling2::swa_ring_commit(
                    s, ws_k, ws_v, kv_k_buf, kv_v_buf, seq_ids, positions, t, nkv, hd, ring_cap,
                    window,
                )
                .map_err(|e| format!("v{v} swa_ring_commit: {e}"))?;
            }
        }

        // ---- 4. o_proj + attn_sconv + block boundary --------------------
        let wo = rt.store.device_ptr(lw.wo_ud)?;
        rt.lt
            .gemm_bf16_raw(
                s,
                self.ws.attn_out.as_ptr() as *const c_void,
                wo as *const c_void,
                self.ws.attn_proj.as_ptr(),
                t,
                h,
                nq * hd,
            )
            .map_err(|e| format!("v{v} wo: {e}"))?;
        rt.cap(&format!("v{v}.attn_out"), self.ws.attn_proj.as_ptr(), t * h);

        let attn_sconv_w = rt.store.device_ptr(lw.attn_sconv)?;
        let attn_sconv_state = self.state.attn_sconv.at(v, 0) as *mut f32;
        if rt.recording {
            let rec = self
                .verify_sconv
                .as_ref()
                .ok_or("recording forward without verify_sconv")?;
            copy_device_to_device(
                s,
                rec.ptr(rec.attn_off[v]),
                self.ws.attn_proj.as_ptr() as *const c_void,
                t * h * 2,
            )?;
        }
        if lw.is_boundary {
            inkling2::sconv_static(
                s,
                self.ws.attn_proj.as_ptr() as *const c_void,
                attn_sconv_w as *const c_void,
                std::ptr::null(),
                self.ws.residual_f32.as_ptr(),
                attn_sconv_state,
                seq_ids,
                positions,
                t,
                h,
                inkling2::sconv_out::F32,
            )
            .map_err(|e| format!("v{v} attn_sconv: {e}"))?;
            rt.cap_f32(
                &format!("v{v}.post_attn_sconv"),
                self.ws.residual_f32.as_ptr(),
                t * h,
            );

            copy_device_to_device(
                s,
                self.ws.blocks[*num_blocks].as_ptr(),
                self.ws.partial.as_ptr() as *const c_void,
                t * h * 2,
            )?;
            *num_blocks += 1;
        } else if rt.capture {
            inkling2::sconv_static(
                s,
                self.ws.attn_proj.as_ptr() as *const c_void,
                attn_sconv_w as *const c_void,
                std::ptr::null(),
                self.ws.residual_f32.as_ptr(),
                attn_sconv_state,
                seq_ids,
                positions,
                t,
                h,
                inkling2::sconv_out::F32,
            )
            .map_err(|e| format!("v{v} attn_sconv: {e}"))?;
            rt.cap_f32(
                &format!("v{v}.post_attn_sconv"),
                self.ws.residual_f32.as_ptr(),
                t * h,
            );
            inkling2::add_bf16_to_f32(
                s,
                self.ws.partial.as_ptr() as *const c_void,
                self.ws.residual_f32.as_ptr() as *mut f32,
                t * h,
            )
            .map_err(|e| format!("v{v} add_bf16_to_f32: {e}"))?;
        } else {
            inkling2::sconv_static(
                s,
                self.ws.attn_proj.as_ptr() as *const c_void,
                attn_sconv_w as *const c_void,
                self.ws.partial.as_ptr() as *const c_void,
                self.ws.residual_f32.as_ptr(),
                attn_sconv_state,
                seq_ids,
                positions,
                t,
                h,
                inkling2::sconv_out::F32_ADD_RESIDUAL_BF16,
            )
            .map_err(|e| format!("v{v} attn_sconv: {e}"))?;
        }

        // ---- 5. MLP input -----------------------------------------------
        let mlp_q = rt.store.device_ptr(self.w.mlp_queries[phys])? as *const f32;
        let mlp_norm_w = rt.store.device_ptr(lw.mlp_norm)? as *const c_void;
        let post_attn_blocks: Vec<*const c_void> = self.ws.blocks[..*num_blocks]
            .iter()
            .map(|b| b.as_ptr() as *const c_void)
            .collect();

        if loop_layer_idx.is_some() {
            let ctrl = lw.controllers.as_ref().ok_or("missing controllers")?;
            inkling2::attn_res(
                s,
                &post_attn_blocks,
                self.ws.residual_f32.as_ptr() as *const c_void,
                mlp_q,
                std::ptr::null(),
                self.ws.u_mlp_f32.as_ptr(),
                t,
                h,
                1,
                true,
                eps,
            )
            .map_err(|e| format!("v{v} mlp attn_res: {e}"))?;
            self.run_msg_gate(
                rt,
                self.ws.u_mlp_f32.as_ptr() as *const f32,
                msg_ptr(3),
                &ctrl.mlp,
                mlp_norm_w,
                self.ws.x_mlp.as_ptr(),
                t,
            )?;
        } else {
            inkling2::attn_res(
                s,
                &post_attn_blocks,
                self.ws.residual_f32.as_ptr() as *const c_void,
                mlp_q,
                mlp_norm_w,
                self.ws.x_mlp.as_ptr(),
                t,
                h,
                1,
                true,
                eps,
            )
            .map_err(|e| format!("v{v} mlp attn_res: {e}"))?;
        }
        rt.cap(&format!("v{v}.mlp_in"), self.ws.x_mlp.as_ptr(), t * h);

        // ---- 6. MoE router + experts ------------------------------------
        let e = self.cfg.n_routed_experts;
        let top_k = self.cfg.num_experts_per_tok;
        let i_dim = self.cfg.intermediate_size;
        let gate_cap = self.cfg.mlp_gate_softcap;
        let up_cap = self.cfg.mlp_up_softcap;

        let gw = rt.store.device_ptr(lw.gate_weight)?;
        let gb = match lw.gate_bias {
            Some(id) => rt.store.device_ptr(id)? as *const f32,
            None => std::ptr::null(),
        };
        self.gemm_bf16_f32(
            rt,
            self.ws.x_mlp.as_ptr() as *const c_void,
            gw as *const c_void,
            self.ws.router_logits_f32.as_ptr() as *mut f32,
            t,
            e,
            h,
        )
        .map_err(|e| format!("v{v} router gemm: {e}"))?;

        if let Some(dir) = &self.inject_router_dir {
            let ipath = format!("{dir}/v{v}.router_indices.i32");
            let wpath = format!("{dir}/v{v}.router_weights.f32");
            let idx = std::fs::read(&ipath).map_err(|er| format!("{ipath}: {er}"))?;
            let wts = std::fs::read(&wpath).map_err(|er| format!("{wpath}: {er}"))?;
            if idx.len() != t * top_k * 4 || wts.len() != t * top_k * 4 {
                return Err(format!(
                    "router injection v{v}: idx {} bytes (want {}), w {} bytes (want {})",
                    idx.len(),
                    t * top_k * 4,
                    wts.len(),
                    t * top_k * 4
                ));
            }
            self.ws
                .router_idx
                .copy_from_host(&idx)
                .map_err(|er| format!("router_idx inject: {er}"))?;
            self.ws
                .router_w_f32
                .copy_from_host(&wts)
                .map_err(|er| format!("router_w inject: {er}"))?;
        } else {
            inkling2::router_topk(
                s,
                self.ws.router_logits_f32.as_ptr() as *const f32,
                gb,
                self.ws.router_w_f32.as_ptr() as *mut f32,
                self.ws.router_idx.as_ptr() as *mut i32,
                t,
                e,
                top_k,
                self.cfg.route_scale,
            )
            .map_err(|e| format!("v{v} router_topk: {e}"))?;
        }
        rt.cap_f32(
            &format!("v{v}.router_logits"),
            self.ws.router_logits_f32.as_ptr(),
            t * e,
        );
        rt.cap_i32(
            &format!("v{v}.router_indices"),
            self.ws.router_idx.as_ptr(),
            t * top_k,
        );
        rt.cap_f32(
            &format!("v{v}.router_weights"),
            self.ws.router_w_f32.as_ptr(),
            t * top_k,
        );

        let need_w13_sliced = !rt.store.is_resident(lw.w13.data) && rt.store.is_sliced(lw.w13.data);
        let need_w2_sliced = !rt.store.is_resident(lw.w2.data) && rt.store.is_sliced(lw.w2.data);
        if need_w13_sliced || need_w2_sliced {
            let mut idx = vec![0i32; t * top_k];
            self.ws
                .router_idx
                .copy_to_host(&mut idx)
                .map_err(|er| format!("router_idx d2h: {er}"))?;
            let mut used = vec![false; e];
            for &x in &idx {
                if x >= 0 && (x as usize) < e {
                    used[x as usize] = true;
                }
            }
            let which: Vec<usize> = (0..e).filter(|&x| used[x]).collect();
            if need_w13_sliced {
                rt.store.ensure_slices(lw.w13.data, &which)?;
            }
            if need_w2_sliced {
                rt.store.ensure_slices(lw.w2.data, &which)?;
            }
        }
        if !rt.store.is_resident(lw.w13.data) && !rt.store.is_sliced(lw.w13.data) {
            rt.store.ensure_weight_matrix(lw.w13)?;
        }
        if !rt.store.is_resident(lw.w2.data) && !rt.store.is_sliced(lw.w2.data) {
            rt.store.ensure_weight_matrix(lw.w2)?;
        }

        let w13_q = rt.store.base_ptr(lw.w13.data)? as *const c_void;
        let w2_q = rt.store.base_ptr(lw.w2.data)? as *const c_void;

        match (lw.w13.format, lw.w2.format) {
            (
                QuantFormat::Nvfp4 {
                    scale: s13,
                    amax: a13,
                    denom: d13,
                },
                QuantFormat::Nvfp4 {
                    scale: s2,
                    amax: a2,
                    denom: d2,
                },
            ) => {
                let w13_s = rt.store.device_ptr(s13)? as *const c_void;
                let w13_a = rt.store.device_ptr(a13)? as *const f32;
                let w13_d = rt.store.device_ptr(d13)? as *const f32;
                let w2_s = rt.store.device_ptr(s2)? as *const c_void;
                let w2_a = rt.store.device_ptr(a2)? as *const f32;
                let w2_d = rt.store.device_ptr(d2)? as *const f32;

                if t <= moed_max_t() {
                    unsafe {
                        inkling2_mma::quant_nvfp4(
                            s,
                            self.ws.x_mlp.as_ptr() as *const c_void,
                            self.ws.x_q.as_ptr(),
                            self.ws.x_s.as_ptr(),
                            self.ws.x_amax.as_ptr() as *mut f32,
                            t,
                            h,
                        )
                        .map_err(|er| format!("v{v} quant_nvfp4: {er}"))?;
                        inkling2_mma::moed_w13_nvfp4(
                            s,
                            self.ws.x_q.as_ptr() as *const c_void,
                            self.ws.x_s.as_ptr() as *const c_void,
                            self.ws.x_amax.as_ptr() as *const f32,
                            w13_q,
                            w13_s,
                            w13_a,
                            w13_d,
                            self.ws.router_idx.as_ptr() as *const i32,
                            self.ws.mid_bf16.as_ptr(),
                            t,
                            e,
                            top_k,
                            h,
                            i_dim,
                            gate_cap,
                            up_cap,
                        )
                        .map_err(|er| format!("v{v} moed_w13_nvfp4: {er}"))?;
                        inkling2_mma::quant_nvfp4(
                            s,
                            self.ws.mid_bf16.as_ptr() as *const c_void,
                            self.ws.mid_q.as_ptr(),
                            self.ws.mid_s.as_ptr(),
                            self.ws.mid_amax.as_ptr() as *mut f32,
                            t * top_k,
                            i_dim,
                        )
                        .map_err(|er| format!("v{v} quant_nvfp4 mid: {er}"))?;
                        inkling2_mma::moed_w2_nvfp4(
                            s,
                            self.ws.mid_q.as_ptr() as *const c_void,
                            self.ws.mid_s.as_ptr() as *const c_void,
                            self.ws.mid_amax.as_ptr() as *const f32,
                            w2_q,
                            w2_s,
                            w2_a,
                            w2_d,
                            self.ws.router_idx.as_ptr() as *const i32,
                            self.ws.router_w_f32.as_ptr() as *const f32,
                            self.ws.moe_out.as_ptr(),
                            t,
                            e,
                            top_k,
                            h,
                            i_dim,
                        )
                        .map_err(|er| format!("v{v} moed_w2_nvfp4: {er}"))?;
                    }
                } else {
                    let bm = inkling2_mma::moe_tile_bm(t);
                    let max_tiles = inkling2_mma::moe_max_tiles(t, e, top_k, bm);
                    unsafe {
                        inkling2_mma::moe_sort(
                            s,
                            self.ws.router_idx.as_ptr() as *const i32,
                            self.ws.dst2src.as_ptr() as *mut i32,
                            self.ws.src2dst.as_ptr() as *mut i32,
                            self.ws.pair_token.as_ptr() as *mut i32,
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            self.ws.tile_expert.as_ptr() as *mut i32,
                            self.ws.tile_start.as_ptr() as *mut i32,
                            self.ws.tile_count.as_ptr() as *mut i32,
                            t,
                            e,
                            top_k,
                            bm,
                        )
                        .map_err(|er| format!("v{v} moe_sort: {er}"))?;
                        inkling2_mma::quant_nvfp4(
                            s,
                            self.ws.x_mlp.as_ptr() as *const c_void,
                            self.ws.x_q.as_ptr(),
                            self.ws.x_s.as_ptr(),
                            self.ws.x_amax.as_ptr() as *mut f32,
                            t,
                            h,
                        )
                        .map_err(|er| format!("v{v} quant_nvfp4: {er}"))?;
                        inkling2_mma::moe_gemm_nvfp4(
                            s,
                            self.ws.x_q.as_ptr() as *const c_void,
                            self.ws.x_s.as_ptr() as *const c_void,
                            self.ws.x_amax.as_ptr() as *const f32,
                            w13_q,
                            w13_s,
                            w13_a,
                            w13_d,
                            self.ws.tile_expert.as_ptr() as *const i32,
                            self.ws.tile_start.as_ptr() as *const i32,
                            self.ws.tile_count.as_ptr() as *const i32,
                            self.ws.pair_token.as_ptr() as *const i32,
                            self.ws.w13_out.as_ptr(),
                            2 * i_dim,
                            h,
                            max_tiles,
                            bm,
                        )
                        .map_err(|er| format!("v{v} moe_gemm_nvfp4 w13: {er}"))?;
                        inkling2_mma::swiglu_quant_nvfp4(
                            s,
                            self.ws.w13_out.as_ptr() as *const c_void,
                            self.ws.mid_q.as_ptr(),
                            self.ws.mid_s.as_ptr(),
                            self.ws.mid_amax.as_ptr() as *mut f32,
                            t * top_k,
                            i_dim,
                            gate_cap,
                            up_cap,
                            false,
                        )
                        .map_err(|er| format!("v{v} swiglu_quant_nvfp4: {er}"))?;
                        inkling2_mma::moe_gemm_nvfp4(
                            s,
                            self.ws.mid_q.as_ptr() as *const c_void,
                            self.ws.mid_s.as_ptr() as *const c_void,
                            self.ws.mid_amax.as_ptr() as *const f32,
                            w2_q,
                            w2_s,
                            w2_a,
                            w2_d,
                            self.ws.tile_expert.as_ptr() as *const i32,
                            self.ws.tile_start.as_ptr() as *const i32,
                            self.ws.tile_count.as_ptr() as *const i32,
                            std::ptr::null(),
                            self.ws.w2_out.as_ptr(),
                            h,
                            i_dim,
                            max_tiles,
                            bm,
                        )
                        .map_err(|er| format!("v{v} moe_gemm_nvfp4 w2: {er}"))?;
                        inkling2_mma::moe_combine(
                            s,
                            self.ws.w2_out.as_ptr() as *const c_void,
                            self.ws.src2dst.as_ptr() as *const i32,
                            self.ws.router_w_f32.as_ptr() as *const f32,
                            self.ws.moe_out.as_ptr(),
                            t,
                            top_k,
                            h,
                        )
                        .map_err(|er| format!("v{v} moe_combine: {er}"))?;
                    }
                }
            }
            (QuantFormat::Mxfp8 { scale: s13 }, QuantFormat::Mxfp8 { scale: s2 }) => {
                let w13_s = rt.store.device_ptr(s13)? as *const c_void;
                let w2_s = rt.store.device_ptr(s2)? as *const c_void;

                if t <= moed_max_t() {
                    unsafe {
                        inkling2_mma::quant_mxfp8(
                            s,
                            self.ws.x_mlp.as_ptr() as *const c_void,
                            self.ws.x_q.as_ptr(),
                            self.ws.x_s.as_ptr(),
                            t,
                            h,
                        )
                        .map_err(|er| format!("v{v} quant_mxfp8: {er}"))?;
                        inkling2_mma::moed_w13_mxfp8(
                            s,
                            self.ws.x_q.as_ptr() as *const c_void,
                            self.ws.x_s.as_ptr() as *const c_void,
                            w13_q,
                            w13_s,
                            self.ws.router_idx.as_ptr() as *const i32,
                            self.ws.mid_bf16.as_ptr(),
                            t,
                            e,
                            top_k,
                            h,
                            i_dim,
                            gate_cap,
                            up_cap,
                        )
                        .map_err(|er| format!("v{v} moed_w13_mxfp8: {er}"))?;
                        inkling2_mma::quant_mxfp8(
                            s,
                            self.ws.mid_bf16.as_ptr() as *const c_void,
                            self.ws.mid_q.as_ptr(),
                            self.ws.mid_s.as_ptr(),
                            t * top_k,
                            i_dim,
                        )
                        .map_err(|er| format!("v{v} quant_mxfp8 mid: {er}"))?;
                        inkling2_mma::moed_w2_mxfp8(
                            s,
                            self.ws.mid_q.as_ptr() as *const c_void,
                            self.ws.mid_s.as_ptr() as *const c_void,
                            w2_q,
                            w2_s,
                            self.ws.router_idx.as_ptr() as *const i32,
                            self.ws.router_w_f32.as_ptr() as *const f32,
                            self.ws.moe_out.as_ptr(),
                            t,
                            e,
                            top_k,
                            h,
                            i_dim,
                        )
                        .map_err(|er| format!("v{v} moed_w2_mxfp8: {er}"))?;
                    }
                } else {
                    let bm = inkling2_mma::moe_tile_bm(t);
                    let max_tiles = inkling2_mma::moe_max_tiles(t, e, top_k, bm);
                    unsafe {
                        inkling2_mma::moe_sort(
                            s,
                            self.ws.router_idx.as_ptr() as *const i32,
                            self.ws.dst2src.as_ptr() as *mut i32,
                            self.ws.src2dst.as_ptr() as *mut i32,
                            self.ws.pair_token.as_ptr() as *mut i32,
                            std::ptr::null_mut(),
                            std::ptr::null_mut(),
                            self.ws.tile_expert.as_ptr() as *mut i32,
                            self.ws.tile_start.as_ptr() as *mut i32,
                            self.ws.tile_count.as_ptr() as *mut i32,
                            t,
                            e,
                            top_k,
                            bm,
                        )
                        .map_err(|er| format!("v{v} moe_sort: {er}"))?;
                        inkling2_mma::quant_mxfp8(
                            s,
                            self.ws.x_mlp.as_ptr() as *const c_void,
                            self.ws.x_q.as_ptr(),
                            self.ws.x_s.as_ptr(),
                            t,
                            h,
                        )
                        .map_err(|er| format!("v{v} quant_mxfp8: {er}"))?;
                        inkling2_mma::moe_gemm_mxfp8(
                            s,
                            self.ws.x_q.as_ptr() as *const c_void,
                            self.ws.x_s.as_ptr() as *const c_void,
                            w13_q,
                            w13_s,
                            self.ws.tile_expert.as_ptr() as *const i32,
                            self.ws.tile_start.as_ptr() as *const i32,
                            self.ws.tile_count.as_ptr() as *const i32,
                            self.ws.pair_token.as_ptr() as *const i32,
                            self.ws.w13_out.as_ptr(),
                            2 * i_dim,
                            h,
                            max_tiles,
                            bm,
                        )
                        .map_err(|er| format!("v{v} moe_gemm_mxfp8 w13: {er}"))?;
                        inkling2_mma::swiglu_quant_mxfp8(
                            s,
                            self.ws.w13_out.as_ptr() as *const c_void,
                            self.ws.mid_q.as_ptr(),
                            self.ws.mid_s.as_ptr(),
                            t * top_k,
                            i_dim,
                            gate_cap,
                            up_cap,
                            false,
                        )
                        .map_err(|er| format!("v{v} swiglu_quant_mxfp8: {er}"))?;
                        inkling2_mma::moe_gemm_mxfp8(
                            s,
                            self.ws.mid_q.as_ptr() as *const c_void,
                            self.ws.mid_s.as_ptr() as *const c_void,
                            w2_q,
                            w2_s,
                            self.ws.tile_expert.as_ptr() as *const i32,
                            self.ws.tile_start.as_ptr() as *const i32,
                            self.ws.tile_count.as_ptr() as *const i32,
                            std::ptr::null(),
                            self.ws.w2_out.as_ptr(),
                            h,
                            i_dim,
                            max_tiles,
                            bm,
                        )
                        .map_err(|er| format!("v{v} moe_gemm_mxfp8 w2: {er}"))?;
                        inkling2_mma::moe_combine(
                            s,
                            self.ws.w2_out.as_ptr() as *const c_void,
                            self.ws.src2dst.as_ptr() as *const i32,
                            self.ws.router_w_f32.as_ptr() as *const f32,
                            self.ws.moe_out.as_ptr(),
                            t,
                            top_k,
                            h,
                        )
                        .map_err(|er| format!("v{v} moe_combine: {er}"))?;
                    }
                }
            }
            _ => return Err(format!("v{v}: mismatched w13/w2 QuantFormat")),
        }

        rt.cap(&format!("v{v}.moe_out"), self.ws.moe_out.as_ptr(), t * h);

        // ---- 7. mlp_sconv + residual -> partial (BF16) ------------------
        if rt.recording {
            let rec = self
                .verify_sconv
                .as_ref()
                .ok_or("recording forward without verify_sconv")?;
            copy_device_to_device(
                s,
                rec.ptr(rec.mlp_off[v]),
                self.ws.moe_out.as_ptr() as *const c_void,
                t * h * 2,
            )?;
        }
        let mlp_sconv_w = rt.store.device_ptr(lw.mlp_sconv)?;
        inkling2::sconv_static(
            s,
            self.ws.moe_out.as_ptr() as *const c_void,
            mlp_sconv_w as *const c_void,
            self.ws.residual_f32.as_ptr() as *const c_void,
            self.ws.partial.as_ptr(),
            self.state.mlp_sconv.at(v, 0) as *mut f32,
            seq_ids,
            positions,
            t,
            h,
            inkling2::sconv_out::BF16_ADD_RESIDUAL,
        )
        .map_err(|e| format!("v{v} mlp_sconv: {e}"))?;
        rt.cap(&format!("v{v}.layer_out"), self.ws.partial.as_ptr(), t * h);

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{moed_max_t_check, MOED_DEFAULT_MAX_T};
    use crate::Engine;
    use std::path::Path;
    use tenyak_model::ModelArch;

    #[test]
    fn moed_max_t_refuses_only_the_values_that_split_a_verify_batch() {
        assert_eq!(MOED_DEFAULT_MAX_T, crate::ROW_INVARIANT_MAX_T);
        for ok in [0, MOED_DEFAULT_MAX_T, 32] {
            assert!(moed_max_t_check(ok).is_ok(), "{ok}");
        }
        for bad in [1, 8, MOED_DEFAULT_MAX_T - 1] {
            let e = moed_max_t_check(bad).unwrap_err();
            assert!(e.contains(&format!("MOED_MAX_T={bad}")), "{e}");
        }
    }

    #[test]
    fn gpu_tiny_inkling2_decode_wraparound_logscale_prefix_graph() {
        let _gpu_guard = crate::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let model_dir =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/oracle/tiny-inkling2");
        if !model_dir.exists() {
            eprintln!(
                "skipping gpu_tiny_inkling2_decode_wraparound_logscale_prefix_graph: missing {}",
                model_dir.display()
            );
            return;
        }
        let mut engine = Engine::new(&model_dir, 128, 3, 1200, 16).expect("tiny engine");
        assert_eq!(engine.arch(), ModelArch::Inkling2Loop);
        let v = engine.unpadded_vocab_size();
        assert_eq!(v, 320);

        // Build deterministic 1120 tokens in [0..v).
        let ids: Vec<u32> = (0..1120).map(|i| ((i * 73 + 19) % v) as u32).collect();

        // 1. Long prefill (> 1056 tokens) + multi-step decode exercising SWA ring wraparound
        //    (W = 32, ring_cap = 64), log-scaling (floor = 16), and CUDA graph capture/replay.
        let slot_a = engine.new_sequence().expect("slot_a");
        for chunk in ids[..1100].chunks(100) {
            let lg = engine.forward(slot_a, chunk).expect("chunk prefill");
            assert!(lg.iter().all(|x| x.is_finite()), "non-finite chunk logits");
        }
        assert_eq!(engine.seq_len(slot_a), 1100);
        for &tok in &ids[1100..1110] {
            let lg = engine.forward(slot_a, &[tok]).expect("decode step");
            assert_eq!(lg.len(), v);
            assert!(lg.iter().all(|x| x.is_finite()), "non-finite decode logits");
        }
        assert!(
            engine.graph_count() >= 1,
            "expected CUDA graph capture for T=1 decode"
        );
        engine.free_sequence(slot_a);

        // 2. Single-shot vs chunked prefill across ring_cap=64 wraparound (0..80, W=32, log floor=16).
        engine.set_capture(true);
        let slot_b = engine.new_sequence().expect("slot_b");
        let lg_single = engine.forward(slot_b, &ids[..80]).expect("single 80");
        let (cap_single, _) = engine.take_captures();

        let slot_c = engine.new_sequence().expect("slot_c");
        engine.forward(slot_c, &ids[..50]).expect("chunk 50");
        let _ = engine.take_captures();
        let lg_chunk = engine.forward(slot_c, &ids[50..80]).expect("chunk 30");
        let (cap_chunk, _) = engine.take_captures();
        engine.set_capture(false);

        // Verify attention & short-conv across the chunked SWA ring wraparound match single-shot:
        // v0 (SWA ring) and v1 (global + dynamic sconv + log-scale) stay < 1e-3 before cuBLASLt/W4A4
        // chunking noise causes discrete fouroversix_mae flips in deeper visits.
        for (name, c30) in &cap_chunk {
            let check = name == "v0.attn_in"
                || name == "v0.attn_out"
                || name == "v0.post_attn_sconv"
                || name == "v1.attn_out"
                || name == "v1.post_attn_sconv";
            if !check {
                continue;
            }
            let c80 = &cap_single
                .iter()
                .find(|(n, _)| n == name)
                .expect("single cap")
                .1;
            let w = c30.len() / 30;
            let s80 = &c80[50 * w..];
            let d = s80
                .iter()
                .zip(c30)
                .map(|(a, b)| (a - b).abs())
                .fold(0f32, f32::max);
            if name.starts_with("v0.") {
                assert!(d < 1e-3, "wraparound {name} max_diff={d}");
            } else {
                // v1 is downstream of v0's NVFP4 MoE, where cuBLASLt chunking noise
                // can trigger a discrete fouroversix_mae scale flip in v0.moe_out.
                assert!(d < 5e-2, "wraparound {name} max_diff={d}");
            }
        }
        assert!(lg_single.iter().all(|x| x.is_finite()));
        assert!(lg_chunk.iter().all(|x| x.is_finite()));

        // 3. Test copy_prefix + copy_running (state fork) and verify identical next decode logits.
        let slot_d = engine.new_sequence().expect("slot_d");
        engine
            .copy_prefix(slot_c, slot_d, 80, 0)
            .expect("copy_prefix");
        engine.copy_running(slot_c, slot_d).expect("copy_running");
        engine.set_seq_len(slot_d, 80);
        let lg_c = engine.forward(slot_c, &[ids[80]]).expect("decode c");
        let lg_d = engine.forward(slot_d, &[ids[80]]).expect("decode d");
        let fork_diff = lg_c
            .iter()
            .zip(&lg_d)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert_eq!(
            fork_diff, 0.0,
            "forked state decode differed by {fork_diff}"
        );
    }

    /// Issue #62: the fp8 global KV cache end to end on the tiny model (hd 64, 2 kv heads:
    /// 144-byte rows with 8 padding bytes).  Plumbing, not numerics (kvqcheck's Inkling arm
    /// holds the kernels bit for bit): prefill across the SWA ring's wraparound and decode
    /// under graphs stay finite, a forked slot decodes bit-identically, a pooled (paged)
    /// cache gives the same logits as the dense one, the fp8 path really ran (the bf16
    /// engine's logits differ), and NVFP4 is refused before any weight is opened.
    #[test]
    fn gpu_tiny_inkling2_fp8_kv() {
        use tenyak_cuda::kernels::KvDtype;
        let _gpu_guard = crate::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let model_dir =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/oracle/tiny-inkling2");
        if !model_dir.exists() {
            eprintln!("skipping gpu_tiny_inkling2_fp8_kv: missing {}", model_dir.display());
            return;
        }
        let err = match Engine::with_kv_options(&model_dir, 128, 3, 1200, 16, None, KvDtype::Nvfp4) {
            Ok(_) => panic!("nvfp4 KV must be refused for Inkling2"),
            Err(e) => e,
        };
        assert!(err.contains("bf16 and fp8"), "unexpected refusal: {err}");

        let ids: Vec<u32> = (0..1120).map(|i| ((i * 73 + 19) % 320) as u32).collect();
        // prefill 1100 tokens in chunks of 100 (ring wraparound), decode 10, fork, decode once more
        // on both: (last decode logits, the fork's logits, graphs captured)
        let drive = |kv_cache: Option<usize>, dtype: KvDtype| -> (Vec<f32>, Vec<f32>, usize) {
            let mut engine = Engine::with_kv_options(&model_dir, 128, 3, 1200, 16, kv_cache, dtype)
                .unwrap_or_else(|e| panic!("tiny engine ({}): {e}", dtype.name()));
            let slot = engine.new_sequence().expect("slot");
            for chunk in ids[..1100].chunks(100) {
                let lg = engine.forward(slot, chunk).expect("chunk prefill");
                assert!(lg.iter().all(|x| x.is_finite()), "non-finite prefill logits ({})", dtype.name());
            }
            let mut last = Vec::new();
            for &tok in &ids[1100..1110] {
                last = engine.forward(slot, &[tok]).expect("decode step");
                assert!(last.iter().all(|x| x.is_finite()), "non-finite decode logits ({})", dtype.name());
            }
            let graphs = engine.graph_count();
            let fork = engine.new_sequence().expect("fork slot");
            engine.copy_prefix(slot, fork, 1110, 0).expect("copy_prefix");
            engine.copy_running(slot, fork).expect("copy_running");
            engine.set_seq_len(fork, 1110);
            let a = engine.forward(slot, &[ids[1110]]).expect("decode on the original");
            let b = engine.forward(fork, &[ids[1110]]).expect("decode on the fork");
            assert_eq!(a, b, "a forked {} slot decodes differently", dtype.name());
            (last, a, graphs)
        };
        let (fp8_last, fp8_fork, graphs) = drive(None, KvDtype::Fp8);
        assert!(graphs >= 1, "expected CUDA graph capture for T=1 decode under fp8");
        let (paged_last, paged_fork, _) = drive(Some(64 << 20), KvDtype::Fp8);
        assert_eq!(fp8_last, paged_last, "a pooled fp8 cache gives other logits than a dense one");
        assert_eq!(fp8_fork, paged_fork, "a pooled fp8 cache gives other fork logits than a dense one");
        let (bf16_last, _, _) = drive(None, KvDtype::Bf16);
        assert_ne!(fp8_last, bf16_last, "fp8 and bf16 KV gave identical logits: the fp8 path did not run");
    }
}
