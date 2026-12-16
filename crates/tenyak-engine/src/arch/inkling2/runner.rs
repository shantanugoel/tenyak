//! Inkling-2-Mini model runner (24-layer / 48-visit looped hybrid SWA+Global
//! attention + Block Attention Residuals + Cross-Pass Messages + NVFP4/MXFP8 MoE).

use std::os::raw::c_void;
use std::rc::Rc;
use std::sync::Arc;

use tenyak_cuda::bufspec::{
    check_drift, observe, observe_device, BufAllocError, BufBacking, BufCursor, BufObservation, BufRow,
    BufTable,
};
use knobs::Ns;
use tenyak_cuda::kernels::KvDtype;
use tenyak_cuda::{f32_to_bf16, inkling2, inkling2_mma, ops, DeviceBuf, Lt, Stream};
use tenyak_model::safetensors::Dtype;
use tenyak_model::{
    Inkling2QuantConfig, Inkling2TextConfig, ModelConfig, ModelStore, QuantFormat,
    QuantScheme, TensorId, VisionArchConfig, WeightMatrix,
};

use crate::dspark::DsparkDrafter;
use crate::forward::Engine;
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
    let caps = tenyak_model::ModelArch::Inkling2Loop.caps();
    if caps.supports_kv(kv_dtype) {
        Ok(())
    } else {
        Err(caps.kv_refusal(kv_dtype))
    }
}

/// Rows up to which the expert GEMMs use the GEMV-style decode kernels (`k_moed_*`) instead
/// of the tensor-core GEMM.  They read the packed experts once per row-group and are
/// memory-bound at decode, where the GEMM's 36 x 129 grid has only 288 live blocks (#66).
/// Default 16 = `ROW_INVARIANT_MAX_T`: every plain decode and every speculative verify batch takes
/// the same kernel, which is what keeps speculation bit-identical to plain decode.
/// `TENYAK_CHECK=moed-max-t=0` restores the tensor-core path; values of 1..15 are refused
/// by `moed_max_t_check` (they would send a plain row and a verify row to different kernels).
const MOED_DEFAULT_MAX_T: usize = crate::ROW_INVARIANT_MAX_T;

/// The one resolved reader of `TENYAK_CHECK=moed-max-t` (legacy `TENYAK_INKLING_MOED_MAX_T`
/// alias), shared by the runner and the GPU-free planner.  A malformed legacy value falls
/// back to the default, as the old `var().parse().ok().unwrap_or(16)` did.
pub(crate) fn moed_max_t() -> usize {
    static MAX_T: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_T.get_or_init(|| {
        knobs::ns::value(Ns::Check, "moed-max-t")
            .and_then(|v| v.parse().ok())
            .unwrap_or(MOED_DEFAULT_MAX_T)
    })
}

/// Refuses `moed-max-t` values in `1..15`.  Called at every entry, like `inkling2_kv_dtype_ok`:
/// engine options (before the weights are opened) and the runner.
pub(crate) fn inkling2_moed_max_t_ok() -> Result<(), String> {
    moed_max_t_check(moed_max_t())
}

fn moed_max_t_check(m: usize) -> Result<(), String> {
    if m != 0 && m < MOED_DEFAULT_MAX_T {
        return Err(format!(
            "TENYAK_CHECK=moed-max-t={m}: use 0 (tensor-core experts) or >= {MOED_DEFAULT_MAX_T}; \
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
    pub down_weight: WeightMatrix,
    pub forget_weight: WeightMatrix,
    pub gain_weight: WeightMatrix,
}

#[derive(Clone, Copy)]
pub(crate) struct LayerControllers {
    pub attn: ControllerWeights,
    pub k: ControllerWeights,
    pub v: ControllerWeights,
    pub mlp: ControllerWeights,
}

/// One loop-layer message gate as `Inkling2Runner::run_msg_gates` takes it: the two f32 inputs
/// (`u` and one cross-pass message), its controller weights, the norm applied to the gate output
/// and where that BF16 output goes.
#[derive(Clone, Copy)]
pub(crate) struct MsgGate<'a> {
    pub h: *const f32,
    pub m: *const f32,
    pub ctrl: &'a ControllerWeights,
    pub norm_w: *const c_void,
    pub out: *mut c_void,
}

pub(crate) enum LayerSconvAndNorm {
    Local {
        k_sconv: TensorId,
        v_sconv: TensorId,
        attn_norm: TensorId,
    },
    Global {
        k_sconv_static_w: WeightMatrix,
        k_sconv_weight_proj: WeightMatrix,
        v_sconv_static_w: WeightMatrix,
        v_sconv_weight_proj: WeightMatrix,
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
    pub wo_ud: WeightMatrix,
    pub q_l2_clip_scale: TensorId,
    pub rel_l2_clip_scale: TensorId,
    pub rel_logits_proj: WeightMatrix,
    pub rel_proj_t: DeviceBuf,

    pub sconv_and_norm: LayerSconvAndNorm,
    pub attn_sconv: TensorId,
    pub mlp_norm: TensorId,
    pub mlp_sconv: TensorId,

    pub gate_weight: WeightMatrix,
    pub gate_bias: Option<TensorId>,
    pub w13: WeightMatrix,
    pub w2: WeightMatrix,

    pub controllers: Option<LayerControllers>,
}

pub struct Inkling2Weights {
    pub embed: WeightMatrix,
    pub embed_norm: TensorId,
    pub norm: TensorId,
    pub unembed: WeightMatrix,
    pub attn_queries: Vec<Option<WeightMatrix>>,
    pub mlp_queries: Vec<WeightMatrix>,
    pub output_query: WeightMatrix,
    pub cross_pass_queries: Option<WeightMatrix>,
    pub cross_pass_kv_queries: Option<WeightMatrix>,
    pub qkv_norms_packed: Vec<DeviceBuf>,
    pub(crate) layers: Vec<Inkling2LayerWeights>,
}

/// The derived per-physical-layer weight rows (repacked copies), pure from
/// the store's metadata.  The planner never calls device weight resolution;
/// this helper mirrors the shape checks and tensor names `resolve` uses.
pub(crate) fn derived_weight_rows(
    store: &ModelStore,
    cfg: &Inkling2TextConfig,
) -> Result<Vec<Vec<BufRow>>, String> {
    let h = cfg.hidden_size;
    let l_num = cfg.num_hidden_layers;
    let d_rel = cfg.d_rel;
    let mut out = Vec::with_capacity(l_num);
    for l in 0..l_num {
        let is_global = cfg.is_global_layer(l);
        let (nq, nkv, hd, rel_extent) = if is_global {
            (cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, cfg.rel_extent)
        } else {
            (
                cfg.swa_num_attention_heads,
                cfg.swa_num_key_value_heads,
                cfg.swa_head_dim,
                cfg.sliding_window_size,
            )
        };
        let q_dim = nq * hd;
        let kv_dim = nkv * hd;
        let lp = format!("model.llm.layers.{l}");
        let wq_du = req_tensor(store, &format!("{lp}.attn.wq_du.weight"), &[q_dim, h], Dtype::BF16)?;
        let wk_dv = req_tensor(store, &format!("{lp}.attn.wk_dv.weight"), &[kv_dim, h], Dtype::BF16)?;
        let wv_dv = req_tensor(store, &format!("{lp}.attn.wv_dv.weight"), &[kv_dim, h], Dtype::BF16)?;
        let gate_attn = req_tensor(store, &format!("{lp}.attn.gate_attn.weight"), &[q_dim, h], Dtype::BF16)?;
        let attn_sink_proj = req_tensor(store, &format!("{lp}.attn.attn_sink_proj.weight"), &[nq, h], Dtype::BF16)?;
        let wr_du = req_tensor(store, &format!("{lp}.attn.wr_du.weight"), &[nq * d_rel, h], Dtype::BF16)?;
        let norms = if is_global {
            Some((
                req_tensor(store, &format!("{lp}.q_input_norm.weight"), &[h], Dtype::BF16)?,
                req_tensor(store, &format!("{lp}.k_input_norm.weight"), &[h], Dtype::BF16)?,
                req_tensor(store, &format!("{lp}.v_input_norm.weight"), &[h], Dtype::BF16)?,
            ))
        } else {
            None
        };
        let mut rows = vec![
            crate::weights::concat_row(
                store,
                &[wq_du, wr_du, gate_attn, attn_sink_proj],
                256,
                "qrg_sink_w",
            ),
            crate::weights::concat_row(store, &[wk_dv, wv_dv], 256, "kv_w"),
            BufRow::device("rel_proj_t", (rel_extent * d_rel * 2).max(256)),
        ];
        if let Some((q, k, v)) = norms {
            rows.push(crate::weights::concat_row(store, &[q, k, v], 0, "qkv_input_norm"));
        }
        out.push(rows);
    }
    Ok(out)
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

        let embed = WeightMatrix::bf16(req_tensor(store, "model.llm.embed.weight", &[vocab, h], Dtype::BF16)?);
        let embed_norm = req_tensor(store, "model.llm.embed_norm.weight", &[h], Dtype::BF16)?;
        let norm = req_tensor(store, "model.llm.norm.weight", &[h], Dtype::BF16)?;
        let unembed = WeightMatrix::bf16(req_tensor(store, "model.llm.unembed.weight", &[vocab, h], Dtype::BF16)?);

        let mut attn_queries = Vec::with_capacity(l_num);
        attn_queries.push(None);
        for l in 1..l_num {
            let name = format!("model.llm.attn_res.attn_queries.{}", l - 1);
            let shape: &[usize] = if cfg.is_global_layer(l) {
                &[3, h]
            } else {
                &[h]
            };
            attn_queries.push(Some(WeightMatrix::f32(req_tensor(store, &name, shape, Dtype::F32)?)));
        }

        let mut mlp_queries = Vec::with_capacity(l_num);
        for l in 0..l_num {
            let name = format!("model.llm.attn_res.mlp_queries.{l}");
            mlp_queries.push(WeightMatrix::f32(req_tensor(store, &name, &[h], Dtype::F32)?));
        }
        let output_query = WeightMatrix::f32(req_tensor(store, "model.llm.attn_res.output_query", &[h], Dtype::F32)?);

        let (cross_pass_queries, cross_pass_kv_queries) =
            if cfg.loop_config.num_passes > 1 && l_core > 0 {
                (
                    Some(WeightMatrix::f32(req_tensor(
                        store,
                        "model.llm.middle_cycle_cross_pass_queries",
                        &[2 * l_core, h],
                        Dtype::F32,
                    )?)),
                    Some(WeightMatrix::f32(req_tensor(
                        store,
                        "model.llm.middle_cycle_cross_pass_kv_queries",
                        &[2 * l_core, h],
                        Dtype::F32,
                    )?)),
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
            let wo_ud = WeightMatrix::bf16(req_tensor(
                store,
                &format!("{lp}.attn.wo_ud.weight"),
                &[h, q_dim],
                Dtype::BF16,
            )?);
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
            let rel_logits_proj = WeightMatrix::bf16(req_tensor(
                store,
                &format!("{lp}.attn.rel_logits_proj.proj"),
                &[d_rel, rel_extent],
                Dtype::BF16,
            )?);

            // This layer's derived copies, in the order they are allocated:
            // every row's bytes come from the checkpoint's own tensor lengths
            // and the caller's minimum (`concat_row`), or from the config.
            let norms = if is_global {
                Some((
                    req_tensor(store, &format!("{lp}.q_input_norm.weight"), &[h], Dtype::BF16)?,
                    req_tensor(store, &format!("{lp}.k_input_norm.weight"), &[h], Dtype::BF16)?,
                    req_tensor(store, &format!("{lp}.v_input_norm.weight"), &[h], Dtype::BF16)?,
                ))
            } else {
                None
            };
            let mut rows = BufTable::new("inkling2 layer weights");
            rows.push(crate::weights::concat_row(
                store,
                &[wq_du, wr_du, gate_attn, attn_sink_proj],
                256,
                "qrg_sink_w",
            ));
            rows.push(crate::weights::concat_row(store, &[wk_dv, wv_dv], 256, "kv_w"));
            rows.push(BufRow::device("rel_proj_t", (rel_extent * d_rel * 2).max(256)));
            if let Some((q, k, v)) = norms {
                rows.push(crate::weights::concat_row(store, &[q, k, v], 0, "qkv_input_norm"));
            }
            let mut cur = rows.cursor().map_err(|e| e.to_string())?;

            // packed on the device from the resident weights, not from the
            // mmap (whose pages a holder or the warmer has evicted; #54)
            let qrg_bytes = cur.next_device("qrg_sink_w", None).map_err(|e| e.to_string())?;
            let qrg_sink_w = crate::weights::concat_resident_row(
                store,
                &[wq_du, wr_du, gate_attn, attn_sink_proj],
                qrg_bytes,
                "qrg_sink_w",
            )?;
            let kv_bytes = cur.next_device("kv_w", None).map_err(|e| e.to_string())?;
            let kv_w = crate::weights::concat_resident_row(store, &[wk_dv, wv_dv], kv_bytes, "kv_w")?;

            let rel_src = &crate::weights::resident_bytes(store, rel_logits_proj.data_id(), "rel_logits_proj")?;
            let mut rel_t_host = vec![0u8; rel_extent * d_rel * 2];
            for u in 0..d_rel {
                for d in 0..rel_extent {
                    let s_off = (u * rel_extent + d) * 2;
                    let d_off = (d * d_rel + u) * 2;
                    rel_t_host[d_off] = rel_src[s_off];
                    rel_t_host[d_off + 1] = rel_src[s_off + 1];
                }
            }
            let rel_bytes = cur.next_device("rel_proj_t", None).map_err(|e| e.to_string())?;
            let rel_proj_t = DeviceBuf::new(rel_bytes)
                .map_err(|e| format!("rel_proj_t alloc: {e}"))?;
            rel_proj_t
                .copy_from_host(&rel_t_host)
                .map_err(|e| format!("rel_proj_t copy: {e}"))?;

            let sconv_and_norm = if is_global {
                let k_sconv_static_w = WeightMatrix::bf16(req_tensor(
                    store,
                    &format!("{lp}.attn.k_sconv.static_w"),
                    &[k_sz, kv_dim],
                    Dtype::BF16,
                )?);
                let k_sconv_weight_proj = WeightMatrix::bf16(req_tensor(
                    store,
                    &format!("{lp}.attn.k_sconv.weight_proj"),
                    &[nkv * k_sz, h],
                    Dtype::BF16,
                )?);
                let v_sconv_static_w = WeightMatrix::bf16(req_tensor(
                    store,
                    &format!("{lp}.attn.v_sconv.static_w"),
                    &[k_sz, kv_dim],
                    Dtype::BF16,
                )?);
                let v_sconv_weight_proj = WeightMatrix::bf16(req_tensor(
                    store,
                    &format!("{lp}.attn.v_sconv.weight_proj"),
                    &[nkv * k_sz, h],
                    Dtype::BF16,
                )?);
                let (q_input_norm, k_input_norm, v_input_norm) = norms.expect("a global layer's input norms");

                let norm_bytes = cur.next_device("qkv_input_norm", None).map_err(|e| e.to_string())?;
                let packed_buf = crate::weights::concat_resident_row(
                    store,
                    &[q_input_norm, k_input_norm, v_input_norm],
                    norm_bytes,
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
            cur.finish().map_err(|e| e.to_string())?;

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

            let gate_weight = WeightMatrix::bf16(req_tensor(
                store,
                &format!("{lp}.mlp.gate.weight"),
                &[e, h],
                Dtype::BF16,
            )?);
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
                        down_weight: WeightMatrix::bf16(req_tensor(
                            store,
                            &format!("{lp}.controllers.{sub}.down_weight"),
                            &[gate_rank, 2 * h],
                            Dtype::BF16,
                        )?),
                        forget_weight: WeightMatrix::bf16(req_tensor(
                            store,
                            &format!("{lp}.controllers.{sub}.forget_weight"),
                            &[h, gate_rank],
                            Dtype::BF16,
                        )?),
                        gain_weight: WeightMatrix::bf16(req_tensor(
                            store,
                            &format!("{lp}.controllers.{sub}.gain_weight"),
                            &[h, gate_rank],
                            Dtype::BF16,
                        )?),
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
                check_matrix_info(store, wm.data_id(), &[e, out_dim, in_dim / 2], Dtype::U8, "w_q")?;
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
                check_matrix_info(store, wm.data_id(), &[e, out_dim, in_dim], Dtype::F8E4M3, "w_q")?;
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
    /// The VMM granularity the layout was made for (read by
    /// [`Inkling2StatePlan::kv_fresh`] only).
    pub granularity: usize,
}

impl Inkling2StatePlan {
    /// The plan the engine builds: the environment is validated here, and a
    /// paged plan reads the driver's granularity.
    pub fn new(
        cfg: &Inkling2TextConfig,
        slots: usize,
        max_len: usize,
        paged: bool,
        kv_dtype: KvDtype,
    ) -> Result<Self, String> {
        inkling2_moed_max_t_ok()?;
        let g = if paged { tenyak_cuda::VmmRange::granularity() } else { 1 };
        Self::with_granularity(cfg, slots, max_len, paged, kv_dtype, g)
    }

    /// The plan for a VMM granularity `g`: pure, with no driver query and no
    /// environment.  It refuses what [`Inkling2StatePlan::new`] refuses -- an
    /// unsupported KV dtype, and a paged plan whose granularity is 0 (the
    /// CUDA virtual memory API is not available) -- so #113's GPU-free caller
    /// cannot accept a configuration the engine would reject.
    pub fn with_granularity(
        cfg: &Inkling2TextConfig,
        slots: usize,
        max_len: usize,
        paged: bool,
        kv_dtype: KvDtype,
        g: usize,
    ) -> Result<Self, String> {
        inkling2_kv_dtype_ok(kv_dtype)?;
        if paged && g == 0 {
            return Err("kv_k: the CUDA virtual memory API is not available".into());
        }
        let visits = cfg.effective_visits();
        let num_global_visits = visits.iter().filter(|&&(_, p, _)| cfg.is_global_layer(p)).count();
        let num_swa_visits = visits.len() - num_global_visits;
        let glob_nkv = cfg.num_key_value_heads;
        let glob_hd = cfg.head_dim;
        let swa_kv_dim = cfg.swa_num_key_value_heads * cfg.swa_head_dim;
        let kv_row = crate::state::kv_row_bytes(glob_nkv, glob_hd, kv_dtype)?;
        let max_len = if paged { KvBank::paged_max_len_g(glob_nkv, glob_hd, max_len, g) } else { max_len };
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
            kv_slice: crate::state::kv_slice_bytes_g(max_len, kv_row, paged, g),
            swa_kv_slice: ring_cap * swa_kv_dim * 2,
            global_sconv_slice: conv_hist * glob_nkv * glob_hd * 4,
            swa_sconv_slice: conv_hist * swa_kv_dim * 4,
            hidden_sconv_slice: conv_hist * cfg.hidden_size * 4,
            granularity: g,
        })
    }

    /// The ordered requests [`Inkling2StatePool::build`] allocates from: the
    /// global bank's three rows first, then the SWA rings, the global and SWA
    /// K/V histories and the attention and MLP histories, by effective visit.
    /// Only the global K/V rows can be a reservation (and only they can hold
    /// quantised rows).  Pure: no GPU, no allocation.
    pub fn specs(&self) -> Vec<BufRow> {
        let mut rows = Vec::with_capacity(11);
        rows.extend(crate::state::dense_rows(
            self.kv_slice,
            self.num_global_visits,
            self.slots,
            self.paged,
            self.granularity,
        ));
        let fixed = |name: &'static str, layers: usize, per: usize| BufRow::device(name, layers * self.slots * per);
        rows.push(fixed("swa_k", self.num_swa_visits, self.swa_kv_slice));
        rows.push(fixed("swa_v", self.num_swa_visits, self.swa_kv_slice));
        rows.push(fixed("global_k_sconv", self.num_global_visits, self.global_sconv_slice));
        rows.push(fixed("global_v_sconv", self.num_global_visits, self.global_sconv_slice));
        rows.push(fixed("swa_k_sconv", self.num_swa_visits, self.swa_sconv_slice));
        rows.push(fixed("swa_v_sconv", self.num_swa_visits, self.swa_sconv_slice));
        rows.push(fixed("attn_sconv", self.num_visits, self.hidden_sconv_slice));
        rows.push(fixed("mlp_sconv", self.num_visits, self.hidden_sconv_slice));
        rows
    }

    /// Bytes one slot's global K/V rows map to write rows below `end` (0 when
    /// not paged): the page rounding [`KvBank::kv_fresh`] applies, for the
    /// pooled-KV clamp of #113.
    pub fn kv_fresh(&self, end: usize) -> usize {
        if !self.paged {
            return 0;
        }
        let rows = (end + crate::state::KV_PAD).min(self.max_len);
        let g = self.granularity.max(1);
        self.num_global_visits * 2 * (rows * self.kv_row).next_multiple_of(g).min(self.kv_slice)
    }

    /// Per-slot bytes that do not grow with the context: the SWA rings and
    /// every sconv history.  The global bank's `kv_len` is counted once, in
    /// [`Inkling2StatePlan::device_bytes`].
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
        // every buffer below is allocated from the plan's request table, in
        // the table's order
        let table = BufTable::from_rows("inkling2 state", plan.specs());
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let global_kv = KvBank::from_dense_cursor(
            &mut cur,
            plan.kv_slice,
            num_global_visits,
            slots,
            plan.max_len,
            plan.kv_row,
            paged,
            kv_dtype,
        )?;
        let actual_max_len = global_kv.max_len;

        let mut next = |name: &'static str, layers: usize, per: usize| -> Result<Layered, String> {
            let row = cur.next_root(name, None, BufBacking::Device).map_err(|e| e.to_string())?;
            Layered::from_row(row, layers, slots, per, name)
        };
        let swa_k = next("swa_k", num_swa_visits, plan.swa_kv_slice)?;
        let swa_v = next("swa_v", num_swa_visits, plan.swa_kv_slice)?;
        let global_k_sconv = next("global_k_sconv", num_global_visits, plan.global_sconv_slice)?;
        let global_v_sconv = next("global_v_sconv", num_global_visits, plan.global_sconv_slice)?;
        let swa_k_sconv = next("swa_k_sconv", num_swa_visits, plan.swa_sconv_slice)?;
        let swa_v_sconv = next("swa_v_sconv", num_swa_visits, plan.swa_sconv_slice)?;
        let attn_sconv = next("attn_sconv", visits.len(), plan.hidden_sconv_slice)?;
        let mlp_sconv = next("mlp_sconv", visits.len(), plan.hidden_sconv_slice)?;
        cur.finish().map_err(|e| e.to_string())?;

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
        // The table is what memplan and the startup guard trust: what was
        // allocated must be exactly what it asked for, key for key.  The
        // observations come from the live buffers alone, so a buffer the table
        // does not know about is drift, not a truncated zip.
        let observed: Vec<BufObservation> = pool.observations();
        check_drift("inkling2 state", table.rows(), &observed).map_err(|e| e.to_string())?;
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

    /// The live buffers as `check_drift` observations, in the order the state
    /// plan's table asks for them: the ownership comes from each buffer.
    pub fn observations(&self) -> Vec<BufObservation> {
        let mut v = Vec::with_capacity(11);
        for (name, l) in [
            ("kv_k", Some(&self.global_kv.kv_k)),
            ("kv_v", Some(&self.global_kv.kv_v)),
            ("kv_len", Some(&self.global_kv.kv_len)),
            ("swa_k", Some(&self.swa_k)),
            ("swa_v", Some(&self.swa_v)),
            ("global_k_sconv", Some(&self.global_k_sconv)),
            ("global_v_sconv", Some(&self.global_v_sconv)),
            ("swa_k_sconv", Some(&self.swa_k_sconv)),
            ("swa_v_sconv", Some(&self.swa_v_sconv)),
            ("attn_sconv", Some(&self.attn_sconv)),
            ("mlp_sconv", Some(&self.mlp_sconv)),
        ] {
            if let Some(l) = l {
                v.push(observe(name, None, l.backing(), l.requested_bytes(), l.base(), l.is_owned(), None));
            }
        }
        v
    }

    /// The live buffers in the order [`Inkling2StatePlan::specs`] asks for
    /// them: the name, what backs them, the bytes they were requested with
    /// (the whole dense allocation, or the reserved range) and their base.
    pub fn buffers(&self) -> Vec<(&'static str, BufBacking, usize, *mut c_void)> {
        let mut v = Vec::with_capacity(11);
        for (name, l) in [
            ("kv_k", Some(&self.global_kv.kv_k)),
            ("kv_v", Some(&self.global_kv.kv_v)),
            ("kv_len", Some(&self.global_kv.kv_len)),
            ("swa_k", Some(&self.swa_k)),
            ("swa_v", Some(&self.swa_v)),
            ("global_k_sconv", Some(&self.global_k_sconv)),
            ("global_v_sconv", Some(&self.global_v_sconv)),
            ("swa_k_sconv", Some(&self.swa_k_sconv)),
            ("swa_v_sconv", Some(&self.swa_v_sconv)),
            ("attn_sconv", Some(&self.attn_sconv)),
            ("mlp_sconv", Some(&self.mlp_sconv)),
        ] {
            if let Some(l) = l {
                v.push((name, l.backing(), l.requested_bytes(), l.base()));
            }
        }
        v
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

/// The ordered requests [`Inkling2Workspace::new`] allocates from: the
/// pre-loop blocks first, then the 58 buffers from `token_ids` through
/// `logits_f32`.  Pure: no GPU, no allocation and no environment (the caller
/// resolves `moed_max_t`).  Every row has the 256-byte floor `alloc` applies.
pub fn workspace_rows(
    cfg: &Inkling2TextConfig,
    max_tokens: usize,
    logits_rows: usize,
    num_pre_loop_blocks: usize,
    moed_max_t: usize,
) -> BufTable {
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
    let moed_t = t.min(moed_max_t);

    let max_tiles_cap = inkling2_mma::moe_max_tiles(t.min(255), e, top_k, 16).max(
        inkling2_mma::moe_max_tiles(t, e, top_k, inkling2_mma::moe_tile_bm(t)),
    );
    let attn_dec_bytes =
        inkling2::attn_decode_workspace_bytes(small_t, max_nq, max_hd, ATTN_DEC_MAX_SPLITS);
    let has_loop = cfg.loop_config.num_passes > 1 && l_core > 0;

    let row = |name: &'static str, bytes: usize| BufRow::device(name, bytes.max(256));
    let mut table = BufTable::new("inkling2 workspace");
    for b in 0..num_pre_loop_blocks {
        table.push(BufRow::device_at("pre_loop_block", b, (t * h * 2).max(256)));
    }
    table.push(row("token_ids", t * 4));
    table.push(row("positions", t * 4));
    table.push(row("slots", t * 4));
    table.push(row("row_idx", logits_rows * 4));
    table.push(row("partial", t * h * 2));
    table.push(row("pre_loop_partial", t * h * 2));
    for i in 0..4 {
        table.push(BufRow::device_at("block", i, (t * h * 2).max(256)));
    }
    table.push(row("residual_f32", t * h * 4));
    table.push(row("prev_pass_b", if has_loop { t * h * 2 } else { 0 }));
    table.push(row("prev_pass_partial", if has_loop { t * h * 2 } else { 0 }));
    table.push(row("layer_msgs", if has_loop { 4 * t * h * 4 } else { 0 }));
    table.push(row("u_qkv_f32", 3 * t * h * 4));
    table.push(row("u_mlp_f32", t * h * 4));
    table.push(row("msg_cat_bf16", t * 2 * h * 2));
    table.push(row("msg_low_bf16", t * gate_rank * 2));
    table.push(row("msg_tmp_f32", if has_loop { small_t * (h + 64) * 4 } else { 0 }));
    table.push(row("x_qkv", 3 * t * h * 2));
    table.push(row("qrg_sink", t * max_qrg_dim * 2));
    table.push(row("kv_raw", t * 2 * max_kv_dim * 2));
    table.push(row("q", t * max_q_dim * 2));
    table.push(row("k_raw", t * max_kv_dim * 2));
    table.push(row("v_raw", t * max_kv_dim * 2));
    table.push(row("k", t * max_kv_dim * 2));
    table.push(row("v", t * max_kv_dim * 2));
    table.push(row("dyn_w", t * max_nkv * 4 * 2));
    table.push(row("r", t * max_nq * cfg.d_rel * 2));
    table.push(row("gate_attn", t * max_q_dim * 2));
    table.push(row("sink", t * max_nq * 2));
    table.push(row("rel_logits_f32", small_t * max_nq * max_rel_ext * 4));
    table.push(row("attn_dec_ws", attn_dec_bytes));
    table.push(row("attn_out", t * max_q_dim * 2));
    table.push(row("attn_proj", t * h * 2));
    table.push(row("x_mlp", t * h * 2));
    table.push(row("router_logits_f32", t * e * 4));
    table.push(row("router_w_f32", t * top_k * 4));
    table.push(row("router_idx", t * top_k * 4));
    table.push(row("x_q", t * h));
    table.push(row("x_s", t * (h / 16)));
    table.push(row("x_amax", t * 4));
    table.push(row("mid_bf16", moed_t * top_k * i_dim * 2));
    table.push(row("mid_q", t * top_k * i_dim));
    table.push(row("mid_s", t * top_k * (i_dim / 16)));
    table.push(row("mid_amax", t * top_k * 4));
    table.push(row("dst2src", t * top_k * 4));
    table.push(row("src2dst", t * top_k * 4));
    table.push(row("pair_token", t * top_k * 4));
    table.push(row("tile_expert", max_tiles_cap * 4));
    table.push(row("tile_start", max_tiles_cap * 4));
    table.push(row("tile_count", max_tiles_cap * 4));
    table.push(row("w13_out", if t > moed_max_t { t * top_k * 2 * i_dim * 2 } else { 0 }));
    table.push(row("w2_out", if t > moed_max_t { t * top_k * h * 2 } else { 0 }));
    table.push(row("moe_out", t * h * 2));
    table.push(row("final_norm", t * h * 2));
    table.push(row("logits_in", logits_rows * h * 2));
    table.push(row("logits_f32", logits_rows * v_unpad * 4));
    table
}

impl Inkling2Workspace {
    pub fn new(
        cfg: &Inkling2TextConfig,
        max_tokens: usize,
        logits_rows: usize,
        num_pre_loop_blocks: usize,
    ) -> Result<Self, String> {
        let t = max_tokens;
        let e = cfg.n_routed_experts;
        let top_k = cfg.num_experts_per_tok;

        let max_tiles_cap = inkling2_mma::moe_max_tiles(t.min(255), e, top_k, 16).max(
            inkling2_mma::moe_max_tiles(t, e, top_k, inkling2_mma::moe_tile_bm(t)),
        );

        // every buffer comes from the request table, in the table's order
        let table = workspace_rows(cfg, max_tokens, logits_rows, num_pre_loop_blocks, moed_max_t());
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let mut a = |name: &'static str, index: Option<usize>| -> Result<DeviceBuf, String> {
            let bytes = cur.next_device(name, index).map_err(|e| e.to_string())?;
            let what = match index {
                Some(i) => format!("{name}_{i}"),
                None => name.to_string(),
            };
            alloc(bytes, &what)
        };

        let mut pre_loop_blocks = Vec::with_capacity(num_pre_loop_blocks);
        for b in 0..num_pre_loop_blocks {
            pre_loop_blocks.push(a("pre_loop_block", Some(b))?);
        }

        let ws = Self {
            max_tokens: t,
            logits_rows,
            max_tiles_cap,

            token_ids: a("token_ids", None)?,
            positions: a("positions", None)?,
            slots: a("slots", None)?,
            row_idx: a("row_idx", None)?,

            partial: a("partial", None)?,
            pre_loop_partial: a("pre_loop_partial", None)?,
            blocks: [
                a("block", Some(0))?,
                a("block", Some(1))?,
                a("block", Some(2))?,
                a("block", Some(3))?,
            ],
            pre_loop_blocks,
            residual_f32: a("residual_f32", None)?,

            prev_pass_b: a("prev_pass_b", None)?,
            prev_pass_partial: a("prev_pass_partial", None)?,
            layer_msgs: a("layer_msgs", None)?,
            u_qkv_f32: a("u_qkv_f32", None)?,
            u_mlp_f32: a("u_mlp_f32", None)?,
            msg_cat_bf16: a("msg_cat_bf16", None)?,
            msg_low_bf16: a("msg_low_bf16", None)?,
            msg_tmp_f32: a("msg_tmp_f32", None)?,

            x_qkv: a("x_qkv", None)?,
            qrg_sink: a("qrg_sink", None)?,
            kv_raw: a("kv_raw", None)?,
            q: a("q", None)?,
            k_raw: a("k_raw", None)?,
            v_raw: a("v_raw", None)?,
            k: a("k", None)?,
            v: a("v", None)?,
            dyn_w: a("dyn_w", None)?,
            r: a("r", None)?,
            gate_attn: a("gate_attn", None)?,
            sink: a("sink", None)?,
            rel_logits_f32: a("rel_logits_f32", None)?,
            attn_dec_ws: a("attn_dec_ws", None)?,
            attn_out: a("attn_out", None)?,
            attn_proj: a("attn_proj", None)?,

            x_mlp: a("x_mlp", None)?,
            router_logits_f32: a("router_logits_f32", None)?,
            router_w_f32: a("router_w_f32", None)?,
            router_idx: a("router_idx", None)?,

            x_q: a("x_q", None)?,
            x_s: a("x_s", None)?,
            x_amax: a("x_amax", None)?,
            mid_bf16: a("mid_bf16", None)?,
            mid_q: a("mid_q", None)?,
            mid_s: a("mid_s", None)?,
            mid_amax: a("mid_amax", None)?,
            dst2src: a("dst2src", None)?,
            src2dst: a("src2dst", None)?,
            pair_token: a("pair_token", None)?,
            tile_expert: a("tile_expert", None)?,
            tile_start: a("tile_start", None)?,
            tile_count: a("tile_count", None)?,
            w13_out: a("w13_out", None)?,
            w2_out: a("w2_out", None)?,
            moe_out: a("moe_out", None)?,

            final_norm: a("final_norm", None)?,
            logits_in: a("logits_in", None)?,
            logits_f32: a("logits_f32", None)?,
        };
        cur.finish().map_err(|e| e.to_string())?;
        // the plan (`plan_bytes`) is what `memplan` and the startup guard
        // count: what was allocated must be exactly what the table asked for,
        // and the observations come from the live buffers alone
        check_drift("inkling2 workspace", table.rows(), &ws.observations())
            .map_err(|e| e.to_string())?;
        Ok(ws)
    }

    /// The live buffers as `check_drift` observations, in the order
    /// [`workspace_rows`] asks for them.
    pub fn observations(&self) -> Vec<BufObservation> {
        self.buffers()
            .into_iter()
            .map(|(name, index, buf)| observe_device(name, index, buf, None))
            .collect()
    }

    /// The live buffers in the order [`workspace_rows`] asks for them.
    pub fn buffers(&self) -> Vec<(&'static str, Option<usize>, &DeviceBuf)> {
        let mut v: Vec<(&'static str, Option<usize>, &DeviceBuf)> =
            Vec::with_capacity(58 + 4 + self.pre_loop_blocks.len());
        for (b, buf) in self.pre_loop_blocks.iter().enumerate() {
            v.push(("pre_loop_block", Some(b), buf));
        }
        v.push(("token_ids", None, &self.token_ids));
        v.push(("positions", None, &self.positions));
        v.push(("slots", None, &self.slots));
        v.push(("row_idx", None, &self.row_idx));
        v.push(("partial", None, &self.partial));
        v.push(("pre_loop_partial", None, &self.pre_loop_partial));
        for (i, buf) in self.blocks.iter().enumerate() {
            v.push(("block", Some(i), buf));
        }
        v.push(("residual_f32", None, &self.residual_f32));
        v.push(("prev_pass_b", None, &self.prev_pass_b));
        v.push(("prev_pass_partial", None, &self.prev_pass_partial));
        v.push(("layer_msgs", None, &self.layer_msgs));
        v.push(("u_qkv_f32", None, &self.u_qkv_f32));
        v.push(("u_mlp_f32", None, &self.u_mlp_f32));
        v.push(("msg_cat_bf16", None, &self.msg_cat_bf16));
        v.push(("msg_low_bf16", None, &self.msg_low_bf16));
        v.push(("msg_tmp_f32", None, &self.msg_tmp_f32));
        v.push(("x_qkv", None, &self.x_qkv));
        v.push(("qrg_sink", None, &self.qrg_sink));
        v.push(("kv_raw", None, &self.kv_raw));
        v.push(("q", None, &self.q));
        v.push(("k_raw", None, &self.k_raw));
        v.push(("v_raw", None, &self.v_raw));
        v.push(("k", None, &self.k));
        v.push(("v", None, &self.v));
        v.push(("dyn_w", None, &self.dyn_w));
        v.push(("r", None, &self.r));
        v.push(("gate_attn", None, &self.gate_attn));
        v.push(("sink", None, &self.sink));
        v.push(("rel_logits_f32", None, &self.rel_logits_f32));
        v.push(("attn_dec_ws", None, &self.attn_dec_ws));
        v.push(("attn_out", None, &self.attn_out));
        v.push(("attn_proj", None, &self.attn_proj));
        v.push(("x_mlp", None, &self.x_mlp));
        v.push(("router_logits_f32", None, &self.router_logits_f32));
        v.push(("router_w_f32", None, &self.router_w_f32));
        v.push(("router_idx", None, &self.router_idx));
        v.push(("x_q", None, &self.x_q));
        v.push(("x_s", None, &self.x_s));
        v.push(("x_amax", None, &self.x_amax));
        v.push(("mid_bf16", None, &self.mid_bf16));
        v.push(("mid_q", None, &self.mid_q));
        v.push(("mid_s", None, &self.mid_s));
        v.push(("mid_amax", None, &self.mid_amax));
        v.push(("dst2src", None, &self.dst2src));
        v.push(("src2dst", None, &self.src2dst));
        v.push(("pair_token", None, &self.pair_token));
        v.push(("tile_expert", None, &self.tile_expert));
        v.push(("tile_start", None, &self.tile_start));
        v.push(("tile_count", None, &self.tile_count));
        v.push(("w13_out", None, &self.w13_out));
        v.push(("w2_out", None, &self.w2_out));
        v.push(("moe_out", None, &self.moe_out));
        v.push(("final_norm", None, &self.final_norm));
        v.push(("logits_in", None, &self.logits_in));
        v.push(("logits_f32", None, &self.logits_f32));
        v
    }

    /// The bytes [`Self::new`] allocates, computed without allocating
    /// (`memplan` and the startup memory guard; issue #55): the device roots
    /// of [`workspace_rows`], summed with checked arithmetic (an absurd
    /// configuration saturates instead of wrapping).
    pub fn plan_bytes(
        cfg: &Inkling2TextConfig,
        max_tokens: usize,
        logits_rows: usize,
        num_pre_loop_blocks: usize,
    ) -> usize {
        workspace_rows(cfg, max_tokens, logits_rows, num_pre_loop_blocks, moed_max_t())
            .total(BufBacking::Device)
            .unwrap_or(usize::MAX)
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

/// Allocate the next device row, keeping the owner's error context.
fn alloc_row(cur: &mut BufCursor<'_>, name: &'static str, what: &str) -> Result<DeviceBuf, String> {
    cur.alloc_device(name, None).map_err(|e| match e {
        BufAllocError::Cuda { row, code } => format!("{what} ({} bytes): {code}", row.spec.bytes),
        other => other.to_string(),
    })
}

/// The one row the Inkling vision output buffer is allocated from, at its
/// initial size and at every growth.
fn vision_out_specs(bytes: usize) -> BufTable {
    BufTable::from_rows("inkling2 vision_out", [BufRow::device("vision_out", bytes.max(256))])
}

fn vision_out_row(bytes: usize) -> Result<DeviceBuf, String> {
    let table = vision_out_specs(bytes);
    let mut cur = table.cursor().map_err(|e| e.to_string())?;
    let buf = alloc_row(&mut cur, "vision_out", "inkling2 vision_out alloc")?;
    cur.finish().map_err(|e| e.to_string())?;
    Ok(buf)
}

/// The three lazily allocated prompt-logits buffers of one Inkling runner.
pub(crate) fn prompt_logits_specs(h: usize, v_unpad: usize) -> BufTable {
    BufTable::from_rows(
        "inkling2 prompt logits",
        [
            BufRow::device("input", EXTRA_LOGITS_ROWS * h * 2),
            BufRow::device("idx", EXTRA_LOGITS_ROWS * 4),
            // the unpadded vocabulary, fp32
            BufRow::device("out", EXTRA_LOGITS_ROWS * v_unpad * 4),
        ],
    )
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
    /// The rows [`Self::new`] allocates, in allocation order: the packed
    /// per-visit K / V / attention / MLP history, the per-slot snapshot and
    /// the descriptor array, each with its 256-byte floor.
    fn specs(packed_bytes: usize, snap_bytes: usize, desc_bytes: usize) -> BufTable {
        BufTable::from_rows(
            "inkling2 verify_sconv",
            [
                BufRow::device("packed", packed_bytes.max(256)),
                BufRow::device("snap_buf", snap_bytes.max(256)),
                BufRow::device("desc", desc_bytes.max(256)),
            ],
        )
    }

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
        let snap_bytes = (snap_slots * sconv_snap_bytes).max(256);
        let table = Self::specs(
            off,
            snap_bytes,
            visits.len() * 4 * std::mem::size_of::<inkling2::SconvDesc>(),
        );
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let buf = alloc_row(&mut cur, "packed", "inkling2 verify_sconv alloc")?;
        let snap_buf = alloc_row(&mut cur, "snap_buf", "inkling2 verify_sconv snap alloc")?;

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
        let desc_buf = alloc_row(&mut cur, "desc", "inkling2 verify_sconv desc alloc")?;
        cur.finish().map_err(|e| e.to_string())?;
        let observed = [
            BufObservation::root("packed", None, BufBacking::Device, buf.bytes(), buf.as_ptr()),
            BufObservation::root("snap_buf", None, BufBacking::Device, snap_buf.bytes(), snap_buf.as_ptr()),
            BufObservation::root("desc", None, BufBacking::Device, desc_buf.bytes(), desc_buf.as_ptr()),
        ];
        check_drift("inkling2 verify_sconv", table.rows(), &observed).map_err(|e| e.to_string())?;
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
        plan: &crate::memplan::MemoryPlan,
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
            let actual_no_margin =
                state.device_bytes() + plan.layout.kv_counted as usize + ws.device_bytes() + w.device_bytes() + ds_bytes + margin;
            if plan.layout.warm_claim_without_slab as usize != actual_no_margin {
                return Err(format!(
                    "inkling2 memory plan drift: warmer claim {} vs actual {actual_no_margin}",
                    plan.layout.warm_claim_without_slab
                ));
            }
            let claimed = plan.layout.warm_claim_without_slab as usize;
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
            inject_router_dir: knobs::ns::value(Ns::Check, "router-dir").map(str::to_string),
            max_visits: knobs::ns::value(Ns::Check, "max-layers")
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
        let vision_out = vision_out_row(out_bytes)?;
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
        let mut h = crate::fingerprint::base(rt.common_cfg.arch, &rt.model_cfg.quant, &rt.store.dir);

        // 1. Checkpoint config files raw bytes (in `base`) + core config fields.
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

        // 2. Weight shard manifest.
        crate::fingerprint::shard_manifest(&mut h, &rt.store.shards);

        // 3. Weight format per layer (1 NVFP4, 2 MXFP8, 0 otherwise).
        h.update_u64(self.w.layers.len() as u64);
        for l in &self.w.layers {
            let kind = match l.w13.format {
                QuantFormat::Nvfp4 { .. } => 1u64,
                QuantFormat::Mxfp8 { .. } => 2u64,
                _ => 0u64,
            };
            h.update_u64(kind);
        }

        // 4. KV cache format and exact range/snapshot geometry.
        let (range_count, pieces) = if self.state.slots == 0 {
            (0, None)
        } else {
            let sizes: Vec<usize> = self.prefix_pieces(0).iter().map(|p| p.1).collect();
            (self.prefix_store_ranges(0, 0).len(), Some(sizes))
        };
        crate::fingerprint::kv_geometry(
            &mut h,
            self.state.kv_dtype,
            self.state.global_kv.kv_row,
            range_count,
            self.prefix_kv_token_bytes(),
            pieces.as_deref(),
        );

        // 5. DSpark drafter identity.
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
                let table = BufTable::from_rows(
                    "inkling2 verify_sconv snap",
                    [BufRow::device("snap_buf", snap_bytes)],
                );
                let mut cur = table.cursor().map_err(|e| e.to_string())?;
                let snap_buf = alloc_row(&mut cur, "snap_buf", "inkling2 verify_sconv snap alloc")?;
                cur.finish().map_err(|e| e.to_string())?;
                rec.snap_buf = snap_buf;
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
                self.vision_out = Some(vision_out_row(need)?);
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
            ngroups: 0,
            gdn_chunked: false,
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
            let table = prompt_logits_specs(h, v_unpad);
            let mut cur = table.cursor().map_err(|e| e.to_string())?;
            let input = alloc_row(&mut cur, "input", "prompt logits input")?;
            let idx = alloc_row(&mut cur, "idx", "prompt logits idx")?;
            let out = alloc_row(&mut cur, "out", "prompt logits out")?;
            cur.finish().map_err(|e| e.to_string())?;
            let observed = [
                BufObservation::root("input", None, BufBacking::Device, input.bytes(), input.as_ptr()),
                BufObservation::root("idx", None, BufBacking::Device, idx.bytes(), idx.as_ptr()),
                BufObservation::root("out", None, BufBacking::Device, out.bytes(), out.as_ptr()),
            ];
            check_drift("inkling2 prompt logits", table.rows(), &observed)
                .map_err(|e| e.to_string())?;
            self.extra_logits = Some(Inkling2ExtraLogits {
                input,
                idx,
                out,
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
        let head = rt.store.device_ptr(self.w.unembed.data_id())?;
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

        let emb = rt.store.device_ptr(self.w.embed.data_id())?;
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

        let out_q = rt.store.device_ptr(self.w.output_query.data_id())? as *const f32;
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

        let head = rt.store.device_ptr(self.w.unembed.data_id())?;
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

    /// One message gate for [`Self::run_msg_gates`]: the two inputs, its controller weights, the
    /// norm applied to the gate output, and where that output goes.
    fn msg_gate<'a>(
        h: *const f32,
        m: *const f32,
        ctrl: &'a ControllerWeights,
        norm_w: *const c_void,
        out: *mut c_void,
    ) -> MsgGate<'a> {
        MsgGate { h, m, ctrl, norm_w, out }
    }

    /// One message gate, four launches: prep, the down GEMV, the up tiles and the norm epilogue.
    /// Kept byte-for-byte as the oracle every other shape still runs.
    fn run_msg_gate_ref(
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

        let down_w = rt.store.device_ptr(ctrl.down_weight.data_id())?;
        let forget_w = rt.store.device_ptr(ctrl.forget_weight.data_id())?;
        let gain_w = rt.store.device_ptr(ctrl.gain_weight.data_id())?;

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

    /// The message gates of one visit step, in the order they must run: the fused two-launch chain
    /// when it covers this exact group (one row, Inkling's shape, the Batched loop kernel), else
    /// [`Self::run_msg_gate_ref`] per gate.  The choice depends only on shape and process-constant
    /// knobs, so it is fixed for a captured graph.  A refusal or a launch error from the fused
    /// path is returned, never retried on the old path.
    fn run_msg_gates(&self, rt: &Runtime, gates: &[MsgGate<'_>], t: usize) -> Result<(), String> {
        let h = self.cfg.hidden_size;
        let gate_rank = self.cfg.loop_config.gate_rank;
        let eps = self.cfg.rms_norm_eps;
        let s = &rt.stream;
        debug_assert!(gates.len() == 1 || gates.len() == 3);

        let null = inkling2::MsgGatePtrs {
            h: std::ptr::null(),
            m: std::ptr::null(),
            down_w: std::ptr::null(),
            forget_w: std::ptr::null(),
            gain_w: std::ptr::null(),
            norm_w: std::ptr::null(),
            out: std::ptr::null_mut(),
        };
        let mut ptrs = [null; 3];
        for (i, g) in gates.iter().enumerate() {
            ptrs[i] = inkling2::MsgGatePtrs {
                h: g.h,
                m: g.m,
                down_w: rt.store.device_ptr(g.ctrl.down_weight.data_id())? as *const c_void,
                forget_w: rt.store.device_ptr(g.ctrl.forget_weight.data_id())? as *const c_void,
                gain_w: rt.store.device_ptr(g.ctrl.gain_weight.data_id())? as *const c_void,
                norm_w: g.norm_w,
                out: g.out,
            };
        }
        let ptrs = &ptrs[..gates.len()];

        // The fused chain's scratch is the gate workspace itself: `low` is the BF16 down output of
        // the group and `tmp` holds the tile values, the tile sums and one ticket per gate
        // (G * (h + 19) floats).  With max_tokens == 1 the workspace is sized for one gate, so a
        // group of three declines here and runs the old chain; production engines (max_tokens >=
        // 16) fuse all 96 gates.
        let low = self.ws.msg_cat_bf16.as_ptr();
        let low_bytes = self.ws.msg_cat_bf16.bytes();
        let tmp = self.ws.msg_tmp_f32.as_ptr() as *mut f32;
        let tmp_floats = self.ws.msg_tmp_f32.bytes() / 4;
        if inkling2::loop_kernel_from_env() == inkling2::LoopKernel::Batched
            && inkling2::msg_gate_decode_ok(
                ptrs,
                t,
                h,
                gate_rank,
                eps,
                low as *const c_void,
                low_bytes,
                tmp as *const f32,
                tmp_floats,
            )
        {
            inkling2::msg_gate_decode(
                inkling2::MsgGateDecode::Fused,
                s,
                ptrs,
                t,
                h,
                gate_rank,
                eps,
                low,
                low_bytes,
                tmp,
                tmp_floats,
            )
            .map_err(|e| format!("msg_gate_decode: {e}"))?;
            return Ok(());
        }
        for g in gates {
            self.run_msg_gate_ref(rt, g.h, g.m, g.ctrl, g.norm_w, g.out, t)?;
        }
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
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let s = &rt.stream;

        if let Some(l_idx) = loop_layer_idx {
            let q_mlp_q = rt.store.device_ptr(
                self.w
                    .cross_pass_queries
                    .ok_or("missing cross_pass_queries")?
                    .data_id(),
            )? as *const f32;
            let kv_q = rt.store.device_ptr(
                self.w
                    .cross_pass_kv_queries
                    .ok_or("missing cross_pass_kv_queries")?
                    .data_id(),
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



        let (x_k_in, x_v_in): (*const c_void, *const c_void) = self.visit_attn_input(rt, v, phys, loop_layer_idx, num_blocks, t)?;
        // ---- 2. Attention projections + K/V short convs -----------------

        let (q_ptr, r_ptr, gate_ptr, sink_ptr): (*mut c_void, *mut c_void, *mut c_void, *mut c_void) = self.visit_attn_proj(rt, v, phys, x_k_in, x_v_in, t)?;
        self.visit_attention(rt, v, phys, q_ptr, r_ptr, gate_ptr, sink_ptr, t)?;
        self.visit_o_proj(rt, v, phys, num_blocks, t)?;
        self.visit_mlp_input(rt, v, phys, loop_layer_idx, num_blocks, t)?;
        // ---- 6. MoE router + experts ------------------------------------

        self.visit_router(rt, v, phys, t)?;
        self.visit_experts(rt, v, phys, t)?;
        self.visit_mlp_out(rt, v, phys, t)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_attn_input(&self, rt: &Runtime, v: usize, phys: usize, loop_layer_idx: Option<usize>, num_blocks: &usize, t: usize) -> Result<(*const c_void, *const c_void), String> {
        let lw = &self.w.layers[phys];
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let s = &rt.stream;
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
                        .device_ptr(self.w.attn_queries[phys].ok_or("missing attn_query")?.data_id())?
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
                        self.run_msg_gates(
                            rt,
                            &[
                                Self::msg_gate(u_ptr, msg_ptr(0), &ctrl.attn, norm_w, x_q_ptr),
                                Self::msg_gate(u_ptr, msg_ptr(1), &ctrl.k, norm_w, x_k_ptr),
                                Self::msg_gate(u_ptr, msg_ptr(2), &ctrl.v, norm_w, x_v_ptr),
                            ],
                            t,
                        )?;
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
                        .device_ptr(self.w.attn_queries[phys].ok_or("missing attn_query")?.data_id())?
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
                        self.run_msg_gates(
                            rt,
                            &[
                                Self::msg_gate(u_q, msg_ptr(0), &ctrl.attn, qn, x_q_ptr),
                                Self::msg_gate(u_k, msg_ptr(1), &ctrl.k, kn, x_k_ptr),
                                Self::msg_gate(u_v, msg_ptr(2), &ctrl.v, vn, x_v_ptr),
                            ],
                            t,
                        )?;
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

        Ok((x_k_in, x_v_in))
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_attn_proj(&self, rt: &Runtime, v: usize, phys: usize, x_k_in: *const c_void, x_v_in: *const c_void, t: usize) -> Result<(*mut c_void, *mut c_void, *mut c_void, *mut c_void), String> {
        let lw = &self.w.layers[phys];
        let h = self.cfg.hidden_size;
        let s = &rt.stream;
        let seq_ids = self.ws.slots.as_ptr() as *const i32;
        let positions = self.ws.positions.as_ptr() as *const i32;
        let x_q_ptr = self.ws.x_qkv.as_ptr();
        let nq = lw.nq;
        let nkv = lw.nkv;
        let hd = lw.hd;
        let d_rel = self.cfg.d_rel;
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
                let k_sw = rt.store.device_ptr(k_sconv_static_w.data_id())?;
                let k_wp = rt.store.device_ptr(k_sconv_weight_proj.data_id())?;
                let v_sw = rt.store.device_ptr(v_sconv_static_w.data_id())?;
                let v_wp = rt.store.device_ptr(v_sconv_weight_proj.data_id())?;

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

        Ok((q_ptr, r_ptr, gate_ptr, sink_ptr))
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_attention(&self, rt: &Runtime, v: usize, phys: usize, q_ptr: *mut c_void, r_ptr: *mut c_void, gate_ptr: *mut c_void, sink_ptr: *mut c_void, t: usize) -> Result<(), String> {
        let lw = &self.w.layers[phys];
        let eps = self.cfg.rms_norm_eps;
        let s = &rt.stream;
        let seq_ids = self.ws.slots.as_ptr() as *const i32;
        let positions = self.ws.positions.as_ptr() as *const i32;
        let visit_kv = self.state.visit_kv[v];
        let nq = lw.nq;
        let nkv = lw.nkv;
        let hd = lw.hd;
        let d_rel = self.cfg.d_rel;
        let rel_extent = lw.rel_extent;
        let window = lw.window;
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
            let rel_proj = rt.store.device_ptr(lw.rel_logits_proj.data_id())?;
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

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_o_proj(&self, rt: &Runtime, v: usize, phys: usize, num_blocks: &mut usize, t: usize) -> Result<(), String> {
        let lw = &self.w.layers[phys];
        let h = self.cfg.hidden_size;
        let s = &rt.stream;
        let seq_ids = self.ws.slots.as_ptr() as *const i32;
        let positions = self.ws.positions.as_ptr() as *const i32;
        let nq = lw.nq;
        let hd = lw.hd;
        // ---- 4. o_proj + attn_sconv + block boundary --------------------
        let wo = rt.store.device_ptr(lw.wo_ud.data_id())?;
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

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_mlp_input(&self, rt: &Runtime, v: usize, phys: usize, loop_layer_idx: Option<usize>, num_blocks: &usize, t: usize) -> Result<(), String> {
        let lw = &self.w.layers[phys];
        let h = self.cfg.hidden_size;
        let eps = self.cfg.rms_norm_eps;
        let s = &rt.stream;
        let msg_ptr = |m: usize| -> *const f32 {
            debug_assert!(loop_layer_idx.is_some());
            let off_elems = m * t * h;
            unsafe { (self.ws.layer_msgs.as_ptr() as *const f32).add(off_elems) }
        };
        // ---- 5. MLP input -----------------------------------------------
        let mlp_q = rt.store.device_ptr(self.w.mlp_queries[phys].data_id())? as *const f32;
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
            self.run_msg_gates(
                rt,
                &[Self::msg_gate(
                    self.ws.u_mlp_f32.as_ptr() as *const f32,
                    msg_ptr(3),
                    &ctrl.mlp,
                    mlp_norm_w,
                    self.ws.x_mlp.as_ptr(),
                )],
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

        Ok(())
    }

    fn visit_router(&self, rt: &Runtime, v: usize, phys: usize, t: usize) -> Result<(), String> {
        let lw = &self.w.layers[phys];
        let h = self.cfg.hidden_size;
        let s = &rt.stream;
        let e = self.cfg.n_routed_experts;
        let top_k = self.cfg.num_experts_per_tok;
        let gw = rt.store.device_ptr(lw.gate_weight.data_id())?;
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

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_experts_nvfp4(&self, rt: &Runtime, v: usize, t: usize, w13_q: *const c_void, w2_q: *const c_void, s13: TensorId, a13: TensorId, d13: TensorId, s2: TensorId, a2: TensorId, d2: TensorId) -> Result<(), String> {
        let s = &rt.stream;
        let h = self.cfg.hidden_size;
        let e = self.cfg.n_routed_experts;
        let top_k = self.cfg.num_experts_per_tok;
        let i_dim = self.cfg.intermediate_size;
        let gate_cap = self.cfg.mlp_gate_softcap;
        let up_cap = self.cfg.mlp_up_softcap;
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
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn visit_experts_mxfp8(&self, rt: &Runtime, v: usize, t: usize, w13_q: *const c_void, w2_q: *const c_void, s13: TensorId, s2: TensorId) -> Result<(), String> {
        let s = &rt.stream;
        let h = self.cfg.hidden_size;
        let e = self.cfg.n_routed_experts;
        let top_k = self.cfg.num_experts_per_tok;
        let i_dim = self.cfg.intermediate_size;
        let gate_cap = self.cfg.mlp_gate_softcap;
        let up_cap = self.cfg.mlp_up_softcap;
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
        Ok(())
    }

    fn visit_experts(&self, rt: &Runtime, v: usize, phys: usize, t: usize) -> Result<(), String> {
        let lw = &self.w.layers[phys];
        let h = self.cfg.hidden_size;
        let e = self.cfg.n_routed_experts;
        let top_k = self.cfg.num_experts_per_tok;
        let need_w13_sliced = !rt.store.is_resident(lw.w13.data_id()) && rt.store.is_sliced(lw.w13.data_id());
        let need_w2_sliced = !rt.store.is_resident(lw.w2.data_id()) && rt.store.is_sliced(lw.w2.data_id());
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
                rt.store.ensure_slices(lw.w13.data_id(), &which)?;
            }
            if need_w2_sliced {
                rt.store.ensure_slices(lw.w2.data_id(), &which)?;
            }
        }
        if !rt.store.is_resident(lw.w13.data_id()) && !rt.store.is_sliced(lw.w13.data_id()) {
            rt.store.ensure_weight_matrix(lw.w13)?;
        }
        if !rt.store.is_resident(lw.w2.data_id()) && !rt.store.is_sliced(lw.w2.data_id()) {
            rt.store.ensure_weight_matrix(lw.w2)?;
        }

        let w13_q = rt.store.base_ptr(lw.w13.data_id())? as *const c_void;
        let w2_q = rt.store.base_ptr(lw.w2.data_id())? as *const c_void;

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
                self.visit_experts_nvfp4(rt, v, t, w13_q, w2_q, s13, a13, d13, s2, a2, d2)?;
            }
            (QuantFormat::Mxfp8 { scale: s13 }, QuantFormat::Mxfp8 { scale: s2 }) => {
                self.visit_experts_mxfp8(rt, v, t, w13_q, w2_q, s13, s2)?;
            }
            _ => return Err(format!("v{v}: mismatched w13/w2 QuantFormat")),
        }

        rt.cap(&format!("v{v}.moe_out"), self.ws.moe_out.as_ptr(), t * h);

        Ok(())
    }

    fn visit_mlp_out(&self, rt: &Runtime, v: usize, phys: usize, t: usize) -> Result<(), String> {
        let lw = &self.w.layers[phys];
        let h = self.cfg.hidden_size;
        let s = &rt.stream;
        let seq_ids = self.ws.slots.as_ptr() as *const i32;
        let positions = self.ws.positions.as_ptr() as *const i32;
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
    use super::{moed_max_t, moed_max_t_check, workspace_rows, Inkling2StatePlan, Inkling2Workspace, MOED_DEFAULT_MAX_T};
    use tenyak_cuda::bufspec::{BufBacking, BufTable};
    use tenyak_cuda::kernels::KvDtype;

    /// The tracked tiny Inkling checkpoint's text config.
    fn tiny_inkling() -> tenyak_model::Inkling2TextConfig {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/oracle/tiny-inkling2");
        match tenyak_model::ModelConfig::from_dir(&dir).expect("tools/oracle/tiny-inkling2").arch {
            tenyak_model::ArchConfig::Inkling2Loop(tc) => *tc,
            _ => panic!("not an Inkling config"),
        }
    }

    /// The request table `Inkling2Workspace::new` allocates from: the pre-loop
    /// blocks first, then the 58 buffers from `token_ids` through
    /// `logits_f32`, every one of them at least 256 bytes.
    #[test]
    fn bufspec_inkling2_workspace_table() {
        let cfg = tiny_inkling();
        for (t, rows, blocks, moed) in [
            (1usize, 1usize, 0usize, 16usize),
            (17, 5, 2, 16),
            (256, 16, 3, 0),
            (64, 1, 1, 32),
        ] {
            let ctx = format!("t={t} rows={rows} blocks={blocks} moed={moed}");
            let table = workspace_rows(&cfg, t, rows, blocks, moed);
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            let r = table.rows();
            // 58 allocations from `token_ids` through `logits_f32`, the four blocks included
            assert_eq!(r.len(), blocks + 58, "{ctx}");
            for (b, row) in r[..blocks].iter().enumerate() {
                assert_eq!(row.key(), ("pre_loop_block", Some(b)), "{ctx}");
            }
            // the four blocks are the only indexed rows besides the pre-loop ones
            let indexed: Vec<(&str, usize)> = r.iter().filter_map(|row| row.index.map(|i| (row.spec.name, i))).collect();
            let mut want_indexed: Vec<(&str, usize)> = (0..blocks).map(|b| ("pre_loop_block", b)).collect();
            want_indexed.extend((0..4).map(|i| ("block", i)));
            assert_eq!(indexed, want_indexed, "{ctx}");
            // every buffer is device memory with the 256-byte floor
            assert!(r.iter().all(|row| row.backing == BufBacking::Device && row.spec.bytes >= 256), "{ctx}");
            assert_eq!(table.total(BufBacking::Device).unwrap(), table.committed().unwrap(), "{ctx}");
            assert_eq!(table.total(BufBacking::Pinned).unwrap(), 0, "{ctx}");
            // anchors: the unpadded vocabulary, the i32 inputs, the loop-only buffers
            let by_name = |n: &str| r.iter().find(|row| row.spec.name == n).unwrap().spec.bytes;
            assert_eq!(by_name("logits_f32"), (rows * cfg.unpadded_vocab_size() * 4).max(256), "{ctx}");
            assert_eq!(by_name("token_ids"), (t * 4).max(256), "{ctx}");
            let has_loop = cfg.loop_config.num_passes > 1
                && cfg.loop_config.core_end.saturating_sub(cfg.loop_config.core_start) > 0;
            assert_eq!(by_name("prev_pass_b") > 256, has_loop, "{ctx}");
            // the cursor hands them out in the order `new` allocates
            let mut cur = table.cursor().unwrap();
            for row in r {
                assert_eq!(cur.next_device(row.spec.name, row.index).unwrap(), row.spec.bytes, "{ctx}");
            }
            cur.finish().unwrap_or_else(|e| panic!("{ctx}: {e}"));
        }
        // the plan is the table's roots, with the engine's own `moed_max_t`
        for (t, rows, blocks) in [(1usize, 1usize, 0usize), (256, 16, 3)] {
            let table = workspace_rows(&cfg, t, rows, blocks, moed_max_t());
            assert_eq!(
                Inkling2Workspace::plan_bytes(&cfg, t, rows, blocks),
                table.total(BufBacking::Device).unwrap()
            );
        }
    }

    /// The request table `Inkling2StatePool::build` allocates from: the global
    /// bank's three rows, then the SWA rings and the six histories.  Only the
    /// global K/V rows can be a reservation, and only when paged.
    #[test]
    fn bufspec_inkling2_state_table() {
        let cfg = tiny_inkling();
        for (slots, len, dt, paged, g) in [
            (1usize, 64usize, KvDtype::Bf16, false, 1usize),
            (2, 256, KvDtype::Fp8, false, 1),
            (2, 4096, KvDtype::Bf16, true, 2 << 20),
            (2, 4096, KvDtype::Bf16, true, 64 << 10),
            (0, 64, KvDtype::Bf16, false, 1),
        ] {
            let ctx = format!("{slots}x{len} {} paged={paged} g={g}", dt.name());
            let plan = Inkling2StatePlan::with_granularity(&cfg, slots, len, paged, dt, g)
                .unwrap_or_else(|e| panic!("{ctx}: {e}"));
            let table = BufTable::from_rows("inkling2 state", plan.specs());
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            let r = table.rows();
            assert_eq!(r.len(), 11, "{ctx}");
            let names: Vec<&str> = r.iter().map(|row| row.spec.name).collect();
            assert_eq!(
                names,
                [
                    "kv_k", "kv_v", "kv_len", "swa_k", "swa_v", "global_k_sconv", "global_v_sconv",
                    "swa_k_sconv", "swa_v_sconv", "attn_sconv", "mlp_sconv",
                ],
                "{ctx}"
            );
            for (i, row) in r.iter().enumerate() {
                let want = if paged && i < 2 { BufBacking::Reserve } else { BufBacking::Device };
                assert_eq!(row.backing, want, "{ctx}: {}", row.spec.name);
                assert!(row.index.is_none(), "{ctx}");
            }
            // the plan's own arithmetic is the table's committed bytes
            assert_eq!(table.total(BufBacking::Device).unwrap(), plan.device_bytes(), "{ctx}");
            assert_eq!(table.committed().unwrap(), plan.device_bytes(), "{ctx}");
            if paged {
                assert!(table.total(BufBacking::Reserve).unwrap() >= 2 * g, "{ctx}");
                // one slot's global rows, as #113 clamps with
                assert!(plan.kv_fresh(0) > 0, "{ctx}");
                assert!(plan.kv_fresh(plan.max_len) >= plan.kv_fresh(0), "{ctx}");
            } else {
                assert_eq!(table.total(BufBacking::Reserve).unwrap(), 0, "{ctx}");
                assert_eq!(plan.kv_fresh(0), 0, "{ctx}");
            }
            // the layout `build` checks against the pool (a reservation is at least one page)
            let kv_bytes = plan.num_global_visits * slots * plan.kv_slice;
            assert_eq!(r[0].spec.bytes, if paged { kv_bytes.max(g) } else { kv_bytes }, "{ctx}");
            assert_eq!(r[2].spec.bytes, plan.num_global_visits * slots * 4, "{ctx}");
            assert_eq!(r[3].spec.bytes, plan.num_swa_visits * slots * plan.swa_kv_slice, "{ctx}");
            assert_eq!(r[9].spec.bytes, plan.num_visits * slots * plan.hidden_sconv_slice, "{ctx}");
        }
        // the pure plan refuses what `new` refuses: an unsupported KV dtype,
        // and a paged plan whose granularity is 0 (#113's GPU-free caller)
        let e = Inkling2StatePlan::with_granularity(&cfg, 2, 256, false, KvDtype::Nvfp4, 1)
            .expect_err("nvfp4 must be refused");
        assert!(e.contains("bf16 and fp8"), "{e}");
        let e = Inkling2StatePlan::with_granularity(&cfg, 2, 4096, true, KvDtype::Bf16, 0)
            .expect_err("a paged plan with no granularity must be refused");
        assert!(e.contains("virtual memory API"), "{e}");
        // a dense plan never reads the granularity
        Inkling2StatePlan::with_granularity(&cfg, 2, 256, false, KvDtype::Bf16, 0)
            .expect("a dense plan has no granularity to check");
    }

    #[test]
    fn moed_max_t_refuses_only_the_values_that_split_a_verify_batch() {
        assert_eq!(MOED_DEFAULT_MAX_T, crate::ROW_INVARIANT_MAX_T);
        for ok in [0, MOED_DEFAULT_MAX_T, 32] {
            assert!(moed_max_t_check(ok).is_ok(), "{ok}");
        }
        for bad in [1, 8, MOED_DEFAULT_MAX_T - 1] {
            let e = moed_max_t_check(bad).unwrap_err();
            assert!(e.contains(&format!("moed-max-t={bad}")), "{e}");
        }
    }
}

#[cfg(test)]
mod bufspec_c4_tests {
    //! CPU only: the Inkling verify record, vision output and prompt logits.
    use super::*;

    /// The packed record, its snapshot and the descriptor array, each with the
    /// 256-byte floor, in allocation order.
    #[test]
    fn bufspec_inkling2_verify_sconv_table() {
        for (packed, snap, desc) in [(4096usize, 1024usize, 512usize), (0, 0, 0)] {
            let ctx = format!("packed={packed} snap={snap} desc={desc}");
            let table = VerifySconvRec::specs(packed, snap, desc);
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            let rows = table.rows();
            assert_eq!(rows.len(), 3, "{ctx}");
            assert_eq!(rows[0].key(), ("packed", None), "{ctx}");
            assert_eq!(rows[1].key(), ("snap_buf", None), "{ctx}");
            assert_eq!(rows[2].key(), ("desc", None), "{ctx}");
            assert_eq!(rows[0].spec.bytes, packed.max(256), "{ctx}");
            assert_eq!(rows[1].spec.bytes, snap.max(256), "{ctx}");
            assert_eq!(rows[2].spec.bytes, desc.max(256), "{ctx}");
            assert_eq!(
                table.total(BufBacking::Device).unwrap(),
                packed.max(256) + snap.max(256) + desc.max(256),
                "{ctx}"
            );
        }
    }

    /// The vision output buffer is one row at its initial size and at every
    /// growth.
    #[test]
    fn bufspec_inkling2_vision_out_row() {
        for bytes in [0usize, 64, 4096] {
            let table = vision_out_specs(bytes);
            table.validate().unwrap();
            assert_eq!(table.rows().len(), 1);
            assert_eq!(table.rows()[0].spec.bytes, bytes.max(256));
        }
    }

    /// The lazily allocated prompt logits: a bf16 input, the i32 row index and
    /// the unpadded fp32 output.
    #[test]
    fn bufspec_inkling2_prompt_logits_table() {
        for (h, v) in [(64usize, 100usize), (2048, 248320)] {
            let ctx = format!("h={h} v={v}");
            let table = prompt_logits_specs(h, v);
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            let rows = table.rows();
            assert_eq!(rows.len(), 3, "{ctx}");
            assert_eq!(rows[0].spec.bytes, EXTRA_LOGITS_ROWS * h * 2, "{ctx}");
            assert_eq!(rows[1].spec.bytes, EXTRA_LOGITS_ROWS * 4, "{ctx}");
            assert_eq!(rows[2].spec.bytes, EXTRA_LOGITS_ROWS * v * 4, "{ctx}");
            assert_eq!(
                table.total(BufBacking::Device).unwrap(),
                EXTRA_LOGITS_ROWS * (h * 2 + 4 + v * 4),
                "{ctx}"
            );
        }
    }
}
