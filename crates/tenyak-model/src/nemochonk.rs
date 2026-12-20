//! NemoChonk's Mistral params and consolidated checkpoint layout.

use std::path::Path;
pub(crate) mod layout;
pub use layout::NemoInventory;

use serde_json::{json, Value};

use crate::config::{ArchConfig, CommonTextConfig, ModelArch, ModelConfig, QuantScheme, VisionArchConfig};
use tenyak_cuda::kernels::KvDtype;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoMixer {
    Gdp,
    Sparse,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoFfn {
    Dense(usize),
    Moe,
}

#[derive(Debug, Clone)]
pub struct NemoBlock {
    pub sublayer: usize,
    pub mixer: NemoMixer,
    pub ffn: Option<NemoFfn>,
}

#[derive(Debug, Clone)]
pub struct NemoConfig {
    pub hidden: usize,
    pub dense: usize,
    pub vocab: usize,
    pub experts: usize,
    pub expert_topk: usize,
    pub expert_hidden: usize,
    pub expert_latent: usize,
    pub index_topk: usize,
    pub blocks: Vec<NemoBlock>,
    pub mtp_layers: usize,
    pub mtp_depth: usize,
    pub vision_layers: usize,
    pub max_context: usize,
}

impl NemoConfig {
    pub const GDP_HEADS: usize = 24;
    pub const GDP_K: usize = 128;
    pub const GDP_V: usize = 64;
    pub const GDP_UPDATES: usize = 3;
    pub const CONV_KERNEL: usize = 4;
    pub const SPARSE_HEADS: usize = 16;
    pub const SPARSE_DIM: usize = 256;
    pub const INDEX_HEADS: usize = 4;
    pub const INDEX_DIM: usize = 128;
    pub const STREAMS: usize = 3;
    pub const CONV_CHANNELS: usize =
        Self::GDP_HEADS * (Self::GDP_K + Self::GDP_UPDATES * (Self::GDP_K + Self::GDP_V));

    pub fn attention_layers(&self) -> impl Iterator<Item = usize> + '_ {
        self.blocks
            .iter()
            .enumerate()
            .filter_map(|(i, b)| (b.mixer == NemoMixer::Sparse).then_some(i))
    }

    pub fn kv_row_bytes(dtype: KvDtype) -> usize {
        match dtype {
            KvDtype::Fp8 => 2 * Self::SPARSE_DIM + 4 * size_of::<f32>(),
            KvDtype::Bf16 => 2 * Self::SPARSE_DIM * 2,
            KvDtype::Nvfp4 => unreachable!("NemoChonk validates KV dtype before planning"),
        }
    }

    pub const INDEX_ROW_BYTES: usize = Self::INDEX_DIM + size_of::<f32>();
    pub const GDP_STATE_BYTES: usize =
        Self::GDP_HEADS * Self::GDP_K * Self::GDP_V * size_of::<f32>();
    pub const CONV_STATE_BYTES: usize = (Self::CONV_KERNEL - 1) * Self::CONV_CHANNELS * 2;

    pub(crate) fn from_params(path: &Path, p: &Value) -> Result<ModelConfig, String> {
        let fail = |s: String| format!("{}: {s}", path.display());
        // These parameters change the computation or the checkpoint representation.
        for (key, want) in [
            ("/nope", json!("nope")),
            ("/tied_embeddings", json!(false)),
            ("/ragged_attention", Value::Null),
            ("/softmax_tanh_gating", Value::Null),
            ("/llama_4_scaling", Value::Null),
            ("/q_lora_rank", Value::Null),
            ("/qk_rope_head_dim", Value::Null),
            ("/qk_nope_head_dim", Value::Null),
            ("/kv_lora_rank", Value::Null),
            ("/v_head_dim", Value::Null),
            ("/ssmax_scaling", json!(false)),
            ("/lerope", json!(false)),
            ("/yarn", Value::Null),
            ("/kv_sharing", Value::Null),
            ("/n_heads", json!(Self::SPARSE_HEADS)),
            ("/head_dim", json!(Self::SPARSE_DIM)),
            ("/n_kv_heads", json!(1)),
            ("/norm_eps", json!(1e-5)),
            ("/norm_type", Value::Null),
            ("/layer_naming_convention", json!("megatron")),
            ("/ffn_type", json!("squared_relu")),
            ("/squared_relu_tanh_clamp_scale", json!(16.0)),
            ("/unemb_logits_in_fp32", json!(true)),
            ("/residual/residual_discount", Value::Null),
            (
                "/residual/wide_residual/num_residuals",
                json!(Self::STREAMS),
            ),
            ("/residual/wide_residual/wide_embedding", json!(false)),
            ("/residual/wide_residual/retention/max_forget", json!(0.1)),
            ("/dsa/n_heads", json!(Self::INDEX_HEADS)),
            ("/dsa/head_dim", json!(Self::INDEX_DIM)),
            ("/dsa/rope_head_dim", json!(0)),
            ("/dsa/match_nope", json!(true)),
            ("/dsa/ssmax_scaling", json!(false)),
            ("/dsa/norm_eps", json!(1e-6)),
            ("/dsa/fp8_indexer", json!(true)),
            ("/dsa/fp8_kv_cache", json!(true)),
            ("/gdp/n_qk_heads", json!(Self::GDP_HEADS)),
            ("/gdp/n_v_heads", json!(Self::GDP_HEADS)),
            ("/gdp/qk_head_dim", json!(Self::GDP_K)),
            ("/gdp/v_head_dim", json!(Self::GDP_V)),
            ("/gdp/conv_kernel_size", json!(Self::CONV_KERNEL)),
            ("/gdp/num_householder", json!(Self::GDP_UPDATES)),
            ("/gdp/output_gate", json!("mamba2")),
            ("/gdp/decay/activation", json!("softplus")),
            ("/gdp/decay/lower_bound", Value::Null),
            ("/moe/expert_parallel", json!(1)),
            ("/moe/expert_model_parallel", json!(1)),
            ("/moe/route_every_n", json!(1)),
            ("/moe/first_k_dense_replace", json!(0)),
            ("/moe/num_expert_groups", json!(1)),
            ("/moe/num_expert_groups_per_tok", json!(1)),
            ("/moe/routed_scale", json!(3.16)),
            ("/moe/num_shared_experts", json!(1)),
            ("/moe/expert_latent_rms_norm", json!(true)),
            ("/moe/shortcut_moe_pos1", json!(true)),
            ("/moe/experts_fake_quant", json!("mxfp4")),
            ("/moe/renorm_strategy", json!("NORMALIZED_SIGMOID")),
            ("/moe/use_load_balancing_bias", json!(true)),
            ("/moe/router_bias_space", json!("score")),
            ("/converted/PackMxfp4RoutedExperts", json!(true)),
            (
                "/quantization",
                json!({
                    "qscheme_act": "BLOCK", "qscheme_weight": "BLOCK",
                    "qformat_act": "fp8_e4m3", "qformat_weight": "fp8_e4m3", "qdynamic_act": true,
                    "use_ue8m0_for_qscales": true, "block_size_out": 1, "block_size_in": 32,
                    "quantize_kv_a": false, "quantize_attn_projections": true,
                    "quantize_indexer_q_projection": true
                }),
            ),
        ] {
            let got = p.pointer(key).unwrap_or(&Value::Null);
            if *got != want {
                return Err(fail(format!("NemoChonk {key} must be {want} (got {got})")));
            }
        }
        for key in [
            "/residual_in_fp32",
            "/residual/residual_in_fp32",
            "/residual/wide_residual/residual_in_fp32",
        ] {
            if p.pointer(key)
                .is_some_and(|v| !v.is_null() && v != &json!(false))
            {
                return Err(fail(format!("NemoChonk {key} must be false")));
            }
        }

        let number = |key: &str| {
            p.pointer(key)
                .and_then(Value::as_u64)
                .and_then(|v| usize::try_from(v).ok())
                .filter(|v| (1..=1_048_576).contains(v))
                .ok_or_else(|| {
                    fail(format!(
                        "NemoChonk {key} requires a positive integer up to 1048576"
                    ))
                })
        };
        let pattern = p["hybrid_layer_pattern"]
            .as_str()
            .ok_or_else(|| fail("missing hybrid_layer_pattern".into()))?;
        let sharing = p["dsa"]["sharing"]
            .as_str()
            .unwrap_or("")
            .split(',')
            .collect::<Vec<_>>();
        if pattern.len() != number("/n_layers")? || sharing.len() != pattern.len() {
            return Err(fail(
                "NemoChonk needs one hybrid pattern and DSA sharing entry per sublayer".into(),
            ));
        }
        let mut blocks = Vec::<NemoBlock>::new();
        for (i, c) in pattern.bytes().enumerate() {
            let is_sparse = c == b'*';
            if sharing[i] != if is_sparse { "full" } else { "off" } {
                return Err(fail(format!(
                    "NemoChonk unsupported DSA sharing at sublayer {i}"
                )));
            }
            if matches!(c, b'M' | b'*') {
                let mixer = if is_sparse {
                    NemoMixer::Sparse
                } else {
                    NemoMixer::Gdp
                };
                blocks.push(NemoBlock {
                    sublayer: i,
                    mixer,
                    ffn: None,
                });
            } else {
                let block = blocks
                    .last_mut()
                    .filter(|b| b.ffn.is_none())
                    .ok_or_else(|| {
                        fail(format!(
                            "NemoChonk FFN at sublayer {i} has no preceding mixer"
                        ))
                    })?;
                block.ffn = Some(match c {
                    b'-' => NemoFfn::Dense(i),
                    b'E' => NemoFfn::Moe,
                    _ => {
                        return Err(fail(format!(
                            "NemoChonk unknown sublayer {i}: {:?}",
                            char::from(c)
                        )))
                    }
                });
            }
        }
        let mtp_layers = if p["mtp"].is_null() {
            0
        } else {
            number("/mtp/n_layers")?
        };
        if mtp_layers > 1 || (mtp_layers == 1 && p["mtp"]["norm_strategy"] != "megatron") {
            return Err(fail(
                "NemoChonk supports planning one MTP layer with megatron norm".into(),
            ));
        }
        let mtp_depth = if mtp_layers == 0 {
            0
        } else {
            let depth = number("/mtp/depth")?;
            if depth > 3 {
                return Err(fail(
                    "NemoChonk supports an MTP depth of 1, 2 or 3".into(),
                ));
            }
            for (key, want) in [
                ("/mtp/nope", json!("nope")),
                ("/mtp/is_moe", json!(true)),
                ("/mtp/shortcut_moe", json!(true)),
                ("/mtp/dsa/sharing", Value::Null),
                ("/mtp/dsa/fp8_indexer", json!(true)),
                ("/mtp/dsa/rope_head_dim", json!(0)),
                ("/mtp/dsa/match_nope", json!(true)),
                ("/mtp/dsa/ssmax_scaling", json!(false)),
                ("/mtp/dsa/norm_eps", json!(1e-6)),
                ("/mtp/dsa/n_heads", json!(Self::INDEX_HEADS)),
                ("/mtp/dsa/head_dim", json!(Self::INDEX_DIM)),
            ] {
                let got = p.pointer(key).unwrap_or(&Value::Null);
                if *got != want {
                    return Err(fail(format!(
                        "NemoChonk {key} must be {want} (got {got})"
                    )));
                }
            }
            if p.pointer("/mtp/dsa/topk") != Some(&json!(number("/dsa/topk")?)) {
                return Err(fail("NemoChonk MTP top-k must match the trunk".into()));
            }
            depth
        };
        let cfg = Self {
            hidden: number("/dim")?,
            dense: number("/hidden_dim")?,
            vocab: number("/vocab_size")?,
            experts: number("/moe/num_experts")?,
            expert_topk: number("/moe/num_experts_per_tok")?,
            expert_hidden: number("/moe/expert_hidden_dim")?,
            expert_latent: number("/moe/expert_latent_dim")?,
            index_topk: number("/dsa/topk")?,
            blocks,
            mtp_layers,
            mtp_depth,
            vision_layers: if p["vision_encoder"].is_null() {
                0
            } else {
                number("/vision_encoder/num_hidden_layers")?
            },
            max_context: number("/max_position_embeddings")?,
        };
        if cfg.index_topk > 2048 {
            return Err(fail("NemoChonk supports indexer top-k up to 2048".into()));
        }
        if cfg.experts > 1024 {
            return Err(fail(
                "NemoChonk supports at most 1024 experts (the decode grouping kernel)"
                    .into(),
            ));
        }
        if cfg.expert_topk > cfg.experts {
            return Err(fail(
                "NemoChonk top-k must be within the expert count".into(),
            ));
        }
        if [cfg.hidden, cfg.dense, cfg.expert_hidden, cfg.expert_latent]
            .iter()
            .any(|n| n % 128 != 0)
        {
            return Err(fail(
                "NemoChonk requires 128-aligned matrix dimensions for the tensor-core kernels"
                    .into(),
            ));
        }
        let (vision, image_token_id, image_break_token_id, image_end_token_id) =
            if p["vision_encoder"].is_null() {
                (None, None, None, None)
            } else {
                let mut vc: crate::config::NemoVisionConfig =
                    serde_json::from_value(p["vision_encoder"].clone())
                        .map_err(|e| fail(format!("vision_encoder: {e}")))?;
                vc.text_hidden_size = cfg.hidden;
                vc.validate().map_err(fail)?;
                if vc.num_hidden_layers != cfg.vision_layers {
                    return Err(fail("NemoChonk vision_encoder layer count mismatch".into()));
                }
                let ids = (
                    Some(vc.image_token_id),
                    Some(vc.image_break_token_id),
                    Some(vc.image_end_token_id),
                );
                (Some(VisionArchConfig::Nemo(vc)), ids.0, ids.1, ids.2)
            };
        Ok(ModelConfig {
            common: CommonTextConfig {
                arch: ModelArch::NemoChonk,
                hidden_size: cfg.hidden,
                num_hidden_layers: cfg.blocks.len(),
                embed_vocab_size: cfg.vocab,
                unpadded_vocab_size: cfg.vocab,
                rms_norm_eps: 1e-5,
                max_position_embeddings: Some(cfg.max_context),
                tie_word_embeddings: false,
                eos_token_ids: vec![2],
            },
            arch: ArchConfig::NemoChonk(Box::new(cfg)),
            quant: QuantScheme::NemoChonk,
            vision,
            mtp: None,
            image_token_id,
            image_break_token_id,
            image_end_token_id,
            video_token_id: None,
        })
    }
}
