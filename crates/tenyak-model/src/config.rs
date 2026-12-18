//! Multi-model config parsing (`qwen4_moe` and `inkling2_loop`) and
//! quantization config validation (`config.json` / `hf_quant_config.json`).
//!
//! Field names and defaults follow `configuration_qwen4_moe.py` and
//! `configuration_inkling2_loop.py` from transformers.

use std::collections::HashSet;
use std::path::Path;

use serde::Deserialize;
use tenyak_cuda::kernels::KvDtype;
use tenyak_tokenizer::{ChatFormat, Tokenizer, TokenizerError};

fn d_theta() -> f64 {
    10_000_000.0
}
fn d_one() -> f64 {
    1.0
}
fn d_true() -> bool {
    true
}
fn d_eps() -> f32 {
    1e-6
}
fn d_silu() -> String {
    "silu".to_string()
}
fn d_one_usize() -> usize {
    1
}
fn d_four() -> usize {
    4
}
fn d_three() -> usize {
    3
}
fn d_eight() -> usize {
    8
}
fn d_budget() -> usize {
    2048
}
fn d_ngram_base() -> usize {
    20_000_000
}
fn d_div() -> usize {
    128
}
fn d_split() -> usize {
    512
}
fn d_seed() -> u64 {
    1234
}
fn d_indexer_head_dim() -> usize {
    256
}
fn d_gelu_tanh() -> String {
    "gelu_pytorch_tanh".to_string()
}
fn d_vision_theta() -> f64 {
    10_000.0
}
fn d_two() -> usize {
    2
}
fn d_sigmoid() -> String {
    "sigmoid".to_string()
}
fn d_gelu() -> String {
    "gelu".to_string()
}
fn d_four_f64() -> f64 {
    4.0
}
fn d_ink_hidden() -> usize {
    2304
}
fn d_ink_layers() -> usize {
    24
}
fn d_ink_vocab() -> usize {
    201_024
}
fn d_ink_unpadded_vocab() -> usize {
    200_058
}
fn d_ink_heads() -> usize {
    24
}
fn d_ink_kv_heads() -> usize {
    8
}
fn d_ink_head_dim() -> usize {
    128
}
fn d_ink_d_rel() -> usize {
    16
}
fn d_ink_rel_extent() -> usize {
    1024
}
fn d_ink_log_floor() -> usize {
    8192
}
fn d_ink_log_alpha() -> f64 {
    0.1
}
fn d_ink_qk_clip() -> f64 {
    22.627416997969522
}
fn d_ink_rel_clip() -> f64 {
    8.0
}
fn d_ink_final_softcap() -> f32 {
    30.0
}
fn d_ink_swa_window() -> usize {
    1024
}
fn d_ink_res_block() -> usize {
    6
}
fn d_ink_experts() -> usize {
    128
}
fn d_ink_inter() -> usize {
    1152
}
fn d_ink_gate_softcap() -> f32 {
    4.0
}
fn d_ink_up_softcap() -> f32 {
    25.0
}
fn d_ink_route_scale() -> f32 {
    8.0
}
fn d_ink_core_start() -> usize {
    6
}
fn d_ink_core_end() -> usize {
    18
}
fn d_ink_num_passes() -> usize {
    3
}
fn d_ink_gate_rank() -> usize {
    64
}
fn d_ink_patch_size() -> usize {
    20
}
fn d_ink_proj_hidden() -> usize {
    4096
}
fn d_ink_posemb_grid() -> usize {
    32
}
fn d_ink_vision_eps() -> f32 {
    1e-5
}
fn d_ink_layer_scale() -> f64 {
    0.1
}
fn d_ink_mtp_theta() -> f64 {
    1_000_000.0
}
fn d_ink_markov_rank() -> usize {
    256
}
fn d_ink_markov_type() -> String {
    "rnn_hidden".to_string()
}

#[derive(Debug, Clone, Deserialize)]
pub struct RopeParams {
    #[serde(default = "d_theta")]
    pub rope_theta: f64,
    #[serde(default = "d_one")]
    pub partial_rotary_factor: f64,
    #[serde(default)]
    pub mrope_section: Option<Vec<usize>>,
    #[serde(default)]
    pub mrope_interleaved: bool,
    #[serde(default)]
    pub rope_type: Option<String>,
}

impl Default for RopeParams {
    fn default() -> Self {
        Self {
            rope_theta: d_theta(),
            partial_rotary_factor: d_one(),
            mrope_section: None,
            mrope_interleaved: false,
            rope_type: None,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct TextConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub layer_types: Vec<String>,

    #[serde(default)]
    pub head_dim: Option<usize>,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub attention_bias: bool,

    // Gated DeltaNet
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_key_head_dim: usize,
    pub linear_value_head_dim: usize,
    pub linear_conv_kernel_dim: usize,

    // MoE
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    #[serde(default = "d_true")]
    pub norm_topk_prob: bool,

    // hyper-connections
    #[serde(default = "d_four")]
    pub hc_count: usize,
    #[serde(default = "d_four")]
    pub hc_lowrank: usize,

    #[serde(default = "d_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "d_silu")]
    pub hidden_act: String,
    #[serde(default)]
    pub output_gate_type: Option<String>,

    pub vocab_size: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,

    #[serde(default)]
    pub rope_parameters: RopeParams,

    // QSA indexer
    #[serde(default)]
    pub indexer_n_heads: Option<usize>,
    #[serde(default = "d_one_usize")]
    pub indexer_kv_heads: usize,
    #[serde(default = "d_indexer_head_dim")]
    pub indexer_head_dim: usize,
    #[serde(default = "d_budget")]
    pub indexer_budget: usize,
    #[serde(default = "d_four")]
    pub indexer_compress_ratio: usize,

    // PLE / n-gram embedding
    #[serde(default)]
    pub ple_layer_ids: Vec<usize>,
    #[serde(default)]
    pub ple_embed_dim: Option<usize>,
    #[serde(default = "d_four")]
    pub ple_conv_kernel_size: usize,
    #[serde(default = "d_three")]
    pub ngram_size: usize,
    #[serde(default = "d_eight")]
    pub heads_per_ngram: usize,
    #[serde(default = "d_ngram_base")]
    pub ngram_vocab_size_base: usize,
    #[serde(default = "d_div")]
    pub make_ngram_vocab_size_divisible_by: usize,
    #[serde(default = "d_split")]
    pub split_ngram_parts: usize,
    #[serde(default = "d_seed")]
    pub seed: u64,

    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    pub bos_token_id: Option<u64>,
    #[serde(default)]
    pub mtp_num_hidden_layers: Option<usize>,
}

impl TextConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim.unwrap_or(self.hidden_size / self.num_attention_heads)
    }

    /// Rotary dims actually rotated (partial RoPE).
    pub fn rotary_dim(&self) -> usize {
        (self.head_dim() as f64 * self.rope_parameters.partial_rotary_factor) as usize
    }

    /// True for the sparse-attention layers.
    ///
    /// The released `config.json` spells these `"full_attention"`; upstream
    /// rewrites them to `"indexed_attention"` when the config is loaded (and
    /// `save_pretrained` writes that back), so both must be accepted.
    pub fn is_full_attention(&self, layer: usize) -> bool {
        matches!(
            self.layer_types[layer].as_str(),
            "full_attention" | "indexed_attention"
        )
    }

    pub fn ple_embed_dim(&self) -> usize {
        self.ple_embed_dim.unwrap_or(self.hidden_size)
    }

    /// Total hashed n-gram heads: one group of `heads_per_ngram` per n-gram
    /// order from 2..=ngram_size.
    pub fn ngram_heads(&self) -> usize {
        (self.ngram_size - 1) * self.heads_per_ngram
    }

    /// Dim of one n-gram embedding row.
    pub fn ngram_head_dim(&self) -> usize {
        self.ple_embed_dim() / self.ngram_heads()
    }

    /// Index into the PLE module list for a decoder layer, if it has one.
    /// `ple_layer_ids` is 1-based.
    pub fn ple_index_for_layer(&self, layer: usize) -> Option<usize> {
        self.ple_layer_ids.iter().position(|&id| id == layer + 1)
    }

    pub fn output_gate(&self) -> &str {
        self.output_gate_type.as_deref().unwrap_or(&self.hidden_act)
    }

    pub fn eos_token_id(&self) -> Option<u64> {
        match &self.eos_token_id {
            Some(serde_json::Value::Number(n)) => n.as_u64(),
            Some(serde_json::Value::Array(a)) => a.first().and_then(|v| v.as_u64()),
            _ => None,
        }
    }

    pub fn has_qsa(&self) -> bool {
        self.indexer_n_heads.is_some()
    }

    /// Bytes of KV cache per token, counting only the sparse-attention layers
    /// (the Gated DeltaNet layers keep a fixed-size state instead).
    pub fn kv_bytes_per_token(&self) -> usize {
        let full = (0..self.num_hidden_layers)
            .filter(|&l| self.is_full_attention(l))
            .count();
        let k = self.num_key_value_heads;
        let v = self.num_key_value_heads;
        let hd = self.head_dim();
        let attn = full * (k + v) * hd * 2; // bf16
        let indexer = if self.has_qsa() {
            // pooled indexer keys: one per compression group
            full * self.indexer_head_dim * 2 / self.indexer_compress_ratio.max(1)
        } else {
            0
        };
        attn + indexer
    }

    /// Fixed per-sequence state bytes (fp32 DeltaNet recurrence + conv state).
    pub fn state_bytes_per_seq(&self) -> usize {
        let linear = (0..self.num_hidden_layers)
            .filter(|&l| !self.is_full_attention(l))
            .count();
        let rec = self.linear_num_value_heads
            * self.linear_key_head_dim
            * self.linear_value_head_dim
            * 4;
        let conv_dim = self.linear_key_head_dim * self.linear_num_key_heads * 2
            + self.linear_value_head_dim * self.linear_num_value_heads;
        let conv = conv_dim * (self.linear_conv_kernel_dim - 1) * 2;
        linear * (rec + conv)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub out_hidden_size: usize,
    #[serde(default)]
    pub num_position_embeddings: Option<usize>,
    #[serde(default)]
    pub in_channels: Option<usize>,
    /// The MLP's activation; upstream's default is the tanh approximation of
    /// GELU (`gelu_pytorch_tanh`).  The merger's activation is always the exact
    /// `nn.GELU()`.
    #[serde(default = "d_gelu_tanh")]
    pub hidden_act: String,
    /// Axial RoPE parameters.  Upstream standardises a missing
    /// `rope_parameters` to `{"rope_theta": 10000.0, "rope_type": "axial"}`.
    #[serde(default)]
    pub rope_parameters: Option<VisionRopeParams>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct VisionRopeParams {
    #[serde(default = "d_vision_theta")]
    pub rope_theta: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub architectures: Vec<String>,
    pub text_config: TextConfig,
    #[serde(default)]
    pub vision_config: Option<VisionConfig>,
    #[serde(default)]
    pub image_token_id: Option<u64>,
    #[serde(default)]
    pub video_token_id: Option<u64>,
    #[serde(default)]
    pub vision_start_token_id: Option<u64>,
    #[serde(default)]
    pub vision_end_token_id: Option<u64>,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Present on a quantised checkpoint.  [`Config::load`] rejects any
    /// scheme the engine does not implement, so a checkpoint is never run with
    /// its weights misread.
    #[serde(default)]
    pub quantization_config: Option<QuantConfig>,
}

/// `config.json`'s `quantization_config`, as transformers'
/// `FineGrainedFP8Config` writes it.
#[derive(Debug, Clone, Deserialize)]
pub struct QuantConfig {
    pub quant_method: String,
    #[serde(default)]
    pub fmt: Option<String>,
    #[serde(default)]
    pub weight_block_size: Option<Vec<usize>>,
    #[serde(default)]
    pub activation_scheme: Option<String>,
    #[serde(default)]
    pub weight_per_tensor: Option<bool>,
    #[serde(default)]
    pub scale_fmt: Option<String>,
    #[serde(default)]
    pub modules_to_not_convert: Option<Vec<String>>,
    #[serde(default)]
    pub modules_to_convert: Option<Vec<String>>,
}

/// The FP8 weight block the kernels implement.
pub const FP8_BLOCK: usize = 128;

impl QuantConfig {
    /// Whether the engine implements this scheme.
    ///
    /// Supported: `fp8` with E4M3 weights and fp32 `weight_scale_inv` per
    /// 128x128 block (DeepSeek-V3 style, `Qwen/Qwen4-35B-A3B-FP8`).  Weights
    /// are dequantised in the kernels to `bf16(q * scale)`, the value
    /// transformers' `Fp8Dequantize` gives them, and multiplied with bf16
    /// activations; activations are never quantised, so
    /// `activation_scheme: dynamic` (per-token FP8 activations in upstream's
    /// FP8 GEMMs, a speed device) is accepted and not reproduced.  Which
    /// tensors are FP8 is read from the checkpoint's dtypes, not from the
    /// module lists.
    pub fn validate(&self) -> Result<(), String> {
        match self.quant_method.as_str() {
            "fp8" => {
                if let Some(f) = &self.fmt {
                    if f != "e4m3" {
                        return Err(format!("fp8 fmt {f:?} is not supported (only e4m3)"));
                    }
                }
                if self.weight_per_tensor == Some(true) {
                    return Err("per-tensor FP8 weight scales are not supported".into());
                }
                match self.weight_block_size.as_deref() {
                    Some([a, b]) if *a == FP8_BLOCK && *b == FP8_BLOCK => {}
                    other => {
                        return Err(format!(
                            "fp8 weight_block_size {other:?} is not supported (only [128, 128])"
                        ))
                    }
                }
                if let Some(f) = &self.scale_fmt {
                    if f != "float" {
                        return Err(format!("fp8 scale_fmt {f:?} is not supported (only fp32 scales)"));
                    }
                }
                if let Some(a) = &self.activation_scheme {
                    if a != "dynamic" {
                        return Err(format!("fp8 activation_scheme {a:?} is not supported"));
                    }
                }
                Ok(())
            }
            m => Err(format!("quantization method {m:?} is not supported")),
        }
    }
}

impl Config {
    pub fn load(dir: &std::path::Path) -> Result<Self, String> {
        let p = dir.join("config.json");
        let s = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let root: serde_json::Value =
            serde_json::from_str(&s).map_err(|e| format!("{}: {e}", p.display()))?;
        checkpoint_quant(dir, &root, ModelArch::Qwen4Moe)?;
        serde_json::from_str(&s).map_err(|e| format!("{}: {e}", p.display()))
    }

    /// A short name for the weight format, for logs and `/v1/models`.
    pub fn weight_format(&self) -> &'static str {
        match &self.quantization_config {
            Some(q) if q.quant_method == "fp8" => "fp8-e4m3-block128",
            Some(_) => "quantized",
            None => "bf16",
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-model configuration (Qwen4Moe + Inkling2Loop)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelArch {
    Qwen4Moe,
    Inkling2Loop,
    Qwen3Dense,
}

/// A speculative drafter family a model can load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DrafterKind {
    Mtp,
    Dflash2,
    Dspark,
}

/// What a model architecture supports. Pure, allocation-free and derived from
/// the architecture alone; loaded heads, processor availability and active
/// options stay independent checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelCaps {
    pub name: &'static str,
    /// The `quant_method`s this architecture loads, besides unquantised weights.
    pub quant_methods: &'static [&'static str],
    /// The chat format a tokenizer for this architecture has.
    pub chat_format: ChatFormat,
    pub prompt_lookup: bool,
    pub coded_weights: bool,
    pub qsa_indexer: bool,
    pub drafters: &'static [DrafterKind],
    pub vision: bool,
    pub video: bool,
    pub mrope: bool,
    pub kv_dtypes: &'static [KvDtype],
    pub uses_moed_threshold: bool,
}

const QWEN4_DRAFTERS: &[DrafterKind] = &[DrafterKind::Mtp, DrafterKind::Dflash2];
const INKLING2_DRAFTERS: &[DrafterKind] = &[DrafterKind::Dspark];
const QWEN3_DRAFTERS: &[DrafterKind] = &[];
const QWEN4_KV: &[KvDtype] = &[KvDtype::Bf16, KvDtype::Fp8, KvDtype::Nvfp4];
const INKLING2_KV: &[KvDtype] = &[KvDtype::Bf16, KvDtype::Fp8];
const QWEN3_KV: &[KvDtype] = &[KvDtype::Bf16];

impl ModelCaps {
    pub fn supports_drafter(&self, kind: DrafterKind) -> bool {
        self.drafters.contains(&kind)
    }

    pub fn supports_kv(&self, dtype: KvDtype) -> bool {
        self.kv_dtypes.contains(&dtype)
    }

    /// The refusal text for a KV format the model does not support.
    pub fn kv_refusal(&self, dtype: KvDtype) -> String {
        let mut names = String::new();
        for (i, d) in self.kv_dtypes.iter().enumerate() {
            if i > 0 {
                names.push_str(if i + 1 == self.kv_dtypes.len() { " and " } else { ", " });
            }
            names.push_str(d.name());
        }
        format!("{} supports {} KV caches (got {})", self.name, names, dtype.name())
    }
}

impl ModelArch {
    /// The one exhaustive capability table. Each architecture fills one row;
    /// feature sites query it instead of comparing `ModelArch`.
    pub const fn caps(self) -> ModelCaps {
        match self {
            ModelArch::Qwen4Moe => ModelCaps {
                name: "Qwen4",
                quant_methods: &["fp8"],
                chat_format: ChatFormat::Qwen4,
                prompt_lookup: true,
                coded_weights: true,
                qsa_indexer: true,
                drafters: QWEN4_DRAFTERS,
                vision: true,
                video: true,
                mrope: true,
                kv_dtypes: QWEN4_KV,
                uses_moed_threshold: false,
            },
            ModelArch::Inkling2Loop => ModelCaps {
                name: "Inkling2",
                quant_methods: &["inkling2"],
                chat_format: ChatFormat::Inkling2,
                prompt_lookup: false,
                coded_weights: false,
                qsa_indexer: false,
                drafters: INKLING2_DRAFTERS,
                vision: true,
                video: false,
                mrope: false,
                kv_dtypes: INKLING2_KV,
                uses_moed_threshold: true,
            },
            ModelArch::Qwen3Dense => ModelCaps {
                name: "Qwen3",
                quant_methods: &[],
                chat_format: ChatFormat::Qwen3,
                prompt_lookup: false,
                coded_weights: false,
                qsa_indexer: false,
                drafters: QWEN3_DRAFTERS,
                vision: false,
                video: false,
                mrope: false,
                kv_dtypes: QWEN3_KV,
                uses_moed_threshold: false,
            },
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub struct Inkling2LoopConfig {
    #[serde(default = "d_ink_core_start")]
    pub core_start: usize,
    #[serde(default = "d_ink_core_end")]
    pub core_end: usize,
    #[serde(default = "d_ink_num_passes")]
    pub num_passes: usize,
    #[serde(default = "d_ink_gate_rank")]
    pub gate_rank: usize,
    #[serde(default)]
    pub is_varloop: bool,
}

impl Default for Inkling2LoopConfig {
    fn default() -> Self {
        Self {
            core_start: d_ink_core_start(),
            core_end: d_ink_core_end(),
            num_passes: d_ink_num_passes(),
            gate_rank: d_ink_gate_rank(),
            is_varloop: false,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Inkling2TextConfig {
    #[serde(default)]
    pub model_type: Option<String>,
    #[serde(default = "d_ink_hidden")]
    pub hidden_size: usize,
    #[serde(default = "d_ink_layers")]
    pub num_hidden_layers: usize,
    #[serde(default = "d_ink_vocab")]
    pub vocab_size: usize,
    #[serde(default)]
    pub unpadded_vocab_size: Option<usize>,
    #[serde(default = "d_ink_heads")]
    pub num_attention_heads: usize,
    #[serde(default = "d_ink_kv_heads")]
    pub num_key_value_heads: usize,
    #[serde(default = "d_ink_head_dim")]
    pub head_dim: usize,
    #[serde(default = "d_ink_d_rel")]
    pub d_rel: usize,
    #[serde(default = "d_ink_rel_extent")]
    pub rel_extent: usize,
    #[serde(default)]
    pub q_bias: bool,
    #[serde(default)]
    pub o_bias: bool,
    #[serde(default = "d_ink_log_floor")]
    pub log_scaling_n_floor: usize,
    #[serde(default = "d_ink_log_alpha")]
    pub log_scaling_alpha: f64,
    #[serde(default = "d_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "d_true")]
    pub use_value_norm_no_gamma: bool,
    #[serde(default = "d_ink_qk_clip")]
    pub qk_l2_clip_threshold: f64,
    #[serde(default = "d_ink_rel_clip")]
    pub rel_l2_clip_threshold: f64,
    #[serde(default)]
    pub local_layer_ids: Vec<usize>,
    #[serde(default)]
    pub layer_types: Vec<String>,
    #[serde(default = "d_four", alias = "conv_kernel_size")]
    pub sconv_kernel_size: usize,
    #[serde(default = "d_ink_final_softcap")]
    pub final_logit_softcapping: f32,
    #[serde(default = "d_ink_head_dim")]
    pub swa_head_dim: usize,
    #[serde(default = "d_ink_heads")]
    pub swa_num_attention_heads: usize,
    #[serde(default = "d_ink_kv_heads")]
    pub swa_num_key_value_heads: usize,
    #[serde(default = "d_ink_swa_window", alias = "sliding_window")]
    pub sliding_window_size: usize,
    #[serde(default = "d_ink_res_block")]
    pub n_layers_per_attn_res_block: usize,
    #[serde(default = "d_true")]
    pub attn_res_normalize_values: bool,
    #[serde(default = "d_ink_experts", alias = "num_local_experts")]
    pub n_routed_experts: usize,
    #[serde(default = "d_eight")]
    pub num_experts_per_tok: usize,
    #[serde(default)]
    pub n_shared_experts: usize,
    #[serde(default = "d_ink_inter", alias = "moe_intermediate_size")]
    pub intermediate_size: usize,
    #[serde(default = "d_ink_gate_softcap")]
    pub mlp_gate_softcap: f32,
    #[serde(default = "d_ink_up_softcap")]
    pub mlp_up_softcap: f32,
    #[serde(default = "d_ink_route_scale", alias = "routed_scaling_factor")]
    pub route_scale: f32,
    #[serde(default = "d_true")]
    pub use_gate_bias: bool,
    #[serde(default = "d_silu")]
    pub hidden_act: String,
    #[serde(default = "d_sigmoid")]
    pub scoring_func: String,
    #[serde(default = "d_four")]
    pub number_of_conv_states: usize,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub model_max_length: Option<usize>,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    pub bos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    pub pad_token_id: Option<serde_json::Value>,
    #[serde(default)]
    pub loop_config: Inkling2LoopConfig,
    #[serde(default)]
    pub loop_layer_index_start: Option<usize>,
    #[serde(default)]
    pub loop_layer_index_end: Option<usize>,
    #[serde(default)]
    pub loop_num_passes: Option<usize>,
    #[serde(default)]
    pub loop_gate_rank: Option<usize>,
}

impl Inkling2TextConfig {
    /// Effective unpadded vocabulary size, defaulting to `vocab_size` when omitted
    /// (or `200_058` if `vocab_size` was also omitted and normalized).
    pub fn unpadded_vocab_size(&self) -> usize {
        self.unpadded_vocab_size.unwrap_or(self.vocab_size)
    }

    fn normalize_and_validate(
        &mut self,
        has_nested_loop_config: bool,
        has_vocab_size: bool,
    ) -> Result<(), String> {
        if self.unpadded_vocab_size.is_none() {
            self.unpadded_vocab_size = Some(if has_vocab_size {
                self.vocab_size
            } else {
                d_ink_unpadded_vocab()
            });
        }
        let unpadded = self.unpadded_vocab_size();
        if self.vocab_size == 0 || unpadded == 0 || unpadded > self.vocab_size {
            return Err(format!(
                "inkling2 unpadded_vocab_size ({unpadded}) must satisfy 1 <= unpadded_vocab_size <= vocab_size ({})",
                self.vocab_size
            ));
        }
        if !has_nested_loop_config {
            if let Some(s) = self.loop_layer_index_start {
                self.loop_config.core_start = s;
            }
            if let Some(e) = self.loop_layer_index_end {
                self.loop_config.core_end = e;
            }
            if let Some(p) = self.loop_num_passes {
                self.loop_config.num_passes = p;
            }
            if let Some(r) = self.loop_gate_rank {
                self.loop_config.gate_rank = r;
            }
        }
        if self.max_position_embeddings.is_none() {
            self.max_position_embeddings = self.model_max_length.or(Some(1_048_576));
        }
        if self.num_hidden_layers == 0 {
            return Err("inkling2 num_hidden_layers must be > 0".into());
        }
        if self.loop_config.num_passes == 0 {
            return Err("inkling2 loop_config.num_passes must be >= 1".into());
        }
        if self.loop_config.core_start > self.loop_config.core_end
            || self.loop_config.core_end > self.num_hidden_layers
        {
            return Err(format!(
                "inkling2 loop range [{}..{}) exceeds num_hidden_layers {}",
                self.loop_config.core_start, self.loop_config.core_end, self.num_hidden_layers
            ));
        }
        if !self.layer_types.is_empty() && self.layer_types.len() != self.num_hidden_layers {
            return Err(format!(
                "inkling2 layer_types length {} != num_hidden_layers {}",
                self.layer_types.len(),
                self.num_hidden_layers
            ));
        }
        Ok(())
    }

    /// Total number of decoder layer visits in one forward pass, including
    /// repeated passes over `[core_start..core_end)`.
    pub fn total_num_hidden_layers(&self) -> usize {
        let loop_layers = self.loop_config.core_end.saturating_sub(self.loop_config.core_start);
        self.num_hidden_layers + self.loop_config.num_passes.saturating_sub(1) * loop_layers
    }

    /// Whether physical layer `phys_layer` uses global full attention (`hybrid`)
    /// rather than sliding-window attention (`hybrid_sliding`).
    pub fn is_global_layer(&self, phys_layer: usize) -> bool {
        if !self.layer_types.is_empty() {
            matches!(
                self.layer_types.get(phys_layer).map(String::as_str),
                Some("hybrid" | "full_attention")
            )
        } else if !self.local_layer_ids.is_empty() {
            !self.local_layer_ids.contains(&phys_layer)
        } else {
            (phys_layer + 1).is_multiple_of(self.n_layers_per_attn_res_block.max(1))
        }
    }

    /// Effective forward visit schedule: `(visit_idx, phys_layer, pass_idx)`.
    pub fn effective_visits(&self) -> Vec<(usize, usize, usize)> {
        let mut visits = Vec::with_capacity(self.total_num_hidden_layers());
        let start = self.loop_config.core_start;
        let end = self.loop_config.core_end;
        let mut visit_idx = 0usize;
        for phys in 0..start {
            visits.push((visit_idx, phys, 0));
            visit_idx += 1;
        }
        for pass_idx in 0..self.loop_config.num_passes {
            for phys in start..end {
                visits.push((visit_idx, phys, pass_idx));
                visit_idx += 1;
            }
        }
        for phys in end..self.num_hidden_layers {
            visits.push((visit_idx, phys, 0));
            visit_idx += 1;
        }
        visits
    }

    /// Bytes of paged global KV cache per token (bf16 K + V for global visits).
    pub fn kv_bytes_per_token(&self) -> usize {
        let global_visits = self
            .effective_visits()
            .into_iter()
            .filter(|&(_, phys, _)| self.is_global_layer(phys))
            .count();
        global_visits * self.num_key_value_heads * self.head_dim * 2 * 2
    }

    /// Fixed per-sequence running state bytes: SWA ring buffers (`sliding_window_size + 32`
    /// rows per local visit) plus 4 short-conv states per visit.
    pub fn state_bytes_per_seq(&self) -> usize {
        let swa_ring_rows = self.sliding_window_size + 32;
        let swa_row_bytes = self.swa_num_key_value_heads * self.swa_head_dim * 2 * 2;
        let conv_history = self.sconv_kernel_size.saturating_sub(1);
        let mut total = 0usize;
        for (_, phys, _) in self.effective_visits() {
            let kv_dim = if self.is_global_layer(phys) {
                self.num_key_value_heads * self.head_dim
            } else {
                total += swa_ring_rows * swa_row_bytes;
                self.swa_num_key_value_heads * self.swa_head_dim
            };
            let conv_channels = 2 * kv_dim + 2 * self.hidden_size;
            total += conv_channels * conv_history * 2;
        }
        total
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Inkling2VisionConfig {
    #[serde(default)]
    pub model_type: Option<String>,
    pub text_hidden_size: usize,
    #[serde(default = "d_two")]
    pub temporal_patch_size: usize,
    #[serde(default = "d_ink_patch_size", alias = "patch_size")]
    pub native_patch_size: usize,
    #[serde(default = "d_two", alias = "spatial_merge_size")]
    pub adapter_merge_size: usize,
    #[serde(default = "d_ink_proj_hidden")]
    pub projection_hidden_dim: usize,
    #[serde(default)]
    pub projector_bias: bool,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    #[serde(default = "d_four_f64")]
    pub mlp_ratio: f64,
    #[serde(default)]
    pub intermediate_size: Option<usize>,
    #[serde(default = "d_ink_posemb_grid")]
    pub posemb_grid_size: usize,
    #[serde(default = "d_ink_vision_eps")]
    pub layer_norm_eps: f32,
    #[serde(default = "d_ink_layer_scale")]
    pub layer_scale_init_value: f64,
    #[serde(default = "d_three")]
    pub num_channels: usize,
    #[serde(default = "d_gelu")]
    pub hidden_act: String,
}

impl Inkling2VisionConfig {
    pub fn intermediate_size(&self) -> usize {
        self.intermediate_size
            .unwrap_or((self.hidden_size as f64 * self.mlp_ratio) as usize)
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Inkling2MtpConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub q_bias: bool,
    #[serde(default)]
    pub o_bias: bool,
    #[serde(default = "d_eps")]
    pub rms_norm_eps: f32,
    #[serde(default = "d_ink_mtp_theta")]
    pub rope_theta: f64,
    #[serde(default)]
    pub local_layer_ids: Vec<usize>,
    #[serde(default = "d_ink_swa_window")]
    pub sliding_window_size: usize,
    #[serde(default = "d_eight")]
    pub block_size: usize,
    #[serde(default = "d_ink_markov_rank")]
    pub markov_rank: usize,
    #[serde(default = "d_ink_markov_type")]
    pub markov_head_type: String,
    #[serde(default)]
    pub target_layer_ids: Vec<usize>,
}

/// Activation quantization specification inside `hf_quant_config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inkling2ActQuant {
    pub format: String,
    pub block_size: usize,
    pub scale_dtype: String,
    #[serde(default)]
    pub rounding: Option<String>,
    #[serde(default)]
    pub amax_type: Option<String>,
    #[serde(default)]
    pub scale_selection_rule: Option<String>,
}

/// A parameter group in `hf_quant_config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inkling2ParameterGroup {
    pub compute_dtype: String,
    pub output_dtype: String,
    #[serde(default)]
    pub fwd_output_dtype: Option<String>,
    #[serde(default)]
    pub required_activation_quantization: Option<Inkling2ActQuant>,
    pub tensors: Vec<String>,
    #[serde(default)]
    pub weight_block_shape: Vec<usize>,
    #[serde(default)]
    pub weight_scale_format: Option<String>,
    #[serde(default)]
    pub weight_transform: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inkling2QuantSection {
    pub parameter_groups: Vec<Inkling2ParameterGroup>,
}

/// Inkling-2 mixed-precision quantization config parsed from `hf_quant_config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inkling2QuantConfig {
    pub quant_method: String,
    pub model: Inkling2QuantSection,
    #[serde(default)]
    pub mtp: Option<Inkling2QuantSection>,
}

impl Inkling2QuantConfig {
    /// Parse the document of the `hf_quant_config.json` at `path`.
    pub fn from_value(v: serde_json::Value, path: &Path) -> Result<Self, String> {
        let cfg: Self =
            serde_json::from_value(v).map_err(|e| format!("{}: {e}", path.display()))?;
        cfg.validate().map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(cfg)
    }

    fn validate_group(group: &Inkling2ParameterGroup, mtp_only: bool) -> Result<(), String> {
        if mtp_only && group.compute_dtype != "bfloat16" {
            return Err(format!(
                "mtp parameter group must be bfloat16, got {:?}",
                group.compute_dtype
            ));
        }
        match group.compute_dtype.as_str() {
            "float32" => {
                if group.output_dtype != "float32" {
                    return Err(format!(
                        "float32 group output_dtype must be float32, got {:?}",
                        group.output_dtype
                    ));
                }
                if !matches!(group.fwd_output_dtype.as_deref(), None | Some("float32")) {
                    return Err(format!(
                        "float32 group fwd_output_dtype {:?} is not supported",
                        group.fwd_output_dtype
                    ));
                }
                if !group.weight_block_shape.is_empty() {
                    return Err(format!(
                        "float32 group must have empty weight_block_shape, got {:?}",
                        group.weight_block_shape
                    ));
                }
                if group.weight_scale_format.is_some() {
                    return Err(format!(
                        "float32 group does not accept weight_scale_format {:?}",
                        group.weight_scale_format
                    ));
                }
                if !matches!(group.weight_transform.as_deref(), None | Some("cast")) {
                    return Err(format!(
                        "float32 group weight_transform {:?} is not supported",
                        group.weight_transform
                    ));
                }
                if group.required_activation_quantization.is_some() {
                    return Err("float32 group must have required_activation_quantization: null".into());
                }
            }
            "bfloat16" => {
                if group.output_dtype != "bfloat16" {
                    return Err(format!(
                        "bfloat16 group output_dtype must be bfloat16, got {:?}",
                        group.output_dtype
                    ));
                }
                let allowed_fwd = if mtp_only {
                    group.fwd_output_dtype.is_none()
                } else {
                    matches!(
                        group.fwd_output_dtype.as_deref(),
                        None | Some("bfloat16") | Some("float32")
                    )
                };
                if !allowed_fwd {
                    return Err(format!(
                        "bfloat16 group fwd_output_dtype {:?} is not supported",
                        group.fwd_output_dtype
                    ));
                }
                if !group.weight_block_shape.is_empty() {
                    return Err(format!(
                        "bfloat16 group must have empty weight_block_shape, got {:?}",
                        group.weight_block_shape
                    ));
                }
                if group.weight_scale_format.is_some() {
                    return Err(format!(
                        "bfloat16 group does not accept weight_scale_format {:?}",
                        group.weight_scale_format
                    ));
                }
                if !matches!(group.weight_transform.as_deref(), None | Some("cast")) {
                    return Err(format!(
                        "bfloat16 group weight_transform {:?} is not supported",
                        group.weight_transform
                    ));
                }
                if group.required_activation_quantization.is_some() {
                    return Err("bfloat16 group must have required_activation_quantization: null".into());
                }
            }
            "nvfp4" => {
                if group.output_dtype != "uint8" {
                    return Err(format!(
                        "nvfp4 group output_dtype must be uint8, got {:?}",
                        group.output_dtype
                    ));
                }
                if group.fwd_output_dtype.is_some() {
                    return Err(format!(
                        "nvfp4 group does not support fwd_output_dtype {:?}",
                        group.fwd_output_dtype
                    ));
                }
                if group.weight_block_shape != [1, 16] {
                    return Err(format!(
                        "nvfp4 weight_block_shape must be [1, 16], got {:?}",
                        group.weight_block_shape
                    ));
                }
                if group.weight_scale_format.as_deref() != Some("amax_denominator") {
                    return Err(format!(
                        "nvfp4 weight_scale_format must be \"amax_denominator\", got {:?}",
                        group.weight_scale_format
                    ));
                }
                if !matches!(group.weight_transform.as_deref(), None | Some("nvfp4_nearest")) {
                    return Err(format!(
                        "nvfp4 weight_transform {:?} is not supported",
                        group.weight_transform
                    ));
                }
                let act = group
                    .required_activation_quantization
                    .as_ref()
                    .ok_or_else(|| "nvfp4 group requires activation quantization".to_string())?;
                if act.format != "nvfp4_e2m1"
                    || act.block_size != 16
                    || act.scale_dtype != "float8_e4m3fn"
                    || act.amax_type.as_deref() != Some("per_token")
                    || act.scale_selection_rule.as_deref() != Some("fouroversix_mae")
                    || !matches!(act.rounding.as_deref(), None | Some("nearest"))
                {
                    return Err(format!("nvfp4 activation quantization {act:?} is not supported"));
                }
            }
            "mxfp8" => {
                if group.output_dtype != "float8_e4m3fn" {
                    return Err(format!(
                        "mxfp8 group output_dtype must be float8_e4m3fn, got {:?}",
                        group.output_dtype
                    ));
                }
                if group.fwd_output_dtype.is_some() {
                    return Err(format!(
                        "mxfp8 group does not support fwd_output_dtype {:?}",
                        group.fwd_output_dtype
                    ));
                }
                if group.weight_block_shape != [1, 32] && group.weight_block_shape != [32, 32] {
                    return Err(format!(
                        "mxfp8 weight_block_shape must be [1, 32] or [32, 32], got {:?}",
                        group.weight_block_shape
                    ));
                }
                if group.weight_scale_format.is_some() {
                    return Err(format!(
                        "mxfp8 group does not accept weight_scale_format {:?}",
                        group.weight_scale_format
                    ));
                }
                if !matches!(group.weight_transform.as_deref(), None | Some("mxfp8_nearest")) {
                    return Err(format!(
                        "mxfp8 weight_transform {:?} is not supported",
                        group.weight_transform
                    ));
                }
                let act = group
                    .required_activation_quantization
                    .as_ref()
                    .ok_or_else(|| "mxfp8 group requires activation quantization".to_string())?;
                if act.format != "mxfp8_e4m3"
                    || act.block_size != 32
                    || act.scale_dtype != "ue8m0"
                    || act.amax_type.is_some()
                    || act.scale_selection_rule.is_some()
                    || !matches!(act.rounding.as_deref(), None | Some("nearest"))
                {
                    return Err(format!("mxfp8 activation quantization {act:?} is not supported"));
                }
            }
            other => {
                return Err(format!("unknown compute_dtype {other:?} in hf_quant_config.json"));
            }
        }
        Ok(())
    }

    /// Validate against SGLang's exact Inkling-2 mixed-precision rules.
    pub fn validate(&self) -> Result<(), String> {
        if self.quant_method != "inkling2" {
            return Err(format!(
                "quant_method {:?} is not supported (expected \"inkling2\")",
                self.quant_method
            ));
        }
        if self.model.parameter_groups.is_empty() {
            return Err("hf_quant_config.json model.parameter_groups is empty".into());
        }
        let mut seen = HashSet::new();
        for g in &self.model.parameter_groups {
            Self::validate_group(g, false)?;
            for t in &g.tensors {
                if !seen.insert(t.as_str()) {
                    return Err(format!("duplicate tensor {t:?} in model.parameter_groups"));
                }
            }
        }
        if let Some(mtp) = &self.mtp {
            let mut mtp_seen = HashSet::new();
            for g in &mtp.parameter_groups {
                Self::validate_group(g, true)?;
                for t in &g.tensors {
                    if !mtp_seen.insert(t.as_str()) {
                        return Err(format!("duplicate tensor {t:?} in mtp.parameter_groups"));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn group_for_tensor(&self, name: &str) -> Option<&Inkling2ParameterGroup> {
        self.model
            .parameter_groups
            .iter()
            .find(|g| g.tensors.iter().any(|t| t == name))
    }

    pub fn mtp_group_for_tensor(&self, name: &str) -> Option<&Inkling2ParameterGroup> {
        let bare = name.strip_prefix("mtp.").unwrap_or(name);
        self.mtp.as_ref().and_then(|sec| {
            sec.parameter_groups
                .iter()
                .find(|g| g.tensors.iter().any(|t| t == bare || t == name))
        })
    }
}

/// Qwen3 dense GQA (the thin model #3 trial, issue #127).
#[derive(Debug, Clone, Deserialize)]
pub struct Qwen3TextConfig {
    #[serde(default)]
    pub model_type: Option<String>,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    #[serde(default)]
    pub head_dim: Option<usize>,
    pub intermediate_size: usize,
    #[serde(default = "d_eps")]
    pub rms_norm_eps: f32,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    pub vocab_size: usize,
    #[serde(default)]
    pub attention_bias: bool,
    #[serde(default)]
    pub hidden_act: Option<String>,
    #[serde(default)]
    pub max_position_embeddings: Option<usize>,
    #[serde(default)]
    pub eos_token_id: Option<serde_json::Value>,
    #[serde(default)]
    pub rope_theta: Option<f64>,
    #[serde(default)]
    pub rope_scaling: Option<serde_json::Value>,
    #[serde(default)]
    pub rope_parameters: Option<serde_json::Value>,
    #[serde(default)]
    pub use_sliding_window: Option<bool>,
    #[serde(default)]
    pub layer_types: Option<Vec<String>>,
    #[serde(default)]
    pub torch_dtype: Option<String>,
}

impl Qwen3TextConfig {
    pub fn head_dim(&self) -> usize {
        self.head_dim.unwrap_or(self.hidden_size / self.num_attention_heads.max(1))
    }

    pub fn rotary_dim(&self) -> usize {
        self.head_dim()
    }

    /// The validated `rope_theta` (either top-level or `rope_parameters`).
    pub fn theta(&self) -> f64 {
        self.rope_theta.unwrap_or(1_000_000.0)
    }

    fn rope_default(v: &serde_json::Value, key: &str) -> Result<(), String> {
        if v.is_null() {
            return Ok(());
        }
        let obj = v.as_object().ok_or_else(|| format!("{key}: must be an object or null"))?;
        let rt = obj
            .get("rope_type")
            .or_else(|| obj.get("type"))
            .ok_or_else(|| format!("{key}.rope_type: missing; only default is supported"))?;
        let s = rt.as_str().ok_or_else(|| format!("{key}.rope_type: must be a string"))?;
        if s != "default" {
            return Err(format!("{key}.rope_type: unsupported {s:?}; only default is supported"));
        }
        Ok(())
    }

    pub fn validate(&mut self) -> Result<(), String> {
        if self.attention_bias {
            return Err("attention_bias: Qwen3 dense attention has no bias".into());
        }
        if let Some(a) = &self.hidden_act {
            if a != "silu" {
                return Err(format!("hidden_act: Qwen3 supports only silu, not {a:?}"));
            }
        }
        if self.use_sliding_window == Some(true) {
            return Err("use_sliding_window: Qwen3 trial supports full attention only".into());
        }
        if let Some(lt) = &self.layer_types {
            if lt.len() != self.num_hidden_layers || lt.iter().any(|t| t != "full_attention") {
                return Err("layer_types: Qwen3 trial supports full_attention on every layer".into());
            }
        }
        if self.num_hidden_layers == 0 || self.num_attention_heads == 0 || self.num_key_value_heads == 0 {
            return Err("hidden geometry: num_hidden_layers, num_attention_heads and num_key_value_heads must be positive".into());
        }
        if !self.num_attention_heads.is_multiple_of(self.num_key_value_heads) {
            return Err("num_attention_heads: must be a multiple of num_key_value_heads".into());
        }
        if self.head_dim() == 0 || !self.head_dim().is_multiple_of(2) {
            return Err("head_dim: must be a positive even number".into());
        }
        let mut theta = self.rope_theta;
        if let Some(rp) = &self.rope_parameters {
            if !rp.is_null() {
                Self::rope_default(rp, "rope_parameters")?;
                let obj = rp.as_object().expect("checked object");
                if let Some(t) = obj.get("rope_theta") {
                    let t = t.as_f64().ok_or("rope_parameters.rope_theta: must be a number")?;
                    theta = Some(t);
                } else if theta.is_none() {
                    return Err("rope_parameters.rope_theta: missing".into());
                }
            }
        }
        if let Some(rs) = &self.rope_scaling {
            Self::rope_default(rs, "rope_scaling")?;
            if !rs.is_null() && theta.is_none() {
                if let Some(t) = rs.as_object().and_then(|o| o.get("rope_theta")).and_then(|v| v.as_f64()) {
                    theta = Some(t);
                }
            }
        }
        let t = theta.ok_or("rope_theta: Qwen3 config needs a top-level rope_theta or rope_parameters.rope_theta")?;
        if !t.is_finite() || t <= 0.0 {
            return Err(format!("rope_theta: must be finite and positive, not {t}"));
        }
        self.rope_theta = Some(t);
        Ok(())
    }

    pub fn kv_bytes_per_token(&self) -> usize {
        self.num_hidden_layers * 2 * self.num_key_value_heads * self.head_dim() * 2
    }

    pub fn state_bytes_per_seq(&self) -> usize {
        0
    }

    /// A Qwen4-shaped view used only to reuse the existing BufSpec state,
    /// workspace, RoPE and memplan layout tables for the dense trial: every
    /// layer is full attention, there is no DeltaNet/PLE/MoE/coded state, and
    /// the spare buffers are minimal.  The Qwen3 runner reads only the
    /// attention KV rows and the activation buffers it needs.
    pub fn qwen4_view(&self) -> TextConfig {
        TextConfig {
            hidden_size: self.hidden_size,
            num_hidden_layers: self.num_hidden_layers,
            layer_types: vec!["full_attention".to_string(); self.num_hidden_layers],
            head_dim: Some(self.head_dim()),
            num_attention_heads: self.num_attention_heads,
            num_key_value_heads: self.num_key_value_heads,
            attention_bias: false,
            linear_num_key_heads: 1,
            linear_num_value_heads: 1,
            linear_key_head_dim: 1,
            linear_value_head_dim: 1,
            linear_conv_kernel_dim: 2,
            num_experts: 1,
            num_experts_per_tok: 1,
            moe_intermediate_size: 1,
            shared_expert_intermediate_size: self.intermediate_size,
            norm_topk_prob: true,
            hc_count: 1,
            hc_lowrank: 1,
            rms_norm_eps: self.rms_norm_eps,
            hidden_act: "silu".into(),
            output_gate_type: None,
            vocab_size: self.vocab_size,
            tie_word_embeddings: self.tie_word_embeddings,
            rope_parameters: RopeParams {
                rope_theta: self.theta(),
                partial_rotary_factor: 1.0,
                mrope_section: None,
                mrope_interleaved: false,
                rope_type: None,
            },
            indexer_n_heads: Some(1),
            indexer_kv_heads: 1,
            indexer_head_dim: 1,
            indexer_budget: 1,
            indexer_compress_ratio: 16,
            ple_layer_ids: Vec::new(),
            ple_embed_dim: Some(1),
            ple_conv_kernel_size: 1,
            ngram_size: 2,
            heads_per_ngram: 1,
            ngram_vocab_size_base: 1,
            make_ngram_vocab_size_divisible_by: 1,
            split_ngram_parts: 1,
            seed: 0,
            max_position_embeddings: self.max_position_embeddings,
            eos_token_id: None,
            bos_token_id: None,
            mtp_num_hidden_layers: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuantScheme {
    None,
    Fp8Block128,
    Inkling2Mixed(Inkling2QuantConfig),
}

#[derive(Debug, Clone)]
pub struct CommonTextConfig {
    pub arch: ModelArch,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub embed_vocab_size: usize,
    pub unpadded_vocab_size: usize,
    pub rms_norm_eps: f32,
    pub max_position_embeddings: Option<usize>,
    pub tie_word_embeddings: bool,
    pub eos_token_ids: Vec<u32>,
}

#[derive(Debug, Clone)]
pub enum ArchConfig {
    Qwen4Moe(Box<TextConfig>),
    Inkling2Loop(Box<Inkling2TextConfig>),
    Qwen3Dense(Box<Qwen3TextConfig>),
}

#[derive(Debug, Clone)]
pub enum VisionArchConfig {
    Qwen4(VisionConfig),
    Inkling2(Inkling2VisionConfig),
}

impl VisionArchConfig {
    pub fn spatial_merge_size(&self) -> usize {
        match self {
            Self::Qwen4(v) => v.spatial_merge_size,
            Self::Inkling2(v) => v.adapter_merge_size,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub common: CommonTextConfig,
    pub arch: ArchConfig,
    pub vision: Option<VisionArchConfig>,
    pub mtp: Option<Inkling2MtpConfig>,
    pub quant: QuantScheme,
    pub image_token_id: Option<u64>,
    pub video_token_id: Option<u64>,
}

fn parse_eos_token_ids(v: Option<&serde_json::Value>) -> Vec<u32> {
    match v {
        Some(serde_json::Value::Number(n)) => n
            .as_u64()
            .and_then(|x| u32::try_from(x).ok())
            .into_iter()
            .collect(),
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|x| x.as_u64().and_then(|u| u32::try_from(u).ok()))
            .collect(),
        _ => Vec::new(),
    }
}

fn detect_arch(root: &serde_json::Value, text: &serde_json::Value) -> Result<ModelArch, String> {
    let mt = root
        .get("model_type")
        .and_then(|v| v.as_str())
        .or_else(|| text.get("model_type").and_then(|v| v.as_str()));
    match mt {
        Some("qwen4_moe" | "qwen4_moe_text") => return Ok(ModelArch::Qwen4Moe),
        Some("inkling2_loop" | "inkling2_loop_text" | "inkling2" | "inkling2_text") => {
            return Ok(ModelArch::Inkling2Loop);
        }
        Some("qwen3" | "qwen3_text") => return Ok(ModelArch::Qwen3Dense),
        _ => {}
    }
    if let Some(arches) = root.get("architectures").and_then(|v| v.as_array()) {
        for a in arches.iter().filter_map(|v| v.as_str()) {
            if a.starts_with("Qwen4") {
                return Ok(ModelArch::Qwen4Moe);
            }
            if a.starts_with("Inkling2") {
                return Ok(ModelArch::Inkling2Loop);
            }
            if a.starts_with("Qwen3") {
                return Ok(ModelArch::Qwen3Dense);
            }
        }
    }
    Err(format!("unsupported or missing model_type: {mt:?}"))
}

/// The checkpoint's quantisation: the one place it is decided.
///
/// The method is declared by `hf_quant_config.json` (its `quant_method`, or
/// ModelOpt's `quantization.quant_algo`) or else by `config.json`'s
/// `quantization_config`; beside the file, the latter may only be ModelOpt's
/// pointer to it.  `arch`'s [`ModelCaps::quant_methods`] must list the method,
/// and each is described in one of the two files.
fn checkpoint_quant(
    dir: &Path,
    root: &serde_json::Value,
    arch: ModelArch,
) -> Result<QuantScheme, String> {
    const HF: &str = "hf_quant_config.json";
    const CONFIG: &str = "config.json quantization_config";

    let config_path = dir.join("config.json");
    let in_config = match root.get("quantization_config").filter(|v| !v.is_null()) {
        None => None,
        Some(v) => {
            let text = |key: &str| v.get(key).and_then(|m| m.as_str());
            let method = text("quant_method").ok_or_else(|| {
                format!(
                    "{}: quantization_config has no string quant_method",
                    config_path.display()
                )
            })?;
            let named = match text("quant_algo") {
                Some(algo) if method == "modelopt" => format!("{method} {algo}"),
                _ => method.to_string(),
            };
            Some((v, method, named))
        }
    };

    let hf_path = dir.join(HF);
    let in_hf = if hf_path.exists() {
        let s = std::fs::read_to_string(&hf_path)
            .map_err(|e| format!("{}: {e}", hf_path.display()))?;
        let v: serde_json::Value =
            serde_json::from_str(&s).map_err(|e| format!("{}: {e}", hf_path.display()))?;
        let method = match v.get("quant_method").and_then(|m| m.as_str()) {
            Some(method) => method.to_string(),
            None => v
                .get("quantization")
                .and_then(|q| q.get("quant_algo"))
                .and_then(|a| a.as_str())
                .map(|algo| format!("modelopt {algo}"))
                .ok_or_else(|| {
                    format!(
                        "{}: neither quant_method nor quantization.quant_algo",
                        hf_path.display()
                    )
                })?,
        };
        Some((v, method))
    } else {
        None
    };

    let (value, method, source) = match (in_hf, in_config) {
        (None, None) => return Ok(QuantScheme::None),
        (None, Some((v, _, named))) => (v.clone(), named, CONFIG),
        (Some((v, method)), None) => (v, method, HF),
        (Some((v, method)), Some((_, "modelopt", _))) => (v, method, HF),
        (Some((_, method)), Some((_, _, named))) => {
            return Err(format!(
                "{}: {HF} declares {method} but {CONFIG} declares {named} \
                 (beside the file it may only be the modelopt pointer)",
                dir.display()
            ))
        }
    };

    let caps = arch.caps();
    if !caps.quant_methods.contains(&method.as_str()) {
        return Err(format!(
            "{}: {} does not load {method} weights (declared in {source}); it loads {} or \
             unquantised weights",
            dir.display(),
            caps.name,
            caps.quant_methods.join(", ")
        ));
    }

    match (method.as_str(), source) {
        ("fp8", CONFIG) => {
            let qc: QuantConfig = serde_json::from_value(value)
                .map_err(|e| format!("{}: quantization_config: {e}", config_path.display()))?;
            qc.validate().map_err(|e| format!("{}: {e}", config_path.display()))?;
            Ok(QuantScheme::Fp8Block128)
        }
        ("inkling2", HF) => Ok(QuantScheme::Inkling2Mixed(Inkling2QuantConfig::from_value(
            value, &hf_path,
        )?)),
        _ => {
            let expected = if source == HF { CONFIG } else { HF };
            Err(format!(
                "{}: {method} weights are declared in {source}; they must be declared in {expected}",
                dir.display()
            ))
        }
    }
}

impl ModelConfig {
    /// Load a checkpoint config directory, supporting both nested `text_config`
    /// and flat text-only `config.json`, plus auto-loading `hf_quant_config.json`.
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let p = dir.join("config.json");
        let s = std::fs::read_to_string(&p).map_err(|e| format!("{}: {e}", p.display()))?;
        let root: serde_json::Value =
            serde_json::from_str(&s).map_err(|e| format!("{}: {e}", p.display()))?;
        let text_val = match root.get("text_config") {
            Some(v) if !v.is_null() => v,
            _ => &root,
        };
        let model_arch = detect_arch(&root, text_val)?;
        let tie_top = root.get("tie_word_embeddings").and_then(|v| v.as_bool());

        let (common, arch) = match model_arch {
            ModelArch::Qwen4Moe => {
                let mut tc: TextConfig = serde_json::from_value(text_val.clone())
                    .map_err(|e| format!("{}: {e}", p.display()))?;
                let tie = text_val
                    .get("tie_word_embeddings")
                    .and_then(|v| v.as_bool())
                    .or(tie_top)
                    .unwrap_or(tc.tie_word_embeddings);
                tc.tie_word_embeddings = tie;
                let mut eos = parse_eos_token_ids(tc.eos_token_id.as_ref());
                if eos.is_empty() {
                    eos = parse_eos_token_ids(root.get("eos_token_id"));
                }
                let common = CommonTextConfig {
                    arch: ModelArch::Qwen4Moe,
                    hidden_size: tc.hidden_size,
                    num_hidden_layers: tc.num_hidden_layers,
                    embed_vocab_size: tc.vocab_size,
                    unpadded_vocab_size: tc.vocab_size,
                    rms_norm_eps: tc.rms_norm_eps,
                    max_position_embeddings: tc.max_position_embeddings,
                    tie_word_embeddings: tie,
                    eos_token_ids: eos,
                };
                (common, ArchConfig::Qwen4Moe(Box::new(tc)))
            }
            ModelArch::Inkling2Loop => {
                let mut tc: Inkling2TextConfig = serde_json::from_value(text_val.clone())
                    .map_err(|e| format!("{}: {e}", p.display()))?;
                let has_nested_loop = text_val
                    .get("loop_config")
                    .is_some_and(|v| !v.is_null());
                let has_vocab_size = text_val
                    .get("vocab_size")
                    .is_some_and(|v| !v.is_null());
                tc.normalize_and_validate(has_nested_loop, has_vocab_size)
                    .map_err(|e| format!("{}: {e}", p.display()))?;
                let tie = text_val
                    .get("tie_word_embeddings")
                    .and_then(|v| v.as_bool())
                    .or(tie_top)
                    .unwrap_or(tc.tie_word_embeddings);
                tc.tie_word_embeddings = tie;
                let mut eos = parse_eos_token_ids(tc.eos_token_id.as_ref());
                if eos.is_empty() {
                    eos = parse_eos_token_ids(root.get("eos_token_id"));
                }
                if eos.is_empty()
                    && text_val.get("eos_token_id").is_none()
                    && root.get("eos_token_id").is_none()
                {
                    eos.push(200_006);
                }
                let common = CommonTextConfig {
                    arch: ModelArch::Inkling2Loop,
                    hidden_size: tc.hidden_size,
                    num_hidden_layers: tc.num_hidden_layers,
                    embed_vocab_size: tc.vocab_size,
                    unpadded_vocab_size: tc.unpadded_vocab_size(),
                    rms_norm_eps: tc.rms_norm_eps,
                    max_position_embeddings: tc.max_position_embeddings,
                    tie_word_embeddings: tie,
                    eos_token_ids: eos,
                };
                (common, ArchConfig::Inkling2Loop(Box::new(tc)))
            }
            ModelArch::Qwen3Dense => {
                let mut tc: Qwen3TextConfig = serde_json::from_value(text_val.clone())
                    .map_err(|e| format!("{}: {e}", p.display()))?;
                tc.validate().map_err(|e| format!("{}: {e}", p.display()))?;
                let tie = text_val
                    .get("tie_word_embeddings")
                    .and_then(|v| v.as_bool())
                    .or(tie_top)
                    .unwrap_or(tc.tie_word_embeddings);
                tc.tie_word_embeddings = tie;
                let mut eos = parse_eos_token_ids(tc.eos_token_id.as_ref());
                if eos.is_empty() {
                    eos = parse_eos_token_ids(root.get("eos_token_id"));
                }
                if eos.is_empty() {
                    eos.push(151645);
                }
                let common = CommonTextConfig {
                    arch: ModelArch::Qwen3Dense,
                    hidden_size: tc.hidden_size,
                    num_hidden_layers: tc.num_hidden_layers,
                    embed_vocab_size: tc.vocab_size,
                    unpadded_vocab_size: tc.vocab_size,
                    rms_norm_eps: tc.rms_norm_eps,
                    max_position_embeddings: tc.max_position_embeddings,
                    tie_word_embeddings: tie,
                    eos_token_ids: eos,
                };
                (common, ArchConfig::Qwen3Dense(Box::new(tc)))
            }
        };

        let vision = match root.get("vision_config") {
            Some(v) if !v.is_null() => Some(match model_arch {
                ModelArch::Qwen4Moe => VisionArchConfig::Qwen4(
                    serde_json::from_value(v.clone())
                        .map_err(|e| format!("{}: vision_config: {e}", p.display()))?,
                ),
                ModelArch::Inkling2Loop => VisionArchConfig::Inkling2(
                    serde_json::from_value(v.clone())
                        .map_err(|e| format!("{}: vision_config: {e}", p.display()))?,
                ),
                ModelArch::Qwen3Dense => {
                    return Err(format!("{}: vision_config is not supported for Qwen3", p.display()))
                }
            }),
            _ => None,
        };

        let mtp = match root.get("mtp_config") {
            Some(v) if !v.is_null() => Some(
                serde_json::from_value(v.clone())
                    .map_err(|e| format!("{}: mtp_config: {e}", p.display()))?,
            ),
            _ => None,
        };

        let quant = checkpoint_quant(dir, &root, model_arch)?;

        let image_token_id = root.get("image_token_id").and_then(|v| v.as_u64()).or_else(|| {
            if matches!(vision, Some(VisionArchConfig::Inkling2(_))) {
                infer_inkling2_image_token_id(dir)
            } else {
                None
            }
        });
        let video_token_id = root.get("video_token_id").and_then(|v| v.as_u64());

        Ok(Self {
            common,
            arch,
            vision,
            mtp,
            quant,
            image_token_id,
            video_token_id,
        })
    }

    /// The tokenizer in `dir` for this model, refused unless its chat format
    /// is the architecture's.
    pub fn load_tokenizer(&self, dir: &Path) -> Result<Tokenizer, String> {
        let caps = self.caps();
        let tok = Tokenizer::load_as(dir, caps.chat_format).map_err(|e| match e {
            TokenizerError::ChatFormat(m) => format!(
                "{}: the tokenizer's chat format is not {}, but {} models use {}: {m}",
                dir.display(),
                caps.chat_format.name(),
                caps.name,
                caps.chat_format.name()
            ),
            e => format!("{}: {e}", dir.display()),
        })?;
        Ok(tok)
    }

    pub fn kv_bytes_per_token(&self) -> usize {
        match &self.arch {
            ArchConfig::Qwen4Moe(tc) => tc.kv_bytes_per_token(),
            ArchConfig::Inkling2Loop(tc) => tc.kv_bytes_per_token(),
            ArchConfig::Qwen3Dense(tc) => tc.kv_bytes_per_token(),
        }
    }

    pub fn state_bytes_per_seq(&self) -> usize {
        match &self.arch {
            ArchConfig::Qwen4Moe(tc) => tc.state_bytes_per_seq(),
            ArchConfig::Inkling2Loop(tc) => tc.state_bytes_per_seq(),
            ArchConfig::Qwen3Dense(tc) => tc.state_bytes_per_seq(),
        }
    }

    /// The architecture's capability row with the effective vision view: image
    /// support requires the parsed vision config.
    pub fn caps(&self) -> ModelCaps {
        let mut caps = self.common.arch.caps();
        caps.vision = caps.vision && self.vision.is_some();
        caps
    }

    pub fn as_qwen4(&self) -> Option<&TextConfig> {
        match &self.arch {
            ArchConfig::Qwen4Moe(tc) => Some(tc),
            ArchConfig::Inkling2Loop(_) => None,
            ArchConfig::Qwen3Dense(_) => None,
        }
    }

    pub fn as_inkling2(&self) -> Option<&Inkling2TextConfig> {
        match &self.arch {
            ArchConfig::Qwen4Moe(_) => None,
            ArchConfig::Inkling2Loop(tc) => Some(tc),
            ArchConfig::Qwen3Dense(_) => None,
        }
    }

    pub fn as_qwen3(&self) -> Option<&Qwen3TextConfig> {
        match &self.arch {
            ArchConfig::Qwen4Moe(_) | ArchConfig::Inkling2Loop(_) => None,
            ArchConfig::Qwen3Dense(tc) => Some(tc),
        }
    }

    pub fn weight_format(&self) -> &'static str {
        match &self.quant {
            QuantScheme::None => "bf16",
            QuantScheme::Fp8Block128 => "fp8-e4m3-block128",
            QuantScheme::Inkling2Mixed(_) => "inkling2-nvfp4-mxfp8",
        }
    }
}

/// Resolve the Inkling2 image placeholder token id when `config.json` omits `image_token_id`.
fn infer_inkling2_image_token_id(dir: &Path) -> Option<u64> {
    let tok_name = std::fs::read_to_string(dir.join("processor_config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v.get("image_token").and_then(|t| t.as_str()).map(str::to_string))
        .unwrap_or_else(|| "<|unused_200054|>".to_string());

    if let Ok(s) = std::fs::read_to_string(dir.join("tokenizer_config.json")) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&s) {
            if let Some(map) = v.get("added_tokens_decoder").and_then(|m| m.as_object()) {
                for (id_str, info) in map {
                    if info.get("content").and_then(|c| c.as_str()) == Some(tok_name.as_str()) {
                        if let Ok(id) = id_str.parse::<u64>() {
                            return Some(id);
                        }
                    }
                }
            }
        }
    }
    if let Ok(s) = std::fs::read_to_string(dir.join("tokenizer.json")) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&s) {
            if let Some(arr) = v.get("added_tokens").and_then(|m| m.as_array()) {
                for info in arr {
                    if info.get("content").and_then(|c| c.as_str()) == Some(tok_name.as_str()) {
                        if let Some(id) = info.get("id").and_then(|i| i.as_u64()) {
                            return Some(id);
                        }
                    }
                }
            }
        }
    }
    tok_name
        .strip_prefix("<|unused_")
        .and_then(|s| s.strip_suffix("|>"))
        .and_then(|s| s.parse::<u64>().ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn q(json: &str) -> QuantConfig {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn accepts_the_fp8_release() {
        let c = q(r#"{"quant_method":"fp8","weight_per_tensor":false,"act_per_tensor":false,
                     "activation_scheme":"dynamic","weight_block_size":[128,128],
                     "modules_to_convert":["ple.ple_embedding.ngram_embedding"]}"#);
        assert!(c.validate().is_ok());
    }

    #[test]
    fn refuses_what_the_kernels_do_not_implement() {
        for bad in [
            r#"{"quant_method":"fp8","weight_block_size":[64,64]}"#,
            r#"{"quant_method":"fp8"}"#,
            r#"{"quant_method":"fp8","weight_block_size":[128,128],"weight_per_tensor":true}"#,
            r#"{"quant_method":"fp8","weight_block_size":[128,128],"activation_scheme":"static"}"#,
            r#"{"quant_method":"fp8","weight_block_size":[128,128],"scale_fmt":"ue8m0"}"#,
            r#"{"quant_method":"fp8","weight_block_size":[128,128],"fmt":"e5m2"}"#,
            r#"{"quant_method":"awq"}"#,
        ] {
            assert!(q(bad).validate().is_err(), "{bad}");
        }
    }

    struct TempDir(std::path::PathBuf);
    impl TempDir {
        fn new(tag: &str) -> Self {
            static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "tenyak-model-cfg-{tag}-{}-{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn repo_root() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    #[test]
    fn loads_tiny_inkling2_config_and_visits() {
        let dir = repo_root().join("tools/oracle/tiny-inkling2");
        let cfg = ModelConfig::from_dir(&dir).expect("tiny-inkling2 ModelConfig");
        assert_eq!(cfg.common.arch, ModelArch::Inkling2Loop);
        assert_eq!(cfg.common.hidden_size, 256);
        assert_eq!(cfg.common.num_hidden_layers, 6);
        assert_eq!(cfg.common.embed_vocab_size, 384);
        assert_eq!(cfg.common.unpadded_vocab_size, 320);
        assert_eq!(cfg.common.eos_token_ids, vec![318]);
        assert!(!cfg.common.tie_word_embeddings);
        assert_eq!(cfg.weight_format(), "inkling2-nvfp4-mxfp8");

        let tc = cfg.as_inkling2().expect("inkling2 text config");
        assert!(cfg.as_qwen4().is_none());
        assert_eq!(tc.total_num_hidden_layers(), 10);
        assert_eq!(
            tc.effective_visits(),
            vec![
                (0, 0, 0),
                (1, 1, 0),
                (2, 2, 0),
                (3, 3, 0),
                (4, 2, 1),
                (5, 3, 1),
                (6, 2, 2),
                (7, 3, 2),
                (8, 4, 0),
                (9, 5, 0),
            ]
        );
        assert!(!tc.is_global_layer(0));
        assert!(tc.is_global_layer(1));
        assert!(!tc.is_global_layer(2));
        assert!(tc.is_global_layer(3));
        assert!(!tc.is_global_layer(4));
        assert!(tc.is_global_layer(5));

        assert!(matches!(cfg.vision, Some(VisionArchConfig::Inkling2(_))));
        let mtp = cfg.mtp.as_ref().expect("mtp_config");
        assert_eq!(mtp.num_hidden_layers, 2);
        assert_eq!(mtp.target_layer_ids, vec![1, 5, 7, 10]);
        assert!(matches!(cfg.quant, QuantScheme::Inkling2Mixed(_)));
    }

    #[test]
    fn loads_real_inkling2_mini() {
        let dir = repo_root().join("models/inkling-2-mini");
        // from_dir reads hf_quant_config.json only when it is there, so both are required by name
        for f in ["config.json", "hf_quant_config.json"] {
            let path = dir.join(f);
            assert!(
                path.is_file(),
                "missing fixture {}: see docs/DEVELOPING.md (\"Where data lives\")",
                path.display()
            );
        }
        let cfg = ModelConfig::from_dir(&dir).expect("inkling-2-mini ModelConfig");
        assert_eq!(cfg.common.arch, ModelArch::Inkling2Loop);
        assert_eq!(cfg.common.hidden_size, 2304);
        assert_eq!(cfg.common.num_hidden_layers, 24);
        assert_eq!(cfg.common.embed_vocab_size, 201_024);
        assert_eq!(cfg.common.unpadded_vocab_size, 200_058);
        assert_eq!(cfg.common.eos_token_ids, vec![200_006]);

        let tc = cfg.as_inkling2().expect("inkling2");
        assert_eq!(tc.total_num_hidden_layers(), 48);
        let visits = tc.effective_visits();
        assert_eq!(visits.len(), 48);
        let global_visits = visits.iter().filter(|&&(_, p, _)| tc.is_global_layer(p)).count();
        let local_visits = visits.len() - global_visits;
        assert_eq!(global_visits, 8);
        assert_eq!(local_visits, 40);
        // 8 global layers * 8 kv_heads * 128 * 2 (K,V) * 2 B = 32 KiB/token
        assert_eq!(cfg.kv_bytes_per_token(), 32 * 1024);
        // 40 SWA ring (1056 * 4 KiB) + 48 * 4 sconv states (2*1024 + 2*2304) * 3 * 2 B
        let expected_state = 40 * 1056 * 4096 + 48 * (2 * 1024 + 2 * 2304) * 3 * 2;
        assert_eq!(cfg.state_bytes_per_seq(), expected_state);
    }

    #[test]
    fn loads_qwen4_checkpoints() {
        let tiny = repo_root().join("tools/oracle/tiny-model-stacked");
        let cfg = ModelConfig::from_dir(&tiny).expect("tiny-model-stacked ModelConfig");
        assert_eq!(cfg.common.arch, ModelArch::Qwen4Moe);
        assert_eq!(cfg.quant, QuantScheme::None);
        assert!(cfg.as_qwen4().is_some());
        assert!(cfg.as_inkling2().is_none());
        assert!(matches!(cfg.vision, Some(VisionArchConfig::Qwen4(_))));
        assert!(cfg.mtp.is_none());

        // the FP8 checkpoint's config is `tests/qwen4_fp8_config.rs` (the `fp8` stage's)
        let rel = "models/qwen4-35b-a3b";
        let dir = repo_root().join(rel);
        let c = ModelConfig::from_dir(&dir).unwrap_or_else(|e| panic!("{rel}: {e}"));
        assert_eq!(c.common.arch, ModelArch::Qwen4Moe);
        assert_eq!(c.quant, QuantScheme::None);
        let tc = c.as_qwen4().unwrap();
        assert_eq!(c.kv_bytes_per_token(), tc.kv_bytes_per_token());
        assert_eq!(c.state_bytes_per_seq(), tc.state_bytes_per_seq());
    }

    #[test]
    fn loads_flat_text_only_configs() {
        // Flat Qwen4 text-only config (no text_config wrapper)
        let qwen_tmp = TempDir::new("flat-qwen4");
        std::fs::write(
            qwen_tmp.0.join("config.json"),
            r#"{
                "model_type": "qwen4_moe_text",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "linear_num_key_heads": 2,
                "linear_num_value_heads": 4,
                "linear_key_head_dim": 16,
                "linear_value_head_dim": 16,
                "linear_conv_kernel_dim": 4,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "shared_expert_intermediate_size": 32,
                "vocab_size": 256,
                "tie_word_embeddings": true,
                "eos_token_id": [1, 2]
            }"#,
        )
        .unwrap();
        let qc = ModelConfig::from_dir(&qwen_tmp.0).expect("flat qwen4");
        assert_eq!(qc.common.arch, ModelArch::Qwen4Moe);
        assert!(qc.common.tie_word_embeddings);
        assert_eq!(qc.common.eos_token_ids, vec![1, 2]);
        assert!(qc.vision.is_none());
        assert!(!qc.caps().vision, "text-only fixture has no effective vision");
        assert_eq!(qc.quant, QuantScheme::None);

        // Flat Inkling2 text-only config with HF flat loop_* keys
        let ink_tmp = TempDir::new("flat-ink2");
        std::fs::write(
            ink_tmp.0.join("config.json"),
            r#"{
                "model_type": "inkling2_loop_text",
                "hidden_size": 256,
                "num_hidden_layers": 6,
                "vocab_size": 384,
                "unpadded_vocab_size": 320,
                "loop_layer_index_start": 2,
                "loop_layer_index_end": 4,
                "loop_num_passes": 2,
                "loop_gate_rank": 32
            }"#,
        )
        .unwrap();
        let ic = ModelConfig::from_dir(&ink_tmp.0).expect("flat inkling2");
        assert_eq!(ic.common.arch, ModelArch::Inkling2Loop);
        assert_eq!(ic.common.eos_token_ids, vec![200_006]);
        assert!(!ic.caps().vision, "text-only fixture has no effective vision");
        assert!(ic.mtp.is_none(), "absent DSpark is a loaded-head fact, not a capability");
        let itc = ic.as_inkling2().unwrap();
        assert_eq!(itc.total_num_hidden_layers(), 8);
        assert_eq!(itc.loop_config.core_start, 2);
        assert_eq!(itc.loop_config.core_end, 4);
        assert_eq!(itc.loop_config.num_passes, 2);
        assert_eq!(itc.loop_config.gate_rank, 32);

        // Small Inkling2 config without unpadded_vocab_size defaults to vocab_size
        let small_ink = TempDir::new("small-ink2-no-unpadded");
        std::fs::write(
            small_ink.0.join("config.json"),
            r#"{
                "model_type": "inkling2_loop_text",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "vocab_size": 256,
                "loop_layer_index_start": 1,
                "loop_layer_index_end": 3,
                "loop_num_passes": 2
            }"#,
        )
        .unwrap();
        let sic = ModelConfig::from_dir(&small_ink.0).expect("small inkling2 without unpadded");
        assert_eq!(sic.common.embed_vocab_size, 256);
        assert_eq!(sic.common.unpadded_vocab_size, 256);
        assert_eq!(sic.as_inkling2().unwrap().unpadded_vocab_size(), 256);

        // Inkling2 config with unpadded_vocab_size > vocab_size is rejected
        let bad_ink = TempDir::new("bad-ink2-unpadded");
        std::fs::write(
            bad_ink.0.join("config.json"),
            r#"{
                "model_type": "inkling2_loop_text",
                "hidden_size": 128,
                "num_hidden_layers": 4,
                "vocab_size": 256,
                "unpadded_vocab_size": 300,
                "loop_layer_index_start": 1,
                "loop_layer_index_end": 3,
                "loop_num_passes": 2
            }"#,
        )
        .unwrap();
        assert!(ModelConfig::from_dir(&bad_ink.0).is_err());
    }

    #[test]
    fn inkling2_quant_config_validation_and_negative_controls() {
        // Accepts both [32, 32] and [1, 32] for mxfp8
        let valid_1x32 = r#"{
            "quant_method": "inkling2",
            "model": {
                "parameter_groups": [
                    {
                        "compute_dtype": "mxfp8",
                        "output_dtype": "float8_e4m3fn",
                        "required_activation_quantization": {
                            "block_size": 32,
                            "format": "mxfp8_e4m3",
                            "rounding": "nearest",
                            "scale_dtype": "ue8m0"
                        },
                        "tensors": ["model.llm.layers.4.mlp.experts.w13_weight"],
                        "weight_block_shape": [1, 32],
                        "weight_transform": "mxfp8_nearest"
                    }
                ]
            }
        }"#;
        let parsed: Inkling2QuantConfig = serde_json::from_str(valid_1x32).unwrap();
        assert!(parsed.validate().is_ok());

        // Rejects unknown JSON fields and invalid quant formats/values
        for bad in [
            // Unknown top-level field
            r#"{"quant_method":"inkling2","extra":1,"model":{"parameter_groups":[{"compute_dtype":"bfloat16","output_dtype":"bfloat16","tensors":[]}]}}"#,
            // Unknown quant_method
            r#"{"quant_method":"modelopt","model":{"parameter_groups":[{"compute_dtype":"bfloat16","output_dtype":"bfloat16","tensors":[]}]}}"#,
            // Unknown compute_dtype
            r#"{"quant_method":"inkling2","model":{"parameter_groups":[{"compute_dtype":"int4","output_dtype":"uint8","tensors":[]}]}}"#,
            // Bad nvfp4 block shape
            r#"{"quant_method":"inkling2","model":{"parameter_groups":[{"compute_dtype":"nvfp4","output_dtype":"uint8","weight_block_shape":[32,32],"weight_scale_format":"amax_denominator","required_activation_quantization":{"amax_type":"per_token","block_size":16,"format":"nvfp4_e2m1","scale_dtype":"float8_e4m3fn","scale_selection_rule":"fouroversix_mae"},"tensors":[]}]}}"#,
            // Bad nvfp4 weight_scale_format
            r#"{"quant_method":"inkling2","model":{"parameter_groups":[{"compute_dtype":"nvfp4","output_dtype":"uint8","weight_block_shape":[1,16],"weight_scale_format":"per_tensor","required_activation_quantization":{"amax_type":"per_token","block_size":16,"format":"nvfp4_e2m1","scale_dtype":"float8_e4m3fn","scale_selection_rule":"fouroversix_mae"},"tensors":[]}]}}"#,
            // Bad nvfp4 activation scale_selection_rule
            r#"{"quant_method":"inkling2","model":{"parameter_groups":[{"compute_dtype":"nvfp4","output_dtype":"uint8","weight_block_shape":[1,16],"weight_scale_format":"amax_denominator","required_activation_quantization":{"amax_type":"per_token","block_size":16,"format":"nvfp4_e2m1","scale_dtype":"float8_e4m3fn","scale_selection_rule":"absmax"},"tensors":[]}]}}"#,
            // Bad mxfp8 block shape
            r#"{"quant_method":"inkling2","model":{"parameter_groups":[{"compute_dtype":"mxfp8","output_dtype":"float8_e4m3fn","weight_block_shape":[1,16],"required_activation_quantization":{"block_size":32,"format":"mxfp8_e4m3","scale_dtype":"ue8m0"},"tensors":[]}]}}"#,
            // Bad mxfp8 activation scale_dtype
            r#"{"quant_method":"inkling2","model":{"parameter_groups":[{"compute_dtype":"mxfp8","output_dtype":"float8_e4m3fn","weight_block_shape":[32,32],"required_activation_quantization":{"block_size":32,"format":"mxfp8_e4m3","scale_dtype":"float8_e4m3fn"},"tensors":[]}]}}"#,
            // Bad fwd_output_dtype
            r#"{"quant_method":"inkling2","model":{"parameter_groups":[{"compute_dtype":"bfloat16","output_dtype":"bfloat16","fwd_output_dtype":"int8","tensors":["model.llm.unembed.weight"]}]}}"#,
            // Non-BF16 MTP group
            r#"{"quant_method":"inkling2","model":{"parameter_groups":[{"compute_dtype":"bfloat16","output_dtype":"bfloat16","tensors":[]}]},"mtp":{"parameter_groups":[{"compute_dtype":"float32","output_dtype":"float32","tensors":["fuse_weight"]}]}}"#,
        ] {
            let res: Result<Inkling2QuantConfig, _> = serde_json::from_str(bad);
            if let Ok(cfg) = res {
                assert!(cfg.validate().is_err(), "expected validation error for {bad}");
            }
        }

        // Hub modelopt stub without hf_quant_config.json is rejected
        let stub_tmp = TempDir::new("stub-only");
        std::fs::write(
            stub_tmp.0.join("config.json"),
            r#"{
                "model_type": "inkling2_loop_text",
                "quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}
            }"#,
        )
        .unwrap();
        let e = ModelConfig::from_dir(&stub_tmp.0).unwrap_err();
        assert!(e.contains("Inkling2 does not load modelopt NVFP4"), "{e}");
    }

    fn quant_fixture(case: &str) -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/quant").join(case)
    }

    #[test]
    fn quant_scheme_fixtures() {
        let load = |case: &str| ModelConfig::from_dir(&quant_fixture(case));
        assert_eq!(load("qwen4-bf16").unwrap().quant, QuantScheme::None);
        assert_eq!(load("qwen4-fp8").unwrap().quant, QuantScheme::Fp8Block128);
        match load("inkling2-mixed").unwrap().quant {
            QuantScheme::Inkling2Mixed(q) => assert_eq!(q.model.parameter_groups.len(), 5),
            other => panic!("inkling2-mixed: {other:?}"),
        }
        let refused: &[(&str, &[&str])] = &[
            ("qwen4-modelopt-nvfp4", &["modelopt NVFP4", "Qwen4 does not load"]),
            ("unknown-modelopt-nvfp4", &["unsupported or missing model_type"]),
            ("qwen4-inkling2-mixed", &["Qwen4 does not load inkling2"]),
        ];
        for (case, wants) in refused {
            let e = load(case).unwrap_err();
            for want in *wants {
                assert!(e.contains(want), "{case}: {want:?} not in {e:?}");
            }
        }
        // the Qwen4-only loader goes through the same rule
        let e = Config::load(&quant_fixture("qwen4-inkling2-mixed")).unwrap_err();
        assert!(e.contains("Qwen4 does not load inkling2"), "{e}");
        assert!(Config::load(&quant_fixture("qwen4-fp8")).is_ok());
    }

    #[test]
    fn refused_quant_declarations() {
        let qwen = std::fs::read_to_string(quant_fixture("qwen4-bf16").join("config.json")).unwrap();
        let ink =
            std::fs::read_to_string(quant_fixture("inkling2-mixed").join("config.json")).unwrap();
        let ink_hf = std::fs::read_to_string(
            quant_fixture("inkling2-mixed").join("hf_quant_config.json"),
        )
        .unwrap();
        let fp8 = r#"{"quant_method":"fp8","weight_block_size":[128,128]}"#;
        // `base`, its quantization_config set to `qc` (removed for "")
        let with = |base: &str, qc: &str| {
            let mut v: serde_json::Value = serde_json::from_str(base).unwrap();
            let o = v.as_object_mut().unwrap();
            o.remove("quantization_config");
            if !qc.is_empty() {
                o.insert("quantization_config".into(), serde_json::from_str(qc).unwrap());
            }
            v.to_string()
        };
        // Some(config.json), Some(hf_quant_config.json), what the refusal says
        let cases: &[(String, Option<&str>, &str)] = &[
            (with(&ink, fp8), None, "Inkling2 does not load fp8"),
            (with(&ink, fp8), Some(&ink_hf), "declares inkling2 but"),
            (with(&ink, ""), Some("{}"), "hf_quant_config.json: neither"),
            (with(&qwen, r#"{"quant_method":"awq"}"#), None, "does not load awq"),
            (with(&qwen, r#"{"bits":4}"#), None, "no string quant_method"),
            (with(&qwen, "{}"), None, "no string quant_method"),
            (with(&qwen, r#""fp8""#), None, "no string quant_method"),
            // each method is described in one of the two files
            (with(&qwen, ""), Some(fp8), "fp8 weights are declared in hf_quant_config.json"),
            (
                with(&ink, r#"{"quant_method":"inkling2"}"#),
                None,
                "inkling2 weights are declared in config.json",
            ),
        ];
        for (config, hf, want) in cases {
            let d = TempDir::new("quant-refused");
            std::fs::write(d.0.join("config.json"), config).unwrap();
            if let Some(hf) = hf {
                std::fs::write(d.0.join("hf_quant_config.json"), hf).unwrap();
            }
            let e = ModelConfig::from_dir(&d.0).unwrap_err();
            assert!(e.contains(want), "{want:?} not in {e:?}");
        }
        // a missing quant_method is the same refusal from the Qwen4-only loader
        let d = TempDir::new("quant-refused-qwen");
        std::fs::write(d.0.join("config.json"), with(&qwen, r#"{"bits":4}"#)).unwrap();
        let e = Config::load(&d.0).unwrap_err();
        assert!(e.contains("no string quant_method"), "{e}");

        // Inkling's mixed config without the modelopt pointer beside it loads
        let d = TempDir::new("quant-no-stub");
        std::fs::write(d.0.join("config.json"), with(&ink, "")).unwrap();
        std::fs::write(d.0.join("hf_quant_config.json"), &ink_hf).unwrap();
        let cfg = ModelConfig::from_dir(&d.0).expect("inkling2 without the stub");
        assert!(matches!(cfg.quant, QuantScheme::Inkling2Mixed(_)));
    }

    fn assert_qwen4_caps(c: ModelCaps) {
        assert_eq!(c.name, "Qwen4");
        assert_eq!(c.quant_methods, &["fp8"]);
        assert_eq!(c.chat_format, ChatFormat::Qwen4);
        assert!(c.prompt_lookup);
        assert!(c.coded_weights);
        assert!(c.qsa_indexer);
        assert_eq!(c.drafters, &[DrafterKind::Mtp, DrafterKind::Dflash2]);
        assert!(c.supports_drafter(DrafterKind::Mtp));
        assert!(c.supports_drafter(DrafterKind::Dflash2));
        assert!(!c.supports_drafter(DrafterKind::Dspark));
        assert!(c.vision);
        assert!(c.video);
        assert!(c.mrope);
        assert_eq!(c.kv_dtypes, QWEN4_KV);
        assert!(c.supports_kv(KvDtype::Bf16));
        assert!(c.supports_kv(KvDtype::Fp8));
        assert!(c.supports_kv(KvDtype::Nvfp4));
        assert!(!c.uses_moed_threshold);
    }

    fn assert_inkling2_caps(c: ModelCaps) {
        assert_eq!(c.name, "Inkling2");
        assert_eq!(c.quant_methods, &["inkling2"]);
        assert_eq!(c.chat_format, ChatFormat::Inkling2);
        assert!(!c.prompt_lookup, "Inkling lookup stays disabled until #134");
        assert!(!c.coded_weights);
        assert!(!c.qsa_indexer);
        assert_eq!(c.drafters, &[DrafterKind::Dspark]);
        assert!(!c.supports_drafter(DrafterKind::Mtp));
        assert!(!c.supports_drafter(DrafterKind::Dflash2));
        assert!(c.supports_drafter(DrafterKind::Dspark));
        assert!(c.vision);
        assert!(!c.video);
        assert!(!c.mrope);
        assert_eq!(c.kv_dtypes, INKLING2_KV);
        assert!(c.supports_kv(KvDtype::Bf16));
        assert!(c.supports_kv(KvDtype::Fp8));
        assert!(!c.supports_kv(KvDtype::Nvfp4), "Inkling refuses NVFP4 KV");
        assert!(c.uses_moed_threshold);
    }

    #[test]
    fn capability_table_has_both_architecture_rows() {
        assert_qwen4_caps(ModelArch::Qwen4Moe.caps());
        assert_inkling2_caps(ModelArch::Inkling2Loop.caps());
        let refused = ModelArch::Inkling2Loop.caps().kv_refusal(KvDtype::Nvfp4);
        assert_eq!(refused, "Inkling2 supports bf16 and fp8 KV caches (got nvfp4)");
    }

    #[test]
    fn effective_caps_come_from_the_parsed_vision_config() {
        let tiny_q = ModelConfig::from_dir(&repo_root().join("tools/oracle/tiny-model-stacked")).unwrap();
        assert!(tiny_q.vision.is_some());
        assert_qwen4_caps(tiny_q.caps());
        let tiny_i = ModelConfig::from_dir(&repo_root().join("tools/oracle/tiny-inkling2")).unwrap();
        assert!(tiny_i.vision.is_some());
        assert_inkling2_caps(tiny_i.caps());
        assert!(tiny_i.mtp.is_some(), "tiny-inkling2 ships a DSpark head");

        // Without a vision_config the effective view drops image support;
        // the architecture row still describes support.
        let mut q_text = tiny_q;
        q_text.vision = None;
        assert!(ModelArch::Qwen4Moe.caps().vision);
        assert!(!q_text.caps().vision);
        let mut i_text = tiny_i;
        i_text.vision = None;
        assert!(ModelArch::Inkling2Loop.caps().vision);
        assert!(!i_text.caps().vision);

        // Text-only fixtures (see loads_flat_text_only_configs) carry no vision
        // and no DSpark head; the capability row is unchanged.
        let d = TempDir::new("caps-text-only");
        std::fs::write(
            d.0.join("config.json"),
            r#"{"model_type":"inkling2_loop_text","hidden_size":128,"num_hidden_layers":4,
                "vocab_size":256,"loop_layer_index_start":1,"loop_layer_index_end":3,"loop_num_passes":2}"#,
        )
        .unwrap();
        let ic = ModelConfig::from_dir(&d.0).unwrap();
        assert!(ic.vision.is_none());
        assert!(ic.mtp.is_none(), "absent DSpark");
        assert_inkling2_caps(ic.common.arch.caps());
        assert!(!ic.caps().vision);
        assert!(ic.caps().supports_drafter(DrafterKind::Dspark));
    }

    #[test]
    fn a_tokenizer_must_have_the_models_chat_format() {
        let oracle = |name: &str| repo_root().join("tools/oracle").join(name);
        let load = |model: &str, tok: &str| {
            ModelConfig::from_dir(&oracle(model)).unwrap().load_tokenizer(&oracle(tok))
        };
        assert!(load("tiny-model-stacked", "tiny-qwen4-tokenizer").is_ok());
        assert!(load("tiny-inkling2", "tiny-inkling2-tokenizer").is_ok());
        let e = load("tiny-model-stacked", "tiny-inkling2-tokenizer").err().expect("refused");
        assert!(e.contains("chat format is not qwen4, but Qwen4 models use qwen4") && e.contains("qwen4 lacks"), "{e}");
    }

    #[test]
    fn qwen3_config_refuses_unsupported_fields_naming_the_key() {
        let root = repo_root();
        let tiny = root.join("tools/oracle/tiny-qwen3/config.json");
        let base: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&tiny).expect("tiny qwen3 config")).unwrap();
        let write = |name: &str, v: serde_json::Value| {
            let d = TempDir::new(name);
            std::fs::write(d.0.join("config.json"), serde_json::to_string(&v).unwrap()).unwrap();
            ModelConfig::from_dir(&d.0).unwrap_err()
        };
        let mut a = base.clone();
        a["attention_bias"] = serde_json::json!(true);
        let e = write("q3-attn-bias", a);
        assert!(e.contains("attention_bias"), "{e}");
        let mut r = base.clone();
        r["rope_scaling"] = serde_json::json!({"rope_type": "yarn", "factor": 4.0});
        r["rope_theta"] = serde_json::json!(1e6);
        let e = write("q3-yarn", r);
        assert!(e.contains("rope_scaling.rope_type") && e.contains("yarn"), "{e}");
        let mut n = base.clone();
        n.as_object_mut().unwrap().remove("rope_parameters");
        n.as_object_mut().unwrap().remove("rope_theta");
        let e = write("q3-no-theta", n);
        assert!(e.contains("rope_theta"), "{e}");
        let mut sc = base.clone();
        sc.as_object_mut().unwrap().remove("rope_parameters");
        sc["rope_theta"] = serde_json::json!(1e6);
        sc["rope_scaling"] = serde_json::json!({"factor": 4.0});
        let e = write("q3-scaling-no-type", sc);
        assert!(e.contains("rope_scaling.rope_type"), "{e}");
        let cfg = ModelConfig::from_dir(&root.join("tools/oracle/tiny-qwen3")).expect("tiny qwen3 loads");
        assert_eq!(cfg.common.arch, ModelArch::Qwen3Dense);
        let caps = cfg.caps();
        assert_eq!(caps.name, "Qwen3");
        assert_eq!(caps.chat_format, tenyak_tokenizer::ChatFormat::Qwen3);
        assert!(!caps.vision && !caps.video && !caps.coded_weights && !caps.qsa_indexer && !caps.prompt_lookup);
        assert!(caps.drafters.is_empty());
        assert_eq!(caps.kv_dtypes, &[KvDtype::Bf16]);
    }

    #[test]
    fn unknown_architecture_is_a_parse_error() {
        let d = TempDir::new("unknown-arch");
        std::fs::write(d.0.join("config.json"), r#"{"model_type":"llama"}"#).unwrap();
        let e = ModelConfig::from_dir(&d.0).unwrap_err();
        assert!(e.contains("unsupported or missing model_type"), "{e}");
    }
}
