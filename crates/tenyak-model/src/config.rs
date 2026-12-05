//! Qwen4 (qwen4_moe) config parsing.
//!
//! Field names and defaults follow `configuration_qwen4_moe.py` from
//! transformers main. Defaults matter: this model's `config.json` omits
//! several fields, e.g. `norm_topk_prob` (default **true**, so router weights
//! are renormalised) and `seed` (default 1234, which seeds the n-gram hash
//! multipliers).

use serde::Deserialize;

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
        let c: Self = serde_json::from_str(&s).map_err(|e| format!("{}: {e}", p.display()))?;
        if let Some(q) = &c.quantization_config {
            q.validate().map_err(|e| format!("{}: {e}", p.display()))?;
        }
        Ok(c)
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
}
