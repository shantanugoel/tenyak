//! RoPE tables.
//!
//! `Qwen4MoeTextRotaryEmbedding` builds `cos`/`sin` of width
//! `2 * (head_dim * partial_rotary_factor / 2)` by concatenating the frequency
//! vector with itself, and — for text-only input, where the T/H/W position rows
//! are identical — the mRoPE recomposition is a no-op. So the table is the
//! plain partial RoPE table, and we keep it in **fp32**: upstream keeps
//! `inv_freq` as a non-persistent fp32 buffer even in a bf16 model, and
//! rounding it to bf16 changes the indexer scores enough to move the QSA block
//! selection.

use tenyak_cuda::{DeviceBuf, Stream};
use tenyak_model::TextConfig;

pub struct RopeTable {
    pub max_pos: usize,
    pub rotary_dim: usize,
    /// fp32 `[max_pos, rotary_dim]`
    pub cos: DeviceBuf,
    /// fp32 `[max_pos, rotary_dim]`
    pub sin: DeviceBuf,
}

impl RopeTable {
    pub fn new(cfg: &TextConfig, stream: &Stream, max_pos: usize) -> Result<Self, String> {
        let rotary_dim = cfg.rotary_dim();
        if rotary_dim == 0 || !rotary_dim.is_multiple_of(2) {
            return Err(format!("bad rotary_dim {rotary_dim}"));
        }
        let half = rotary_dim / 2;
        let theta = cfg.rope_parameters.rope_theta;

        // inv_freq[i] = 1 / theta^(2i / rotary_dim), computed in f64 then
        // narrowed, which is what torch does with a float32 arange.
        let inv_freq: Vec<f32> = (0..half)
            .map(|i| {
                let e = (2 * i) as f64 / rotary_dim as f64;
                (1.0 / theta.powf(e)) as f32
            })
            .collect();

        let mut cos = vec![0f32; max_pos * rotary_dim];
        let mut sin = vec![0f32; max_pos * rotary_dim];
        for p in 0..max_pos {
            for i in 0..half {
                let angle = p as f32 * inv_freq[i];
                let (s, c) = angle.sin_cos();
                cos[p * rotary_dim + i] = c;
                cos[p * rotary_dim + half + i] = c;
                sin[p * rotary_dim + i] = s;
                sin[p * rotary_dim + half + i] = s;
            }
        }

        let bytes = max_pos * rotary_dim * 4;
        let cos_buf = DeviceBuf::new(bytes).map_err(|e| format!("rope cos alloc: {e}"))?;
        let sin_buf = DeviceBuf::new(bytes).map_err(|e| format!("rope sin alloc: {e}"))?;
        cos_buf
            .copy_from_host(&cos)
            .map_err(|e| format!("rope cos H2D: {e}"))?;
        sin_buf
            .copy_from_host(&sin)
            .map_err(|e| format!("rope sin H2D: {e}"))?;
        stream.sync().map_err(|e| format!("rope sync: {e}"))?;

        Ok(Self {
            max_pos,
            rotary_dim,
            cos: cos_buf,
            sin: sin_buf,
        })
    }

    pub fn bytes(&self) -> usize {
        self.cos.bytes() + self.sin.bytes()
    }
}

/// Host-side cos/sin for one position, for tests and for the CPU reference.
pub fn rope_row(cfg: &TextConfig, pos: usize) -> (Vec<f32>, Vec<f32>) {
    let rotary_dim = cfg.rotary_dim();
    let half = rotary_dim / 2;
    let theta = cfg.rope_parameters.rope_theta;
    let mut cos = vec![0f32; rotary_dim];
    let mut sin = vec![0f32; rotary_dim];
    for i in 0..half {
        let e = (2 * i) as f64 / rotary_dim as f64;
        let inv = (1.0 / theta.powf(e)) as f32;
        let angle = pos as f32 * inv;
        let (s, c) = angle.sin_cos();
        cos[i] = c;
        cos[half + i] = c;
        sin[i] = s;
        sin[half + i] = s;
    }
    (cos, sin)
}
