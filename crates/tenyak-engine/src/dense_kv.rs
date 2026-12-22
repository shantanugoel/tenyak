//! Geometry of a dense, full-attention KV model (issue #237).
//!
//! This is the architecture-neutral input to [`crate::state::DenseKvStatePlan`],
//! [`crate::workspace::DenseKvWorkspaceSizes`], the dense RoPE table and the
//! `PlanArch::DenseKv` memory layout.  It deliberately carries no Qwen4-only
//! fields (DeltaNet, PLE, MoE, QSA sparse indexer or hyper-connections), so a
//! dense model never has to present itself as a synthetic Qwen4 config.

/// Geometry of a dense full-attention GQA model.
#[derive(Clone, Debug, PartialEq)]
pub struct DenseKvConfig {
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub vocab_size: usize,
    pub rotary_dim: usize,
    pub rope_theta: f64,
}

impl DenseKvConfig {
    /// Validate the geometry and rotary parameters that the dense plan, state,
    /// workspace and RoPE table all assume.
    pub fn validate(&self) -> Result<(), String> {
        if self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.num_attention_heads == 0
            || self.num_key_value_heads == 0
            || self.head_dim == 0
            || self.intermediate_size == 0
            || self.vocab_size == 0
        {
            return Err("dense-KV geometry dimensions must all be positive".into());
        }
        for (name, value) in [
            ("hidden_size", self.hidden_size),
            ("num_hidden_layers", self.num_hidden_layers),
            ("num_attention_heads", self.num_attention_heads),
            ("num_key_value_heads", self.num_key_value_heads),
            ("head_dim", self.head_dim),
            ("intermediate_size", self.intermediate_size),
            ("vocab_size", self.vocab_size),
            ("rotary_dim", self.rotary_dim),
        ] {
            if value > i32::MAX as usize {
                return Err(format!("dense-KV {name} {value} exceeds the kernel c_int range"));
            }
        }
        if !self.num_attention_heads.is_multiple_of(self.num_key_value_heads) {
            return Err("dense-KV num_attention_heads must be a multiple of num_key_value_heads".into());
        }
        if !self.head_dim.is_multiple_of(2) {
            return Err(format!("dense-KV head_dim must be even, not {}", self.head_dim));
        }
        if self.rotary_dim == 0 || !self.rotary_dim.is_multiple_of(2) {
            return Err(format!("dense-KV rotary_dim must be a positive even number, not {}", self.rotary_dim));
        }
        if self.rotary_dim > self.head_dim {
            return Err(format!(
                "dense-KV rotary_dim {} must not exceed head_dim {}",
                self.rotary_dim, self.head_dim
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(format!("dense-KV rope_theta must be finite and positive, not {}", self.rope_theta));
        }
        if self.q_dim()? > i32::MAX as usize || self.kv_dim()? > i32::MAX as usize {
            return Err("dense-KV attention dimensions exceed the kernel c_int range".into());
        }
        Ok(())
    }

    pub fn q_dim(&self) -> Result<usize, String> {
        self.num_attention_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| "dense-KV q dimension overflows usize".into())
    }

    pub fn kv_dim(&self) -> Result<usize, String> {
        self.num_key_value_heads
            .checked_mul(self.head_dim)
            .ok_or_else(|| "dense-KV kv dimension overflows usize".into())
    }
}

/// Checked rounding up to a multiple of `align` (never wraps).
pub(crate) fn checked_next_multiple_of(value: usize, align: usize) -> Option<usize> {
    let align = align.max(1);
    let rounded = value.checked_add(align - 1)?;
    Some((rounded / align) * align)
}

#[cfg(test)]
pub(crate) fn test_config() -> DenseKvConfig {
    DenseKvConfig {
        hidden_size: 96,
        num_hidden_layers: 3,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 32,
        intermediate_size: 128,
        vocab_size: 48,
        rotary_dim: 16,
        rope_theta: 10_000.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_dense_geometry() {
        let good = test_config();
        good.validate().unwrap();
        assert_eq!(good.q_dim().unwrap(), 128);
        assert_eq!(good.kv_dim().unwrap(), 64);
        for bad in [
            { let mut c = good.clone(); c.hidden_size = 0; c },
            { let mut c = good.clone(); c.num_attention_heads = 3; c },
            { let mut c = good.clone(); c.head_dim = 15; c },
            { let mut c = good.clone(); c.rotary_dim = 0; c },
            { let mut c = good.clone(); c.rotary_dim = 34; c },
            { let mut c = good.clone(); c.rope_theta = f64::NAN; c },
            { let mut c = good.clone(); c.rope_theta = 0.0; c },
            { let mut c = good.clone(); c.hidden_size = i32::MAX as usize + 1; c },
            { let mut c = good.clone(); c.num_key_value_heads = i32::MAX as usize; c },
        ] {
            assert!(bad.validate().is_err(), "accepted invalid dense config {bad:?}");
        }
    }
}
