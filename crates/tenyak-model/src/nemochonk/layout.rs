use std::collections::HashMap;

use crate::layout::{coalesce, replace_with_fused};
use crate::{Dtype, Piece, TensorInfo};

use super::{NemoConfig, NemoFfn, NemoMixer};

pub fn w2_kmajor_eligible(latent: usize, inter: usize) -> bool {
    latent.is_multiple_of(128) && inter.is_multiple_of(256) && inter <= 4096
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum Conversion {
    Fp8 { scale: Piece },
    Exponent,
    W2KMajorWeight { n: usize, k: usize },
    W2KMajorScale { n: usize, k: usize },
}

#[derive(Debug, Default)]
pub struct NemoInventory {
    pub source_tensors: usize,
    pub mtp_tensors: usize,
    pub mtp_bytes: u64,
    pub vision_tensors: usize,
    pub vision_bytes: u64,
}

struct Layout<'a> {
    infos: &'a [TensorInfo],
    index: &'a HashMap<String, usize>,
    used: Vec<bool>,
    output: Vec<TensorInfo>,
    conversions: HashMap<String, Conversion>,
}

impl Layout<'_> {
    fn take(&mut self, name: &str, shape: &[usize], dtype: Dtype) -> Result<&TensorInfo, String> {
        let id = *self
            .index
            .get(name)
            .ok_or_else(|| format!("missing NemoChonk tensor {name}"))?;
        let t = &self.infos[id];
        if t.shape != shape || t.dtype != dtype {
            return Err(format!(
                "{name}: expected {dtype:?} {shape:?}, got {:?} {:?}",
                t.dtype, t.shape
            ));
        }
        let want = shape
            .iter()
            .try_fold(dtype.bytes(), |n, d| n.checked_mul(*d));
        if want != Some(t.nbytes) {
            return Err(format!(
                "{name}: byte range does not match its declared shape and dtype"
            ));
        }
        self.used[id] = true;
        Ok(t)
    }

    fn emit(&mut self, name: String, shape: Vec<usize>, dtype: Dtype, pieces: Vec<Piece>) {
        let nbytes = shape.iter().product::<usize>() * dtype.bytes();
        self.output.push(TensorInfo {
            id: 0,
            name,
            shape,
            dtype,
            nbytes,
            shard: pieces[0].shard,
            offset: pieces[0].offset,
            pieces: coalesce(pieces),
        });
    }

    fn bf16(&mut self, name: String, shape: &[usize]) -> Result<(), String> {
        let pieces = self.take(&name, shape, Dtype::BF16)?.pieces.clone();
        self.emit(name, shape.to_vec(), Dtype::BF16, pieces);
        Ok(())
    }

    fn stack(
        &mut self,
        dst: String,
        prefix: &str,
        parts: &[(&str, usize)],
        cols: usize,
    ) -> Result<(), String> {
        let mut pieces = Vec::new();
        let mut rows = 0;
        for &(name, n) in parts {
            pieces.extend_from_slice(
                &self
                    .take(&format!("{prefix}{name}.weight"), &[n, cols], Dtype::BF16)?
                    .pieces,
            );
            rows += n;
        }
        self.emit(dst, vec![rows, cols], Dtype::BF16, pieces);
        Ok(())
    }

    fn fp8(&mut self, prefix: &str, rows: usize, cols: usize) -> Result<(), String> {
        let name = format!("{prefix}.weight");
        let packed_scale = format!("{name}_scale");
        let scale = self
            .take(
                &format!("{prefix}.qscale_weight"),
                &[rows, cols / 32],
                Dtype::F32,
            )?
            .pieces[0];
        let data = self.take(&name, &[rows, cols], Dtype::BF16)?.pieces[0];
        self.conversions
            .insert(name.clone(), Conversion::Fp8 { scale });
        self.conversions
            .insert(packed_scale.clone(), Conversion::Exponent);
        self.emit(name, vec![rows, cols], Dtype::F8E4M3, vec![data]);
        self.emit(packed_scale, vec![rows, cols / 32], Dtype::U8, vec![scale]);
        Ok(())
    }

    fn connection(&mut self, prefix: &str) -> Result<(), String> {
        for tail in [
            "reader.read_logit",
            "writer.write_logit",
            "writer.discount.retention_logit",
        ] {
            self.bf16(format!("{prefix}.{tail}"), &[NemoConfig::STREAMS])?;
        }
        Ok(())
    }

    fn mixer(
        &mut self,
        cfg: &NemoConfig,
        prefix: &str,
        mixer: NemoMixer,
        wide: bool,
    ) -> Result<(), String> {
        use NemoConfig as C;
        let h = cfg.hidden;
        self.bf16(format!("{prefix}attention_norm.weight"), &[h])?;
        if wide {
            self.connection(&format!("{prefix}attention_connection"))?;
        }
        let p = format!("{prefix}attention.");
        match mixer {
            NemoMixer::Gdp => {
                let q = C::GDP_HEADS * C::GDP_K;
                let k = q * C::GDP_UPDATES;
                let gate = C::GDP_HEADS * C::GDP_V;
                let v = gate * C::GDP_UPDATES;
                self.stack(
                    format!("{p}input.weight"),
                    &p,
                    &[
                        ("wq", q),
                        ("wk", k),
                        ("wv", v),
                        ("wo_gate", gate),
                        ("w_decay", C::GDP_HEADS),
                        ("w_beta", C::GDP_HEADS * C::GDP_UPDATES),
                    ],
                    h,
                )?;
                self.stack(
                    format!("{p}conv1d.weight"),
                    &p,
                    &[("q_conv1d", q), ("k_conv1d", k), ("v_conv1d", v)],
                    C::CONV_KERNEL,
                )?;
                self.bf16(format!("{p}wo.weight"), &[h, gate])?;
                self.bf16(format!("{p}o_norm.weight"), &[gate])?;
                for tail in ["decay.A_log", "decay.dt_bias"] {
                    self.bf16(format!("{p}{tail}"), &[C::GDP_HEADS])?;
                }
            }
            NemoMixer::Sparse => {
                let q = C::SPARSE_HEADS * C::SPARSE_DIM;
                for (part, rows, cols) in [
                    ("wq", q, h),
                    ("wk", C::SPARSE_DIM, h),
                    ("wv", C::SPARSE_DIM, h),
                    ("wo", h, q),
                ] {
                    self.fp8(&format!("{p}{part}"), rows, cols)?;
                }
                let p = format!("{p}indexer.");
                for (norm, width) in [("q_input_norm", h), ("k_norm", C::INDEX_DIM)] {
                    for suffix in ["weight", "bias"] {
                        self.bf16(format!("{p}{norm}.{suffix}"), &[width])?;
                    }
                }
                self.stack(
                    format!("{p}wk_weights.weight"),
                    &p,
                    &[("wk", C::INDEX_DIM), ("weights_proj", C::INDEX_HEADS)],
                    h,
                )?;
                self.fp8(&format!("{p}wq_b"), C::INDEX_HEADS * C::INDEX_DIM, h)?;
            }
        }
        Ok(())
    }

    fn ffn(&mut self, cfg: &NemoConfig, p: &str, moe: bool, wide: bool) -> Result<(), String> {
        let h = cfg.hidden;
        self.bf16(format!("{p}ffn_norm.weight"), &[h])?;
        if wide {
            self.connection(&format!("{p}ffn_connection"))?;
        }
        if !moe {
            self.fp8(&format!("{p}ffn.ffn.w1"), cfg.dense, h)?;
            return self.fp8(&format!("{p}ffn.ffn.w2"), h, cfg.dense);
        }
        let (e, i, l) = (cfg.experts, cfg.expert_hidden, cfg.expert_latent);
        if wide {
            self.bf16(
                format!("{p}shortcut_moe_reader.read_logit"),
                &[NemoConfig::STREAMS],
            )?;
        }
        self.bf16(format!("{p}shortcut_moe_pre_norm.weight"), &[h])?;
        self.stack(
            format!("{p}moe_input.weight"),
            p,
            &[("gate", e), ("routed_expert_down_proj", l)],
            h,
        )?;
        let name = format!("{p}router_biases");
        let pieces = self.take(&name, &[e], Dtype::F32)?.pieces.clone();
        self.emit(name, vec![e], Dtype::F32, pieces);
        self.bf16(format!("{p}routed_expert_norm.weight"), &[l])?;
        self.bf16(format!("{p}routed_expert_up_proj.weight"), &[h, l])?;
        self.fp8(&format!("{p}shared_experts.w1"), i, h)?;
        self.fp8(&format!("{p}shared_experts.w2"), h, i)?;
        // Each expert is a row-major [N,K] matrix (K is contiguous), with
        // adjacent nibbles and a separate equally ordered [N,K/32] scale plane.
        for (proj, rows, cols) in [("w1", i, l), ("w2", l, i)] {
            for (suffix, stride) in [("weight", cols / 2), ("weight_scale", cols / 32)] {
                let mut pieces = Vec::with_capacity(e);
                for expert in 0..e {
                    let name = format!("{p}experts.{expert}.{proj}.{suffix}");
                    pieces.extend_from_slice(&self.take(&name, &[rows, stride], Dtype::U8)?.pieces);
                }
                let out_name = format!("{p}experts.{proj}.{suffix}");
                if proj == "w2" && w2_kmajor_eligible(l, i) {
                    let conv = if suffix == "weight" {
                        Conversion::W2KMajorWeight { n: l, k: i }
                    } else {
                        Conversion::W2KMajorScale { n: l, k: i }
                    };
                    self.conversions.insert(out_name.clone(), conv);
                }
                self.emit(out_name, vec![e, rows, stride], Dtype::U8, pieces);
            }
        }
        Ok(())
    }
}

fn vision_tensor(name: &str, layers: usize) -> bool {
    if layers == 0 {
        return false;
    }
    if matches!(
        name,
        "patch_merger.merging_layer.weight"
            | "pre_mm_projector_norm.weight"
            | "vision_language_adapter.w_in.weight"
            | "vision_language_adapter.w_out.weight"
            | "vision_encoder.ln_pre.weight"
            | "vision_encoder.patch_conv.weight"
    ) {
        return true;
    }
    name.strip_prefix("vision_encoder.transformer.layers.")
        .and_then(|s| s.split_once('.'))
        .is_some_and(|(layer, tail)| {
            layer.parse::<usize>().is_ok_and(|i| i < layers)
                && matches!(
                    tail,
                    "attention.wk.weight"
                        | "attention.wo.weight"
                        | "attention.wq.weight"
                        | "attention.wv.weight"
                        | "attention_norm.weight"
                        | "feed_forward.w1.weight"
                        | "feed_forward.w2.weight"
                        | "feed_forward.w3.weight"
                        | "ffn_norm.weight"
                )
        })
}

pub(crate) fn adapt(
    cfg: &NemoConfig,
    infos: &mut Vec<TensorInfo>,
    index: &mut HashMap<String, usize>,
) -> Result<(NemoInventory, HashMap<usize, Conversion>), String> {
    let mut inv = NemoInventory {
        source_tensors: infos.len(),
        ..Default::default()
    };
    let mut layout = Layout {
        infos,
        index,
        used: vec![false; infos.len()],
        output: Vec::new(),
        conversions: HashMap::new(),
    };
    let h = cfg.hidden;
    for name in ["tok_embeddings.weight", "output.weight"] {
        layout.bf16(name.into(), &[cfg.vocab, h])?;
    }
    layout.bf16("norm.weight".into(), &[h])?;
    layout.bf16(
        "wide_residual_readout.read_logit".into(),
        &[NemoConfig::STREAMS],
    )?;
    for block in &cfg.blocks {
        let prefix = format!("layers.{}.", block.sublayer);
        layout.mixer(cfg, &prefix, block.mixer, true)?;
        match block.ffn {
            Some(NemoFfn::Dense(i)) => layout.ffn(cfg, &format!("layers.{i}."), false, true)?,
            Some(NemoFfn::Moe) => layout.ffn(cfg, &prefix, true, true)?,
            None => {}
        }
    }
    if cfg.mtp_layers != 0 {
        let start = layout.output.len();
        layout.fp8("mtp_linear", h, 2 * h)?;
        for name in ["mtp_norm", "mtp_norm_e", "mtp_norm_h"] {
            layout.bf16(format!("{name}.weight"), &[h])?;
        }
        layout.mixer(cfg, "mtp_layers.0.", NemoMixer::Sparse, false)?;
        layout.ffn(cfg, "mtp_layers.0.", true, false)?;
        inv.mtp_bytes = layout.output[start..].iter().map(|t| t.nbytes as u64).sum();
        inv.mtp_tensors = infos
            .iter()
            .filter(|t| layout.used[t.id] && t.name.starts_with("mtp_"))
            .count();
    }
    let mut unknown = Vec::new();
    for t in infos.iter().filter(|t| !layout.used[t.id]) {
        if vision_tensor(&t.name, cfg.vision_layers) {
            inv.vision_bytes += t.nbytes as u64;
            inv.vision_tensors += 1;
        } else {
            unknown.push(t.name.as_str());
        }
    }
    if !unknown.is_empty() {
        return Err(format!(
            "{} unrecognized NemoChonk tensors: {}",
            unknown.len(),
            unknown.join(", ")
        ));
    }
    // Keep the vision/projector tensors in the store (unabsorbed) so the
    // vision tower can load them lazily; the fused trunk tensors drop their
    // source rows.
    let absorbed: Vec<bool> = layout.used.clone();
    let (output, conversions) = (layout.output, layout.conversions);
    replace_with_fused(
        infos,
        index,
        absorbed,
        output,
        "NemoChonk tensors",
    )?;
    Ok((
        inv,
        conversions
            .into_iter()
            .map(|(name, conv)| (index[&name], conv))
            .collect(),
    ))
}

pub(crate) fn exponent(scale: [u8; 4]) -> Result<u8, &'static str> {
    let bits = u32::from_le_bytes(scale);
    // E8M0 code zero represents 2^-127, a subnormal in FP32.
    if bits == 0x0040_0000 {
        return Ok(0);
    }
    let exp = (bits >> 23) as u8;
    if bits & 0x807f_ffff != 0 || exp == 0 || exp == 255 {
        return Err(
            "qscale_weight must contain positive finite powers of two representable in UE8M0",
        );
    }
    Ok(exp)
}

pub(crate) fn quantize(bf16: &[u8], scales: &[u8], out: &mut [u8]) -> Result<(), &'static str> {
    for ((input, scale), output) in bf16
        .as_chunks::<64>()
        .0
        .iter()
        .zip(scales.as_chunks::<4>().0)
        .zip(out.as_chunks_mut::<32>().0)
    {
        let exp = exponent(*scale)?;
        let reciprocal = f64::from_bits(u64::from(1150 - u16::from(exp)) << 52);
        for (raw, result) in input.as_chunks::<2>().0.iter().zip(output) {
            let source = u16::from_le_bytes(*raw);
            if source & 0x7f80 == 0x7f80 {
                return Err("non-finite BF16 weight in MXFP8 matrix");
            }
            let weight = f32::from_bits(u32::from(source & 0x7fff) << 16);
            let x = (f64::from(weight) * reciprocal) as f32;
            let bits = x.to_bits();
            let code = if x < 0.015625 {
                (x * 512.0).round_ties_even() as u8
            } else if x >= 448.0 {
                126
            } else {
                // Retain three fraction bits and round ties toward the even code.
                (((bits + 0x7ffff + ((bits >> 20) & 1)) >> 20) - (120 << 3)) as u8
            };
            *result = code | ((source >> 8) as u8 & 0x80);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weight_rounding_covers_ties_clamp_and_scale_refusal() {
        let weights = [
            1.0625f32,
            1.1875,
            -1.0625,
            -1.1875,
            0.0009765625,
            -0.0009765625,
            0.0029296875,
            448.0,
            -512.0,
            -0.0,
            0.0146484375,
        ];
        let mut bf16 = [0u8; 64];
        for (dst, w) in bf16.as_chunks_mut::<2>().0.iter_mut().zip(weights) {
            dst.copy_from_slice(&((w.to_bits() >> 16) as u16).to_le_bytes());
        }
        let mut codes = [0u8; 32];
        quantize(&bf16, &1.0f32.to_le_bytes(), &mut codes).unwrap();
        assert_eq!(
            codes[..weights.len()],
            [0x38, 0x3a, 0xb8, 0xba, 0, 0x80, 2, 0x7e, 0xfe, 0x80, 8]
        );
        assert!(quantize(&bf16, &3.0f32.to_le_bytes(), &mut codes).is_err());
        assert!(exponent(0.0f32.to_le_bytes()).is_err());
        assert_eq!(exponent(0x0040_0000u32.to_le_bytes()), Ok(0));
    }
}
