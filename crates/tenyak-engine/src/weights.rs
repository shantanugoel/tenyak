//! Weight registry: resolves every tensor the forward pass needs, and checks
//! its shape against the config before the first token is ever run.
//!
//! Tensors are referenced by id into the [`ModelStore`]; nothing is copied
//! until the forward pass asks for a device pointer, so opening a model is
//! just `mmap` plus this resolution pass.

use std::os::raw::c_void;
use std::sync::Arc;

use tenyak_cuda::bufspec::BufRow;
use tenyak_cuda::{memcpy_async, DeviceBuf, Stream, MEMCPY_DEVICE_TO_DEVICE, MEMCPY_DEVICE_TO_HOST};
use tenyak_model::{Dtype, ModelStore, QuantFormat, TensorId, TextConfig, WeightMatrix, FP8_BLOCK};

/// One device buffer of at least `min_bytes` holding the tensors `ids`
/// back to back (a fused `[q; k; v]` or `[gate; up]` weight), copied on the
/// device from their resident copies.
///
/// Packing on the host instead reads every source from the checkpoint's mmap,
/// and a weight that is already resident -- mapped from a `tenyak-hold`
/// holder, or promoted by the warmer -- has had its file pages evicted
/// (`drop_source_range`), so the host read goes back to NVMe: about a second
/// of an Inkling-2-Mini warm start (issue #54).  The sources are weights the
/// warmer promotes anyway, so this costs no memory a cold boot does not
/// already spend.
pub fn concat_resident(store: &ModelStore, ids: &[usize], min_bytes: usize, what: &'static str) -> Result<DeviceBuf, String> {
    let row = concat_row(store, ids, min_bytes, what);
    concat_resident_row(store, ids, row.spec.bytes, what)
}

/// The request a [`concat_resident`] buffer is made from: the sources' own
/// lengths in the store's metadata, at least the caller's minimum.  Pure: no
/// allocation, no device.
pub fn concat_row(store: &ModelStore, ids: &[usize], min_bytes: usize, name: &'static str) -> BufRow {
    let total: usize = ids.iter().map(|&id| store.infos()[id].nbytes).sum();
    BufRow::device(name, total.max(min_bytes))
}

/// [`concat_resident`] for a row that already says how long the buffer is:
/// the sources are copied on the device, back to back, in the order given.
pub fn concat_resident_row(store: &ModelStore, ids: &[usize], bytes: usize, what: &str) -> Result<DeviceBuf, String> {
    let total: usize = ids.iter().map(|&id| store.infos()[id].nbytes).sum();
    if bytes < total {
        return Err(format!("{what}: the row asks for {bytes} bytes, the sources are {total}"));
    }
    let buf = DeviceBuf::new(bytes).map_err(|e| format!("{what} alloc: cuda {e}"))?;
    let stream = Stream::new().map_err(|e| format!("{what} stream: cuda {e}"))?;
    let mut off = 0usize;
    for &id in ids {
        let n = store.infos()[id].nbytes;
        let src = store.device_ptr(id)?;
        let dst = unsafe { (buf.as_ptr() as *mut u8).add(off) } as *mut c_void;
        memcpy_async(dst, src, n, MEMCPY_DEVICE_TO_DEVICE, &stream).map_err(|e| format!("{what} copy: cuda {e}"))?;
        off += n;
    }
    stream.sync().map_err(|e| format!("{what} sync: cuda {e}"))?;
    Ok(buf)
}

/// A resident tensor's bytes, read back from the device (for a small
/// host-side transform; see [`concat_resident`] for why not from the mmap).
pub fn resident_bytes(store: &ModelStore, id: usize, what: &str) -> Result<Vec<u8>, String> {
    let n = store.infos()[id].nbytes;
    let mut out = vec![0u8; n];
    let stream = Stream::new().map_err(|e| format!("{what} stream: cuda {e}"))?;
    let src = store.device_ptr(id)?;
    memcpy_async(out.as_mut_ptr() as *mut c_void, src, n, MEMCPY_DEVICE_TO_HOST, &stream)
        .map_err(|e| format!("{what} read-back: cuda {e}"))?;
    stream.sync().map_err(|e| format!("{what} sync: cuda {e}"))?;
    Ok(out)
}

const PREFIX: &str = "model.language_model.";

#[derive(Debug, Clone, Copy)]
pub struct HcWeights {
    /// `hc_norm.weight`, `[hc_count * hidden]`
    pub norm: usize,
    /// `input_mix_weight_down.weight`, `[hc_lowrank, hc_count * hidden]`
    pub down: WeightMatrix,
    /// `input_mix_weight_up.weight`, `[hc_count * hidden, hc_lowrank]`
    pub up: WeightMatrix,
    /// `block_inject_weight.weight`, `[hc_count, hc_count * hidden]`; absent
    /// on the final `hyper_connection_mixer`.
    pub inject: Option<WeightMatrix>,
}

#[derive(Debug, Clone, Copy)]
pub struct GdnWeights {
    pub in_proj_qkv: WeightMatrix,
    pub in_proj_z: WeightMatrix,
    pub in_proj_b: WeightMatrix,
    pub in_proj_a: WeightMatrix,
    /// `conv1d.weight`, `[conv_dim, 1, kernel]`
    pub conv: usize,
    pub a_log: usize,
    pub dt_bias: usize,
    /// `norm.weight`, `[head_v_dim]` — scaled directly, **not** `1 + w`.
    pub norm: usize,
    pub out_proj: WeightMatrix,
}

#[derive(Debug, Clone, Copy)]
pub struct QsaWeights {
    /// `[num_heads * head_dim * 2, hidden]`: queries then the sigmoid gate.
    pub q_proj: WeightMatrix,
    pub k_proj: WeightMatrix,
    pub v_proj: WeightMatrix,
    pub o_proj: WeightMatrix,
    pub q_norm: usize,
    pub k_norm: usize,
    /// `indexer.index_qk_proj.weight`, `[(n_heads + kv_heads) * dim, hidden]`
    pub index_qk_proj: WeightMatrix,
    pub index_q_norm: usize,
    pub index_k_norm: usize,
}

/// Validate the expert projection pair: matched BF16 gives no scales, a
/// matched FP8-block pair gives its `(gate_up_scale, down_scale)` ids in that
/// order, and every other pair is refused.
pub(crate) fn expert_scale_pair(
    gate_up: WeightMatrix,
    down: WeightMatrix,
) -> Result<Option<(TensorId, TensorId)>, String> {
    match (gate_up.format, down.format) {
        (QuantFormat::Bf16, QuantFormat::Bf16) => Ok(None),
        (
            QuantFormat::Fp8Block128 { scale: gate_up_scale },
            QuantFormat::Fp8Block128 { scale: down_scale },
        ) => Ok(Some((gate_up_scale, down_scale))),
        (g, d) => Err(format!(
            "expert weights must be a matched pair (bf16 or FP8-block): gate_up_proj {g:?}, down_proj {d:?}"
        )),
    }
}

/// The single binary weight-format tag per validated pair: 0 bf16, 1 FP8-block.
pub(crate) fn expert_format_bit(gate_up: WeightMatrix, down: WeightMatrix) -> u64 {
    expert_scale_pair(gate_up, down)
        .expect("validated by Resolver::moe")
        .is_some() as u64
}

/// Hash a drafter's MoE format the way the Qwen4 fingerprint does: presence
/// marker, then the pair's format tag (0/1).
pub(crate) fn hash_drafter_format(h: &mut crate::util::Sha256, moe: Option<&Qwen4MoeWeights>) {
    match moe {
        Some(m) => {
            h.update_u64(1);
            h.update_u64(expert_format_bit(m.gate_up_proj, m.down_proj));
        }
        None => h.update_u64(0),
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4MoeWeights {
    pub router: WeightMatrix,
    /// Stacked `[E, 2*I, H]` (`WeightMatrix::bf16` or `Fp8Block128`).
    pub gate_up_proj: WeightMatrix,
    /// Stacked `[E, H, I]`.
    pub down_proj: WeightMatrix,
    pub shared_gate_proj: WeightMatrix,
    pub shared_up_proj: WeightMatrix,
    pub shared_down_proj: WeightMatrix,
    /// `shared_expert_gate.weight`, `[1, hidden]`
    pub shared_gate: WeightMatrix,
}

#[derive(Debug, Clone, Copy)]
pub struct PleWeights {
    pub key_proj: WeightMatrix,
    pub value_proj: WeightMatrix,
    pub norm_key: usize,
    pub norm_query: usize,
    pub norm_conv: usize,
    /// `conv1d.weight`, `[hc_count * hidden, 1, kernel]`
    pub conv: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct Qwen4LayerWeights {
    pub attn_hc: HcWeights,
    pub mlp_hc: HcWeights,
    pub gdn: Option<GdnWeights>,
    pub qsa: Option<QsaWeights>,
    pub moe: Qwen4MoeWeights,
    pub ple: Option<PleWeights>,
}

pub struct Qwen4Weights {
    pub store: Arc<ModelStore>,
    pub embed_tokens: WeightMatrix,
    pub lm_head: WeightMatrix,
    pub final_hc: HcWeights,
    pub layers: Vec<Qwen4LayerWeights>,
    /// The MTP (multi-token prediction) head, when the checkpoint has one.
    ///
    /// `Qwen/Qwen4-35B-A3B` ships a one-layer `mtp.*` head; a checkpoint
    /// without it (the oracle's tiny model before the MTP weights were added)
    /// simply has `None` here.
    pub mtp: Option<MtpWeights>,
}

/// The MTP head's own weights.
///
/// The head is one decoder layer with its own hyper-connections, its own QSA
/// sparse attention (indexer included) and its own 256-expert MoE, plus the
/// two "pre-FC" projections that fuse the token embedding with the trunk's
/// hc-wide hidden state.  It shares the trunk's `embed_tokens` and `lm_head`.
#[derive(Debug, Clone, Copy)]
pub struct MtpWeights {
    /// `fc_embedding.weight`, `[hidden, hidden]`
    pub fc_embedding: WeightMatrix,
    /// `fc_hidden.weight`, `[hidden, hidden]`, shared by every HC stream.
    pub fc_hidden: WeightMatrix,
    /// `pre_fc_norm_embedding.weight`, `[hidden]`
    pub pre_fc_norm_embedding: usize,
    /// `pre_fc_norm_hidden.weight`, `[hc_count * hidden]`
    pub pre_fc_norm_hidden: usize,
    /// `hyper_connection_mixer`, mix-only (no `block_inject_weight`).
    pub mixer: HcWeights,
    pub attn_hc: HcWeights,
    pub mlp_hc: HcWeights,
    pub qsa: QsaWeights,
    pub moe: Qwen4MoeWeights,
}

struct Resolver<'a> {
    store: &'a ModelStore,
}

impl<'a> Resolver<'a> {
    /// Resolve and check the shape, so a config/checkpoint disagreement fails
    /// at load instead of as a silent wrong answer later.
    fn shaped(&self, name: &str, want: &[usize]) -> Result<usize, String> {
        self.typed(name, want, Dtype::BF16)
    }

    /// A BF16 weight matrix handle after the same shape and dtype checks.
    fn mat(&self, name: &str, want: &[usize]) -> Result<WeightMatrix, String> {
        Ok(WeightMatrix::bf16(self.shaped(name, want)?))
    }

    /// [`Self::shaped`] for a dtype other than bf16.  Every tensor's dtype is
    /// checked: a quantised checkpoint that quantises something the engine
    /// reads as bf16 must fail here, not compute garbage.
    fn typed(&self, name: &str, want: &[usize], dtype: Dtype) -> Result<usize, String> {
        let t = self.store.require(name)?;
        if t.shape != want {
            return Err(format!(
                "{name}: shape {:?} does not match the expected {:?}",
                t.shape, want
            ));
        }
        if t.dtype != dtype {
            return Err(format!(
                "{name}: dtype {:?}, but the engine reads it as {dtype:?}",
                t.dtype
            ));
        }
        Ok(t.id)
    }

    /// An MoE block's weights (`m` ends in `mlp.`): bf16 or FP8 experts,
    /// decided by the checkpoint's dtype.
    fn moe(&self, m: &str, cfg: &TextConfig) -> Result<Qwen4MoeWeights, String> {
        let (e, h, i) = (cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size);
        let si = cfg.shared_expert_intermediate_size;
        let gu = format!("{m}experts.gate_up_proj");
        let dn = format!("{m}experts.down_proj");
        let (gate_up_proj, down_proj) = match self.store.require(&gu)?.dtype {
            Dtype::BF16 => (
                WeightMatrix::bf16(self.shaped(&gu, &[e, 2 * i, h])?),
                WeightMatrix::bf16(self.shaped(&dn, &[e, h, i])?),
            ),
            Dtype::F8E4M3 => {
                let (bi, bh) = (i.div_ceil(FP8_BLOCK), h.div_ceil(FP8_BLOCK));
                let gate_up = self.typed(&gu, &[e, 2 * i, h], Dtype::F8E4M3)?;
                let down = self.typed(&dn, &[e, h, i], Dtype::F8E4M3)?;
                let gate_up_scale =
                    self.typed(&format!("{gu}_scale_inv"), &[e, 2 * bi, bh], Dtype::F32)?;
                let down_scale =
                    self.typed(&format!("{dn}_scale_inv"), &[e, bh, bi], Dtype::F32)?;
                (
                    WeightMatrix::new(gate_up, QuantFormat::Fp8Block128 { scale: gate_up_scale }),
                    WeightMatrix::new(down, QuantFormat::Fp8Block128 { scale: down_scale }),
                )
            }
            d => return Err(format!("{gu}: expert weights in {d:?} are not supported")),
        };
        Ok(Qwen4MoeWeights {
            router: self.mat(&format!("{m}gate.weight"), &[e, h])?,
            gate_up_proj,
            down_proj,
            shared_gate_proj: self.mat(&format!("{m}shared_expert.gate_proj.weight"), &[si, h])?,
            shared_up_proj: self.mat(&format!("{m}shared_expert.up_proj.weight"), &[si, h])?,
            shared_down_proj: self.mat(&format!("{m}shared_expert.down_proj.weight"), &[h, si])?,
            shared_gate: self.mat(&format!("{m}shared_expert_gate.weight"), &[1, h])?,
        })
    }

    fn hc(&self, module: &str, cfg: &TextConfig, with_inject: bool) -> Result<HcWeights, String> {
        let hdim = cfg.hc_count * cfg.hidden_size;
        Ok(HcWeights {
            norm: self.shaped(&format!("{module}.hc_norm.weight"), &[hdim])?,
            down: self.mat(
                &format!("{module}.input_mix_weight_down.weight"),
                &[cfg.hc_lowrank, hdim],
            )?,
            up: self.mat(
                &format!("{module}.input_mix_weight_up.weight"),
                &[hdim, cfg.hc_lowrank],
            )?,
            inject: if with_inject {
                Some(self.mat(&format!("{module}.block_inject_weight.weight"), &[cfg.hc_count, hdim])?)
            } else {
                None
            },
        })
    }

    /// Resolve the MTP head, if the checkpoint has one.
    ///
    /// The head lives at the *top level* of the checkpoint (`mtp.*`, not
    /// `model.language_model.mtp.*`), and every tensor it needs has the same
    /// shape as its trunk counterpart — the head is a copy of the trunk's
    /// architecture with its own weights.
    fn mtp(&self, cfg: &TextConfig) -> Result<Option<MtpWeights>, String> {
        if self.store.require("mtp.fc_embedding.weight").is_err() {
            return Ok(None);
        }
        let h = cfg.hidden_size;
        let hdim = cfg.hc_count * h;
        let hd = cfg.head_dim();
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;
        let idx_h = cfg.indexer_n_heads.ok_or("indexer_n_heads missing")?;
        let idx_d = cfg.indexer_head_dim;

        let lp = "mtp.layers.0.";
        let sa = format!("{lp}self_attn.");
        let qsa = QsaWeights {
            q_proj: self.mat(&format!("{sa}q_proj.weight"), &[nh * hd * 2, h])?,
            k_proj: self.mat(&format!("{sa}k_proj.weight"), &[nkv * hd, h])?,
            v_proj: self.mat(&format!("{sa}v_proj.weight"), &[nkv * hd, h])?,
            o_proj: self.mat(&format!("{sa}o_proj.weight"), &[h, nh * hd])?,
            q_norm: self.shaped(&format!("{sa}q_norm.weight"), &[hd])?,
            k_norm: self.shaped(&format!("{sa}k_norm.weight"), &[hd])?,
            index_qk_proj: self.mat(
                &format!("{sa}indexer.index_qk_proj.weight"),
                &[(idx_h + cfg.indexer_kv_heads) * idx_d, h],
            )?,
            index_q_norm: self.shaped(&format!("{sa}indexer.q_layernorm.weight"), &[idx_d])?,
            index_k_norm: self.shaped(&format!("{sa}indexer.k_layernorm.weight"), &[idx_d])?,
        };
        let moe = self.moe(&format!("{lp}mlp."), cfg)?;

        Ok(Some(MtpWeights {
            fc_embedding: self.mat("mtp.fc_embedding.weight", &[h, h])?,
            fc_hidden: self.mat("mtp.fc_hidden.weight", &[h, h])?,
            pre_fc_norm_embedding: self.shaped("mtp.pre_fc_norm_embedding.weight", &[h])?,
            pre_fc_norm_hidden: self.shaped("mtp.pre_fc_norm_hidden.weight", &[hdim])?,
            mixer: self.hc("mtp.hyper_connection_mixer", cfg, false)?,
            attn_hc: self.hc(&format!("{lp}attn_hyper_connection"), cfg, true)?,
            mlp_hc: self.hc(&format!("{lp}mlp_hyper_connection"), cfg, true)?,
            qsa,
            moe,
        }))
    }
}

impl Qwen4Weights {
    pub fn resolve(store: Arc<ModelStore>, cfg: &TextConfig) -> Result<Self, String> {
        let r = Resolver { store: &store };
        let h = cfg.hidden_size;
        let hdim = cfg.hc_count * h;

        let embed_tokens = r.mat(&format!("{PREFIX}embed_tokens.weight"), &[cfg.vocab_size, h])?;
        let lm_head = r.mat("lm_head.weight", &[cfg.vocab_size, h])?;
        let final_hc = r.hc(&format!("{PREFIX}hyper_connection_mixer"), cfg, false)?;

        let key_dim = cfg.linear_key_head_dim * cfg.linear_num_key_heads;
        let val_dim = cfg.linear_value_head_dim * cfg.linear_num_value_heads;
        let conv_dim = key_dim * 2 + val_dim;
        let hd = cfg.head_dim();
        let nh = cfg.num_attention_heads;
        let nkv = cfg.num_key_value_heads;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("{PREFIX}layers.{l}.");
            let attn_hc = r.hc(&format!("{lp}attn_hyper_connection"), cfg, true)?;
            let mlp_hc = r.hc(&format!("{lp}mlp_hyper_connection"), cfg, true)?;

            let gdn = if cfg.is_full_attention(l) {
                None
            } else {
                let m = format!("{lp}linear_attn.");
                Some(GdnWeights {
                    in_proj_qkv: r.mat(&format!("{m}in_proj_qkv.weight"), &[conv_dim, h])?,
                    in_proj_z: r.mat(&format!("{m}in_proj_z.weight"), &[val_dim, h])?,
                    in_proj_b: r.mat(&format!("{m}in_proj_b.weight"), &[cfg.linear_num_value_heads, h])?,
                    in_proj_a: r.mat(&format!("{m}in_proj_a.weight"), &[cfg.linear_num_value_heads, h])?,
                    conv: r.shaped(
                        &format!("{m}conv1d.weight"),
                        &[conv_dim, 1, cfg.linear_conv_kernel_dim],
                    )?,
                    a_log: r.shaped(&format!("{m}A_log"), &[cfg.linear_num_value_heads])?,
                    dt_bias: r.shaped(&format!("{m}dt_bias"), &[cfg.linear_num_value_heads])?,
                    norm: r.shaped(&format!("{m}norm.weight"), &[cfg.linear_value_head_dim])?,
                    out_proj: r.mat(&format!("{m}out_proj.weight"), &[h, val_dim])?,
                })
            };

            let qsa = if cfg.is_full_attention(l) {
                let m = format!("{lp}self_attn.");
                let idx_h = cfg.indexer_n_heads.ok_or("indexer_n_heads missing")?;
                let idx_d = cfg.indexer_head_dim;
                Some(QsaWeights {
                    q_proj: r.mat(&format!("{m}q_proj.weight"), &[nh * hd * 2, h])?,
                    k_proj: r.mat(&format!("{m}k_proj.weight"), &[nkv * hd, h])?,
                    v_proj: r.mat(&format!("{m}v_proj.weight"), &[nkv * hd, h])?,
                    o_proj: r.mat(&format!("{m}o_proj.weight"), &[h, nh * hd])?,
                    q_norm: r.shaped(&format!("{m}q_norm.weight"), &[hd])?,
                    k_norm: r.shaped(&format!("{m}k_norm.weight"), &[hd])?,
                    index_qk_proj: r.mat(
                        &format!("{m}indexer.index_qk_proj.weight"),
                        &[(idx_h + cfg.indexer_kv_heads) * idx_d, h],
                    )?,
                    index_q_norm: r.shaped(&format!("{m}indexer.q_layernorm.weight"), &[idx_d])?,
                    index_k_norm: r.shaped(&format!("{m}indexer.k_layernorm.weight"), &[idx_d])?,
                })
            } else {
                None
            };

            let moe = r.moe(&format!("{lp}mlp."), cfg)?;

            let ple = match cfg.ple_index_for_layer(l) {
                None => None,
                Some(_) => {
                    let m = format!("{lp}ple.");
                    let pe = cfg.ple_embed_dim();
                    Some(PleWeights {
                        key_proj: r.mat(&format!("{m}key_proj.weight"), &[hdim, pe])?,
                        value_proj: r.mat(&format!("{m}value_proj.weight"), &[h, pe])?,
                        norm_key: r.shaped(&format!("{m}norm_key.weight"), &[hdim])?,
                        norm_query: r.shaped(&format!("{m}norm_query.weight"), &[hdim])?,
                        norm_conv: r.shaped(&format!("{m}norm_conv.weight"), &[hdim])?,
                        conv: r.shaped(
                            &format!("{m}conv1d.weight"),
                            &[hdim, 1, cfg.ple_conv_kernel_size],
                        )?,
                    })
                }
            };

            layers.push(Qwen4LayerWeights {
                attn_hc,
                mlp_hc,
                gdn,
                qsa,
                moe,
                ple,
            });
        }

        let mtp = r.mtp(cfg)?;
        Ok(Self {
            store,
            embed_tokens,
            lm_head,
            final_hc,
            layers,
            mtp,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn moe(gate_up: WeightMatrix, down: WeightMatrix) -> Qwen4MoeWeights {
        Qwen4MoeWeights {
            router: WeightMatrix::bf16(1),
            gate_up_proj: gate_up,
            down_proj: down,
            shared_gate_proj: WeightMatrix::bf16(2),
            shared_up_proj: WeightMatrix::bf16(3),
            shared_down_proj: WeightMatrix::bf16(4),
            shared_gate: WeightMatrix::bf16(5),
        }
    }

    fn fp8(data: TensorId, scale: TensorId) -> WeightMatrix {
        WeightMatrix::new(data, QuantFormat::Fp8Block128 { scale })
    }

    #[test]
    fn expert_pair_accepts_matched_bf16_and_fp8_and_rejects_every_other_pair() {
        let bf16 = WeightMatrix::bf16(10);
        assert_eq!(expert_scale_pair(bf16, WeightMatrix::bf16(11)), Ok(None));

        // matched FP8 with distinct scale ids keeps the gate_up/down order
        let up = fp8(20, 21);
        let down = fp8(22, 23);
        assert_eq!(expert_scale_pair(up, down), Ok(Some((21, 23))));
        assert_eq!(expert_scale_pair(down, up), Ok(Some((23, 21))));
        assert_eq!(expert_scale_pair(fp8(20, 21), fp8(22, 21)), Ok(Some((21, 21))));

        // mixed and swapped pairs are refused
        for (a, b) in [(bf16, up), (up, bf16), (up, WeightMatrix::f32(22)), (WeightMatrix::f32(20), down)] {
            let e = expert_scale_pair(a, b).unwrap_err();
            assert!(e.contains("matched pair"), "{e}");
        }
        // unsupported formats are refused even when both sides agree
        for (a, b) in [
            (WeightMatrix::f32(20), WeightMatrix::f32(22)),
            (
                WeightMatrix::new(20, QuantFormat::Mxfp8 { scale: 21 }),
                WeightMatrix::new(22, QuantFormat::Mxfp8 { scale: 23 }),
            ),
            (
                WeightMatrix::new(20, QuantFormat::Nvfp4 { scale: 21, amax: 24, denom: 25 }),
                WeightMatrix::new(22, QuantFormat::Nvfp4 { scale: 23, amax: 26, denom: 27 }),
            ),
        ] {
            assert!(expert_scale_pair(a, b).is_err());
        }
    }

    #[test]
    fn binary_format_tags_pin_bf16_fp8_and_synthetic_fp8_mtp() {
        let bf16 = moe(WeightMatrix::bf16(10), WeightMatrix::bf16(11));
        let fp8 = moe(fp8(20, 21), fp8(22, 23));
        // trunk per-layer tag: 0 bf16, 1 FP8-block
        assert_eq!(expert_format_bit(bf16.gate_up_proj, bf16.down_proj), 0);
        assert_eq!(expert_format_bit(fp8.gate_up_proj, fp8.down_proj), 1);
        // the exact bytes a drafter hashes: absence, bf16 MTP, synthetic FP8 MTP
        let hex = |moe: Option<&Qwen4MoeWeights>| {
            let mut h = crate::util::Sha256::new();
            hash_drafter_format(&mut h, moe);
            h.finish().iter().map(|b| format!("{b:02x}")).collect::<String>()
        };
        assert_eq!(hex(None), "af5570f5a1810b7af78caf4bc70a660f0df51e42baf91d4de5b2328de0e83dfc");
        assert_eq!(hex(Some(&bf16)), "4cbbd8ca5215b8d161aec181a74b694f4e24b001d5b081dc0030ed797a8973e0");
        assert_eq!(hex(Some(&fp8)), "814dd7b9784d57c15b9c2972e9b4fd6cf7e164f8162a934bdb2452a413dab1f7");
    }
}
