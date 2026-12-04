//! Weight registry: resolves every tensor the forward pass needs, and checks
//! its shape against the config before the first token is ever run.
//!
//! Tensors are referenced by id into the [`ModelStore`]; nothing is copied
//! until the forward pass asks for a device pointer, so opening a model is
//! just `mmap` plus this resolution pass.

use std::sync::Arc;

use tenyak_model::{ModelStore, TextConfig};

const PREFIX: &str = "model.language_model.";

#[derive(Debug, Clone, Copy)]
pub struct HcWeights {
    /// `hc_norm.weight`, `[hc_count * hidden]`
    pub norm: usize,
    /// `input_mix_weight_down.weight`, `[hc_lowrank, hc_count * hidden]`
    pub down: usize,
    /// `input_mix_weight_up.weight`, `[hc_count * hidden, hc_lowrank]`
    pub up: usize,
    /// `block_inject_weight.weight`, `[hc_count, hc_count * hidden]`; absent
    /// on the final `hyper_connection_mixer`.
    pub inject: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
pub struct GdnWeights {
    pub in_proj_qkv: usize,
    pub in_proj_z: usize,
    pub in_proj_b: usize,
    pub in_proj_a: usize,
    /// `conv1d.weight`, `[conv_dim, 1, kernel]`
    pub conv: usize,
    pub a_log: usize,
    pub dt_bias: usize,
    /// `norm.weight`, `[head_v_dim]` — scaled directly, **not** `1 + w`.
    pub norm: usize,
    pub out_proj: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct QsaWeights {
    /// `[num_heads * head_dim * 2, hidden]`: queries then the sigmoid gate.
    pub q_proj: usize,
    pub k_proj: usize,
    pub v_proj: usize,
    pub o_proj: usize,
    pub q_norm: usize,
    pub k_norm: usize,
    /// `indexer.index_qk_proj.weight`, `[(n_heads + kv_heads) * dim, hidden]`
    pub index_qk_proj: usize,
    pub index_q_norm: usize,
    pub index_k_norm: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct MoeWeights {
    pub router: usize,
    /// Stacked `[E, 2*I, H]`; the per-expert checkpoint layout is not supported
    /// (the released model ships stacked, as does the oracle's stacked variant).
    pub gate_up_proj: usize,
    /// Stacked `[E, H, I]`
    pub down_proj: usize,
    pub shared_gate_proj: usize,
    pub shared_up_proj: usize,
    pub shared_down_proj: usize,
    /// `shared_expert_gate.weight`, `[1, hidden]`
    pub shared_gate: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct PleWeights {
    pub key_proj: usize,
    pub value_proj: usize,
    pub norm_key: usize,
    pub norm_query: usize,
    pub norm_conv: usize,
    /// `conv1d.weight`, `[hc_count * hidden, 1, kernel]`
    pub conv: usize,
}

#[derive(Debug, Clone, Copy)]
pub struct LayerWeights {
    pub attn_hc: HcWeights,
    pub mlp_hc: HcWeights,
    pub gdn: Option<GdnWeights>,
    pub qsa: Option<QsaWeights>,
    pub moe: MoeWeights,
    pub ple: Option<PleWeights>,
}

pub struct Weights {
    pub store: Arc<ModelStore>,
    pub embed_tokens: usize,
    pub lm_head: usize,
    pub final_hc: HcWeights,
    pub layers: Vec<LayerWeights>,
}

struct Resolver<'a> {
    store: &'a ModelStore,
}

impl<'a> Resolver<'a> {
    fn id(&self, name: &str) -> Result<usize, String> {
        self.store.require(name).map(|t| t.id)
    }

    /// Resolve and check the shape, so a config/checkpoint disagreement fails
    /// at load instead of as a silent wrong answer later.
    fn shaped(&self, name: &str, want: &[usize]) -> Result<usize, String> {
        let t = self.store.require(name)?;
        if t.shape != want {
            return Err(format!(
                "{name}: shape {:?} does not match the expected {:?}",
                t.shape, want
            ));
        }
        Ok(t.id)
    }

    fn hc(&self, module: &str, cfg: &TextConfig, with_inject: bool) -> Result<HcWeights, String> {
        let hdim = cfg.hc_count * cfg.hidden_size;
        Ok(HcWeights {
            norm: self.shaped(&format!("{module}.hc_norm.weight"), &[hdim])?,
            down: self.shaped(
                &format!("{module}.input_mix_weight_down.weight"),
                &[cfg.hc_lowrank, hdim],
            )?,
            up: self.shaped(
                &format!("{module}.input_mix_weight_up.weight"),
                &[hdim, cfg.hc_lowrank],
            )?,
            inject: if with_inject {
                Some(self.shaped(&format!("{module}.block_inject_weight.weight"), &[cfg.hc_count, hdim])?)
            } else {
                None
            },
        })
    }
}

impl Weights {
    pub fn resolve(store: Arc<ModelStore>, cfg: &TextConfig) -> Result<Self, String> {
        let r = Resolver { store: &store };
        let h = cfg.hidden_size;
        let hdim = cfg.hc_count * h;

        let embed_tokens = r.shaped(&format!("{PREFIX}embed_tokens.weight"), &[cfg.vocab_size, h])?;
        let lm_head = r.shaped("lm_head.weight", &[cfg.vocab_size, h])?;
        let final_hc = r.hc(&format!("{PREFIX}hyper_connection_mixer"), cfg, false)?;

        let key_dim = cfg.linear_key_head_dim * cfg.linear_num_key_heads;
        let val_dim = cfg.linear_value_head_dim * cfg.linear_num_value_heads;
        let conv_dim = key_dim * 2 + val_dim;
        let e = cfg.num_experts;
        let i = cfg.moe_intermediate_size;
        let si = cfg.shared_expert_intermediate_size;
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
                    in_proj_qkv: r.shaped(&format!("{m}in_proj_qkv.weight"), &[conv_dim, h])?,
                    in_proj_z: r.shaped(&format!("{m}in_proj_z.weight"), &[val_dim, h])?,
                    in_proj_b: r.shaped(&format!("{m}in_proj_b.weight"), &[cfg.linear_num_value_heads, h])?,
                    in_proj_a: r.shaped(&format!("{m}in_proj_a.weight"), &[cfg.linear_num_value_heads, h])?,
                    conv: r.shaped(
                        &format!("{m}conv1d.weight"),
                        &[conv_dim, 1, cfg.linear_conv_kernel_dim],
                    )?,
                    a_log: r.shaped(&format!("{m}A_log"), &[cfg.linear_num_value_heads])?,
                    dt_bias: r.shaped(&format!("{m}dt_bias"), &[cfg.linear_num_value_heads])?,
                    norm: r.shaped(&format!("{m}norm.weight"), &[cfg.linear_value_head_dim])?,
                    out_proj: r.shaped(&format!("{m}out_proj.weight"), &[h, val_dim])?,
                })
            };

            let qsa = if cfg.is_full_attention(l) {
                let m = format!("{lp}self_attn.");
                let idx_h = cfg.indexer_n_heads.ok_or("indexer_n_heads missing")?;
                let idx_d = cfg.indexer_head_dim;
                Some(QsaWeights {
                    q_proj: r.shaped(&format!("{m}q_proj.weight"), &[nh * hd * 2, h])?,
                    k_proj: r.shaped(&format!("{m}k_proj.weight"), &[nkv * hd, h])?,
                    v_proj: r.shaped(&format!("{m}v_proj.weight"), &[nkv * hd, h])?,
                    o_proj: r.shaped(&format!("{m}o_proj.weight"), &[h, nh * hd])?,
                    q_norm: r.shaped(&format!("{m}q_norm.weight"), &[hd])?,
                    k_norm: r.shaped(&format!("{m}k_norm.weight"), &[hd])?,
                    index_qk_proj: r.shaped(
                        &format!("{m}indexer.index_qk_proj.weight"),
                        &[(idx_h + cfg.indexer_kv_heads) * idx_d, h],
                    )?,
                    index_q_norm: r.shaped(&format!("{m}indexer.q_layernorm.weight"), &[idx_d])?,
                    index_k_norm: r.shaped(&format!("{m}indexer.k_layernorm.weight"), &[idx_d])?,
                })
            } else {
                None
            };

            let m = format!("{lp}mlp.");
            let moe = MoeWeights {
                router: r.shaped(&format!("{m}gate.weight"), &[e, h])?,
                gate_up_proj: r.shaped(&format!("{m}experts.gate_up_proj"), &[e, 2 * i, h])?,
                down_proj: r.shaped(&format!("{m}experts.down_proj"), &[e, h, i])?,
                shared_gate_proj: r.shaped(&format!("{m}shared_expert.gate_proj.weight"), &[si, h])?,
                shared_up_proj: r.shaped(&format!("{m}shared_expert.up_proj.weight"), &[si, h])?,
                shared_down_proj: r.shaped(&format!("{m}shared_expert.down_proj.weight"), &[h, si])?,
                shared_gate: r.shaped(&format!("{m}shared_expert_gate.weight"), &[1, h])?,
            };

            let ple = match cfg.ple_index_for_layer(l) {
                None => None,
                Some(_) => {
                    let m = format!("{lp}ple.");
                    let pe = cfg.ple_embed_dim();
                    Some(PleWeights {
                        key_proj: r.shaped(&format!("{m}key_proj.weight"), &[hdim, pe])?,
                        value_proj: r.shaped(&format!("{m}value_proj.weight"), &[h, pe])?,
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

            layers.push(LayerWeights {
                attn_hc,
                mlp_hc,
                gdn,
                qsa,
                moe,
                ple,
            });
        }

        Ok(Self {
            store,
            embed_tokens,
            lm_head,
            final_hc,
            layers,
        })
    }
}
