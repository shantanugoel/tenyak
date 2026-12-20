//! Checkpoint layout adapters: present differently laid-out checkpoints to the
//! engine under one set of logical tensors.
//!
//! The engine's MoE kernels index routed experts as one stacked tensor per
//! projection, `experts.gate_up_proj [E, 2I, H]` (each expert's gate rows,
//! then its up rows) and `experts.down_proj [E, H, I]`, which is how
//! `Qwen/Qwen4-35B-A3B` ships them.  Other checkpoints of the same
//! architecture store one tensor per expert and projection
//! (`experts.{e}.gate_proj.weight`, `...up_proj.weight`, `...down_proj.weight`),
//! and a block-quantised checkpoint adds a `weight_scale_inv` beside each.
//! `Qwen/Qwen4-35B-A3B-FP8` does both: 30720 FP8 expert matrices plus their
//! fp32 128x128 block scales.
//!
//! [`fuse_per_expert`] turns such a group into the stacked logical tensors
//! *without copying anything*: a fused tensor is a list of byte ranges
//! ([`Piece`]s) in the shards, read in order.  Promotion to device memory
//! copies the pieces into one contiguous allocation, so the kernels see exactly
//! the stacked layout.  Block scales become `experts.gate_up_proj_scale_inv
//! [E, 2*ceil(I/bn), ceil(H/bk)]` (gate blocks, then up blocks) and
//! `experts.down_proj_scale_inv [E, ceil(H/bn), ceil(I/bk)]`.
//!
//! The concatenation order is upstream's: `gate_up_proj[e] = cat(gate_proj[e],
//! up_proj[e])`, as `tools/oracle/tiny_model.py::write_stacked_expert_variant`
//! and transformers' own expert-fusing loader both do.
//!
//! [`fuse_inkling_attn`] does the same for Inkling-2's concatenated attention
//! projections: per layer it fuses the six source weights into `qrg_sink_w` and
//! `kv_w` so the model has one resident copy instead of a repacked duplicate.

use std::collections::{BTreeMap, HashMap};

use crate::nemochonk::layout::{self as nemo_layout, Conversion, NemoInventory};
use crate::nemochonk::NemoConfig;
use crate::safetensors::Dtype;
use crate::store::{Piece, TensorInfo};

const PROJS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

/// What a [`LayoutAdapter`] produced besides the rewritten tensor list.
#[derive(Debug, Default)]
pub struct LayoutApplied {
    pub(crate) nemo_inventory: Option<NemoInventory>,
    pub(crate) conversions: HashMap<usize, Conversion>,
}

/// Checkpoint layout transformation applied when opening a [`crate::ModelStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutAdapter {
    /// Keep tensors in their exact checkpoint layout.
    Identity,
    /// Fuse per-expert `experts.{e}.{gate,up,down}_proj.weight[_scale_inv]`
    /// into stacked `experts.{gate_up,down}_proj[_scale_inv]` logical tensors.
    FusePerExpert,
    /// Fuse Inkling-2's six per-layer attention projections into `qrg_sink_w`
    /// and `kv_w` logical tensors.
    FuseInklingAttn,
    /// Rewrite NemoChonk's consolidated Mistral checkpoint into the logical
    /// tensors its runner reads, recording the quantised source conversions.
    NemoChonk,
}

impl LayoutAdapter {
    pub fn apply(
        self,
        infos: &mut Vec<TensorInfo>,
        index: &mut HashMap<String, usize>,
        nemo: Option<&NemoConfig>,
    ) -> Result<LayoutApplied, String> {
        match self {
            LayoutAdapter::Identity => Ok(LayoutApplied::default()),
            LayoutAdapter::FusePerExpert => {
                fuse_per_expert(infos, index)?;
                Ok(LayoutApplied::default())
            }
            LayoutAdapter::FuseInklingAttn => {
                fuse_inkling_attn(infos, index)?;
                Ok(LayoutApplied::default())
            }
            LayoutAdapter::NemoChonk => {
                let cfg = nemo.ok_or("NemoChonk layout requires a NemoConfig")?;
                let (nemo_inventory, conversions) = nemo_layout::adapt(cfg, infos, index)?;
                Ok(LayoutApplied {
                    nemo_inventory: Some(nemo_inventory),
                    conversions,
                })
            }
        }
    }
}

/// Coalesce byte ranges that follow each other in the same shard.
pub fn coalesce(pieces: Vec<Piece>) -> Vec<Piece> {
    let mut out: Vec<Piece> = Vec::with_capacity(pieces.len());
    for p in pieces {
        match out.last_mut() {
            Some(l) if l.shard == p.shard && l.offset + l.nbytes == p.offset => l.nbytes += p.nbytes,
            _ => out.push(p),
        }
    }
    out
}

/// `(prefix ending in "experts.", expert, projection, is_scale)` for a
/// per-expert tensor name, e.g.
/// `model.language_model.layers.3.mlp.experts.17.up_proj.weight_scale_inv`.
fn parse(name: &str) -> Option<(&str, usize, usize, bool)> {
    let at = name.rfind(".experts.")? + ".experts.".len();
    let (prefix, rest) = name.split_at(at);
    let mut it = rest.splitn(3, '.');
    let e: usize = it.next()?.parse().ok()?;
    let pname = it.next()?;
    let proj = PROJS.iter().position(|p| *p == pname)?;
    let scale = match it.next()? {
        "weight" => false,
        "weight_scale_inv" => true,
        _ => return None,
    };
    Some((prefix, e, proj, scale))
}

#[derive(Default)]
struct Group {
    /// [expert] -> [proj] -> (weight id, scale id)
    experts: BTreeMap<usize, [(Option<usize>, Option<usize>); 3]>,
}

/// Replace every complete group of per-expert projections with the stacked
/// logical tensors.  `infos` is rewritten (ids renumbered) and `index` rebuilt;
/// returns the number of groups fused.
///
/// A group is fused only if it is complete and consistent: experts `0..E`
/// all present with all three projections, identical shapes and dtypes per
/// projection, and block scales either on every matrix or on none.  An
/// incomplete group is an error, not a silent partial model.
pub fn fuse_per_expert(
    infos: &mut Vec<TensorInfo>,
    index: &mut HashMap<String, usize>,
) -> Result<usize, String> {
    if !infos.iter().any(|i| parse(&i.name).is_some()) {
        return Ok(0);
    }
    let mut groups: BTreeMap<String, Group> = BTreeMap::new();
    for i in infos.iter() {
        if let Some((prefix, e, proj, scale)) = parse(&i.name) {
            let g = groups.entry(prefix.to_string()).or_default();
            let slot = &mut g.experts.entry(e).or_insert([(None, None); 3])[proj];
            if scale {
                slot.1 = Some(i.id);
            } else {
                slot.0 = Some(i.id);
            }
        }
    }
    if groups.is_empty() {
        return Ok(0);
    }

    let mut absorbed = vec![false; infos.len()];
    let mut fused: Vec<TensorInfo> = Vec::new();
    for (prefix, g) in &groups {
        let n = g.experts.len();
        if g.experts.keys().copied().ne(0..n) {
            return Err(format!("{prefix}*: experts are not numbered 0..{n}"));
        }
        let first = &g.experts[&0];
        let scaled = first[0].1.is_some();
        // per projection: the weight's (shape, dtype) and the scale's shape
        let mut wmeta: Vec<(Vec<usize>, Dtype)> = Vec::new();
        let mut smeta: Vec<Vec<usize>> = Vec::new();
        for (p, name) in PROJS.iter().enumerate() {
            let w = first[p].0.ok_or_else(|| format!("{prefix}0.{name}.weight missing"))?;
            wmeta.push((infos[w].shape.clone(), infos[w].dtype));
            if scaled {
                let s = first[p]
                    .1
                    .ok_or_else(|| format!("{prefix}0.{name}.weight_scale_inv missing"))?;
                smeta.push(infos[s].shape.clone());
            }
        }
        for (e, projs) in &g.experts {
            for (p, name) in PROJS.iter().enumerate() {
                let w = projs[p].0.ok_or_else(|| format!("{prefix}{e}.{name}.weight missing"))?;
                if (infos[w].shape.clone(), infos[w].dtype) != wmeta[p] {
                    return Err(format!(
                        "{prefix}{e}.{name}.weight: {:?} {:?} differs from expert 0's {:?} {:?}",
                        infos[w].shape, infos[w].dtype, wmeta[p].0, wmeta[p].1
                    ));
                }
                absorbed[w] = true;
                match (projs[p].1, scaled) {
                    (Some(s), true) => {
                        if infos[s].shape != smeta[p] || infos[s].dtype != Dtype::F32 {
                            return Err(format!(
                                "{prefix}{e}.{name}.weight_scale_inv: {:?} {:?}, expected {:?} F32",
                                infos[s].shape, infos[s].dtype, smeta[p]
                            ));
                        }
                        absorbed[s] = true;
                    }
                    (None, false) => {}
                    _ => {
                        return Err(format!(
                            "{prefix}*: block scales on some expert matrices but not on {e}.{name}"
                        ))
                    }
                }
            }
        }
        let (gs, us, ds) = (&wmeta[0].0, &wmeta[1].0, &wmeta[2].0);
        if gs.len() != 2 || gs != us || ds.len() != 2 || ds[0] != gs[1] || ds[1] != gs[0] {
            return Err(format!(
                "{prefix}*: projection shapes gate {gs:?} up {us:?} down {ds:?} are not [I,H],[I,H],[H,I]"
            ));
        }
        let (i_dim, h_dim) = (gs[0], gs[1]);
        let dtype = wmeta[0].1;
        if wmeta[1].1 != dtype || wmeta[2].1 != dtype {
            return Err(format!("{prefix}*: gate/up/down weights have different dtypes"));
        }
        let pieces_of = |ids: &[usize]| -> Vec<Piece> {
            coalesce(ids.iter().flat_map(|&id| infos[id].pieces.iter().copied()).collect())
        };
        let mut mk = |name: String, shape: Vec<usize>, dtype: Dtype, ids: Vec<usize>| {
            let pieces = pieces_of(&ids);
            let nbytes = pieces.iter().map(|p| p.nbytes).sum();
            fused.push(TensorInfo {
                id: 0,
                name,
                shard: pieces[0].shard,
                offset: pieces[0].offset,
                nbytes,
                shape,
                dtype,
                pieces,
            });
        };
        let ex = |p: usize, scale: bool| -> Vec<usize> {
            g.experts
                .values()
                .map(|v| if scale { v[p].1.unwrap() } else { v[p].0.unwrap() })
                .collect()
        };
        let interleave = |a: Vec<usize>, b: Vec<usize>| -> Vec<usize> {
            a.into_iter().zip(b).flat_map(|(x, y)| [x, y]).collect()
        };
        mk(
            format!("{prefix}gate_up_proj"),
            vec![n, 2 * i_dim, h_dim],
            dtype,
            interleave(ex(0, false), ex(1, false)),
        );
        mk(format!("{prefix}down_proj"), vec![n, h_dim, i_dim], dtype, ex(2, false));
        if scaled {
            let (sg, sd) = (&smeta[0], &smeta[2]);
            if sg.len() != 2 || sd.len() != 2 {
                return Err(format!("{prefix}*: block scales are not 2-D: {sg:?} {sd:?}"));
            }
            mk(
                format!("{prefix}gate_up_proj_scale_inv"),
                vec![n, 2 * sg[0], sg[1]],
                Dtype::F32,
                interleave(ex(0, true), ex(1, true)),
            );
            mk(
                format!("{prefix}down_proj_scale_inv"),
                vec![n, sd[0], sd[1]],
                Dtype::F32,
                ex(2, true),
            );
        }
    }

    replace_with_fused(infos, index, absorbed, fused, "per-expert tensors")?;
    Ok(groups.len())
}

/// The six Inkling-2 attention projections fused per layer, in the order the
/// runner concatenates them (`qrg_sink_w` = first four, `kv_w` = last two).
const INKLING_ATTN_SOURCES: [&str; 6] = [
    "wq_du",
    "wr_du",
    "gate_attn",
    "attn_sink_proj",
    "wk_dv",
    "wv_dv",
];

/// `(prefix ending in "attn.", source index)` for an Inkling-2 attention
/// projection weight, e.g. `model.llm.layers.0.attn.wq_du.weight`.
fn parse_inkling_attn(name: &str) -> Option<(&str, usize)> {
    let rest = name.strip_prefix("model.llm.layers.")?;
    let (layer, rest) = rest.split_once(".attn.")?;
    layer.parse::<usize>().ok()?;
    let source = rest.strip_suffix(".weight")?;
    let idx = INKLING_ATTN_SOURCES.iter().position(|s| *s == source)?;
    Some((&name[..name.len() - rest.len()], idx))
}

/// Replace every complete Inkling-2 attention projection group with its two
/// concatenated logical tensors `…attn.qrg_sink_w` and `…attn.kv_w`.  `infos`
/// is rewritten (ids renumbered) and `index` rebuilt; returns the number of
/// layers fused.
///
/// Every layer needs all six BF16 2-D sources with the same column count; a
/// partial group, a wrong dtype/shape or an existing fused name is an error.
/// Returns `Ok(0)` when no source is present.
pub fn fuse_inkling_attn(
    infos: &mut Vec<TensorInfo>,
    index: &mut HashMap<String, usize>,
) -> Result<usize, String> {
    if !infos.iter().any(|i| parse_inkling_attn(&i.name).is_some()) {
        return Ok(0);
    }
    let mut groups: BTreeMap<String, [Option<usize>; 6]> = BTreeMap::new();
    for i in infos.iter() {
        if let Some((prefix, src)) = parse_inkling_attn(&i.name) {
            groups.entry(prefix.to_string()).or_insert([None; 6])[src] = Some(i.id);
        }
    }
    let mut absorbed = vec![false; infos.len()];
    let mut fused: Vec<TensorInfo> = Vec::new();
    for (prefix, ids) in &groups {
        let mut srcs = Vec::with_capacity(INKLING_ATTN_SOURCES.len());
        for (s, name) in INKLING_ATTN_SOURCES.iter().enumerate() {
            let id = ids[s].ok_or_else(|| format!("{prefix}{name}.weight missing"))?;
            let info = &infos[id];
            if info.dtype != Dtype::BF16 {
                return Err(format!(
                    "{prefix}{name}.weight: expected BF16, got {:?}",
                    info.dtype
                ));
            }
            if info.shape.len() != 2 {
                return Err(format!(
                    "{prefix}{name}.weight: expected a 2-D weight, got {:?}",
                    info.shape
                ));
            }
            srcs.push(id);
        }
        let h = infos[srcs[0]].shape[1];
        for (s, &id) in srcs.iter().enumerate() {
            let cols = infos[id].shape[1];
            if cols != h {
                return Err(format!(
                    "{prefix}{}.weight: column count {cols} differs from {h}",
                    INKLING_ATTN_SOURCES[s]
                ));
            }
            absorbed[id] = true;
        }
        let pieces_of = |ids: &[usize]| -> Vec<Piece> {
            coalesce(ids.iter().flat_map(|&id| infos[id].pieces.iter().copied()).collect())
        };
        let mut mk = |name: String, rows: usize, ids: &[usize]| {
            let pieces = pieces_of(ids);
            let nbytes = pieces.iter().map(|p| p.nbytes).sum();
            fused.push(TensorInfo {
                id: 0,
                name,
                shard: pieces[0].shard,
                offset: pieces[0].offset,
                nbytes,
                shape: vec![rows, h],
                dtype: Dtype::BF16,
                pieces,
            });
        };
        let qrg_rows: usize = srcs[..4].iter().map(|&id| infos[id].shape[0]).sum();
        mk(format!("{prefix}qrg_sink_w"), qrg_rows, &srcs[..4]);
        let kv_rows: usize = srcs[4..].iter().map(|&id| infos[id].shape[0]).sum();
        mk(format!("{prefix}kv_w"), kv_rows, &srcs[4..]);
    }
    replace_with_fused(infos, index, absorbed, fused, "Inkling attention projections")?;
    Ok(groups.len())
}

/// Remove the absorbed source tensors, append the fused ones, and renumber
/// ids and rebuild `index`.  `origin` names the fused source kind in the
/// existing-name error.
pub(crate) fn replace_with_fused(
    infos: &mut Vec<TensorInfo>,
    index: &mut HashMap<String, usize>,
    absorbed: Vec<bool>,
    fused: Vec<TensorInfo>,
    origin: &str,
) -> Result<(), String> {
    let old = std::mem::take(infos);
    for i in old.into_iter() {
        if !absorbed[i.id] {
            infos.push(i);
        }
    }
    for f in fused {
        if infos.iter().any(|i| i.name == f.name) {
            return Err(format!(
                "{} exists in the checkpoint and would also be fused from {origin}",
                f.name
            ));
        }
        infos.push(f);
    }
    index.clear();
    for (id, i) in infos.iter_mut().enumerate() {
        i.id = id;
        index.insert(i.name.clone(), id);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(name: &str, shard: usize, offset: usize, shape: &[usize], dtype: Dtype) -> TensorInfo {
        let nbytes = shape.iter().product::<usize>() * dtype.bytes();
        TensorInfo {
            id: 0,
            name: name.into(),
            shard,
            offset,
            nbytes,
            shape: shape.to_vec(),
            dtype,
            pieces: vec![Piece { shard, offset, nbytes }],
        }
    }

    #[test]
    fn fuses_and_orders_gate_before_up() {
        let mut infos = Vec::new();
        let mut off = 0;
        for e in 0..2 {
            for p in ["down_proj", "gate_proj", "up_proj"] {
                let shape: &[usize] = if p == "down_proj" { &[4, 2] } else { &[2, 4] };
                infos.push(info(&format!("m.experts.{e}.{p}.weight"), 0, off, shape, Dtype::F8E4M3));
                off += 8;
            }
        }
        infos.push(info("m.other", 1, 0, &[3], Dtype::BF16));
        for (k, i) in infos.iter_mut().enumerate() {
            i.id = k;
        }
        let mut index = HashMap::new();
        assert_eq!(fuse_per_expert(&mut infos, &mut index).unwrap(), 1);
        assert_eq!(infos.len(), 3);
        let gu = &infos[index["m.experts.gate_up_proj"]];
        assert_eq!(gu.shape, vec![2, 4, 4]);
        // expert 0 gate (8..16) + up (16..24) coalesce, then expert 1 (32..48)
        assert_eq!(
            gu.pieces,
            vec![Piece { shard: 0, offset: 8, nbytes: 16 }, Piece { shard: 0, offset: 32, nbytes: 16 }]
        );
        let d = &infos[index["m.experts.down_proj"]];
        assert_eq!(d.shape, vec![2, 4, 2]);
        assert_eq!(d.pieces, vec![Piece { shard: 0, offset: 0, nbytes: 8 }, Piece { shard: 0, offset: 24, nbytes: 8 }]);
    }

    #[test]
    fn rejects_incomplete_groups() {
        let mut infos = vec![
            info("m.experts.0.gate_proj.weight", 0, 0, &[2, 4], Dtype::BF16),
            info("m.experts.0.up_proj.weight", 0, 16, &[2, 4], Dtype::BF16),
        ];
        for (k, i) in infos.iter_mut().enumerate() {
            i.id = k;
        }
        assert!(fuse_per_expert(&mut infos, &mut HashMap::new()).is_err());
    }

    fn inkling_attn_group(layer: usize, h: usize, start: &mut usize, out: &mut Vec<TensorInfo>) {
        let p = format!("model.llm.layers.{layer}.attn.");
        // Checkpoint order deliberately differs from the runner's fused order.
        for (name, rows) in [
            ("wk_dv", 3),
            ("wq_du", 4),
            ("wv_dv", 3),
            ("wr_du", 2),
            ("gate_attn", 4),
            ("attn_sink_proj", 1),
        ] {
            out.push(info(
                &format!("{p}{name}.weight"),
                0,
                *start,
                &[rows, h],
                Dtype::BF16,
            ));
            *start += rows * h * 2;
        }
    }

    #[test]
    fn fuses_inkling_attention_in_runner_order() {
        let mut infos = Vec::new();
        let mut off = 0usize;
        inkling_attn_group(0, 4, &mut off, &mut infos);
        let mut off2 = off;
        inkling_attn_group(2, 4, &mut off2, &mut infos);
        infos.push(info("model.llm.layers.0.mlp_norm.weight", 1, 0, &[4], Dtype::BF16));
        for (k, i) in infos.iter_mut().enumerate() {
            i.id = k;
        }
        let mut index = HashMap::new();
        assert_eq!(fuse_inkling_attn(&mut infos, &mut index).unwrap(), 2);
        assert_eq!(infos.len(), 5);
        // dense ids after renumbering
        for (id, i) in infos.iter().enumerate() {
            assert_eq!(i.id, id);
            assert_eq!(index[&i.name], id);
        }
        assert_eq!(index.len(), 5);
        assert!(!index.contains_key("model.llm.layers.0.attn.wq_du.weight"));
        assert!(!index.contains_key("model.llm.layers.2.attn.wv_dv.weight"));

        let qrg = &infos[index["model.llm.layers.0.attn.qrg_sink_w"]];
        assert_eq!(qrg.shape, vec![11, 4]); // 2*q_dim(8) + nq*d_rel(2) + nq(1)
        assert_eq!(qrg.dtype, Dtype::BF16);
        assert_eq!(qrg.nbytes, 11 * 4 * 2);
        // wq_du (24..56) is separate; wr_du(80..96) + gate_attn(96..128) +
        // attn_sink_proj(128..136) coalesce in runner order.
        assert_eq!(
            qrg.pieces,
            vec![
                Piece { shard: 0, offset: 24, nbytes: 32 },
                Piece { shard: 0, offset: 80, nbytes: 56 },
            ]
        );
        let kv = &infos[index["model.llm.layers.0.attn.kv_w"]];
        assert_eq!(kv.shape, vec![6, 4]); // 2*kv_dim
        assert_eq!(kv.nbytes, 6 * 4 * 2);
        assert_eq!(
            kv.pieces,
            vec![
                Piece { shard: 0, offset: 0, nbytes: 24 },
                Piece { shard: 0, offset: 56, nbytes: 24 },
            ]
        );
        let qrg2 = &infos[index["model.llm.layers.2.attn.qrg_sink_w"]];
        assert_eq!(qrg2.shape, vec![11, 4]);
        let kv2 = &infos[index["model.llm.layers.2.attn.kv_w"]];
        assert_eq!(kv2.shape, vec![6, 4]);
        // total bytes preserved across the fusion
        let total: usize = infos.iter().map(|i| i.nbytes).sum();
        assert_eq!(total, 2 * (11 * 4 * 2 + 6 * 4 * 2) + 4 * 2);
    }

    #[test]
    fn inkling_attention_fusion_returns_zero_without_sources() {
        let mut infos = vec![info("m.other", 0, 0, &[3], Dtype::BF16)];
        infos[0].id = 0;
        let mut index = HashMap::new();
        assert_eq!(fuse_inkling_attn(&mut infos, &mut index).unwrap(), 0);
        assert_eq!(infos.len(), 1);
    }

    #[test]
    fn inkling_attention_fusion_rejects_missing_dtype_shape_and_name_clash() {
        let base = |dtype: Dtype, h: usize| {
            let mut infos = Vec::new();
            let mut off = 0usize;
            inkling_attn_group(0, h, &mut off, &mut infos);
            for (k, i) in infos.iter_mut().enumerate() {
                i.id = k;
                if i.name.ends_with(".wr_du.weight") {
                    i.dtype = dtype;
                }
            }
            infos
        };
        // missing source in a partial group
        let mut infos = base(Dtype::BF16, 4);
        infos.retain(|i| !i.name.ends_with(".wv_dv.weight"));
        for (k, i) in infos.iter_mut().enumerate() {
            i.id = k;
        }
        let err = fuse_inkling_attn(&mut infos, &mut HashMap::new()).unwrap_err();
        assert!(err.contains("wv_dv.weight missing"), "{err}");

        // wrong dtype
        let mut infos = base(Dtype::F16, 4);
        let err = fuse_inkling_attn(&mut infos, &mut HashMap::new()).unwrap_err();
        assert!(err.contains("expected BF16"), "{err}");

        // wrong number of dimensions
        let mut infos = base(Dtype::BF16, 4);
        infos[0].shape = vec![12];
        let err = fuse_inkling_attn(&mut infos, &mut HashMap::new()).unwrap_err();
        assert!(err.contains("2-D"), "{err}");

        // column mismatch
        let mut infos = base(Dtype::BF16, 4);
        let wr = infos.iter_mut().find(|i| i.name.ends_with(".wr_du.weight")).unwrap();
        wr.shape = vec![2, 5];
        let err = fuse_inkling_attn(&mut infos, &mut HashMap::new()).unwrap_err();
        assert!(err.contains("column count"), "{err}");

        // existing fused name
        let mut infos = base(Dtype::BF16, 4);
        let mut clash = info("model.llm.layers.0.attn.kv_w", 0, 997, &[6, 4], Dtype::BF16);
        clash.id = infos.len();
        infos.push(clash);
        let err = fuse_inkling_attn(&mut infos, &mut HashMap::new()).unwrap_err();
        assert!(err.contains("exists in the checkpoint"), "{err}");
    }
}
