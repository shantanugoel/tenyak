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

use std::collections::{BTreeMap, HashMap};

use crate::safetensors::Dtype;
use crate::store::{Piece, TensorInfo};

const PROJS: [&str; 3] = ["gate_proj", "up_proj", "down_proj"];

/// Checkpoint layout transformation applied when opening a [`crate::ModelStore`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutAdapter {
    /// Keep tensors in their exact checkpoint layout.
    Identity,
    /// Fuse per-expert `experts.{e}.{gate,up,down}_proj.weight[_scale_inv]`
    /// into stacked `experts.{gate_up,down}_proj[_scale_inv]` logical tensors.
    FusePerExpert,
}

impl LayoutAdapter {
    pub fn apply(
        self,
        infos: &mut Vec<TensorInfo>,
        index: &mut HashMap<String, usize>,
    ) -> Result<usize, String> {
        match self {
            LayoutAdapter::Identity => Ok(0),
            LayoutAdapter::FusePerExpert => fuse_per_expert(infos, index),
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

    let old = std::mem::take(infos);
    for i in old.into_iter() {
        if !absorbed[i.id] {
            infos.push(i);
        }
    }
    for f in fused {
        if infos.iter().any(|i| i.name == f.name) {
            return Err(format!(
                "{} exists in the checkpoint and would also be fused from per-expert tensors",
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
    Ok(groups.len())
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
}
