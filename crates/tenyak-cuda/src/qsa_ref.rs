//! Host reference of the QSA indexer's top-k select (`kernels/tenyak_qsa.cu:
//! k_qsa_select`, the one-block-per-row kernel), tie rule included.
//!
//! For one row: `cg = min((pos + 1) / ratio, max_groups)` groups are visible
//! and `k_sel = min(budget / ratio, cg)` of them are selected.  A group's key
//! is its score's bits with the sign cleared.  `v` is the `k_sel`-th largest
//! key, `above` the number of keys `> v` and `need = k_sel - above >= 1`.  The
//! selected set is every key `> v` plus `need` of the `n_eq` keys `== v`, and
//! only when `n_eq > need` does the choice matter: the kernel takes the first
//! `need` ties of its 256-thread traversal (8 warps, `chunk = ceil(cg / 8)`
//! groups per warp, thread `(warp, lane)` owns `g = warp * chunk + lane + 32 i`),
//! ranked by `(warp * 32 + lane, i)` -- **not** lowest index.  The set is then
//! sorted by (key descending, group ascending) and expanded into `out_idx`
//! (`g * ratio + e % ratio`, `-1` padding, then the incomplete tail group), so
//! the output is a function of the set.

/// How ties at the threshold are resolved.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TieRule {
    /// the shipped kernel's traversal order
    Canonical,
    /// lowest group index first (what the bsearch kernel and the old CPU
    /// reference do): differs from the shipped kernel on `n_eq > need` rows
    LowestIndex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowStats {
    pub cg: usize,
    pub k_sel: usize,
    /// the k_sel-th largest key (0 for a row with nothing selected)
    pub v: u32,
    /// keys > v
    pub above: usize,
    /// ties to take: k_sel - above
    pub need: usize,
    /// keys == v
    pub n_eq: usize,
}

#[inline]
pub fn key(f: f32) -> u32 {
    f.to_bits() & 0x7fff_ffff
}

/// Visible groups of a row at position `pos`.
pub fn visible_groups(pos: i32, ratio: usize, max_groups: usize) -> usize {
    (((pos + 1) as usize) / ratio).min(max_groups)
}

/// The legacy traversal rank of group `g` among `cg` visible groups.
pub fn canon_rank(g: usize, cg: usize) -> (usize, usize) {
    let chunk = cg.div_ceil(8);
    let w = g / chunk;
    let off = g - w * chunk;
    (w * 32 + (off & 31), off >> 5)
}

pub fn qsa_row_stats(row: &[f32], pos: i32, ratio: usize, budget: usize, max_groups: usize) -> RowStats {
    let cg = visible_groups(pos, ratio, max_groups);
    let k_sel = (budget / ratio).min(cg);
    if k_sel == 0 {
        return RowStats { cg, k_sel, v: 0, above: 0, need: 0, n_eq: 0 };
    }
    let mut keys: Vec<u32> = row[..cg].iter().map(|&f| key(f)).collect();
    let mut tmp = keys.clone();
    tmp.select_nth_unstable_by(k_sel - 1, |a, b| b.cmp(a));
    let v = tmp[k_sel - 1];
    let above = keys.iter().filter(|&&k| k > v).count();
    let n_eq = keys.iter().filter(|&&k| k == v).count();
    keys.clear();
    RowStats { cg, k_sel, v, above, need: k_sel - above, n_eq }
}

/// The selected groups of a row, in the order the kernel emits them (key
/// descending, group ascending).
pub fn qsa_selected_groups(row: &[f32], pos: i32, ratio: usize, budget: usize, max_groups: usize, rule: TieRule) -> Vec<usize> {
    let st = qsa_row_stats(row, pos, ratio, budget, max_groups);
    if st.k_sel == 0 {
        return vec![];
    }
    let keys: Vec<u32> = row[..st.cg].iter().map(|&f| key(f)).collect();
    let mut sel: Vec<usize> = (0..st.cg).filter(|&g| keys[g] > st.v).collect();
    let mut ties: Vec<usize> = (0..st.cg).filter(|&g| keys[g] == st.v).collect();
    if rule == TieRule::Canonical {
        ties.sort_by_key(|&g| canon_rank(g, st.cg));
    }
    sel.extend(ties.into_iter().take(st.need));
    sel.sort_by(|&a, &b| keys[b].cmp(&keys[a]).then(a.cmp(&b)));
    sel
}

/// One row of `out_idx`, `budget + ratio - 1` entries.
pub fn qsa_select_ref(row: &[f32], pos: i32, ratio: usize, budget: usize, max_groups: usize, rule: TieRule) -> Vec<i32> {
    let cg = visible_groups(pos, ratio, max_groups);
    let sel = qsa_selected_groups(row, pos, ratio, budget, max_groups, rule);
    let width = budget + ratio - 1;
    let query_count = (pos + 1) as usize;
    (0..width)
        .map(|e| {
            if e < sel.len() * ratio {
                (sel[e / ratio] * ratio + e % ratio) as i32
            } else if e < budget {
                -1
            } else {
                let tp = cg * ratio + (e - budget);
                if tp < query_count {
                    tp as i32
                } else {
                    -1
                }
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 511 clear winners, then ties at group 1 and group 32 (the same key):
    /// the shipped kernel's lane 0 holds g = 32 and lane 1 holds g = 1, so it
    /// takes 32; a lowest-index rule takes 1.
    fn crafted(max_groups: usize) -> Vec<f32> {
        let mut row = vec![0f32; max_groups];
        let mut placed = 0;
        let mut g = 100;
        while g < max_groups && placed < 511 {
            row[g] = 2.0 + placed as f32 * 1e-3;
            placed += 1;
            g += (max_groups / 600).max(1);
        }
        assert_eq!(placed, 511);
        row[1] = 1.0;
        row[32] = 1.0;
        row
    }

    #[test]
    fn crafted_tie_selects_lane0_not_lowest_index() {
        let mg = 4097;
        let row = crafted(mg);
        let pos = (mg * 4 - 1) as i32;
        let canon = qsa_selected_groups(&row, pos, 4, 2048, mg, TieRule::Canonical);
        assert!(canon.contains(&32) && !canon.contains(&1), "canonical must pick g=32");
        let low = qsa_selected_groups(&row, pos, 4, 2048, mg, TieRule::LowestIndex);
        assert!(low.contains(&1) && !low.contains(&32), "lowest-index must pick g=1");
        let st = qsa_row_stats(&row, pos, 4, 2048, mg);
        assert_eq!((st.above, st.need, st.n_eq), (511, 1, 2));
    }

    #[test]
    fn all_zero_row_takes_the_canonical_first_512() {
        let mg = 4097;
        let row = vec![0f32; mg];
        let pos = (mg * 4 - 1) as i32;
        let sel = qsa_selected_groups(&row, pos, 4, 2048, mg, TieRule::Canonical);
        assert_eq!(sel.len(), 512);
        // cg = 4097 -> chunk = 513: warp 0 owns g = 0..512 and takes 512 of its 513 groups, ranked
        // (lane, iteration); the last-ranked one, lane 31's 16th group (g = 511), is left out
        let mut got = sel.clone();
        got.sort_unstable();
        let want: Vec<usize> = (0..=512).filter(|&g| g != 511).collect();
        assert_eq!(got, want);
        // a different cg shows the rule is not "the first 512 groups": chunk = 100 for cg = 800
        let cg = 800usize;
        let row = vec![0f32; cg];
        let pos = (cg * 4 - 1) as i32;
        let sel = qsa_selected_groups(&row, pos, 4, 2048, cg, TieRule::Canonical);
        assert_eq!(sel.len(), 512);
        assert!(sel.iter().any(|&g| g >= 512), "warps 5..7 own groups >= 500 and rank after warps 0..4");
        let low = qsa_selected_groups(&row, pos, 4, 2048, cg, TieRule::LowestIndex);
        assert_eq!(low, (0..512).collect::<Vec<_>>());
        assert_ne!(sel, low);
    }

    #[test]
    fn below_the_budget_selects_everything() {
        let mg = 300;
        let row: Vec<f32> = (0..mg).map(|g| ((g * 7919) % 13) as f32 * 0.25).collect();
        let pos = (mg * 4 - 1) as i32;
        let sel = qsa_selected_groups(&row, pos, 4, 2048, mg, TieRule::Canonical);
        let mut s = sel.clone();
        s.sort_unstable();
        assert_eq!(s, (0..mg).collect::<Vec<_>>());
        // and the order is key descending, group ascending
        for w in sel.windows(2) {
            let (a, b) = (key(row[w[0]]), key(row[w[1]]));
            assert!(a > b || (a == b && w[0] < w[1]));
        }
    }

    #[test]
    fn tail_group_expansion() {
        let mg = 100;
        let row: Vec<f32> = (0..mg).map(|g| g as f32).collect();
        // pos = 4*50 + 2: 50 complete groups, a tail group of 3 tokens
        let out = qsa_select_ref(&row, 4 * 50 + 2, 4, 2048, mg, TieRule::Canonical);
        assert_eq!(out.len(), 2051);
        assert_eq!(&out[..4], &[196, 197, 198, 199]); // best group 49 first
        assert_eq!(out[200], -1);
        assert_eq!(&out[2048..], &[200, 201, 202]);
        let out = qsa_select_ref(&row, 4 * 50 + 1, 4, 2048, mg, TieRule::Canonical);
        assert_eq!(&out[2048..], &[200, 201, -1]);
    }

    #[test]
    fn nan_and_negative_keys_use_the_bits() {
        // keys ignore the sign bit: -2.0 ties +2.0, NaN (0x7fc00000) outranks inf
        assert_eq!(key(-2.0), key(2.0));
        assert!(key(f32::NAN) > key(f32::INFINITY));
        assert_eq!(key(-0.0), 0);
    }
}
