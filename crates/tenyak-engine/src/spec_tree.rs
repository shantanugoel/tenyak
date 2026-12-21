//! Host-side draft-tree descriptor for exact tree speculative verification.
//!
//! Rows are stored in topological order: row 0 is the anchor token that is
//! already the next input to the trunk, and every later row is a draft node
//! whose `parent` is an earlier row.  The descriptor is architecture-neutral;
//! a model's tree verify maps each physical row to its cache slot and logical
//! depth and applies the ancestor mask when reading attention history.

/// Largest verification tree the engine verifies in one call.
pub const TREE_ROWS_MAX: usize = crate::ROW_INVARIANT_MAX_T;

/// A validated, topologically ordered draft tree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftTree {
    /// Input token for each row (`tokens[0]` is the anchor).
    tokens: Vec<u32>,
    /// Parent row of each row (`None` for the root).
    parent: Vec<Option<usize>>,
    /// Logical depth below the anchor (`depth[0] == 0`).
    depth: Vec<u8>,
    /// Bitmask of this row and all its ancestors, in physical-row indices.
    ancestors: Vec<u16>,
    /// Logical depth-first/topological children of each row.
    children: Vec<Vec<usize>>,
}

/// Result of walking the target's picks through a [`DraftTree`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TreeAccept {
    /// Tokens committed by the target, in order (accepted drafts then bonus).
    pub emitted: Vec<u32>,
    /// Physical rows visited, from the root along the accepted path.
    pub path: Vec<usize>,
    /// Whether a pick returned the stop flag.
    pub stopped: bool,
}

impl TreeAccept {
    /// Drafts accepted before the bonus token (or before a stop).
    pub fn accepted(&self) -> usize {
        self.path.len().saturating_sub(1)
    }
}

impl DraftTree {
    /// Validate a tree given its input tokens and parent rows.
    ///
    /// `parent[0]` must be `None`; every other parent must refer to an earlier
    /// row, siblings must have distinct token labels, and the tree must fit in
    /// [`TREE_ROWS_MAX`] rows.
    pub fn new(tokens: Vec<u32>, parent: Vec<Option<usize>>) -> Result<Self, String> {
        let n = tokens.len();
        if n == 0 || n > TREE_ROWS_MAX {
            return Err(format!(
                "draft tree has {n} rows, expected 1..={TREE_ROWS_MAX}"
            ));
        }
        if parent.len() != n {
            return Err(format!(
                "draft tree has {n} tokens but {} parents",
                parent.len()
            ));
        }
        if parent[0].is_some() {
            return Err("draft tree root row must have no parent".into());
        }
        let mut depth = vec![0u8; n];
        let mut ancestors = vec![0u16; n];
        let mut children = vec![Vec::new(); n];
        let mut labels: Vec<Vec<(u32, usize)>> = vec![Vec::new(); n];
        ancestors[0] = 1;
        children[0] = Vec::new();
        for i in 1..n {
            let p = parent[i].ok_or_else(|| format!("draft tree row {i} has no parent"))?;
            if p >= i {
                return Err(format!(
                    "draft tree row {i} parent {p} is not earlier in topological order"
                ));
            }
            if depth[p] == u8::MAX {
                return Err(format!("draft tree row {i} depth overflows"));
            }
            depth[i] = depth[p] + 1;
            ancestors[i] = ancestors[p] | (1u16 << i);
            if let Some(&(_, other)) = labels[p].iter().find(|&&(t, _)| t == tokens[i]) {
                return Err(format!(
                    "draft tree siblings {i} and {other} share token {}",
                    tokens[i]
                ));
            }
            labels[p].push((tokens[i], i));
            children[p].push(i);
        }
        Ok(Self {
            tokens,
            parent,
            depth,
            ancestors,
            children,
        })
    }

    /// Number of physical rows in the tree, including the anchor.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Number of primary draft rows in a root-sibling tree (`len - 2`).
    pub fn primary_len(&self) -> usize {
        self.tokens.len().saturating_sub(2)
    }

    /// Physical row of the alternate root child in a root-sibling tree.
    pub fn alt_row(&self) -> usize {
        self.tokens.len().saturating_sub(1)
    }

    /// Input token of physical row `row`.
    pub fn token(&self, row: usize) -> u32 {
        self.tokens[row]
    }

    /// All input tokens in physical-row order.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Parent row of `row`, `None` for the root.
    pub fn parent(&self, row: usize) -> Option<usize> {
        self.parent[row]
    }

    /// Logical depth of `row` below the anchor.
    pub fn depth(&self, row: usize) -> usize {
        self.depth[row] as usize
    }

    /// Bitmask of `row` and its ancestors in physical-row indices.
    pub fn ancestors(&self, row: usize) -> u16 {
        self.ancestors[row]
    }

    /// Child rows of `row` in insertion order.
    pub fn children(&self, row: usize) -> &[usize] {
        &self.children[row]
    }

    /// Physical cache positions `base + row` for rows written as temporary
    /// verify entries.
    pub fn physical_positions(&self, base: usize) -> Vec<usize> {
        (0..self.len()).map(|r| base + r).collect()
    }

    /// Logical sequence positions `base + depth[row]`.
    pub fn logical_positions(&self, base: usize) -> Vec<usize> {
        self.depth.iter().map(|&d| base + d as usize).collect()
    }

    /// Row indices on the ancestor chain from the root to `row`, inclusive.
    pub fn path_to(&self, row: usize) -> Vec<usize> {
        let mut path = Vec::new();
        let mut cur = Some(row);
        while let Some(r) = cur {
            path.push(r);
            cur = self.parent[r];
        }
        path.reverse();
        path
    }

    /// Build the smallest two-leaf tree: the anchor, the primary draft chain
    /// under it, and one alternate first token also under the anchor.
    pub fn root_sibling(
        anchor: u32,
        primary: &[u32],
        alternate: u32,
    ) -> Result<Self, String> {
        if primary.is_empty() {
            return Err("a root-sibling tree needs a primary draft".into());
        }
        let mut tokens = Vec::with_capacity(primary.len() + 2);
        tokens.push(anchor);
        tokens.extend_from_slice(primary);
        tokens.push(alternate);
        let mut parent = vec![None];
        parent.push(Some(0));
        for i in 1..primary.len() {
            parent.push(Some(i));
        }
        parent.push(Some(0));
        Self::new(tokens, parent)
    }

    /// Walk the target's picks through the tree, stopping at the first missing
    /// child or a stop flag. `pick(row)` returns `(token, stop)` and is called
    /// once for every visited row and never for a losing branch.
    pub fn accept(&self, mut pick: impl FnMut(usize) -> (u32, bool)) -> TreeAccept {
        let mut emitted = Vec::new();
        let mut path = Vec::new();
        let mut row = 0usize;
        let mut stopped = false;
        path.push(row);
        loop {
            let (tok, stop) = pick(row);
            emitted.push(tok);
            if stop {
                stopped = true;
                break;
            }
            let Some(&child) = self.children[row]
                .iter()
                .find(|&&c| self.tokens[c] == tok)
            else {
                break;
            };
            row = child;
            path.push(row);
        }
        TreeAccept {
            emitted,
            path,
            stopped,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> DraftTree {
        //           anchor A  B  C  D
        DraftTree::new(
            vec![10, 1, 2, 3, 4],
            vec![None, Some(0), Some(1), Some(1), Some(0)],
        )
        .unwrap()
    }

    #[test]
    fn topological_tree_has_depths_and_ancestor_masks() {
        let t = sample();
        assert_eq!(t.len(), 5);
        assert_eq!(t.logical_positions(100), vec![100, 101, 102, 102, 101]);
        assert_eq!(t.physical_positions(100), vec![100, 101, 102, 103, 104]);
        assert_eq!(t.ancestors(0), 0b00001);
        assert_eq!(t.ancestors(1), 0b00011);
        assert_eq!(t.ancestors(2), 0b00111);
        assert_eq!(t.ancestors(3), 0b01011);
        assert_eq!(t.ancestors(4), 0b10001);
        assert_eq!(t.path_to(2), vec![0, 1, 2]);
        assert_eq!(t.path_to(4), vec![0, 4]);
    }

    #[test]
    fn accept_walks_one_branch_and_never_picks_losers() {
        let t = sample();
        let mut seen = Vec::new();
        // root picks A (row1), row1 picks B (row2), row2 diverges with 99.
        let out = t.accept(|row| {
            seen.push(row);
            match row {
                0 => (1, false),
                1 => (2, false),
                2 => (99, false),
                _ => panic!("loser row {row} was picked"),
            }
        });
        assert_eq!(out.emitted, vec![1, 2, 99]);
        assert_eq!(out.path, vec![0, 1, 2]);
        assert!(!out.stopped);
        assert_eq!(seen, vec![0, 1, 2]);

        // Root picks the alternate C? C is not a root child; D is.
        let out = t.accept(|row| match row {
            0 => (4, false),
            4 => (77, true),
            _ => panic!("loser row {row} was picked"),
        });
        assert_eq!(out.emitted, vec![4, 77]);
        assert_eq!(out.path, vec![0, 4]);
        assert!(out.stopped);

        // No child matches: only the root row is read.
        let out = t.accept(|row| {
            assert_eq!(row, 0);
            (7, false)
        });
        assert_eq!(out.emitted, vec![7]);
        assert_eq!(out.path, vec![0]);
        assert!(!out.stopped);
    }

    #[test]
    fn root_sibling_tree_accepts_primary_or_alternate() {
        let t = DraftTree::root_sibling(10, &[1, 2, 3], 4).unwrap();
        //           root A  B  C  D
        assert_eq!(t.tokens(), &[10, 1, 2, 3, 4]);
        assert_eq!(t.parent(4), Some(0));
        assert_eq!(t.depth(4), 1);
        assert_eq!(t.ancestors(4), 0b10001);
        let primary = t.accept(|r| ([1, 2, 3, 9][r], false));
        assert_eq!(primary.emitted, vec![1, 2, 3, 9]);
        assert_eq!(primary.accepted(), 3);
        let alt = t.accept(|r| match r {
            0 => (4, false),
            4 => (8, false),
            _ => panic!("primary row picked for alternate"),
        });
        assert_eq!(alt.emitted, vec![4, 8]);
        assert_eq!(alt.accepted(), 1);
        assert!(DraftTree::root_sibling(10, &[], 4).is_err());
        // duplicate first token is rejected by sibling validation
        assert!(DraftTree::root_sibling(10, &[4, 2], 4).is_err());
    }

    #[test]
    fn duplicate_sibling_labels_are_rejected() {
        let e = DraftTree::new(
            vec![0, 5, 5],
            vec![None, Some(0), Some(0)],
        )
        .unwrap_err();
        assert!(e.contains("share token 5"), "{e}");
        // Same label under different parents is fine.
        assert!(DraftTree::new(
            vec![0, 5, 5],
            vec![None, Some(0), Some(1)]
        )
        .is_ok());
    }

    #[test]
    fn invalid_shapes_are_rejected() {
        assert!(DraftTree::new(vec![], vec![]).is_err());
        assert!(DraftTree::new(vec![0], vec![Some(0)]).is_err());
        assert!(DraftTree::new(vec![0, 1, 2], vec![None, Some(2), Some(1)]).is_err());
        assert!(DraftTree::new(vec![0, 1], vec![None, Some(0), Some(0)]).is_err());
        let n = TREE_ROWS_MAX + 1;
        let tokens = vec![0u32; n];
        let parents = (0..n).map(|i| (i > 0).then(|| i - 1)).collect();
        assert!(DraftTree::new(tokens, parents).is_err());
    }
}
