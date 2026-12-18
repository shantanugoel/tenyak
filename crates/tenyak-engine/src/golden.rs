//! Reader for the oracle's golden dumps (`tools/oracle` output).
//!
//! The dumps are safetensors files whose float tensors are stored as fp32
//! (bf16 -> fp32 is lossless, so the bf16 goldens keep their exact bits) and
//! whose index tensors are int64, except the QSA indexer selection which is
//! int32.

use std::path::Path;

use tenyak_cuda::testutil::{diff, Diff};
use tenyak_model::safetensors::{Dtype, ShardHeader};

pub struct Golden {
    bytes: Vec<u8>,
    header: ShardHeader,
}

impl Golden {
    pub fn open(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let header = ShardHeader::parse(&bytes)?;
        Ok(Self { bytes, header })
    }

    pub fn has(&self, name: &str) -> bool {
        self.header.tensors.contains_key(name)
    }

    pub fn names(&self) -> Vec<&str> {
        let mut v: Vec<&str> = self.header.tensors.keys().map(|s| s.as_str()).collect();
        v.sort_unstable();
        v
    }

    pub fn shape(&self, name: &str) -> Result<Vec<usize>, String> {
        self.header
            .tensors
            .get(name)
            .map(|m| m.shape.clone())
            .ok_or_else(|| format!("tensor not found: {name}"))
    }

    pub fn raw(&self, name: &str) -> Result<&[u8], String> {
        let m = self
            .header
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found: {name}"))?;
        Ok(&self.bytes[self.header.data_start + m.start..self.header.data_start + m.end])
    }

    pub fn f32s(&self, name: &str) -> Result<Vec<f32>, String> {
        let m = self
            .header
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found: {name}"))?;
        if m.dtype != Dtype::F32 {
            return Err(format!("{name}: expected F32, got {:?}", m.dtype));
        }
        Ok(self
            .raw(name)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect())
    }

    pub fn i64s(&self, name: &str) -> Result<Vec<i64>, String> {
        let m = self
            .header
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found: {name}"))?;
        if m.dtype != Dtype::I64 {
            return Err(format!("{name}: expected I64, got {:?}", m.dtype));
        }
        Ok(self
            .raw(name)?
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect())
    }

    /// Integer tensor as `i64`, accepting either an I32 or an I64 golden.
    /// The QSA indexer selection is stored as int32 while the MoE router's is
    /// int64, so callers should not have to guess.
    pub fn ints(&self, name: &str) -> Result<Vec<i64>, String> {
        match self.header.tensors.get(name).map(|m| m.dtype) {
            Some(Dtype::I64) => self.i64s(name),
            Some(Dtype::I32) => Ok(self.i32s(name)?.into_iter().map(|x| x as i64).collect()),
            other => Err(format!("{name}: expected an integer tensor, got {other:?}")),
        }
    }

    pub fn i32s(&self, name: &str) -> Result<Vec<i32>, String> {
        let m = self
            .header
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found: {name}"))?;
        if m.dtype != Dtype::I32 {
            return Err(format!("{name}: expected I32, got {:?}", m.dtype));
        }
        Ok(self
            .raw(name)?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect())
    }
}

/// Compare two tensors produced by one bf16 stage.
pub fn compare(name: &str, got: &[f32], want: &[f32]) -> bool {
    compare_chained(name, got, want, 1)
}

/// Compare two tensors produced by `stages` chained bf16 stages.
///
/// Each bf16 stage rounds its inputs and output, so the tolerable error grows
/// with the number of stages between the reference tensor and the one being
/// checked: the bound is `2% * stages` of the reference magnitude.  Use `1` for
/// a tensor the engine computes directly from golden inputs, and the actual
/// chain length for a composite (e.g. hyper-connection followed by a router
/// GEMM is 3).
pub fn compare_chained(name: &str, got: &[f32], want: &[f32], stages: usize) -> bool {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    let (max_abs, max_rel, scale, worst) = measure(got, want);
    // bf16 keeps 8 significand bits: one rounding is ~2^-9 relative. Several
    // roundings plus a different reduction order stays well inside 2%.
    //
    // The bound is relative to the reference magnitude with only a tiny
    // absolute floor: an earlier `scale.max(1.0)` floor let an all-zero tensor
    // pass whenever the reference happened to be small.
    let ok = max_abs <= (0.02 * stages as f32 * scale).max(1e-6);
    let tag = if stages == 1 {
        String::new()
    } else {
        format!("  [{stages} chained bf16 stages]")
    };
    println!(
        "{:<40} max_abs {:>10.3e}  max_rel {:>10.3e}  max|ref| {:>10.3e}  {}{}",
        name,
        max_abs,
        max_rel,
        scale,
        if ok { "ok" } else { "FAIL" },
        tag
    );
    if !ok {
        println!(
            "    worst at flat index {worst}: got {:e} want {:e}",
            got[worst], want[worst]
        );
    }
    ok
}

/// `(max_abs, max_rel, scale, worst_index)` of `got` against `want`; both errors are NaN when a
/// value on either side is not finite.
fn measure(got: &[f32], want: &[f32]) -> (f32, f32, f32, usize) {
    let Diff { max_abs, scale, worst, non_finite, .. } = diff(got, want);
    let max_rel = if non_finite > 0 {
        f32::NAN
    } else {
        got.iter()
            .zip(want)
            .filter(|(_, w)| w.abs() > 1e-3)
            .fold(0f32, |m, (g, w)| m.max((g - w).abs() / w.abs()))
    };
    (max_abs, max_rel, scale, worst)
}

/// How one QSA selection row compares with the golden's (#189).  A row is upstream's
/// `select_compression_indices` layout for a query at position `pos`: `len - (group - 1)`
/// entries of whole groups (`g*group ..= g*group + group - 1`), padded with -1 at the end, then
/// `group - 1` tail entries `c*group + j` (`c` = complete groups), -1 past `pos`.
#[derive(Debug, PartialEq)]
pub enum QsaRow {
    Same,
    /// The same groups in another order, and they cover every position the query can see.
    OrderOnly,
    Differs(String),
}

/// True when `row` holds every position `0..=pos`: the selection then attends every key the
/// query can see, so its order cannot change the output.
pub fn qsa_covers_all(row: &[i64], pos: usize) -> bool {
    (0..=pos).all(|i| row.contains(&(i as i64)))
}

pub fn qsa_row(got: &[i64], want: &[i64], pos: usize, group: usize) -> QsaRow {
    let differs = |why: &str| QsaRow::Differs(why.to_string());
    if got == want {
        return QsaRow::Same;
    }
    if got.len() != want.len() {
        return QsaRow::Differs(format!("length {} against {}", got.len(), want.len()));
    }
    // before `group - 1` and any division by `group`
    if group == 0 {
        return differs("not budget + tail");
    }
    let tail = group - 1;
    if got.len() < tail || !(got.len() - tail).is_multiple_of(group) {
        return differs("not budget + tail");
    }
    let budget = got.len() - tail;
    let complete = (pos + 1) / group;
    for j in 0..tail {
        let p = complete * group + j;
        let expect = if p <= pos { p as i64 } else { -1 };
        if got[budget + j] != expect {
            return QsaRow::Differs(format!("wrong tail: entry {j} is {}, expected {expect}", got[budget + j]));
        }
    }
    let mut seen = vec![false; complete];
    let mut padded = false;
    for (i, chunk) in got[..budget].chunks_exact(group).enumerate() {
        if chunk.iter().all(|&x| x == -1) {
            padded = true;
            continue;
        }
        // a negative or huge first entry fails the conversion or the `< complete` test
        let g = usize::try_from(chunk[0]).map_or(usize::MAX, |x| x / group);
        if g >= complete || chunk.iter().enumerate().any(|(k, &x)| x != (g * group + k) as i64) {
            return QsaRow::Differs(format!("chunk {i} is not a complete group"));
        }
        if padded {
            return differs("padding before a group");
        }
        if std::mem::replace(&mut seen[g], true) {
            return QsaRow::Differs(format!("group {g} twice"));
        }
    }
    let sorted = |row: &[i64]| {
        let mut v = row.to_vec();
        v.sort_unstable();
        v
    };
    if sorted(got) != sorted(want) {
        return differs("selects other groups");
    }
    if !qsa_covers_all(got, pos) {
        return differs("the budget binds: order is compared exactly");
    }
    QsaRow::OrderOnly
}

#[cfg(test)]
mod qsa_tests {
    use super::{compare, compare_chained, qsa_covers_all, qsa_row, QsaRow};

    #[test]
    fn compare_rejects_a_non_finite_value() {
        let (nan, inf) = (f32::NAN, f32::INFINITY);
        assert!(compare("clean", &[1.0, 2.0], &[1.0, 2.0]));
        assert!(compare("zeros", &[0.0; 2], &[0.0; 2]));
        for (got, want) in [([1.0, nan], [1.0, 2.0]), ([1.0, 2.0], [1.0, nan]), ([1.0, nan], [1.0, nan]), ([1.0, inf], [1.0, inf])] {
            assert!(!compare("non-finite", &got, &want), "{got:?} {want:?}");
            assert!(!compare_chained("non-finite, chained", &got, &want, 3), "{got:?} {want:?}");
        }
    }

    /// `groups` whole groups of 4, padded with -1 to 32 entries, then the 3-entry `tail`.
    fn row(groups: &[i64], tail: [i64; 3]) -> Vec<i64> {
        let mut v: Vec<i64> = groups.iter().flat_map(|&g| (0..4).map(move |k| g * 4 + k)).collect();
        v.resize(32, -1);
        v.extend(tail);
        v
    }
    // the tiny goldens' own rows: step 0 (pos 32) of each fixture, step 3 (pos 35) of both
    fn fp32_step0() -> Vec<i64> {
        row(&[6, 4, 3, 2, 5, 0, 7, 1], [32, -1, -1])
    }
    fn bf16_step0() -> Vec<i64> {
        row(&[6, 4, 3, 5, 2, 0, 7, 1], [32, -1, -1])
    }
    fn step3() -> Vec<i64> {
        row(&[3, 5, 1, 7, 2, 0, 8, 6], [-1, -1, -1])
    }
    /// `got`'s chunk `i` replaced.
    fn with_chunk(mut got: Vec<i64>, i: usize, chunk: [i64; 4]) -> Vec<i64> {
        got[i * 4..(i + 1) * 4].copy_from_slice(&chunk);
        got
    }
    fn why(got: &[i64], want: &[i64], pos: usize) -> String {
        match qsa_row(got, want, pos, 4) {
            QsaRow::Differs(why) => why,
            other => panic!("expected Differs, got {other:?}"),
        }
    }

    #[test]
    fn same_row_is_same() {
        assert_eq!(qsa_row(&fp32_step0(), &fp32_step0(), 32, 4), QsaRow::Same);
    }

    #[test]
    fn step0_reorder_is_order_only() {
        assert_eq!(fp32_step0().iter().zip(bf16_step0()).filter(|(a, b)| **a != *b).count(), 8);
        assert_eq!(qsa_row(&fp32_step0(), &bf16_step0(), 32, 4), QsaRow::OrderOnly);
    }

    #[test]
    fn changed_group_fails() {
        // group 8 is not complete at position 32
        let got = with_chunk(fp32_step0(), 3, [32, 33, 34, 35]);
        assert_eq!(why(&got, &bf16_step0(), 32), "chunk 3 is not a complete group");
    }

    #[test]
    fn duplicate_group_fails() {
        let got = with_chunk(fp32_step0(), 3, [0, 1, 2, 3]);
        assert_eq!(why(&got, &bf16_step0(), 32), "group 0 twice");
    }

    #[test]
    fn misaligned_group_fails() {
        for chunk in [[9, 10, 11, 12], [8, 9, 11, 10], [-4, -3, -2, -1], [i64::MAX, 0, 0, 0], [i64::MIN, 0, 0, 0]] {
            let got = with_chunk(fp32_step0(), 3, chunk);
            assert_eq!(why(&got, &bf16_step0(), 32), "chunk 3 is not a complete group", "{chunk:?}");
        }
    }

    #[test]
    fn wrong_tail_fails() {
        let got = row(&[6, 4, 3, 2, 5, 0, 7, 1], [-1, -1, -1]);
        assert_eq!(why(&got, &bf16_step0(), 32), "wrong tail: entry 0 is -1, expected 32");
        // not the layout at all: no group size, a short row, a row that is not budget + tail
        let (a, b) = (fp32_step0(), bf16_step0());
        assert_eq!(qsa_row(&a, &b, 32, 0), QsaRow::Differs("not budget + tail".into()));
        assert_eq!(why(&a[..2], &b[1..3], 32), "not budget + tail");
        assert_eq!(why(&a[..34], &b[..34], 32), "not budget + tail");
        assert_eq!(why(&a[..34], &b, 32), "length 34 against 35");
    }

    #[test]
    fn partial_padding_fails() {
        let got = with_chunk(fp32_step0(), 3, [8, 9, -1, -1]);
        assert_eq!(why(&got, &bf16_step0(), 32), "chunk 3 is not a complete group");
    }

    #[test]
    fn padding_before_group_fails() {
        let want = row(&[0, 1], [8, 9, -1]);
        let mut got = row(&[0], [8, 9, -1]);
        got[8..12].copy_from_slice(&[4, 5, 6, 7]);
        assert_eq!(why(&got, &want, 9), "padding before a group");
        assert_eq!(qsa_row(&row(&[1, 0], [8, 9, -1]), &want, 9, 4), QsaRow::OrderOnly);
    }

    #[test]
    fn budget_bound_reorder_fails() {
        let got = row(&[5, 3, 1, 7, 2, 0, 8, 6], [-1, -1, -1]);
        assert_eq!(why(&got, &step3(), 35), "the budget binds: order is compared exactly");
    }

    #[test]
    fn budget_bound_changed_group_fails() {
        // group 4 is complete at position 35, and the golden does not select it
        let got = with_chunk(step3(), 1, [16, 17, 18, 19]);
        assert_eq!(why(&got, &step3(), 35), "selects other groups");
    }

    #[test]
    fn covers_all_matches_forwardcheck() {
        let rows: [&[i64]; 3] = [&[0, -1, -1], &[1, 0, -1], &[2, 0, 1]];
        assert!(rows.iter().enumerate().all(|(r, row)| qsa_covers_all(row, r)));
        assert!(!qsa_covers_all(&[2, 0, -1], 2));
    }
}
