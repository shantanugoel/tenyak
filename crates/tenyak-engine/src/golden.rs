//! Reader for the oracle's golden dumps (`tools/oracle` output).
//!
//! The dumps are safetensors files whose float tensors are stored as fp32
//! (bf16 -> fp32 is lossless, so the bf16 goldens keep their exact bits) and
//! whose index tensors are int64, except the QSA indexer selection which is
//! int32.

use std::path::Path;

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
///
/// For a *deep* stack (the real 40-layer model) the linear model is far too
/// loose — use [`compare_at_depth`], which keeps the strict verdict visible.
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

/// Compare a tensor that sits `depth` layers deep in the stack.
///
/// A tensor at depth `d` is computed from a residual stream that already carries
/// `d` layers of accumulated rounding, so the single-stage 2 % bound is the
/// wrong bound for it.  Independent roundings add in quadrature, giving
/// `2% * sqrt(1 + depth)` of the reference magnitude — an upper bound rather
/// than a fitted threshold, and deliberately loose: the *tight* local check is
/// that each layer's own residual stream stays inside the strict 2 % bound,
/// which [`compare_at_depth`] also reports so a real bug cannot hide behind the
/// looser one.
pub fn compare_at_depth(name: &str, got: &[f32], want: &[f32], depth: usize) -> bool {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    let (max_abs, max_rel, scale, worst) = measure(got, want);
    let strict = max_abs <= (0.02 * scale).max(1e-6);
    let bound = 0.02 * (1.0 + depth as f32).sqrt();
    let ok = max_abs <= (bound * scale).max(1e-6);
    let verdict = match (ok, strict) {
        (true, true) => "ok",
        (true, false) => "ok (drift)",
        (false, _) => "FAIL",
    };
    println!(
        "{:<40} max_abs {:>10.3e}  max_rel {:>10.3e}  max|ref| {:>10.3e}  {:<11} \
         [depth {depth}, bound {:.1}% of scale, strict 2%: {}]",
        name,
        max_abs,
        max_rel,
        scale,
        verdict,
        bound * 100.0,
        if strict { "ok" } else { "over" }
    );
    if !ok {
        println!(
            "    worst at flat index {worst}: got {:e} want {:e}",
            got[worst], want[worst]
        );
    }
    ok
}

/// `(max_abs, max_rel, scale, worst_index)` of `got` against `want`.
fn measure(got: &[f32], want: &[f32]) -> (f32, f32, f32, usize) {
    let mut max_abs = 0f32;
    let mut max_rel = 0f32;
    let mut scale = 0f32;
    let mut worst = 0usize;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let d = (g - w).abs();
        if d > max_abs {
            max_abs = d;
            worst = i;
        }
        scale = scale.max(w.abs());
        if w.abs() > 1e-3 {
            max_rel = max_rel.max(d / w.abs());
        }
    }
    (max_abs, max_rel, scale, worst)
}
