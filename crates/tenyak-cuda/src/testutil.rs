//! Shared helpers for the kernel test binaries: deterministic random data,
//! bf16 round-tripping, host<->device transfers, and a comparison that reports
//! the max absolute error against a reference.

use crate::{bf16_to_f32, f32_to_bf16, DeviceBuf};

/// Deterministic uniform values in [-1, 1) from splitmix64.
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
    pub fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.unit()).collect()
    }
}

pub fn to_bf16(v: &[f32]) -> Vec<u16> {
    v.iter().map(|x| f32_to_bf16(*x)).collect()
}

/// Round-trip through bf16 so a CPU reference sees exactly what the GPU sees.
pub fn round_bf16(v: &[f32]) -> Vec<f32> {
    v.iter().map(|x| bf16_to_f32(f32_to_bf16(*x))).collect()
}

pub fn upload(v: &[f32]) -> DeviceBuf {
    let bits = to_bf16(v);
    let buf = DeviceBuf::new(bits.len() * 2).expect("alloc");
    buf.copy_from_host(&bits).expect("h2d");
    buf
}

pub fn download(buf: &DeviceBuf, n: usize) -> Vec<f32> {
    let mut bits = vec![0u16; n];
    buf.copy_to_host(&mut bits).expect("d2h");
    bits.into_iter().map(bf16_to_f32).collect()
}

pub fn download_i32(buf: &DeviceBuf, n: usize) -> Vec<i32> {
    let mut v = vec![0i32; n];
    buf.copy_to_host(&mut v).expect("d2h");
    v
}

pub fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// The two float types a check compares in.
pub trait Float: Copy + PartialOrd + std::ops::Sub<Output = Self> {
    const ZERO: Self;
    const NAN: Self;
    fn abs(self) -> Self;
    fn is_finite(self) -> bool;
}

macro_rules! float {
    ($($t:ident)*) => {$(
        impl Float for $t {
            const ZERO: Self = 0.0;
            const NAN: Self = $t::NAN;
            fn abs(self) -> Self {
                $t::abs(self)
            }
            fn is_finite(self) -> bool {
                $t::is_finite(self)
            }
        }
    )*};
}
float!(f32 f64);

/// The largest difference between two tensors, for a check's verdict.
///
/// `f32::max` drops a NaN and `NaN > bound` is false, so a hand-written fold passes a NaN.  Here
/// **one non-finite value on either side, equal infinities included, makes `max_abs` NaN for
/// good**, and NaN fails both `max_abs <= bound` and a control's `max_abs > bound`.  Write
/// verdicts in that form (never `!(max_abs > bound)`), and never put `max_abs` through
/// `f32::max`, which would drop the NaN again.
#[derive(Clone, Copy, Debug)]
pub struct Diff<F> {
    /// largest `|got - want|`; NaN once a value is not finite
    pub max_abs: F,
    /// largest finite `|want|`
    pub scale: F,
    /// index of `max_abs` (the first, 0 when nothing differs), or of the first non-finite value
    pub worst: usize,
    /// elements that differ; `0.0` and `-0.0` do not, a non-finite value always does
    pub differ: usize,
    /// elements that are not finite on either side
    pub non_finite: usize,
    n: usize,
}

impl<F: Float> Diff<F> {
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Diff { max_abs: F::ZERO, scale: F::ZERO, worst: 0, differ: 0, non_finite: 0, n: 0 }
    }

    pub fn push(&mut self, got: F, want: F) {
        let i = self.n;
        self.n += 1;
        if want.is_finite() && want.abs() > self.scale {
            self.scale = want.abs();
        }
        if !(got.is_finite() && want.is_finite()) {
            if self.non_finite == 0 {
                self.worst = i;
            }
            self.non_finite += 1;
            self.differ += 1;
            self.max_abs = F::NAN;
            return;
        }
        let d = (got - want).abs();
        if d > F::ZERO {
            self.differ += 1;
        }
        if d > self.max_abs {
            self.max_abs = d;
            self.worst = i;
        }
    }
}

/// [`Diff`] of two equally long tensors.
pub fn diff<F: Float>(got: &[F], want: &[F]) -> Diff<F> {
    assert_eq!(got.len(), want.len(), "length mismatch");
    let mut d = Diff::new();
    for (g, w) in got.iter().zip(want) {
        d.push(*g, *w);
    }
    d
}

/// Equal length, every value finite, every bit equal (`0.0` against `-0.0` is not).
pub fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits())
}

/// Whether `new` replaces `worst` in a fold over several errors; a NaN replaces any number and is
/// never replaced.
pub fn worse<F: Float>(new: F, worst: F) -> bool {
    let nan = |x: F| x.partial_cmp(&x).is_none();
    !nan(worst) && (nan(new) || new > worst)
}

pub fn compare(name: &str, got: &[f32], want: &[f32]) -> bool {
    assert_eq!(got.len(), want.len(), "{name}: length mismatch");
    let Diff { max_abs, scale, .. } = diff(got, want);
    // bf16 keeps 8 significand bits, so one rounding is ~2^-9 relative; allow a
    // few roundings on top of the reference's own magnitude.
    let ok = max_abs <= 0.02 * scale.max(1.0);
    println!(
        "{:<34} max_abs_err {:>10.3e}  max|ref| {:>10.3e}  {}",
        name,
        max_abs,
        scale,
        if ok { "ok" } else { "FAIL" }
    );
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAN: f32 = f32::NAN;
    const INF: f32 = f32::INFINITY;

    #[test]
    fn a_non_finite_value_on_either_side_fails() {
        for (what, got, want) in [
            ("NaN got", vec![NAN], vec![0.0]),
            ("NaN want", vec![0.0], vec![NAN]),
            ("NaN on both sides", vec![NAN], vec![NAN]),
            ("NaN before a real difference", vec![NAN, 10.0], vec![0.0, 1.0]),
            ("NaN after a real difference", vec![10.0, NAN], vec![1.0, 0.0]),
            ("infinity against finite", vec![INF], vec![1.0]),
            ("finite against infinity", vec![1.0], vec![INF]),
            ("equal infinities", vec![INF], vec![INF]),
            ("opposite infinities", vec![INF], vec![-INF]),
        ] {
            let d = diff(&got, &want);
            assert!(d.max_abs.is_nan() && d.non_finite == 1, "{what}: {d:?}");
            assert!(!compare(what, &got, &want), "{what}");
            assert!(!same_bits(&got, &want), "{what}");
        }
        let d = diff(&[10.0, NAN, 1.0], &[1.0, 0.0, INF]);
        assert_eq!((d.worst, d.non_finite, d.differ, d.scale), (1, 2, 3, 1.0));
    }

    #[test]
    fn finite_tensors_report_the_largest_difference() {
        let d = diff(&[1.0, 2.5, 3.0, -4.5], &[1.0, 2.0, 3.0, -4.0]);
        assert_eq!((d.max_abs, d.scale, d.worst, d.differ, d.non_finite), (0.5, 4.0, 1, 2, 0));
        let zero = diff(&[0f32; 3], &[0f32; 3]);
        assert_eq!((zero.max_abs, zero.scale, zero.differ), (0.0, 0.0, 0));
        assert!(same_bits(&[0f32; 3], &[0f32; 3]) && compare("zeros", &[0f32; 3], &[0f32; 3]));
        let empty = diff::<f32>(&[], &[]);
        assert_eq!((empty.max_abs, empty.scale, empty.differ, empty.non_finite), (0.0, 0.0, 0, 0));
        assert!(same_bits(&[], &[]));
        // signed zeros: no difference, other bits
        assert_eq!(diff(&[0f32], &[-0f32]).differ, 0);
        assert!(!same_bits(&[0f32], &[-0f32]));
        assert!(!same_bits(&[1.0], &[1.0, 1.0]));
        // a finite overflow is an infinite difference, which no finite bound admits
        assert_eq!(diff(&[f32::MAX], &[-f32::MAX]).max_abs, INF);
    }

    #[test]
    fn push_works_in_f64() {
        let mut d = Diff::new();
        d.push(1.0 + 1e-12, 1.0f64);
        assert!(d.max_abs > 0.0 && d.max_abs < 1e-11);
        d.push(f64::NAN, 1.0);
        d.push(5.0, 1.0);
        assert!(d.max_abs.is_nan() && d.worst == 1 && d.differ == 3);
    }

    #[test]
    fn a_nan_worst_sticks() {
        assert!(worse(NAN, 0.0));
        assert!(!worse(0.5, NAN));
        assert!(!worse(NAN, NAN));
        assert!(!worse(0.02, 0.02));
        assert!(worse(0.03, 0.01));
    }
}
