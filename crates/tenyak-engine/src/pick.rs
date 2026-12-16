//! Greedy token choice over a logits row.

/// The largest value of `row`, ignoring `NaN`; `-inf` for an empty row or one
/// with nothing but `-inf` and `NaN`.
///
/// Sixteen independent running maxima, so the loop vectorizes: ~80 µs over a
/// 248k-entry row against ~300 µs for a single running `(index, value)` pair.
pub fn row_max(row: &[f32]) -> f32 {
    const L: usize = 16;
    let mut acc = [f32::NEG_INFINITY; L];
    let (chunks, rem) = row.as_chunks::<L>();
    for c in chunks {
        for j in 0..L {
            let x = c[j];
            acc[j] = if x > acc[j] { x } else { acc[j] };
        }
    }
    let mut m = f32::NEG_INFINITY;
    for &x in acc.iter().chain(rem) {
        if x > m {
            m = x;
        }
    }
    m
}

/// The index of the largest value, ties going to the lowest index.
///
/// `NaN` is ignored (it is never greater than anything), and a row whose every
/// element is `-inf` or `NaN` yields 0: the same answer as the obvious loop
/// that keeps the first strictly greater element.
pub fn argmax(row: &[f32]) -> u32 {
    let m = row_max(row);
    if !(m > f32::NEG_INFINITY) {
        return 0;
    }
    row.iter().position(|&x| x == m).unwrap_or(0) as u32
}

/// The index of the largest value whose index is not in `excluded`, ties going
/// to the lowest index and `NaN` ignored, like [`argmax`].  If the maximum over
/// the non-excluded entries is not above `-inf`, returns the first
/// non-excluded index (or 0 when every index is excluded).
pub fn argmax_excluding(row: &[f32], excluded: &[u32]) -> u32 {
    let mut top = f32::NEG_INFINITY;
    let mut best = None;
    let mut first = None;
    for (i, &x) in row.iter().enumerate() {
        let i = i as u32;
        if excluded.contains(&i) {
            continue;
        }
        if first.is_none() {
            first = Some(i);
        }
        if x > top {
            top = x;
            best = Some(i);
        }
    }
    if !(top > f32::NEG_INFINITY) {
        return first.unwrap_or(0);
    }
    best.unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn slow(row: &[f32]) -> u32 {
        let mut best = (0usize, f32::NEG_INFINITY);
        for (i, x) in row.iter().enumerate() {
            if *x > best.1 {
                best = (i, *x);
            }
        }
        best.0 as u32
    }

    #[test]
    fn argmax_excluding_semantics() {
        let without = |row: &[f32], ex: &[u32]| -> u32 {
            let mut r: Vec<f32> = row.to_vec();
            for &i in ex {
                if let Some(x) = r.get_mut(i as usize) {
                    *x = f32::NAN;
                }
            }
            argmax(&r)
        };
        // EOS is the largest: skip it and take the next largest
        let row = [1.0, 5.0, 3.0, 2.0];
        assert_eq!(argmax_excluding(&row, &[1]), without(&row, &[1]));
        assert_eq!(argmax_excluding(&row, &[1]), 2);
        // ties go to the lowest non-excluded index
        let tie = [4.0, 4.0, 4.0];
        assert_eq!(argmax_excluding(&tie, &[0]), without(&tie, &[0]));
        assert_eq!(argmax_excluding(&tie, &[0, 1]), 2);
        // NaN ignored, then the largest finite non-excluded
        let nan = [f32::NAN, 2.0, 3.0];
        assert_eq!(argmax_excluding(&nan, &[2]), without(&nan, &[2]));
        assert_eq!(argmax_excluding(&nan, &[2]), 1);
        // [NaN, -inf]: no entry above -inf -> first non-excluded
        assert_eq!(argmax_excluding(&[f32::NAN, f32::NEG_INFINITY], &[]), 0);
        assert_eq!(argmax_excluding(&[f32::NAN, f32::NEG_INFINITY], &[0]), 1);
        // all -inf / all NaN -> first non-excluded
        assert_eq!(argmax_excluding(&[f32::NEG_INFINITY; 4], &[0]), 1);
        assert_eq!(argmax_excluding(&[f32::NAN; 4], &[0, 1]), 2);
        // excluded-only: matches argmax of the all-NaN replaced row (0)
        assert_eq!(argmax_excluding(&[1.0, 2.0], &[0, 1]), without(&[1.0, 2.0], &[0, 1]));
        assert_eq!(argmax_excluding(&[1.0, 2.0], &[0, 1]), 0);
    }

    #[test]
    fn matches_the_obvious_loop() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[f32::NAN, 1.0, 2.0]), 2);
        assert_eq!(argmax(&[f32::NEG_INFINITY; 4]), 0);
        assert_eq!(argmax(&[f32::NAN; 40]), 0);
        assert_eq!(argmax(&[]), 0);
        let mut s = 12345u64;
        for n in [1usize, 15, 16, 17, 33, 1000, 4099] {
            for _ in 0..20 {
                let row: Vec<f32> = (0..n)
                    .map(|_| {
                        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        match s >> 60 {
                            0 => f32::NAN,
                            1 => f32::NEG_INFINITY,
                            _ => ((s >> 40) % 64) as f32,
                        }
                    })
                    .collect();
                assert_eq!(argmax(&row), slow(&row));
            }
        }
    }
}
