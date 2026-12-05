//! Greedy token choice over a logits row.

/// The largest value of `row`, ignoring `NaN`; `-inf` for an empty row or one
/// with nothing but `-inf` and `NaN`.
///
/// Sixteen independent running maxima, so the loop vectorizes: ~80 µs over a
/// 248k-entry row against ~300 µs for a single running `(index, value)` pair.
pub fn row_max(row: &[f32]) -> f32 {
    const L: usize = 16;
    let mut acc = [f32::NEG_INFINITY; L];
    let mut chunks = row.chunks_exact(L);
    for c in &mut chunks {
        for j in 0..L {
            let x = c[j];
            acc[j] = if x > acc[j] { x } else { acc[j] };
        }
    }
    let mut m = f32::NEG_INFINITY;
    for &x in acc.iter().chain(chunks.remainder()) {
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
