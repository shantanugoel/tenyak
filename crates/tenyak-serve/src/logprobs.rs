//! Log-probabilities: of the sampled tokens, of the prompt's tokens, and the
//! most likely alternatives at each position.
//!
//! One position costs one pass over its 248 320-wide logits row on top of the
//! sampler's: a log-sum-exp (max, then `exp` summed per 64-element block in
//! f32 and across blocks in f64, as the sampler does) that also ranks the
//! token, plus a bounded top-k selection when alternatives are asked for —
//! ~0.3 ms a row.  Nothing here runs for a request that does not ask.
//!
//! Which distribution: [`LogprobsMode::Raw`] (the default, vLLM's
//! `raw_logprobs`) is the model's own, `log_softmax(logits)`, before
//! `logit_bias`, penalties, the grammar mask, the `min_tokens` end-of-sequence
//! ban and temperature.  [`LogprobsMode::Processed`] is the distribution after
//! all of those (temperature included) but before the `top_k` / `top_p` /
//! `min_p` truncation: a token the mask or a ban excluded has `-inf`, which
//! the JSON shapes write as `-9999.0` (OpenAI's value).

use crate::sampler::{exp_f32, row_max, select_top_k_into};

/// The most alternatives `top_logprobs` / `logprobs` / `prompt_logprobs` may
/// ask for (OpenAI's chat limit; vLLM's default `max_logprobs`).
pub const MAX_TOP: usize = 20;

/// What `-inf` becomes in a JSON response.
pub const NEG_INF_JSON: f64 = -9999.0;

/// Which distribution the logprobs describe (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum LogprobsMode {
    #[default]
    Raw,
    Processed,
}

impl LogprobsMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "raw" | "raw_logprobs" => Ok(LogprobsMode::Raw),
            "processed" | "processed_logprobs" => Ok(LogprobsMode::Processed),
            other => Err(format!("--logprobs-mode takes raw or processed, got {other:?}")),
        }
    }
}

/// One position: the token there and its logprob, its rank (1 = the most
/// likely), and the `top` most likely tokens with theirs, most likely first.
#[derive(Clone, Debug, PartialEq)]
pub struct TokenLogprob {
    pub token: u32,
    pub logprob: f32,
    pub rank: usize,
    pub top: Vec<(u32, f32)>,
}

/// Reusable scratch, so a row allocates nothing but its `top`.
#[derive(Default)]
pub struct Scratch {
    heap: Vec<(f32, u32)>,
    cands: Vec<(u32, f32)>,
    row: Vec<f32>,
}

/// The logprobs of `token` and of the `k` most likely tokens of
/// `log_softmax(row * scale)`.
///
/// `scale` is `1 / temperature` for the processed distribution, `1`
/// otherwise.  Ties in the top-k go to the lower id, as in the sampler.
pub fn row_logprobs(row: &[f32], scale: f32, token: u32, k: usize, s: &mut Scratch) -> TokenLogprob {
    let n = row.len();
    if n == 0 {
        return TokenLogprob { token, logprob: f32::NEG_INFINITY, rank: 1, top: Vec::new() };
    }
    let row = if scale != 1.0 {
        s.row.clear();
        s.row.extend(row.iter().map(|&x| x * scale));
        &s.row[..]
    } else {
        row
    };
    let k = k.min(n);
    let m = if k > 0 {
        select_top_k_into(row, k, &mut s.heap, &mut s.cands);
        // the selection's best is the max (NaN never enters it past the
        // first k elements; recompute if one did)
        let best = s.cands[0].1;
        if best.is_nan() {
            row_max(row)
        } else {
            best
        }
    } else {
        row_max(row)
    };
    let xt = row.get(token as usize).copied().unwrap_or(f32::NEG_INFINITY);
    let mut total = 0f64;
    let mut above = 0usize;
    if m.is_finite() {
        for chunk in row.chunks(64) {
            let mut b = 0f32;
            for &x in chunk {
                b += exp_f32(x - m);
                above += (x > xt) as usize;
            }
            total += b as f64;
        }
    }
    let ln_total = total.ln();
    let lp = |x: f32| -> f32 {
        if !m.is_finite() || x == f32::NEG_INFINITY || x.is_nan() {
            f32::NEG_INFINITY
        } else {
            ((x - m) as f64 - ln_total) as f32
        }
    };
    let top = if k > 0 { s.cands.iter().map(|&(i, x)| (i, lp(x))).collect() } else { Vec::new() };
    TokenLogprob { token, logprob: lp(xt), rank: above + 1, top }
}

/// [`row_logprobs`] for many bf16 rows at once (prompt logprobs): row `i` of
/// `rows` (`[n, vocab]`, bf16 bits) scores `targets[i]`.  Rows are spread
/// over up to 16 threads; the results are the same as one at a time.
pub fn rows_logprobs_bf16(rows: &[u16], vocab: usize, targets: &[u32], k: usize) -> Vec<TokenLogprob> {
    let n = targets.len();
    assert_eq!(rows.len(), n * vocab, "rows_logprobs_bf16: {} rows for {} targets", rows.len() / vocab.max(1), n);
    let threads = std::thread::available_parallelism().map_or(4, |t| t.get()).clamp(1, 16).min(n.max(1));
    let per = n.div_ceil(threads.max(1)).max(1);
    let mut out: Vec<Option<TokenLogprob>> = vec![None; n];
    std::thread::scope(|sc| {
        for (c, slot) in out.chunks_mut(per).enumerate() {
            sc.spawn(move || {
                let mut s = Scratch::default();
                let mut row = vec![0f32; vocab];
                for (j, o) in slot.iter_mut().enumerate() {
                    let i = c * per + j;
                    for (d, &b) in row.iter_mut().zip(&rows[i * vocab..(i + 1) * vocab]) {
                        *d = f32::from_bits((b as u32) << 16);
                    }
                    *o = Some(row_logprobs(&row, 1.0, targets[i], k, &mut s));
                }
            });
        }
    });
    out.into_iter().map(|o| o.expect("every row scored")).collect()
}

/// A logprob as JSON: `-inf` (a masked or banned token) as `-9999.0`.
pub fn json_logprob(x: f32) -> f64 {
    if x.is_finite() {
        x as f64
    } else {
        NEG_INF_JSON
    }
}

/// How a token is written in a logprobs entry: its text when its bytes are
/// valid UTF-8 on their own, else `bytes:\xNN...` (what OpenAI writes for a
/// token that splits a character).
pub fn token_text(bytes: &[u8]) -> String {
    match std::str::from_utf8(bytes) {
        Ok(s) => s.to_string(),
        Err(_) => {
            let mut s = String::from("bytes:");
            for b in bytes {
                s.push_str(&format!("\\x{b:02x}"));
            }
            s
        }
    }
}

/// Character offsets of tokens in the text they decode to (completions'
/// `text_offset`): the offset of a token is the number of characters in the
/// longest valid UTF-8 prefix of everything before it.
#[derive(Default)]
pub struct Offsets {
    bytes: Vec<u8>,
    /// Bytes of `bytes` known to be valid UTF-8, and their characters.
    valid: usize,
    chars: usize,
}

impl Offsets {
    /// Start after `chars` characters of text that are not tokens here (an
    /// echoed prompt when the generated tokens are counted alone).
    pub fn starting_at(chars: usize) -> Self {
        Offsets { chars, ..Default::default() }
    }

    /// The offset of a token with these bytes; then account for them.
    pub fn push(&mut self, token_bytes: &[u8]) -> usize {
        let at = self.chars;
        self.bytes.extend_from_slice(token_bytes);
        let rest = &self.bytes[self.valid..];
        let good = match std::str::from_utf8(rest) {
            Ok(s) => s,
            Err(e) => std::str::from_utf8(&rest[..e.valid_up_to()]).unwrap_or_default(),
        };
        self.chars += good.chars().count();
        self.valid += good.len();
        // keep the buffer short: only the incomplete tail matters
        if self.valid > 4096 {
            self.bytes.drain(..self.valid);
            self.valid = 0;
        }
        at
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(row: &[f32]) -> Vec<f64> {
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
        let s: f64 = row.iter().map(|&x| (x as f64 - m).exp()).sum();
        row.iter().map(|&x| x as f64 - m - s.ln()).collect()
    }

    #[test]
    fn matches_an_f64_log_softmax() {
        let mut rng = crate::sampler::Rng::from_seed(5);
        let row: Vec<f32> = (0..50_000).map(|_| (rng.next_f32() - 0.5) * 40.0).collect();
        let want = reference(&row);
        let mut s = Scratch::default();
        for &t in &[0u32, 17, 49_999] {
            let got = row_logprobs(&row, 1.0, t, 5, &mut s);
            assert!((got.logprob as f64 - want[t as usize]).abs() < 1e-5, "{} vs {}", got.logprob, want[t as usize]);
            let rank = row.iter().filter(|&&x| x > row[t as usize]).count() + 1;
            assert_eq!(got.rank, rank);
            assert_eq!(got.top.len(), 5);
            let mut order: Vec<usize> = (0..row.len()).collect();
            order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
            for (j, &(i, lp)) in got.top.iter().enumerate() {
                assert_eq!(i as usize, order[j]);
                assert!((lp as f64 - want[i as usize]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn scale_and_masked_tokens() {
        let row = [1.0f32, 2.0, f32::NEG_INFINITY, 0.5];
        let mut s = Scratch::default();
        let a = row_logprobs(&row, 0.5, 1, 4, &mut s);
        let want = reference(&[0.5, 1.0, f32::NEG_INFINITY, 0.25]);
        assert!((a.logprob as f64 - want[1]).abs() < 1e-6);
        assert_eq!(a.top.last().map(|t| t.0), Some(2));
        assert_eq!(a.top.last().map(|t| t.1), Some(f32::NEG_INFINITY));
        assert_eq!(json_logprob(f32::NEG_INFINITY), NEG_INF_JSON);
        let b = row_logprobs(&row, 1.0, 2, 0, &mut s);
        assert_eq!(b.logprob, f32::NEG_INFINITY);
        assert_eq!(b.rank, 4);
    }

    #[test]
    fn bf16_rows_in_parallel_equal_one_at_a_time() {
        let vocab = 1000;
        let mut rng = crate::sampler::Rng::from_seed(9);
        let rows: Vec<u16> = (0..37 * vocab).map(|_| (((rng.next_f32() - 0.5) * 20.0).to_bits() >> 16) as u16).collect();
        let targets: Vec<u32> = (0..37).map(|i| (i * 13) as u32).collect();
        let got = rows_logprobs_bf16(&rows, vocab, &targets, 3);
        let mut s = Scratch::default();
        for (i, g) in got.iter().enumerate() {
            let row: Vec<f32> = rows[i * vocab..(i + 1) * vocab].iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
            assert_eq!(*g, row_logprobs(&row, 1.0, targets[i], 3, &mut s));
        }
    }

    #[test]
    fn token_text_and_offsets() {
        assert_eq!(token_text(b"hi"), "hi");
        assert_eq!(token_text(&[0xe2, 0x80]), "bytes:\\xe2\\x80");
        let mut o = Offsets::default();
        // "a" + the three bytes of "€" split 2 + 1 + "b"
        assert_eq!(o.push(b"a"), 0);
        assert_eq!(o.push(&[0xe2, 0x82]), 1);
        assert_eq!(o.push(&[0xac]), 1);
        assert_eq!(o.push(b"b"), 2);
        assert_eq!(Offsets::starting_at(5).push(b"x"), 5);
    }
}
