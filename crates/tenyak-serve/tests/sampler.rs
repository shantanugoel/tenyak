//! Sampler checks.
//!
//! Every check is a function of a *sampler factory* and returns a verdict, so
//! the same check can be run against a deliberately broken sampler and required
//! to fail.  That is the negative control: a check that passes on a sampler
//! which ignores top-p, samples uniformly, or skips the penalties is not a
//! check.  `docs/DEVELOPING.md` explains why two controls tried elsewhere in this
//! repo were invalid; the ones here are chosen so that they genuinely differ
//! from the thing under test.
//!
//! Run with:  cargo test -p tenyak-serve --release

use tenyak_serve::sampler::{
    apply_penalties, argmax, exp_f32, inverse_cdf, nucleus_len, nucleus_whole_row,
    sample_whole_row, select_top_k, Rng, Sampler, SamplingParams, TokenHistory,
};

// ---------------------------------------------------------------- helpers

#[derive(Debug, PartialEq)]
enum Verdict {
    Pass,
    Fail(String),
}

impl Verdict {
    fn is_fail(&self) -> bool {
        matches!(self, Verdict::Fail(_))
    }
}

fn chi_square(observed: &[u64], expected: &[f64]) -> f64 {
    // Categories with no expected mass contribute nothing; the caller checks
    // separately that they were never drawn.  Skipping them matters: `0.0 / 0.0`
    // is NaN, and `NaN > bound` is false, so leaving them in would make the
    // whole test vacuous.  (That is exactly how the top-k negative control
    // first slipped through.)
    observed
        .iter()
        .zip(expected)
        .filter(|(_, &e)| e > 0.0)
        .map(|(&o, &e)| {
            let d = o as f64 - e;
            d * d / e
        })
        .sum()
}

/// A row whose softmax probabilities are `p`, up to f32 rounding.
fn row_from_probs(p: &[f64]) -> Vec<f32> {
    p.iter().map(|&x| x.ln() as f32).collect()
}

/// The naive reference the sampler must agree with: sort the whole row by
/// (logit desc, index asc), exponentiate, cut the nucleus.
fn reference_nucleus(row: &[f32], top_p: f32) -> Vec<(u32, f32)> {
    // The same `exp_f32` the sampler uses, so this reference isolates the
    // *selection* algorithm; `exp_f32` has its own accuracy test in the crate.
    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut cands: Vec<(u32, f32)> = row
        .iter()
        .enumerate()
        .map(|(i, &x)| (i as u32, exp_f32(x - m)))
        .collect();
    cands.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then(a.0.cmp(&b.0)));
    let probs: Vec<f32> = cands.iter().map(|c| c.1).collect();
    let keep = if top_p < 1.0 {
        nucleus_len(&probs, top_p)
    } else {
        probs.len()
    };
    cands.truncate(keep);
    cands
}

fn reference_nucleus_draw(row: &[f32], top_p: f32, u: f32) -> u32 {
    inverse_cdf(&reference_nucleus(row, top_p), u)
}

// ---------------------------------------------------------------- samplers

/// The interface every check is written against.
trait SamplerLike {
    fn sample(&mut self, row: &mut [f32], history: &TokenHistory) -> u32;
}

/// The real thing, with its RNG state carried across draws.
struct Good(Sampler);
impl SamplerLike for Good {
    fn sample(&mut self, row: &mut [f32], history: &TokenHistory) -> u32 {
        self.0.sample(row, history)
    }
}

/// Negative control: ignores `top_p`.
struct NoTopP(Sampler);
impl SamplerLike for NoTopP {
    fn sample(&mut self, row: &mut [f32], history: &TokenHistory) -> u32 {
        self.0.set_params(SamplingParams {
            top_p: 1.0,
            ..*self.0.params()
        });
        self.0.sample(row, history)
    }
}

/// Negative control: ignores the penalties.
struct NoPenalties(Sampler);
impl SamplerLike for NoPenalties {
    fn sample(&mut self, row: &mut [f32], _history: &TokenHistory) -> u32 {
        self.0.set_params(SamplingParams {
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            ..*self.0.params()
        });
        self.0.sample_row(row)
    }
}

/// Negative control: draws uniformly from the vocabulary.
struct Uniform(Rng);
impl SamplerLike for Uniform {
    fn sample(&mut self, row: &mut [f32], _history: &TokenHistory) -> u32 {
        (self.0.next_u64() % row.len() as u64) as u32
    }
}

/// Negative control: keeps the top-k candidates but always takes the worst.
struct WorstOfTopK(SamplingParams);
impl SamplerLike for WorstOfTopK {
    fn sample(&mut self, row: &mut [f32], _history: &TokenHistory) -> u32 {
        select_top_k(row, self.0.top_k.max(1))
            .last()
            .map(|c| c.0)
            .unwrap_or(0)
    }
}

/// Negative control: always answers index 0, whatever the row says.
struct FirstToken;
impl SamplerLike for FirstToken {
    fn sample(&mut self, _row: &mut [f32], _history: &TokenHistory) -> u32 {
        0
    }
}

/// Negative control: ignores `temperature` (samples at T = 1).
struct NoTemperature(Sampler);
impl SamplerLike for NoTemperature {
    fn sample(&mut self, row: &mut [f32], history: &TokenHistory) -> u32 {
        self.0.set_params(SamplingParams {
            temperature: 1.0,
            ..*self.0.params()
        });
        self.0.sample(row, history)
    }
}

/// Negative control: ignores `min_p`.
struct NoMinP(Sampler);
impl SamplerLike for NoMinP {
    fn sample(&mut self, row: &mut [f32], history: &TokenHistory) -> u32 {
        self.0.set_params(SamplingParams {
            min_p: 0.0,
            ..*self.0.params()
        });
        self.0.sample(row, history)
    }
}

type Factory<'a> = &'a dyn Fn(SamplingParams, Option<u64>) -> Box<dyn SamplerLike>;

// ---------------------------------------------------------------- the checks

/// Greedy must be exactly argmax, ties to the lowest index.
fn check_greedy_is_argmax(make: Factory) -> Verdict {
    let rows: Vec<Vec<f32>> = vec![
        vec![1.0, 5.0, 3.0, 2.0, 4.0],
        vec![0.0, 3.0, 3.0, 1.0],
        vec![-1.0, -2.0, -0.5],
        (0..1000).map(|i| ((i * 37 % 1000) as f32) * 0.01).collect(),
    ];
    let mut s = make(SamplingParams::greedy(), Some(1));
    for row in &rows {
        let mut r = row.clone();
        let got = s.sample(&mut r, &TokenHistory::new());
        let want = argmax(row);
        if got != want {
            return Verdict::Fail(format!("row {row:?}: sampled {got}, argmax is {want}"));
        }
    }
    Verdict::Pass
}

/// `top_k = 2` on `[1,5,3,2,4]` may only ever emit tokens 1 and 4, at the
/// frequencies `e^5 / (e^5 + e^4)` and `e^4 / (e^5 + e^4)`.
fn check_top_k_distribution(make: Factory) -> Verdict {
    let row = vec![1.0f32, 5.0, 3.0, 2.0, 4.0];
    let mut s = make(
        SamplingParams {
            temperature: 1.0,
            top_k: 2,
            ..Default::default()
        },
        Some(7),
    );
    let mut counts = [0u64; 5];
    let n = 40_000u64;
    for _ in 0..n {
        let mut r = row.clone();
        let tok = s.sample(&mut r, &TokenHistory::new()) as usize;
        if tok >= 5 {
            return Verdict::Fail(format!("sampled out-of-range token {tok}"));
        }
        counts[tok] += 1;
    }
    if counts[0] + counts[2] + counts[3] != 0 {
        return Verdict::Fail(format!("top_k=2 emitted tokens outside the top 2: {counts:?}"));
    }
    let z = 1.0f64.exp();
    let want = [0.0, n as f64 * z / (z + 1.0), 0.0, 0.0, n as f64 / (z + 1.0)];
    // 1 degree of freedom; 25 is p ~ 6e-7, so a correct sampler never reaches it
    let chi2 = chi_square(&counts, &want);
    if chi2 > 25.0 {
        return Verdict::Fail(format!("chi-square {chi2:.2} > 25 for {counts:?}"));
    }
    Verdict::Pass
}

/// Hand-computable top-p nuclei.  Each case is `(probabilities, top_p, the
/// tokens that must survive, their renormalised probabilities)`.
///
/// The second case has a *positive* top logit on purpose: a sampler that fed
/// logits where probabilities belong would invert the CDF and, on a row whose
/// logits are all negative, can still land on the right frequencies by
/// accident.  With a positive logit it cannot.
fn top_p_cases() -> Vec<(Vec<f64>, f32, Vec<usize>, Vec<f64>)> {
    vec![
        // [0.5, 0.25, 0.125, 0.125], top_p 0.75: 0.5 < 0.75, 0.75 >= 0.75, stop
        (vec![0.5, 0.25, 0.125, 0.125], 0.75, vec![0, 1], vec![2.0 / 3.0, 1.0 / 3.0]),
        // [0.7, 0.2, 0.1], top_p 0.85: 0.7 < 0.85, 0.9 >= 0.85, stop
        (vec![0.7, 0.2, 0.1], 0.85, vec![0, 1], vec![0.7 / 0.9, 0.2 / 0.9]),
        // top_p 0.5 on the same row keeps only the first token
        (vec![0.7, 0.2, 0.1], 0.5, vec![0], vec![1.0]),
    ]
}

fn check_top_p_nucleus(make: Factory) -> Verdict {
    let n = 40_000u64;
    for (probs, top_p, keep, split) in top_p_cases() {
        let row = row_from_probs(&probs);
        let mut s = make(
            SamplingParams {
                temperature: 1.0,
                top_p,
                ..Default::default()
            },
            Some(11),
        );
        let mut counts = vec![0u64; probs.len()];
        for _ in 0..n {
            let mut r = row.clone();
            let tok = s.sample(&mut r, &TokenHistory::new()) as usize;
            if tok >= probs.len() {
                return Verdict::Fail(format!("sampled out-of-range token {tok}"));
            }
            counts[tok] += 1;
        }
        for (tok, &c) in counts.iter().enumerate() {
            if !keep.contains(&tok) && c != 0 {
                return Verdict::Fail(format!(
                    "top_p {top_p} on {probs:?} drew token {tok} {c} times, outside the nucleus {keep:?}"
                ));
            }
        }
        let want: Vec<f64> = keep.iter().map(|&t| split[keep.iter().position(|k| *k == t).unwrap()] * n as f64).collect();
        let got: Vec<u64> = keep.iter().map(|&t| counts[t]).collect();
        // (keep.len() - 1) degrees of freedom; 25 is p < 1e-5 for one and two
        let chi2 = chi_square(&got, &want);
        if chi2 > 25.0 {
            return Verdict::Fail(format!(
                "top_p {top_p} on {probs:?}: chi-square {chi2:.2} > 25 for {got:?} against {want:?}"
            ));
        }
    }
    Verdict::Pass
}

/// The three penalties must move exactly the intended logits, in the intended
/// direction, and must change what a greedy decode picks.
fn check_penalties(make: Factory) -> Verdict {
    // token 0 seen once, token 1 three times, token 2 once, token 3 never.
    let history = TokenHistory::with_tokens(&[0, 1, 1, 1, 2]);
    let base = [1.0f32, -2.0, 3.0, 1.0];
    let params = SamplingParams {
        temperature: 1.0,
        top_p: 1.0,
        top_k: 0,
        min_p: 0.0,
        repetition_penalty: 2.0,
        presence_penalty: 0.5,
        frequency_penalty: 0.25,
    };
    // order: repetition, then presence, then frequency (written out as the
    // formula, hence `1.0 / 2.0 - 0.5`)
    #[allow(clippy::eq_op)]
    let want = [
        1.0 / 2.0 - 0.5 - 0.25,        // positive: divided, then both subtracted
        -2.0 * 2.0 - 0.5 - 0.25 * 3.0, // negative: multiplied, then both subtracted
        3.0 / 2.0 - 0.5 - 0.25,
        1.0,                            // unseen: untouched
    ];
    let mut row = base.to_vec();
    apply_penalties(&mut row, &history, &params);
    for i in 0..4 {
        if (row[i] - want[i]).abs() > 1e-6 {
            return Verdict::Fail(format!("logit {i}: got {}, want {}", row[i], want[i]));
        }
    }
    // Direction, independent of the exact arithmetic.
    for i in 0..3 {
        if !(row[i] < base[i]) {
            return Verdict::Fail(format!("logit {i} did not decrease: {row:?}"));
        }
    }
    if row[3] != base[3] {
        return Verdict::Fail(format!("an unseen token moved: {} -> {}", base[3], row[3]));
    }
    // And the sampler must consult the history: unpenalised the greedy pick is
    // token 2 (3.0); penalised it is token 3 (1.0 against 0.75).
    let mut s = make(
        SamplingParams {
            temperature: 0.0,
            ..params
        },
        Some(3),
    );
    let mut r = base.to_vec();
    let got = s.sample(&mut r, &history);
    if got != 3 {
        return Verdict::Fail(format!(
            "greedy with penalties picked {got}, want 3 (penalised token 2)"
        ));
    }
    Verdict::Pass
}

/// `temperature = 1, top_p = 1, top_k = 0` must sample the softmax.
fn check_full_softmax_chi_square(make: Factory) -> Verdict {
    let n_cat = 16usize;
    let row: Vec<f32> = (0..n_cat).map(|i| 3.0 - 0.35 * i as f32).collect();
    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f64> = row.iter().map(|&x| (x as f64 - m as f64).exp()).collect();
    let total: f64 = exps.iter().sum();
    let probs: Vec<f64> = exps.iter().map(|e| e / total).collect();

    let mut s = make(SamplingParams::default(), Some(99));
    let n = 400_000u64;
    let mut counts = vec![0u64; n_cat];
    for _ in 0..n {
        let mut r = row.clone();
        let tok = s.sample(&mut r, &TokenHistory::new()) as usize;
        if tok >= n_cat {
            return Verdict::Fail(format!("sampled out-of-range token {tok}"));
        }
        counts[tok] += 1;
    }
    let expected: Vec<f64> = probs.iter().map(|p| p * n as f64).collect();
    let chi2 = chi_square(&counts, &expected);
    // 15 degrees of freedom: the mean is 15 and p = 1e-4 is 42.3.  A correct
    // sampler lands near 15; a uniform one lands in the thousands.
    if chi2 > 45.0 {
        return Verdict::Fail(format!("chi-square {chi2:.1} > 45 (counts {counts:?})"));
    }
    if chi2 < 2.0 {
        return Verdict::Fail(format!(
            "chi-square {chi2:.1} is implausibly small: the test is degenerate"
        ));
    }
    Verdict::Pass
}

/// The distribution a request's parameters define, computed independently in
/// f64: tempered softmax, then min-p and top-k (both keep a prefix of the
/// tokens sorted by probability), then top-p over what is left, renormalised.
fn reference_distribution(row: &[f32], p: &SamplingParams) -> Vec<f64> {
    let t = p.temperature as f64;
    let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let mut order: Vec<usize> = (0..row.len()).collect();
    order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap().then(a.cmp(&b)));
    let e: Vec<f64> = row.iter().map(|&x| ((x as f64 - m) / t).exp()).collect();
    let mut keep: Vec<usize> = order
        .iter()
        .copied()
        .filter(|&i| p.min_p <= 0.0 || e[i] >= p.min_p as f64)
        .collect();
    if p.top_k > 0 {
        keep.truncate(p.top_k);
    }
    if p.top_p < 1.0 {
        let total: f64 = keep.iter().map(|&i| e[i]).sum();
        let mut cum = 0.0;
        let mut n = keep.len();
        for (j, &i) in keep.iter().enumerate() {
            cum += e[i];
            if cum >= p.top_p as f64 * total {
                n = j + 1;
                break;
            }
        }
        keep.truncate(n);
    }
    let total: f64 = keep.iter().map(|&i| e[i]).sum();
    let mut out = vec![0.0; row.len()];
    for &i in &keep {
        out[i] = e[i] / total;
    }
    out
}

/// Temperature, min-p, top-k and top-p together, on every sampler path: the
/// whole-row CDF walk (`top_k = 0, top_p = 1`), the histogram nucleus
/// (`top_k = 0, top_p < 1`), the min-p gather (`top_k = 0, min_p > 0`) and the
/// bounded top-k path.  Each draws from the reference distribution and never
/// from a token the reference gives no mass.
fn check_filters_on_every_path(make: Factory) -> Verdict {
    let n_cat = 24usize;
    let row: Vec<f32> = (0..n_cat).map(|i| 2.0 - 0.23 * i as f32 + 0.05 * ((i * 7) % 5) as f32).collect();
    let cases = [
        SamplingParams { temperature: 0.5, ..Default::default() },
        SamplingParams { temperature: 1.7, ..Default::default() },
        SamplingParams { temperature: 0.6, top_p: 0.83, ..Default::default() },
        SamplingParams { temperature: 0.7, min_p: 0.15, ..Default::default() },
        SamplingParams { temperature: 1.3, min_p: 0.3, top_p: 0.9, ..Default::default() },
        SamplingParams { temperature: 0.8, top_k: 12, min_p: 0.2, top_p: 0.93, ..Default::default() },
        SamplingParams { temperature: 0.4, top_k: 16, ..Default::default() },
    ];
    for (ci, params) in cases.iter().enumerate() {
        let want = reference_distribution(&row, params);
        let support = want.iter().filter(|&&p| p > 0.0).count();
        let mut s = make(*params, Some(7 + ci as u64));
        let n = 200_000u64;
        let mut counts = vec![0u64; n_cat];
        for _ in 0..n {
            let mut r = row.clone();
            let tok = s.sample(&mut r, &TokenHistory::new()) as usize;
            if tok >= n_cat {
                return Verdict::Fail(format!("case {ci}: out-of-range token {tok}"));
            }
            counts[tok] += 1;
        }
        if let Some(i) = (0..n_cat).find(|&i| want[i] == 0.0 && counts[i] > 0) {
            return Verdict::Fail(format!(
                "case {ci} {params:?}: drew token {i} {} times, which the filters exclude",
                counts[i]
            ));
        }
        let expected: Vec<f64> = want.iter().map(|p| p * n as f64).collect();
        let chi2 = chi_square(&counts, &expected);
        // support - 1 degrees of freedom; p = 1e-4 sits below 3 * df + 20 for
        // every df here.  A wrong temperature lands in the thousands.
        let bound = 3.0 * (support as f64 - 1.0) + 20.0;
        if chi2 > bound {
            return Verdict::Fail(format!(
                "case {ci} {params:?}: chi-square {chi2:.1} > {bound:.0} over {support} tokens"
            ));
        }
    }
    Verdict::Pass
}

/// The histogram nucleus must be *the same ordered list* a full descending
/// sort of the row produces.
fn check_nucleus_matches_sort_reference() -> Verdict {
    for row in &test_rows() {
        for &top_p in &[0.05f32, 0.3, 0.5, 0.75, 0.9, 0.99, 0.999, 1.0] {
            let got = nucleus_whole_row(row, top_p);
            let want = reference_nucleus(row, top_p);
            let got_ids: Vec<u32> = got.iter().map(|c| c.0).collect();
            let want_ids: Vec<u32> = want.iter().map(|c| c.0).collect();
            if got_ids != want_ids {
                return Verdict::Fail(format!(
                    "row of {} top_p {top_p}:\n  histogram {got_ids:?}\n  reference {want_ids:?}",
                    row.len()
                ));
            }
        }
    }
    Verdict::Pass
}

/// The whole-row draw must agree with the sort-based reference for every `u`
/// that is not within a hair of a cumulative boundary, and must never leave
/// the nucleus for any `u` at all.
fn check_whole_row_draw_matches_reference() -> Verdict {
    let mut skipped = 0usize;
    let mut compared = 0usize;
    for row in &test_rows() {
        for &top_p in &[0.05f32, 0.3, 0.5, 0.75, 0.9, 0.99, 0.999] {
            let nucleus = reference_nucleus(row, top_p);
            let total: f64 = nucleus.iter().map(|c| c.1 as f64).sum();
            let mut cum = 0f64;
            let mut bounds: Vec<f64> = Vec::new();
            for c in &nucleus {
                cum += c.1 as f64;
                bounds.push(cum / total);
            }
            let in_nucleus: std::collections::HashSet<u32> =
                nucleus.iter().map(|c| c.0).collect();
            for step in 0..256 {
                let u = (step as f32 + 0.5) / 256.0;
                let got = sample_whole_row(row, top_p, u);
                if !in_nucleus.contains(&got) {
                    return Verdict::Fail(format!(
                        "row of {} top_p {top_p} u {u}: token {got} is outside the nucleus",
                        row.len()
                    ));
                }
                // A `u` within 1e-3 of a cumulative boundary is a knife edge for
                // the bin-sum rounding; comparing there proves nothing.
                if bounds.iter().any(|b| (b - u as f64).abs() < 1e-3) {
                    skipped += 1;
                    continue;
                }
                compared += 1;
                let want = reference_nucleus_draw(row, top_p, u);
                if got != want {
                    return Verdict::Fail(format!(
                        "row of {} top_p {top_p} u {u}: got {got}, reference {want}",
                        row.len()
                    ));
                }
            }
        }
    }
    if compared < 4 * skipped {
        return Verdict::Fail(format!(
            "the knife-edge filter removed too much: {compared} compared, {skipped} skipped"
        ));
    }
    Verdict::Pass
}

/// The hierarchical draw must reproduce the nucleus distribution, not just its
/// support: sweep `u` densely and compare against the reference probabilities.
fn check_whole_row_draw_distribution() -> Verdict {
    let row = row_from_probs(&[0.4, 0.25, 0.15, 0.1, 0.06, 0.04]);
    let nucleus = reference_nucleus(&row, 0.9);
    let total: f64 = nucleus.iter().map(|c| c.1 as f64).sum();
    let mut counts = vec![0u64; row.len()];
    let n = 200_000u32;
    for i in 0..n {
        let u = (i as f32 + 0.5) / n as f32;
        let tok = sample_whole_row(&row, 0.9, u) as usize;
        counts[tok] += 1;
    }
    let mut expected = vec![0f64; row.len()];
    for c in &nucleus {
        expected[c.0 as usize] = c.1 as f64 / total * n as f64;
    }
    // A dense sweep of `u` is not random, but it is an exact quadrature of the
    // inverse CDF, so the counts must match to a part in 1e4.
    for (tok, (&o, &e)) in counts.iter().zip(&expected).enumerate() {
        if e == 0.0 {
            if o != 0 {
                return Verdict::Fail(format!("token {tok} outside the nucleus was drawn {o} times"));
            }
            continue;
        }
        let rel = (o as f64 - e).abs() / e;
        if rel > 1e-3 {
            return Verdict::Fail(format!(
                "token {tok}: {o} draws, expected {e:.1} (relative {rel:e})"
            ));
        }
    }
    Verdict::Pass
}

fn test_rows() -> Vec<Vec<f32>> {
    let mut rows: Vec<Vec<f32>> = Vec::new();
    let mut s = 0x1234_5678_9ABC_DEF0u64;
    let mut next = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / 16_777_216.0 - 0.5
    };
    rows.push((0..512).map(|_| next() * 4.0).collect()); // flat
    rows.push((0..512).map(|i| 10.0 - (i as f32) * 0.4).collect()); // peaked
    rows.push((0..512).map(|i| if i < 300 { 1.0 } else { 0.0 }).collect()); // a large tie
    rows.push((0..64).map(|i| if i % 2 == 0 { 2.0 } else { -1.0 }).collect()); // two levels
    rows.push(vec![0.0, 0.0, 0.0]); // all equal
    rows.push(vec![5.0, 4.0]); // two tokens
    rows
}

/// Two samplers with the same seed must produce the same stream; two with
/// different seeds must not.
fn check_seed_determinism() -> Verdict {
    let row: Vec<f32> = (0..4096)
        .map(|i| ((i * 2_654_435_761usize) % 1000) as f32 * 0.01 - 5.0)
        .collect();
    let params = SamplingParams::default();
    let run = |seed: u64| -> Vec<u32> {
        let mut s = Sampler::new(params, Some(seed));
        let mut r = row.clone();
        (0..64)
            .map(|_| {
                let t = s.sample_row(&r);
                r[t as usize] -= 0.5; // walk the row so the draws are not all equal
                t
            })
            .collect()
    };
    let a = run(12345);
    let b = run(12345);
    if a != b {
        return Verdict::Fail(format!("same seed, different streams:\n {a:?}\n {b:?}"));
    }
    if a == run(12346) {
        return Verdict::Fail("different seeds produced the same stream".into());
    }
    Verdict::Pass
}

/// The golden stream: a fixed seed on a fixed row must give these tokens, on
/// every run and on every machine.  If this fails, either the RNG or the
/// arithmetic changed — which is exactly what "reproducible" has to mean.
fn check_golden_stream() -> Verdict {
    let row: Vec<f32> = (0..64)
        .map(|i| ((i * 7 + 3) % 64) as f32 * 0.125 - 4.0)
        .collect();
    let params = SamplingParams {
        temperature: 0.8,
        top_p: 0.95,
        top_k: 40,
        ..Default::default()
    };
    let mut s = Sampler::new(params, Some(2024));
    let got: Vec<u32> = (0..16).map(|_| s.sample_row(&row)).collect();
    if got != GOLDEN {
        return Verdict::Fail(format!("got {got:?}, want {GOLDEN:?}"));
    }
    Verdict::Pass
}

/// Recorded from a first run of `check_golden_stream`.
const GOLDEN: [u32; 16] = [
    36, 44, 36, 45, 44, 45, 54, 45, 8, 36, 35, 25, 7, 54, 44, 45,
];

// ---------------------------------------------------------------- tests

#[test]
fn greedy_equals_argmax() {
    let good: Factory = &|p, s| Box::new(Good(Sampler::new(p, s)));
    assert_eq!(check_greedy_is_argmax(good), Verdict::Pass);
    let broken: Factory = &|_, _| Box::new(FirstToken);
    let v = check_greedy_is_argmax(broken);
    assert!(v.is_fail(), "negative control passed: {v:?}");
}

#[test]
fn top_k_is_exact_and_its_negative_control_fails() {
    let good: Factory = &|p, s| Box::new(Good(Sampler::new(p, s)));
    assert_eq!(check_top_k_distribution(good), Verdict::Pass);
    let broken: Factory = &|p, _| Box::new(WorstOfTopK(p));
    let v = check_top_k_distribution(broken);
    assert!(v.is_fail(), "negative control passed: {v:?}");
}

#[test]
fn top_p_nucleus_is_exact_and_its_negative_control_fails() {
    let good: Factory = &|p, s| Box::new(Good(Sampler::new(p, s)));
    assert_eq!(check_top_p_nucleus(good), Verdict::Pass);
    let broken: Factory = &|p, s| Box::new(NoTopP(Sampler::new(p, s)));
    let v = check_top_p_nucleus(broken);
    assert!(v.is_fail(), "negative control passed: {v:?}");
}

#[test]
fn penalties_move_the_intended_logits_and_the_negative_control_fails() {
    let good: Factory = &|p, s| Box::new(Good(Sampler::new(p, s)));
    assert_eq!(check_penalties(good), Verdict::Pass);
    let broken: Factory = &|p, s| Box::new(NoPenalties(Sampler::new(p, s)));
    let v = check_penalties(broken);
    assert!(v.is_fail(), "negative control passed: {v:?}");
}

#[test]
fn full_softmax_chi_square_and_its_negative_control_fails() {
    let good: Factory = &|p, s| Box::new(Good(Sampler::new(p, s)));
    assert_eq!(check_full_softmax_chi_square(good), Verdict::Pass);
    let broken: Factory = &|_, _| Box::new(Uniform(Rng::from_seed(0xBEEF)));
    let v = check_full_softmax_chi_square(broken);
    assert!(v.is_fail(), "negative control passed: {v:?}");
}

#[test]
fn every_filter_on_every_path_and_the_negative_controls_fail() {
    let good: Factory = &|p, s| Box::new(Good(Sampler::new(p, s)));
    assert_eq!(check_filters_on_every_path(good), Verdict::Pass);
    let no_t: Factory = &|p, s| Box::new(NoTemperature(Sampler::new(p, s)));
    let v = check_filters_on_every_path(no_t);
    assert!(v.is_fail(), "ignoring temperature passed: {v:?}");
    let no_min_p: Factory = &|p, s| Box::new(NoMinP(Sampler::new(p, s)));
    let v = check_filters_on_every_path(no_min_p);
    assert!(v.is_fail(), "ignoring min_p passed: {v:?}");
}

#[test]
fn whole_row_temperature_is_applied() {
    // The regression: with top_k = 0 the whole-row path sampled at T = 1 no
    // matter what temperature the request asked for.
    let row: Vec<f32> = (0..8).map(|i| -(i as f32)).collect();
    let mut cold = Sampler::new(SamplingParams { temperature: 0.1, ..Default::default() }, Some(3));
    let hits = (0..2000).filter(|_| cold.sample_row(&row) == 0).count();
    // P(token 0) at T = 0.1 is 1 - 4.5e-5; at T = 1 it would be 0.63.
    assert!(hits >= 1995, "T = 0.1 drew the best token only {hits} of 2000 times");
}

#[test]
fn histogram_nucleus_is_the_sorted_nucleus() {
    assert_eq!(check_nucleus_matches_sort_reference(), Verdict::Pass);
}

#[test]
fn histogram_nucleus_negative_control_fails() {
    // The same check run against a nucleus that ignores top_p must fail: if it
    // did not, `check_nucleus_matches_sort_reference` would prove nothing.
    let row: Vec<f32> = (0..64).map(|i| 10.0 - (i as f32) * 0.4).collect();
    let broken = nucleus_whole_row(&row, 1.0);
    let want = reference_nucleus(&row, 0.3);
    assert_ne!(
        broken.iter().map(|c| c.0).collect::<Vec<_>>(),
        want.iter().map(|c| c.0).collect::<Vec<_>>(),
        "a full nucleus and a 0.3 nucleus must differ"
    );
}

#[test]
fn whole_row_draw_matches_the_reference() {
    assert_eq!(check_whole_row_draw_matches_reference(), Verdict::Pass);
}

#[test]
fn whole_row_draw_reproduces_the_nucleus_distribution() {
    assert_eq!(check_whole_row_draw_distribution(), Verdict::Pass);
}

#[test]
fn same_seed_same_stream() {
    assert_eq!(check_seed_determinism(), Verdict::Pass);
}

#[test]
fn golden_stream_is_stable() {
    if let Verdict::Fail(msg) = check_golden_stream() {
        panic!("golden stream drifted: {msg}");
    }
}

#[test]
fn top_k_selection_is_ordered_and_breaks_ties_low() {
    let row = [1.0f32, 5.0, 3.0, 2.0, 4.0];
    assert_eq!(select_top_k(&row, 2), vec![(1, 5.0), (4, 4.0)]);
    assert_eq!(select_top_k(&row, 5).len(), 5);
    assert_eq!(select_top_k(&row, 99).len(), 5);
    let tied = [3.0f32, 3.0, 3.0, 1.0];
    assert_eq!(select_top_k(&tied, 2), vec![(0, 3.0), (1, 3.0)]);
    assert_eq!(select_top_k(&[], 4), Vec::<(u32, f32)>::new());
}

#[test]
fn nucleus_length_includes_the_crossing_token() {
    let probs = [0.5f32, 0.25, 0.125, 0.125];
    assert_eq!(nucleus_len(&probs, 0.75), 2);
    assert_eq!(nucleus_len(&probs, 0.5), 1);
    assert_eq!(nucleus_len(&probs, 0.6), 2);
    assert_eq!(nucleus_len(&probs, 1.0), 4);
    assert_eq!(nucleus_len(&probs, 0.0001), 1);
}

#[test]
fn inverse_cdf_is_the_hand_computable_split() {
    // probabilities [2/3, 1/3]: u < 2/3 must give token 7
    let cands = [(7u32, 2.0f32), (9, 1.0)];
    assert_eq!(inverse_cdf(&cands, 0.0), 7);
    assert_eq!(inverse_cdf(&cands, 0.66), 7);
    assert_eq!(inverse_cdf(&cands, 0.67), 9);
    assert_eq!(inverse_cdf(&cands, 0.999999), 9);
}
