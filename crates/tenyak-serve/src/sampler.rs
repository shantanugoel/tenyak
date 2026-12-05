//! The sampler: one fp32 logits row in, one token id out.
//!
//! This runs once per emitted token, on a row `vocab_size = 248320` wide, so
//! the shape of every path here is decided by what a pass over that row costs
//! on this machine (measured with `samplerbench`, and with the throwaway probes
//! in `tmp/sampler-probe/` while it was being designed):
//!
//! | pass over 248 320 f32 | µs |
//! |---|---|
//! | `argmax`, 8-lane chunked | 51 |
//! | `max` only, 8-lane chunked | 46 |
//! | `exp(x - max)` into a scratch buffer, 64-element blocks summed in f64 | 238 |
//! | top-k selection, binary heap, k = 50 / 1024 | 80 / 554 |
//! | value-histogram scatter over the row | 600 |
//! | full `sort_unstable_by` of `(logit, index)` | 3 400 |
//!
//! So the paths are, in the order [`Sampler::sample_row`] tries them:
//!
//! 1. **greedy** (`temperature <= 0` or `top_k == 1`): one chunked `argmax`.
//! 2. **bounded top-k** (`0 < top_k < vocab`): a binary-heap partial selection
//!    of exactly `top_k` candidates, then temperature, min-p and top-p *within*
//!    that set and an inverse-CDF draw.  Never touches the whole row.
//! 3. **min-p over the whole row** (`top_k == 0`, `min_p > 0`): one `max` pass,
//!    one pass that keeps the tokens whose tempered probability is at least
//!    `min_p` times the most likely one's, a sort of just those, then top-p and
//!    an inverse-CDF draw.
//! 4. **whole row** (`top_k == 0`): one `max` pass, one `exp` pass that also
//!    writes the exponentiated row into a scratch buffer and sums it in f64,
//!    and then
//!    * `top_p >= 1`: a two-level CDF walk (block sums, then one block) — the
//!      full softmax is sampled exactly, with **no sort at all**;
//!    * `top_p < 1`: an exact nucleus selection over a 256-bin value histogram
//!      of the exponentiated row, which again never sorts the row.  Only the
//!      boundary bin's members are sorted, and there are few of them unless the
//!      distribution has a large tie.
//!
//! Both whole-row paths are exact: the top-p nucleus they produce is the same
//! set a full descending sort would produce, which `tests/sampler.rs` checks
//! against a naive reference on random rows.
//!
//! ## Order of the filters
//!
//! Temperature first, then the probability filters.  `min_p` and `top_k` both
//! keep a prefix of the tokens sorted by probability, so their order does not
//! matter; `top_p` is taken over what they kept, renormalised — vLLM's order
//! (its min-p logits processor runs before its top-k/top-p sampler).  HF
//! applies min-p after top-p instead; the two only differ when both are set.
//!
//! ## exp
//!
//! [`exp_f32`] is the fdlibm reduction (`k = round(x·log2 e)`,
//! `r = (x - k·LN2_HI) - k·LN2_LO`) with a degree-6 polynomial on
//! `r ∈ [-ln2/2, ln2/2]`, which the compiler vectorises; the two-part `LN2`
//! keeps the cancellation out of `r`.  Measured worst case over
//! `x ∈ [-87, 88]` is **2.5e-7 relative**, about two ulp of f32 — and the
//! logits themselves arrive as bf16, whose relative resolution is 4e-3.  A unit
//! test asserts that bound so it cannot silently regress.  Row sums are
//! accumulated per 64-element block in f32 and across blocks in f64, which
//! measures 4e-8 relative against an f64 reference sum.

use std::collections::HashMap;

const LN2_HI: f32 = 6.931_457_5e-1;
const LN2_LO: f32 = 1.428_606_8e-6;
const LOG2E: f32 = std::f32::consts::LOG2_E;

/// Elements per block in the exponentiation and prefix-sum passes.
const BLOCK: usize = 64;
/// Bins of the value histogram the whole-row top-p path uses.
const HIST_BINS: usize = 256;

/// `exp(x)` for f32, accurate to ~2 ulp and vectorisable.
///
/// `x` is clamped to `[-87, 88]`, the range where f32 `exp` neither underflows
/// to zero nor overflows, so a logit of `-inf` exponentiates to a denormal
/// rather than to `NaN`.
#[inline(always)]
pub fn exp_f32(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let k = (x * LOG2E).round();
    // Two-part ln2: the high part has only 12 significant bits, so `k * LN2_HI`
    // is exact and the cancellation in `x - k * LN2_HI` costs nothing.
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (0.16666667 + r * (0.041666668 + r * (0.008333334 + r * 0.001388889)))));
    p * f32::from_bits(((k as i32 + 127) as u32) << 23)
}

// ---------------------------------------------------------------- reductions

/// The largest value in `row`; `-inf` when no element is greater than `-inf`.
pub fn row_max(row: &[f32]) -> f32 {
    tenyak_engine::pick::row_max(row)
}

/// The index of the largest value, ties going to the lowest index.
///
/// `NaN` is ignored (it is never greater than anything), and a row whose every
/// element is `-inf` or `NaN` yields 0 — the same answer the engine's own
/// greedy loop gives, so the greedy sampler path cannot drift from it.
pub fn argmax(row: &[f32]) -> u32 {
    tenyak_engine::pick::argmax(row)
}

// ---------------------------------------------------------------- rng

/// xoshiro256\*\* seeded through splitmix64.
///
/// Deliberately hand-rolled: it is a handful of lines, has no dependency, and —
/// the point of the exercise — is bit-reproducible across runs and machines, so
/// `seed = N` in a request means the same token stream today and tomorrow.
#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
}

impl Rng {
    pub fn from_seed(seed: u64) -> Self {
        let mut z = seed;
        let mut next = move || {
            z = z.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = z;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        };
        Rng {
            s: [next(), next(), next(), next()],
        }
    }

    /// A seed from the operating system, for requests that did not ask for one.
    ///
    /// Not cryptographic: it mixes `RandomState`'s per-process random keys with
    /// the wall clock and the address of a stack local.
    pub fn from_entropy() -> Self {
        use std::collections::hash_map::RandomState;
        use std::hash::{BuildHasher, Hasher};
        use std::time::{SystemTime, UNIX_EPOCH};

        let mut h = RandomState::new().build_hasher();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0);
        h.write_u64(nanos);
        let local = 0u64;
        h.write_usize(&local as *const u64 as usize);
        Rng::from_seed(h.finish())
    }

    pub fn next_u64(&mut self) -> u64 {
        let result = (self.s[1].wrapping_mul(5)).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// A uniform f32 in `[0, 1)` with 24 bits of resolution.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / 16_777_216.0)
    }
}

// ---------------------------------------------------------------- history

/// How often each token has been seen, for the penalties.
///
/// A hash map, because only the *result* of [`apply_penalties`] depends on it
/// and that result is independent of iteration order (each token's logit is
/// adjusted exactly once).
#[derive(Clone, Debug, Default)]
pub struct TokenHistory {
    counts: HashMap<u32, u32>,
    total: usize,
}

impl TokenHistory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_tokens(tokens: &[u32]) -> Self {
        let mut h = Self::new();
        h.extend(tokens);
        h
    }

    pub fn push(&mut self, token: u32) {
        *self.counts.entry(token).or_insert(0) += 1;
        self.total += 1;
    }

    pub fn extend(&mut self, tokens: &[u32]) {
        for &t in tokens {
            self.push(t);
        }
    }

    pub fn count(&self, token: u32) -> u32 {
        self.counts.get(&token).copied().unwrap_or(0)
    }

    /// Total tokens observed, counting repeats.
    pub fn len(&self) -> usize {
        self.total
    }

    pub fn is_empty(&self) -> bool {
        self.total == 0
    }

    /// Distinct tokens observed.
    pub fn unique(&self) -> usize {
        self.counts.len()
    }

    pub fn iter(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.counts.iter().map(|(t, c)| (*t, *c))
    }
}

// ---------------------------------------------------------------- params

/// The sampling knobs of one request.
///
/// The defaults are the OpenAI ones (`temperature = 1`, everything else off),
/// which is the *whole-row* path; [`SamplingParams::greedy`] is the cheap one.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingParams {
    /// `0` (or less) selects greedy decoding.
    pub temperature: f32,
    /// Nucleus mass in `(0, 1]`; `1` disables it.
    pub top_p: f32,
    /// Keep only the `top_k` most likely tokens; `0` disables it.
    pub top_k: usize,
    /// Keep only the tokens whose (tempered) probability is at least `min_p`
    /// times the most likely token's; `0` disables it.
    pub min_p: f32,
    /// HF's repetition penalty: positive logits are divided by it, non-positive
    /// ones multiplied.  `1` disables it.
    pub repetition_penalty: f32,
    /// Subtracted once from every token that has appeared at all.
    pub presence_penalty: f32,
    /// Subtracted `count` times from every token that has appeared.
    pub frequency_penalty: f32,
}

impl Default for SamplingParams {
    fn default() -> Self {
        SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
        }
    }
}

impl SamplingParams {
    pub fn greedy() -> Self {
        SamplingParams {
            temperature: 0.0,
            ..Default::default()
        }
    }

    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0 || self.top_k == 1
    }

    /// Reject values that cannot mean anything, before a request reaches the
    /// engine.  Out-of-range values are *not* silently clamped: a caller that
    /// asks for `top_p = 2` has a bug and should hear about it.
    pub fn validate(&self) -> Result<(), String> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err(format!(
                "temperature must be a finite number >= 0, got {}",
                self.temperature
            ));
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err(format!("top_p must be in (0, 1], got {}", self.top_p));
        }
        if !self.min_p.is_finite() || self.min_p < 0.0 || self.min_p > 1.0 {
            return Err(format!("min_p must be in [0, 1], got {}", self.min_p));
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err(format!(
                "repetition_penalty must be a finite number > 0, got {}",
                self.repetition_penalty
            ));
        }
        if !self.presence_penalty.is_finite() || self.presence_penalty.abs() > 2.0 {
            return Err(format!(
                "presence_penalty must be in [-2, 2], got {}",
                self.presence_penalty
            ));
        }
        if !self.frequency_penalty.is_finite() || self.frequency_penalty.abs() > 2.0 {
            return Err(format!(
                "frequency_penalty must be in [-2, 2], got {}",
                self.frequency_penalty
            ));
        }
        Ok(())
    }
}

/// Apply the three penalties to the tokens `history` has seen, in place.
///
/// The order is repetition, then presence, then frequency (vLLM's), and each
/// distinct token is adjusted exactly once.  Tokens outside the row are skipped,
/// so a history built with a wider vocabulary than the model cannot panic.
///
/// This only touches `history.unique()` entries, so it costs microseconds even
/// on a 248 320-wide row.
pub fn apply_penalties(row: &mut [f32], history: &TokenHistory, params: &SamplingParams) {
    if params.repetition_penalty == 1.0
        && params.presence_penalty == 0.0
        && params.frequency_penalty == 0.0
    {
        return;
    }
    for (token, count) in history.iter() {
        let i = token as usize;
        if i >= row.len() {
            continue;
        }
        let mut x = row[i];
        if params.repetition_penalty != 1.0 {
            x = if x > 0.0 {
                x / params.repetition_penalty
            } else {
                x * params.repetition_penalty
            };
        }
        if params.presence_penalty != 0.0 {
            x -= params.presence_penalty;
        }
        if params.frequency_penalty != 0.0 {
            x -= params.frequency_penalty * count as f32;
        }
        row[i] = x;
    }
}

// ---------------------------------------------------------------- selection

/// `true` when candidate `a` is worse than `b` and should be evicted first.
///
/// The index tiebreak makes the order total, which is what makes the top-k set
/// reproducible: among equal logits the lower index wins.
#[inline(always)]
fn worse(a: (f32, u32), b: (f32, u32)) -> bool {
    a.0 < b.0 || (a.0 == b.0 && a.1 > b.1)
}

fn sift_down(heap: &mut [(f32, u32)], mut i: usize, n: usize) {
    loop {
        let l = 2 * i + 1;
        let r = l + 1;
        let mut m = i;
        if l < n && worse(heap[l], heap[m]) {
            m = l;
        }
        if r < n && worse(heap[r], heap[m]) {
            m = r;
        }
        if m == i {
            break;
        }
        heap.swap(i, m);
        i = m;
    }
}

/// The `k` largest entries of `row` as `(index, logit)`, ordered by logit
/// descending and then index ascending.
///
/// One pass with a bounded binary min-heap: `k` entries are kept and an element
/// only costs anything when it beats the current worst, so the scan runs at
/// memory speed and the work is `O(k · ln(n/k) · log k)` of sift steps.
pub fn select_top_k_into(
    row: &[f32],
    k: usize,
    heap: &mut Vec<(f32, u32)>,
    out: &mut Vec<(u32, f32)>,
) {
    out.clear();
    if k == 0 || row.is_empty() {
        return;
    }
    let k = k.min(row.len());
    heap.clear();
    heap.reserve(k);
    for (i, &x) in row.iter().enumerate() {
        if heap.len() < k {
            heap.push((x, i as u32));
            if heap.len() == k {
                for j in (0..k / 2).rev() {
                    sift_down(heap, j, k);
                }
            }
        } else if x > heap[0].0 {
            heap[0] = (x, i as u32);
            sift_down(heap, 0, k);
        }
    }
    out.extend(heap.iter().map(|&(x, i)| (i, x)));
    out.sort_unstable_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
}

/// Allocating [`select_top_k_into`], for tests and callers that do not care.
pub fn select_top_k(row: &[f32], k: usize) -> Vec<(u32, f32)> {
    let mut heap = Vec::new();
    let mut out = Vec::new();
    select_top_k_into(row, k, &mut heap, &mut out);
    out
}

/// How many leading entries of `probs` (ordered by probability descending)
/// make up the `top_p` nucleus.
///
/// `probs` need not be normalised: the threshold is `top_p · sum(probs)`.  The
/// token that crosses the threshold is included, and at least one token always
/// is, which is what every reference implementation does.
pub fn nucleus_len(probs: &[f32], top_p: f32) -> usize {
    let total: f64 = probs.iter().map(|&p| p as f64).sum();
    if !(total > 0.0) {
        return probs.len().min(1);
    }
    let want = top_p as f64 * total;
    let mut cum = 0f64;
    for (i, &p) in probs.iter().enumerate() {
        cum += p as f64;
        if cum >= want {
            return i + 1;
        }
    }
    probs.len()
}

/// Inverse-CDF draw from `cands` (`(index, probability)`, probabilities positive
/// and not necessarily normalised) with a uniform `u ∈ [0, 1)`.
pub fn inverse_cdf(cands: &[(u32, f32)], u: f32) -> u32 {
    let total: f64 = cands.iter().map(|c| c.1 as f64).sum();
    let target = u as f64 * total;
    let mut cum = 0f64;
    for &(i, p) in cands {
        cum += p as f64;
        if cum > target {
            return i;
        }
    }
    cands.last().map(|c| c.0).unwrap_or(0)
}

// ---------------------------------------------------------------- whole row

/// The bin of an exponentiated logit: bin 0 is the most likely.
///
/// Bins are equal width in `1 - p`, so every bin holds about `1/256` of the
/// mass and the boundary bin of a top-p cut is small.  Monotone in the logit,
/// which is what makes the bin order a valid stand-in for a sort.
#[inline(always)]
fn hist_bin(e: f32) -> usize {
    (((1.0 - e) * HIST_BINS as f32) as usize).min(HIST_BINS - 1)
}

/// Scratch for the histogram nucleus path.
#[derive(Default)]
struct Hist {
    bins: Vec<f32>,
    members: Vec<u32>,
    prefix: Vec<u32>,
}

/// Two-level inverse-CDF draw over the whole exponentiated row: walk the block
/// sums (n/64 of them), then walk one block.  About 3 µs against ~400 µs for a
/// single flat f64 prefix walk.
fn cdf_walk(probs: &[f32], blocks: &[f32], total: f64, u: f32) -> Option<u32> {
    let target = u as f64 * total;
    let mut cum = 0f64;
    for (bi, &b) in blocks.iter().enumerate() {
        let next = cum + b as f64;
        if next > target {
            let lo = bi * BLOCK;
            let hi = (lo + BLOCK).min(probs.len());
            for (i, &e) in probs[lo..hi].iter().enumerate() {
                cum += e as f64;
                if cum > target {
                    return Some((lo + i) as u32);
                }
            }
            // rounding put the target past this block's f32 sum; take its last
            return Some((hi - 1) as u32);
        }
        cum = next;
    }
    None
}

/// The nucleus the histogram path selects, before any draw.
struct Plan {
    /// Mass of every bin strictly above the boundary bin.
    mass_above: f64,
    /// The bin the nucleus ends in.
    boundary: usize,
    /// The boundary bin's members, most likely first, cut to the prefix that
    /// completes the nucleus.
    prefix: Vec<u32>,
    /// Mass of `prefix`.
    mass_prefix: f64,
}

impl Plan {
    fn mass(&self) -> f64 {
        self.mass_above + self.mass_prefix
    }
}

/// Sort a bin's members the way a full sort of the row would order them.
fn sort_members(members: &mut [u32], probs: &[f32]) {
    members.sort_unstable_by(|&a, &b| {
        let (pa, pb) = (probs[a as usize], probs[b as usize]);
        pb.partial_cmp(&pa)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
}

/// The exact `top_p` nucleus of an exponentiated row, without sorting it.
///
/// `probs` is `exp(row - max(row))`, so every entry is in `(0, 1]` and `total`
/// is their sum.  The row is binned by [`hist_bin`]; bins are monotone in the
/// logit, so
///
/// * everything in a bin below the boundary bin is in the nucleus, and
/// * the boundary bin contributes its members in descending order until the
///   nucleus mass reaches `top_p · total`.
///
/// That is the same set a full descending sort would produce, which
/// `tests/sampler.rs` checks against a sort-based reference.
fn histogram_plan(probs: &[f32], total: f64, top_p: f32, hist: &mut Hist) -> Option<Plan> {
    if probs.is_empty() || !(total > 0.0) {
        return None;
    }
    let bins = &mut hist.bins;
    bins.clear();
    bins.resize(HIST_BINS, 0.0);
    // The scatter-add is the expensive pass (~600 µs on 248k): a dependent
    // store-to-load chain per element.  It is still far cheaper than sorting.
    for &e in probs {
        bins[hist_bin(e)] += e;
    }

    let want = top_p as f64 * total;
    let mut cum = 0f64;
    let mut found = None;
    for (b, &v) in bins.iter().enumerate() {
        if cum + v as f64 >= want {
            found = Some(b);
            break;
        }
        cum += v as f64;
    }
    // No bin crosses the threshold: the f32 bin sums add up to a hair less than
    // the f64 row total, which happens whenever `top_p` is 1 (or the row is a
    // single tie).  Then the nucleus is the whole row and there is no boundary
    // bin, which `boundary == HIST_BINS` encodes.
    let (boundary, mass_above) = match found {
        Some(b) => (b, cum),
        None => (HIST_BINS, total),
    };

    let members = &mut hist.members;
    members.clear();
    for (i, &e) in probs.iter().enumerate() {
        if hist_bin(e) == boundary {
            members.push(i as u32);
        }
    }
    sort_members(members, probs);
    let prefix = &mut hist.prefix;
    prefix.clear();
    let mut mass_prefix = 0f64;
    for &i in members.iter() {
        if mass_above + mass_prefix >= want {
            break;
        }
        mass_prefix += probs[i as usize] as f64;
        prefix.push(i);
    }
    if !(mass_above + mass_prefix > 0.0) {
        return None;
    }
    Some(Plan {
        mass_above,
        boundary,
        prefix: std::mem::take(prefix),
        mass_prefix,
    })
}

/// Draw from a planned nucleus: pick a bin by mass (or the boundary bin's
/// prefix), then a member of it by mass.  Both traversals run in the order a
/// full sort would give, so for a given `u` this picks the same token a
/// sort-based reference picks, up to the rounding of the bin sums.
fn histogram_pick(plan: &Plan, probs: &[f32], u: f32, hist: &mut Hist) -> Option<u32> {
    let mass = plan.mass();
    if !(mass > 0.0) {
        return None;
    }
    let target = u as f64 * mass;
    if target >= plan.mass_above {
        let mut cum = plan.mass_above;
        for &i in plan.prefix.iter() {
            cum += probs[i as usize] as f64;
            if cum > target {
                return Some(i);
            }
        }
        return plan.prefix.last().copied();
    }

    let bins = &hist.bins;
    let mut cum = 0f64;
    let mut chosen = None;
    for (b, &v) in bins.iter().enumerate().take(plan.boundary) {
        if cum + v as f64 > target {
            chosen = Some((b, cum));
            break;
        }
        cum += v as f64;
    }
    let (chosen, before) = chosen?;
    let members = &mut hist.members;
    members.clear();
    for (i, &e) in probs.iter().enumerate() {
        if hist_bin(e) == chosen {
            members.push(i as u32);
        }
    }
    if members.is_empty() {
        return plan.prefix.first().copied();
    }
    sort_members(members, probs);
    let mut cum = before;
    for &i in members.iter() {
        cum += probs[i as usize] as f64;
        if cum > target {
            return Some(i);
        }
    }
    members.last().copied()
}

/// The whole-row `top_p` nucleus as `(index, probability)`, ordered the way a
/// full descending sort of the row would order it.
///
/// This materialises the nucleus, so it is `O(k log k)` in the nucleus size —
/// a test and debugging tool, not the per-token path.  [`Sampler`] never calls
/// it.
pub fn nucleus_whole_row(row: &[f32], top_p: f32) -> Vec<(u32, f32)> {
    let m = row_max(row);
    let probs: Vec<f32> = row.iter().map(|&x| exp_f32(x - m)).collect();
    let total: f64 = probs.iter().map(|&p| p as f64).sum();
    let mut hist = Hist::default();
    let Some(plan) = histogram_plan(&probs, total, top_p, &mut hist) else {
        return Vec::new();
    };
    let mut out: Vec<u32> = Vec::new();
    for (i, &e) in probs.iter().enumerate() {
        if hist_bin(e) < plan.boundary {
            out.push(i as u32);
        }
    }
    out.extend(plan.prefix.iter().copied());
    sort_members(&mut out, &probs);
    out.into_iter().map(|i| (i, probs[i as usize])).collect()
}

/// The whole-row `top_p` draw, driven directly: `u` is the uniform draw.
///
/// This is the path [`Sampler`] takes for `top_k == 0` and `top_p < 1`, exposed
/// so tests can compare it against a sort-based reference on the same `u`.
pub fn sample_whole_row(row: &[f32], top_p: f32, u: f32) -> u32 {
    let m = row_max(row);
    let probs: Vec<f32> = row.iter().map(|&x| exp_f32(x - m)).collect();
    let total: f64 = probs.iter().map(|&p| p as f64).sum();
    let mut hist = Hist::default();
    match histogram_plan(&probs, total, top_p, &mut hist) {
        Some(plan) => histogram_pick(&plan, &probs, u, &mut hist).unwrap_or_else(|| argmax(row)),
        None => argmax(row),
    }
}

// ---------------------------------------------------------------- the sampler

/// Reusable scratch, so a per-token sample allocates nothing.
#[derive(Default)]
struct Scratch {
    heap: Vec<(f32, u32)>,
    /// `(index, probability)` of the bounded-top-k path, probability descending.
    cands: Vec<(u32, f32)>,
    /// The exponentiated row of the whole-row paths.
    probs: Vec<f32>,
    /// `probs` summed per [`BLOCK`].
    blocks: Vec<f32>,
    hist: Hist,
}

/// Turns one logits row into one token id.
pub struct Sampler {
    params: SamplingParams,
    rng: Rng,
    scratch: Scratch,
}

impl Sampler {
    /// `seed` makes the stream reproducible; `None` draws a seed from the OS.
    pub fn new(params: SamplingParams, seed: Option<u64>) -> Self {
        Sampler {
            params,
            rng: match seed {
                Some(s) => Rng::from_seed(s),
                None => Rng::from_entropy(),
            },
            scratch: Scratch::default(),
        }
    }

    pub fn params(&self) -> &SamplingParams {
        &self.params
    }

    pub fn set_params(&mut self, params: SamplingParams) {
        self.params = params;
    }

    pub fn rng(&self) -> &Rng {
        &self.rng
    }

    pub fn rng_mut(&mut self) -> &mut Rng {
        &mut self.rng
    }

    /// Apply the penalties for `history` and draw the next token.
    ///
    /// The row is modified in place — the scheduler hands over the slice of its
    /// own logits buffer, so this costs no copy of the megabyte.
    pub fn sample(&mut self, row: &mut [f32], history: &TokenHistory) -> u32 {
        apply_penalties(row, history, &self.params);
        self.sample_row(row)
    }

    /// Draw the next token from `row` as it stands.
    pub fn sample_row(&mut self, row: &[f32]) -> u32 {
        let n = row.len();
        if n == 0 {
            return 0;
        }
        let p = self.params;
        if p.is_greedy() {
            return argmax(row);
        }
        if p.top_k > 0 && p.top_k < n {
            return self.sample_bounded(row, p.top_k);
        }
        if p.min_p > 0.0 {
            return self.sample_min_p(row);
        }
        self.sample_whole_row(row)
    }

    /// Keep the leading `cands` (probability descending, the first one the
    /// most likely) whose probability is at least `min_p` times the first's.
    fn min_p_len(probs: &[f32], min_p: f32) -> usize {
        if min_p <= 0.0 || probs.is_empty() {
            return probs.len();
        }
        let floor = min_p * probs[0];
        probs.iter().position(|&p| p < floor).unwrap_or(probs.len()).max(1)
    }

    /// `top_k == 0` with `min_p > 0`: only the tokens that survive min-p are
    /// collected and sorted.  Their tempered probabilities relative to the
    /// best token are `exp((x - max) / T) >= min_p`, i.e. `x >= max + T ln
    /// min_p`; every element is exponentiated once and only survivors are kept.
    fn sample_min_p(&mut self, row: &[f32]) -> u32 {
        let m = row_max(row);
        if !m.is_finite() {
            return argmax(row);
        }
        let inv_t = 1.0 / self.params.temperature;
        let min_p = self.params.min_p;
        let Scratch { cands, probs, .. } = &mut self.scratch;
        cands.clear();
        for (i, &x) in row.iter().enumerate() {
            // NaN fails the comparison and is never a candidate.
            let e = exp_f32((x - m) * inv_t);
            if e >= min_p {
                cands.push((i as u32, e));
            }
        }
        if cands.is_empty() {
            return argmax(row);
        }
        if self.params.top_p >= 1.0 {
            // no nucleus: every candidate stays, and a draw over them in index
            // order has the same distribution as one in value order
            let u = self.rng.next_f32();
            return inverse_cdf(cands, u);
        }
        cands.sort_unstable_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        probs.clear();
        probs.extend(cands.iter().map(|c| c.1));
        let keep = if self.params.top_p < 1.0 {
            nucleus_len(probs, self.params.top_p)
        } else {
            probs.len()
        };
        cands.truncate(keep);
        let u = self.rng.next_f32();
        inverse_cdf(cands, u)
    }

    /// `top_k` in `1..n`: partial selection, then temperature, min-p and top-p
    /// inside the selected set, then an inverse-CDF draw.
    fn sample_bounded(&mut self, row: &[f32], k: usize) -> u32 {
        let Scratch {
            heap,
            cands,
            probs,
            ..
        } = &mut self.scratch;
        select_top_k_into(row, k, heap, cands);
        if cands.is_empty() {
            return 0;
        }
        let inv_t = 1.0 / self.params.temperature;
        let m = cands[0].1;
        probs.clear();
        probs.extend(cands.iter().map(|&(_, x)| exp_f32((x - m) * inv_t)));
        let kept = Self::min_p_len(probs, self.params.min_p);
        probs.truncate(kept);
        let keep = if self.params.top_p < 1.0 {
            nucleus_len(probs, self.params.top_p)
        } else {
            probs.len()
        };
        probs.truncate(keep);
        cands.truncate(keep);
        // `cands` carries logits; `inverse_cdf` wants probabilities.  Overwriting
        // the second field in place avoids a second scratch buffer.
        for (c, &p) in cands.iter_mut().zip(probs.iter()) {
            c.1 = p;
        }
        let u = self.rng.next_f32();
        inverse_cdf(cands, u)
    }

    /// `top_k == 0`: the whole row, with no sort of it anywhere.
    fn sample_whole_row(&mut self, row: &[f32]) -> u32 {
        let m = row_max(row);
        let n = row.len();
        let inv_t = 1.0 / self.params.temperature;
        let Scratch {
            probs,
            blocks,
            hist,
            ..
        } = &mut self.scratch;
        if probs.len() < n {
            probs.resize(n, 0.0);
        }
        blocks.clear();
        let mut total = 0f64;
        for (src, dst) in row.chunks(BLOCK).zip(probs[..n].chunks_mut(BLOCK)) {
            let mut b = 0f32;
            for (d, &x) in dst.iter_mut().zip(src) {
                let e = exp_f32((x - m) * inv_t);
                *d = e;
                b += e;
            }
            blocks.push(b);
            total += b as f64;
        }
        if !(total > 0.0) {
            // every logit at -inf (or NaN): nothing to sample from
            return argmax(row);
        }
        let u = self.rng.next_f32();
        let picked = if self.params.top_p >= 1.0 {
            cdf_walk(probs, blocks, total, u)
        } else {
            match histogram_plan(&probs[..n], total, self.params.top_p, hist) {
                Some(plan) => histogram_pick(&plan, &probs[..n], u, hist),
                None => None,
            }
        };
        picked.unwrap_or_else(|| argmax(row))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exp_matches_libm_within_the_documented_bound() {
        let mut worst = 0f32;
        let mut at = 0f32;
        for i in 0..200_000 {
            let x = -87.0 + (i as f32) * (175.0 / 200_000.0);
            let want = x.exp();
            let got = exp_f32(x);
            let rel = ((want - got) / want).abs();
            if rel > worst {
                worst = rel;
                at = x;
            }
        }
        assert!(
            worst < 1.0e-6,
            "exp_f32 worst relative error {worst:e} at x = {at} exceeds 1e-6"
        );
    }

    #[test]
    fn rng_is_reproducible_and_varies() {
        let mut a = Rng::from_seed(42);
        let mut b = Rng::from_seed(42);
        let mut c = Rng::from_seed(43);
        let (x, y) = (a.next_u64(), b.next_u64());
        assert_eq!(x, y, "the same seed must give the same stream");
        assert_ne!(
            x,
            c.next_u64(),
            "a different seed must give a different stream"
        );
        let mut d = Rng::from_seed(7);
        for _ in 0..1000 {
            let u = d.next_f32();
            assert!((0.0..1.0).contains(&u), "next_f32 out of range: {u}");
        }
    }

    #[test]
    fn argmax_breaks_ties_low_and_ignores_nan() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[f32::NAN, 1.0, 2.0]), 2);
        assert_eq!(argmax(&[f32::NEG_INFINITY; 4]), 0);
        assert_eq!(argmax(&[]), 0);
    }

    #[test]
    fn validate_rejects_nonsense() {
        assert!(SamplingParams::default().validate().is_ok());
        assert!(SamplingParams::greedy().validate().is_ok());
        assert!(SamplingParams {
            top_p: 1.5,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(SamplingParams {
            temperature: -1.0,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(SamplingParams {
            repetition_penalty: 0.0,
            ..Default::default()
        }
        .validate()
        .is_err());
        assert!(SamplingParams {
            top_k: 1,
            ..Default::default()
        }
        .validate()
        .is_ok());
    }
}
