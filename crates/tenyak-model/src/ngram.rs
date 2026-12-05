//! n-gram hashing constants, mirrored from `Qwen4MoeTextNGramEmbedding`.
//!
//! The checkpoint ships `layer_multipliers`, `ngram_heads_vocab_sizes` and
//! `ngram_heads_offsets` as buffers, so at runtime we can just read them. This
//! module exists so we can *verify* those buffers against the reference
//! construction instead of trusting them.

/// splitmix64, as in the reference `_splitmix64`.
pub fn splitmix64(mut v: u64) -> u64 {
    v = v.wrapping_add(0x9E37_79B9_7F4A_7C15);
    v = (v ^ (v >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    v ^ (v >> 31)
}

const PRIME_1: u64 = 10007;
const SPLITMIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;

/// Per-position odd multipliers used to mix token ids into an n-gram hash.
pub fn layer_multipliers(
    unigram_vocab_size: u64,
    ngram_size: usize,
    ple_layer_index: u64,
    seed: u64,
) -> Vec<u64> {
    let max_long = (1u64 << 63) - 1;
    let multiplier_max = max_long / unigram_vocab_size.max(1);
    let half_bound = (multiplier_max / 2).max(1);
    let base_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index));
    (0..ngram_size)
        .map(|index| {
            let value = base_seed.wrapping_add(SPLITMIX_GAMMA.wrapping_mul(index as u64 + 1));
            2 * (splitmix64(value) % half_bound) + 1
        })
        .collect()
}

pub fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v.is_multiple_of(2) {
        return v == 2;
    }
    let mut d = 3u64;
    while d * d <= v {
        if v.is_multiple_of(d) {
            return false;
        }
        d += 2;
    }
    true
}

/// The `count`-th prime strictly greater than `start`.
pub fn nth_prime_after(start: u64, count: usize) -> u64 {
    let mut p = start;
    for _ in 0..count {
        p += 1;
        while !is_prime(p) {
            p += 1;
        }
    }
    p
}

/// Per-head modulus (a distinct prime) and row offset into the combined table.
pub fn head_vocab_sizes_and_offsets(
    ngram_vocab_size_base: u64,
    ngram_heads: usize,
    ple_layer_index: usize,
) -> (Vec<u64>, Vec<u64>) {
    let mut sizes = Vec::with_capacity(ngram_heads);
    let mut offsets = Vec::with_capacity(ngram_heads);
    let mut total = 0u64;
    for head_idx in 0..ngram_heads {
        let global = ple_layer_index * ngram_heads + head_idx;
        let size = nth_prime_after(ngram_vocab_size_base - 1, global + 1);
        sizes.push(size);
        offsets.push(total);
        total += size;
    }
    (sizes, offsets)
}

/// Row index in the combined table for one head, given the mixed hash.
pub fn row_for_head(mixed: u64, head_size: u64, head_offset: u64) -> u64 {
    mixed % head_size + head_offset
}
