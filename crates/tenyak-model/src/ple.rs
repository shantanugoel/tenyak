//! n-gram row selection for the PLE table, mirroring
//! `Qwen4MoeTextNGramEmbedding.forward`.
//!
//! For every token we produce `ngram_heads` row ids: `heads_per_ngram` heads
//! for each n-gram order `n = 2..=ngram_size`. Each head hashes the token and
//! its `n-1` predecessors with per-position odd multipliers, XORs the products
//! and reduces modulo that head's prime, then adds the head's offset into the
//! concatenated table.
//!
//! Two details are easy to get wrong and are covered by tests:
//!   * an EOS token **resets** the window, but a token's own EOS does not cut
//!     its own context (`previous_eos` is the running max of EOS positions
//!     *before* the current one);
//!   * positions with fewer predecessors than the shift are filled with the EOS
//!     id, not with the first token of the sequence.

use crate::config::TextConfig;
use crate::ngram;
use crate::store::ModelStore;

#[derive(Debug, Clone)]
pub struct NgramHasher {
    pub ngram_size: usize,
    pub context_len: usize,
    pub heads_per_ngram: usize,
    pub ngram_heads: usize,
    pub eos: u64,
    /// One odd multiplier per position in the n-gram.
    pub multipliers: Vec<u64>,
    pub head_sizes: Vec<u64>,
    pub head_offsets: Vec<u64>,
}

impl NgramHasher {
    /// Build from the checkpoint's own buffers (`layer_multipliers`,
    /// `ngram_heads_vocab_sizes`, `ngram_heads_offsets`), verifying them
    /// against the reference construction.
    pub fn from_store(
        store: &ModelStore,
        cfg: &TextConfig,
        layer: usize,
        ple_layer_index: usize,
    ) -> Result<Self, String> {
        let prefix = format!("model.language_model.layers.{layer}.ple.ple_embedding.");
        let mult_id = store.require(&format!("{prefix}layer_multipliers"))?.id;
        let sizes_id = store.require(&format!("{prefix}ngram_heads_vocab_sizes"))?.id;
        let offs_id = store.require(&format!("{prefix}ngram_heads_offsets"))?.id;

        let read_i64 = |id: usize| -> Vec<u64> {
            store
                .host_bytes(id)
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c) as u64)
                .collect()
        };
        let multipliers = read_i64(mult_id);
        let head_sizes = read_i64(sizes_id);
        let head_offsets = read_i64(offs_id);

        let want_mult = ngram::layer_multipliers(
            cfg.vocab_size as u64,
            cfg.ngram_size,
            ple_layer_index as u64,
            cfg.seed,
        );
        let (want_sizes, want_offs) = ngram::head_vocab_sizes_and_offsets(
            cfg.ngram_vocab_size_base as u64,
            cfg.ngram_heads(),
            ple_layer_index,
        );
        if multipliers != want_mult {
            return Err(format!(
                "layer {layer}: layer_multipliers mismatch (checkpoint {multipliers:?} vs reference {want_mult:?})"
            ));
        }
        if head_sizes != want_sizes || head_offsets != want_offs {
            return Err(format!("layer {layer}: ngram head sizes/offsets mismatch"));
        }

        Ok(Self {
            ngram_size: cfg.ngram_size,
            context_len: cfg.ngram_size - 1,
            heads_per_ngram: cfg.heads_per_ngram,
            ngram_heads: cfg.ngram_heads(),
            eos: cfg.eos_token_id().unwrap_or(0),
            multipliers,
            head_sizes,
            head_offsets,
        })
    }

    /// Row ids for `ids`, given the `context_len` token ids that precede them.
    ///
    /// `ctx` must be exactly `context_len` long (the engine keeps the last
    /// `context_len` ids per sequence, initialised to EOS). Appends
    /// `ids.len() * ngram_heads` values to `out`, in token-major order.
    pub fn rows(&self, ctx: &[u64], ids: &[u64], out: &mut Vec<u32>) {
        assert_eq!(ctx.len(), self.context_len, "context length mismatch");
        assert_eq!(self.multipliers.len(), self.ngram_size);

        // Full history, then the shifted views exactly as upstream builds them.
        let mut hist = Vec::with_capacity(ctx.len() + ids.len());
        hist.extend_from_slice(ctx);
        hist.extend_from_slice(ids);
        let n = hist.len();

        // previous_eos[p] = the last EOS position strictly before p, or -1.
        let mut prev_eos = vec![-1i64; n];
        let mut last = -1i64;
        for p in 0..n {
            prev_eos[p] = last;
            if hist[p] == self.eos {
                last = p as i64;
            }
        }

        let shifted = |shift: usize| -> Vec<u64> {
            (0..n)
                .map(|p| {
                    let segment_start = prev_eos[p] + 1;
                    let pos_in_segment = p as i64 - segment_start;
                    let src = p as i64 - shift as i64;
                    let valid = pos_in_segment >= shift as i64 && src >= 0;
                    if valid {
                        hist[src as usize]
                    } else {
                        self.eos
                    }
                })
                .collect()
        };
        let shifted: Vec<Vec<u64>> = (0..self.ngram_size).map(shifted).collect();

        let first = ctx.len();
        for p in first..n {
            for ngram in 2..=self.ngram_size {
                let start = (ngram - 2) * self.heads_per_ngram;
                let mut mixed = shifted[0][p].wrapping_mul(self.multipliers[0]);
                for pos in 1..ngram {
                    mixed ^= shifted[pos][p].wrapping_mul(self.multipliers[pos]);
                }
                for h in start..start + self.heads_per_ngram {
                    out.push((mixed % self.head_sizes[h] + self.head_offsets[h]) as u32);
                }
            }
        }
    }

    /// The context to carry into the next call: the last `context_len` ids,
    /// left-padded with EOS when the sequence is shorter than that (upstream
    /// pads with EOS rather than zeros).
    pub fn next_context(&self, ctx: &[u64], ids: &[u64]) -> Vec<u64> {
        let mut hist = Vec::with_capacity(ctx.len() + ids.len());
        hist.extend_from_slice(ctx);
        hist.extend_from_slice(ids);
        let take = self.context_len.min(hist.len());
        let mut out = vec![self.eos; self.context_len - take];
        out.extend_from_slice(&hist[hist.len() - take..]);
        out
    }
}
