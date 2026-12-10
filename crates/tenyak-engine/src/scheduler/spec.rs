use super::{Live, Scheduler, StepReport};

/// A draft over the first `DRAFT_PREFIX` token ids reads a quarter of the
/// 1 GB `lm_head` (1.3-1.8 ms of a ~48 ms speculative step).  English and code
/// almost never use the ids past it (~2% of tokens); Chinese uses them for
/// ~80%.  A sequence drafts over the prefix while its share of such tokens is
/// below `DRAFT_PREFIX_MAX_SHARE` — a draft can only lose acceptance, never
/// change what is committed.
const DRAFT_PREFIX: usize = 65536;
const DRAFT_PREFIX_MAX_SHARE: f32 = 0.05;
/// The same threshold when several sequences draft together.  Their drafts
/// share one lm_head GEMM, so one sequence over the full vocabulary makes
/// every draft read the whole 1 GB head (4.6 ms instead of 1.2 ms for a
/// 4-sequence DFlash draft); that only pays when a sizeable share of its
/// tokens lie past the prefix.
const DRAFT_PREFIX_MAX_SHARE_MULTI: f32 = 0.25;
/// The Qwen4 tokenizer's special tokens (`<|im_start|>`, `<|im_end|>`, ...)
/// start here.  They sit past `DRAFT_PREFIX` but say nothing about the text's
/// script (a chat prompt is ~10-15% template tokens), so they are not counted.
const SPECIAL_FIRST: u32 = 248044;
/// Weight of one token in the running share (an EMA over ~64 tokens).
const HI_SHARE_ALPHA: f32 = 1.0 / 64.0;

fn tenyak_engine_draft_env() -> Option<usize> {
    crate::mtp::draft_vocab_env()
}

impl Live {
    pub(super) fn note_tokens(&mut self, toks: &[u32]) {
        for &t in toks {
            if t >= SPECIAL_FIRST {
                continue;
            }
            let hi = if (t as usize) >= DRAFT_PREFIX { 1.0 } else { 0.0 };
            self.hi_share += HI_SHARE_ALPHA * (hi - self.hi_share);
        }
    }

    /// The draft vocabulary for this sequence (see `DRAFT_PREFIX`), drafting
    /// alone or (`multi`) together with other sequences.
    pub(super) fn draft_cols(&self, vocab: usize, multi: bool) -> usize {
        let max_share = if multi { DRAFT_PREFIX_MAX_SHARE_MULTI } else { DRAFT_PREFIX_MAX_SHARE };
        match tenyak_engine_draft_env() {
            Some(n) => n.min(vocab),
            None if self.hi_share < max_share => DRAFT_PREFIX.min(vocab),
            None => vocab,
        }
    }
}

/// Most rows a multi-sequence speculative verify uses (`TENYAK_SPEC_ROWS`
/// lowers it).  Up to 16 rows every kernel computes each row exactly as it
/// would alone (the HC small path, the skinny GEMMs, the fused MoE and the
/// DeltaNet replay are all row-invariant there; `rowinv` checks it), so a
/// verify of several sequences commits exactly what plain decoding of each
/// would.  The engine must keep this many logits rows.
pub const SPEC_MAX_ROWS: usize = 16;

/// Longest draft a speculative step may use; the engine must keep
/// `SPEC_MAX_K + 1` logits rows for it.
pub const SPEC_MAX_K: usize = 7;

/// The default draft length: `TENYAK_SPEC_K` (0 turns speculative decoding
/// off), else 2 — tuned for the Dec 7 (`1207`) Qwen4-35B-A3B MTP head, where
/// `k = 2` beats `k = 1` on both prose (+2% BF16, +11% FP8) and code (+12%
/// BF16, +24% FP8) while multi-sequence steps still use `spec_mtp_multi_k(n)`.
pub fn default_spec_k() -> usize {
    std::env::var("TENYAK_SPEC_K")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2)
        .min(SPEC_MAX_K)
}

pub(super) fn spec_multi_rows() -> usize {
    static R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        std::env::var("TENYAK_SPEC_ROWS").ok().and_then(|v| v.parse().ok()).unwrap_or(SPEC_MAX_ROWS).min(SPEC_MAX_ROWS)
    })
}

/// `TENYAK_SPEC_MULTI=0` keeps speculation to the one-stream case.
pub(super) fn spec_multi_on() -> bool {
    static R: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *R.get_or_init(|| std::env::var("TENYAK_SPEC_MULTI").as_deref() != Ok("0") && crate::spec::spec_replay())
}

/// The decode cost model the multi-sequence planner uses, in ms:
/// `A + B * E[distinct experts per layer]` for a `t`-row step, with each row
/// routing to 8 of 256 experts (`TENYAK_SPEC_COST=A,B`, default 22.9,1.08 —
/// measured on GB10: a step reads the dense weights once and then each
/// distinct expert once).
fn step_cost(t: usize) -> f64 {
    static AB: std::sync::OnceLock<(f64, f64)> = std::sync::OnceLock::new();
    let (a, b) = *AB.get_or_init(|| {
        std::env::var("TENYAK_SPEC_COST")
            .ok()
            .and_then(|v| {
                let mut p = v.split(',').map(|x| x.trim().parse::<f64>());
                Some((p.next()?.ok()?, p.next()?.ok()?))
            })
            .unwrap_or((22.9, 1.08))
    });
    a + b * 256.0 * (1.0 - (31.0f64 / 32.0).powi(t as i32))
}

/// `TENYAK_SPEC_CALIB` (default 1): scales a draft's predicted acceptance
/// before the planner weighs it.
fn spec_calib() -> f64 {
    static C: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *C.get_or_init(|| std::env::var("TENYAK_SPEC_CALIB").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0))
}

/// Decide how many draft rows each of `n` sequences verifies.
///
/// `chains[i]` holds sequence `i`'s drafts' cumulative acceptance
/// probabilities (non-increasing: draft `j` is only committed if drafts
/// `0..j` are).  Every sequence verifies at least its own next token.  The
/// planner adds draft rows best-first while one more row raises the
/// expected tokens per millisecond under [`step_cost`], up to `cap` rows in
/// all.  Returns the draft count per sequence.
fn plan_rows(chains: &[Vec<f64>], cap: usize) -> Vec<usize> {
    let n = chains.len();
    let mut ks = vec![0usize; n];
    let mut rows = n;
    let mut expect = n as f64;
    while rows < cap {
        let best = (0..n)
            .filter(|&i| ks[i] < chains[i].len())
            .max_by(|&a, &b| chains[a][ks[a]].total_cmp(&chains[b][ks[b]]));
        let Some(i) = best else { break };
        let p = chains[i][ks[i]];
        if (expect + p) / step_cost(rows + 1) <= expect / step_cost(rows) {
            break;
        }
        expect += p;
        ks[i] += 1;
        rows += 1;
    }
    ks
}

/// `TENYAK_SPEC_TRACE=1`: log every multi-sequence speculative step.
fn spec_trace() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("TENYAK_SPEC_TRACE").as_deref() == Ok("1"))
}

/// Speculative-decoding totals over every request (see
/// [`Scheduler::spec_counts`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpecCounts {
    /// Draft proposals: one per sequence per speculative step that verified
    /// at least one draft token.
    pub drafts: u64,
    /// Draft tokens verified.
    pub draft_tokens: u64,
    /// Draft tokens accepted.
    pub accepted: u64,
}

impl Scheduler {
    /// Speculative decoding with the checkpoint's MTP head: while exactly one
    /// sequence is live, decoding and nothing is queued, a step drafts `k`
    /// tokens with the head and verifies them in one `k + 1`-row forward.
    /// While several are live and all decoding (and nothing can be admitted),
    /// a step drafts for all of them and verifies them in one forward, each
    /// with the draft rows [`plan_rows`] gives it (`multi_spec_step`).
    /// The committed tokens are the ones the request's sampler picks row by
    /// row (see [`Engine::speculative_step_with`]), so the output is what
    /// plain decoding would produce.  `k = 0` turns it off; it is also off
    /// when the checkpoint has no head or the engine keeps too few logits
    /// rows.
    ///
    /// With the DFlash2 drafter enabled ([`Engine::enable_dflash`]) the step
    /// drafts with it instead, up to its block length (any `k > 0` turns it
    /// on), and the MTP head is not kept in sync at all.
    pub fn set_speculative(&mut self, k: usize) {
        let caps = self.engine.drafter_caps();
        if caps.max_k == 0 || k == 0 {
            self.spec_k = 0;
            return;
        }
        if !caps.needs_post_sync {
            self.spec_k = caps.max_k;
        } else {
            let ok = self.engine.ws.logits_rows > k;
            self.spec_k = if ok { k.min(caps.max_k) } else { 0 };
        }
    }

    /// Whether the active drafter requires per-step post-forward sync (e.g. MTP).
    pub(super) fn needs_head_sync(&self) -> bool {
        self.engine.drafter_caps().needs_post_sync
    }

    pub fn speculative(&self) -> usize {
        self.spec_k
    }

    /// `(speculative steps, drafts accepted)` so far.
    pub fn spec_stats(&self) -> (u64, u64) {
        (self.spec_steps, self.spec_accepted)
    }

    /// Draft rows verified by multi-sequence steps so far.
    pub fn spec_rows(&self) -> u64 {
        self.spec_rows
    }

    /// Draft proposals, draft tokens and accepted tokens so far, summed over
    /// requests (what [`RequestHooks::on_spec`] reports per request).
    pub fn spec_counts(&self) -> SpecCounts {
        self.spec_counts
    }

    /// Whether `live[i]` may take a speculative step now: it is decoding, its
    /// head (or the drafter) is in step, and it has room for a draft and the
    /// token after it.
    pub(super) fn can_spec(&self, i: usize) -> bool {
        let seq = &self.live[i];
        let left = seq.max_new_tokens.saturating_sub(seq.generated.len());
        let room = self.engine.state.max_len - self.engine.state.seq_len[seq.slot];
        let ready = seq.head_synced || !self.needs_head_sync();
        !seq.finished && !seq.is_prefilling() && ready && left >= 2 && room > self.spec_k + 1
    }

    /// One speculative step for `live[0]` (see [`Scheduler::set_speculative`]).
    pub(super) fn spec_step(&mut self, i: usize, report: &mut StepReport) -> Result<(), String> {
        let eos = self.engine.eos() as u32;
        let left = {
            let seq = &self.live[i];
            seq.max_new_tokens - seq.generated.len()
        };
        let k = self.spec_k.min(left - 1);
        let vocab = self.engine.cfg.vocab_size;
        let cols = self.live[i].draft_cols(vocab, false);
        let seq = &mut self.live[i];
        let token = *seq.generated.last().expect("decoder has a token");
        let slot = seq.slot;
        let mut emitted: Vec<u32> = Vec::with_capacity(k + 1);
        let pick = |_: usize, row: &mut [f32]| {
            let (tok, done) = seq.commit(row, eos);
            emitted.push(tok);
            (tok, done)
        };
        let step = self.engine.drafter_step_with(slot, token, k, cols, pick)?;
        self.spec_steps += 1;
        self.spec_accepted += step.accepted as u64;
        let drafted = step.verified_rows - 1;
        if drafted > 0 {
            self.spec_counts.drafts += 1;
            self.spec_counts.draft_tokens += drafted as u64;
            self.spec_counts.accepted += step.accepted as u64;
            if let Some(h) = self.live[i].hooks.as_mut() {
                h.on_spec(drafted, step.accepted);
            }
        }
        report.decoding += 1;
        report.rows += step.verified_rows;
        if self.live[i].via_cache {
            // fed: the step's token and the accepted drafts (the settled state)
            let seq = &mut self.live[i];
            let l0 = seq.fed.len();
            seq.fed.push(token);
            seq.fed.extend_from_slice(&emitted[..emitted.len().saturating_sub(1)]);
            if self.prefix.as_ref().is_some_and(|p| p.recording()) {
                // a verify computes each row as a one-row call would
                seq.calls.extend(l0 + 1..=seq.fed.len());
            }
        }
        let id = self.live[i].id;
        for t in emitted {
            report.emitted.push((id, t));
        }
        Ok(())
    }

    /// One speculative step over the sequences `idx` (all decoding): draft
    /// for each, let [`plan_rows`] decide how many draft rows each verifies,
    /// and verify them all in one batched forward
    /// ([`Engine::spec_verify_multi`]).
    pub(super) fn multi_spec_step(&mut self, idx: &[usize], report: &mut StepReport) -> Result<(), String> {
        let eos = self.engine.eos() as u32;
        let vocab = self.engine.cfg.vocab_size;
        let needs_sync = self.needs_head_sync();
        let n = idx.len();
        let cap = spec_multi_rows().min(self.engine.ws.logits_rows).max(n);
        // the longest draft each sequence may verify
        let kcap = self.engine.drafter.multi_k_cap(n, self.spec_k);
        let kmax: Vec<usize> = idx
            .iter()
            .map(|&i| {
                let seq = &self.live[i];
                let left = seq.max_new_tokens.saturating_sub(seq.generated.len());
                let room = self.engine.state.max_len - self.engine.state.seq_len[seq.slot];
                let ready = !needs_sync || seq.head_synced;
                if !ready || left < 2 || room < 3 {
                    0
                } else {
                    kcap.min(left - 1).min(room - 2)
                }
            })
            .collect();

        // ---- draft ---------------------------------------------------------
        let calib = spec_calib();
        let seq_slots: Vec<usize> = idx.iter().map(|&i| self.live[i].slot).collect();
        let seq_anchors: Vec<u32> = idx
            .iter()
            .map(|&i| *self.live[i].generated.last().expect("decoder has a token"))
            .collect();
        let cols = (0..n)
            .filter(|&j| kmax[j] > 0)
            .map(|j| self.live[idx[j]].draft_cols(vocab, true))
            .max()
            .unwrap_or(vocab);
        let (mut drafts, chains) =
            self.engine.drafter_draft_multi(&seq_slots, &seq_anchors, &kmax, kcap, cap, cols, calib)?;

        // ---- plan and verify -----------------------------------------------
        let ks = plan_rows(&chains, cap);
        let seqs: Vec<crate::spec::SpecSeq> = idx
            .iter()
            .enumerate()
            .map(|(j, &i)| {
                let seq = &self.live[i];
                let mut d = std::mem::take(&mut drafts[j]);
                d.truncate(ks[j]);
                crate::spec::SpecSeq {
                    slot: seq.slot,
                    token: *seq.generated.last().expect("decoder has a token"),
                    drafts: d,
                    sync_head: seq.head_synced && needs_sync,
                }
            })
            .collect();
        let live = &mut self.live;
        let mut emitted: Vec<Vec<u32>> = vec![Vec::new(); n];
        let steps = self.engine.spec_verify_multi(&seqs, |j, row| {
            let (tok, done) = live[idx[j]].commit(row, eos);
            emitted[j].push(tok);
            (tok, done)
        })?;
        let drafted: usize = seqs.iter().map(|q| q.drafts.len()).sum();
        let accepted: usize = steps.iter().map(|s| s.accepted).sum();
        if spec_trace() {
            let ks: Vec<usize> = seqs.iter().map(|q| q.drafts.len()).collect();
            let acc: Vec<usize> = steps.iter().map(|s| s.accepted).collect();
            let p: Vec<String> = chains.iter().map(|c| c.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join("/")).collect();
            eprintln!("[spec] rows {} drafts {ks:?} accepted {acc:?} p {p:?}", n + drafted);
        }
        self.spec_steps += 1;
        self.spec_accepted += accepted as u64;
        self.spec_rows += drafted as u64;
        report.decoding += n;
        report.rows += n + drafted;
        for (j, toks) in emitted.into_iter().enumerate() {
            let i = idx[j];
            let seq = &mut self.live[i];
            let drafted = seqs[j].drafts.len();
            if drafted > 0 {
                self.spec_counts.drafts += 1;
                self.spec_counts.draft_tokens += drafted as u64;
                self.spec_counts.accepted += steps[j].accepted as u64;
                if let Some(h) = seq.hooks.as_mut() {
                    h.on_spec(drafted, steps[j].accepted);
                }
            }
            if seq.via_cache {
                let l0 = seq.fed.len();
                seq.fed.push(seqs[j].token);
                seq.fed.extend_from_slice(&toks[..toks.len().saturating_sub(1)]);
                if self.prefix.as_ref().is_some_and(|p| p.recording()) {
                    seq.calls.extend(l0 + 1..=seq.fed.len());
                }
            }
            let id = seq.id;
            report.emitted.extend(toks.into_iter().map(|t| (id, t)));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_planner_spends_rows_best_first_within_the_cap() {
        // no drafts: every sequence verifies its own token only
        assert_eq!(plan_rows(&[vec![], vec![]], 16), vec![0, 0]);
        // certain drafts fill the cap, best chains first
        let ks = plan_rows(&[vec![1.0; 7], vec![1.0; 7], vec![0.99; 7], vec![0.98; 7]], 16);
        assert_eq!(ks.iter().sum::<usize>() + 4, 16);
        // an unlikely draft is not worth a row
        assert_eq!(plan_rows(&[vec![0.02], vec![0.01]], 16), vec![0, 0]);
        // a chain is taken in order, and the likelier stream gets more of it
        let ks = plan_rows(&[vec![0.95, 0.9, 0.85, 0.2], vec![0.6, 0.3, 0.1]], 16);
        assert!(ks[0] >= 3 && ks[0] <= 4 && ks[1] <= 2, "{ks:?}");
        // the cap is honoured even when every row would pay
        assert_eq!(plan_rows(&vec![vec![1.0; 7]; 4], 8).iter().sum::<usize>(), 4);
    }
}
