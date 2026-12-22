use knobs::Ns;

use super::lookup::{Lookup, LookupCfg, Proposal, stitch_on};
use super::{Live, Scheduler, StepReport};

const DRAFT_PREFIX_MAX_SHARE: f32 = 0.05;
/// The same threshold when several sequences draft together.
const DRAFT_PREFIX_MAX_SHARE_MULTI: f32 = 0.25;
/// Weight of one token in the running share (an EMA over ~64 tokens).
const HI_SHARE_ALPHA: f32 = 1.0 / 64.0;

impl Live {
    pub(super) fn note_tokens(&mut self, toks: &[u32], policy: &crate::DraftVocabPolicy) {
        if policy.draft_prefix == 0 {
            return;
        }
        for &t in toks {
            if t >= policy.special_first {
                continue;
            }
            let hi = if (t as usize) >= policy.draft_prefix {
                1.0
            } else {
                0.0
            };
            self.hi_share += HI_SHARE_ALPHA * (hi - self.hi_share);
        }
    }

    /// The draft vocabulary for this sequence, drafting alone or (`multi`)
    /// together with other sequences.
    pub(super) fn draft_cols(&self, policy: &crate::DraftVocabPolicy, multi: bool) -> usize {
        draft_vocab_for(policy, self.hi_share, multi)
    }
}

/// The draft length of a step: 0 when the drafter or the request drafts nothing.  A drafter with
/// no per-step sync (DFlash2) drafts its whole block (`max_k`) unless a step limit was given
/// explicitly (`--spec-k`); the MTP head drafts `k`, if the engine keeps a logits row beyond it.
fn draft_len(k: usize, max_k: usize, needs_post_sync: bool, explicit: bool, logits_rows: usize) -> usize {
    if max_k == 0 || k == 0 {
        0
    } else if !needs_post_sync {
        if explicit { k.min(max_k) } else { max_k }
    } else if logits_rows > k {
        k.min(max_k)
    } else {
        0
    }
}

/// The token ids a draft considers: the policy's prefix while `hi_share` (the sequence's share of
/// tokens past it) is below the threshold for drafting alone or (`multi`) with others, else all.
/// The verify scores the full vocabulary, so this changes only how often a draft is accepted.
fn draft_vocab_for(policy: &crate::DraftVocabPolicy, hi_share: f32, multi: bool) -> usize {
    let vocab = policy.unpadded_vocab;
    let max_share = if multi {
        DRAFT_PREFIX_MAX_SHARE_MULTI
    } else {
        DRAFT_PREFIX_MAX_SHARE
    };
    if policy.draft_prefix > 0 && hi_share < max_share {
        policy.draft_prefix.min(vocab)
    } else {
        vocab
    }
}

/// Whether the scheduler drafts from prompt lookup on `arch`.
///
/// The checks use the same capability as the scheduler.
pub fn lookup_supported(arch: tenyak_model::ModelArch) -> bool {
    arch.caps().prompt_lookup != tenyak_model::PromptLookup::Unsupported
}

/// Most rows a multi-sequence speculative verify uses (`TENYAK_SPEC_ROWS`
/// lowers it): [`crate::ROW_INVARIANT_MAX_T`].  Up to that many rows every
/// kernel computes each row exactly as it would alone (the HC small path, the
/// skinny GEMMs, the fused MoE and the DeltaNet replay are all row-invariant
/// there; `rowinv` checks it), so a verify of several sequences commits
/// exactly what plain decoding of each would.  The engine must keep this many
/// logits rows.
pub const SPEC_MAX_ROWS: usize = crate::ROW_INVARIANT_MAX_T;
const _: () = assert!(SPEC_MAX_ROWS <= crate::arch::inkling2::dspark::SWA_RING_SLACK);

/// Multi-sequence verification needs at least this many spare rows beyond one
/// per sequence.  With one or two spare rows the draft/sync and verified-row
/// cost exceeds the expected accepted tokens (measured on Qwen4 BF16, #147);
/// the planner may still allocate fewer than this capacity.
pub(super) const MULTI_SPEC_MIN_DRAFT_ROWS: usize = 4;

/// Whether a verify over `n` sequences fits `cap` rows with enough spare
/// draft capacity to pay for multi-sequence speculation.
pub(super) fn spec_multi_fits(n: usize, cap: usize) -> bool {
    n >= 2 && cap.saturating_sub(n) >= MULTI_SPEC_MIN_DRAFT_ROWS
}

/// Longest draft a speculative step may use; the engine must keep
/// `SPEC_MAX_K + 1` logits rows for it.
pub const SPEC_MAX_K: usize = 7;

pub(super) fn spec_multi_rows() -> usize {
    static R: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *R.get_or_init(|| {
        std::env::var("TENYAK_SPEC_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(SPEC_MAX_ROWS)
            .min(SPEC_MAX_ROWS)
    })
}

/// `TENYAK_SPEC_MULTI=0` keeps speculation to the one-stream case.
pub(super) fn spec_multi_on() -> bool {
    static R: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *R.get_or_init(|| std::env::var("TENYAK_SPEC_MULTI").as_deref() != Ok("0"))
}

/// `TENYAK_SPEC_CALIB` (default 1): scales a draft's predicted acceptance
/// before the planner weighs it.
fn spec_calib() -> f64 {
    static C: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *C.get_or_init(|| {
        std::env::var("TENYAK_SPEC_CALIB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1.0)
    })
}

/// Decide how many draft rows each of `n` sequences verifies.
///
/// `chains[i]` holds sequence `i`'s drafts' cumulative acceptance
/// probabilities (non-increasing: draft `j` is only committed if drafts
/// `0..j` are).  Every sequence verifies at least its own next token.  The
/// planner adds draft rows best-first while one more row raises the
/// expected tokens per millisecond under `cost(rows)`, up to `cap` rows in
/// all.  Returns the draft count per sequence.
pub(crate) fn plan_rows(chains: &[Vec<f64>], cap: usize, cost: impl Fn(usize) -> f64) -> Vec<usize> {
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
        if (expect + p) / cost(rows + 1) <= expect / cost(rows) {
            break;
        }
        expect += p;
        ks[i] += 1;
        rows += 1;
    }
    ks
}

/// [`plan_rows`], and the expected tokens per millisecond it plans for.
fn plan_value(chains: &[Vec<f64>], cap: usize, cost: impl Fn(usize) -> f64) -> (Vec<usize>, f64) {
    let ks = plan_rows(chains, cap, &cost);
    let n = chains.len();
    let rows = n + ks.iter().sum::<usize>();
    let tokens = n as f64
        + chains
            .iter()
            .zip(&ks)
            .map(|(c, &k)| c[..k].iter().sum::<f64>())
            .sum::<f64>();
    (ks, tokens / cost(rows))
}

/// Cumulative acceptance `q^1, q^2, ..` of `len` lookup tokens.
fn geometric(q: f64, len: usize) -> Vec<f64> {
    (1..=len as i32).map(|i| q.powi(i)).collect()
}

/// Append `ext` continuation probabilities to a model draft's cumulative
/// chain: `P(m + j) = P(m) * q^j`.
fn append_stitched_chain(model: &[f64], q: f64, ext: usize) -> Vec<f64> {
    let mut combined = model.to_vec();
    let mut c = model.last().copied().unwrap_or(1.0);
    for _ in 0..ext {
        c *= q;
        combined.push(c);
    }
    combined
}

/// `(extension drafted, extension accepted, join reached)` for a stitched step.
fn stitch_counts(join: usize, drafted: usize, accepted: usize) -> Option<(usize, usize, bool)> {
    (drafted > join).then(|| (drafted - join, accepted.saturating_sub(join), accepted >= join))
}

/// Update lookup stats after a stitched step (`drafted > join`).
/// Always records the model prefix's acceptance; updates lookup acceptance and
/// cooldown only when the join was reached so pre-join rejections do not
/// penalize lookup.
fn note_stitched(lk: &mut Lookup, join: usize, drafted: usize, accepted: usize) {
    lk.note_model(accepted.min(join));
    if let Some((ext_drafted, ext_accepted, true)) = stitch_counts(join, drafted, accepted) {
        lk.note_lookup(ext_drafted, ext_accepted);
    }
}

/// `TENYAK_DEBUG=spec-trace`: log every multi-sequence speculative step.
fn spec_trace() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| knobs::ns::flag(Ns::Debug, "spec-trace"))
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
    /// The part of the above drafted by prompt lookup (`lookup.rs`):
    /// proposals, tokens verified, tokens accepted.
    pub lookup_drafts: u64,
    pub lookup_tokens: u64,
    pub lookup_accepted: u64,
    /// The stitched part of a DFlash2 draft (ordinary lookup and model parts
    /// are reported separately): proposals with verified extension rows,
    /// extension rows verified, extension rows accepted, and joins reached.
    pub lookup_stitch_drafts: u64,
    pub lookup_stitch_tokens: u64,
    pub lookup_stitch_accepted: u64,
    pub lookup_stitch_joins: u64,
    /// Most rows a single-sequence step with a lookup draft verified (a
    /// maximum, not a sum: the check that the wide verify really ran).
    pub lookup_max_rows: u64,
    /// Single-sequence tree verify steps attempted and alternate-root wins.
    pub tree_steps: u64,
    pub tree_alt_accepted: u64,
}

/// The longest lookup draft the bounds allow: the configured `k`, one less than
/// the output still wanted, two less than the KV room, one less than the tokens a
/// forward and its logits take, and one less than [`SPEC_MAX_ROWS`] (the input row).
pub(crate) fn lookup_rows(k: usize, left: usize, room: usize, max_tokens: usize, logits_rows: usize) -> usize {
    k.min(left.saturating_sub(1))
        .min(room.saturating_sub(2))
        .min(max_tokens.saturating_sub(1))
        .min(logits_rows.saturating_sub(1))
        .min(SPEC_MAX_ROWS - 1)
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
        if let Err(e) = self.try_set_speculative(k) {
            panic!("{e}");
        }
    }

    /// [`Scheduler::set_speculative`] with a `Result`, for callers that propagate
    /// errors; no draft length is refused today.
    pub fn try_set_speculative(&mut self, k: usize) -> Result<(), String> {
        let caps = self.engine.drafter_caps();
        let explicit = self.engine.spec_k_explicit().is_some();
        self.spec_k = draft_len(k, caps.max_k, caps.needs_post_sync, explicit, self.engine.logits_rows());
        self.spec_planned = false;
        Ok(())
    }

    /// Prompt-lookup drafting for the requests admitted from now on (see
    /// [`LookupCfg`]); the default is [`LookupCfg::from_env`]'s.
    pub fn set_lookup(&mut self, cfg: LookupCfg) {
        self.lookup_cfg = cfg;
    }

    pub fn lookup_cfg(&self) -> LookupCfg {
        self.lookup_cfg
    }

    /// The lookup state of a request admitted with `prompt` (whose first
    /// `synced_gen` generated tokens it already contains).
    pub(super) fn new_lookup(&self, prompt: &[u32], synced_gen: usize) -> Option<Box<Lookup>> {
        let ok = self.lookup_cfg.on && self.spec_k > 0 && !self.dry_run && lookup_supported(self.engine.arch());
        ok.then(|| Box::new(Lookup::new(prompt.to_vec(), synced_gen)))
    }

    /// The longest lookup draft `slot` may verify now, or 0.  It stays under
    /// the engine's logits rows, the 16-row verify and `room`, and
    /// with a pooled KV cache it only goes past [`SPEC_MAX_K`] where the
    /// extra rows lie in pages that are already backed: the pool keeps
    /// `SPEC_MAX_K + 1` rows of headroom per sequence (`kv_grow`), and a wider
    /// verify must not map pages the pool has not budgeted.
    fn lookup_width(&self, slot: usize, left: usize) -> usize {
        let seq_len = self.engine.seq_len(slot);
        let room = self.engine.max_len().saturating_sub(seq_len);
        let mut k = lookup_rows(self.lookup_cfg.k, left, room, self.engine.max_tokens(), self.engine.logits_rows());
        if k > SPEC_MAX_K && self.engine.kv_budget().is_some() && self.engine.kv_need(slot, seq_len + k + 1) > 0 {
            k = SPEC_MAX_K;
        }
        k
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
        let room = self.engine.max_len() - self.engine.seq_len(seq.slot);
        let ready = seq.head_synced || !self.needs_head_sync();
        !seq.finished && !seq.is_prefilling() && ready && left >= 2 && room > self.spec_k + 1
    }

    /// One speculative step for `live[i]` (see [`Scheduler::set_speculative`]).
    pub(super) fn spec_step(&mut self, i: usize, report: &mut StepReport) -> Result<(), String> {
        let eos = self.engine.eos();
        let left = {
            let seq = &self.live[i];
            seq.max_new_tokens - seq.generated.len()
        };
        let policy = self.engine.draft_vocab_policy();
        let cols = self.live[i].draft_cols(&policy, false);
        let slot = self.live[i].slot;
        let token = *self.live[i].generated.last().expect("decoder has a token");
        let k_cap = if self.spec_planned { self.engine.drafter_caps().max_k } else { self.spec_k };
        let k = k_cap.min(left - 1);

        // ---- prompt lookup: a draft from this request's own history ---------
        let cfg = self.lookup_cfg;
        let kl = if self.live[i].lookup.is_some() { self.lookup_width(slot, left) } else { 0 };
        let mut proposal: Option<Proposal> = None;
        let mut q = 0.0f64;
        let mut lookup_ready = false;
        if kl > 0 {
            let seq = &mut self.live[i];
            if let Some(lk) = seq.lookup.as_mut() {
                lk.sync(&seq.generated);
                if !lk.cooling() {
                    lookup_ready = true;
                    proposal = lk.propose(kl, cfg.min);
                    q = lk.q() as f64;
                }
            }
        }
        // ---- the model's draft ------------------------------------------------
        let model = if self.spec_planned {
            self.engine.drafter_draft_one_planned(slot, token, k, cols, spec_calib())?
        } else {
            self.engine.drafter_draft_one(slot, token, k, cols)?
        };
        // ---- which one to verify ---------------------------------------------
        let mut drafts = model.drafts.clone();
        let mut head_valid = drafts.len();
        let mut used_lookup = false;
        let mut stitch_join: Option<usize> = None;
        if let Some(p) = proposal {
            let eng = &self.engine;
            let cost = |r: usize| eng.step_cost(r);
            let (ks, v_lookup) = plan_value(&[geometric(q, p.toks.len())], p.toks.len() + 1, cost);
            let km = model.drafts.len();
            // expected accepted tokens of the model's draft: its confidences' sum, or,
            // for a drafter that reports none (the MTP head, one sequence), the
            // average it has been accepting per step
            let expect_m = match (&model.chain, self.live[i].lookup.as_ref()) {
                (Some(c), _) => c.iter().sum::<f64>(),
                (None, Some(lk)) if km > 0 => (lk.model_ema as f64).clamp(0.0, km as f64 - 0.01),
                _ => 0.0,
            };
            let v_model = (1.0 + expect_m) / cost(km + 1);
            let width = if cfg.full_width {
                p.toks.len()
            } else if p.match_len >= cfg.strong {
                ks[0].max(1)
            } else {
                ks[0]
            };
            if width > 0 && (p.match_len >= cfg.strong || v_lookup > v_model) {
                drafts = p.toks[..width.min(p.toks.len())].to_vec();
                head_valid = drafts.iter().zip(&model.drafts).take_while(|(a, b)| a == b).count();
                used_lookup = true;
            }
        }
        // ---- suffix tail stitching: extend a model draft with history ------
        if !used_lookup
            && cfg.on
            && lookup_ready
            && kl > 0
            && stitch_on()
            && self.engine.drafter_caps().name == crate::spec::DrafterCaps::DFLASH2
        {
            let m = model.drafts.len();
            if m > 0 && model.chain.as_ref().is_some_and(|c| c.len() == m) {
                let max_ext = kl.saturating_sub(m);
                let mut q_stitch = 0.0f64;
                let ext = if max_ext > 0 {
                    if let Some(lk) = self.live[i].lookup.as_mut() {
                        q_stitch = lk.q() as f64;
                        lk.propose_stitched(&model.drafts, max_ext, cfg.min)
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(ext) = ext {
                    let chain = model.chain.as_ref().expect("checked above");
                    let combined = append_stitched_chain(chain, q_stitch, ext.toks.len());
                    let eng = &self.engine;
                    let cost = |r: usize| eng.step_cost(r);
                    let (ks, v_combined) = plan_value(&[combined], m + ext.toks.len() + 1, cost);
                    let expect_m: f64 = chain.iter().sum();
                    let v_model = (1.0 + expect_m) / cost(m + 1);
                    if ks[0] > m && v_combined > v_model {
                        let take = (ks[0] - m).min(ext.toks.len());
                        drafts = model.drafts.clone();
                        drafts.extend_from_slice(&ext.toks[..take]);
                        head_valid = drafts.iter().zip(&model.drafts).take_while(|(a, b)| a == b).count();
                        stitch_join = Some(m);
                    }
                }
            }
        }
        let greedy = self.live[i].hooks.is_none() && !self.live[i].prompt_logits;
        let base = self.engine.seq_len(slot);
        let tree = if greedy
            && knobs::ns::flag(Ns::Debug, "spec-tree")
            && !used_lookup
            && stitch_join.is_none()
            && model.mtp
            && !drafts.is_empty()
        {
            model.alt.and_then(|(alt, p2)| {
                if alt == drafts[0] {
                    return None;
                }
                let t = crate::spec_tree::DraftTree::root_sibling(token, &drafts, alt).ok()?;
                let min = self.engine.tree_verify_alt_min(slot, t.len())?;
                (p2 >= min).then_some(t)
            })
        } else {
            None
        };
        let seq = &mut self.live[i];
        let mut emitted: Vec<u32> = Vec::with_capacity(drafts.len() + 1);
        let pick = |_: usize, row: &mut [f32]| {
            let (tok, done) = seq.commit(row, eos, &policy);
            emitted.push(tok);
            (tok, done)
        };
        let v = self.engine.with_greedy_screen(greedy, |eng| {
            if let Some(tree) = &tree {
                eng.spec_verify_tree_one(
                    tree,
                    slot,
                    base,
                    model.mtp,
                    model.draft_s,
                    &model.drafts,
                    pick,
                )
            } else {
                eng.spec_verify_one(slot, token, drafts, model.draft_s, model.mtp, head_valid, pick)
            }
        });
        let step = v?;
        self.spec_steps += 1;
        self.spec_accepted += step.accepted as u64;
        let drafted = step.verified_rows - 1;
        if let Some(tree) = &tree {
            self.spec_counts.tree_steps += 1;
            if step.accepted > 0 && step.tokens.first() == Some(&tree.token(tree.alt_row())) {
                self.spec_counts.tree_alt_accepted += 1;
            }
        }
        if drafted > 0 {
            self.spec_counts.drafts += 1;
            self.spec_counts.draft_tokens += drafted as u64;
            self.spec_counts.accepted += step.accepted as u64;
            if used_lookup {
                let c = &mut self.spec_counts;
                c.lookup_drafts += 1;
                c.lookup_tokens += drafted as u64;
                c.lookup_accepted += step.accepted as u64;
                c.lookup_max_rows = c.lookup_max_rows.max(step.verified_rows as u64);
            }
            if let Some(join) = stitch_join {
                if let Some((ext_drafted, ext_accepted, reached)) =
                    stitch_counts(join, drafted, step.accepted)
                {
                    let c = &mut self.spec_counts;
                    c.lookup_stitch_drafts += 1;
                    c.lookup_stitch_tokens += ext_drafted as u64;
                    c.lookup_stitch_accepted += ext_accepted as u64;
                    if reached {
                        c.lookup_stitch_joins += 1;
                    }
                    if spec_trace() {
                        eprintln!(
                            "[spec-stitch] join={join} drafted={drafted} accepted={}",
                            step.accepted
                        );
                    }
                }
            }
            if let Some(h) = self.live[i].hooks.as_mut() {
                h.on_spec(drafted, step.accepted);
            }
        }
        if let Some(lk) = self.live[i].lookup.as_mut() {
            if let Some(join) = stitch_join.filter(|&join| drafted > join) {
                note_stitched(lk, join, drafted, step.accepted);
            } else if used_lookup {
                lk.note_lookup(drafted, step.accepted);
            } else {
                lk.note_model(step.accepted);
            }
        }
        report.decoding += 1;
        report.rows += step.verified_rows;
        if self.live[i].via_cache {
            // fed: the step's token and the accepted drafts (the settled state)
            let seq = &mut self.live[i];
            let l0 = seq.fed.len();
            seq.fed.push(token);
            seq.fed
                .extend_from_slice(&emitted[..emitted.len().saturating_sub(1)]);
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
    pub(super) fn multi_spec_step(
        &mut self,
        idx: &[usize],
        report: &mut StepReport,
    ) -> Result<(), String> {
        let eos = self.engine.eos();
        let policy = self.engine.draft_vocab_policy();
        let vocab = policy.unpadded_vocab;
        let needs_sync = self.needs_head_sync();
        let n = idx.len();
        let cap = spec_multi_rows().min(self.engine.logits_rows()).max(n);
        // the longest draft each sequence may verify
        let kcap = self.engine.drafter_multi_k_cap(n, self.spec_k);
        let max_len = self.engine.max_len();
        let kmax: Vec<usize> = idx
            .iter()
            .map(|&i| {
                let seq = &self.live[i];
                let left = seq.max_new_tokens.saturating_sub(seq.generated.len());
                let room = max_len - self.engine.seq_len(seq.slot);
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
            .map(|j| self.live[idx[j]].draft_cols(&policy, true))
            .max()
            .unwrap_or(vocab);
        let (mut drafts, chains) = self.engine.drafter_draft_multi(
            &seq_slots,
            &seq_anchors,
            &kmax,
            kcap,
            cap,
            cols,
            calib,
        )?;
        let mut chains = chains;

        // ---- prompt lookup proposals (after drafting, sharing its sync) ----
        let cfg = self.lookup_cfg;
        let mut props: Vec<Option<Proposal>> = vec![None; n];
        let mut lq = vec![0.0f64; n];
        let mut lookup_ready = vec![false; n];
        if cfg.on {
            for j in 0..n {
                if kmax[j] == 0 {
                    continue;
                }
                let (slot, left) = {
                    let seq = &self.live[idx[j]];
                    (seq.slot, seq.max_new_tokens.saturating_sub(seq.generated.len()))
                };
                let kl = if self.live[idx[j]].lookup.is_some() { self.lookup_width(slot, left) } else { 0 };
                if kl == 0 {
                    continue;
                }
                let seq = &mut self.live[idx[j]];
                if let Some(lk) = seq.lookup.as_mut() {
                    lk.sync(&seq.generated);
                    if lk.cooling() {
                        continue;
                    }
                    lookup_ready[j] = true;
                    props[j] = lk.propose(kl, cfg.min);
                    lq[j] = lk.q() as f64;
                }
            }
        }

        // ---- which sequences verify a lookup draft: each one whose draft
        // raises the plan's expected tokens per millisecond (or is a sure
        // thing) --------------------------------------------------------------
        let mut used_lookup = vec![false; n];
        let mut head_valid: Vec<Option<usize>> = vec![None; n];
        if props.iter().any(Option::is_some) {
            let eng = &self.engine;
            let cost = |r: usize| eng.step_cost(r);
            let mut best = plan_value(&chains, cap, cost).1;
            for j in 0..n {
                let Some(p) = props[j].as_ref() else { continue };
                let lchain = geometric(lq[j], p.toks.len());
                let mut cand = chains.clone();
                cand[j] = lchain.clone();
                let v = plan_value(&cand, cap, cost).1;
                if p.match_len >= cfg.strong || v > best {
                    best = v;
                    head_valid[j] = Some(p.toks.iter().zip(&drafts[j]).take_while(|(a, b)| a == b).count());
                    drafts[j] = p.toks.clone();
                    chains[j] = lchain;
                    used_lookup[j] = true;
                }
            }
        }

        // ---- suffix tail stitching: extend model drafts with history --------
        let mut stitch_join: Vec<Option<usize>> = vec![None; n];
        if cfg.on
            && stitch_on()
            && self.engine.drafter_caps().name == crate::spec::DrafterCaps::DFLASH2
        {
            let eng = &self.engine;
            let cost = |r: usize| eng.step_cost(r);
            let mut cur = plan_value(&chains, cap, cost);
            for j in 0..n {
                if used_lookup[j] || !lookup_ready[j] || kmax[j] == 0 || drafts[j].is_empty() {
                    continue;
                }
                let m = drafts[j].len();
                if chains[j].len() != m {
                    continue;
                }
                let (slot, left) = {
                    let seq = &self.live[idx[j]];
                    (seq.slot, seq.max_new_tokens.saturating_sub(seq.generated.len()))
                };
                let kl = self.lookup_width(slot, left);
                let max_ext = kl.saturating_sub(m);
                if max_ext == 0 {
                    continue;
                }
                let (ext, qj) = {
                    let seq = &mut self.live[idx[j]];
                    let Some(lk) = seq.lookup.as_mut() else { continue };
                    let qj = lk.q() as f64;
                    (lk.propose_stitched(&drafts[j], max_ext, cfg.min), qj)
                };
                let Some(p) = ext else { continue };
                let comb = append_stitched_chain(&chains[j], qj, p.toks.len());
                let mut cand = chains.clone();
                cand[j] = comb.clone();
                let (ks_cand, v_cand) = plan_value(&cand, cap, cost);
                if ks_cand[j] > m && v_cand > cur.1 {
                    drafts[j].extend_from_slice(&p.toks);
                    head_valid[j] = Some(m);
                    chains[j] = comb;
                    stitch_join[j] = Some(m);
                    cur = (ks_cand, v_cand);
                }
            }
        }

        // ---- plan and verify -----------------------------------------------
        let ks = {
            let eng = &self.engine;
            plan_rows(&chains, cap, |r| eng.step_cost(r))
        };
        let seqs: Vec<crate::spec::SpecSeq> = idx
            .iter()
            .enumerate()
            .map(|(j, &i)| {
                let seq = &self.live[i];
                let mut d = std::mem::take(&mut drafts[j]);
                d.truncate(ks[j]);
                let mut sq = crate::spec::SpecSeq::new(
                    seq.slot,
                    *seq.generated.last().expect("decoder has a token"),
                    d,
                    seq.head_synced && needs_sync,
                );
                if let Some(h) = head_valid[j] {
                    sq.head_valid = h.min(sq.drafts.len());
                }
                sq
            })
            .collect();
        let trace = spec_trace();
        let verify_before = if trace {
            if self.engine.spec_timing().is_none() {
                self.engine.reset_spec_timing();
            }
            self.engine.spec_timing().map_or(0.0, |timing| timing.verify_s)
        } else {
            0.0
        };
        let greedy = idx
            .iter()
            .all(|&i| self.live[i].hooks.is_none() && !self.live[i].prompt_logits);
        let live = &mut self.live;
        let mut emitted: Vec<Vec<u32>> = vec![Vec::new(); n];
        let v = self.engine.with_greedy_screen(greedy, |eng| {
            eng.spec_verify_multi(&seqs, |j, row| {
                let (tok, done) = live[idx[j]].commit(row, eos, &policy);
                emitted[j].push(tok);
                (tok, done)
            })
        });
        let steps = v?;
        let drafted: usize = seqs.iter().map(|q| q.drafts.len()).sum();
        let accepted: usize = steps.iter().map(|s| s.accepted).sum();
        if trace {
            let verify_ms = 1000.0 * (self.engine.spec_timing().map_or(0.0, |timing| timing.verify_s) - verify_before);
            let ks: Vec<usize> = seqs.iter().map(|q| q.drafts.len()).collect();
            let acc: Vec<usize> = steps.iter().map(|s| s.accepted).collect();
            let p: Vec<String> = chains
                .iter()
                .map(|c| {
                    c.iter()
                        .map(|x| format!("{x:.2}"))
                        .collect::<Vec<_>>()
                        .join("/")
                })
                .collect();
            eprintln!(
                "[spec] rows {} drafts {ks:?} accepted {acc:?} p {p:?} verify_ms={verify_ms:.6}",
                n + drafted
            );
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
                if used_lookup[j] {
                    let c = &mut self.spec_counts;
                    c.lookup_drafts += 1;
                    c.lookup_tokens += drafted as u64;
                    c.lookup_accepted += steps[j].accepted as u64;
                }
                if let Some(join) = stitch_join[j] {
                    if let Some((ext_drafted, ext_accepted, reached)) =
                        stitch_counts(join, drafted, steps[j].accepted)
                    {
                        let c = &mut self.spec_counts;
                        c.lookup_stitch_drafts += 1;
                        c.lookup_stitch_tokens += ext_drafted as u64;
                        c.lookup_stitch_accepted += ext_accepted as u64;
                        if reached {
                            c.lookup_stitch_joins += 1;
                        }
                        if trace {
                            eprintln!(
                                "[spec-stitch] j={j} join={join} drafted={drafted} accepted={}",
                                steps[j].accepted
                            );
                        }
                    }
                }
                if let Some(h) = seq.hooks.as_mut() {
                    h.on_spec(drafted, steps[j].accepted);
                }
            }
            if let Some(lk) = seq.lookup.as_mut() {
                if let Some(join) = stitch_join[j].filter(|&join| drafted > join) {
                    note_stitched(lk, join, drafted, steps[j].accepted);
                } else if used_lookup[j] {
                    lk.note_lookup(drafted, steps[j].accepted);
                } else if kmax[j] > 0 {
                    lk.note_model(steps[j].accepted);
                }
            }
            if seq.via_cache {
                let l0 = seq.fed.len();
                seq.fed.push(seqs[j].token);
                seq.fed
                    .extend_from_slice(&toks[..toks.len().saturating_sub(1)]);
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
    fn multi_sequence_speculation_needs_four_spare_rows() {
        for n in [0, 1] {
            assert!(!spec_multi_fits(n, 16));
        }
        for n in [2, 12] {
            assert!(spec_multi_fits(n, 16), "n={n}");
        }
        for n in [13, 15, 16, 17] {
            assert!(!spec_multi_fits(n, 16), "n={n}");
        }
        assert!(spec_multi_fits(2, 6));
        assert!(!spec_multi_fits(2, 5));
        assert!(!spec_multi_fits(8, 10));
        assert!(spec_multi_fits(8, 12));
        assert!(!spec_multi_fits(12, 14));
        assert!(spec_multi_fits(12, 16));
        assert!(!spec_multi_fits(20, 16));
    }

    #[test]
    fn the_default_dflash_block_needs_its_logits_rows() {
        let e = crate::arch::qwen4::dflash::default_dflash_block(7).unwrap_err();
        assert!(e.contains('8') && e.contains('7'), "{e}");
        assert_eq!(crate::arch::qwen4::dflash::default_dflash_block(8), Ok(crate::arch::qwen4::dflash::MAX_BLOCK));
    }

    #[test]
    fn an_explicit_step_limit_shortens_a_block_drafter_s_drafts() {
        let block = crate::arch::qwen4::dflash::MAX_BLOCK - 1;
        assert_eq!(draft_len(3, block, false, true, 16), 3);
        assert_eq!(draft_len(3, block, false, false, 16), block, "not explicit");
        assert_eq!(draft_len(20, block, false, true, 16), block);
        assert_eq!(draft_len(0, block, false, true, 16), 0);
        // the MTP head needs a logits row beyond its draft
        assert_eq!(draft_len(3, 7, true, true, 4), 3);
        assert_eq!(draft_len(3, 7, true, true, 3), 0);
    }

    #[test]
    fn stitched_chain_appends_conditional_probabilities_and_accounts_joins() {
        let combined = append_stitched_chain(&[0.9, 0.8, 0.7], 0.5, 3);
        assert_eq!(combined.len(), 6);
        for (i, want) in [0.9, 0.8, 0.7, 0.35, 0.175, 0.0875].iter().enumerate() {
            assert!((combined[i] - want).abs() < 1e-12, "i={i}: {}", combined[i]);
        }
        assert_eq!(append_stitched_chain(&[0.9, 0.8], 0.5, 0), vec![0.9, 0.8]);
        assert_eq!(stitch_counts(5, 4, 3), None, "drafted shorter than join");
        assert_eq!(stitch_counts(5, 5, 4), None, "no extension rows verified");
        assert_eq!(stitch_counts(5, 10, 3), Some((5, 0, false)), "rejected before join");
        assert_eq!(stitch_counts(5, 10, 5), Some((5, 0, true)), "join reached, first ext rejected");
        assert_eq!(stitch_counts(5, 10, 7), Some((5, 2, true)), "later extension rejected");
        assert_eq!(stitch_counts(5, 10, 10), Some((5, 5, true)), "full acceptance");

        // Pre-join rejections must not move lookup acceptance or trigger cooldown.
        let mut lk = Lookup::new(vec![], 0);
        let q0 = lk.q();
        note_stitched(&mut lk, 5, 10, 3);
        note_stitched(&mut lk, 5, 10, 2);
        assert_eq!(lk.q(), q0, "pre-join rejections leave lookup q unchanged");
        assert!(!lk.cooling(), "pre-join rejections do not cool lookup down");

        // Post-join rejections do update lookup acceptance and trigger cooldown.
        note_stitched(&mut lk, 5, 10, 5);
        assert!(lk.q() < q0, "post-join miss lowers lookup q");
        assert!(!lk.cooling());
        note_stitched(&mut lk, 5, 10, 5);
        assert!(lk.cooling(), "two post-join misses pause lookup");
    }

    #[test]
    fn the_draft_vocabulary_narrows_below_the_high_token_share() {
        let p = crate::DraftVocabPolicy { draft_prefix: 65536, special_first: 248044, unpadded_vocab: 248320 };
        for (multi, cut) in [(false, DRAFT_PREFIX_MAX_SHARE), (true, DRAFT_PREFIX_MAX_SHARE_MULTI)] {
            assert_eq!(draft_vocab_for(&p, cut - 1e-4, multi), 65536, "multi={multi}");
            assert_eq!(draft_vocab_for(&p, cut, multi), 248320, "multi={multi}");
        }
        let small = crate::DraftVocabPolicy { unpadded_vocab: 1000, ..p };
        assert_eq!(draft_vocab_for(&small, 0.0, false), 1000);
        let whole = crate::DraftVocabPolicy { draft_prefix: 0, ..p };
        for multi in [false, true] {
            assert_eq!(draft_vocab_for(&whole, 0.0, multi), 248320, "no prefix");
        }
    }

    fn test_cost(t: usize) -> f64 {
        22.9 + 1.08 * 256.0 * (1.0 - (31.0f64 / 32.0).powi(t as i32))
    }

    #[test]
    fn lookup_supported_follows_the_capability_table() {
        assert!(lookup_supported(tenyak_model::ModelArch::Qwen4Moe));
        assert!(lookup_supported(tenyak_model::ModelArch::NemoChonk));
        assert!(!lookup_supported(tenyak_model::ModelArch::Inkling2Loop));
        assert!(!LookupCfg::resolve(tenyak_model::ModelArch::Qwen4Moe, None).on);
        assert!(LookupCfg::resolve(tenyak_model::ModelArch::NemoChonk, None).on);
        assert!(!LookupCfg::resolve(tenyak_model::ModelArch::NemoChonk, Some("0")).on);
        assert!(LookupCfg::resolve(tenyak_model::ModelArch::Qwen4Moe, Some("1")).on);
    }

    #[test]
    fn the_planner_spends_rows_best_first_within_the_cap() {
        // no drafts: every sequence verifies its own token only
        assert_eq!(plan_rows(&[vec![], vec![]], 16, test_cost), vec![0, 0]);
        // certain drafts fill the cap, best chains first
        let ks = plan_rows(
            &[vec![1.0; 7], vec![1.0; 7], vec![0.99; 7], vec![0.98; 7]],
            16,
            test_cost,
        );
        assert_eq!(ks.iter().sum::<usize>() + 4, 16);
        // an unlikely draft is not worth a row
        assert_eq!(
            plan_rows(&[vec![0.02], vec![0.01]], 16, test_cost),
            vec![0, 0]
        );
        // a chain is taken in order, and the likelier stream gets more of it
        let ks = plan_rows(
            &[vec![0.95, 0.9, 0.85, 0.2], vec![0.6, 0.3, 0.1]],
            16,
            test_cost,
        );
        assert!(ks[0] >= 3 && ks[0] <= 4 && ks[1] <= 2, "{ks:?}");
        // the cap is honoured even when every row would pay
        assert_eq!(
            plan_rows(&vec![vec![1.0; 7]; 4], 8, test_cost)
                .iter()
                .sum::<usize>(),
            4
        );
    }
}
