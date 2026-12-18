//! Forced speculative-verify cases: every outcome of the accept/rollback bookkeeping, made to
//! happen on purpose and held to plain decoding of the same tokens, logits bit for bit.
//!
//! The drafts are synthetic (built from the plain greedy continuation `g`), so the rejection
//! position does not depend on what the drafter would have said:
//!
//! * every rejection position `0..K`, and full acceptance (`K` = the drafter's `max_k`);
//! * a stop inside a draft, with and without `spec_settle`;
//! * three sequences rejected at different positions in one call, equal to their solo runs;
//! * Inkling: a prompt that leaves a `ROW_INVARIANT_MAX_T`-row verify straddling the end of
//!   the SWA ring, at every rejection position, with `SWA_RING_SLACK - 1` drafts accepted and
//!   `SWA_RING_SLACK` refused;
//! * the same after a fork of the prefilled slot;
//! * the MTP head: a rewind that only drops drafted rows, and one that cuts committed rows
//!   (`head_rewinds`); afterwards the head drafts as on a slot that never speculated.
//!
//! After every verify that keeps the sequence, its MTP head is in step with its trunk.  The
//! negative control holds one result to a reference with one token changed.
//!
//! ```text
//! tools/gpu ./target/release/verifycheck tools/oracle/tiny-model-mtp
//! tools/gpu ./target/release/verifycheck models/qwen4-35b-a3b-fp8 --drafter dflash2 --drafter-dir models/dflash2
//! ```

use std::path::Path;

use tenyak_engine::checkkit;
use tenyak_engine::arch::inkling2::dspark::SWA_RING_SLACK;
use tenyak_engine::pick::argmax;
use tenyak_engine::runner::SlotReset;
use tenyak_engine::spec::{SpecSeq, SpecStep};
use tenyak_engine::Engine;
use tenyak_engine::ROW_INVARIANT_MAX_T;
use tenyak_model::ModelConfig;

const SLOTS: usize = 4;
/// Covers the 32-row ring case and three short sequences in one verify.
const LOGITS_ROWS: usize = 64;
/// Longer prompts are prefilled in chunks of this.
const MAX_TOKENS: usize = 256;
const TEST: usize = 0;
const REF: usize = 1;
const FORK: usize = 2;
/// Plain rows decoded after a verify and compared with the reference.
const AFTER: usize = 4;

fn prompt(seed: usize, len: usize, vocab: usize) -> Vec<u32> {
    (0..len).map(|i| ((seed * 977 + i * 13 + 3) % (vocab - 1)) as u32).collect()
}

/// A prefilled prompt's plain greedy continuation: `g[j]` follows `g[j - 1]` (`anchor` for
/// `j = 0`), and `bits[j]` is the logits row it was picked from.
struct Reference {
    anchor: u32,
    g: Vec<u32>,
    bits: Vec<Vec<u32>>,
}

struct Ctx {
    e: Engine,
    vocab: usize,
    /// The head is kept in step (the scheduler's `sync_head`): true for MTP.
    mtp: bool,
    failures: usize,
}

fn row_bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|x| x.to_bits()).collect()
}

impl Ctx {
    /// Prefill `p` into `slot` as the scheduler does (the head filled after every call); the
    /// token after the prompt.
    fn start(&mut self, slot: usize, p: &[u32]) -> Result<u32, String> {
        self.e.free_sequence(slot);
        self.e.claim_sequence(slot, SlotReset::All)?;
        let mut anchor = 0;
        for (i, chunk) in p.chunks(MAX_TOKENS).enumerate() {
            let logits = self.e.forward(slot, chunk)?;
            anchor = argmax(&logits[logits.len() - self.vocab..]);
            let next = p.get((i + 1) * MAX_TOKENS).copied().unwrap_or(anchor);
            self.e.drafter_sync_multi(&[(slot, chunk, next)])?;
        }
        Ok(anchor)
    }

    /// `n` plain greedy one-row decode steps from `token`: the tokens and their rows.
    fn plain(&mut self, slot: usize, token: u32, n: usize) -> Result<(Vec<u32>, Vec<Vec<u32>>), String> {
        let (mut toks, mut bits, mut cur) = (Vec::with_capacity(n), Vec::with_capacity(n), token);
        for _ in 0..n {
            let logits = self.e.forward(slot, &[cur])?;
            let row = &logits[logits.len() - self.vocab..];
            let next = argmax(row);
            self.e.drafter_sync_multi(&[(slot, &[cur], next)])?;
            bits.push(row_bits(row));
            toks.push(next);
            cur = next;
        }
        Ok((toks, bits))
    }

    fn reference(&mut self, p: &[u32], n: usize) -> Result<Reference, String> {
        let anchor = self.start(REF, p)?;
        let (g, bits) = self.plain(REF, anchor, n)?;
        Ok(Reference { anchor, g, bits })
    }

    fn head_in_step(&self, slot: usize) -> Result<(), String> {
        let (head, len) = (self.e.aux_rows(slot), self.e.seq_len(slot));
        if self.mtp && head != len {
            return Err(format!("the head is at row {head}, the trunk at {len}"));
        }
        Ok(())
    }

    /// Verify `drafts` for `slot`; `stop_at` makes the pick report a stop there.
    fn verify(
        &mut self,
        slot: usize,
        token: u32,
        drafts: Vec<u32>,
        head_valid: usize,
        stop_at: Option<usize>,
    ) -> Result<SpecStep, String> {
        let mtp = self.mtp;
        self.e.spec_verify_one(slot, token, drafts, 0.0, mtp, head_valid, |i, row| (argmax(row), stop_at == Some(i)))
    }

    /// Plain decoding of `slot`, which committed `anchor, g[..acc]`, continues the reference.
    fn continues(&mut self, slot: usize, r: &Reference, acc: usize) -> Result<(), String> {
        let (toks, bits) = self.plain(slot, r.g[acc], AFTER)?;
        if toks != r.g[acc + 1..acc + 1 + AFTER] {
            return Err(format!("after {acc} accepted: decoded {toks:?}, the reference {:?}", &r.g[acc + 1..acc + 1 + AFTER]));
        }
        match (0..AFTER).find(|&i| bits[i] != r.bits[acc + 1 + i]) {
            Some(i) => Err(format!("after {acc} accepted: logits of plain row {i} differ from the reference")),
            None => self.head_in_step(slot),
        }
    }

    fn report(&mut self, name: &str, r: Result<String, String>) {
        match r {
            Ok(detail) => println!("{name}: PASS ({detail})"),
            Err(why) => {
                println!("{name}: FAIL: {why}");
                self.failures += 1;
            }
        }
    }
}

/// What a step must be: `accepted` and `tokens`.
fn expect(s: &SpecStep, accepted: usize, tokens: &[u32]) -> Result<(), String> {
    if s.accepted != accepted || s.tokens != tokens {
        return Err(format!("accepted {} tokens {:?}, expected {accepted} {tokens:?}", s.accepted, s.tokens));
    }
    Ok(())
}

fn expect_len(c: &Ctx, slot: usize, len: usize) -> Result<(), String> {
    let got = c.e.seq_len(slot);
    if got != len {
        return Err(format!("seq_len {got}, expected {len}"));
    }
    Ok(())
}

/// `g[..k]` with the draft at `i` wrong (`i == k`: all right).
fn drafts_rejected_at(r: &Reference, k: usize, i: usize, vocab: usize) -> Vec<u32> {
    let mut d = r.g[..k].to_vec();
    if i < k {
        d[i] = (r.g[i] + 1) % vocab as u32;
    }
    d
}

/// Verify the drafts rejected at `i` on `slot` (at `base` rows) and hold it to the reference.
fn rejection(c: &mut Ctx, slot: usize, r: &Reference, base: usize, k: usize, i: usize) -> Result<(), String> {
    let drafts = drafts_rejected_at(r, k, i, c.vocab);
    let s = c.verify(slot, r.anchor, drafts, 0, None)?;
    expect(&s, i, &r.g[..i + 1])?;
    expect_len(c, slot, base + i + 1)?;
    c.head_in_step(slot)?;
    c.continues(slot, r, i)
}

/// Every rejection position and full acceptance, `k` drafts after `p`.
fn every_position(c: &mut Ctx, p: &[u32], r: &Reference, k: usize) -> Result<String, String> {
    for i in 0..=k {
        let anchor = c.start(TEST, p)?;
        if anchor != r.anchor {
            return Err(format!("the prompt's next token is {anchor}, on the reference {}", r.anchor));
        }
        let base = c.e.seq_len(TEST);
        rejection(c, TEST, r, base, k, i).map_err(|e| format!("rejected at {i} of {k}: {e}"))?;
    }
    Ok(format!("{k} drafts, rejected at 0..{k} and fully accepted"))
}

fn stops(c: &mut Ctx, p: &[u32], r: &Reference, k: usize) -> Result<String, String> {
    let at = [0, k / 2, k];
    for settle in [false, true] {
        c.e.set_spec_settle(settle);
        for j in at {
            let ctx = |e: String| format!("stop at {j}, settle {settle}: {e}");
            c.start(TEST, p)?;
            let base = c.e.seq_len(TEST);
            let s = c.verify(TEST, r.anchor, r.g[..k].to_vec(), 0, Some(j)).map_err(ctx)?;
            expect(&s, j, &r.g[..j + 1]).map_err(ctx)?;
            if settle {
                // the state is rolled back to the committed rows, as if nothing had stopped
                expect_len(c, TEST, base + j + 1).map_err(ctx)?;
                c.continues(TEST, r, j).map_err(ctx)?;
            } else {
                // the sequence is over: the verify's rows stay
                expect_len(c, TEST, base + k + 1).map_err(ctx)?;
            }
        }
    }
    c.e.set_spec_settle(false);
    Ok(format!("stops at {at:?}, settle off and on"))
}

/// Three sequences, rejected at the start, the middle and nowhere, in one verify call.
fn multi(c: &mut Ctx, len: usize, k: usize) -> Result<String, String> {
    // few drafts: 5 rows each at most (15 in all) stay inside the row-invariant window
    let k = k.min(4);
    let slots = [TEST, FORK, 3];
    let at = [0, k / 2, k];
    let prompts: Vec<Vec<u32>> = (0..3).map(|j| prompt(11 + j, len, c.vocab)).collect();
    let refs: Vec<Reference> =
        prompts.iter().map(|p| c.reference(p, k + 1 + AFTER)).collect::<Result<_, _>>()?;
    let mut solo = Vec::new();
    for j in 0..3 {
        c.start(slots[j], &prompts[j])?;
        let d = drafts_rejected_at(&refs[j], k, at[j], c.vocab);
        solo.push(c.verify(slots[j], refs[j].anchor, d, 0, None)?);
    }
    let mut seqs = Vec::new();
    let mut bases = Vec::new();
    for j in 0..3 {
        c.start(slots[j], &prompts[j])?;
        bases.push(c.e.seq_len(slots[j]));
        let d = drafts_rejected_at(&refs[j], k, at[j], c.vocab);
        let mut q = SpecSeq::new(slots[j], refs[j].anchor, d, c.mtp);
        q.head_valid = 0;
        seqs.push(q);
    }
    let steps = c.e.spec_verify_multi(&seqs, |_, row| (argmax(row), false))?;
    for j in 0..3 {
        let ctx = |e: String| format!("sequence {j}: {e}");
        expect(&steps[j], solo[j].accepted, &solo[j].tokens).map_err(ctx)?;
        expect(&steps[j], at[j], &refs[j].g[..at[j] + 1]).map_err(ctx)?;
        expect_len(c, slots[j], bases[j] + at[j] + 1).map_err(ctx)?;
        c.head_in_step(slots[j]).map_err(ctx)?;
    }
    // one-row decodes, one sequence at a time, after all of them were settled together
    for j in 0..3 {
        c.continues(slots[j], &refs[j], at[j]).map_err(|e| format!("sequence {j}: {e}"))?;
    }
    for s in [FORK, 3] {
        c.e.free_sequence(s);
    }
    Ok(format!("3 sequences of {k} drafts rejected at {at:?}, as alone"))
}

/// Inkling: a prompt that leaves a `ROW_INVARIANT_MAX_T`-row verify straddling the end of the
/// SWA ring, with every rejection position exact, `SWA_RING_SLACK - 1` drafts accepted and
/// `SWA_RING_SLACK` refused.
fn ring(c: &mut Ctx, window: usize) -> Result<String, String> {
    let k = ROW_INVARIANT_MAX_T - 1;
    let p = prompt(21, window + SWA_RING_SLACK - 8, c.vocab);
    if p.len() + k < window + SWA_RING_SLACK {
        return Err(format!(
            "the prompt ({} rows) and {k}-draft verify ({} rows) do not reach the ring end ({} + {SWA_RING_SLACK})",
            p.len(),
            k + 1,
            window
        ));
    }
    let r = c.reference(&p, SWA_RING_SLACK + AFTER)?;
    every_position(c, &p, &r, k)?;
    c.start(TEST, &p)?;
    let base = c.e.seq_len(TEST);
    let s = c.verify(TEST, r.anchor, r.g[..SWA_RING_SLACK - 1].to_vec(), 0, None)?;
    expect_len(c, TEST, base + s.accepted + 1)?;
    c.start(TEST, &p)?;
    let base = c.e.seq_len(TEST);
    let over = r.g[..SWA_RING_SLACK].to_vec();
    match c.verify(TEST, r.anchor, over, 0, None) {
        Err(e) if e.contains("SWA_RING_SLACK") => {}
        other => return Err(format!("{SWA_RING_SLACK} drafts were not refused: {:?}", other.map(|s| s.accepted))),
    }
    expect_len(c, TEST, base)?;
    let (toks, bits) = c.plain(TEST, r.anchor, 1)?;
    if toks[0] != r.g[0] || bits[0] != r.bits[0] {
        return Err("the refused verify changed the next decode".into());
    }
    Ok(format!(
        "{} rows of prompt over a {window}-row window, {k} drafts at every position straddling the ring end, {} accepted without refusal, {SWA_RING_SLACK} refused",
        p.len(),
        SWA_RING_SLACK - 1
    ))
}

fn after_fork(c: &mut Ctx, p: &[u32], r: &Reference, k: usize) -> Result<String, String> {
    let at = [0, k / 2, k];
    c.start(TEST, p)?;
    let base = c.e.seq_len(TEST);
    for i in at {
        c.e.free_sequence(FORK);
        c.e.fork_sequence(TEST, FORK)?;
        rejection(c, FORK, r, base, k, i).map_err(|e| format!("on the fork, rejected at {i}: {e}"))?;
    }
    c.e.free_sequence(FORK);
    rejection(c, TEST, r, base, k, k / 2).map_err(|e| format!("on the source after its forks: {e}"))?;
    Ok(format!("on a fork, rejected at {at:?}; then on the source"))
}

/// The MTP head after a verify whose drafts were not all its own.
fn head_rewind(c: &mut Ctx, p: &[u32], r: &Reference, k: usize) -> Result<String, String> {
    let (vocab, mut counted) = (c.vocab, 0usize);
    for sub in ['a', 'b'] {
        let ctx = |e: String| format!("({sub}): {e}");
        c.start(TEST, p)?;
        let base = c.e.seq_len(TEST);
        let d = c.e.drafter_draft_one(TEST, r.anchor, k, vocab)?;
        let h = c.e.aux_rows(TEST);
        if h <= base {
            return Err(format!("({sub}): VACUOUS: the draft left the head at row {h} of {base}"));
        }
        // (a) its own draft with the first token wrong: the rewind drops drafted rows only.
        // (b) all of `g` accepted, none of it claimed as the head's own: the rewind cuts
        // committed rows.
        let (drafts, head_valid, acc) = if sub == 'a' {
            let mut own = d.drafts.clone();
            own[0] = (r.g[0] + 1) % vocab as u32;
            let n = own.len();
            (own, n, 0)
        } else {
            (r.g[..k].to_vec(), 0, k)
        };
        let keep = base + acc.min(head_valid);
        let want = (h > keep && h <= base + acc) as usize;
        c.e.reset_spec_timing();
        let s = c.verify(TEST, r.anchor, drafts, head_valid, None).map_err(ctx)?;
        expect(&s, acc, &r.g[..acc + 1]).map_err(ctx)?;
        expect_len(c, TEST, base + acc + 1).map_err(ctx)?;
        c.head_in_step(TEST).map_err(ctx)?;
        let got = c.e.spec_timing().map_or(0, |t| t.head_rewinds);
        if got != want || h <= keep {
            return Err(format!("({sub}): head_rewinds {got}, expected {want} (head at {h}, kept {keep})"));
        }
        counted += got;
        c.continues(TEST, r, acc).map_err(ctx)?;
        // the next draft is the one of a slot that committed the same tokens by plain decoding
        let next = r.g[acc + AFTER];
        let here = c.e.drafter_draft_one(TEST, next, k, vocab)?;
        c.start(REF, p)?;
        c.plain(REF, r.anchor, acc + 1 + AFTER)?;
        let there = c.e.drafter_draft_one(REF, next, k, vocab)?;
        if here.drafts != there.drafts {
            return Err(format!("({sub}): the head drafts {:?}, on the reference {:?}", here.drafts, there.drafts));
        }
    }
    if counted == 0 {
        return Err("head rewind: VACUOUS: no rewind cut committed rows".into());
    }
    Ok(format!("drafted rows dropped, then committed rows cut ({counted} counted); the next draft as without speculation"))
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    if args.len() != 2 {
        eprintln!("usage: verifycheck <model-dir> [--drafter dflash2 --drafter-dir <dir>]");
        std::process::exit(2);
    }
    let dir = Path::new(&args[1]);
    let cfg = ModelConfig::from_dir(dir).expect("config");
    let vocab = cfg.common.unpadded_vocab_size;
    // Inkling's trunk keeps the SWA ring; its window decides how long "wrapped" is
    let window = match &cfg.arch {
        tenyak_model::ArchConfig::Inkling2Loop(tc) => Some(tc.sliding_window_size),
        tenyak_model::ArchConfig::Qwen4Moe(_) => None,
        tenyak_model::ArchConfig::Qwen3Dense(_) => None,
    };
    let max_len = window.map_or(256, |w| w + SWA_RING_SLACK + 64);
    let opts = checkkit::options(dir, MAX_TOKENS, SLOTS, max_len, LOGITS_ROWS);
    let mut e = checkkit::build(opts).expect("engine");
    e.enable_planned_dflash().expect("dflash");
    let caps = e.drafter_caps();
    let k = caps.max_k;
    assert!(k >= 2, "verifycheck needs a drafter with max_k >= 2, got {k} ({})", caps.name);
    println!("verifycheck: {} drafter, K = {k}", caps.name);
    let mut c = Ctx { e, vocab, mtp: caps.needs_post_sync, failures: 0 };

    let len = 24;
    let p = prompt(3, len, vocab);
    let r = c.reference(&p, k + 2 + AFTER).expect("reference");

    let x = every_position(&mut c, &p, &r, k);
    c.report("every rejection position", x);
    let x = stops(&mut c, &p, &r, k);
    c.report("stop inside a draft", x);
    let x = multi(&mut c, len, k);
    c.report("multi-sequence", x);
    if let Some(w) = window {
        let x = ring(&mut c, w);
        c.report("SWA ring wrap", x);
    }
    let x = after_fork(&mut c, &p, &r, k);
    c.report("after a fork", x);
    if c.mtp {
        let x = head_rewind(&mut c, &p, &r, k);
        c.report("head rewind", x);
    }

    // negative control: the same check, held to a reference with one token changed
    let caught = (|| -> Result<bool, String> {
        c.start(TEST, &p)?;
        let s = c.verify(TEST, r.anchor, r.g[..k].to_vec(), 0, None)?;
        let mut wrong = r.g[..k + 1].to_vec();
        wrong[k / 2] = (wrong[k / 2] + 1) % vocab as u32;
        Ok(expect(&s, k, &wrong).is_err() && expect(&s, k, &r.g[..k + 1]).is_ok())
    })();
    let detected = caught == Ok(true);
    println!("negative control: one reference token changed -> {}", if detected { "detected" } else { "NOT DETECTED" });
    let ok = c.failures == 0 && detected;
    println!("verifycheck: {}", if ok { "PASS" } else { "FAIL" });
    std::process::exit(if ok { 0 } else { 1 });
}
