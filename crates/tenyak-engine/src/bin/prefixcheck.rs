//! Prefix-cache check: a request that resumes from a cached state computes
//! exactly what a cold run computes.
//!
//! A hit that resumes at `r` reuses the state the slot's earlier calls left
//! at `r`.  The cold reference is the same prompt on a cleared slot, with its
//! prefill forced to end a call at every position where the cached history's
//! calls ended up to `r` (`Scheduler::submit_split`); from `r` on both runs
//! are planned alike.  Every logits row a request samples from must then be
//! bit-identical (compared as a hash of the row's bits), and so must the
//! tokens.  It is not compared with a single-call cold prefill: other
//! chunking already rounds differently.
//!
//! Covered, on one slot unless said otherwise:
//!
//! * the same prompt twice: resumes `tail` tokens before its end, from the
//!   tail snapshot, and repeats the first run's rows bit for bit;
//! * multi-turn: the next prompt extends the previous one plus its reply,
//!   and resumes at the slot's live end;
//! * a prompt that diverges in the middle of the reply falls back to the
//!   end-of-prompt snapshot;
//! * a request cancelled mid-prefill leaves the slot holding exactly the
//!   tokens it fed, and the same prompt then resumes there;
//! * two conversations on two slots each resume on their own slot;
//! * an image prompt never resumes past its first placeholder row (two
//!   different images behind the same text), when the checkpoint has a
//!   vision tower;
//! * speculative decoding after hits (MTP k = 1 and 3, greedy and sampled;
//!   DFlash2 with `--drafter dflash2`) commits the same tokens as plain decoding.
//!
//! Across slots (the engine has 4):
//!
//! * a conversation that shares a system prompt with an earlier one resumes
//!   at the message boundary after it, its state copied from the earlier
//!   one's slot; its logits rows are bit-identical to the cold run split
//!   there, and so is the slot's whole state at the end (KV rows, pooled
//!   indexer keys, the MTP head's rows, the running state: `slot_digest`),
//!   with the MTP head drafting;
//! * 4 conversations sharing a system prompt, submitted together: the first
//!   prefills it, the other three wait for its snapshot and report it as
//!   cached;
//! * copying from a slot that is decoding (plain, MTP, DFlash2) gives that
//!   slot exactly the output it has when the copy is taken from an idle slot
//!   holding the same state, and the copy the same output too.
//!
//! * the snapshot pool under pressure (tiny model only: the policy is host-side
//!   bookkeeping): three conversations leave their prompt ends in a small pool
//!   and a fourth, long prompt owes ~20 snapshots in a row.  Under the default
//!   (tiered) policy each of the three still resumes at its prompt end after a
//!   re-render that cuts its reply (bit-identical to the cold run), the shared
//!   system block survives for a new conversation, and no protected snapshot
//!   is evicted; under plain LRU (the control) they do not;
//! * reply snapshots (`reply_every` K): a request that is still decoding takes a
//!   snapshot of its live end every K committed tokens (two kept).  A next turn
//!   submitted while it decodes resumes from the newest one, copied from the
//!   busy slot, bit-identical to the cold run split where the slot's calls
//!   ended (plain, MTP k = 1 and 3, DFlash2, DSpark); the decoding request
//!   itself produces what it produces alone (plain; the same tokens under
//!   speculation).  After the request is stopped, a next turn that diverges
//!   from its live end resumes from a holder's reply snapshot (in place, or
//!   copied into an empty slot that loses fewer cached tokens).
//!
//! Negative controls: a resume that skips the restore, one that restores all
//! but the DeltaNet recurrences, and one that restores another snapshot must
//! each make a snapshot hit differ from its cold reference; a copy that
//! leaves out the KV rows, the pooled indexer keys or the MTP head's rows
//! (NaN-filled in the target) must make the copied slot's state differ.
//!
//! ```text
//! tools/gpu ./target/release/prefixcheck tools/oracle/tiny-model-mtp
//! tools/gpu ./target/release/prefixcheck models/qwen4-35b-a3b --drafter dflash2 --drafter-dir models/dflash2
//! ```

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};

use tenyak_engine::checkkit;
use tenyak_engine::options::EngineOptions;
use tenyak_engine::runner::ImageInput;
use tenyak_engine::prefix::{Admission, CachePoint, CopyFault, EvictPolicy, Fault, IdentityTweak, PrefixCache, PrefixConfig, RestoreFault, REPLY_KEEP};
use tenyak_engine::prefixstore::{StoreFault, BLOCK};
use tenyak_engine::scheduler::{FinishReason, RequestHooks, SPEC_MAX_ROWS};
use tenyak_engine::{Engine, KvDtype, Scheduler};
use tenyak_model::ModelConfig;

/// What one request produced.
#[derive(Clone, Debug, Default, PartialEq)]
struct Out {
    tokens: Vec<u32>,
    /// FNV-1a of the bits of every logits row the request sampled from.
    hashes: Vec<u64>,
    cached: usize,
}

struct Rec {
    out: Rc<RefCell<Out>>,
    /// Seeded temperature sampling instead of greedy.
    seed: Option<u64>,
}

fn fnv(row: &[f32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for x in row {
        for b in x.to_bits().to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

impl RequestHooks for Rec {
    fn sample(&mut self, row: &mut [f32]) -> u32 {
        self.out.borrow_mut().hashes.push(fnv(row));
        let Some(state) = self.seed.as_mut() else {
            return tenyak_engine::pick::argmax(row);
        };
        let m = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0f64;
        for x in row.iter_mut() {
            *x = ((*x - m) / 1.2).exp();
            sum += *x as f64;
        }
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        let u = (*state >> 11) as f64 / (1u64 << 53) as f64 * sum;
        let mut acc = 0f64;
        for (i, x) in row.iter().enumerate() {
            acc += *x as f64;
            if acc >= u {
                return i as u32;
            }
        }
        (row.len() - 1) as u32
    }
    fn on_token(&mut self, t: u32) -> bool {
        self.out.borrow_mut().tokens.push(t);
        false
    }
    fn on_finish(&mut self, _tokens: &[u32], _reason: FinishReason) {}
    fn on_admit(&mut self, cached: usize) {
        self.out.borrow_mut().cached = cached;
    }
}

#[derive(Clone)]
struct Req {
    tokens: Vec<u32>,
    max_new: usize,
    images: Vec<ImageInput>,
    /// Message boundaries, as the chat encoder would pass them.
    points: Vec<usize>,
}

fn req(tokens: Vec<u32>, max_new: usize) -> Req {
    Req { tokens, max_new, images: Vec::new(), points: Vec::new() }
}

/// One request of a scenario: what it asked, what it got, how it was
/// admitted, and the call ends of the history it resumed (for its cold
/// reference).
struct Step {
    name: &'static str,
    req: Req,
    out: Out,
    adm: Admission,
    splits: Vec<usize>,
}

/// The engine is handed from scheduler to scheduler (the real model fits once).
struct Ctx {
    eng: Option<Engine>,
    budget: usize,
    chunk: usize,
    pcfg: PrefixConfig,
    image_token: Option<u64>,
    sampled: bool,
    /// Ids a synthetic tiny-model reply must never sample: EOS would end the
    /// request early and an image placeholder would end every prefix match.
    ban: Rc<Vec<usize>>,
}

impl Ctx {
    fn sched(&mut self, spec: usize, fault: Fault) -> Scheduler {
        let cfg = self.pcfg.clone();
        self.sched_cfg(spec, fault, cfg)
    }
    fn sched_cfg(&mut self, spec: usize, fault: Fault, pcfg: PrefixConfig) -> Scheduler {
        let mut sc = Scheduler::new(self.eng.take().expect("engine"), self.budget, self.chunk).expect("scheduler");
        sc.set_speculative(spec);
        sc.enable_prefix_cache(pcfg).expect("prefix cache");
        let pc = sc.prefix_cache_mut().unwrap();
        pc.set_record(true);
        pc.set_fault(fault);
        sc
    }
    fn put(&mut self, sc: Scheduler) {
        self.eng = Some(sc.into_engine());
    }
    fn hooks(&self, out: &Rc<RefCell<Out>>) -> Box<dyn RequestHooks> {
        let rec = Rec { out: out.clone(), seed: self.sampled.then_some(0x9E3779B97F4A7C15) };
        if self.ban.is_empty() {
            Box::new(rec)
        } else {
            Box::new(MaskRec { rec, ban: self.ban.clone() })
        }
    }

    /// Submit `r` and run it to the end on `sc`.
    fn run(&self, sc: &mut Scheduler, name: &'static str, r: &Req) -> Step {
        let out = Rc::new(RefCell::new(Out::default()));
        self.submit(sc, r, &out);
        while !sc.is_idle() {
            sc.step().expect("step");
        }
        let adm = sc.take_admissions().pop().expect("an admission").1;
        let splits = adm.splits.clone();
        let out = out.borrow().clone();
        Step { name, req: r.clone(), out, adm, splits }
    }

    fn submit(&self, sc: &mut Scheduler, r: &Req, out: &Rc<RefCell<Out>>) -> u64 {
        let images = r.images.clone();
        let tok = if images.is_empty() { None } else { self.image_token };
        sc.submit_with(r.tokens.clone(), r.max_new, images, tok, r.points.clone(), Some(self.hooks(out))).expect("submit")
    }

    /// The cold reference of `st`: the same prompt on a cleared slot, its
    /// calls ending where the resumed history's did.
    fn cold(&mut self, st: &Step) -> Out {
        self.cold_spec(st, 0).0
    }

    /// [`Ctx::cold`] with speculation `spec`, and the slot's state at the end.
    fn cold_spec(&mut self, st: &Step, spec: usize) -> (Out, Vec<(&'static str, u64)>) {
        let mut sc = self.sched(spec, Fault::None);
        let out = Rc::new(RefCell::new(Out::default()));
        let tok = if st.req.images.is_empty() { None } else { self.image_token };
        let mut splits = st.splits.clone();
        splits.push(st.adm.cached);
        sc.submit_split(st.req.tokens.clone(), st.req.max_new, st.req.images.clone(), tok, splits, Some(self.hooks(&out)))
            .expect("submit");
        while !sc.is_idle() {
            sc.step().expect("step");
        }
        let adm = sc.take_admissions().pop().expect("an admission").1;
        assert_eq!(adm.cached, 0, "a cold reference must not resume");
        let digest = sc.engine().slot_digest(adm.slot).expect("digest");
        self.put(sc);
        let o = out.borrow().clone();
        (o, digest)
    }
}

struct Prompts {
    p1: Vec<u32>,
    x: Vec<u32>,
    y: Vec<u32>,
    z: Vec<u32>,
    m: usize,
}

/// The one-slot conversation: same prompt twice, extend, diverge, cancel
/// mid-prefill, resume.  Returns the steps (the cancelled request has none)
/// and the speculative steps run and drafts accepted.
fn conversation(ctx: &mut Ctx, spec: usize, fault: Fault, p: &Prompts, cancel_check: &mut Vec<String>) -> (Vec<Step>, (u64, u64)) {
    let mut sc = ctx.sched(spec, fault);
    let mut steps = Vec::new();
    let r1 = ctx.run(&mut sc, "first prompt", &req(p.p1.clone(), p.m));
    let r2 = ctx.run(&mut sc, "same prompt again", &req(p.p1.clone(), p.m));
    // multi-turn: the previous prompt, its whole reply, and a new message
    let mut p2 = p.p1.clone();
    p2.extend(&r2.out.tokens);
    p2.extend(&p.x);
    let r3 = ctx.run(&mut sc, "next turn", &req(p2, p.m));
    // the reply re-rendered differently from its middle on
    let mut p3 = p.p1.clone();
    p3.extend(&r2.out.tokens[..(r2.out.tokens.len() / 2).max(1)]);
    p3.extend(&p.y);
    let r4 = ctx.run(&mut sc, "diverges mid-reply", &req(p3.clone(), p.m));
    steps.extend([r1, r2, r3, r4]);
    if fault != Fault::None {
        let st = sc.spec_stats();
        ctx.put(sc);
        return (steps, st);
    }

    // cancel mid-prefill: the slot keeps exactly what was fed
    let mut p4 = p3.clone();
    p4.extend(&r_tokens(&steps[3]));
    p4.extend(&p.z);
    let out = Rc::new(RefCell::new(Out::default()));
    let id = ctx.submit(&mut sc, &req(p4.clone(), p.m), &out);
    sc.step().expect("step");
    sc.step().expect("step");
    let adm = sc.take_admissions().pop().expect("admission").1;
    sc.cancel(id);
    while !sc.is_idle() {
        sc.step().expect("step");
    }
    let e = sc.prefix_cache().unwrap().entry(adm.slot).unwrap();
    let held = sc.engine().seq_len(adm.slot);
    let fed_ok = e.valid && e.tokens.len() == held && e.tokens[..] == p4[..held] && held > adm.cached && held < p4.len();
    cancel_check.push(format!(
        "cancelled mid-prefill after {held} of {} tokens (resumed at {}): slot holds {} tokens, {}",
        p4.len(),
        adm.cached,
        e.tokens.len(),
        if fed_ok { "equal to the fed prompt prefix" } else { "NOT the fed tokens" }
    ));
    if !fed_ok {
        cancel_check.push("FAIL".into());
    }
    let r6 = ctx.run(&mut sc, "same prompt after a cancel", &req(p4, p.m));
    steps.push(r6);
    let st = sc.spec_stats();
    ctx.put(sc);
    (steps, st)
}

/// Conversations that share a system prompt: `sys`, then `mk` (the token a
/// message starts with), then a user message; the encoder's boundary is at
/// the end of `sys`.
struct Shared {
    sys: Vec<u32>,
    mk: u32,
    users: Vec<Vec<u32>>,
    m: usize,
}

impl Shared {
    fn conv(&self, i: usize) -> Req {
        let mut t = self.sys.clone();
        t.push(self.mk);
        t.extend(&self.users[i]);
        Req { tokens: t, max_new: self.m, images: Vec::new(), points: vec![self.sys.len()] }
    }
}

/// Conversation 1, then conversation 2 sharing its system prompt; returns
/// both and the state of conversation 2's slot at the end.
fn shared_system(ctx: &mut Ctx, sh: &Shared, spec: usize, fault: Fault) -> (Step, Step, Vec<(&'static str, u64)>) {
    let mut sc = ctx.sched(spec, fault);
    let r1 = ctx.run(&mut sc, "conversation 1", &sh.conv(0));
    let r2 = ctx.run(&mut sc, "conversation 2, same system prompt", &sh.conv(1));
    let d2 = sc.engine().slot_digest(r2.adm.slot).expect("digest");
    ctx.put(sc);
    (r1, r2, d2)
}

/// Two conversations leave the system prompt's snapshot in two slots; a
/// third (A) decodes while a fourth (B) is admitted and copies the system
/// prompt from A's slot (`prefer_busy`) or from an idle one.  Returns A's and
/// B's outputs and B's admission.
fn busy_copy(ctx: &mut Ctx, sh: &Shared, spec: usize, prefer_busy: bool) -> (Out, Out, Admission, Admission) {
    let mut sc = ctx.sched(spec, Fault::None);
    sc.prefix_cache_mut().unwrap().set_prefer_busy(prefer_busy);
    ctx.run(&mut sc, "holder 1", &sh.conv(0));
    ctx.run(&mut sc, "holder 2", &sh.conv(1));
    let (oa, ob) = (Rc::new(RefCell::new(Out::default())), Rc::new(RefCell::new(Out::default())));
    let mut a = sh.conv(2);
    a.max_new = 3 * sh.m;
    ctx.submit(&mut sc, &a, &oa);
    let mut guard = 0;
    while oa.borrow().tokens.len() < 3 {
        sc.step().expect("step");
        guard += 1;
        assert!(guard < 10_000, "A never decoded");
    }
    ctx.submit(&mut sc, &sh.conv(3), &ob);
    while !sc.is_idle() {
        sc.step().expect("step");
    }
    let mut adms = sc.take_admissions();
    adms.sort_by_key(|x| x.0);
    ctx.put(sc);
    let n = adms.len();
    let (oa, ob) = (oa.borrow().clone(), ob.borrow().clone());
    (oa, ob, adms[n - 2].1.clone(), adms[n - 1].1.clone())
}

fn busy_copy_check(ctx: &mut Ctx, sh: &Shared, spec: usize, name: &str, fail: &mut dyn FnMut(String)) {
    let (a1, b1, aa, ab1) = busy_copy(ctx, sh, spec, true);
    let (a2, b2, _, ab2) = busy_copy(ctx, sh, spec, false);
    let busy_ok = ab1.copied && ab1.from_busy && ab1.from == aa.slot && ab1.cached == sh.sys.len();
    let idle_ok = ab2.copied && !ab2.from_busy && ab2.cached == sh.sys.len();
    let same_a = a1 == a2 && !a1.tokens.is_empty();
    let same_b = b1.tokens == b2.tokens && b1.hashes == b2.hashes;
    println!(
        "{name}: B copied {} tokens from busy slot {} (A decoding, {} of {} tokens out) vs from idle slot {}: A's {} rows {}, B's {}",
        ab1.cached,
        ab1.from,
        3,
        a1.tokens.len(),
        ab2.from,
        a1.hashes.len(),
        if same_a { "identical" } else { "DIFFER" },
        if same_b { "identical" } else { "DIFFER" }
    );
    if !busy_ok || !idle_ok {
        fail(format!("{name}: the copies were not taken from a busy and an idle slot ({ab1:?} / {ab2:?})"));
    }
    if !same_a || !same_b {
        fail(format!("{name}: copying from a decoding slot changed an output"));
    }
}

/// Issue 14: a slot holding one conversation's deep state is taken, in
/// place, by a request that can only resume at the boundary they share.
/// Without a store the deeper state is discarded (and counted); with one it
/// is stored first and the conversation's next turn resumes from the store
/// at its live end.  Returns the admission that took the slot, the prefix
/// cache's totals, and the next turn's admission.
fn shallow_resume(ctx: &mut Ctx, sh: &Shared, store_bytes: usize, new_msg: &[u32], busy_users: &[Vec<u32>]) -> (Admission, tenyak_engine::prefix::PrefixStats, Admission, Admission) {
    let pcfg = PrefixConfig { store_bytes, ..ctx.pcfg.clone() };
    let mut sc = ctx.sched_cfg(0, Fault::None, pcfg);
    // conversation X leaves its live end in a slot
    let x = ctx.run(&mut sc, "holder", &sh.conv(0));
    // three more requests keep every other slot busy, so the next admission
    // has only X's slot to take
    let mut busy = Vec::new();
    for u in busy_users {
        let out = Rc::new(RefCell::new(Out::default()));
        let mut t = sh.sys.clone();
        t.push(sh.mk);
        t.extend(u);
        busy.push((ctx.submit(&mut sc, &req(t, 8 * sh.m), &out), out));
    }
    for _ in 0..100_000 {
        sc.step().expect("step");
        if busy.iter().all(|(id, _)| sc.output(*id).is_some_and(|o| !o.is_empty())) {
            break;
        }
    }
    // Y shares only the system prompt with X
    let out_y = Rc::new(RefCell::new(Out::default()));
    let y = ctx.submit(&mut sc, &sh.conv(1), &out_y);
    let mut adm_y = None;
    for _ in 0..100_000 {
        sc.step().expect("step");
        if let Some(a) = sc.take_admissions().into_iter().find(|(id, _)| *id == y).map(|(_, a)| a) {
            adm_y = Some(a);
            break;
        }
        if !sc.is_active(y) {
            break;
        }
    }
    let adm_y = adm_y.expect("Y is admitted");
    while !sc.is_idle() {
        sc.step().expect("step");
    }
    let stats = sc.prefix_cache().expect("prefix cache").stats();
    // Y's next turn, while its slot is still its own: a live-end hit, which
    // discards nothing (the previous admission's `lost` must not leak into it)
    let mut next_y = sh.conv(1).tokens;
    next_y.extend(out_y.borrow().tokens.iter().copied());
    next_y.extend_from_slice(new_msg);
    let r = ctx.run(&mut sc, "taker, next turn", &req(next_y, sh.m));
    let adm_y2 = r.adm;
    // X's next turn: its prompt, its reply, a new message
    let mut next = sh.conv(0).tokens;
    next.extend(x.out.tokens.iter().copied());
    next.extend_from_slice(new_msg);
    let r = ctx.run(&mut sc, "holder, next turn", &req(next, sh.m));
    let adm_x2 = r.adm;
    ctx.put(sc);
    (adm_y, stats, adm_x2, adm_y2)
}

/// More conversations than slots, with the prefix store: `n` conversations
/// take a first turn each (the engine has 4 slots, so the earliest ones are
/// stored when later ones take their slots), then `second` of them a second
/// turn (their prompt, reply and a new message), then `third` of them a
/// third turn that diverges in the middle of the second reply.  Returns
/// every step, and each step's slot state at its end.
#[allow(clippy::too_many_arguments)]
/// A tiny model's store budget covers `n` conversations, each holding its
/// live end and up to the default checkpoints, in whole arena blocks, plus a
/// block of rows each.  A snapshot that does not divide the arena block (a
/// larger model, or one with a bigger running state) therefore gets the
/// budget its own geometry needs instead of a fixed 96 MiB.
fn tiny_store_budget(ctx: &Ctx, n: usize) -> usize {
    let snap = ctx.eng.as_ref().expect("engine").prefix_snapshot_bytes();
    let block = tenyak_engine::prefixstore::BLOCK;
    let snap_blocks = snap.div_ceil(block).max(1) * block;
    let pts = 1 + tenyak_engine::prefix::DEFAULT_CHECKPOINTS;
    (96usize << 20).max(n * (pts * snap_blocks + block))
}

fn store_scenario(
    ctx: &mut Ctx,
    convs: &[Vec<u32>],
    msgs: &[Vec<u32>],
    second: usize,
    third: usize,
    spec: usize,
    fault: Fault,
    store_bytes: usize,
    m: usize,
) -> (Vec<Step>, Vec<Vec<(&'static str, u64)>>, tenyak_engine::prefixstore::StoreStats, u64) {
    let cfg = PrefixConfig { store_bytes, ..ctx.pcfg.clone() };
    let mut sc = ctx.sched_cfg(spec, fault, cfg);
    let mut steps = Vec::new();
    let mut digests = Vec::new();
    let mut run = |ctx: &Ctx, sc: &mut Scheduler, name: &'static str, r: Req| {
        let st = ctx.run(sc, name, &r);
        digests.push(sc.engine().slot_digest(st.adm.slot).expect("digest"));
        st
    };
    let mut t1 = Vec::new();
    for c in convs {
        t1.push(run(ctx, &mut sc, "store: turn 1", req(c.clone(), m)));
    }
    let mut t2 = Vec::new();
    for (i, c) in convs.iter().enumerate().take(second) {
        let mut p = c.clone();
        p.extend(&t1[i].out.tokens);
        p.extend(&msgs[i]);
        t2.push(run(ctx, &mut sc, "store: turn 2", req(p, m)));
    }
    let mut t3 = Vec::new();
    for i in 0..third {
        let mut p = t2[i].req.tokens.clone();
        let r2 = &t2[i].out.tokens;
        p.extend(&r2[..(r2.len() / 2).max(1)]);
        p.extend(&msgs[(i + 3) % msgs.len()]);
        t3.push(run(ctx, &mut sc, "store: turn 3, diverging mid-reply", req(p, m)));
    }
    let stats = sc.prefix_cache().unwrap().store_stats().unwrap_or_default();
    let evicted = sc.kv_counts().evictions;
    ctx.put(sc);
    steps.extend(t1);
    steps.extend(t2);
    steps.extend(t3);
    (steps, digests, stats, evicted)
}

/// [`Rec`] with the ids in `ban` masked before sampling, so a reply of the
/// random tiny model never ends (an end-of-sequence id) or holds a vision
/// placeholder (which ends every match).
struct MaskRec {
    rec: Rec,
    ban: Rc<Vec<usize>>,
}

impl RequestHooks for MaskRec {
    fn sample(&mut self, row: &mut [f32]) -> u32 {
        for &b in self.ban.iter() {
            if let Some(x) = row.get_mut(b) {
                *x = f32::NEG_INFINITY;
            }
        }
        self.rec.sample(row)
    }
    fn on_token(&mut self, t: u32) -> bool {
        self.rec.on_token(t)
    }
    fn on_finish(&mut self, tokens: &[u32], reason: FinishReason) {
        self.rec.on_finish(tokens, reason)
    }
    fn on_admit(&mut self, cached: usize) {
        self.rec.on_admit(cached)
    }
}

/// What the pool-pressure scenario needs: a system block `s` (cut at its end,
/// then the message marker `mk`), three conversations' user messages, a long
/// prompt `l`, their next messages and a fourth conversation's.
struct PoolPrompts {
    s: Vec<u32>,
    mk: u32,
    users: Vec<Vec<u32>>,
    l: Vec<u32>,
    next: Vec<Vec<u32>>,
    m: usize,
}

struct PoolOut {
    /// The three conversations' next turns, the new conversation's turn.
    turns: Vec<Step>,
    stats: tenyak_engine::prefix::PrefixStats,
    /// `check_invariants` failures, with the request they followed.
    invariants: Vec<String>,
}

/// Three conversations share a system block and leave their prompt ends in a
/// pool of 8 snapshots on 4 slots; a long prompt then owes ~20 snapshots in
/// one prefill.  Then each conversation's next turn (its reply cut in half:
/// a re-render that differs, so the live end does not match and the prompt
/// end is what resumes) and a new conversation on the same system block.
fn pool_pressure(ctx: &mut Ctx, pp: &PoolPrompts, policy: EvictPolicy) -> PoolOut {
    // 2 snapshots per slot, with reply snapshots off
    let pcfg = PrefixConfig { checkpoints: 2, min_spacing: 16, min_split: 8, reply_every: 0, ..ctx.pcfg.clone() };
    let mut sc = ctx.sched_cfg(0, Fault::None, pcfg);
    sc.prefix_cache_mut().unwrap().set_evict_policy(policy);
    let mut invariants = Vec::new();
    let mut check = |sc: &Scheduler, what: &str| {
        if let Err(e) = sc.check_invariants() {
            invariants.push(format!("after {what}: {e}"));
        }
    };
    let conv = |i: usize| -> Req {
        let mut t = pp.s.clone();
        t.push(pp.mk);
        t.extend(&pp.users[i]);
        Req { tokens: t, max_new: pp.m, images: Vec::new(), points: vec![pp.s.len()] }
    };
    let mut firsts = Vec::new();
    for i in 0..3 {
        let st = ctx.run(&mut sc, "pool: conversation", &conv(i));
        check(&sc, "a first turn");
        firsts.push(st);
    }
    // the long prompt: the system block, a boundary every 16 tokens, ~20 snapshots
    let mut l = pp.s.clone();
    l.push(pp.mk);
    l.extend(&pp.l);
    let points: Vec<usize> = (0..).map(|j| pp.s.len() + 16 * j).take_while(|&c| c < l.len() - 8).collect();
    ctx.run(&mut sc, "pool: long prompt", &Req { tokens: l, max_new: 2, images: Vec::new(), points });
    check(&sc, "the long prompt");
    let mut turns = Vec::new();
    for (i, f) in firsts.iter().enumerate() {
        let mut t = f.req.tokens.clone();
        t.extend(&f.out.tokens[..(f.out.tokens.len() / 2).max(1)]);
        t.extend(&pp.next[i]);
        turns.push(ctx.run(&mut sc, "pool: next turn, reply cut", &req(t, pp.m)));
        check(&sc, "a next turn");
    }
    // a new conversation on the same system block
    let mut t = pp.s.clone();
    t.push(pp.mk);
    t.extend(&pp.users[3]);
    turns.push(ctx.run(&mut sc, "pool: new conversation", &Req { tokens: t, max_new: pp.m, images: Vec::new(), points: vec![pp.s.len()] }));
    check(&sc, "the new conversation");
    let stats = sc.prefix_cache().unwrap().stats();
    ctx.put(sc);
    PoolOut { turns, stats, invariants }
}

/// Prompts of the reply-snapshot scenario.
struct ReplyPrompts {
    /// The history prompt.
    q: Vec<u32>,
    y: Vec<u32>,
    z: Vec<u32>,
    /// Reply snapshot interval, and the reply length of B and the one
    /// after the stop.
    k: usize,
    m: usize,
    /// Ids a reply must never sample.
    ban: Rc<Vec<usize>>,
}

/// What [`reply_run`] saw.
struct ReplyRun {
    /// A (cancelled) and B.
    a: Out,
    b: Step,
    adm_a: Admission,
    /// `Reply` positions in A's slot when B was admitted, most replies ever
    /// held by it, and `reply_snapshots` at B's admission.
    replies_at_b: Vec<usize>,
    max_replies: usize,
    snaps_at_b: u64,
    /// B's slot at its end (digest) and the invariant failures.
    digest: Vec<(&'static str, u64)>,
    invariants: Vec<String>,
    /// 5c: the next turn after A was stopped, its slot being A's.
    after_stop: Option<Step>,
}

/// A decodes `Q` and takes a reply snapshot every `k` tokens; when it has
/// emitted `g = 3.5 k` tokens, B (`Q`, `A`'s first `g` tokens, `y`) is
/// submitted.  The step that admits B copies A's slot (A decoding: a decode-only
/// step) and A is then cancelled, so B prefills and decodes alone, in the same
/// calls as its cold reference.  `stop`: afterwards a turn that cuts A's reply
/// at 2.5 k resumes from a holder's reply snapshot (A's slot, in place or copied
/// out, or B's, which copied the same one).
fn reply_run(ctx: &mut Ctx, rp: &ReplyPrompts, spec: usize, fault: Fault, stop: bool) -> ReplyRun {
    let k = rp.k;
    let g = 3 * k + k / 2;
    let pcfg = PrefixConfig { reply_every: k, ..ctx.pcfg.clone() };
    let mut sc = ctx.sched_cfg(spec, fault, pcfg);
    let mut invariants = Vec::new();
    let mut adms: Vec<(u64, Admission)> = Vec::new();
    let oa = Rc::new(RefCell::new(Out::default()));
    let masked = |out: &Rc<RefCell<Out>>| -> Box<dyn RequestHooks> {
        Box::new(MaskRec { rec: Rec { out: out.clone(), seed: None }, ban: rp.ban.clone() })
    };
    let id_a = sc.submit_with(rp.q.clone(), g + 24, Vec::new(), None, Vec::new(), Some(masked(&oa))).expect("submit");
    let mut max_replies = 0usize;
    let mut slot_a = None;
    let mut guard = 0;
    while oa.borrow().tokens.len() < g {
        sc.step().expect("step");
        adms.extend(sc.take_admissions());
        if slot_a.is_none() {
            slot_a = adms.iter().find(|a| a.0 == id_a).map(|a| a.1.slot);
        }
        if let Some(sl) = slot_a {
            let e = sc.prefix_cache().unwrap().entry(sl).unwrap();
            max_replies = max_replies.max(e.snapshots.iter().filter(|x| x.1 == CachePoint::Reply).count());
        }
        guard += 1;
        assert!(guard < 10_000, "A never reached {g} tokens");
    }
    let slot_a = slot_a.expect("A was admitted");
    let a_tokens = oa.borrow().tokens.clone();
    let mut tb = rp.q.clone();
    tb.extend(&a_tokens[..g]);
    tb.extend(&rp.y);
    let b_req = req(tb, rp.m);
    let ob = Rc::new(RefCell::new(Out::default()));
    let id_b = ctx.submit(&mut sc, &b_req, &ob);
    sc.step().expect("step");
    adms.extend(sc.take_admissions());
    if let Err(e) = sc.check_invariants() {
        invariants.push(format!("after B's admission: {e}"));
    }
    let snaps_at_b = sc.prefix_cache().unwrap().stats().reply_snapshots;
    let replies_at_b: Vec<usize> =
        sc.prefix_cache().unwrap().entry(slot_a).unwrap().snapshots.iter().filter(|x| x.1 == CachePoint::Reply).map(|x| x.0).collect();
    sc.cancel(id_a);
    while !sc.is_idle() {
        sc.step().expect("step");
    }
    adms.extend(sc.take_admissions());
    if let Err(e) = sc.check_invariants() {
        invariants.push(format!("after B: {e}"));
    }
    let adm_a = adms.iter().find(|a| a.0 == id_a).expect("A's admission").1.clone();
    let adm_b = adms.iter().find(|a| a.0 == id_b).expect("B's admission").1.clone();
    let digest = sc.engine().slot_digest(adm_b.slot).expect("digest");
    let splits = adm_b.splits.clone();
    let b = Step { name: "reply: B, submitted while A decodes", req: b_req, out: ob.borrow().clone(), adm: adm_b, splits };
    let a = oa.borrow().clone();
    let after_stop = stop.then(|| {
        // a re-render that cut A's reply at 2.5 k: A's live end does not match
        let mut t = rp.q.clone();
        t.extend(&a_tokens[..2 * k + k / 2]);
        t.extend(&rp.z);
        let st = ctx.run(&mut sc, "reply: next turn after A was stopped", &req(t, rp.m));
        if let Err(e) = sc.check_invariants() {
            invariants.push(format!("after the turn after the stop: {e}"));
        }
        st
    });
    ctx.put(sc);
    ReplyRun { a, b, adm_a, replies_at_b, max_replies, snaps_at_b, digest, invariants, after_stop }
}

/// A decoding request's reply snapshots: see [`reply_run`].  `spec` 0 is plain
/// decoding (exact positions, A against A alone, the stop turn); the others
/// compare tokens and rows of B with its cold run, and the head's rows only
/// at plain and MTP k = 1 (k >= 2 drafts write rows the trunk does not rebuild,
/// which costs acceptance, not output).  Returns A's output, B's step and B's
/// cold reference (the controls reuse them).
#[allow(clippy::too_many_arguments)]
fn reply_check(
    ctx: &mut Ctx,
    rp: &ReplyPrompts,
    spec: usize,
    name: &str,
    plain_a: Option<&Out>,
    digest_too: bool,
    want_head: bool,
    fail: &mut dyn FnMut(String),
) -> (Out, Step, Out) {
    let k = rp.k;
    let ql = rp.q.len();
    let g = 3 * k + k / 2;
    let plain = spec == 0;
    let r = reply_run(ctx, rp, spec, Fault::None, plain);
    let b = &r.b;
    let a = &b.adm;
    let (cold, dc) = ctx.cold_spec(b, spec);
    let same = cold.hashes == b.out.hashes && cold.tokens == b.out.tokens && !b.out.hashes.is_empty();
    // The state at the end, part by part (the drafter's too: its indexer tail
    // is hashed over its live entries, see `MtpHead::digest_parts`).
    let diff: Vec<&str> = if digest_too {
        r.digest.iter().zip(&dc).filter(|(x, y)| x.1 != y.1).map(|(x, _)| x.0).collect()
    } else {
        Vec::new()
    };
    println!(
        "{name} reply snapshots: B resumed at Q+{} ({}), copied from busy slot {} (A decoding, {} tokens out); A holds replies at {:?}, {} snapshots taken; {} logits rows {} the cold run split alike{}",
        a.cached.saturating_sub(ql),
        a.source.map_or("miss", |s| s.as_str()),
        a.from,
        r.a.tokens.len(),
        r.replies_at_b.iter().map(|p| p - ql).collect::<Vec<_>>(),
        r.snaps_at_b,
        b.out.hashes.len(),
        if same { "bit-identical to" } else { "DIFFER from" },
        if digest_too {
            if !diff.is_empty() {
                format!(", state DIFFERS in {diff:?}")
            } else {
                ", state at the end identical (every part)".to_string()
            }
        } else {
            String::new()
        }
    );
    let mut ok = a.source == Some(CachePoint::Reply)
        && a.from_busy
        && a.copied
        && a.from == r.adm_a.slot
        && a.cached > ql
        && a.cached <= ql + g
        && r.max_replies <= REPLY_KEEP
        && !r.replies_at_b.is_empty()
        && (a.head || !want_head);
    if plain {
        // exact positions: replies at K, 2K, 3K (the first rolled off)
        ok &= a.cached == ql + 3 * k && r.snaps_at_b == 3 && r.replies_at_b == vec![ql + 2 * k, ql + 3 * k];
    }
    if !ok {
        fail(format!(
            "{name}: reply resume wrong: cached {} (Q {ql}) source {:?} from_busy {} copied {} from {} (A slot {}), A held at most {} replies ({:?}), {} snapshots",
            a.cached, a.source, a.from_busy, a.copied, a.from, r.adm_a.slot, r.max_replies, r.replies_at_b, r.snaps_at_b
        ));
    }
    if !same || !diff.is_empty() {
        fail(format!("{name}: a reply-snapshot hit differs from its cold reference"));
    }
    for e in &r.invariants {
        fail(format!("{name}: invariants {e}"));
    }
    if let Some(pa) = plain_a {
        let n = r.a.tokens.len().min(pa.tokens.len());
        if r.a.tokens[..n] != pa.tokens[..n] || n <= g {
            fail(format!("{name}: A's tokens differ from plain decoding's"));
        }
    }
    if let Some(st) = &r.after_stop {
        // A's slot held replies at 2K and 3K; the turn cuts A's reply at 2.5 K.
        // The state comes from a holder: A's slot (in place, or copied out when
        // an empty slot would lose less than A's slot, which holds 7 tokens past
        // the resume point) or B's, which copied the same snapshot
        let ok = st.adm.source == Some(CachePoint::Reply)
            && st.adm.cached == ql + 2 * k
            && (st.adm.from == r.adm_a.slot || st.adm.from == r.b.adm.slot);
        let cold = ctx.cold(st);
        let same = cold.hashes == st.out.hashes && cold.tokens == st.out.tokens && !st.out.hashes.is_empty();
        println!(
            "{name} reply snapshots, after A was stopped: next turn (A's reply cut at Q+{}) resumed at Q+{} ({}, {} slot {} into slot {}), {} logits rows {} the cold run",
            2 * k + k / 2,
            st.adm.cached.saturating_sub(ql),
            st.adm.source.map_or("miss", |s| s.as_str()),
            if st.adm.copied { "copied from" } else { "in place, from" },
            st.adm.from,
            st.adm.slot,
            st.out.hashes.len(),
            if same { "bit-identical to" } else { "DIFFER from" }
        );
        if !ok || !same {
            fail(format!("{name}: the turn after a stop did not resume from a reply snapshot of a holder, or differs ({:?})", st.adm));
        }
        // A alone, with reply snapshots off, and as long as A ran: the same rows
        let mut sc = ctx.sched(0, Fault::None);
        let oa = Rc::new(RefCell::new(Out::default()));
        let hooks: Box<dyn RequestHooks> = Box::new(MaskRec { rec: Rec { out: oa.clone(), seed: None }, ban: rp.ban.clone() });
        sc.submit_with(rp.q.clone(), r.a.tokens.len(), Vec::new(), None, Vec::new(), Some(hooks)).expect("submit");
        while !sc.is_idle() {
            sc.step().expect("step");
        }
        ctx.put(sc);
        let alone = oa.borrow().clone();
        let same_a = alone.tokens == r.a.tokens && alone.hashes == r.a.hashes;
        println!(
            "{name} reply snapshots: A ({} rows) {} A alone with reply snapshots off",
            r.a.hashes.len(),
            if same_a { "identical to" } else { "DIFFERS from" }
        );
        if !same_a {
            fail(format!("{name}: taking reply snapshots changed A's output"));
        }
    }
    (r.a, clone_step(&r.b), cold)
}

/// Negative controls of [`reply_check`]: a restore that skips the recurrent
/// state, or restores another snapshot, must make B differ from its cold run.
fn reply_controls(ctx: &mut Ctx, rp: &ReplyPrompts, good: &Step, cold: &Out, fail: &mut dyn FnMut(String)) {
    for fault in [Fault::SkipRecurrent, Fault::WrongSnapshot] {
        let r = reply_run(ctx, rp, 0, fault, false);
        let same_req = r.b.req.tokens == good.req.tokens && r.b.adm.cached == good.adm.cached && r.b.adm.source == Some(CachePoint::Reply);
        let differs = r.b.out.hashes != cold.hashes;
        println!(
            "NEGATIVE CONTROL {fault:?} (reply): B differs from its cold reference: {}{}",
            if differs { "yes" } else { "NO" },
            if same_req && differs { " (ok)" } else { "" }
        );
        if !same_req || !differs {
            fail(format!("negative control {fault:?} (reply) was not caught"));
        }
    }
}

fn clone_step(st: &Step) -> Step {
    Step { name: st.name, req: st.req.clone(), out: st.out.clone(), adm: st.adm.clone(), splits: st.splits.clone() }
}

fn r_tokens(st: &Step) -> Vec<u32> {
    st.out.tokens.clone()
}

/// Synthetic tiny-model text: the polynomial ids of `seed` without the model's
/// configured image / video / EOS ids, so a synthetic prompt never carries a
/// placeholder a resume has to stop at (an image id in a text-only prompt caps
/// reuse at the placeholder, whatever the checkpoint stored).  One generator
/// for normal tiny mode and `--faults` (issue #142).
fn synthetic_text(cfg: &ModelConfig, seed: usize, len: usize) -> Vec<u32> {
    synthetic_text_from(cfg.common.unpadded_vocab_size, cfg.image_token_id, cfg.video_token_id, &cfg.common.eos_token_ids, seed, len)
        .expect("synthetic text")
}

fn synthetic_text_from(vocab: usize, image: Option<u64>, video: Option<u64>, eos: &[u32], seed: usize, len: usize) -> Result<Vec<u32>, String> {
    if vocab <= 9 {
        return Err(format!("synthetic text needs an unpadded vocab above 9, this model has {vocab}"));
    }
    let span = vocab - 9;
    let special = |t: u32| image == Some(t as u64) || video == Some(t as u64) || eos.contains(&t);
    let mut out = Vec::with_capacity(len);
    let mut i = 0usize;
    let mut rejected = 0usize;
    while out.len() < len {
        let tok = (8 + (seed * 977 + i * 13 + i * i * 7) % span) as u32;
        i += 1;
        if special(tok) {
            // the candidates repeat with period `span`: a whole period of
            // rejections means this seed has no usable id at all
            rejected += 1;
            if rejected >= span {
                let hi = vocab - 1;
                return Err(format!("every synthetic id of seed {seed} in 8..{hi} is a special token"));
            }
            continue;
        }
        rejected = 0;
        out.push(tok);
    }
    Ok(out)
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    if args.len() < 2 {
        eprintln!("usage: prefixcheck <model-dir> [--faults]");
        std::process::exit(2);
    }
    let dir = Path::new(&args[1]);
    let cfg = ModelConfig::from_dir(dir).expect("config");
    let vocab = cfg.common.unpadded_vocab_size;
    if args.iter().skip(2).any(|a| a == "--faults") {
        run_faults(dir, &cfg);
        return;
    }
    let tiny = vocab < 1024;
    let has_indexer = cfg.caps().qsa_indexer;
    let has_vision = cfg.vision.is_some() && cfg.image_token_id.is_some();
    let image_token = cfg.image_token_id;
    let video_token = cfg.video_token_id;
    let eos_tokens = &cfg.common.eos_token_ids;

    // Sizes: the tiny model gets a low tail threshold so its short prompts
    // exercise the tail snapshot; the real one runs the serving defaults on
    // ~2.6k-token prompts in 1024-row steps.
    let (budget, chunk, max_len, m) = if tiny { (32, 16, 1024, 12) } else { (1024, 512, 8192, 24) };
    let pcfg = if tiny {
        PrefixConfig { checkpoints: 4, tail_min_prompt: 48, tail: 4, min_spacing: 64, min_split: 16, store_bytes: 0, ..PrefixConfig::default() }
    } else {
        PrefixConfig::default()
    };
    // the break/end markers of NemoChonk's image rows
    let image_rows = match &cfg.vision {
        Some(tenyak_model::VisionArchConfig::Nemo(v)) => {
            Some([v.image_break_token_id, v.image_end_token_id])
        }
        _ => None,
    };
    // text: avoid image/video/eos special markers in synthetic tiny-model text
    let text = |seed: usize, len: usize| -> Vec<u32> {
        if tiny {
            synthetic_text(&cfg, seed, len)
        } else {
            let doc: Vec<u32> = std::fs::read_to_string("refdata/prompts/longdoc.ids")
                .expect("refdata/prompts/longdoc.ids")
                .split_whitespace()
                .map(|t| {
                    let t: u32 = t.parse().unwrap();
                    let special = |v: u32| {
                        image_token == Some(v as u64)
                            || video_token == Some(v as u64)
                            || image_rows.is_some_and(|r| r.contains(&(v as u64)))
                            || eos_tokens.contains(&v)
                    };
                    if (t as usize) < vocab && !special(t) {
                        t
                    } else {
                        let mut v = 8 + (t as usize) % (vocab - 9);
                        while special(v as u32) {
                            v = 8 + (v + 1 - 8) % (vocab - 9);
                        }
                        v as u32
                    }
                })
                .collect();
            let off = (seed * 1031) % (doc.len() - len);
            doc[off..off + len].to_vec()
        }
    };
    let prompts = if tiny {
        Prompts { p1: text(1, 100), x: text(2, 30), y: text(3, 20), z: text(4, 70), m }
    } else {
        Prompts { p1: text(0, 2600), x: text(1, 300), y: text(2, 200), z: text(3, 2000), m }
    };

    let mut eng = checkkit::build(checkkit::options(dir, budget, 4, max_len, SPEC_MAX_ROWS)).expect("engine");
    // (the tiny model's vision config is not one the engine's tower supports)
    let has_vision = has_vision && eng.enable_vision(256).map_err(|e| println!("images: no vision tower ({e})")).is_ok();
    let has_head = eng.drafter_caps().name == "mtp";
    let has_dspark = eng.drafter_caps().name == "dspark";
    let has_aux = eng.has_prefix_aux();
    let has_spec = has_head || has_dspark;
    let mut ban: Vec<usize> = if tiny {
        let mut v: Vec<usize> = eos_tokens.iter().map(|&t| t as usize).collect();
        v.extend(image_token.map(|t| t as usize));
        v.extend(video_token.map(|t| t as usize));
        v
    } else {
        Vec::new()
    };
    ban.sort_unstable();
    ban.dedup();
    let mut ctx = Ctx { eng: Some(eng), budget, chunk, pcfg: pcfg.clone(), image_token, sampled: false, ban: Rc::new(ban) };
    let mut fails = 0usize;
    let mut fail = |msg: String| {
        println!("FAIL {msg}");
        fails += 1;
    };

    // ---- the conversation, plain greedy ---------------------------------
    let mut notes = Vec::new();
    let plain = conversation(&mut ctx, 0, Fault::None, &prompts, &mut notes).0;
    for n in &notes {
        if n == "FAIL" {
            fail("cancel mid-prefill".into());
        } else {
            println!("{n}");
        }
    }
    let l1 = prompts.p1.len();
    let want: Vec<(Option<CachePoint>, Option<usize>)> = vec![
        (None, Some(0)),
        (Some(CachePoint::PromptTail), Some(l1 - pcfg.tail)),
        (Some(CachePoint::LiveEnd), None),
        (Some(CachePoint::PromptEnd), Some(l1)),
        (Some(CachePoint::LiveEnd), None),
    ];
    let mut hits = 0usize;
    for (st, (src, at)) in plain.iter().zip(&want) {
        let a = &st.adm;
        let ok_src = a.source == *src && at.is_none_or(|r| a.cached == r) && (src.is_none() || a.cached > 0);
        if !ok_src {
            fail(format!("{}: resumed at {} from {:?}, expected {:?} at {:?}", st.name, a.cached, a.source, src, at));
        }
        if a.cached != st.out.cached {
            fail(format!("{}: on_admit reported {} cached tokens, admission {}", st.name, st.out.cached, a.cached));
        }
        if a.source.is_none() {
            println!("{}: prompt {} tokens, miss", st.name, a.prompt_len);
            continue;
        }
        hits += 1;
        let cold = ctx.cold(st);
        let same = cold.hashes == st.out.hashes && cold.tokens == st.out.tokens;
        println!(
            "{}: prompt {} tokens, resumed at {} ({}{}), {} logits rows {} the cold run split there",
            st.name,
            a.prompt_len,
            a.cached,
            a.source.map_or("", |s| s.as_str()),
            if a.head_stale { ", head row stale" } else { "" },
            st.out.hashes.len(),
            if same { "bit-identical to" } else { "DIFFER from" }
        );
        if !same || st.out.hashes.is_empty() {
            fail(format!("{}: hit differs from its cold reference", st.name));
        }
    }
    // control for the method: the multi-turn hit against a cold run in the
    // prompt's natural chunks (no forced splits).  Kernels that round
    // differently by call shape (the real checkpoint) make rows differ, which
    // is why the reference splits where the history did; the tiny model's
    // kernels do not, so there they agree.
    {
        let mut unsplit = Step { splits: Vec::new(), ..clone_step(&plain[2]) };
        unsplit.adm.cached = 0;
        let cold = ctx.cold(&unsplit);
        let differ = cold.hashes.iter().zip(&plain[2].out.hashes).filter(|(a, b)| a != b).count();
        println!(
            "control: {} against a cold run in its natural chunks: {differ} of {} rows differ",
            plain[2].name,
            plain[2].out.hashes.len()
        );
    }
    // the same prompt twice repeats the first run's rows exactly (both feed
    // the tail and decode alike)
    if plain[1].out.tokens != plain[0].out.tokens || plain[1].out.hashes != plain[0].out.hashes {
        fail("the same prompt twice: the second run's rows differ from the first's".into());
    } else {
        println!("same prompt twice: {} rows identical to the first run", plain[0].out.hashes.len());
    }

    // ---- negative controls ------------------------------------------------
    for fault in [Fault::SkipRestore, Fault::SkipRecurrent, Fault::WrongSnapshot] {
        let mut n = Vec::new();
        let steps = conversation(&mut ctx, 0, fault, &prompts, &mut n).0;
        let mut caught = 0usize;
        let mut restores = 0usize;
        for st in steps.iter().filter(|s| matches!(s.adm.source, Some(CachePoint::PromptTail | CachePoint::PromptEnd))) {
            restores += 1;
            let cold = ctx.cold(st);
            if cold.hashes != st.out.hashes {
                caught += 1;
            }
        }
        let ok = restores >= 2 && caught == restores;
        println!(
            "NEGATIVE CONTROL {fault:?}: {caught} of {restores} snapshot resumes differ from their cold reference{}",
            if ok { " (ok)" } else { "" }
        );
        if !ok {
            fail(format!("negative control {fault:?} was not caught"));
        }
    }

    // ---- two conversations on two slots ----------------------------------
    {
        let mut sc = ctx.sched(0, Fault::None);
        let (a1, b1) = if tiny { (text(5, 60), text(6, 70)) } else { (text(5, 1500), text(6, 1800)) };
        let ra1 = ctx.run(&mut sc, "conversation A, turn 1", &req(a1.clone(), m));
        let rb1 = ctx.run(&mut sc, "conversation B, turn 1", &req(b1.clone(), m));
        let mut a2 = a1.clone();
        a2.extend(&ra1.out.tokens);
        a2.extend(&prompts.x);
        let mut b2 = b1.clone();
        b2.extend(&rb1.out.tokens);
        b2.extend(&prompts.y);
        let rb2 = ctx.run(&mut sc, "conversation B, turn 2", &req(b2, m));
        let ra2 = ctx.run(&mut sc, "conversation A, turn 2", &req(a2, m));
        ctx.put(sc);
        for (t1, t2) in [(&ra1, &ra2), (&rb1, &rb2)] {
            let ok = t2.adm.slot == t1.adm.slot && t2.adm.source == Some(CachePoint::LiveEnd);
            let cold = ctx.cold(t2);
            let same = cold.hashes == t2.out.hashes && cold.tokens == t2.out.tokens;
            println!(
                "{}: slot {} (turn 1 used {}), resumed at {} ({}), {}",
                t2.name,
                t2.adm.slot,
                t1.adm.slot,
                t2.adm.cached,
                t2.adm.source.map_or("miss", |s| s.as_str()),
                if same { "bit-identical to the cold run" } else { "DIFFERS from the cold run" }
            );
            if !ok || !same {
                fail(format!("{}: wrong slot or resume, or differs", t2.name));
            }
        }
        if ra1.adm.slot == rb1.adm.slot {
            fail("the two conversations shared one slot".into());
        }
    }

    // ---- images: never resumed past the first placeholder ----------------
    if has_vision {
        let mut sc = ctx.sched(0, Fault::None);
        let tok = image_token.unwrap() as u32;
        let (grid, n_img, pv_elems) = match &cfg.vision {
            Some(tenyak_model::VisionArchConfig::Inkling2(v)) => {
                let g = [1u32, 4, 4];
                let n = (g[0] * g[1] * g[2]) as usize;
                let eff = v.native_patch_size * v.adapter_merge_size;
                (g, n, n * eff * eff * v.num_channels)
            }
            Some(tenyak_model::VisionArchConfig::Nemo(v)) => {
                let g = [1u32, 8, 8];
                let m = v.spatial_merge_size as u32;
                let n = ((g[1] / m) * (g[2] / m)) as usize;
                (g, n, (g[1] * g[2]) as usize * v.patch_elems())
            }
            _ => {
                let g = [1u32, 8, 8];
                let n = (g[1] * g[2] / 4) as usize;
                (g, n, (g[1] * g[2]) as usize * 1536)
            }
        };
        let image = |seed: u64| -> ImageInput {
            let mut s = seed;
            let pv = (0..pv_elems)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    ((s >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
                })
                .collect();
            ImageInput { pixel_values: pv, grid }
        };
        let t = if tiny { text(7, 40) } else { text(7, 600) };
        let u = if tiny { text(8, 24) } else { text(8, 200) };
        let mut with_image = t.clone();
        match &cfg.vision {
            Some(tenyak_model::VisionArchConfig::Nemo(v)) => {
                let m = v.spatial_merge_size as u32;
                let rows = grid[1] / m;
                let cols = grid[2] / m;
                for row in 0..rows {
                    with_image.extend(std::iter::repeat_n(tok, cols as usize));
                    with_image.push(if row + 1 == rows {
                        v.image_end_token_id as u32
                    } else {
                        v.image_break_token_id as u32
                    });
                }
            }
            _ => with_image.extend(std::iter::repeat_n(tok, n_img)),
        }
        with_image.extend(&u);
        let r0 = ctx.run(&mut sc, "text before the image", &req(t.clone(), m));
        let ra = ctx.run(&mut sc, "image A", &Req { tokens: with_image.clone(), max_new: m, images: vec![image(1)], points: Vec::new() });
        let rb = ctx.run(&mut sc, "image B, same text", &Req { tokens: with_image.clone(), max_new: m, images: vec![image(2)], points: Vec::new() });
        ctx.put(sc);
        let _ = r0;
        // image B's tokens equal image A's (the same placeholder ids), so
        // its token match runs past the image; the resume must not
        if rb.adm.lcp <= t.len() {
            fail(format!("image B: the token match ended at {}, the check needs it past the image", rb.adm.lcp));
        }
        for st in [&ra, &rb] {
            let ok = st.adm.cached == t.len() && st.adm.source == Some(CachePoint::PromptEnd);
            let cold = ctx.cold(st);
            let same = cold.hashes == st.out.hashes && cold.tokens == st.out.tokens;
            println!(
                "{}: common prefix {} of {}, resumed at {} (first placeholder at {}), {}",
                st.name,
                st.adm.lcp,
                st.adm.prompt_len,
                st.adm.cached,
                t.len(),
                if same { "bit-identical to the cold run" } else { "DIFFERS from the cold run" }
            );
            if !ok || !same {
                fail(format!("{}: resumed past the placeholder or differs", st.name));
            }
        }
        if ra.out.hashes == rb.out.hashes {
            fail("two different images gave the same rows".into());
        }
        if has_spec {
            let k = if has_head { 3 } else { 1 };
            let mut sc = ctx.sched(k, Fault::None);
            let (s0, _) = sc.spec_stats();
            let c0 = sc.spec_counts();
            let ra_s = ctx.run(
                &mut sc,
                "image A speculative",
                &Req { tokens: with_image.clone(), max_new: m, images: vec![image(1)], points: Vec::new() },
            );
            let rb_s = ctx.run(
                &mut sc,
                "image B speculative",
                &Req { tokens: with_image.clone(), max_new: m, images: vec![image(2)], points: Vec::new() },
            );
            let (s1, _) = sc.spec_stats();
            let c1 = sc.spec_counts();
            ctx.put(sc);
            let (cold_a, _) = ctx.cold_spec(&ra_s, 0);
            let (cold_b, _) = ctx.cold_spec(&rb_s, 0);
            let tokens_same = ra_s.out.tokens == cold_a.tokens && rb_s.out.tokens == cold_b.tokens;
            let hashes_same = ra_s.out.hashes == cold_a.hashes && rb_s.out.hashes == cold_b.hashes;
            println!(
                "image with {} k={k}: output {} plain decoding ({} speculative steps, draft tokens accepted {} of {}, logits rows {})",
                if has_head { "MTP" } else { "DSpark" },
                if tokens_same { "identical to" } else { "DIFFERS from" },
                s1 - s0,
                c1.accepted - c0.accepted,
                c1.draft_tokens - c0.draft_tokens,
                if hashes_same { "identical" } else { "DIFFER" },
            );
            if !tokens_same || !hashes_same {
                fail("image speculative output differs from plain decoding".into());
            }
        }
    } else {
        println!("images: the checkpoint has no vision tower, skipped");
    }

    // ---- across slots ---------------------------------------------------
    let sh = Shared {
        sys: if tiny { text(10, 40) } else { text(10, 2500) },
        mk: text(9, 1)[0],
        users: (0..4).map(|i| if tiny { text(20 + i, 20) } else { text(20 + i, 300) }).collect(),
        m,
    };
    let k_head = if has_spec { 1 } else { 0 };
    {
        let (r1, r2, d2) = shared_system(&mut ctx, &sh, k_head, Fault::None);
        let a = &r2.adm;
        let ok = r1.adm.source.is_none()
            && a.source == Some(CachePoint::Message)
            && a.cached == sh.sys.len()
            && a.copied
            && a.from == r1.adm.slot
            && !a.head_stale
            && (a.head || !has_head);
        let (cold, dc) = ctx.cold_spec(&r2, k_head);
        let same = cold.hashes == r2.out.hashes && cold.tokens == r2.out.tokens;
        let diff: Vec<&str> = d2.iter().zip(&dc).filter(|(a, b)| a.1 != b.1).map(|(a, _)| a.0).collect();
        println!(
            "{}: resumed at {} ({}), copied from slot {} into slot {}{}, {} logits rows {} the cold run split there, state at the end {}",
            r2.name,
            a.cached,
            a.source.map_or("miss", |s| s.as_str()),
            a.from,
            a.slot,
            if has_head { format!(", MTP k={k_head}, head in step: {}", a.head) } else { String::new() },
            r2.out.hashes.len(),
            if same { "bit-identical to" } else { "DIFFER from" },
            if diff.is_empty() { "identical (every part)".to_string() } else { format!("DIFFERS in {diff:?}") }
        );
        if !ok || !same || !diff.is_empty() || r2.out.hashes.is_empty() {
            fail(format!("{}: wrong resume, or differs from its cold run", r2.name));
        }
        hits += 1;
    }
    // negative controls: a copy that leaves a part out
    let mut copy_faults = vec![Fault::SkipKvRows];
    if has_indexer {
        copy_faults.push(Fault::SkipIndexerKeys);
    }
    if has_aux {
        copy_faults.push(Fault::SkipAuxRows);
    }
    for fault in copy_faults {
        let (_, r2, d2) = shared_system(&mut ctx, &sh, k_head, fault);
        let (cold, dc) = ctx.cold_spec(&r2, k_head);
        let diff: Vec<&str> = d2.iter().zip(&dc).filter(|(a, b)| a.1 != b.1).map(|(a, _)| a.0).collect();
        let rows = cold.hashes != r2.out.hashes;
        let ok = r2.adm.copied && !diff.is_empty();
        println!(
            "NEGATIVE CONTROL {fault:?}: copied state differs in {diff:?}{}{}",
            if rows { ", logits rows differ too" } else { ", logits rows identical" },
            if ok { " (ok)" } else { "" }
        );
        if !ok {
            fail(format!("negative control {fault:?} was not caught"));
        }
    }
    // 4 conversations at once
    {
        let mut sc = ctx.sched(0, Fault::None);
        let outs: Vec<Rc<RefCell<Out>>> = (0..4).map(|_| Rc::new(RefCell::new(Out::default()))).collect();
        let reqs: Vec<Req> = (0..4).map(|i| sh.conv(i)).collect();
        for (r, o) in reqs.iter().zip(&outs) {
            ctx.submit(&mut sc, r, o);
        }
        while !sc.is_idle() {
            sc.step().expect("step");
        }
        let mut adms = sc.take_admissions();
        adms.sort_by_key(|a| a.0);
        let waits = sc.prefix_cache().unwrap().stats().waits;
        ctx.put(sc);
        // (their rows are not compared with cold runs: decoding four rows a
        // call rounds differently from one, on both checkpoints; the copies
        // themselves are held exact above and below)
        let mut cached_ok = 0usize;
        for (i, ((_, a), o)) in adms.iter().zip(&outs).enumerate() {
            let o = o.borrow();
            let want = if i == 0 { 0 } else { sh.sys.len() };
            if a.cached == want && o.cached == want && !o.tokens.is_empty() {
                cached_ok += 1;
            }
            println!(
                "4 conversations at once, #{}: slot {}, cached {} (reported {}){}",
                i + 1,
                a.slot,
                a.cached,
                o.cached,
                if a.copied { format!(", copied from {} slot {}", if a.from_busy { "busy" } else { "idle" }, a.from) } else { String::new() }
            );
        }
        println!("4 conversations at once: {cached_ok} of 4 report the expected cached prefix, {waits} waited for the first one's prefill");
        if cached_ok != 4 || adms.len() != 4 {
            fail("4 conversations at once: the shared system prompt was not reused by every follower".into());
        }
    }
    // control: the same four without the encoder's boundary share nothing
    // the cache keeps (the first one's snapshots lie past where they differ)
    {
        let mut sc = ctx.sched(0, Fault::None);
        for i in 0..4 {
            let mut r = sh.conv(i);
            r.points.clear();
            ctx.submit(&mut sc, &r, &Rc::new(RefCell::new(Out::default())));
        }
        while !sc.is_idle() {
            sc.step().expect("step");
        }
        let cached: Vec<usize> = sc.take_admissions().iter().map(|a| a.1.cached).collect();
        ctx.put(sc);
        let ok = cached.iter().all(|&c| c == 0);
        println!("control: the same 4 without message boundaries: cached {cached:?}{}", if ok { " (ok)" } else { "" });
        if !ok {
            fail("control: conversations without boundaries resumed".into());
        }
    }
    // copying from a busy slot
    busy_copy_check(&mut ctx, &sh, 0, "plain", &mut fail);
    // reply snapshots: a request still decoding offers its live end
    let rp = {
        let mut ban: Vec<usize> = eos_tokens.iter().map(|&t| t as usize).collect();
        ban.extend(image_token.map(|t| t as usize));
        ban.extend(video_token.map(|t| t as usize));
        let (q, y, z, k) = if tiny { (text(90, 60), text(91, 8), text(92, 8), 4) } else { (text(90, 2000), text(91, 120), text(92, 120), 16) };
        ReplyPrompts { q, y, z, k, m, ban: Rc::new(ban) }
    };
    let (plain_a, plain_b, plain_cold) = reply_check(&mut ctx, &rp, 0, "plain", None, true, false, &mut fail);
    reply_controls(&mut ctx, &rp, &plain_b, &plain_cold, &mut fail);
    if has_head {
        busy_copy_check(&mut ctx, &sh, 1, "MTP k=1", &mut fail);
        reply_check(&mut ctx, &rp, 1, "MTP k=1", Some(&plain_a), true, true, &mut fail);
        reply_check(&mut ctx, &rp, 3, "MTP k=3", Some(&plain_a), false, true, &mut fail);
    }
    // the snapshot pool under pressure (host-side policy: the tiny model is enough)
    if tiny {
        let pp = PoolPrompts {
            s: text(100, 40),
            mk: sh.mk,
            users: (0..4).map(|i| text(110 + i, 24)).collect(),
            l: text(120, 300),
            next: (0..4).map(|i| text(130 + i, 12)).collect(),
            m,
        };
        let plen = |i: usize| pp.s.len() + 1 + pp.users[i].len();
        let fair = pool_pressure(&mut ctx, &pp, EvictPolicy::Fair);
        let mut at_end = 0usize;
        let mut same_all = true;
        for (i, st) in fair.turns.iter().take(3).enumerate() {
            let a = &st.adm;
            if a.source == Some(CachePoint::PromptEnd) && !a.copied && a.cached == plen(i) {
                at_end += 1;
            }
            let cold = ctx.cold(st);
            same_all &= cold.hashes == st.out.hashes && cold.tokens == st.out.tokens && !st.out.hashes.is_empty();
        }
        let n = &fair.turns[3].adm;
        let st = &fair.stats;
        println!(
            "pool pressure (fair): {at_end} of 3 conversations resumed at their prompt end after a 20-snapshot prompt ({} evictions, {} of them protected, mean depth {:.0}), a new conversation resumed at {} ({}), {}",
            st.evictions,
            st.evicted_protected,
            st.evicted_depth as f64 / st.evictions.max(1) as f64,
            n.cached,
            n.source.map_or("miss", |s| s.as_str()),
            if same_all { "all bit-identical to their cold runs" } else { "some DIFFER from their cold runs" }
        );
        if at_end != 3 || !same_all || n.source != Some(CachePoint::Message) || n.cached != pp.s.len() || st.evictions < 19 || st.evicted_protected != 0 {
            fail(format!(
                "pool pressure (fair): {at_end} of 3 resumed at their prompt end, the new conversation at {} ({:?}), {} evictions, {} protected",
                n.cached, n.source, st.evictions, st.evicted_protected
            ));
        }
        for e in &fair.invariants {
            fail(format!("pool pressure (fair): invariants {e}"));
        }
        let lru = pool_pressure(&mut ctx, &pp, EvictPolicy::Lru);
        let short = lru.turns.iter().take(3).enumerate().filter(|(i, t)| t.adm.cached < plen(*i)).count();
        let sys_gone = lru.turns[3].adm.cached < pp.s.len();
        let ok = short >= 1 && lru.stats.evicted_protected >= 1;
        println!(
            "NEGATIVE CONTROL lru: {short} of 3 resumed short of their prompt end, system block evicted: {}, {} protected evictions{}",
            if sys_gone { "yes" } else { "no" },
            lru.stats.evicted_protected,
            if ok { " (ok)" } else { "" }
        );
        if !ok {
            fail("negative control lru (pool pressure) was not caught".into());
        }
        for e in &lru.invariants {
            fail(format!("pool pressure (lru): invariants {e}"));
        }
    } else {
        println!("pool pressure: tiny model only (host-side policy)");
    }

    // ---- the prefix store: 8 conversations on 4 slots ------------------------
    {
        let n = 8;
        let convs: Vec<Vec<u32>> = (0..n).map(|i| if tiny { text(40 + i, 50 + 3 * i) } else { text(40 + i, 700 + 40 * i) }).collect();
        let msgs: Vec<Vec<u32>> = (0..n).map(|i| if tiny { text(60 + i, 12) } else { text(60 + i, 120) }).collect();
        let store_bytes = if tiny { tiny_store_budget(&ctx, 8) } else { 3 << 30 };
        let (steps, digests, stats, _) = store_scenario(&mut ctx, &convs, &msgs, n, 2, k_head, Fault::None, store_bytes, m);
        // every second and third turn resumes from the store: the second at
        // its live end, the third at the second turn's prompt end
        let mut store_hits = 0usize;
        let mut checked = 0usize;
        for (i, st) in steps.iter().enumerate() {
            let a = &st.adm;
            let turn = if i < n { 1 } else if i < 2 * n { 2 } else { 3 };
            let want_src = match turn {
                1 => None,
                2 => Some(CachePoint::LiveEnd),
                _ => Some(CachePoint::PromptEnd),
            };
            let want_cached = match turn {
                1 => 0,
                2 => steps[i - n].req.tokens.len() + steps[i - n].out.tokens.len() - 1,
                _ => steps[i - n].req.tokens.len(),
            };
            // (the random tiny model may emit a vision placeholder id, which
            // ends any match: the deepest point before it then)
            let ph = st.req.tokens[..want_cached].iter().position(|&t| Some(t as u64) == image_token || Some(t as u64) == video_token);
            let ok = match ph {
                None => a.source == want_src && a.cached == want_cached,
                Some(p) => a.source.is_some() && a.cached <= p,
            } && a.store == (turn > 1)
                && st.out.cached == a.cached;
            if !ok {
                fail(format!(
                    "store, conversation {} turn {turn}: resumed at {} from {:?} (store {}), expected {want_cached} from {want_src:?}",
                    i % n,
                    a.cached,
                    a.source,
                    a.store
                ));
            }
            if turn == 1 {
                continue;
            }
            store_hits += 1;
            // the real checkpoint: three cold references are enough
            if !tiny && !matches!(i, 8 | 13 | 16) {
                continue;
            }
            checked += 1;
            let (cold, dc) = ctx.cold_spec(st, k_head);
            let same = cold.hashes == st.out.hashes && cold.tokens == st.out.tokens;
            let diff: Vec<&str> = digests[i].iter().zip(&dc).filter(|(a, b)| a.1 != b.1).map(|(a, _)| a.0).collect();
            println!(
                "store, conversation {} turn {turn}: slot {}, resumed at {} of {} ({}, from the store{}), {} logits rows {} the cold run split alike, state at the end {}",
                i % n,
                a.slot,
                a.cached,
                a.prompt_len,
                a.source.map_or("miss", |s| s.as_str()),
                if has_head { format!(", MTP k={k_head}, head in step: {}", a.head) } else { String::new() },
                st.out.hashes.len(),
                if same { "bit-identical to" } else { "DIFFER from" },
                if diff.is_empty() { "identical (every part)".to_string() } else { format!("DIFFERS in {diff:?}") }
            );
            if !same || !diff.is_empty() || st.out.hashes.is_empty() || (has_head && !a.head) {
                fail(format!("store, conversation {} turn {turn}: differs from its cold run (or lost the head)", i % n));
            }
        }
        println!(
            "store: {store_hits} of {} later turns resumed from the store ({checked} checked against cold runs); {} saves, {} points, {} superseded, {} evicted, {} entries holding {:.1} of {:.1} MiB at the end",
            steps.len() - n,
            stats.saves,
            stats.saved_points,
            stats.superseded,
            stats.evictions,
            stats.entries,
            stats.used_bytes as f64 / 1048576.0,
            stats.budget_bytes as f64 / 1048576.0
        );
        hits += checked;
        if stats.used_bytes > stats.budget_bytes || stats.saves == 0 {
            fail("store: over its budget, or nothing stored".into());
        }
        // a budget that holds about six of the eight: entries are evicted
        // (least recently used first), and every later turn still resumes
        // from the store, since only four conversations (and the one being
        // stored) are out of a slot at a time, a stored turn supersedes the
        // one it continued, and an entry restored at its live end goes first
        {
            // A budget that holds about six entries: six average entries of
            // this checkpoint's own entry size (its snapshot dominates on
            // NemoChonk, where a 2 MiB block is smaller than one snapshot).
            let avg_entry = stats.used_bytes as usize / stats.entries.max(1) as usize;
            let tight = (avg_entry * 6).next_multiple_of(2 << 20);
            let (steps, _, st, _) = store_scenario(&mut ctx, &convs, &msgs, n, 2, 0, Fault::None, tight, m);
            let later = &steps[n..];
            let hit = later.iter().filter(|s| s.adm.store && s.adm.cached > 0).count();
            println!(
                "store at {:.0} MiB: {hit} of {} later turns resumed from the store; {} evicted, {} superseded, {} skipped, {:.1} MiB held at the end",
                tight as f64 / 1048576.0,
                later.len(),
                st.evictions,
                st.superseded,
                st.skipped,
                st.used_bytes as f64 / 1048576.0
            );
            if hit != later.len() || st.evictions == 0 || st.used_bytes > st.budget_bytes {
                fail("store: a tight budget lost a conversation, or evicted nothing".into());
            }
        }
        // the pooled KV cache with room for about two of the conversations:
        // idle slots are evicted to admit the next one, and stored first, so
        // every later turn still resumes from the store, bit-identical
        if let Some(kv) = ctx.eng.as_ref().unwrap().kv_budget() {
            let e = ctx.eng.as_mut().unwrap();
            let longest = convs.iter().map(|c| c.len()).max().unwrap_or(0) + 3 * (m + msgs[0].len()) + 64;
            e.set_kv_budget(2 * e.kv_fresh(longest) + e.kv_fresh(longest) / 2).expect("budget");
            let (steps, digests, st, evicted) = store_scenario(&mut ctx, &convs, &msgs, n, 1, k_head, Fault::None, store_bytes, m);
            ctx.eng.as_mut().unwrap().set_kv_budget(kv).expect("budget");
            let later = &steps[n..];
            let hit = later.iter().filter(|s| s.adm.store && s.adm.cached > 0).count();
            let probe = n + 1;
            let (cold, dc) = ctx.cold_spec(&steps[probe], k_head);
            let same = cold.hashes == steps[probe].out.hashes && digests[probe].iter().zip(&dc).all(|(a, b)| a.1 == b.1);
            println!(
                "store with the pooled KV cache evicting idle slots ({evicted} evictions, {} saves): {hit} of {} later turns resumed from the store; conversation 1 turn 2 {}",
                st.saves,
                later.len(),
                if same { "bit-identical to its cold run (rows and state)" } else { "DIFFERS from its cold run" }
            );
            if hit != later.len() || evicted == 0 || !same {
                fail("store: idle slots evicted by the pooled KV cache were not stored and resumed exactly".into());
            }
        }
        // negative controls: a store resume without the running state, or
        // leaving out the KV rows, the pooled indexer keys or the drafter's aux banks
        let mut faults = vec![Fault::SkipStoreState, Fault::SkipKvRows];
        if has_indexer {
            faults.push(Fault::SkipIndexerKeys);
        }
        if has_aux {
            faults.push(Fault::SkipAuxRows);
        }
        for fault in faults {
            let (steps, digests, _, _) = store_scenario(&mut ctx, &convs[..5], &msgs, 1, 0, k_head, fault, store_bytes, m);
            let st = &steps[5];
            let (cold, dc) = ctx.cold_spec(st, k_head);
            let diff: Vec<&str> = digests[5].iter().zip(&dc).filter(|(a, b)| a.1 != b.1).map(|(a, _)| a.0).collect();
            let rows = cold.hashes != st.out.hashes;
            let ok = st.adm.store && (rows || !diff.is_empty());
            println!(
                "NEGATIVE CONTROL {fault:?} (store): {}state at the end differs in {diff:?}{}",
                if rows { "logits rows differ; " } else { "logits rows identical; " },
                if ok { " (ok)" } else { "" }
            );
            if !ok {
                fail(format!("negative control {fault:?} on a store resume was not caught"));
            }
        }
        // ---- O_DIRECT disk spill tier (#41): evict -> restore + disk-only + restart + mincore
        {
            let disk_dir = std::path::PathBuf::from(format!("tmp/prefixcheck-disk-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&disk_dir);
            let snap = ctx.eng.as_ref().unwrap().prefix_snapshot_bytes();
            let snap_round = snap.div_ceil(tenyak_engine::prefixstore::BLOCK).max(1)
                * tenyak_engine::prefixstore::BLOCK;
            // The L1 arena holds about eight snapshots (512 MiB for the primary
            // model's 61.6 MiB snapshot); a larger snapshot gets a proportional
            // L1 so eight conversations still overflow it and reach the disk.
            let small_l1 = if tiny { 16 << 20 } else { snap_round.saturating_mul(8).min(512 << 20) };
            let disk_budget: u64 = if tiny { 128 << 20 } else { 8u64 << 30 };
            let dcfg = PrefixConfig {
                store_bytes: small_l1,
                store_dir: Some(disk_dir.clone()),
                store_disk_bytes: disk_budget,
                ..ctx.pcfg.clone()
            };
            // A. Two-tier: small L1 forces evictions while write-behind persists entries to disk.
            let mut sc = ctx.sched_cfg(k_head, Fault::None, dcfg.clone());
            let mut prompts: Vec<Vec<u32>> = convs.clone();
            let mut turn1_out: Vec<Vec<u32>> = Vec::new();
            for p in &prompts {
                let s = ctx.run(&mut sc, "disk tier: turn 1", &req(p.clone(), m));
                sc.flush_prefix_disk();
                turn1_out.push(s.out.tokens);
            }
            for (p, r) in prompts.iter_mut().zip(&turn1_out) {
                p.extend(r);
                p.extend(&msgs[0]);
            }
            let st_mid = sc.prefix_cache().unwrap().store_stats().expect("store stats");
            let mut disk_hits = 0usize;
            let mut disk_steps: Vec<(Step, Vec<(&'static str, u64)>)> = Vec::new();
            for p in &prompts {
                let s = ctx.run(&mut sc, "disk tier: turn 2", &req(p.clone(), m));
                let dg = sc.engine().slot_digest(s.adm.slot).expect("digest");
                if s.adm.from_disk {
                    disk_hits += 1;
                    disk_steps.push((s, dg));
                }
                sc.flush_prefix_disk();
            }
            let st_end = sc.prefix_cache().unwrap().store_stats().expect("store stats");
            let disk_paths = sc.prefix_cache().unwrap().disk_entry_paths();
            if let Err(e) = sc.check_invariants() {
                fail(format!("disk tier (two-tier) invariants failed: {e}"));
            }
            ctx.put(sc);
            let mut exact_ok = 0usize;
            for (s, dg) in &disk_steps {
                let (cold, dc) = ctx.cold_spec(s, k_head);
                let diff: Vec<&str> = dg.iter().zip(&dc).filter(|(a, b)| a.1 != b.1).map(|(a, _)| a.0).collect();
                if cold.hashes == s.out.hashes && diff.is_empty() {
                    exact_ok += 1;
                } else {
                    println!("disk tier mismatch {}: rows same {}, parts differ {:?}", s.name, cold.hashes == s.out.hashes, diff);
                }
            }
            let mut total_resident = 0usize;
            let mut total_pages = 0usize;
            for (_, p) in &disk_paths {
                let (res, np) = tenyak_engine::prefixdisk::file_resident_pages(p).expect("mincore");
                total_resident += res;
                total_pages += np;
            }
            println!(
                "disk tier (two-tier): {disk_hits} disk hits ({exact_ok}/{} bit-identical rows+state), {} L1 evictions, {} disk writes, mincore {total_resident}/{total_pages} pages cached",
                disk_steps.len(),
                st_mid.evictions,
                st_end.disk_writes
            );
            if disk_hits == 0 || exact_ok != disk_steps.len() || st_mid.evictions == 0 || st_end.disk_writes == 0 || total_resident != 0 {
                fail(format!(
                    "disk tier two-tier failed: disk_hits={disk_hits}, exact={exact_ok}/{}, evictions={}, writes={}, resident={total_resident}",
                    disk_steps.len(),
                    st_mid.evictions,
                    st_end.disk_writes
                ));
            }

            // B. Disk-only mode (0 GiB RAM arena) + restart recovery.
            let disk_only_dir = std::path::PathBuf::from(format!("tmp/prefixcheck-diskonly-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&disk_only_dir);
            let docfg = PrefixConfig {
                store_bytes: 0,
                store_dir: Some(disk_only_dir.clone()),
                store_disk_bytes: disk_budget,
                ..ctx.pcfg.clone()
            };
            let mut sc = ctx.sched_cfg(k_head, Fault::None, docfg.clone());
            let mut replies = Vec::new();
            for p in &convs[..5] {
                let s = ctx.run(&mut sc, "disk-only: turn 1", &req(p.clone(), m));
                sc.flush_prefix_disk();
                replies.push(s.out.tokens);
            }
            let st_do = sc.prefix_cache().unwrap().store_stats().expect("store stats");
            ctx.put(sc);
            // Fresh scheduler pointing at the same directory: recovers index from disk!
            let mut sc = ctx.sched_cfg(k_head, Fault::None, docfg);
            let st_rec = sc.prefix_cache().unwrap().store_stats().expect("store stats");
            let mut p0_t2 = convs[0].clone();
            p0_t2.extend(&replies[0]);
            p0_t2.extend(&msgs[0]);
            let s_rec = ctx.run(&mut sc, "disk-only: restart turn 2", &req(p0_t2, m));
            let dg_rec = sc.engine().slot_digest(s_rec.adm.slot).expect("digest");
            let rec_paths = sc.prefix_cache().unwrap().disk_entry_paths();
            if let Err(e) = sc.check_invariants() {
                fail(format!("disk-only invariants failed: {e}"));
            }
            ctx.put(sc);
            let (cold_rec, dc_rec) = ctx.cold_spec(&s_rec, k_head);
            let rec_same = cold_rec.hashes == s_rec.out.hashes && dg_rec.iter().zip(&dc_rec).all(|(a, b)| a.1 == b.1);
            let mut rec_resident = 0usize;
            for (_, p) in &rec_paths {
                rec_resident += tenyak_engine::prefixdisk::file_resident_pages(p).expect("mincore").0;
            }
            println!(
                "disk tier (0-RAM + restart): saved {} entries, recovered {}, restored {} tokens (from_disk={}), bit-identical={rec_same}, mincore {rec_resident} pages",
                st_do.disk_entries, st_rec.disk_entries, s_rec.adm.cached, s_rec.adm.from_disk
            );
            if st_do.budget_bytes != 0
                || st_rec.disk_entries == 0
                || !s_rec.adm.from_disk
                || s_rec.adm.cached == 0
                || !rec_same
                || rec_resident != 0
            {
                fail(format!(
                    "disk-only + restart failed: budget={}, rec={}, from_disk={}, cached={}, same={rec_same}, resident={rec_resident}",
                    st_do.budget_bytes, st_rec.disk_entries, s_rec.adm.from_disk, s_rec.adm.cached
                ));
            }
            let _ = std::fs::remove_dir_all(&disk_dir);
            let _ = std::fs::remove_dir_all(&disk_only_dir);
        }
    }

    // ---- speculation after hits == plain ---------------------------------
    let mut spec_runs: Vec<(String, usize, bool)> = Vec::new();
    if has_head {
        for k in [1usize, 3] {
            spec_runs.push((format!("MTP k={k}"), k, false));
        }
        spec_runs.push(("MTP k=1 sampled".into(), 1, true));
    }
    let plain_sampled = {
        ctx.sampled = true;
        let mut n = Vec::new();
        let v = conversation(&mut ctx, 0, Fault::None, &prompts, &mut n).0;
        ctx.sampled = false;
        v
    };
    let check_spec = |name: &str, ctx: &mut Ctx, k: usize, sampled: bool, fail: &mut dyn FnMut(String)| {
        ctx.sampled = sampled;
        let mut n = Vec::new();
        let (steps, (nsteps, acc)) = conversation(ctx, k, Fault::None, &prompts, &mut n);
        ctx.sampled = false;
        let reference = if sampled { &plain_sampled } else { &plain };
        // with the MTP head drafting, every hit must keep the head in step
        // (or speculation would quietly stop after a hit)
        let hits: Vec<&Step> = steps.iter().filter(|s| s.adm.source.is_some()).collect();
        let lost = hits.iter().filter(|s| !s.adm.head).count();
        let stale = hits.iter().filter(|s| s.adm.head_stale).count();
        if !name.starts_with("DFlash") && !name.starts_with("DSpark") {
            println!("{name}: {} hits, MTP head in step after {} ({stale} with a stale row)", hits.len(), hits.len() - lost);
            if lost > 0 {
                fail(format!("{name}: {lost} hits lost the MTP head"));
            }
        }
        let mut same = 0usize;
        for (s, p) in steps.iter().zip(reference) {
            if s.out.tokens == p.out.tokens && s.adm.cached == p.adm.cached && s.adm.source == p.adm.source {
                same += 1;
            } else {
                fail(format!("{name}: {} differs from plain decoding", s.name));
            }
        }
        println!(
            "{name}: {same} of {} requests (after hits) identical to plain decoding ({nsteps} speculative steps, {acc} drafts accepted)",
            reference.len()
        );
        if nsteps == 0 || steps.len() != reference.len() {
            fail(format!("{name}: no speculative step ran"));
        }
    };
    for (name, k, sampled) in &spec_runs {
        check_spec(name, &mut ctx, *k, *sampled, &mut fail);
    }
    if has_dspark {
        check_spec("DSpark", &mut ctx, 1, false, &mut fail);
        busy_copy_check(&mut ctx, &sh, 1, "DSpark", &mut fail);
        reply_check(&mut ctx, &rp, 1, "DSpark", Some(&plain_a), true, false, &mut fail);
        check_spec("DSpark sampled", &mut ctx, 1, true, &mut fail);
    }
    if let Some(df) = ctx.eng.as_ref().and_then(|e| e.planned_dflash()).map(Path::to_path_buf) {
        let mut e = ctx.eng.take().unwrap();
        e.enable_dflash(&df, tenyak_engine::arch::qwen4::dflash::MAX_BLOCK).expect("dflash");
        ctx.eng = Some(e);
        // plain decoding with the drafter loaded (its ring is now in every
        // snapshot) must not change, and DFlash2 must match it
        let mut n = Vec::new();
        let again = conversation(&mut ctx, 0, Fault::None, &prompts, &mut n).0;
        let same = again.len() == plain.len() && again.iter().zip(&plain).all(|(a, b)| a.out == b.out && a.adm.cached == b.adm.cached);
        println!("plain with the DFlash2 drafter loaded: {}", if same { "identical" } else { "DIFFERS" });
        if !same {
            fail("plain decoding changed with the DFlash2 drafter loaded".into());
        }
        check_spec("DFlash2", &mut ctx, 1, false, &mut fail);
        busy_copy_check(&mut ctx, &sh, 1, "DFlash2", &mut fail);
        reply_check(&mut ctx, &rp, 1, "DFlash2", Some(&plain_a), true, false, &mut fail);
        check_spec("DFlash2 sampled", &mut ctx, 1, true, &mut fail);
    }

    println!("{hits} hits checked against cold references");
    // ---- a slot taken for a shallower resume: what is discarded, and kept ---
    {
        let new_msg = if tiny { text(70, 12) } else { text(70, 120) };
        let busy_users: Vec<Vec<u32>> = (0..3).map(|i| if tiny { text(80 + i, 20) } else { text(80 + i, 300) }).collect();
        let (a, stats, x2, y2) = shallow_resume(&mut ctx, &sh, 0, &new_msg, &busy_users);
        let ok = a.cached == sh.sys.len() && !a.copied && a.lost > 0 && stats.discards >= 1 && stats.lost_tokens >= a.lost as u64
            && x2.cached <= sh.sys.len() && y2.lost == 0 && y2.cached > sh.sys.len();
        println!(
            "no store: the slot's {} tokens past the boundary are discarded ({} discards, {} tokens lost in all); the holder's next turn resumes at {}",
            a.lost, stats.discards, stats.lost_tokens, x2.cached
        );
        if !ok {
            fail(format!(
                "shallow resume without a store: cached {}, copied {}, lost {}, discards {}, lost tokens {}, holder's next turn {}, taker's next turn {} (lost {}, {:?})",
                a.cached, a.copied, a.lost, stats.discards, stats.lost_tokens, x2.cached, y2.cached, y2.lost, y2.source
            ));
        }
        let store_bytes = if tiny { tiny_store_budget(&ctx, 8) } else { 3 << 30 };
        let (a, stats, x2, y2) = shallow_resume(&mut ctx, &sh, store_bytes, &new_msg, &busy_users);
        let ok = a.cached == sh.sys.len() && !a.copied && a.lost == 0 && stats.discards == 0 && stats.lost_tokens == 0
            && x2.store && x2.cached > sh.sys.len() && y2.lost == 0;
        println!(
            "with a store: nothing discarded ({} discards), and the holder's next turn resumes from the store at {}",
            stats.discards, x2.cached
        );
        if !ok {
            fail(format!(
                "shallow resume with a store: cached {}, lost {}, discards {}, lost tokens {}, next turn store {} at {}",
                a.cached, a.lost, stats.discards, stats.lost_tokens, x2.store, x2.cached
            ));
        }
    }
    if fails == 0 {
        println!("prefixcheck: PASS");
    } else {
        println!("prefixcheck: FAIL ({fails})");
        std::process::exit(1);
    }
}


/// Submit one conversation and run the scheduler to idle.  `max_new = 1`
/// finishes right after the prefill, so a slot's tokens equal the prompt.
fn run_to_idle(sc: &mut Scheduler, tokens: Vec<u32>, max_new: usize, points: Vec<usize>) -> Result<Option<Admission>, String> {
    sc.submit_with(tokens, max_new, Vec::new(), None, points, None)?;
    while !sc.is_idle() {
        sc.step()?;
    }
    Ok(sc.take_admissions().pop().map(|(_, a)| a))
}

/// Tokens up to which section 2 looks for a long length that does not fit.
const FAULTS_LONG_MAX: usize = 131_072;

/// Sizes read once from section 1's engine before any store is enabled.
struct FaultSizes {
    snap: usize,
    n_ranges: usize,
    row64_bytes: usize,
    b64_lo: u64,
    b64_hi: u64,
    rowb48: u64,
    rowb60: u64,
    rowb64: u64,
    rowb80: u64,
    entry: usize,
    disk: u64,
    pool5: usize,
    long_len: Option<usize>,
}

fn blocks_of(x: usize) -> u64 {
    x.div_ceil(BLOCK) as u64
}

fn engine_entry(eng: &Engine) -> (usize, usize, usize) {
    let snap = eng.prefix_snapshot_bytes();
    let rows = eng.store_row_bytes(256, 0).max(eng.store_row_bytes(256, 256)).div_ceil(BLOCK) * BLOCK;
    let snap_b = snap.div_ceil(BLOCK) * BLOCK;
    (rows + snap_b + (1 << 20), rows, snap_b)
}

fn disk_budget(entry: usize) -> u64 {
    (128u64 << 20).max(8 * entry as u64)
}

impl FaultSizes {
    fn rowb(eng: &Engine, n: usize) -> u64 {
        blocks_of(eng.store_row_bytes(n, 0).max(eng.store_row_bytes(n, n)))
    }

    fn read(eng: &Engine) -> Self {
        let snap = eng.prefix_snapshot_bytes();
        let per_tok = eng.kv_token_bytes();
        let n_ranges = eng.store_range_count();
        let r64_lo = eng.store_row_bytes(64, 0);
        let r64_hi = eng.store_row_bytes(64, 64);
        let b64_lo = blocks_of(r64_lo);
        let b64_hi = blocks_of(r64_hi);
        let rowb64 = b64_lo.max(b64_hi);
        let (entry, _, _) = engine_entry(eng);
        let disk = disk_budget(entry);
        let raw_pool = (64usize << 20)
            .max(4 * n_ranges * (2usize << 20))
            .max(4 * per_tok * 256);
        let pool5 = raw_pool.div_ceil(2 << 20) * (2 << 20);
        let long_len = if per_tok == 0 {
            None
        } else {
            // Smallest multiple of 64 above 64 whose entry cannot be held by
            // the evictable slot B (`rowb64` blocks) while A is protected.
            let mut l = ((rowb64 * BLOCK as u64 + 1).div_ceil(per_tok as u64)).div_ceil(64) * 64;
            if l <= 64 {
                l = 128;
            }
            let mut found = None;
            while l <= FAULTS_LONG_MAX as u64 {
                let lo = eng.store_row_bytes(l as usize, 0);
                let hi = eng.store_row_bytes(l as usize, l as usize);
                if blocks_of(lo.min(hi)) > rowb64 {
                    found = Some(l as usize);
                    break;
                }
                l += 64;
            }
            found
        };
        Self {
            snap,
            n_ranges,
            row64_bytes: r64_lo.max(r64_hi),
            b64_lo,
            b64_hi,
            rowb48: Self::rowb(eng, 48),
            rowb60: Self::rowb(eng, 60),
            rowb64,
            rowb80: Self::rowb(eng, 80),
            entry,
            disk,
            pool5,
            long_len,
        }
    }

    fn snap_blocks(&self) -> u64 {
        blocks_of(self.snap)
    }

    fn store1(&self) -> usize {
        // The second turn holds 76 tokens. Allow its rows and two snapshots
        // plus room for the other entries to reach the injected copy fault.
        (32usize << 20).max((self.rowb80 + 2 * self.snap_blocks()) as usize * 4 * BLOCK)
    }

    fn store2(&self) -> usize {
        (2 * ((self.rowb64 + self.snap_blocks()) * BLOCK as u64)) as usize
    }

    fn store5(&self) -> usize {
        (16usize << 20).max((4 * (self.rowb48 + self.snap_blocks()) * BLOCK as u64) as usize)
    }
}

static ENGINE_LIVE: AtomicBool = AtomicBool::new(false);

struct EngineLive;

impl Drop for EngineLive {
    fn drop(&mut self) {
        ENGINE_LIVE.store(false, Ordering::SeqCst);
    }
}

fn fault_engine(site: &str, options: EngineOptions) -> (EngineLive, Engine) {
    if ENGINE_LIVE.swap(true, Ordering::SeqCst) {
        println!("FAIL faults: two engines alive at {site}");
        std::process::exit(1);
    }
    (EngineLive, checkkit::build(options).expect("faults engine"))
}

fn fault_reply(sc: &mut Scheduler, id: u64) -> Result<Vec<u32>, String> {
    sc.take_finished()
        .into_iter()
        .find_map(|(request, tokens)| (request == id).then_some(tokens))
        .ok_or_else(|| format!("request {id} produced no completed reply"))
}

struct DiskFaultEntry {
    prompt: Vec<u32>,
    cold: Vec<u32>,
    path: std::path::PathBuf,
    budget: u64,
}

/// `--faults`: injected failures in the prefix cache and the prefix store,
/// and what each one must leave behind (issue #45).
///
/// Invariant: no point in `run_faults` has two engines alive.  Each section
/// builds, uses and drops its engine before the next one is built; the
/// temporary engines that read a size or a KV dtype are also sequential.
fn run_faults(dir: &Path, cfg: &ModelConfig) {
    let text = |seed: usize, len: usize| synthetic_text(cfg, seed, len);
    let mut fails = 0usize;
    let mut fail = |msg: String| {
        println!("FAIL {msg}");
        fails += 1;
    };

    // ---- section 1: a store copy failure leaks no blocks -----------------
    // (one 2-slot engine, handed from scheduler to scheduler)
    let (live1, mut eng) = fault_engine("section 1", checkkit::options(dir, 32, 2, 1024, SPEC_MAX_ROWS));
    let kv_dtype = eng.kv_dtype();
    let sizes = FaultSizes::read(&eng);
    let n_ranges = sizes.n_ranges;
    let n_pieces = eng.prefix_piece_count();
    let snap_bytes = sizes.snap;
    let store1 = sizes.store1();
    let store2 = sizes.store2();
    let row64_bytes = sizes.row64_bytes;
    println!(
        "faults: sizes: snapshot {snap_bytes} B, row64 {row64_bytes} B, store1 {store1} B, store2 {store2} B, long {}, pool5 {} B, disk {} B",
        sizes.long_len.unwrap_or(0),
        sizes.pool5,
        sizes.disk
    );
    if !(n_ranges > 0 && n_pieces > 0) {
        fail(format!("section 1: unusable engine: {n_ranges} ranges, {n_pieces} pieces, {snap_bytes} snapshot bytes"));
    }
    let pcfg1 = PrefixConfig { checkpoints: 4, tail_min_prompt: 48, tail: 4, min_spacing: 64, min_split: 16, store_bytes: store1, ..PrefixConfig::default() };
    let mut s1_ok = 0usize;
    let mut s1_total = 0usize;
    let cases: [(&str, u32); 3] = [
        ("rows", 1),
        ("points[0] Slot", n_ranges as u32 + 1),
        ("points[1] Pool", (n_ranges + n_pieces) as u32 + 1),
    ];
    for (name, call) in cases {
        s1_total += 1;
        let mut sc = Scheduler::new(eng, 32, 16).expect("scheduler");
        sc.enable_prefix_cache(pcfg1.clone()).expect("prefix cache");
        sc.prefix_cache_mut().expect("a cache").set_record(true);
        let mut bad: Vec<String> = Vec::new();
        // A: a message boundary at 32 leaves a snapshot below its end, so a
        // stored A offers a `PointSource::Pool` point after its live end
        match run_to_idle(&mut sc, text(1, 60), 1, vec![32]) {
            Ok(Some(a)) => {
                let held = sc.prefix_cache().expect("a cache").entry(a.slot).expect("an entry");
                if !held.snapshots.iter().any(|&(p, _)| p < 60) {
                    bad.push(format!("A left no snapshot below 60 in slot {} (snapshots {:?})", a.slot, held.snapshots));
                }
            }
            Ok(None) => bad.push("A was not admitted".into()),
            Err(e) => bad.push(format!("A: {e}")),
        }
        // B takes the other slot: nothing is stored yet
        match run_to_idle(&mut sc, text(2, 60), 1, Vec::new()) {
            Ok(_) => {
                let used = sc.prefix_cache().expect("a cache").store_stats().expect("a store").used_bytes;
                if used != 0 {
                    bad.push(format!("B stored {used} bytes"));
                }
            }
            Err(e) => bad.push(format!("B: {e}")),
        }
        sc.prefix_cache_mut().expect("a cache").set_store_fault(StoreFault::Nth { call, after: 0 });
        // C is a miss that takes A's slot and spills A; `Store::save` fails
        // at `call` and `spill` swallows it
        if let Err(e) = run_to_idle(&mut sc, text(3, 60), 1, Vec::new()) {
            bad.push(format!("C: {e}"));
        }
        let (used, saves, skipped) = {
            let st = sc.prefix_cache().expect("a cache").store_stats().expect("a store");
            (st.used_bytes, st.saves, st.skipped)
        };
        if used != 0 || saves != 0 || skipped != 0 {
            bad.push(format!(
                "positive control: saves {saves}, skipped {skipped}, used {used} (store {store1} B, row {} blocks, snapshot {} blocks)",
                sizes.rowb60,
                sizes.snap_blocks()
            ));
        }
        // D is one more miss with no new fault armed: the one-shot fault
        // disarmed on C, so D takes B's slot and its save succeeds.
        if let Err(e) = run_to_idle(&mut sc, text(7, 60), 1, Vec::new()) {
            bad.push(format!("D: {e}"));
        }
        let (used, saves, skipped) = {
            let st = sc.prefix_cache().expect("a cache").store_stats().expect("a store");
            (st.used_bytes, st.saves, st.skipped)
        };
        if used == 0 || saves != 1 || skipped != 0 {
            bad.push(format!(
                "positive control: saves {saves}, skipped {skipped}, used {used} (store {store1} B, row {} blocks, snapshot {} blocks)",
                sizes.rowb60,
                sizes.snap_blocks()
            ));
        }
        if let Err(e) = sc.check_invariants() {
            bad.push(e);
        }
        if bad.is_empty() {
            s1_ok += 1;
        } else {
            for b in bad {
                fail(format!("section 1, {name}: {b}"));
            }
        }
        eng = sc.into_engine();
    }
    // 1d: a `PointSource::Moved` blob in flight when the rows copy fails
    // part-way into its first extent
    {
        s1_total += 1;
        let mut sc = Scheduler::new(eng, 32, 16).expect("scheduler");
        sc.enable_prefix_cache(pcfg1.clone()).expect("prefix cache");
        sc.prefix_cache_mut().expect("a cache").set_record(true);
        let mut bad: Vec<String> = Vec::new();
        // A -> slot 0, B -> slot 1
        for (name, tokens, points) in [("A", text(1, 60), vec![32]), ("B", text(2, 60), Vec::new())] {
            if let Err(e) = run_to_idle(&mut sc, tokens, 1, points) {
                bad.push(format!("{name}: {e}"));
            }
        }
        // C takes A's slot: A is spilled into the store
        if let Err(e) = run_to_idle(&mut sc, text(3, 60), 1, Vec::new()) {
            bad.push(format!("C: {e}"));
        }
        // A's next turn is a store hit: it takes the least recently used slot
        // and restores A there, so that slot's `origin` is A's store entry
        let mut a2 = text(1, 60);
        a2.extend(text(4, 16));
        match run_to_idle(&mut sc, a2, 1, Vec::new()) {
            Ok(Some(a)) if a.store && a.cached == 60 => {}
            other => bad.push(format!("A turn 2 did not resume from the store at 60: {other:?}")),
        }
        // D takes the other slot, so A turn 2's slot is the least recently
        // used one and the next miss spills it
        if let Err(e) = run_to_idle(&mut sc, text(5, 60), 1, Vec::new()) {
            bad.push(format!("D: {e}"));
        }
        // the entry the next spill moves a point out of must hold a message
        // boundary (the only kind `spill` moves rather than discards)
        let a_entry = sc.prefix_cache().expect("a cache").store_entries().into_iter().find(|(t, _)| *t == text(1, 60));
        match a_entry {
            Some((_, pts)) if pts.contains(&(32, CachePoint::Message)) => {}
            other => bad.push(format!("A's store entry holds no message point at 32: {other:?}")),
        }
        let before = sc.prefix_cache().expect("a cache").store_stats().expect("a store");
        if before.saves < 1 || before.skipped != 0 {
            bad.push(format!(
                "precondition: saves {}, skipped {} (expected saves >= 1, skipped == 0)",
                before.saves, before.skipped
            ));
        }
        sc.prefix_cache_mut().expect("a cache").set_store_fault(StoreFault::Nth { call: 1, after: 64 });
        // E is a miss that takes A turn 2's slot: `spill` moves A's message
        // point out of its entry (dropping A) and `Store::save` then fails 64
        // bytes into the first extent of `rows`
        if let Err(e) = run_to_idle(&mut sc, text(6, 60), 1, Vec::new()) {
            bad.push(format!("E: {e}"));
        }
        let pc = sc.prefix_cache().expect("a cache");
        let stats = pc.store_stats().expect("a store");
        if stats.superseded != before.superseded + 1 {
            bad.push(format!("E's spill took no point out of A's entry (superseded {} -> {})", before.superseded, stats.superseded));
        }
        // the fault must have aborted the save: otherwise `want` (summed over
        // the surviving entries) would match a store that simply saved E
        if stats.saves != before.saves || stats.skipped != before.skipped {
            bad.push(format!(
                "E's save was not aborted by StoreFault (saves {} -> {}, skipped {} -> {})",
                before.saves, stats.saves, before.skipped, stats.skipped
            ));
        }
        let snap_blocks = snap_bytes.div_ceil(BLOCK) as u64;
        let mut want = 0u64;
        for (toks, pts) in pc.store_entries() {
            let lo = sc.engine().store_row_bytes(toks.len(), 0);
            let hi = sc.engine().store_row_bytes(toks.len(), toks.len());
            let (bl, bh) = (lo.div_ceil(BLOCK), hi.div_ceil(BLOCK));
            if bl != bh {
                bad.push(format!("an entry of {} tokens needs {bl}..{bh} blocks: its own aux rows are not derivable", toks.len()));
            }
            want += bl.max(bh) as u64 + pts.len() as u64 * snap_blocks;
        }
        if stats.used_bytes != want * BLOCK as u64 {
            bad.push(format!(
                "the store holds {} bytes, its {} entries need {}",
                stats.used_bytes,
                stats.entries,
                want * BLOCK as u64
            ));
        }
        if let Err(e) = sc.check_invariants() {
            bad.push(e);
        }
        if bad.is_empty() {
            s1_ok += 1;
        } else {
            for b in bad {
                fail(format!("section 1, moved point + byte split: {b}"));
            }
        }
        eng = sc.into_engine();
    }
    drop(eng);
    drop(live1);
    println!("faults: store copy failure leaks no blocks: {s1_ok}/{s1_total} cases ok (n_ranges={n_ranges}, n_pieces={n_pieces})");

    // ---- section 2: a save that does not fit evicts nothing --------------
    let short_len = 64usize;
    let long_len = sizes.long_len.unwrap_or(128);
    let faults_max_len = (long_len + 512).max(2560);
    if sizes.b64_lo != sizes.b64_hi {
        fail(format!(
            "section 2: fixture: a 64-token entry takes {}..{} store blocks",
            sizes.b64_lo, sizes.b64_hi
        ));
        println!("faults: a save that does not fit evicts nothing: entries 0, evictions 0, skipped 0 (FAILED)");
    } else if let Some(long_len) = sizes.long_len {
        let pcfg2 = PrefixConfig {
            checkpoints: 0,
            tail_min_prompt: 4096,
            tail: 4,
            min_spacing: 4096,
            min_split: 4096,
            store_bytes: store2,
            ..PrefixConfig::default()
        };
        let (_live, eng2) = fault_engine("section 2", checkkit::options(dir, 256, 4, faults_max_len, SPEC_MAX_ROWS));
        let mut sc = Scheduler::new(eng2, 256, 256).expect("scheduler");
        if sc.engine().drafter_caps().max_k > 0 {
            sc.set_speculative(1);
        }
        sc.enable_prefix_cache(pcfg2).expect("prefix cache");
        sc.prefix_cache_mut().expect("a cache").set_record(true);
        let mut bad: Vec<String> = Vec::new();
        for (name, seed, len) in [("A", 10, short_len), ("B", 11, short_len), ("C", 12, long_len), ("D", 13, short_len)] {
            if let Err(e) = run_to_idle(&mut sc, text(seed, len), 1, Vec::new()) {
                bad.push(format!("{name}: {e}"));
            }
        }
        // E and F are misses that spill the two least recently used slots (A, B)
        for (name, seed) in [("E", 14), ("F", 15)] {
            if let Err(e) = run_to_idle(&mut sc, text(seed, short_len), 1, Vec::new()) {
                bad.push(format!("{name}: {e}"));
            }
        }
        {
            let pc = sc.prefix_cache().expect("a cache");
            let st = pc.store_stats().expect("a store");
            let n = pc.store_entries().len();
            if n != 2 || st.used_bytes != store2 as u64 || st.evictions != 0 || st.skipped != 0 {
                bad.push(format!(
                    "precondition: {n} entries, {} bytes, {} evictions, {} skipped (store {store2})",
                    st.used_bytes, st.evictions, st.skipped
                ));
            }
        }
        // A's next turn hits A in the store and has to spill the slot it takes
        let mut a2 = text(10, short_len);
        a2.extend(text(16, 16));
        match run_to_idle(&mut sc, a2, 1, Vec::new()) {
            Ok(Some(a)) if a.store && a.cached == short_len => {}
            other => bad.push(format!("A turn 2 did not resume from the store at {short_len}: {other:?}")),
        }
        let (s2_entries, s2_evictions, s2_skipped) = {
            let pc = sc.prefix_cache().expect("a cache");
            let st = pc.store_stats().expect("a store");
            (pc.store_entries().len(), st.evictions, st.skipped)
        };
        if s2_entries != 2 {
            bad.push(format!("{s2_entries} entries left, expected 2"));
        }
        if s2_evictions != 0 {
            bad.push(format!("{s2_evictions} evictions, expected 0"));
        }
        if s2_skipped != 1 {
            bad.push(format!("{s2_skipped} skips, expected 1"));
        }
        if let Err(e) = sc.check_invariants() {
            bad.push(e);
        }
        let s2_ok = bad.is_empty();
        for b in bad {
            fail(format!("section 2: {b}"));
        }
        println!(
            "faults: a save that does not fit evicts nothing: entries {s2_entries}, evictions {s2_evictions}, skipped {s2_skipped} ({})",
            if s2_ok { "ok" } else { "FAILED" }
        );
    } else {
        fail(format!("section 2: no long length up to {FAULTS_LONG_MAX} tokens"));
        println!("faults: a save that does not fit evicts nothing: entries 0, evictions 0, skipped 0 (FAILED)");
    }

    // ---- section 3: a spill that does not fit keeps the superseded entry --
    let (live3, eng3) = fault_engine("section 3", checkkit::options(dir, 256, 1, faults_max_len, SPEC_MAX_ROWS));
    // The store holds exactly one short live end (its rows plus its snapshot),
    // whatever that costs on this model: X1's spill is then skipped while T1
    // is protected, and M1's spill of the long T2 does not fit at all.
    let row_lo = eng3.store_row_bytes(short_len, 0).div_ceil(BLOCK);
    let row_hi = eng3.store_row_bytes(short_len, short_len).div_ceil(BLOCK);
    let snap3 = eng3.prefix_snapshot_bytes().div_ceil(BLOCK);
    let short_bytes = (row_lo.max(row_hi) + snap3) * BLOCK;
    let pcfg3 = PrefixConfig { checkpoints: 0, tail_min_prompt: 4096, tail: 4, min_spacing: 4096, min_split: 4096, store_bytes: short_bytes, ..PrefixConfig::default() };
    let mut sc = Scheduler::new(eng3, 256, 256).expect("scheduler");
    if sc.engine().drafter_caps().max_k > 0 {
        sc.set_speculative(1);
    }
    sc.enable_prefix_cache(pcfg3).expect("prefix cache");
    sc.prefix_cache_mut().expect("a cache").set_record(true);
    let mut bad: Vec<String> = Vec::new();
    if row_lo != row_hi {
        bad.push(format!("fixture: a {short_len}-token entry takes {row_lo}..{row_hi} store blocks: its own aux rows are not derivable"));
    }
    // T1 -> slot 0; X1 is a miss that spills T1 into the one-entry store
    if let Err(e) = run_to_idle(&mut sc, text(20, short_len), 1, Vec::new()) {
        bad.push(format!("T1: {e}"));
    }
    if let Err(e) = run_to_idle(&mut sc, text(21, short_len), 1, Vec::new()) {
        bad.push(format!("X1: {e}"));
    }
    // T2 hits T1 in the store: slot 0 then holds T2 with `origin` = T1's entry,
    // and the spill of X1 it owes is skipped rather than evicting T1
    let mut t2 = text(20, short_len);
    t2.extend(text(22, long_len - short_len));
    match run_to_idle(&mut sc, t2, 1, Vec::new()) {
        Ok(Some(a)) if a.store && a.cached == short_len => {}
        other => bad.push(format!("T2 did not resume from the store at {short_len}: {other:?}")),
    }
    let (entries_before, stats_before) = {
        let pc = sc.prefix_cache().expect("a cache");
        (pc.store_entries(), pc.store_stats().expect("a store"))
    };
    let t1 = text(20, short_len);
    let holds_t1 = entries_before.len() == 1
        && entries_before.first().is_some_and(|(toks, pts)| *toks == t1 && pts.as_slice() == [(short_len, CachePoint::LiveEnd)]);
    if !holds_t1
        || stats_before.used_bytes != short_bytes as u64
        || stats_before.evictions != 0
        || stats_before.superseded != 0
        || stats_before.skipped != 1
    {
        bad.push(format!(
            "precondition: {} entries {:?}, {} of {short_bytes} bytes, {} evictions, {} superseded, {} skips (X1's)",
            entries_before.len(),
            entries_before.first().map(|e| (e.0.len(), e.1.clone())),
            stats_before.used_bytes,
            stats_before.evictions,
            stats_before.superseded,
            stats_before.skipped
        ));
    }
    // M1's spill of T2 has to be the one that does not fit: measure the slot
    // the way `spill` does (the tokens it holds), and as in section 1 take the
    // larger of no head rows and all of them, which is never less than what
    // the store charges
    let live_len = sc.prefix_cache().expect("a cache").entry(0).map_or(0, |e| e.tokens.len());
    let long_lo = sc.engine().store_row_bytes(live_len, 0).div_ceil(BLOCK);
    let long_hi = sc.engine().store_row_bytes(live_len, live_len).div_ceil(BLOCK);
    let long_bytes = (long_lo.max(long_hi) + sc.engine().prefix_snapshot_bytes().div_ceil(BLOCK)) * BLOCK;
    if live_len > 0 && long_bytes <= short_bytes {
        bad.push(format!("a long entry ({live_len} tokens, {long_lo}..{long_hi} row blocks) would fit: {long_bytes} of {short_bytes} bytes"));
    }
    // M1 is a miss that takes slot 0 and spills T2, which does not fit
    if let Err(e) = run_to_idle(&mut sc, text(23, short_len), 1, Vec::new()) {
        bad.push(format!("M1: {e}"));
    }
    let (entries_after, stats_after) = {
        let pc = sc.prefix_cache().expect("a cache");
        (pc.store_entries(), pc.store_stats().expect("a store"))
    };
    if entries_after != entries_before {
        bad.push(format!("the store holds {} entries, {} before", entries_after.len(), entries_before.len()));
    }
    if stats_after.evictions != 0 {
        bad.push(format!("{} evictions, expected 0", stats_after.evictions));
    }
    if stats_after.superseded != 0 {
        bad.push(format!("{} superseded, expected 0", stats_after.superseded));
    }
    if stats_after.skipped != stats_before.skipped + 1 {
        bad.push(format!("{} skips, expected {}", stats_after.skipped, stats_before.skipped + 1));
    }
    if let Err(e) = sc.check_invariants() {
        bad.push(e);
    }
    let s3_ok = bad.is_empty();
    let s3_points = entries_after.first().map_or(0, |e| e.1.len());
    for b in bad {
        fail(format!("section 3: {b}"));
    }
    println!(
        "faults: a spill that does not fit keeps the superseded entry: {} entry ({} point) kept, evictions {}, superseded {} ({})",
        entries_after.len(),
        s3_points,
        stats_after.evictions,
        stats_after.superseded,
        if s3_ok { "ok" } else { "FAILED" }
    );
    drop(sc);
    drop(live3);

    // ---- section 4: a failed resume frees its slot -----------------------
    let pcfg4 = PrefixConfig { checkpoints: 4, tail_min_prompt: 48, tail: 4, min_spacing: 64, min_split: 16, store_bytes: 0, ..PrefixConfig::default() };
    let sys = text(30, 40);
    let u1 = text(31, 20);
    let u2 = text(32, 20);
    let mut s4_ok = 0usize;
    for (name, arm_copy) in [("CopyFault", true), ("RestoreFault", false)] {
        let (_live, eng4) = fault_engine(name, checkkit::options(dir, 32, 2, 256, SPEC_MAX_ROWS));
        let mut sc = Scheduler::new(eng4, 32, 16).expect("scheduler");
        sc.enable_prefix_cache(pcfg4.clone()).expect("prefix cache");
        sc.prefix_cache_mut().expect("a cache").set_record(true);
        let mut bad: Vec<String> = Vec::new();
        let mut c1 = sys.clone();
        c1.extend(&u1);
        match run_to_idle(&mut sc, c1, 1, vec![40]) {
            Ok(Some(a)) => {
                let held = sc.prefix_cache().expect("a cache").entry(a.slot).expect("an entry");
                if !held.snapshots.contains(&(40, CachePoint::Message)) {
                    bad.push(format!("conv 1 left no message snapshot at 40 in slot {} ({:?})", a.slot, held.snapshots));
                }
            }
            Ok(None) => bad.push("conv 1 was not admitted".into()),
            Err(e) => bad.push(format!("conv 1: {e}")),
        }
        if arm_copy {
            sc.engine().set_copy_fault(CopyFault::Nth { call: 1, after: 1 });
        } else {
            sc.engine().set_restore_fault(RestoreFault::Nth { call: 1, after: 1 });
        }
        let mut c2 = sys.clone();
        c2.extend(&u2);
        if let Err(e) = sc.submit_with(c2, 1, Vec::new(), None, vec![40], None) {
            bad.push(format!("conv 2: {e}"));
        }
        let want = if arm_copy { "copy_prefix: injected failure after 1 of" } else { "prefix restore: injected failure after 1 of" };
        match sc.step() {
            Err(e) if e.contains(want) => {}
            other => bad.push(format!("the step returned {other:?}, expected an error containing {want:?}")),
        }
        let in_use = (0..2).filter(|&s| sc.engine().is_slot_in_use(s)).count();
        if in_use != 0 {
            bad.push(format!("{in_use} of 2 slots are still in use"));
        }
        if let Err(e) = sc.check_invariants() {
            bad.push(e);
        }
        if bad.is_empty() {
            s4_ok += 1;
        } else {
            for b in bad {
                fail(format!("section 4, {name}: {b}"));
            }
        }
        drop(sc);
    }
    println!(
        "faults: a failed resume frees its slot: CopyFault and RestoreFault freed slot 1 ({})",
        if s4_ok == 2 { "ok" } else { "FAILED" }
    );

    // ---- section 5: a failed store resume still frees its slot -----------
    let pool5 = sizes.pool5;
    let store5 = sizes.store5();
    let pcfg5 = PrefixConfig {
        checkpoints: 0,
        tail_min_prompt: 4096,
        tail: 4,
        min_spacing: 4096,
        min_split: 4096,
        store_bytes: store5,
        ..PrefixConfig::default()
    };
    let (live5, mut eng5) = fault_engine("section 5", checkkit::options(dir, 32, 2, 256, SPEC_MAX_ROWS).kv_pool(Some(pool5)));
    let unit = eng5.kv_fresh(255);
    let mut s5_ok = false;
    let mut untouched = usize::MAX;
    if unit > pool5 / 2 {
        drop(eng5);
        fail(format!("section 5: pool {pool5} B too small for a {unit} B unit"));
    } else {
        eng5.set_kv_budget(unit).expect("budget");
        let mut sc = Scheduler::new(eng5, 32, 16).expect("scheduler");
        sc.enable_prefix_cache(pcfg5).expect("prefix cache");
        let mut bad: Vec<String> = Vec::new();
        // A -> slot 0; the budget is one slot's worth, so B has to give A's idle
        // slot up: A is spilled into the store and its slot forgotten
        if let Err(e) = run_to_idle(&mut sc, text(40, 40), 1, Vec::new()) {
            bad.push(format!("A: {e}"));
        }
        if let Err(e) = run_to_idle(&mut sc, text(41, 40), 1, Vec::new()) {
            bad.push(format!("B: {e}"));
        }
        // exactly one slot is left holding nothing (the other holds B), and A is
        // the store's only entry: the next store hit takes that slot, with nothing
        // to spill
        untouched = {
            let pc = sc.prefix_cache().expect("a cache");
            let n = pc.store_entries().len();
            let empty: Vec<usize> = (0..2).filter(|&s| !pc.entry(s).expect("an entry").valid).collect();
            if n != 1 || empty.len() != 1 {
                bad.push(format!("precondition: {n} store entries, slots holding nothing: {empty:?}"));
            }
            empty.first().copied().unwrap_or(usize::MAX)
        };
        if let Err(e) = sc.engine_mut().set_kv_budget(2 * unit) {
            bad.push(format!("budget: {e}"));
        }
        if sc.engine().kv_budget_shrunk() {
            bad.push("the KV budget was marked shrunk".into());
        }
        sc.prefix_cache_mut().expect("a cache").set_store_fault(StoreFault::Always { after: 0 });
        // A's next turn is a store hit that takes the untouched slot: nothing
        // to spill, and the store's restore fails on its first copy
        let mut a2 = text(40, 40);
        a2.extend(text(42, 16));
        if let Err(e) = sc.submit_with(a2, 1, Vec::new(), None, Vec::new(), None) {
            bad.push(format!("A turn 2: {e}"));
        }
        let want = "prefix store: injected copy failure after 0 of";
        match sc.step() {
            Err(e) if e.contains(want) => {}
            other => bad.push(format!("the step returned {other:?}, expected an error containing {want:?}")),
        }
        let in_use = (0..2).filter(|&s| sc.engine().is_slot_in_use(s)).count();
        if in_use != 0 {
            bad.push(format!("{in_use} of 2 slots are still in use"));
        }
        if let Err(e) = sc.check_invariants() {
            bad.push(e);
        }
        s5_ok = bad.is_empty();
        for b in bad {
            fail(format!("section 5: {b}"));
        }
        drop(sc);
    }
    drop(live5);
    println!(
        "faults: a failed store resume still frees its slot: StoreFault freed slot {untouched} ({})",
        if s5_ok { "ok" } else { "FAILED" }
    );

    // ---- section 6: O_DIRECT disk tier negative controls (#41) -----------
    // Torn header, single-bit flips in the header and payload, and
    // a fingerprint mismatch (bf16 vs fp8 KV).
    let mut bad: Vec<String> = Vec::new();
    let fault_dir = std::path::PathBuf::from(format!("tmp/prefixcheck-faults-disk-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&fault_dir);
    let other_dt = if kv_dtype == KvDtype::Fp8 { KvDtype::Bf16 } else { KvDtype::Fp8 };
    let disk_opts = || checkkit::options(dir, 32, 2, 256, SPEC_MAX_ROWS);
    let make_disk_entry = |dir_p: &Path, seed_id, kv: Option<KvDtype>, trust| -> Result<DiskFaultEntry, String> {
        let opts = match kv {
            Some(dt) => disk_opts().kv_pool(None).kv_dtype(dt),
            None => disk_opts(),
        };
        let (live, eng) = fault_engine("disk fixture", opts);
        let (entry, rows, snap) = engine_entry(&eng);
        let disk = disk_budget(sizes.entry.max(entry));
        let mut sc = Scheduler::new(eng, 32, 16).expect("scheduler");
        sc.enable_prefix_cache(PrefixConfig {
            checkpoints: 0,
            tail_min_prompt: 4096,
            tail: 4,
            min_spacing: 4096,
            min_split: 4096,
            store_bytes: 0,
            store_dir: Some(dir_p.to_path_buf()),
            store_disk_bytes: disk,
            trust_build: trust,
            ..PrefixConfig::default()
        })
        .expect("prefix cache");
        sc.prefix_cache_mut().unwrap().set_record(true);
        let mut prompt = text(seed_id, 64);
        let id = sc.submit(prompt.clone(), 4);
        while !sc.is_idle() {
            sc.step().map_err(|e| format!("p1: {e}"))?;
        }
        let reply = fault_reply(&mut sc, id)?;
        // Fill slot 1, then take slot 0 on a miss to spill p1.
        run_to_idle(&mut sc, text(seed_id + 1, 64), 2, Vec::new()).map_err(|e| format!("p2: {e}"))?;
        run_to_idle(&mut sc, text(seed_id + 2, 64), 2, Vec::new()).map_err(|e| format!("p3: {e}"))?;
        sc.flush_prefix_disk();
        let path = sc.prefix_cache().unwrap().disk_entry_paths().into_iter().next().map(|(_, p)| p)
            .ok_or_else(|| format!("no entry spilled to disk: budget {disk} B, entry {entry} B (rows {rows} B + snapshot {snap} B)"))?;
        prompt.extend(reply);
        prompt.extend(text(seed_id + 9, 12));
        drop(sc);
        drop(live);

        let (_live, eng) = fault_engine("disk fixture cold reference", checkkit::options(dir, 32, 1, 256, SPEC_MAX_ROWS));
        let mut sc = Scheduler::new(eng, 32, 16).expect("scheduler cold");
        let id = sc.submit(prompt.clone(), 4);
        while !sc.is_idle() {
            sc.step().map_err(|e| format!("cold step: {e}"))?;
        }
        let cold = fault_reply(&mut sc, id)?;
        Ok(DiskFaultEntry { prompt, cold, path, budget: disk })
    };
    let disk_case = |case: &str, path: &Path, seed, kv, trust, bad: &mut Vec<String>| {
        match make_disk_entry(path, seed, kv, trust) {
            Ok(entry) => Some(entry),
            Err(e) => {
                bad.push(format!("{case}: {e}"));
                None
            }
        }
    };

    // 6a. Torn header (truncated mid-header to 2048 bytes): dropped on startup scan.
    'case_6a: {
        let d = fault_dir.join("torn-hdr");
        let Some(DiskFaultEntry { path: fpath, .. }) = disk_case("6a", &d, 60, None, false, &mut bad) else {
            break 'case_6a;
        };
        let f = std::fs::OpenOptions::new().write(true).open(&fpath).expect("open");
        f.set_len(2048).expect("truncate");
        drop(f);
        let (_live, eng) = fault_engine("6a reopen", disk_opts());
        let mut sc = Scheduler::new(eng, 32, 16).expect("scheduler");
        sc.enable_prefix_cache(PrefixConfig {
            store_bytes: 0,
            store_dir: Some(d.clone()),
            store_disk_bytes: sizes.disk,
            ..PrefixConfig::default()
        })
        .expect("prefix cache");
        let st = sc.prefix_cache().unwrap().store_stats().unwrap();
        if st.disk_corrupt != 1 || st.disk_entries != 0 || fpath.exists() {
            bad.push(format!("torn header not caught: corrupt={}, entries={}, exists={}", st.disk_corrupt, st.disk_entries, fpath.exists()));
        }
        if let Err(e) = sc.check_invariants() {
            bad.push(format!("torn header invariants: {e}"));
        }
    }

    // 6b. Single-bit flip in header: caught on restore/scan, dropped cleanly.
    'case_6b: {
        let d = fault_dir.join("flip-hdr");
        let Some(DiskFaultEntry { path: fpath, .. }) = disk_case("6b", &d, 70, None, false, &mut bad) else {
            break 'case_6b;
        };
        let mut bytes = std::fs::read(&fpath).expect("read");
        bytes[32] ^= 0x01;
        std::fs::write(&fpath, &bytes).expect("write");
        let (_live, eng) = fault_engine("6b reopen", disk_opts());
        let mut sc = Scheduler::new(eng, 32, 16).expect("scheduler");
        sc.enable_prefix_cache(PrefixConfig {
            store_bytes: 0,
            store_dir: Some(d.clone()),
            store_disk_bytes: sizes.disk,
            ..PrefixConfig::default()
        })
        .expect("prefix cache");
        let st = sc.prefix_cache().unwrap().store_stats().unwrap();
        if st.disk_corrupt != 1 || st.disk_entries != 0 || fpath.exists() {
            bad.push(format!("header bit-flip not caught: corrupt={}, entries={}, exists={}", st.disk_corrupt, st.disk_entries, fpath.exists()));
        }
    }

    // 6c. Single-bit flip in payload (KV/state bytes): header passes startup scan,
    //     payload checksum catches it during restore, unlinks file, falls back to cold prefill!
    'case_6c: {
        let d = fault_dir.join("flip-payload");
        let Some(DiskFaultEntry { prompt: p_t2, cold: cold_toks, path: fpath, .. }) = disk_case("6c", &d, 80, None, false, &mut bad) else {
            break 'case_6c;
        };
        let mut bytes = std::fs::read(&fpath).expect("read");
        let flip_off = bytes.len() - 4096;
        bytes[flip_off] ^= 0x80;
        std::fs::write(&fpath, &bytes).expect("write");
        let (_live, eng) = fault_engine("6c reopen", disk_opts());
        let mut sc = Scheduler::new(eng, 32, 16).expect("scheduler");
        sc.enable_prefix_cache(PrefixConfig {
            store_bytes: 0,
            store_dir: Some(d.clone()),
            store_disk_bytes: sizes.disk,
            ..PrefixConfig::default()
        })
        .expect("prefix cache");
        sc.prefix_cache_mut().unwrap().set_record(true);
        let st0 = sc.prefix_cache().unwrap().store_stats().unwrap();
        let id = sc.submit(p_t2, 4);
        while !sc.is_idle() {
            if let Err(e) = sc.step() {
                bad.push(format!("6c fallback step: {e}"));
                break 'case_6c;
            }
        }
        let got_toks = match fault_reply(&mut sc, id) {
            Ok(tokens) => tokens,
            Err(e) => {
                bad.push(format!("6c fallback: {e}"));
                break 'case_6c;
            }
        };
        let Some((_, adm)) = sc.take_admissions().pop() else {
            bad.push("6c fallback was not admitted".into());
            break 'case_6c;
        };
        let st1 = sc.prefix_cache().unwrap().store_stats().unwrap();
        if st0.disk_entries != 1 || st1.disk_corrupt != 1 || adm.from_disk || adm.cached != 0 || fpath.exists() || got_toks != cold_toks {
            bad.push(format!(
                "payload bit-flip not caught cleanly: pre_entries={}, corrupt={}, from_disk={}, cached={}, exists={}, toks_match={}",
                st0.disk_entries, st1.disk_corrupt, adm.from_disk, adm.cached, fpath.exists(), got_toks == cold_toks
            ));
        }
        if let Err(e) = sc.check_invariants() {
            bad.push(format!("payload bit-flip invariants: {e}"));
        }
    }

    // 6d. Fingerprint mismatch: entry saved under current KvDtype is rejected by another KvDtype.
    'case_6d: {
        let d = fault_dir.join("fp-mismatch");
        let Some(DiskFaultEntry { path: fpath, .. }) = disk_case("6d", &d, 90, None, false, &mut bad) else {
            break 'case_6d;
        };
        let (_live, eng_other) = fault_engine("6d other KV", disk_opts().kv_pool(None).kv_dtype(other_dt));
        let disk = disk_budget(sizes.entry.max(engine_entry(&eng_other).0));
        let mut sc = Scheduler::new(eng_other, 32, 16).expect("scheduler");
        sc.enable_prefix_cache(PrefixConfig {
            store_bytes: 0,
            store_dir: Some(d.clone()),
            store_disk_bytes: disk,
            ..PrefixConfig::default()
        })
        .expect("prefix cache");
        let st = sc.prefix_cache().unwrap().store_stats().unwrap();
        if st.disk_fingerprint_mismatches != 1 || st.disk_entries != 0 || !fpath.exists() {
            bad.push(format!(
                "fingerprint mismatch not rejected cleanly: mismatches={}, entries={}, file_preserved={}",
                st.disk_fingerprint_mismatches, st.disk_entries, fpath.exists()
            ));
        }
    }

    let _ = std::fs::remove_dir_all(&fault_dir);
    let s6_ok = bad.is_empty();
    for b in bad {
        fail(format!("section 6: {b}"));
    }
    println!(
        "faults: disk tier controls (torn header, header+payload bit-flip, fingerprint mismatch): {}",
        if s6_ok { "ok" } else { "FAILED" }
    );

    // ---- section 7: build identity (#99) ----------------------------------
    // Another build's, another numerics epoch's and another pick table's entries,
    // and any entry of an older layout, are kept on disk and never restored; a
    // trust-written entry is stale to a normal run; only --prefix-store-prune
    // deletes, and only stale entries, under the directory lock.
    let mut bad7: Vec<String> = Vec::new();
    let id_dir = std::path::PathBuf::from(format!("tmp/prefixcheck-faults-id-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&id_dir);
    let epoch = tenyak_engine::NUMERICS_EPOCH;
    let flipped_kernel = {
        let mut k = tenyak_cuda::KERNEL_ID;
        k[0] ^= 0xff;
        k
    };

    // Open the fixture as another build and compare its reply with a cold run.
    let open_and_run = |d: &Path, fixture: &DiskFaultEntry, tweak: Option<IdentityTweak>, trust: bool|
     -> Result<(tenyak_engine::prefixstore::StoreStats, Vec<u32>, Admission), String> {
        let (_live, eng) = fault_engine("section 7 reopen", disk_opts());
        let mut sc = Scheduler::new(eng, 32, 16).expect("scheduler");
        sc.enable_prefix_cache(PrefixConfig {
            store_bytes: 0,
            store_dir: Some(d.to_path_buf()),
            store_disk_bytes: fixture.budget,
            trust_build: trust,
            identity_tweak: tweak,
            ..PrefixConfig::default()
        })?;
        sc.prefix_cache_mut().unwrap().set_record(true);
        let id = sc.submit(fixture.prompt.clone(), 4);
        while !sc.is_idle() {
            sc.step()?;
        }
        let toks = fault_reply(&mut sc, id)?;
        let (_, adm) = sc.take_admissions().pop().ok_or("request was not admitted")?;
        let st = sc.prefix_cache().unwrap().store_stats().unwrap();
        Ok((st, toks, adm))
    };

    let expect_stale = |what: &str, d: &Path, fixture: &DiskFaultEntry, tweak: Option<IdentityTweak>, bad: &mut Vec<String>| {
        match open_and_run(d, fixture, tweak, false) {
            Ok((st, toks, adm)) => {
                if st.disk_entries != 0 || st.disk_stale != 1 || st.disk_corrupt != 0 || adm.from_disk
                    || adm.cached != 0 || !fixture.path.exists() || toks != fixture.cold
                {
                    bad.push(format!(
                        "{what} not kept-and-skipped: entries={}, stale={}, corrupt={}, from_disk={}, cached={}, file_kept={}, cold_equal={}",
                        st.disk_entries, st.disk_stale, st.disk_corrupt, adm.from_disk, adm.cached,
                        fixture.path.exists(), toks == fixture.cold
                    ));
                }
            }
            Err(e) => bad.push(format!("{what}: {e}")),
        }
    };

    // 7a. Another numerics epoch.
    let d7a = id_dir.join("stale-epoch");
    let new_epoch = Some(IdentityTweak::Epoch(epoch + 1));
    let f7a = disk_case("7a", &d7a, 100, None, false, &mut bad7);
    if let Some(fixture) = &f7a {
        expect_stale("7a stale epoch", &d7a, fixture, new_epoch, &mut bad7);
    }

    // 7b. Another kernel build.
    let d7b = id_dir.join("stale-kernel");
    let new_kernel = Some(IdentityTweak::Kernel(flipped_kernel));
    if let Some(fixture) = disk_case("7b", &d7b, 110, None, false, &mut bad7) {
        expect_stale("7b stale kernel", &d7b, &fixture, new_kernel, &mut bad7);
    }

    // 7c. Trust restores another kernel's entry.
    let d7c = id_dir.join("trust");
    if let Some(fixture) = disk_case("7c", &d7c, 120, None, false, &mut bad7) {
        match open_and_run(&d7c, &fixture, new_kernel, true) {
            Ok((st, toks, adm)) => {
                if !adm.from_disk || adm.cached == 0 || toks != fixture.cold || !fixture.path.exists() || st.disk_entries != 1 {
                    bad7.push(format!(
                        "7c trust did not restore: entries={}, from_disk={}, cached={}, cold_equal={}",
                        st.disk_entries, adm.from_disk, adm.cached, toks == fixture.cold
                    ));
                }
            }
            Err(e) => bad7.push(format!("7c trust: {e}")),
        }
    }

    // 7d. A reader with an empty pick table sees a stale entry.
    let d7d = id_dir.join("no-picks");
    if let Some(fixture) = disk_case("7d", &d7d, 130, None, false, &mut bad7) {
        let bytes = std::fs::read(&fixture.path).expect("read entry");
        let lt_count = u64::from_le_bytes(bytes[120..128].try_into().unwrap());
        if lt_count == 0 {
            bad7.push("7d: the entry holds no cuBLASLt picks, so the pick control would pass vacuously".into());
        }
        expect_stale("7d no picks", &d7d, &fixture, Some(IdentityTweak::NoPicks), &mut bad7);
    }

    // 7e. The reader recognizes an older layout from its magic and version.
    let older = |f: &Path| {
        let mut bytes = std::fs::read(f).expect("read entry");
        bytes[8..12].copy_from_slice(&3u32.to_le_bytes());
        std::fs::write(f, &bytes).expect("write entry");
    };
    let d7e1 = id_dir.join("own-v3");
    let f7e1 = disk_case("7e1", &d7e1, 140, None, false, &mut bad7);
    if let Some(fixture) = &f7e1 {
        older(&fixture.path);
        expect_stale("7e1 own v3", &d7e1, fixture, None, &mut bad7);
    }
    let d7e2 = id_dir.join("other-v3");
    let f7e2 = disk_case("7e2", &d7e2, 150, Some(other_dt), false, &mut bad7);
    if let Some(fixture) = &f7e2 {
        older(&fixture.path);
        expect_stale("7e2 other-model v3", &d7e2, fixture, None, &mut bad7);
    }

    // 7f. A normal reader sees an entry written in trust mode as stale.
    let d7f = id_dir.join("trust-written");
    if let Some(fixture) = disk_case("7f", &d7f, 160, None, true, &mut bad7) {
        expect_stale("7f trust-written", &d7f, &fixture, None, &mut bad7);
    }

    // 7g. The prune removes only stale entries and requires an exclusive lock.
    let d7g_other = id_dir.join("other-kv");
    let f7g_other = disk_case("7g other KV", &d7g_other, 170, Some(other_dt), false, &mut bad7);
    let disk_config = |d: &Path, fixture: &DiskFaultEntry| PrefixConfig {
        checkpoints: 0,
        store_bytes: 0,
        store_dir: Some(d.to_path_buf()),
        store_disk_bytes: fixture.budget,
        ..PrefixConfig::default()
    };
    if let Some(fixture) = &f7a {
        let (_live, eng) = fault_engine("7g normal tier", disk_opts());
        let mut sc = Scheduler::new(eng, 32, 16).expect("scheduler");
        sc.enable_prefix_cache(disk_config(&d7a, fixture)).expect("prefix cache");
        let refusal = PrefixCache::new(sc.engine(), PrefixConfig {
            prune: true,
            identity_tweak: new_epoch,
            ..disk_config(&d7a, fixture)
        });
        match refusal {
            Err(e) if e.contains("needs") && e.contains("to itself") => {}
            Err(e) => bad7.push(format!("7g prune refusal message: {e}")),
            Ok(_) => bad7.push("7g prune was not refused while another tier had the directory open".into()),
        }
        if !fixture.path.exists() {
            bad7.push("7g a refused prune touched a file".into());
        }
    }

    for (what, d, fixture, tweak, want_pruned) in [
        ("7g prune stale epoch", &d7a, &f7a, new_epoch, 1),
        ("7g prune own v3", &d7e1, &f7e1, None, 1),
        ("7g prune other-model v3", &d7e2, &f7e2, None, 1),
        ("7g prune other KV", &d7g_other, &f7g_other, None, 0),
    ] {
        let Some(fixture) = fixture else { continue };
        let (_live, eng) = fault_engine(what, disk_opts());
        let mut sc = Scheduler::new(eng, 32, 16).expect("scheduler");
        let prune_config = PrefixConfig {
            prune: true,
            identity_tweak: tweak,
            ..disk_config(d, fixture)
        };
        if let Err(e) = sc.enable_prefix_cache(prune_config.clone()) {
            bad7.push(format!("{what}: {e}"));
            continue;
        }
        let st = sc.prefix_cache().unwrap().store_stats().unwrap();
        let gone = !fixture.path.exists();
        if st.disk_pruned != want_pruned || gone != (want_pruned == 1) {
            bad7.push(format!("{what}: pruned={} (want {want_pruned}), file_gone={gone}", st.disk_pruned));
        }
        // Open both additional tiers on the live engine. The normal open proves
        // the pruner downgraded its lock. A second prune proves it still holds it.
        match PrefixCache::new(sc.engine(), disk_config(d, fixture)) {
            Ok(tier) => drop(tier),
            Err(e) => bad7.push(format!("{what}: a normal tier was refused while the pruner still held the directory: {e}")),
        }
        match PrefixCache::new(sc.engine(), prune_config) {
            Err(e) if e.contains("needs") && e.contains("to itself") => {}
            Err(e) => bad7.push(format!("{what}: the second prune was refused for the wrong reason: {e}")),
            Ok(_) => bad7.push(format!("{what}: a second prune was accepted while the first pruner still had the directory open")),
        }
    }

    let _ = std::fs::remove_dir_all(&id_dir);
    let s7_ok = bad7.is_empty();
    for b in bad7 {
        fail(format!("section 7: {b}"));
    }
    println!(
        "faults: build identity controls (stale epoch/kernel/picks, trust, older layouts, prune): {}",
        if s7_ok { "ok" } else { "FAILED" }
    );

    if fails == 0 {
        println!("faults: all 7 sections passed");
        println!("prefixcheck: PASS");
    } else {
        println!("prefixcheck: FAIL ({fails})");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg(name: &str) -> ModelConfig {
        let dir = format!("{}/../../tools/oracle/{name}", env!("CARGO_MANIFEST_DIR"));
        ModelConfig::from_dir(Path::new(&dir)).expect("tracked tiny config")
    }

    /// The unfiltered stream `--faults` generated before #142.
    fn unfiltered(vocab: usize, seed: usize, len: usize) -> Vec<u32> {
        let span = vocab - 9;
        (0..len).map(|i| (8 + (seed * 977 + i * 13 + i * i * 7) % span) as u32).collect()
    }

    fn placeholders(cfg: &ModelConfig, toks: &[u32]) -> Vec<usize> {
        toks.iter()
            .enumerate()
            .filter(|(_, &t)| Some(t as u64) == cfg.image_token_id || Some(t as u64) == cfg.video_token_id || cfg.common.eos_token_ids.contains(&t))
            .map(|(i, _)| i)
            .collect()
    }

    #[test]
    fn inkling_text_holds_no_placeholder() {
        let cfg = tiny_cfg("tiny-inkling2");
        let vocab = cfg.common.unpadded_vocab_size;
        // seed 20 (section 3's T1) used to carry the image id at 29 and 58
        assert_eq!(placeholders(&cfg, &unfiltered(vocab, 20, 64)), [29, 58]);
        for len in [64usize, 746] {
            let t = synthetic_text(&cfg, 20, len);
            assert_eq!(t.len(), len);
            assert!(placeholders(&cfg, &t).is_empty());
            assert!(t.iter().all(|&t| (t as usize) < vocab));
            // a shorter prompt is a prefix of a longer one
            assert_eq!(synthetic_text(&cfg, 20, 64), t[..64]);
        }
    }

    #[test]
    fn seed_21_skips_its_first_candidate() {
        let cfg = tiny_cfg("tiny-inkling2");
        let first = unfiltered(cfg.common.unpadded_vocab_size, 21, 1)[0];
        assert_eq!(Some(first as u64), cfg.image_token_id);
        let t = synthetic_text(&cfg, 21, 64);
        assert_eq!(t.len(), 64);
        assert!(placeholders(&cfg, &t).is_empty());
    }

    #[test]
    fn qwen_text_is_unchanged() {
        // Qwen's special ids are all below 8, outside the generator's range
        let cfg = tiny_cfg("tiny-model-mtp");
        let vocab = cfg.common.unpadded_vocab_size;
        for seed in 0..100 {
            assert_eq!(synthetic_text(&cfg, seed, 4096), unfiltered(vocab, seed, 4096));
        }
    }

    #[test]
    fn unusable_configs_are_refused() {
        assert!(synthetic_text_from(9, None, None, &[], 0, 4).is_err());
        // one whole period of candidates is special: nothing this seed can use
        assert!(synthetic_text_from(11, None, None, &[8, 9], 0, 4).is_err());
        assert!(synthetic_text_from(11, None, None, &[8, 9], 0, 0).is_ok());
    }
}
