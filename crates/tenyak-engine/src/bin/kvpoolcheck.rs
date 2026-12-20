//! Pooled KV cache check (`--kv-cache-gb`, `tenyak_engine::kvpool`).
//!
//! 1. **Growth is exact.**  Request A (a prompt crossing four page
//!    boundaries, fed in 512-row chunks, then greedy decoding across
//!    another) runs on the engine directly, once on an engine whose KV cache
//!    is allocated up front and once on one whose pages are mapped call by
//!    call as the sequence grows: every logits row of every call must be
//!    identical bit for bit, and the pooled run must have grown its slot at
//!    least once per page.  **Negative control:** the same pooled run with
//!    the pages under A's first and last prompt rows swapped for fresh zeroed
//!    ones after the prefill (what a growth step that remapped a live page
//!    would do) must differ from the decode on.
//! 2. **Through the scheduler.**  A and a shorter B side by side, with
//!    speculative decoding as configured (MTP k = 1 by default): every logits
//!    row sampled and every token must equal the dense engine's, and every
//!    page but the free slots' first must be released once the requests end.
//!    The sampling hook never returns an end-of-sequence id, so every request
//!    runs to its length and the budget phases below really bind (a tiny
//!    checkpoint's EOS is inside its vocabulary, and greedy decoding would
//!    otherwise end the requests early).
//! 3. **A budget too small for everyone.**  Four requests whose prompts fit
//!    together but whose decoding needs one more page per slot than the
//!    budget has: the youngest are preempted and resumed (re-prefilled), all
//!    four end as the unconstrained run did, the tokens each produced
//!    before the first preemption equal an unconstrained run's, and nothing
//!    but the free slots' first pages is left backed.  Run again with the
//!    prefix cache on: the idle slots' cached pages are evicted to admit the
//!    preempted requests.
//!
//! ```text
//! tools/gpu ./target/release/kvpoolcheck tools/oracle/tiny-model-mtp
//! tools/gpu ./target/release/kvpoolcheck models/qwen4-35b-a3b
//! ```

use std::cell::RefCell;
use std::path::Path;
use std::rc::Rc;

use tenyak_engine::checkkit;
use tenyak_engine::prefix::PrefixConfig;
use tenyak_engine::scheduler::{FinishReason, RequestHooks, SPEC_MAX_K, SPEC_MAX_ROWS};
use tenyak_engine::state::KV_PAD;
use tenyak_engine::{Engine, Scheduler};
use tenyak_model::ModelConfig;

#[derive(Clone, Debug, Default, PartialEq)]
struct Out {
    tokens: Vec<u32>,
    /// FNV-1a of the bits of every logits row sampled from.
    hashes: Vec<u64>,
    finished: Option<FinishReason>,
}

struct Rec {
    out: Rc<RefCell<Out>>,
    /// The checkpoint's end-of-sequence ids: the hook never samples one, so a
    /// request runs to its length and the budget phases below actually fill.
    eos: Vec<u32>,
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
        let t = tenyak_engine::pick::argmax(row);
        if !self.eos.contains(&t) {
            return t;
        }
        tenyak_engine::pick::argmax_excluding(row, &self.eos)
    }
    fn on_token(&mut self, t: u32) -> bool {
        self.out.borrow_mut().tokens.push(t);
        false
    }
    fn on_finish(&mut self, _tokens: &[u32], reason: FinishReason) {
        self.out.borrow_mut().finished = Some(reason);
    }
}

const SLOTS: usize = 4;
const CHUNK: usize = 512;

fn submit(sched: &mut Scheduler, prompt: &[u32], decode: usize, eos: &[u32]) -> (u64, Rc<RefCell<Out>>) {
    let out = Rc::new(RefCell::new(Out::default()));
    let hooks = Rec { out: out.clone(), eos: eos.to_vec() };
    let id = sched
        .submit_with(prompt.to_vec(), decode, Vec::new(), None, Vec::new(), Some(Box::new(hooks)))
        .expect("submit");
    (id, out)
}

fn take(o: &Rc<RefCell<Out>>) -> Out {
    o.borrow().clone()
}

fn main() {
    knobs::scan();
    let mut args: Vec<String> = std::env::args().collect();
    checkkit::init(&mut args, checkkit::Accept::NONE);
    if args.len() < 2 {
        eprintln!("usage: kvpoolcheck <model-dir>");
        std::process::exit(2);
    }
    let dir = Path::new(&args[1]);
    let cfg = ModelConfig::from_dir(dir).expect("config");
    // (`--kv-cache-dtype`: the KV rows' format, as the engines below take it)
    let dtype = checkkit::effective_kv_dtype(&cfg);
    let row = tenyak_engine::state::Qwen4StatePool::kv_row_bytes_for_model(&cfg, dtype).expect("kv row");
    let page = tenyak_cuda::VmmRange::granularity();
    assert!(page > 0, "the CUDA virtual memory API is not available");
    // whole rows per page of KV (a quantised row need not divide the page)
    let r = page / row;
    // request A crosses four page boundaries in prefill and one more while
    // decoding (a slot is backed KV_PAD + SPEC_MAX_K + 1 rows ahead)
    let ahead = KV_PAD + SPEC_MAX_K + 1;
    let n_a = 5 * r - ahead - 40;
    let n_b = n_a * 3 / 5;
    let decode = 96;
    // phase 3: prompts that fit one page with the slack, decoding across it
    let p3 = r - ahead - 64;
    let d3 = 128;
    let max_len = n_a + decode + 2 * ahead;

    let vocab = cfg.common.unpadded_vocab_size as u32;
    let eos = cfg.common.eos_token_ids.clone();
    let ids: Vec<u32> = {
        let text = std::fs::read_to_string("refdata/prompts/prompt-16k.txt").expect("refdata/prompts/prompt-16k.txt");
        let v: Vec<u32> = text.split_whitespace().map(|x| x.parse::<u32>().expect("id") % vocab).collect();
        v.iter().cycle().take(n_a + 4 * p3 + 64).copied().collect()
    };
    let prompt_a = &ids[..n_a];
    let prompt_b = &ids[17..17 + n_b];
    let p3s: Vec<&[u32]> = (0..4).map(|k| &ids[n_a + k * p3..n_a + (k + 1) * p3]).collect();

    let mut fails = 0usize;
    let mut check = |ok: bool, what: &str, detail: String| {
        println!("{} {what}: {detail}", if ok { "PASS" } else { "FAIL" });
        if !ok {
            fails += 1;
        }
    };
    println!(
        "KV {}: page {} KiB = {r} KV rows; A {n_a} tokens, B {n_b}, decode {decode}; phase 3: 4 x {p3} tokens, decode {d3}; spec k {}",
        dtype.name(),
        page / 1024,
        checkkit::spec_k()
    );

    // ---- dense reference --------------------------------------------------
    let run_ab = |sched: &mut Scheduler| -> (Out, Out) {
        let (_, a) = submit(sched, prompt_a, decode, &eos);
        let (_, b) = submit(sched, prompt_b, decode, &eos);
        sched.run_to_idle().expect("run");
        (take(&a), take(&b))
    };
    // request A on the engine directly: the hash of every call's logits, and
    // the index of the first call after the prefill
    let direct = |eng: &mut Engine, remap: bool| -> (Vec<u64>, usize) {
        let slot = eng.new_sequence().expect("slot");
        let mut hashes = Vec::new();
        let mut last = Vec::new();
        for c in prompt_a.chunks(CHUNK) {
            last = eng.forward(slot, c).expect("prefill");
            hashes.push(fnv(&last));
        }
        let n0 = hashes.len();
        if remap {
            let len = eng.seq_len(slot);
            eng.kv_remap_for_test(slot, 0).expect("remap");
            if (len - 1) * row / page != 0 {
                eng.kv_remap_for_test(slot, len - 1).expect("remap");
            }
        }
        let vocab = cfg.common.unpadded_vocab_size;
        for _ in 0..decode {
            let t = tenyak_engine::pick::argmax(&last[last.len() - vocab..]);
            last = eng.forward(slot, &[t]).expect("decode");
            hashes.push(fnv(&last));
        }
        eng.free_sequence(slot);
        eng.kv_release(slot, None).expect("release");
        (hashes, n0)
    };
    let logits = SLOTS.max(SPEC_MAX_K + 1).max(SPEC_MAX_ROWS);
    let mut dense = checkkit::build(checkkit::options(dir, CHUNK, SLOTS, max_len, logits).kv_pool(None)).expect("dense engine");
    let (ref_direct, n0) = direct(&mut dense, false);
    let mut sched = Scheduler::new(dense, CHUNK, CHUNK).expect("scheduler");
    let (ref_a, ref_b) = run_ab(&mut sched);
    // phase 3's unconstrained reference (same schedule up to a preemption),
    // and phase 3 itself, run with the decode-only interleave off: the
    // scenario is about preemption, and with the interleave on the steps of
    // decoders alone make room from idle slots often enough that this budget
    // forces none.  The interleave gets its own run below.
    std::env::set_var("TENYAK_DECODE_STEPS", "0");
    let mut sched3 = Scheduler::new(sched.into_engine(), CHUNK, CHUNK).expect("scheduler");
    std::env::remove_var("TENYAK_DECODE_STEPS");
    let refs3: Vec<Out> = {
        let outs: Vec<_> = p3s.iter().map(|p| submit(&mut sched3, p, d3, &eos).1).collect();
        sched3.run_to_idle().expect("run");
        outs.iter().map(take).collect()
    };

    drop(sched3);

    // ---- 1. growth on the engine, and the negative control -----------------
    let mut eng = checkkit::build(checkkit::options(dir, CHUNK, SLOTS, max_len, logits).kv_pool(Some(64 << 30))).expect("pooled engine");
    let budget = SLOTS * eng.kv_fresh(max_len);
    eng.set_kv_budget(budget).expect("budget");
    let (got, _) = direct(&mut eng, false);
    let st = eng.kv_stats();
    let first = got.iter().zip(&ref_direct).position(|(p, q)| p != q);
    check(
        got == ref_direct,
        "growth: request A on the engine, pooled == dense (every call's logits, bitwise)",
        format!("{} calls{}", got.len(), first.map_or(String::new(), |k| format!("; first differing call {k}"))),
    );
    // pages request A's KV rows (with the slack) span; each one must have
    // been mapped by its own growth step
    let pages = ((n_a + decode + KV_PAD) * row).div_ceil(page);
    check(
        st.grows as usize >= pages,
        "growth: the slot grew step by step",
        format!("{} growth steps for {pages} pages of KV, {:.1} MiB mapped in {:.2} ms", st.grows, st.mapped_bytes as f64 / 1048576.0, st.map_ns as f64 / 1e6),
    );
    check(eng.kv_used() == 0, "growth: every page released", format!("{} bytes backed", eng.kv_used()));
    let (ctl, _) = direct(&mut eng, true);
    let differ = ctl[n0..].iter().zip(&ref_direct[n0..]).position(|(p, q)| p != q);
    check(
        ctl[..n0] == ref_direct[..n0] && differ.is_some(),
        "control: a remapped zeroed page is caught",
        match differ {
            Some(k) => format!("logits differ from decode step {k} on"),
            None => "no call differs: the comparison would not see a lost page".into(),
        },
    );

    // ---- 2. through the scheduler, with speculative decoding ---------------
    let mut sched = Scheduler::new(eng, CHUNK, CHUNK).expect("scheduler");
    let (a, b) = run_ab(&mut sched);
    let same = |x: &Out, y: &Out| {
        let first = x.hashes.iter().zip(&y.hashes).position(|(p, q)| p != q);
        (x == y, format!("{} rows, {} tokens{}", x.hashes.len(), x.tokens.len(), first.map_or(String::new(), |k| format!("; first differing row {k}"))))
    };
    let (ok, d) = same(&a, &ref_a);
    check(ok, "scheduler: request A, pooled == dense (logits rows bitwise, tokens)", d);
    let (ok, d) = same(&b, &ref_b);
    check(ok, "scheduler: request B, pooled == dense", d);
    // a free slot keeps the first page of each buffer and layer
    let floor = SLOTS * sched.engine().kv_fresh(0);
    check(
        sched.engine().kv_used() <= floor,
        "scheduler: every page past the free slots' first released when the requests ended",
        format!("{} bytes backed, at most {floor}", sched.engine().kv_used()),
    );

    // ---- 3. a budget too small for all four to grow -----------------------
    // The scenario is about preemption, so it runs with the decode-only
    // interleave off (`TENYAK_DECODE_STEPS=0`), the schedule it was written
    // for: with the interleave on, the steps of decoders alone make room
    // from idle slots more often and this budget no longer forces a
    // preemption.  The interleave gets its own run below.
    for prefix in [false, true] {
        let mut eng = sched.into_engine();
        // the four prompts, plus room for one slot's growth past its page
        let fit = eng.kv_fresh(p3);
        let grown = eng.kv_fresh(p3 + d3);
        eng.set_kv_budget(SLOTS * fit + (grown - fit)).expect("budget");
        std::env::set_var("TENYAK_DECODE_STEPS", "0");
        sched = Scheduler::new(eng, CHUNK, CHUNK).expect("scheduler");
        std::env::remove_var("TENYAK_DECODE_STEPS");
        if prefix {
            // no tail cache point: with quantised KV rows the prompts pass
            // `tail_min_prompt`, and a split prefill is not bit-identical to
            // the unconstrained run's
            let cfg = PrefixConfig { checkpoints: 1, tail_min_prompt: usize::MAX, ..PrefixConfig::default() };
            sched.enable_prefix_cache(cfg).expect("prefix cache");
        }
        let outs: Vec<_> = p3s.iter().map(|p| submit(&mut sched, p, d3, &eos).1).collect();
        // tokens each had when the first preemption happened
        let mut at_preempt: Option<Vec<usize>> = None;
        while !sched.is_idle() {
            let before: Vec<usize> = outs.iter().map(|o| o.borrow().tokens.len()).collect();
            sched.step().expect("step");
            if at_preempt.is_none() && sched.kv_counts().preemptions > 0 {
                at_preempt = Some(before);
            }
        }
        let k = sched.kv_counts();
        let got: Vec<Out> = outs.iter().map(take).collect();
        let tag = if prefix { "budget (prefix cache on)" } else { "budget" };
        // as the unconstrained run ended
        let complete = got.iter().zip(&refs3).all(|(o, r)| o.tokens.len() == r.tokens.len() && o.finished == r.finished && o.finished.is_some());
        check(
            complete && k.preemptions >= 1 && k.unfit == 0,
            &format!("{tag}: all four end as unconstrained although the budget holds the growth of one"),
            format!(
                "{} preemptions, {} evictions, {} unfit; tokens {:?}",
                k.preemptions,
                k.evictions,
                k.unfit,
                got.iter().map(|o| o.tokens.len()).collect::<Vec<_>>()
            ),
        );
        let upto = at_preempt.unwrap_or_default();
        let agree = got.iter().zip(&refs3).zip(&upto).all(|((g, r), &n)| g.tokens[..n.min(g.tokens.len())] == r.tokens[..n.min(r.tokens.len())]);
        let after: Vec<usize> = got
            .iter()
            .zip(&refs3)
            .map(|(g, r)| g.tokens.iter().zip(&r.tokens).take_while(|(a, b)| a == b).count())
            .collect();
        check(
            agree && !upto.is_empty(),
            &format!("{tag}: before the first preemption every request matches the unconstrained run"),
            format!("tokens before it {upto:?}; identical prefix over the whole run {after:?} of {d3}"),
        );
        if prefix {
            check(k.evictions >= 1, &format!("{tag}: idle slots' cached pages were evicted to admit"), format!("{} evictions", k.evictions));
            // what the cache still holds may stay; it must fit the budget
            let e = sched.engine();
            check(e.kv_used() <= e.kv_budget().unwrap_or(0), &format!("{tag}: within the budget"), format!("{} of {} bytes", e.kv_used(), e.kv_budget().unwrap_or(0)));
        } else {
            let e = sched.engine();
            check(e.kv_used() <= floor, &format!("{tag}: every page past the free slots' first released"), format!("{} bytes backed, at most {floor}", e.kv_used()));
        }
    }

    // ---- 4. the same budget with the decode-only interleave on ------------
    // (its default): the four requests must still end as the unconstrained
    // run did, inside the budget, with room made by preempting or by
    // evicting idle slots.
    {
        let mut eng = sched.into_engine();
        let fit = eng.kv_fresh(p3);
        let grown = eng.kv_fresh(p3 + d3);
        eng.set_kv_budget(SLOTS * fit + (grown - fit)).expect("budget");
        std::env::set_var("TENYAK_DECODE_STEPS", "2");
        let mut sched = Scheduler::new(eng, CHUNK, CHUNK).expect("scheduler");
        std::env::remove_var("TENYAK_DECODE_STEPS");
        let outs: Vec<_> = p3s.iter().map(|p| submit(&mut sched, p, d3, &eos).1).collect();
        // steps of decoders alone, and steps that carry both kinds of row
        let (mut decode_only, mut mixed) = (0usize, 0usize);
        while !sched.is_idle() {
            let r = sched.step().expect("step");
            if r.decoding > 0 && r.prefilling == 0 {
                decode_only += 1;
            }
            if r.decoding > 0 && r.prefilling > 0 {
                mixed += 1;
            }
        }
        let k = sched.kv_counts();
        let got: Vec<Out> = outs.iter().map(take).collect();
        let complete = got.iter().zip(&refs3).all(|(o, r)| o.tokens.len() == r.tokens.len() && o.finished == r.finished && o.finished.is_some());
        let e = sched.engine();
        check(
            complete && k.unfit == 0 && k.preemptions + k.evictions >= 1 && e.kv_used() <= e.kv_budget().unwrap_or(0)
                && decode_only > 0 && mixed == 0,
            "budget, decode-only steps interleaved: all four end as unconstrained, within the budget",
            format!(
                "{} preemptions, {} evictions, {} unfit; {} of {} bytes; {} decode-only steps, {} mixed; tokens {:?}",
                k.preemptions,
                k.evictions,
                k.unfit,
                e.kv_used(),
                e.kv_budget().unwrap_or(0),
                decode_only,
                mixed,
                got.iter().map(|o| o.tokens.len()).collect::<Vec<_>>()
            ),
        );
    }

    // ---- appended block: the per-slot KV floor report matches the engine
    // and the needed budget is exact (issue #136) ---------------------------
    {
        let feng = checkkit::build(checkkit::options(dir, CHUNK, SLOTS, max_len, logits).kv_pool(Some(64 << 30)))
            .expect("floor report engine");
        let rows = (max_len / 2).max(1);
        match feng.memory_plan().kv_floor_report(rows) {
            Ok(rep) => {
                check(
                    rep.floor_bytes == feng.kv_fresh(rows) as u64,
                    "floor: report floor_bytes equals kv_fresh(rows)",
                    format!("{} vs {}", rep.floor_bytes, feng.kv_fresh(rows)),
                );
                check(
                    rep.needed >= feng.kv_fresh(max_len) as u64 + (SLOTS - 1) as u64 * rep.floor_bytes,
                    "floor: needed covers one max-context slot plus the other floors",
                    format!("needed={} floor={} reach={}", rep.needed, rep.floor_bytes, rep.reach),
                );
                let max_fresh = feng.kv_fresh(max_len) as u64;
                let slots_minus_1 = (SLOTS as u64).saturating_sub(1);
                let cap_needed = rep.needed.saturating_sub(slots_minus_1 * rep.floor_bytes);
                check(
                    cap_needed == max_fresh && cap_needed.saturating_sub(1) < max_fresh,
                    "floor: needed budget admits a max-context slot and needed - 1 does not",
                    format!("needed={} slot_cap_at_needed={} max_fresh={}", rep.needed, cap_needed, max_fresh),
                );
            }
            Err(e) => check(false, "floor: report", e.to_string()),
        }
    }

    if fails > 0 {
        println!("kvpoolcheck: {fails} FAILED");
        std::process::exit(1);
    }
    println!("kvpoolcheck: all passed");
}
