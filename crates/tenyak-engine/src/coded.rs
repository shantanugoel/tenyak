//! Lossless 12-bit coded copies of the dense decode weights (#60; see `docs/CONFIG.md`
//! `TENYAK_CODED` and `crates/tenyak-cuda/src/coded.rs`).
//!
//! Which tensors, when, and how it stays off the boot path:
//!
//! * **Plan** ([`CodedState::new`]) is metadata only: tensor shapes from the store's
//!   index, no I/O, no allocation.  `planned_bytes()` is what `Qwen4Runner::build`
//!   subtracts from the warm budget before `set_warm_budget`, so the warmer never
//!   promotes into the bytes the slab will take.
//! * **Pack** starts after a forward call has returned, every warmable tensor is
//!   resident and no warmer runs (the point `release_expert_warmer` already marks):
//!   one `cudaMalloc` for the slab, then device kernels on a side stream, advanced a phase
//!   per forward call with event queries ([`CodedState::advance`]); nothing blocks.
//! * **Switch** happens at a step boundary.  CUDA graphs are captured only once the state
//!   [`settled`](CodedState::settled) (packed, or coding is off), so no graph ever holds a
//!   pre-switch pointer and no capture overlaps the packer's `cudaMalloc`.
//!
//! The raw weights stay resident: prefill, `T > 16` and every non-decode reader use them.

use std::time::Instant;

use tenyak_cuda::coded::{self, CodedMat, CodedPacker, CodedSet, PackItem, W};
use tenyak_model::{Dtype, ModelStore};

use crate::memguard;
use crate::weights::Weights;

/// `TENYAK_CODED`: `0` off, `1` on (the default), `force` also codes every matrix that can be
/// (the tiny oracle model's, whose shapes are below the perf thresholds), `zero-trailer` is the
/// packer-side negative control (every escape count zeroed: outputs must then differ).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CodedMode {
    Off,
    On,
    Force,
    ZeroTrailer,
}

/// What a benchmark can see of the coded copy (`Engine::coded_phase`): where the pack is, or
/// that there is nothing to pack.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CodedPhase {
    /// the model has no coded copy (Inkling, until #69): nothing to wait for
    Absent,
    /// not coding this run
    Off,
    Pending,
    Packing,
    Ready,
}

/// Whether the coded slab fits this run, decided up front from the plan so it never steals
/// from the expert warmer: `Some(reason)` when coding must be off.  Shared by
/// `Qwen4Runner::build` and `memplan`.
///
/// * `base_claimed`: what the engine claims without the slab (state pool, KV cache, workspace,
///   the 8 GiB margin the warm budget keeps).
/// * `warmable`: the bytes this process promotes itself (0 for weights imported from a holder).
/// * `resident`: of those, already resident.  `mem_available`: `/proc/meminfo`, `None` skips
///   that check (`memplan` does not know the load of the box it will run on).
pub fn headroom_verdict(total_mem: u64, base_claimed: u64, warmable: u64, resident: u64, planned: u64, mem_available: Option<u64>) -> Option<String> {
    if planned == 0 {
        return None;
    }
    let budget_with = total_mem.saturating_sub(base_claimed.saturating_add(planned));
    if budget_with < warmable {
        let budget_without = total_mem.saturating_sub(base_claimed);
        return Some(format!(
            "the {:.2} GiB coded slab would cut the warm budget to {:.1} GiB, below the {:.1} GiB of warmable weights \
             (without it: {:.1} GiB); the weights keep the memory, decoding stays on the raw copy",
            memguard::gib(planned),
            memguard::gib(budget_with),
            memguard::gib(warmable),
            memguard::gib(budget_without)
        ));
    }
    if let Some(avail) = mem_available {
        let need = warmable.saturating_sub(resident).saturating_add(planned);
        if need.saturating_add(memguard::MARGIN) > avail && !std::env::var("TENYAK_SKIP_MEMGUARD").is_ok_and(|v| v == "1") {
            return Some(format!(
                "the {:.2} GiB coded slab plus the {:.1} GiB of weights still to load would leave less than the {:.1} GiB margin \
                 (MemAvailable {:.1} GiB); decoding stays on the raw copy",
                memguard::gib(planned),
                memguard::gib(warmable.saturating_sub(resident)),
                memguard::gib(memguard::MARGIN),
                memguard::gib(avail)
            ));
        }
    }
    None
}

pub fn coded_mode() -> CodedMode {
    match std::env::var("TENYAK_CODED").ok().as_deref() {
        Some("0") | Some("off") | Some("false") => CodedMode::Off,
        Some("force") => CodedMode::Force,
        Some("zero-trailer") => CodedMode::ZeroTrailer,
        _ => CodedMode::On,
    }
}

#[derive(Clone, Copy, Debug)]
struct PlanItem {
    key: usize,
    n: usize,
    k: usize,
    ks: i32,
}

enum Phase {
    /// waiting for the first forward to finish and the weights to be resident
    Pending,
    Packing(Box<CodedPacker>),
    Ready(CodedSet),
    /// not coding this run: the reason, logged once
    Off,
}

pub struct CodedState {
    mode: CodedMode,
    plan: Vec<PlanItem>,
    /// tensors of the MTP head: coded like the rest, but plain decode never reads them, so the
    /// `[coded]` line's byte counts (and `tools/prof/floor.py`) leave them out
    mtp_keys: Vec<usize>,
    phase: Phase,
    started: Option<Instant>,
    /// seconds `CodedPacker::start` held the calling thread (the slab allocation and the queueing)
    blocked_s: f64,
    pub ready_after_s: Option<f64>,
}

impl CodedState {
    /// Metadata only: no I/O, no device allocation.
    pub fn new(w: &Weights, store: &ModelStore, mode: CodedMode) -> Self {
        // `zero-trailer` is `force` with the trailers zeroed; `force` lifts the shape thresholds
        // only: the escape / raw-block rule still decides per matrix
        let force = matches!(mode, CodedMode::Force | CodedMode::ZeroTrailer);
        let mut plan = Vec::new();
        let mut mtp_keys = Vec::new();
        let infos = store.infos();
        let mut add = |id: usize, mtp: bool| {
            let i = &infos[id];
            // a weight the store does not warm (the MTP head when the drafter is DFlash2 or
            // TENYAK_MTP=0) is never read: it gets no coded copy and is not promoted for one
            if !store.should_warm(i) {
                return;
            }
            if i.dtype != Dtype::BF16 || i.shape.len() != 2 || !i.is_contiguous() {
                return;
            }
            let (n, k) = (i.shape[0], i.shape[1]);
            if let Some(ks) = coded::plan_ks(n, k, force) {
                plan.push(PlanItem { key: id, n, k, ks });
                if mtp {
                    mtp_keys.push(id);
                }
            }
        };
        if mode != CodedMode::Off {
            add(w.lm_head, false);
            for l in &w.layers {
                if let Some(g) = &l.gdn {
                    add(g.in_proj_qkv, false);
                    add(g.in_proj_z, false);
                    add(g.out_proj, false);
                }
                if let Some(q) = &l.qsa {
                    add(q.q_proj, false);
                    add(q.o_proj, false);
                }
                if let Some(p) = &l.ple {
                    add(p.key_proj, false);
                    add(p.value_proj, false);
                }
            }
            if let Some(m) = &w.mtp {
                add(m.qsa.q_proj, true);
                add(m.qsa.o_proj, true);
            }
        }
        let phase = if plan.is_empty() { Phase::Off } else { Phase::Pending };
        Self { mode, plan, mtp_keys, phase, started: None, blocked_s: 0.0, ready_after_s: None }
    }

    /// Device bytes the slab will take, exact from shapes (0 when coding is off).
    pub fn planned_bytes(&self) -> usize {
        if self.plan.is_empty() {
            return 0;
        }
        let shapes: Vec<(usize, usize, i32)> = self.plan.iter().map(|p| (p.n, p.k, p.ks)).collect();
        coded::slab_bytes(&shapes)
    }

    /// No further state change: packed, or not coding.  Graph capture waits for this.
    pub fn settled(&self) -> bool {
        matches!(self.phase, Phase::Ready(_) | Phase::Off)
    }

    pub fn ready(&self) -> bool {
        matches!(self.phase, Phase::Ready(_))
    }

    /// Where the pack is, for a benchmark's `state` line.
    pub fn phase(&self) -> CodedPhase {
        match self.phase {
            Phase::Pending => CodedPhase::Pending,
            Phase::Packing(_) => CodedPhase::Packing,
            Phase::Ready(_) => CodedPhase::Ready,
            Phase::Off => CodedPhase::Off,
        }
    }

    /// Matrices with a coded copy.
    pub fn len(&self) -> usize {
        match &self.phase {
            Phase::Ready(s) => s.len(),
            _ => 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The coded copy of tensor `id`, once packed.
    pub fn get(&self, id: usize) -> Option<&CodedMat> {
        match &self.phase {
            Phase::Ready(s) => s.get(id),
            _ => None,
        }
    }

    /// The weight operand for tensor `id`, whose raw device copy is `raw`.
    pub fn w(&self, id: usize, raw: *const std::os::raw::c_void) -> W<'_> {
        match self.get(id) {
            Some(c) => W::Coded { raw, c },
            None => W::Raw(raw),
        }
    }

    /// Called after every forward call: starts the pack once the weights are resident, then
    /// moves it a phase when the side stream finished the last one.  Never blocks.
    pub fn advance(&mut self, store: &ModelStore) {
        let next = match std::mem::replace(&mut self.phase, Phase::Off) {
            Phase::Pending => {
                // the test modes must not miss the window: a check that runs a handful of forwards would
                // otherwise finish before the warmer has made the weights resident
                if matches!(self.mode, CodedMode::Force | CodedMode::ZeroTrailer) {
                    let t0 = Instant::now();
                    while store.warming() && !store.all_resident() && t0.elapsed().as_secs() < 180 {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                }
                if !store.all_resident() || store.warming() {
                    Phase::Pending
                } else {
                    match self.start(store) {
                        // the test modes pack synchronously: a check must run on coded weights from its second forward on
                        Ok(mut p) if matches!(self.mode, CodedMode::Force | CodedMode::ZeroTrailer) => match p.wait() {
                            Ok(()) => self.finish(p),
                            Err(e) => {
                                eprintln!("[coded] off: {e}");
                                Phase::Off
                            }
                        },
                        Ok(p) => Phase::Packing(Box::new(p)),
                        Err(e) => {
                            eprintln!("[coded] off: {e}");
                            Phase::Off
                        }
                    }
                }
            }
            Phase::Packing(mut p) => match p.poll() {
                Ok(false) => Phase::Packing(p),
                Ok(true) => self.finish(*p),
                Err(e) => {
                    eprintln!("[coded] off: {e}");
                    Phase::Off
                }
            },
            other => other,
        };
        self.phase = next;
    }

    /// Wait for the pack (benchmarks and tests that must not time a raw/coded mix).
    ///
    /// Never spins for nothing: while a warmer runs it waits for it (up to 300 s, then `Err`);
    /// with no warmer and the weights not resident (`TENYAK_WARM=0`, or a warm budget that
    /// halted it) nothing will start the pack, so it logs that and returns `Ok` at once, the
    /// caller then times the raw weights.
    pub fn wait(&mut self, store: &ModelStore) -> Result<(), String> {
        let t0 = Instant::now();
        while !self.settled() {
            if let Phase::Packing(p) = &mut self.phase {
                let _ = p.wait();
            }
            self.advance(store);
            if matches!(self.phase, Phase::Pending) {
                if !store.warming() && !store.all_resident() {
                    eprintln!(
                        "[coded] not waiting for the pack: no warmer is running and the weights are not all resident \
                         (TENYAK_WARM=0, or the warm budget halted the warmer), so it cannot start; decoding on the raw weights"
                    );
                    return Ok(());
                }
                if t0.elapsed().as_secs() >= 300 {
                    return Err("coded: the weights did not become resident within 300 s".into());
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        Ok(())
    }

    /// Turn coding off for this run (before any allocation), logging why once.  `planned_bytes()`
    /// is 0 afterwards, so the warm budget is not reduced for a slab that will never exist.
    pub fn disable(&mut self, reason: &str) {
        if matches!(self.phase, Phase::Off) {
            return;
        }
        eprintln!("[coded] off for this run: {reason}");
        self.plan.clear();
        self.phase = Phase::Off;
    }

    fn start(&mut self, store: &ModelStore) -> Result<CodedPacker, String> {
        let bytes = self.planned_bytes() as u64;
        // the slab is allocated now, with the weights resident: it must leave the box its margin
        memguard::check_fits_margin(bytes, memguard::MARGIN, "the coded weight copy")?;
        let mut items = Vec::with_capacity(self.plan.len());
        for p in &self.plan {
            let w = store.device_ptr(p.key)?;
            items.push(PackItem { key: p.key, w: w as *const _, n: p.n, k: p.k, ks: p.ks });
        }
        let t0 = Instant::now();
        self.started = Some(t0);
        let p = CodedPacker::start(items, self.mode == CodedMode::ZeroTrailer);
        self.blocked_s = t0.elapsed().as_secs_f64();
        p
    }

    fn finish(&mut self, p: CodedPacker) -> Phase {
        let set = p.into_set();
        let accepted = set.report.iter().filter(|r| r.accepted).count();
        let raw_blocks: u64 = set.report.iter().map(|r| r.raw_blocks).sum();
        let esc: u64 = set.report.iter().map(|r| r.escapes).sum();
        let weights: u64 = set.report.iter().map(|r| (r.n * r.k) as u64).sum();
        // what a plain decode token reads of the accepted matrices, exact: a coded matrix streams
        // `blocks` x 1552 B plus 2048 B per raw-flagged block (the kernel fetches the block first,
        // then branches to the raw table), against `n * k * 2` B of bf16.  `set.bytes` is the slab
        // (2 MiB-aligned items, a raw-table reserve per item), not bytes read.  MTP-head matrices
        // are left out: plain decode does not read them.
        let (mut raw_replaced, mut coded_read, mut counted) = (0u64, 0u64, 0usize);
        for r in set.report.iter().filter(|r| r.accepted && !self.mtp_keys.contains(&r.key)) {
            raw_replaced += (r.n * r.k * 2) as u64;
            coded_read += r.blocks * coded::BLK as u64 + r.raw_blocks * coded::RAW_BLK_BYTES as u64;
            counted += 1;
        }
        eprintln!(
            "[coded] {accepted}/{} matrices coded, slab {:.2} GiB, {esc} escapes in {weights} weights, {raw_blocks} raw blocks, packed in {:.0} ms (side stream; the first forward waited {:.0} ms to start it); plain decode reads: {counted} matrices, raw_replaced_bytes={raw_replaced} coded_read_bytes={coded_read}",
            set.report.len(),
            set.bytes as f64 / (1u64 << 30) as f64,
            set.seconds * 1e3,
            self.blocked_s * 1e3
        );
        for r in set.report.iter().filter(|r| !r.accepted) {
            eprintln!("[coded] kept raw: tensor {} {}x{}: {} escapes, {} raw blocks of {}", r.key, r.n, r.k, r.escapes, r.raw_blocks, r.blocks);
        }
        self.ready_after_s = self.started.map(|t| t.elapsed().as_secs_f64());
        if accepted == 0 {
            Phase::Off
        } else {
            Phase::Ready(set)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::headroom_verdict;

    const GIB: u64 = 1 << 30;
    fn g(x: f64) -> u64 {
        (x * GIB as f64) as u64
    }

    /// `tools/longruns 4x512k`, BF16 KV, 8192 rows: 41.49 GiB of state, 1.83 GiB of workspace, the warmer's 8 GiB
    /// margin, 67.7 GiB of weights on a 121.6 GiB box.  The slab would cut the warm budget to 67.48 GiB.
    #[test]
    fn slab_that_starves_the_warmer_turns_coding_off() {
        let base = g(41.49 + 1.83 + 8.0);
        let why = headroom_verdict(g(121.6), base, g(67.7), 0, g(2.80), None).expect("must refuse");
        assert!(why.contains("warm budget"), "{why}");
        // the same box with a 4096-row workspace leaves the warmer its budget
        assert!(headroom_verdict(g(121.6), g(41.49 + 0.83 + 8.0), g(67.7), 0, g(2.80), None).is_none());
        // weights imported from a holder are not this process's to warm: only the memory margin applies
        assert!(headroom_verdict(g(121.6), base, 0, 0, g(2.80), None).is_none());
        // nothing planned, nothing to decide
        assert!(headroom_verdict(g(121.6), base, g(67.7), 0, 0, None).is_none());
    }

    #[test]
    fn slab_that_breaches_the_margin_turns_coding_off() {
        // 67.7 GiB still to load + 2.8 GiB slab + the 4 GiB margin needs 74.5 GiB of MemAvailable
        assert!(headroom_verdict(g(121.6), g(30.0), g(67.7), 0, g(2.80), Some(g(74.0))).is_some());
        assert!(headroom_verdict(g(121.6), g(30.0), g(67.7), 0, g(2.80), Some(g(75.0))).is_none());
        // weights already resident count nothing against it
        assert!(headroom_verdict(g(121.6), g(30.0), g(67.7), g(67.7), g(2.80), Some(g(7.0))).is_none());
        assert!(headroom_verdict(g(121.6), g(30.0), g(67.7), g(67.7), g(2.80), Some(g(6.0))).is_some());
    }
}
