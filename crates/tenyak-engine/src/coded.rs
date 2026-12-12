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
    phase: Phase,
    /// forwards that have returned (the pack starts after the first)
    forwards: u64,
    started: Option<Instant>,
    /// seconds `CodedPacker::start` held the calling thread (the slab allocation and the queueing)
    blocked_s: f64,
    pub ready_after_s: Option<f64>,
}

impl CodedState {
    /// Metadata only: no I/O, no device allocation.
    pub fn new(w: &Weights, store: &ModelStore, mode: CodedMode) -> Self {
        let force = mode == CodedMode::Force;
        let mut plan = Vec::new();
        let infos = store.infos();
        let mut add = |id: usize| {
            let i = &infos[id];
            if i.dtype != Dtype::BF16 || i.shape.len() != 2 || !i.is_contiguous() {
                return;
            }
            let (n, k) = (i.shape[0], i.shape[1]);
            if let Some(ks) = coded::plan_ks(n, k, force) {
                plan.push(PlanItem { key: id, n, k, ks });
            }
        };
        if mode != CodedMode::Off {
            add(w.lm_head);
            for l in &w.layers {
                if let Some(g) = &l.gdn {
                    add(g.in_proj_qkv);
                    add(g.in_proj_z);
                    add(g.out_proj);
                }
                if let Some(q) = &l.qsa {
                    add(q.q_proj);
                    add(q.o_proj);
                }
                if let Some(p) = &l.ple {
                    add(p.key_proj);
                    add(p.value_proj);
                }
            }
            if let Some(m) = &w.mtp {
                add(m.qsa.q_proj);
                add(m.qsa.o_proj);
            }
        }
        let phase = if plan.is_empty() { Phase::Off } else { Phase::Pending };
        Self { mode, plan, phase, forwards: 0, started: None, blocked_s: 0.0, ready_after_s: None }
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
        self.forwards += 1;
        let next = match std::mem::replace(&mut self.phase, Phase::Off) {
            Phase::Pending => {
                // the test modes must not miss the window: a check that runs a handful of forwards would
                // otherwise finish before the warmer has made the weights resident
                if matches!(self.mode, CodedMode::Force | CodedMode::ZeroTrailer) {
                    let t0 = Instant::now();
                    while (!store.all_resident() || store.warming()) && t0.elapsed().as_secs() < 180 {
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
    pub fn wait(&mut self, store: &ModelStore) -> Result<(), String> {
        let mut spins = 0u32;
        while !self.settled() {
            if let Phase::Packing(p) = &mut self.phase {
                let _ = p.wait();
            }
            self.advance(store);
            if matches!(self.phase, Phase::Pending) {
                spins += 1;
                if spins > 20_000 {
                    return Err("coded: the weights never became resident".into());
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
        Ok(())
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
        eprintln!(
            "[coded] {accepted}/{} matrices coded, slab {:.2} GiB, {esc} escapes in {weights} weights, {raw_blocks} raw blocks, packed in {:.0} ms (side stream; the first forward waited {:.0} ms to start it)",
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
