//! Lossless 12-bit coded copies of the dense decode weights and of the hyper-connection down / up
//! weights (#60, #71; see `docs/CONFIG.md` `TENYAK_CODED` and `crates/tenyak-cuda/src/coded.rs`).
//!
//! The dense matrices are `lm_head`, GDN `in_proj_qkv` / `in_proj_z` / `out_proj`, QSA `q_proj` /
//! `o_proj`, the PLE key / value projections and the MTP head's QSA projections.  The hyper-connection
//! (HC) matrices are every layer's attention and MLP `input_mix_weight_down` / `_up` and the final
//! mixer's, read by the decode-sized HC kernels (`T <= 16`; `up` is packed as the flat matrix
//! `[hc*h*lowr/1024, 1024]`, see [`tenyak_cuda::coded::plan_hc_up`]).  HC is a separate plan
//! (`hc_plan`): it is the first thing to go when memory is short, and never takes the dense copy with it.
//!
//! Which tensors, when, and how it stays off the boot path:
//!
//! * **Plan** ([`CodedState::from_sources`]; Qwen4 goes through [`CodedState::new`]) is metadata
//!   only: tensor shapes from the store's index, no I/O, no allocation.  A source is a store
//!   tensor or rows of a runner-owned device buffer ([`CodedSource`]); buffer sources over one
//!   buffer are packed once and each reads its rows through a row view
//!   ([`CodedMat::rows`](tenyak_cuda::coded::CodedMat::rows)).  `planned_bytes()` is what
//!   `Qwen4Runner::build` subtracts from the warm budget before `set_warm_budget`, so the warmer
//!   never promotes into the bytes the slab will take.
//! * **Pack** starts after a forward call has returned, every warmable tensor is
//!   resident and no warmer runs (the point `release_expert_warmer` already marks):
//!   one `cudaMalloc` for the slab, then device kernels on a side stream, advanced a phase
//!   per forward call with event queries ([`CodedState::advance`]); nothing blocks.
//! * **Switch** happens at a step boundary.  CUDA graphs are captured only once the state
//!   [`settled`](CodedState::settled) (packed, or coding is off), so no graph ever holds a
//!   pre-switch pointer and no capture overlaps the packer's `cudaMalloc`.
//!
//! The raw weights stay resident: prefill, `T > 16` and every non-decode reader use them.

use std::collections::{HashMap, HashSet};
use std::os::raw::c_void;
use std::sync::Arc;
use std::time::Instant;

use knobs::Ns;
use tenyak_cuda::coded::{self, CodedMat, CodedPacker, CodedSet, PackItem, W};
use tenyak_model::{Dtype, ModelStore, TextConfig};

use crate::hc::HcCoded;
use crate::memguard;
use crate::weights::{HcWeights, Qwen4Weights};

/// `TENYAK_CODED`: `0` off, `1` on (the default).  The two test modes are namespace keys:
/// `TENYAK_CHECK=coded-force` lifts the shape and byte thresholds, so it also codes every matrix the
/// format can hold (the tiny oracle model's, whose shapes are below the perf thresholds and whose coded
/// rows are bigger than raw), and `TENYAK_CHECK=coded-zero-trailer` is the packer-side negative control
/// (`coded-force` with every escape count zeroed: outputs must then differ).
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
    /// the model has no coded copy: nothing to wait for
    Absent,
    /// not coding this run
    Off,
    Pending,
    Packing,
    Ready,
}

pub fn coded_mode() -> CodedMode {
    // the namespace keys first
    if knobs::ns::flag(Ns::Check, "coded-zero-trailer") {
        return CodedMode::ZeroTrailer;
    }
    if knobs::ns::flag(Ns::Check, "coded-force") {
        return CodedMode::Force;
    }
    match std::env::var("TENYAK_CODED").ok().as_deref() {
        Some("0") | Some("off") | Some("false") => CodedMode::Off,
        _ => CodedMode::On,
    }
}

/// Where a planned matrix's bf16 rows live.
#[derive(Clone, Copy, Debug)]
pub enum CodedSource {
    /// A store tensor: planned only when the store warms it and it is 2-D, BF16 and contiguous; its device
    /// pointer is read when the pack starts.
    Store(usize),
    /// A row view of a warmed BF16 store tensor. The store concatenates fused
    /// pieces on the device. Views of one tensor pack the hull of their rows.
    StoreRows { id: usize, n: usize, k: usize, row_offset: usize },
    /// Rows `row_offset .. row_offset + n` of a runner-owned row-major `[*, k]` BF16 device buffer that starts
    /// at `ptr` (the buffer's start, not the rows').  Buffer sources with the same `ptr` and `k` are packed
    /// once, over the hull of their rows, and each gets a row view.
    /// The buffer must stay allocated and unchanged while the state lives, because the
    /// packer's side stream reads it: declare the `CodedState` field before the buffers in the owner, so it
    /// drops first.  `ptr` must be 16-byte aligned (a null or misaligned buffer is not planned).
    Buffer { ptr: *const c_void, n: usize, k: usize, row_offset: usize },
}

/// What [`CodedState::get`] and [`CodedState::w`] look a planned matrix up by.  Qwen4: the store tensor id.
/// Keys are unique per state.  `plain_decode: false` (the MTP head) leaves it out of the `[coded]` line's
/// plain-decode byte counts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodedLabel {
    pub key: usize,
    pub plain_decode: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ItemSrc {
    Store(usize),
    StoreView { id: usize, offset: usize },
    /// the device pointer of the item's first row (already offset to the hull's first row)
    Ptr(*const c_void),
}

/// One matrix the packer packs.  `key` is the packer's key (`kept raw: tensor <key>`): Qwen4's store tensor
/// id, a buffer group's first label key.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PlanItem {
    key: usize,
    src: ItemSrc,
    n: usize,
    k: usize,
    ks: i32,
    plain_decode: bool,
    /// raw blocks (percent) the packer's speed rule admits for this matrix: the dense GEMM's
    /// [`coded::MAX_RAW_BLOCK_PCT`], or [`coded::HC_RAW_BLOCK_PCT`] for a hyper-connection one
    raw_pct: u64,
}

/// Where a label's rows sit in a packed item: rows `row0 .. row0 + n` of `plan[item]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LabelView {
    key: usize,
    item: usize,
    row0: usize,
    n: usize,
}

/// A planned source after the store eligibility filter.
#[derive(Clone, Copy, Debug)]
enum Entry {
    Store { id: usize, n: usize, k: usize },
    View { backing: Backing, n: usize, k: usize, row_offset: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backing {
    Store(usize),
    Buffer(*const c_void),
}

struct Member {
    label: CodedLabel,
    n: usize,
    row_offset: usize,
}

/// Row views over one device buffer or store tensor and K.
struct Group {
    backing: Backing,
    k: usize,
    members: Vec<Member>,
}

fn assert_unique_keys(keys: impl Iterator<Item = usize>) {
    let mut seen = HashSet::new();
    for key in keys {
        assert!(seen.insert(key), "coded: label key {key} is used twice (a key names one planned matrix)");
    }
}

/// The pure planner: which matrices are packed, in what order, and where each label's rows are.
/// Store entries get one item each, in input order (the key is the label's key, so Qwen4's pack key stays
/// the tensor id).  A buffer group takes the place of its first member and becomes one item over the hull of
/// the members it serves, see [`plan_group`].
fn plan_entries(entries: Vec<(CodedLabel, Entry)>, force: bool) -> (Vec<PlanItem>, Vec<LabelView>) {
    assert_unique_keys(entries.iter().map(|(l, _)| l.key));
    enum Slot {
        Store(CodedLabel, usize, usize, usize),
        Group(usize),
    }
    let mut slots = Vec::new();
    let mut groups: Vec<Group> = Vec::new();
    for (label, e) in entries {
        match e {
            Entry::Store { id, n, k } => slots.push(Slot::Store(label, id, n, k)),
            Entry::View { backing, n, k, row_offset } => {
                let m = Member { label, n, row_offset };
                match groups.iter().position(|g| g.backing == backing && g.k == k) {
                    Some(i) => groups[i].members.push(m),
                    None => {
                        groups.push(Group { backing, k, members: vec![m] });
                        slots.push(Slot::Group(groups.len() - 1));
                    }
                }
            }
        }
    }
    let (mut items, mut views) = (Vec::new(), Vec::new());
    for slot in slots {
        match slot {
            Slot::Store(label, id, n, k) => {
                if let Some(ks) = coded::plan_ks(n, k, force) {
                    views.push(LabelView { key: label.key, item: items.len(), row0: 0, n });
                    items.push(PlanItem { key: label.key, src: ItemSrc::Store(id), n, k, ks, plain_decode: label.plain_decode, raw_pct: coded::MAX_RAW_BLOCK_PCT });
                }
            }
            Slot::Group(g) => plan_group(&groups[g], force, &mut items, &mut views),
        }
    }
    (items, views)
}

/// One packed matrix over a buffer's rows, and a view for every member it can serve.
///
/// A member is served only when its own row count gets the K split the packed matrix has: the coded GEMM
/// declines a call whose `(n, k)` splits otherwise and the raw copy answers, so such a member would pay the
/// slab bytes for nothing.  The K split comes from the hull's row count, then the members that agree with it
/// are re-hulled, so rows nobody reads are never packed, and the item's key and plain-decode flag come from
/// the members that stay.  (`plan_ks`'s K split never rises with the row count, so the tighter hull keeps it.)
fn plan_group(g: &Group, force: bool, items: &mut Vec<PlanItem>, views: &mut Vec<LabelView>) {
    let k = g.k;
    fn hull(ms: &[&Member]) -> Option<(usize, usize)> {
        let lo = ms.iter().map(|m| m.row_offset).min()?;
        let hi = ms.iter().map(|m| m.row_offset + m.n).max()?;
        Some((lo, hi))
    }
    let eligible: Vec<&Member> =
        g.members.iter().filter(|m| m.row_offset.checked_add(m.n).is_some() && coded::plan_ks(m.n, k, force).is_some()).collect();
    let Some((lo, hi)) = hull(&eligible) else { return };
    let Some(ks) = coded::plan_ks(hi - lo, k, force) else { return };
    let kept: Vec<&Member> = eligible.into_iter().filter(|m| coded::plan_ks(m.n, k, force) == Some(ks)).collect();
    let Some((lo, hi)) = hull(&kept) else { return };
    if coded::plan_ks(hi - lo, k, force) != Some(ks) {
        return;
    }
    // the hull's byte range must be a real address range
    let (Some(off), Some(end)) = (lo.checked_mul(k).and_then(|e| e.checked_mul(2)), hi.checked_mul(k).and_then(|e| e.checked_mul(2))) else { return };
    let src = match g.backing {
        Backing::Store(id) => ItemSrc::StoreView { id, offset: off },
        Backing::Buffer(ptr) => {
            if ptr.is_null() || !(ptr as usize).is_multiple_of(16)
                || (ptr as usize).checked_add(end).is_none()
            {
                return;
            }
            ItemSrc::Ptr(ptr.cast::<u8>().wrapping_add(off).cast())
        }
    };
    let item = items.len();
    items.push(PlanItem {
        key: kept[0].label.key,
        src,
        n: hi - lo,
        k,
        ks,
        plain_decode: kept.iter().any(|m| m.label.plain_decode),
        raw_pct: coded::MAX_RAW_BLOCK_PCT,
    });
    for m in kept {
        views.push(LabelView { key: m.label.key, item, row0: m.row_offset - lo, n: m.n });
    }
}

/// What reads a hyper-connection matrix's coded copy (the dense decode matrices go through
/// [`CodedSource`] and are planned for every reader).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// the HC down / up weights of the decode-sized HC kernels
    HcDown,
    HcUp,
}

/// While packing, drain the CUDA stream (field 0) before releasing the store
/// that owns the weights it reads (field 1). Tuple fields drop in order.
struct DrainBefore<P, S>(P, S);

impl<P, S> DrainBefore<P, S> {
    fn new(packer: P, store: S) -> Self {
        Self(packer, store)
    }
}

enum Phase {
    /// waiting for the first forward to finish and the weights to be resident
    Pending,
    Packing(DrainBefore<Box<CodedPacker>, Arc<ModelStore>>),
    /// `mats`: label key -> its coded matrix (a row view of a packed one)
    Ready { set: CodedSet, mats: HashMap<usize, CodedMat> },
    /// not coding this run: the reason, logged once
    Off,
}

pub struct CodedState {
    mode: CodedMode,
    /// the dense decode matrices
    plan: Vec<PlanItem>,
    views: Vec<LabelView>,
    /// the hyper-connection down / up matrices (#71); emptied alone when memory is short.  Their views
    /// index `plan` ++ `hc_plan`, so they follow the dense items.
    hc_plan: Vec<PlanItem>,
    phase: Phase,
    started: Option<Instant>,
    /// seconds `CodedPacker::start` held the calling thread (the slab allocation and the queueing)
    blocked_s: f64,
    pub ready_after_s: Option<f64>,
    /// `[memory] coded_slab_bytes=` reporting: off until a live engine build arms it
    /// (memplan's GPU-free `CodedState::new` never prints), and printed at most once.
    report_slab: bool,
    slab_reported: bool,
}

/// The short-lived context a late packing check borrows: the retained plan
/// (mutably, for recorded downgrades), the store, and the live sum of
/// committed pages across the trunk and drafter KV banks.
pub(crate) struct LateCtx<'a> {
    pub plan: &'a mut crate::memplan::MemoryPlan,
    pub store: &'a Arc<ModelStore>,
    pub trunk_bank: &'a dyn crate::state::PositionalBank,
    pub drafter_bank: Option<&'a dyn crate::state::PositionalBank>,
    pub slots: usize,
}

impl CodedState {
    /// Metadata only: no I/O, no device allocation.  Qwen4's dense weights, by store tensor id, in the order the
    /// slab is laid out, then the hyper-connection down / up matrices of every layer (#71), which
    /// [`Self::plan_hc`] keeps in a plan of their own so they can be dropped alone.
    pub fn new(w: &Qwen4Weights, store: &ModelStore, cfg: &TextConfig, mode: CodedMode) -> Self {
        let mut sources = Vec::new();
        if mode != CodedMode::Off {
            // the MTP head is coded like the rest, but plain decode never reads it
            let mut add = |id: usize, mtp: bool| sources.push((CodedLabel { key: id, plain_decode: !mtp }, CodedSource::Store(id)));
            add(w.lm_head.data_id(), false);
            for l in &w.layers {
                if let Some(g) = &l.gdn {
                    add(g.in_proj_qkv.data_id(), false);
                    add(g.in_proj_z.data_id(), false);
                    add(g.out_proj.data_id(), false);
                }
                if let Some(q) = &l.qsa {
                    add(q.q_proj.data_id(), false);
                    add(q.o_proj.data_id(), false);
                }
                if let Some(p) = &l.ple {
                    add(p.key_proj.data_id(), false);
                    add(p.value_proj.data_id(), false);
                }
            }
            if let Some(m) = &w.mtp {
                add(m.qsa.q_proj.data_id(), true);
                add(m.qsa.o_proj.data_id(), true);
            }
        }
        let mut st = Self::from_sources(sources, store, mode);
        st.plan_hc(w, store, cfg);
        st
    }

    /// Metadata only: no I/O, no device allocation.  Plans `sources` in order (a buffer group takes its first
    /// member's place).  Labels' keys are unique, across the ones the store drops too.
    pub fn from_sources(sources: Vec<(CodedLabel, CodedSource)>, store: &ModelStore, mode: CodedMode) -> Self {
        assert_unique_keys(sources.iter().map(|(l, _)| l.key));
        // `zero-trailer` is `force` with the trailers zeroed; `force` lifts the shape and byte thresholds:
        // the escape / raw-block rule still decides per matrix
        let force = matches!(mode, CodedMode::Force | CodedMode::ZeroTrailer);
        let mut entries = Vec::new();
        if mode != CodedMode::Off {
            let infos = store.infos();
            for (label, src) in sources {
                match src {
                    CodedSource::Store(id) => {
                        let i = &infos[id];
                        // a weight the store does not warm (the MTP head when the drafter is DFlash2 or
                        // `--drafter off`) is never read: it gets no coded copy and is not promoted for one
                        if !store.should_warm(i) || i.dtype != Dtype::BF16 || i.shape.len() != 2 || !i.is_contiguous() {
                            continue;
                        }
                        entries.push((label, Entry::Store { id, n: i.shape[0], k: i.shape[1] }));
                    }
                    CodedSource::StoreRows { id, n, k, row_offset } => {
                        let i = &infos[id];
                        if !store.should_warm(i) || i.dtype != Dtype::BF16
                            || i.shape.len() != 2 || i.shape[1] != k
                            || row_offset.checked_add(n).is_none_or(|end| end > i.shape[0])
                        {
                            continue;
                        }
                        entries.push((label, Entry::View { backing: Backing::Store(id), n, k, row_offset }));
                    }
                    CodedSource::Buffer { ptr, n, k, row_offset } => {
                        entries.push((label, Entry::View { backing: Backing::Buffer(ptr), n, k, row_offset }));
                    }
                }
            }
        }
        let (plan, views) = plan_entries(entries, force);
        let phase = if plan.is_empty() { Phase::Off } else { Phase::Pending };
        Self {
            mode,
            plan,
            views,
            hc_plan: Vec::new(),
            phase,
            started: None,
            blocked_s: 0.0,
            ready_after_s: None,
            report_slab: false,
            slab_reported: false,
        }
    }

    /// The hyper-connection part of the plan (#71), after the dense items: one item per HC matrix whose shape
    /// the decode-sized HC kernels take.  `down` is `[lowr, hc*h]`, `up` is `[hc*h, lowr]`; a shape they do not
    /// take (the tiny test models: `lowr = 32`) is not packed even under `force`.  Each matrix is its own
    /// label (a store tensor, the whole packed matrix), so `views` keeps indexing `plan` ++ `hc_plan`.
    fn plan_hc(&mut self, w: &Qwen4Weights, store: &ModelStore, cfg: &TextConfig) {
        if self.mode == CodedMode::Off {
            return;
        }
        let (h, hc, lowr) = (cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank);
        // (tensor, in the MTP head, what reads its copy)
        let mut want: Vec<(usize, bool, Kind)> = Vec::new();
        let mut hc_pair = |m: &HcWeights, mtp: bool| {
            want.push((m.down.data_id(), mtp, Kind::HcDown));
            want.push((m.up.data_id(), mtp, Kind::HcUp));
        };
        for l in &w.layers {
            hc_pair(&l.attn_hc, false);
            hc_pair(&l.mlp_hc, false);
        }
        hc_pair(&w.final_hc, false);
        if let Some(m) = &w.mtp {
            hc_pair(&m.attn_hc, true);
            hc_pair(&m.mlp_hc, true);
            hc_pair(&m.mixer, true);
        }
        let infos = store.infos();
        for (id, mtp, kind) in want {
            let i = &infos[id];
            // a weight the store does not warm (the MTP head when the drafter is DFlash2 or
            // `--drafter off`) is never read: it gets no coded copy and is not promoted for one
            if !store.should_warm(i) || i.dtype != Dtype::BF16 || i.shape.len() != 2 || !i.is_contiguous() {
                continue;
            }
            let (n, k) = (i.shape[0], i.shape[1]);
            let packed = match kind {
                Kind::HcDown if (n, k) == (lowr, hc * h) => coded::plan_hc_down(h, hc, lowr),
                Kind::HcUp if (n, k) == (hc * h, lowr) => coded::plan_hc_up(h, hc, lowr),
                _ => None,
            };
            if let Some((n, k, ks)) = packed {
                self.views.push(LabelView { key: id, item: self.plan.len() + self.hc_plan.len(), row0: 0, n });
                self.hc_plan.push(PlanItem {
                    key: id,
                    src: ItemSrc::Store(id),
                    n,
                    k,
                    ks,
                    plain_decode: !mtp,
                    raw_pct: coded::HC_RAW_BLOCK_PCT,
                });
            }
        }
        if matches!(self.phase, Phase::Off) && !self.hc_plan.is_empty() {
            self.phase = Phase::Pending;
        }
    }

    /// Device bytes the slab will take, exact from shapes (0 when coding is off).
    pub fn planned_bytes(&self) -> usize {
        Self::slab(self.plan.iter().chain(&self.hc_plan))
    }

    /// [`Self::planned_bytes`] without the hyper-connection matrices.
    pub fn planned_bytes_dense(&self) -> usize {
        Self::slab(self.plan.iter())
    }

    fn slab<'a>(items: impl Iterator<Item = &'a PlanItem>) -> usize {
        let items: Vec<&PlanItem> = items.collect();
        if items.is_empty() {
            return 0;
        }
        let shapes: Vec<(usize, usize, i32)> = items.iter().map(|p| (p.n, p.k, p.ks)).collect();
        let pcts: Vec<u64> = items.iter().map(|p| p.raw_pct).collect();
        // one layout walk for both projections: the dense-only endpoint is the dense
        // prefix finalized with its own alignment and raw tails
        coded::slab_bytes_with(&shapes, &pcts)
    }

    fn packer_table<'a>(items: impl Iterator<Item = &'a PlanItem>) -> tenyak_cuda::bufspec::BufTable {
        let items: Vec<&PlanItem> = items.collect();
        if items.is_empty() {
            return tenyak_cuda::bufspec::BufTable::new("coded packer");
        }
        let shapes: Vec<(usize, usize, i32)> = items.iter().map(|p| (p.n, p.k, p.ks)).collect();
        let pcts: Vec<u64> = items.iter().map(|p| p.raw_pct).collect();
        let layout = coded::SlabLayout::with_raw_pcts(&shapes, &pcts);
        tenyak_cuda::bufspec::BufTable::from_rows("coded packer", layout.packer_rows())
    }

    /// The packer's rows for the dense-only layout: slab, device scratch and
    /// the two pinned mirrors, from the same walk that places every matrix.
    /// Empty when no dense items are planned.
    pub fn packer_rows_dense(&self) -> tenyak_cuda::bufspec::BufTable {
        Self::packer_table(self.plan.iter())
    }

    /// The packer's rows for the full (dense + hyper-connection) layout.
    pub fn packer_rows_both(&self) -> tenyak_cuda::bufspec::BufTable {
        Self::packer_table(self.plan.iter().chain(&self.hc_plan))
    }

    /// Whether the hyper-connection matrices are still in the plan.
    pub fn hc_planned(&self) -> bool {
        !self.hc_plan.is_empty()
    }

    /// The coded copies of a hyper-connection's `down` and `up`, once packed (`None` for a matrix that
    /// has none: HC off, rejected by the packer, or not yet packed), as `hc::hyper_connection` takes them.
    pub fn hc(&self, hcw: &HcWeights) -> HcCoded<'_> {
        (self.get(hcw.down.data_id()), self.get(hcw.up.data_id()))
    }

    /// No further state change: packed, or not coding.  Graph capture waits for this.
    pub fn settled(&self) -> bool {
        matches!(self.phase, Phase::Ready { .. } | Phase::Off)
    }

    pub fn ready(&self) -> bool {
        matches!(self.phase, Phase::Ready { .. })
    }

    /// Where the pack is, for a benchmark's `state` line.
    pub fn phase(&self) -> CodedPhase {
        match self.phase {
            Phase::Pending => CodedPhase::Pending,
            Phase::Packing(_) => CodedPhase::Packing,
            Phase::Ready { .. } => CodedPhase::Ready,
            Phase::Off => CodedPhase::Off,
        }
    }

    /// Packed matrices (a buffer group is one matrix, however many labels read it).
    pub fn len(&self) -> usize {
        match &self.phase {
            Phase::Ready { set, .. } => set.len(),
            _ => 0,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The coded copy of the matrix labelled `key` (a store tensor id for Qwen4), once packed: for a buffer
    /// source, a row view of the group's packed matrix.
    pub fn get(&self, key: usize) -> Option<&CodedMat> {
        match &self.phase {
            Phase::Ready { mats, .. } => mats.get(&key),
            _ => None,
        }
    }

    /// The weight operand for the matrix labelled `key`, whose raw device copy is `raw`.  For a buffer source
    /// `raw` is the label's own first row (the buffer's `row_offset` rows in), which is what the GEMM streams
    /// whenever the coded kernel declines.
    pub fn w(&self, key: usize, raw: *const c_void) -> W<'_> {
        match self.get(key) {
            Some(c) => W::Coded { raw, c },
            None => W::Raw(raw),
        }
    }

    /// Called after every forward call: starts the pack once the weights are resident, then
    /// moves it a phase when the side stream finished the last one.  Never blocks.
    pub(crate) fn advance(&mut self, ctx: &mut LateCtx) {
        let next = match std::mem::replace(&mut self.phase, Phase::Off) {
            Phase::Pending => {
                // the test modes must not miss the window: a check that runs a handful of forwards would
                // otherwise finish before the warmer has made the weights resident
                if matches!(self.mode, CodedMode::Force | CodedMode::ZeroTrailer) {
                    let t0 = Instant::now();
                    while ctx.store.warming() && !ctx.store.all_resident() && t0.elapsed().as_secs() < 180 {
                        std::thread::sleep(std::time::Duration::from_millis(2));
                    }
                }
                if !ctx.store.all_resident() || ctx.store.warming() {
                    Phase::Pending
                } else {
                    match self.start(ctx) {
                        // the test modes pack synchronously: a check must run on coded weights from its second forward on
                        Ok(Some(mut p))
                            if matches!(self.mode, CodedMode::Force | CodedMode::ZeroTrailer)
                                && !knobs::ns::flag(Ns::Check, "coded-async") =>
                        match p.wait() {
                            Ok(()) => self.finish(p),
                            Err(e) => {
                                eprintln!("[coded] off: {e}");
                                if let Err(plan_err) = ctx.plan.record_runtime_coded_off() {
                                    eprintln!("[coded] off: memory plan update failed: {plan_err}");
                                }
                                Phase::Off
                            }
                        },
                        Ok(Some(p)) => Phase::Packing(DrainBefore::new(Box::new(p), Arc::clone(ctx.store))),
                        // the late check dropped the last planned items: nothing to pack, and `drop_hc`
                        // already logged why and left the state off
                        Ok(None) => Phase::Off,
                        Err(e) => {
                            eprintln!("[coded] off: {e}");
                            if let Err(plan_err) = ctx.plan.record_runtime_coded_off() {
                                eprintln!("[coded] off: memory plan update failed: {plan_err}");
                            }
                            Phase::Off
                        }
                    }
                }
            }
            Phase::Packing(mut p) => match p.0.poll() {
                Ok(false) => Phase::Packing(p),
                Ok(true) => self.finish(*p.0),
                Err(e) => {
                    eprintln!("[coded] off: {e}");
                    if let Err(plan_err) = ctx.plan.record_runtime_coded_off() {
                        eprintln!("[coded] off: memory plan update failed: {plan_err}");
                    }
                    Phase::Off
                }
            },
            other => other,
        };
        self.phase = next;
        self.report_if_settled();
    }

    /// The value `[memory] coded_slab_bytes=` would report now, once and only
    /// when armed and settled; `None` while still pending/packing, unarmed, or
    /// after the single report.
    fn slab_report(&mut self) -> Option<(u64, u64)> {
        if !self.report_slab || self.slab_reported || !self.settled() {
            return None;
        }
        let (n, ms) = match &self.phase {
            Phase::Ready { set, .. } => (
                set.bytes as u64,
                (self.ready_after_s.unwrap_or(0.0) * 1000.0).round() as u64,
            ),
            Phase::Off => (0, 0),
            _ => return None,
        };
        self.slab_reported = true;
        Some((n, ms))
    }

    fn report_if_settled(&mut self) {
        if let Some((n, ms)) = self.slab_report() {
            eprintln!("[memory] coded_slab_bytes={n} since_ms={ms}");
            tenyak_cuda::memledger::mark("coded_done");
        }
    }

    /// Arm the one `[memory] coded_slab_bytes=` line for this live run.
    /// Prints `0 since_ms=0` at once when the plan or `TENYAK_CODED=0` left the
    /// state `Off`.
    pub(crate) fn arm_slab_report(&mut self) {
        self.report_slab = true;
        self.report_if_settled();
    }

    /// Wait for the pack (benchmarks and tests that must not time a raw/coded mix).
    ///
    /// Never spins for nothing: while a warmer runs it waits for it (up to 300 s, then `Err`);
    /// with no warmer and the weights not resident (`TENYAK_WARM=0`, or a warm budget that
    /// halted it) nothing will start the pack, so it logs that and returns `Ok` at once, the
    /// caller then times the raw weights.
    pub(crate) fn wait(&mut self, ctx: &mut LateCtx) -> Result<(), String> {
        let t0 = Instant::now();
        while !self.settled() {
            if let Phase::Packing(p) = &mut self.phase {
                let _ = p.0.wait();
            }
            self.advance(ctx);
            if matches!(self.phase, Phase::Pending) {
                if !ctx.store.warming() && !ctx.store.all_resident() {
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
        self.disable_silent();
    }

    /// [`Self::disable`] without logging: the memory plan already emitted the
    /// one downgrade line (C5).
    ///
    /// Clears the plans unconditionally: the late packing check calls this
    /// after temporarily replacing `phase` with `Off` in [`Self::advance`],
    /// so a phase guard here would leave the dropped matrices queued and
    /// pack them anyway.
    pub(crate) fn disable_silent(&mut self) {
        self.plan.clear();
        self.views.clear();
        self.hc_plan.clear();
        self.phase = Phase::Off;
    }

    /// Leave the hyper-connection matrices out of this run (before any allocation), logging why once;
    /// the dense copy is untouched.  The HC kernels then read the raw weights.
    pub fn drop_hc(&mut self, reason: &str) {
        if self.hc_plan.is_empty() {
            return;
        }
        eprintln!("[coded] hc off for this run: {reason}");
        self.drop_hc_silent();
    }

    /// [`Self::drop_hc`] without logging.
    pub(crate) fn drop_hc_silent(&mut self) {
        if self.hc_plan.is_empty() {
            return;
        }
        self.hc_plan.clear();
        // the labels that read an HC item go with it
        let dense = self.plan.len();
        self.views.retain(|v| v.item < dense);
        if self.plan.is_empty() {
            self.phase = Phase::Off;
        }
    }

    /// Whether the late check left anything to pack.
    fn nothing_to_pack(&self) -> bool {
        self.plan.is_empty() && self.hc_plan.is_empty()
    }

    /// `Ok(None)` when the late check dropped the last planned items: a packer started with no items
    /// would allocate its scratch buffers and end in a `[coded] 0/0 matrices coded` line.
    fn start(&mut self, ctx: &mut LateCtx) -> Result<Option<CodedPacker>, String> {
        // The slab is allocated now, with the weights resident: recheck the
        // retained plan with the live sample, the remaining pooled-KV pages,
        // the still-unallocated lazy rows and the pending slab + scratch.
        let skip = memguard::skip_requested();
        let avail = if skip { None } else { memguard::mem_available() };
        let mapped = if !ctx.trunk_bank.is_paged() {
            0
        } else if let Some(drafter) = ctx.drafter_bank {
            crate::kvpool::bank_committed_slots(&[ctx.trunk_bank, drafter], ctx.slots) as u64
        } else {
            crate::kvpool::bank_committed_slots(&[ctx.trunk_bank], ctx.slots) as u64
        };
        let pending = ctx.store.pending_warm_bytes();
        let outstanding = ctx.plan.layout.lazy_extra_bytes;
        let drops = ctx
            .plan
            .recheck_packing(avail, skip, mapped, pending, outstanding)
            .map_err(|e| format!("memory plan update failed: {e}"))?;
        if !drops.is_empty() {
            let fresh = ctx.plan.log_pending_auto_offs();
            let _ = fresh;
            eprintln!("[memory] effective_peak_bytes={}", ctx.plan.effective_peak_bytes);
            let now = ctx.plan.effective().clone();
            if !now.dense_coded {
                self.disable_silent();
            } else if !now.hc_coded {
                self.drop_hc_silent();
            }
        }
        if self.nothing_to_pack() {
            return Ok(None);
        }
        let mut items = Vec::with_capacity(self.plan.len() + self.hc_plan.len());
        for p in self.plan.iter().chain(&self.hc_plan) {
            let w = match p.src {
                ItemSrc::Store(id) => ctx.store.device_ptr(id)? as *const c_void,
                ItemSrc::StoreView { id, offset } => {
                    let base = ctx.store.device_ptr(id)? as *const u8;
                    base.wrapping_add(offset).cast()
                }
                ItemSrc::Ptr(ptr) => ptr,
            };
            items.push(PackItem { key: p.key, w, n: p.n, k: p.k, ks: p.ks, raw_pct: p.raw_pct });
        }
        let t0 = Instant::now();
        self.started = Some(t0);
        let p = CodedPacker::start(items, self.mode == CodedMode::ZeroTrailer);
        self.blocked_s = t0.elapsed().as_secs_f64();
        p.map(Some)
    }

    fn finish(&mut self, p: CodedPacker) -> Phase {
        let set = p.into_set();
        let accepted = set.report.iter().filter(|r| r.accepted).count();
        let hc_accepted = set.report.iter().filter(|r| r.accepted && self.hc_plan.iter().any(|p| p.key == r.key)).count();
        let raw_blocks: u64 = set.report.iter().map(|r| r.raw_blocks).sum();
        let esc: u64 = set.report.iter().map(|r| r.escapes).sum();
        let weights: u64 = set.report.iter().map(|r| (r.n * r.k) as u64).sum();
        // bytes for one read of each accepted plain-decode matrix. Inkling's loop layers are read
        // once per pass. A coded matrix streams
        // the coded blocks plus the raw bytes of every raw-flagged block (the kernel fetches the block first,
        // then branches to the raw table), against `n * k * 2` B of bf16.  `set.bytes` is the slab
        // (2 MiB-aligned items, a raw-table reserve per item), not bytes read.  MTP-head matrices
        // are left out: plain decode does not read them.
        // every planned item, dense first: `views` indexes this order, and `off_plain` below covers
        // the head's matrices in both halves
        let items: Vec<&PlanItem> = self.plan.iter().chain(&self.hc_plan).collect();
        let (mut raw_replaced, mut coded_read, mut counted) = (0u64, 0u64, 0usize);
        let off_plain: HashSet<usize> = items.iter().filter(|p| !p.plain_decode).map(|p| p.key).collect();
        for r in set.report.iter().filter(|r| r.accepted && !off_plain.contains(&r.key)) {
            raw_replaced += (r.n * r.k * 2) as u64;
            coded_read += r.blocks * coded::block_bytes(r.k) as u64 + r.raw_blocks * coded::raw_block_bytes(r.k) as u64;
            counted += 1;
        }
        eprintln!(
            "[coded] {accepted}/{} matrices coded{}, slab {:.2} GiB, {esc} escapes in {weights} weights, {raw_blocks} raw blocks, packed in {:.0} ms (side stream; the first forward waited {:.0} ms to start it); one read of each plain-decode matrix: {counted} matrices, raw_replaced_bytes={raw_replaced} coded_read_bytes={coded_read}",
            set.report.len(),
            if self.hc_plan.is_empty() { String::new() } else { format!(" (hc {hc_accepted}/{})", self.hc_plan.len()) },
            set.bytes as f64 / (1u64 << 30) as f64,
            set.seconds * 1e3,
            self.blocked_s * 1e3
        );
        for r in set.report.iter().filter(|r| !r.accepted) {
            eprintln!("[coded] kept raw: tensor {} {}x{}: {} escapes, {} raw blocks of {}", r.key, r.n, r.k, r.escapes, r.raw_blocks, r.blocks);
        }
        self.ready_after_s = self.started.map(|t| t.elapsed().as_secs_f64());
        if accepted == 0 {
            return Phase::Off;
        }
        // every label reads its rows of the packed matrix its item became (a store tensor's view is the matrix itself)
        let mut mats = HashMap::new();
        for v in &self.views {
            if let Some(m) = set.get(items[v.item].key).and_then(|m| m.rows(v.row0, v.n)) {
                mats.insert(v.key, m);
            }
        }
        Phase::Ready { set, mats }
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn coded_side_stream_drains_before_store_drops() {
        use std::cell::RefCell;

        struct Probe<'a>(&'static str, &'a RefCell<Vec<&'static str>>);
        impl Drop for Probe<'_> {
            fn drop(&mut self) {
                self.1.borrow_mut().push(self.0);
            }
        }

        let events = RefCell::new(Vec::new());
        drop(super::DrainBefore::new(Probe("packer", &events), Probe("store", &events)));
        assert_eq!(*events.borrow(), ["packer", "store"]);
    }

    use super::*;

    /// Both projections come from the one shared layout walk, and an empty plan
    /// has no slab at all (the packer is never started, so no scratch or pinned
    /// buffer either).
    #[test]
    fn slab_report_is_armed_once_and_settled_only() {
        let mk = |phase| CodedState {
            mode: CodedMode::Off,
            plan: Vec::new(),
            views: Vec::new(),
            hc_plan: Vec::new(),
            phase,
            started: None,
            blocked_s: 0.0,
            ready_after_s: None,
            report_slab: false,
            slab_reported: false,
        };
        let mut unarmed = mk(Phase::Off);
        assert_eq!(unarmed.slab_report(), None, "unarmed never reports");
        let mut armed = mk(Phase::Pending);
        armed.arm_slab_report();
        assert_eq!(armed.slab_report(), None, "pending does not report yet");
        armed.phase = Phase::Off;
        assert_eq!(armed.slab_report(), Some((0, 0)));
        assert_eq!(armed.slab_report(), None, "only once");
    }

    #[test]
    fn bufspec_coded_projections() {
        let mk = |key: usize, n: usize, k: usize, ks: i32, raw_pct: u64| PlanItem {
            key,
            src: ItemSrc::Ptr(std::ptr::null()),
            n,
            k,
            ks,
            plain_decode: true,
            raw_pct,
        };
        let dense = [mk(1, 2048, 4096, 2, coded::MAX_RAW_BLOCK_PCT)];
        let hc = [mk(2, 256, 8192, 1, coded::HC_RAW_BLOCK_PCT)];
        let both = CodedState::slab(dense.iter().chain(hc.iter()));
        let dense_only = CodedState::slab(dense.iter());
        assert!(both > dense_only);
        // the dense-only endpoint is the dense prefix finalized on its own
        let shapes: Vec<(usize, usize, i32)> = dense.iter().map(|p| (p.n, p.k, p.ks)).collect();
        let pcts: Vec<u64> = dense.iter().map(|p| p.raw_pct).collect();
        assert_eq!(dense_only, coded::slab_bytes_with(&shapes, &pcts));
        assert_eq!(CodedState::slab(std::iter::empty()), 0);
    }

    // ------------------------------------------------------------------ the planner (CPU only: no store, no device)

    /// The production default K split: KS1 from n = 3072, KS2 from n = 768 (or k < 1024), KS4 otherwise.
    fn default_split() {
        assert_eq!(coded::skinny_ks(3072, 2048), 1);
        assert_eq!(coded::skinny_ks(4096, 2048), 1);
        assert_eq!(coded::skinny_ks(3071, 2048), 2);
        assert_eq!(coded::skinny_ks(2048, 4096), 2);
        assert_eq!(coded::skinny_ks(768, 4096), 2);
        assert_eq!(coded::skinny_ks(767, 4096), 4);
        assert_eq!(coded::skinny_ks(512, 128), 2);
    }

    fn lab(key: usize) -> CodedLabel {
        CodedLabel { key, plain_decode: true }
    }
    fn mtp(key: usize) -> CodedLabel {
        CodedLabel { key, plain_decode: false }
    }
    fn store(id: usize, n: usize, k: usize) -> Entry {
        Entry::Store { id, n, k }
    }
    fn buf(ptr: usize, n: usize, k: usize, row_offset: usize) -> Entry {
        Entry::View { backing: Backing::Buffer(ptr as *const c_void), n, k, row_offset }
    }
    fn at(ptr: usize, byte_off: usize) -> ItemSrc {
        ItemSrc::Ptr((ptr + byte_off) as *const c_void)
    }
    fn view(key: usize, item: usize, row0: usize, n: usize) -> LabelView {
        LabelView { key, item, row0, n }
    }

    /// Qwen4's dense shapes in the order `CodedState::new` walks them: the plan, its keys and its slab do not move.
    #[test]
    fn store_entries_keep_order_and_keys() {
        default_split();
        // (store id, n, k, plain decode), with a matrix the rules refuse in the middle and the MTP head last
        let walk = [
            (900, 248320, 2048, true),
            (12, 8192, 2048, true),
            (5, 4096, 2048, true),
            (77, 2048, 4096, true),
            (78, 64, 128, true), // below every threshold: not planned
            (3, 2048, 2048, true),
            (41, 2048, 4096, false),
            (42, 2048, 2048, false),
        ];
        let entries: Vec<_> = walk.iter().map(|&(id, n, k, plain)| (CodedLabel { key: id, plain_decode: plain }, store(id, n, k))).collect();
        let (items, views) = plan_entries(entries, false);
        let want: Vec<(usize, usize, usize, i32, bool)> = vec![
            (900, 248320, 2048, 1, true),
            (12, 8192, 2048, 1, true),
            (5, 4096, 2048, 1, true),
            (77, 2048, 4096, 2, true),
            (3, 2048, 2048, 2, true),
            (41, 2048, 4096, 2, false),
            (42, 2048, 2048, 2, false),
        ];
        let got: Vec<_> = items.iter().map(|i| (i.key, i.n, i.k, i.ks, i.plain_decode)).collect();
        assert_eq!(got, want);
        for (i, it) in items.iter().enumerate() {
            assert_eq!(it.src, ItemSrc::Store(it.key), "the pack key and the store tensor are the same id");
            assert_eq!(views[i], view(it.key, i, 0, it.n), "a store tensor's view is the whole matrix");
        }
        assert_eq!(views.len(), items.len());
        let shapes: Vec<_> = items.iter().map(|i| (i.n, i.k, i.ks)).collect();
        let by_hand = [(248320, 2048, 1), (8192, 2048, 1), (4096, 2048, 1), (2048, 4096, 2), (2048, 2048, 2), (2048, 4096, 2), (2048, 2048, 2)];
        assert_eq!(coded::slab_bytes(&shapes), coded::slab_bytes(&by_hand));
        // `force` plans the matrix the shape thresholds refuse too
        let entries: Vec<_> = walk.iter().map(|&(id, n, k, plain)| (CodedLabel { key: id, plain_decode: plain }, store(id, n, k))).collect();
        assert_eq!(plan_entries(entries, true).0.len(), 8);
    }

    #[test]
    fn kv_w_halves_share_one_matrix() {
        default_split();
        let ptr = 0x1000_0000;
        // k = 4096 qualifies today: the whole matrix and its two 1,024-row halves are KS 2 with 2 blocks a slice
        let (items, views) = plan_entries(vec![(lab(1), buf(ptr, 2048, 4096, 0)), (lab(2), buf(ptr, 1024, 4096, 0)), (lab(3), buf(ptr, 1024, 4096, 1024))], false);
        assert_eq!(items, vec![PlanItem { key: 1, src: at(ptr, 0), n: 2048, k: 4096, ks: 2, plain_decode: true, raw_pct: coded::MAX_RAW_BLOCK_PCT }]);
        assert_eq!(views, vec![view(1, 0, 0, 2048), view(2, 0, 0, 1024), view(3, 0, 1024, 1024)]);
        let shapes: Vec<_> = items.iter().map(|i| (i.n, i.k, i.ks)).collect();
        assert_eq!(coded::slab_bytes(&shapes), coded::slab_bytes(&[(2048, 4096, 2)]), "the slab holds one matrix, not three");
        // only the halves, at offsets 512 and 1536: the item starts at the hull's first row
        let (items, views) = plan_entries(vec![(lab(2), buf(ptr, 1024, 4096, 512)), (lab(3), buf(ptr, 1024, 4096, 1536))], false);
        assert_eq!(items, vec![PlanItem { key: 2, src: at(ptr, 512 * 4096 * 2), n: 2048, k: 4096, ks: 2, plain_decode: true, raw_pct: coded::MAX_RAW_BLOCK_PCT }]);
        assert_eq!(views, vec![view(2, 0, 0, 1024), view(3, 0, 1024, 1024)]);
        // another buffer, or another K, is another matrix
        let (items, _) = plan_entries(vec![(lab(1), buf(ptr, 2048, 4096, 0)), (lab(2), buf(ptr + 0x100, 2048, 4096, 0)), (lab(3), buf(ptr, 2048, 2048, 0))], false);
        assert_eq!(items.len(), 3);
    }

    /// Inkling codes the query projection, output projection and head. Padded
    /// K/V blocks only fit under the force test mode.
    #[test]
    fn inkling_shapes_plan_with_small_blocks() {
        default_split();
        let ptr = 0x2000_0000;
        let entries = || {
            vec![
                (lab(1), buf(ptr, 2048, 2304, 0)),         // kv_w
                (lab(2), buf(ptr, 1024, 2304, 0)),         // its K half
                (lab(3), buf(ptr, 1024, 2304, 1024)),      // its V half
                (lab(4), buf(ptr + 0x4000_0000, 6552, 2304, 0)), // qrg_sink_w
                (lab(5), store(10, 2304, 3072)),           // wo_ud
                (lab(6), store(11, 200058, 2304)),         // lm_head
            ]
        };
        let (items, views) = plan_entries(entries(), false);
        let shapes: Vec<_> = items.iter().map(|i| (i.key, i.n, i.k, i.ks)).collect();
        assert_eq!(shapes, vec![(4, 6552, 2304, 1), (5, 2304, 3072, 2), (6, 200058, 2304, 1)]);
        assert_eq!(views.len(), 3);
        assert_eq!(plan_entries(entries(), true).0.len(), 4);
    }

    /// The tiny test models' shapes (K <= 256) can never save bytes, so the gate's tiny coded rows run on `force`
    /// planning them anyway: `[coded] N/M` with N > 0 (`tools/gate` `CODED_RAN`).
    #[test]
    fn tiny_shapes_plan_under_force_only() {
        default_split();
        let tiny = [(64, 128), (128, 64), (128, 128), (128, 256), (256, 128), (512, 128)];
        let entries = || tiny.iter().enumerate().map(|(i, &(n, k))| (lab(i), store(i, n, k))).collect::<Vec<_>>();
        assert!(plan_entries(entries(), false).0.is_empty());
        let (items, views) = plan_entries(entries(), true);
        assert_eq!(items.len(), tiny.len());
        assert!(items.iter().all(|i| i.ks == 2));
        assert_eq!(views.len(), tiny.len());
    }

    /// A member whose own rows split K another way than the packed matrix would be served the raw copy by the
    /// dispatcher: it gets no view, and rows nobody reads are not packed.
    #[test]
    fn view_with_another_k_split_gets_no_view() {
        default_split();
        let ptr = 0x3000_0000;
        // hull 4096 rows: KS 1; the 2048-row halves are KS 2
        let (items, views) = plan_entries(vec![(lab(1), buf(ptr, 4096, 2048, 0)), (lab(2), buf(ptr, 2048, 2048, 0)), (lab(3), buf(ptr, 2048, 2048, 2048))], false);
        assert_eq!(items, vec![PlanItem { key: 1, src: at(ptr, 0), n: 4096, k: 2048, ks: 1, plain_decode: true, raw_pct: coded::MAX_RAW_BLOCK_PCT }]);
        assert_eq!(views, vec![view(1, 0, 0, 4096)]);
        // the halves alone: the hull is KS 1, nobody reads it as KS 1: nothing is planned
        let (items, views) = plan_entries(vec![(lab(2), buf(ptr, 2048, 2048, 0)), (lab(3), buf(ptr, 2048, 2048, 2048))], false);
        assert!(items.is_empty() && views.is_empty());
        // a KS 2 member outside the rows of the KS 1 survivor is dropped with its rows: the item starts at the survivor's
        // first row, and its key and plain-decode flag are the survivor's
        let (items, views) = plan_entries(vec![(lab(7), buf(ptr, 1024, 4096, 0)), (mtp(8), buf(ptr, 4096, 4096, 1024))], false);
        assert_eq!(items, vec![PlanItem { key: 8, src: at(ptr, 1024 * 4096 * 2), n: 4096, k: 4096, ks: 1, plain_decode: false, raw_pct: coded::MAX_RAW_BLOCK_PCT }]);
        assert_eq!(views, vec![view(8, 0, 0, 4096)]);
        // a member the rules refuse (an empty slice, rows past usize) neither packs nor poisons the group
        let (items, views) = plan_entries(
            vec![(lab(1), buf(ptr, 0, 4096, 0)), (lab(2), buf(ptr, 1024, 4096, usize::MAX)), (lab(3), buf(ptr, 2048, 4096, 0)), (lab(4), buf(ptr, 16, 4096, 8192))],
            false,
        );
        assert_eq!(items, vec![PlanItem { key: 3, src: at(ptr, 0), n: 2048, k: 4096, ks: 2, plain_decode: true, raw_pct: coded::MAX_RAW_BLOCK_PCT }]);
        assert_eq!(views, vec![view(3, 0, 0, 2048)]);
    }

    #[test]
    fn group_needs_aligned_ptr() {
        default_split();
        let one = |ptr: usize| plan_entries(vec![(lab(1), buf(ptr, 2048, 4096, 0))], false).0.len();
        assert_eq!(one(0x1000_0000), 1);
        assert_eq!(one(0x1000_0008), 0, "8-byte aligned");
        assert_eq!(one(0x1000_0001), 0);
        assert_eq!(one(0), 0, "null");
    }

    #[test]
    fn groups_take_their_first_members_place() {
        default_split();
        let (a, b) = (0x1000_0000, 0x5000_0000);
        let (items, views) = plan_entries(
            vec![(lab(1), store(1, 4096, 2048)), (lab(2), buf(a, 2048, 4096, 0)), (lab(3), store(3, 8192, 2048)), (lab(4), buf(b, 2048, 4096, 0)), (lab(5), buf(a, 1024, 4096, 1024))],
            false,
        );
        assert_eq!(items.iter().map(|i| i.key).collect::<Vec<_>>(), vec![1, 2, 3, 4]);
        // views are listed per item: label 5 reads the second half of the group item that label 2 opened
        assert_eq!(views, vec![view(1, 0, 0, 4096), view(2, 1, 0, 2048), view(5, 1, 1024, 1024), view(3, 2, 0, 8192), view(4, 3, 0, 2048)]);
    }

    #[test]
    #[should_panic(expected = "used twice")]
    fn duplicate_keys_panic() {
        let _ = plan_entries(vec![(lab(1), store(1, 4096, 2048)), (lab(1), store(2, 4096, 2048))], false);
    }

    #[test]
    fn disable_silent_clears_plans_even_when_phase_is_off() {
        let item = PlanItem {
            key: 0,
            src: ItemSrc::Ptr(std::ptr::null()),
            n: 2048,
            k: 4096,
            ks: 1,
            plain_decode: true,
            raw_pct: coded::MAX_RAW_BLOCK_PCT,
        };
        let mut st = CodedState {
            mode: CodedMode::On,
            plan: vec![item],
            views: vec![LabelView { key: 0, item: 0, row0: 0, n: 2048 }],
            hc_plan: vec![PlanItem { key: 1, ..item }],
            phase: Phase::Off,
            started: None,
            blocked_s: 0.0,
            ready_after_s: None,
            report_slab: false,
            slab_reported: false,
        };
        st.disable_silent();
        assert!(st.plan.is_empty() && st.views.is_empty() && st.hc_plan.is_empty());
        assert!(st.nothing_to_pack());
    }

    #[test]
    fn mtp_only_items_leave_plain_decode() {
        default_split();
        let ptr = 0x1000_0000;
        let flag = |a: CodedLabel, b: CodedLabel| plan_entries(vec![(a, buf(ptr, 2048, 4096, 0)), (b, buf(ptr, 2048, 4096, 0))], false).0[0].plain_decode;
        assert!(flag(lab(1), mtp(2)));
        assert!(flag(mtp(1), lab(2)));
        assert!(!flag(mtp(1), mtp(2)));
        assert!(!plan_entries(vec![(mtp(1), store(1, 2048, 2048))], false).0[0].plain_decode);
    }


}
