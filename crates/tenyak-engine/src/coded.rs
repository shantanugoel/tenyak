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
use std::time::Instant;

use knobs::Ns;
use tenyak_cuda::coded::{self, CodedMat, CodedPacker, CodedSet, PackItem, W};
use tenyak_model::{Dtype, ModelStore, TextConfig};

use crate::hc::HcCoded;
use crate::memguard;
use crate::weights::{HcWeights, Weights};

/// `TENYAK_CODED`: `0` off, `1` on (the default).  The two test modes are namespace keys now:
/// `TENYAK_CHECK=coded-force` lifts the shape and byte thresholds, so it also codes every matrix the
/// format can hold (the tiny oracle model's, whose shapes are below the perf thresholds and whose coded
/// rows are bigger than raw), and `TENYAK_CHECK=coded-zero-trailer` is the packer-side negative control
/// (`force` with every escape count zeroed: outputs must then differ).  The deprecated `TENYAK_CODED=force`
/// / `=zero-trailer` spellings arrive through the namespace alias and go in 0.11.0.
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

/// MemAvailable the box keeps with the hyper-connection copy resident (the repo's floor at the
/// recommended maximum context of every preset, `docs/bench/qwen4-35b-a3b.md` "Verified maximum context").
pub const HC_FLOOR: u64 = 8 << 30;
/// How far MemAvailable still falls after the pack starts (the prefix cache, graph captures and the
/// first long prefill's buffers): HC is kept only if the floor holds beyond it.  The largest
/// warm -> min drop measured with the coded copy resident is 0.43 GiB (FP8, bf16 KV, 704k: warm
/// 10.16 -> min 9.73 GiB, `docs/bench/qwen4-35b-a3b.md` "Verified maximum context"), so 1 GiB is a
/// margin over it.
pub const HC_DRIFT: u64 = 1 << 30;
/// The margin the HC copy is held to, against the 4 GiB [`memguard::MARGIN`] of the dense copy.
pub const HC_MARGIN: u64 = HC_FLOOR + HC_DRIFT;
/// `memplan` overstates the real minimum MemAvailable by 8.0-8.7 GiB (`docs/bench/qwen4-35b-a3b.md`):
/// the plan headroom `memplan` holds the HC copy to is the floor plus that gap.  Binary GiB, like
/// every other byte constant here (8.7e9 would be 8.10 GiB and let plans through that the floor
/// was meant to stop).
pub const PLAN_GAP: u64 = (87u64 << 30) / 10;

/// Whether the coded slab fits this run, decided up front from the plan so it never steals
/// from the expert warmer: `Some(reason)` when coding must be off.  Shared by
/// `Qwen4Runner::build` and `memplan` (through [`fit_verdict`]).
///
/// * `base_claimed`: what the engine claims without the slab (state pool, KV cache, workspace,
///   the 8 GiB margin the warm budget keeps).
/// * `warmable`: the bytes this process promotes itself (0 for weights imported from a holder).
/// * `resident`: of those, already resident.  `mem_available`: `/proc/meminfo`, `None` skips
///   that check (`memplan` does not know the load of the box it will run on).
pub fn headroom_verdict(total_mem: u64, base_claimed: u64, warmable: u64, resident: u64, planned: u64, mem_available: Option<u64>) -> Option<String> {
    headroom_verdict_margin(total_mem, base_claimed, warmable, resident, planned, mem_available, memguard::MARGIN)
}

/// [`headroom_verdict`] with the MemAvailable margin to keep after the slab and the weights still to load.
pub fn headroom_verdict_margin(
    total_mem: u64,
    base_claimed: u64,
    warmable: u64,
    resident: u64,
    planned: u64,
    mem_available: Option<u64>,
    margin: u64,
) -> Option<String> {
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
        if need.saturating_add(margin) > avail && !std::env::var("TENYAK_SKIP_MEMGUARD").is_ok_and(|v| v == "1") {
            return Some(format!(
                "the {:.2} GiB coded slab plus the {:.1} GiB of weights still to load would leave less than the {:.1} GiB margin \
                 (MemAvailable {:.1} GiB); decoding stays on the raw copy",
                memguard::gib(planned),
                memguard::gib(warmable.saturating_sub(resident)),
                memguard::gib(margin),
                memguard::gib(avail)
            ));
        }
    }
    None
}

/// What of the coded copy survives the start-up memory check: a refusal reason for each part that
/// must stay off (`dense`: the whole copy; `hc`: only the hyper-connection part).
#[derive(Debug, Default, PartialEq, Eq)]
pub struct CodedFit {
    pub hc: Option<String>,
    pub dense: Option<String>,
}

/// The two-stage start-up decision, shared by `Qwen4Runner::build` and `memplan`: the slab with the
/// HC matrices (`planned_both`) must fit under [`HC_MARGIN`]; if not, HC alone is dropped and the
/// dense slab (`planned_dense`) is judged by itself under the usual margin, so adding the HC copy
/// never turns off a dense copy that fits.  Arguments as [`headroom_verdict`].
pub fn fit_verdict(
    total_mem: u64,
    base_claimed: u64,
    warmable: u64,
    resident: u64,
    planned_dense: u64,
    planned_both: u64,
    mem_available: Option<u64>,
) -> CodedFit {
    let mut fit = CodedFit::default();
    if planned_both > planned_dense {
        fit.hc = headroom_verdict_margin(total_mem, base_claimed, warmable, resident, planned_both, mem_available, HC_MARGIN);
    }
    // only a dropped HC copy leaves the dense one to judge: when the pair fits, so does the part
    if fit.hc.is_some() || planned_both == planned_dense {
        fit.dense = headroom_verdict(total_mem, base_claimed, warmable, resident, planned_dense, mem_available);
    }
    fit
}

/// The late check, right before the slab is allocated with the weights resident: `Err` when not even
/// the dense copy leaves the usual margin (all coding off); `Ok(Some(why))` when the HC copy must stay
/// off; `Ok(None)` when everything fits.  `avail` is `MemAvailable` (`None` passes).
pub fn late_verdict(avail: Option<u64>, planned_dense: u64, planned_both: u64) -> Result<Option<String>, String> {
    let hc = if planned_both > planned_dense {
        memguard::check_fits_avail(planned_both, HC_MARGIN, avail, false, "the coded weight copy with its hyper-connection part").err()
    } else {
        None
    };
    let planned = if planned_both > planned_dense && hc.is_none() { planned_both } else { planned_dense };
    memguard::check_fits_avail(planned, memguard::MARGIN, avail, false, "the coded weight copy")?;
    Ok(hc)
}

pub fn coded_mode() -> CodedMode {
    // the namespace keys first; `TENYAK_CODED=force` / `=zero-trailer` reach them through the alias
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
    /// Rows `row_offset .. row_offset + n` of a runner-owned row-major `[*, k]` BF16 device buffer that starts
    /// at `ptr` (the buffer's start, not the rows').  Buffer sources with the same `ptr` and `k` are packed
    /// once, over the hull of their rows, and each gets a row view: `kv_w`, its K half and its V half share
    /// one packed matrix.  The buffer must stay allocated and unchanged while the state lives, because the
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
    Buffer { ptr: *const c_void, n: usize, k: usize, row_offset: usize },
}

struct Member {
    label: CodedLabel,
    n: usize,
    row_offset: usize,
}

/// Buffer sources over one device buffer and K.
struct Group {
    ptr: *const c_void,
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
            Entry::Buffer { ptr, n, k, row_offset } => {
                let m = Member { label, n, row_offset };
                match groups.iter().position(|g| g.ptr == ptr && g.k == k) {
                    Some(i) => groups[i].members.push(m),
                    None => {
                        groups.push(Group { ptr, k, members: vec![m] });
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
    // a null or misaligned buffer cannot feed the packer (16-byte vector loads)
    if g.ptr.is_null() || !(g.ptr as usize).is_multiple_of(16) {
        return;
    }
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
    if (g.ptr as usize).checked_add(end).is_none() {
        return;
    }
    let src = ItemSrc::Ptr((g.ptr as *const u8).wrapping_add(off) as *const c_void);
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

enum Phase {
    /// waiting for the first forward to finish and the weights to be resident
    Pending,
    Packing(Box<CodedPacker>),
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
}

impl CodedState {
    /// Metadata only: no I/O, no device allocation.  Qwen4's dense weights, by store tensor id, in the order the
    /// slab is laid out, then the hyper-connection down / up matrices of every layer (#71), which
    /// [`Self::plan_hc`] keeps in a plan of their own so they can be dropped alone.
    pub fn new(w: &Weights, store: &ModelStore, cfg: &TextConfig, mode: CodedMode) -> Self {
        let mut sources = Vec::new();
        if mode != CodedMode::Off {
            // the MTP head is coded like the rest, but plain decode never reads it
            let mut add = |id: usize, mtp: bool| sources.push((CodedLabel { key: id, plain_decode: !mtp }, CodedSource::Store(id)));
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
                        // TENYAK_MTP=0) is never read: it gets no coded copy and is not promoted for one
                        if !store.should_warm(i) || i.dtype != Dtype::BF16 || i.shape.len() != 2 || !i.is_contiguous() {
                            continue;
                        }
                        entries.push((label, Entry::Store { id, n: i.shape[0], k: i.shape[1] }));
                    }
                    CodedSource::Buffer { ptr, n, k, row_offset } => entries.push((label, Entry::Buffer { ptr, n, k, row_offset })),
                }
            }
        }
        let (plan, views) = plan_entries(entries, force);
        let phase = if plan.is_empty() { Phase::Off } else { Phase::Pending };
        Self { mode, plan, views, hc_plan: Vec::new(), phase, started: None, blocked_s: 0.0, ready_after_s: None }
    }

    /// The hyper-connection part of the plan (#71), after the dense items: one item per HC matrix whose shape
    /// the decode-sized HC kernels take.  `down` is `[lowr, hc*h]`, `up` is `[hc*h, lowr]`; a shape they do not
    /// take (the tiny test models: `lowr = 32`) is not packed even under `force`.  Each matrix is its own
    /// label (a store tensor, the whole packed matrix), so `views` keeps indexing `plan` ++ `hc_plan`.
    fn plan_hc(&mut self, w: &Weights, store: &ModelStore, cfg: &TextConfig) {
        if self.mode == CodedMode::Off {
            return;
        }
        let (h, hc, lowr) = (cfg.hidden_size, cfg.hc_count, cfg.hc_lowrank);
        // (tensor, in the MTP head, what reads its copy)
        let mut want: Vec<(usize, bool, Kind)> = Vec::new();
        let mut hc_pair = |m: &HcWeights, mtp: bool| {
            want.push((m.down, mtp, Kind::HcDown));
            want.push((m.up, mtp, Kind::HcUp));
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
            // TENYAK_MTP=0) is never read: it gets no coded copy and is not promoted for one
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

    /// Whether the hyper-connection matrices are still in the plan.
    pub fn hc_planned(&self) -> bool {
        !self.hc_plan.is_empty()
    }

    /// The coded copies of a hyper-connection's `down` and `up`, once packed (`None` for a matrix that
    /// has none: HC off, rejected by the packer, or not yet packed), as `hc::hyper_connection` takes them.
    pub fn hc(&self, hcw: &HcWeights) -> HcCoded<'_> {
        (self.get(hcw.down), self.get(hcw.up))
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
                        Ok(Some(mut p)) if matches!(self.mode, CodedMode::Force | CodedMode::ZeroTrailer) => match p.wait() {
                            Ok(()) => self.finish(p),
                            Err(e) => {
                                eprintln!("[coded] off: {e}");
                                Phase::Off
                            }
                        },
                        Ok(Some(p)) => Phase::Packing(Box::new(p)),
                        // the late check dropped the last planned items: nothing to pack, and `drop_hc`
                        // already logged why and left the state off
                        Ok(None) => Phase::Off,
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
        self.hc_plan.clear();
        // the labels that read an HC item go with it
        let dense = self.plan.len();
        self.views.retain(|v| v.item < dense);
        if self.plan.is_empty() {
            self.phase = Phase::Off;
        }
    }

    /// The start-up memory decision (`Qwen4Runner::build`; `memplan` asks [`fit_verdict`] the same
    /// question): HC first, then the dense copy.  Arguments as [`headroom_verdict`].
    pub fn fit(&mut self, total_mem: u64, base_claimed: u64, warmable: u64, resident: u64, mem_available: Option<u64>) {
        let fit = fit_verdict(
            total_mem,
            base_claimed,
            warmable,
            resident,
            self.planned_bytes_dense() as u64,
            self.planned_bytes() as u64,
            mem_available,
        );
        if let Some(why) = fit.dense {
            self.disable(&why);
        } else if let Some(why) = fit.hc {
            self.drop_hc(&why);
        }
    }

    /// The late memory check, right before the slab is allocated with the weights resident: `Err`
    /// when not even the dense copy leaves the usual margin (all coding off); otherwise the HC part
    /// is dropped alone when it would breach its own floor, and what is left is what gets packed.
    fn late_check(&mut self, avail: Option<u64>) -> Result<(), String> {
        // the HC part (+0.6 GiB) needs the 8 GiB floor of the presets; short of that HC goes and dense stays
        if let Some(why) = late_verdict(avail, self.planned_bytes_dense() as u64, self.planned_bytes() as u64)? {
            self.drop_hc(&why);
        }
        Ok(())
    }

    /// Whether the late check left anything to pack.
    fn nothing_to_pack(&self) -> bool {
        self.plan.is_empty() && self.hc_plan.is_empty()
    }

    /// `Ok(None)` when the late check dropped the last planned items: a packer started with no items
    /// would allocate its scratch buffers and end in a `[coded] 0/0 matrices coded` line.
    fn start(&mut self, store: &ModelStore) -> Result<Option<CodedPacker>, String> {
        // the slab is allocated now, with the weights resident: it must leave the box its margin
        let avail = if memguard::skip_requested() { None } else { memguard::mem_available() };
        self.late_check(avail)?;
        if self.nothing_to_pack() {
            return Ok(None);
        }
        let mut items = Vec::with_capacity(self.plan.len() + self.hc_plan.len());
        for p in self.plan.iter().chain(&self.hc_plan) {
            let w = match p.src {
                ItemSrc::Store(id) => store.device_ptr(id)? as *const c_void,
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
        // what a plain decode token reads of the accepted matrices, exact: a coded matrix streams
        // `blocks` x 1552 B plus 2048 B per raw-flagged block (the kernel fetches the block first,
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
            coded_read += r.blocks * coded::BLK as u64 + r.raw_blocks * coded::RAW_BLK_BYTES as u64;
            counted += 1;
        }
        eprintln!(
            "[coded] {accepted}/{} matrices coded{}, slab {:.2} GiB, {esc} escapes in {weights} weights, {raw_blocks} raw blocks, packed in {:.0} ms (side stream; the first forward waited {:.0} ms to start it); plain decode reads: {counted} matrices, raw_replaced_bytes={raw_replaced} coded_read_bytes={coded_read}",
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
    use super::*;

    /// Both projections come from the one shared layout walk, and an empty plan
    /// has no slab at all (the packer is never started, so no scratch or pinned
    /// buffer either).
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

    // ------------------------------------------------------------------ the planner (CPU only: no store, no device)

    /// `plan_ks` follows the K split `TENYAK_SKINNY_BIG_N` sets: with it set these shape tests assert something else.
    fn default_split() {
        assert!(std::env::var_os("TENYAK_SKINNY_BIG_N").is_none(), "run these tests with TENYAK_SKINNY_BIG_N unset");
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
        Entry::Buffer { ptr: ptr as *const c_void, n, k, row_offset }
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

    /// The five matrices #69 would code (`models/inkling-2-mini`) all grow under 1,024-weight blocks: nothing is planned.
    #[test]
    fn inkling_shapes_plan_nothing() {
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
        assert!(items.is_empty() && views.is_empty(), "{items:?}");
        // the test modes lift the byte rule: kv_w and its halves are one item, then qrg_sink_w, wo_ud and lm_head
        let (items, views) = plan_entries(entries(), true);
        let shapes: Vec<_> = items.iter().map(|i| (i.key, i.n, i.k, i.ks)).collect();
        assert_eq!(shapes, vec![(1, 2048, 2304, 2), (4, 6552, 2304, 1), (5, 2304, 3072, 2), (6, 200058, 2304, 1)]);
        assert_eq!(views.len(), 6);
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
    fn mtp_only_items_leave_plain_decode() {
        default_split();
        let ptr = 0x1000_0000;
        let flag = |a: CodedLabel, b: CodedLabel| plan_entries(vec![(a, buf(ptr, 2048, 4096, 0)), (b, buf(ptr, 2048, 4096, 0))], false).0[0].plain_decode;
        assert!(flag(lab(1), mtp(2)));
        assert!(flag(mtp(1), lab(2)));
        assert!(!flag(mtp(1), mtp(2)));
        assert!(!plan_entries(vec![(mtp(1), store(1, 2048, 2048))], false).0[0].plain_decode);
    }

    // The hyper-connection part (#71) is +0.63 GiB on top of the 2.76 GiB dense copy.
    const DENSE: f64 = 2.76;
    const BOTH: f64 = 3.39;

    /// Start-up: the pair does not fit the warm budget, the dense copy alone does, so only HC goes.
    #[test]
    fn startup_drops_hc_before_dense_when_the_warm_budget_is_tight() {
        // budget without any copy: 121.6 - 50.8 = 70.8; the weights need 67.7: dense (2.76) leaves 68.04
        // and fits; dense + HC (3.39) leaves 67.41 and does not
        let base = g(50.8);
        let fit = fit_verdict(g(121.6), base, g(67.7), 0, g(DENSE), g(BOTH), None);
        assert!(fit.dense.is_none(), "{fit:?}");
        assert!(fit.hc.as_deref().is_some_and(|w| w.contains("warm budget")), "{fit:?}");
        // a box where both fit keeps both
        assert_eq!(fit_verdict(g(121.6), g(40.0), g(67.7), 0, g(DENSE), g(BOTH), None), CodedFit::default());
        // a box where not even the dense copy fits: both refused, HC for its part and dense for itself
        let fit = fit_verdict(g(121.6), g(52.0), g(67.7), 0, g(DENSE), g(BOTH), None);
        assert!(fit.dense.is_some() && fit.hc.is_some(), "{fit:?}");
        // no HC planned (TENYAK_CODED on a model without them): the dense verdict alone
        assert!(fit_verdict(g(121.6), g(50.8), g(67.7), 0, g(DENSE), g(DENSE), None).dense.is_none());
        assert!(fit_verdict(g(121.6), g(52.0), g(67.7), 0, g(DENSE), g(DENSE), None).dense.is_some());
        // nothing planned
        assert_eq!(fit_verdict(g(121.6), g(52.0), g(67.7), 0, 0, 0, None), CodedFit::default());
    }

    /// Start-up, on MemAvailable: HC needs the 8 GiB floor (plus drift), dense the usual 4 GiB.
    #[test]
    fn startup_holds_hc_to_its_floor_and_dense_to_the_margin() {
        let (total, base) = (g(121.6), g(30.0));
        // weights resident: only the slabs count against MemAvailable
        let at = |avail: f64| fit_verdict(total, base, g(67.7), g(67.7), g(DENSE), g(BOTH), Some(g(avail)));
        // 3.39 + 4 GiB (dense margin) = 7.39 fits, 3.39 + HC_MARGIN does not: dense stays, HC goes
        let need_hc = BOTH + HC_MARGIN as f64 / GIB as f64;
        assert_eq!(at(need_hc + 0.01), CodedFit::default());
        let fit = at(need_hc - 0.01);
        assert!(fit.dense.is_none() && fit.hc.as_deref().is_some_and(|w| w.contains("margin")), "{fit:?}");
        // between the two margins: still dense only
        assert!(at(DENSE + 4.5).dense.is_none() && at(DENSE + 4.5).hc.is_some());
        // under the dense margin as well: everything off
        assert!(at(DENSE + 3.9).dense.is_some());
    }

    /// The late check, right before the allocation: the case the review named, MemAvailable that fits
    /// dense + the 4 GiB margin but not dense + HC + the floor.
    #[test]
    fn late_check_drops_hc_and_keeps_dense() {
        let (dense, both) = (g(DENSE), g(BOTH));
        let floor = HC_MARGIN;
        // plenty: both stay
        assert_eq!(late_verdict(Some(both + floor + 1), dense, both), Ok(None));
        // one byte short of dense + HC + floor, still above dense + 4 GiB: HC off, dense on
        let why = late_verdict(Some(both + floor - 1), dense, both).expect("dense still fits").expect("HC must go");
        assert!(why.contains("hyper-connection"), "{why}");
        assert_eq!(late_verdict(Some(dense + (4 << 30)), dense, both).map(|r| r.is_some()), Ok(true));
        // under dense + 4 GiB: everything off
        assert!(late_verdict(Some(dense + (4 << 30) - 1), dense, both).is_err());
        // no HC planned: the dense margin alone
        assert_eq!(late_verdict(Some(dense + (4 << 30)), dense, dense), Ok(None));
        assert!(late_verdict(Some(dense + (4 << 30) - 1), dense, dense).is_err());
        // no /proc/meminfo: passes
        assert_eq!(late_verdict(None, dense, both), Ok(None));
    }

    /// The presets' floor is 8 GiB of real MemAvailable and `memplan` overstates the real minimum by up to 8.7 GiB.
    #[test]
    fn plan_gap_is_the_documented_one() {
        // binary GiB, as the doc comment and `memplan` print it: 8.7e9 bytes is 8.10 GiB and let
        // plans through the floor was meant to stop
        assert_eq!(PLAN_GAP, (87u64 << 30) / 10);
        assert_eq!(PLAN_GAP, 9_341_553_868);
        // the plan line `memplan` holds the HC copy to, as it prints it: 8 + 8.7 GiB
        assert_eq!(format!("{:.1}", (HC_FLOOR + PLAN_GAP) as f64 / GIB as f64), "16.7");
        const { assert!(HC_MARGIN >= 8 << 30) };
    }

    /// A plan whose only items are hyper-connection ones, on a box that cannot take them: the late
    /// check drops HC, which empties the plan.  Nothing may be left to pack (an empty packer would
    /// allocate its scratch and log `[coded] 0/0 matrices coded`).
    #[test]
    fn late_check_that_empties_the_plan_leaves_nothing_to_pack() {
        let hc = PlanItem { key: 0, src: ItemSrc::Store(0), n: 256, k: 8192, ks: 1, plain_decode: true, raw_pct: coded::HC_RAW_BLOCK_PCT };
        let mut st = CodedState {
            mode: CodedMode::On,
            plan: vec![],
            views: vec![],
            hc_plan: vec![hc],
            phase: Phase::Pending,
            started: None,
            blocked_s: 0.0,
            ready_after_s: None,
        };
        assert!(!st.nothing_to_pack());
        assert!(st.hc_planned());
        // MemAvailable that takes the (empty) dense copy under the 4 GiB margin but not the HC part
        // under its own: HC goes, and with it the whole plan
        st.late_check(Some((4 << 30) + 1)).expect("the dense copy is not planned, so it cannot be refused");
        assert!(!st.hc_planned());
        assert!(st.nothing_to_pack());
        assert!(matches!(st.phase, Phase::Off));
        assert_eq!(st.planned_bytes(), 0);
        assert!(st.settled());
    }

    /// The same late check with dense matrices still planned: the HC part goes alone and there is
    /// still something to pack.
    #[test]
    fn late_check_that_keeps_dense_still_has_something_to_pack() {
        let dense = PlanItem { key: 1, src: ItemSrc::Store(1), n: 8192, k: 4096, ks: 1, plain_decode: true, raw_pct: coded::MAX_RAW_BLOCK_PCT };
        let hc = PlanItem { key: 0, src: ItemSrc::Store(0), n: 256, k: 8192, ks: 1, plain_decode: true, raw_pct: coded::HC_RAW_BLOCK_PCT };
        let mut st = CodedState {
            mode: CodedMode::On,
            plan: vec![dense],
            views: vec![],
            hc_plan: vec![hc],
            phase: Phase::Pending,
            started: None,
            blocked_s: 0.0,
            ready_after_s: None,
        };
        let (dense_bytes, both_bytes) = (st.planned_bytes_dense() as u64, st.planned_bytes() as u64);
        // MemAvailable between the two margins: dense + 4 GiB fits, dense + HC + HC_MARGIN does not
        st.late_check(Some(dense_bytes + (4 << 30))).expect("dense still fits");
        assert!(!st.hc_planned());
        assert!(!st.nothing_to_pack());
        assert_eq!(st.planned_bytes() as u64, dense_bytes);
        assert!(both_bytes > dense_bytes);
        assert!(matches!(st.phase, Phase::Pending));
    }
}
