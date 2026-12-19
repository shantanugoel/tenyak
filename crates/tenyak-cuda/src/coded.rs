//! Lossless 12-bit coded BF16 dense weights (#60): host side of
//! `kernels/tenyak_codec.cu` (the device packer) and `kernels/tenyak_skinny_coded.cuh`
//! (the coded skinny GEMM).  The layout is documented in `kernels/tenyak_coded_fmt.h`.
//!
//! A coded copy sits *beside* the raw weights (they stay: prefill, `T > 16`, the
//! DFlash control slice and every other reader keep using them) and is only read by
//! decode-sized GEMMs, which produce the same bits from fewer bytes (0.758x).
//!
//! Packing is a small state machine over one side stream, advanced from the host
//! without ever blocking the engine stream: [`CodedPacker::poll`] runs the next phase
//! when the previous phase's event is ready (histograms -> encode -> raw blocks), so
//! a whole boot costs three event queries, not three syncs per matrix.

use std::collections::HashMap;
use std::os::raw::{c_int, c_void};
use std::time::Instant;

use crate::bufspec::{check_drift, BufAllocError, BufBacking, BufObservation, BufRow, BufTable};
use crate::kernels::{SkinnyKs, SkinnyOpts};
use crate::{legacy_sync, memcpy_async, memset_async, DeviceBuf, Event, Lt, PinnedBuf, Stream, MEMCPY_DEVICE_TO_HOST, MEMCPY_HOST_TO_DEVICE};

extern "C" {
    fn ty_skinny_gemm_coded(
        x: *const c_void,
        cw: *const c_void,
        rawtab: *const c_void,
        base: c_int,
        ks: c_int,
        nblk: c_int,
        y: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_skinny_gemm_coded_opts(
        x: *const c_void,
        cw: *const c_void,
        rawtab: *const c_void,
        base: c_int,
        ks: c_int,
        nblk: c_int,
        y: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        big_n: c_int,
        ran: *mut c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_skinny_ks(n: c_int, k: c_int) -> c_int;
    fn ty_skinny_ks_opts(n: c_int, k: c_int, big_n: c_int) -> c_int;
    fn ty_codec_hist(w: *const c_void, count: usize, hist: *mut u64, stream: *mut c_void) -> c_int;
    fn ty_codec_encode(
        w: *const c_void,
        n: c_int,
        k: c_int,
        ks: c_int,
        nblk: c_int,
        base: c_int,
        cw: *mut c_void,
        stats: *mut u64,
        ovf_list: *mut c_int,
        ovf_cap: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_codec_raw_fill(
        w: *const c_void,
        n: c_int,
        k: c_int,
        ks: c_int,
        nblk: c_int,
        cw: *mut c_void,
        rawtab: *mut c_void,
        ovf_sorted: *const c_int,
        count: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_codec_zero_trailers(cw: *mut c_void, nblocks: usize, k: c_int, stream: *mut c_void) -> c_int;
}

/// Bytes per coded block (1,024 weights).
pub const BLK: usize = 1552;
/// 16-byte chunks per block.
pub const BLK_CHUNKS: usize = 128;
/// Bytes of one raw block in the raw table.
pub const RAW_BLK_BYTES: usize = 2048;
/// Escapes a block's trailer can patch; more and the block is stored raw.
pub const MAX_ESC: usize = 3;
/// A matrix stays raw (speed rule, never correctness) above this many escapes per thousand weights...
pub const MAX_ESC_PER_MILLE: u64 = 1;
/// ...or above this share of raw blocks (percent of all blocks).  `proto2/r2_stress_sweep.txt`: at 0.89 %
/// raw blocks coded runs at 0.767x of raw, at 4.4 % 0.85x, at 20.5 % 1.19x.
pub const MAX_RAW_BLOCK_PCT: u64 = 1;
/// The share the hyper-connection down / up matrices (#71) are held to instead: their coded kernels
/// decode a whole 1,024-weight block per token, and `hccheck --small-coded --bench` on the real
/// matrices measured the pair at 0.83x of raw on the typical ones and 0.88x on the worst (3 % / 5.4 %
/// raw blocks) at T = 1, still a win where the dense GEMM's 1 % rule would leave 42 of 168 matrices
/// raw.
pub const HC_RAW_BLOCK_PCT: u64 = 4;
const ALIGN: usize = 2 << 20;

/// The K split `ty_skinny_gemm` uses for an (n, k) GEMM at the production threshold (3072): the
/// order its partial sums are added in.
pub fn skinny_ks(n: usize, k: usize) -> i32 {
    unsafe { ty_skinny_ks(n as c_int, k as c_int) }
}

/// The K split at an explicit threshold option; `None` for an invalid option.
pub fn skinny_ks_with_opts(n: usize, k: usize, opts: SkinnyOpts) -> Option<SkinnyKs> {
    let big_n = opts.big_n_code().ok()?;
    let rc = unsafe { ty_skinny_ks_opts(n as c_int, k as c_int, big_n) };
    SkinnyKs::from_code(rc)
}

/// `Some(ks)` when an (n, k) matrix gets a coded copy: `k` a multiple of 8, a K split of 1 or 2
/// and, unless `force`, the shapes where coding wins:
/// * `n >= 768` and every K slice at least one full block of its format
///   (`256 * chunks_per_lane(k) * KS` columns: 1,024 * KS for four-chunk shapes and 768 * KS for
///   the three-chunk shapes 768, 1536, 2304 and 3072), where the microbench measured a win
///   (a KS = 4 slice is half padding: 1.34-1.45x slower);
/// * coded rows strictly smaller than raw: `coded_row_bytes(k, ks) < 2 * k`.
///   The row count determines the K split, and K determines the block size.
///   The final block in each slice includes its padding in this comparison.
///
/// `force` (the test modes: the tiny models are far below every threshold) lifts both rules.
pub fn plan_ks(n: usize, k: usize, force: bool) -> Option<i32> {
    if n == 0 || k < 8 || !k.is_multiple_of(8) {
        return None;
    }
    let ks = skinny_ks(n, k);
    if ks != 1 && ks != 2 {
        return None;
    }
    if !force
        && (n < 768
            || k < 256 * chunks_per_lane(k) * ks as usize
            || coded_row_bytes(k, ks as usize) >= k.saturating_mul(2))
    {
        return None;
    }
    Some(ks)
}

/// `(n, k, ks)` to pack the hyper-connection down weight `[lowr, hc*h]` for the decode HC kernels
/// (#71), `None` when `ty_hc_small_coded_ok` refuses the shape (so not even `TENYAK_CHECK=coded-force`
/// packs a copy nothing would read).  `KS = 1`: those kernels walk the chunks in their own order,
/// which a lossless random-access layout serves whatever it is.
pub fn plan_hc_down(h: usize, hc: usize, lowr: usize) -> Option<(usize, usize, i32)> {
    crate::ops::hc_small_coded_ok(h, hc, lowr).then_some((lowr, hc * h, 1))
}

/// `(n, k, ks)` to pack the hyper-connection up weight `[hc*h, lowr]` as the matrix
/// `[hc*h*lowr/1024, 1024]` it is when read flat (one 1,024-weight block = four consecutive columns
/// of one stream, which is what the coded up kernel's lanes read), `None` as [`plan_hc_down`].
pub fn plan_hc_up(h: usize, hc: usize, lowr: usize) -> Option<(usize, usize, i32)> {
    crate::ops::hc_small_coded_ok(h, hc, lowr).then_some((hc * h * lowr / 1024, 1024, 1))
}

// Keep the layout in step with tenyak_coded_fmt.h. All consumers select
// the same layout from K, including row views and the scratch benchmark.
const fn chunks_per_lane(k: usize) -> usize {
    match k {
        768 | 1536 | 2304 | 3072 => 3,
        _ => 4,
    }
}

pub const fn block_bytes(k: usize) -> usize {
    32 * chunks_per_lane(k) * 12 + 16
}

pub const fn raw_block_bytes(k: usize) -> usize {
    32 * chunks_per_lane(k) * 16
}

/// Blocks per (row, K slice) for a `k`-column matrix split `ks` ways.
pub fn nblk_for(k: usize, ks: usize) -> usize {
    let chunks = k / 8;
    chunks.div_ceil(ks).div_ceil(32 * chunks_per_lane(k))
}

/// Bytes one coded row takes (raw table excluded): a row is `ks` K slices of `ceil(k / 8 / ks)` chunks,
/// each `nblk_for(k, ks)` blocks of [`block_bytes`] bytes.  A raw row is `2 * k`.
pub fn coded_row_bytes(k: usize, ks: usize) -> usize {
    ks * nblk_for(k, ks) * block_bytes(k)
}

/// A packed matrix: views into the slab, valid for the slab's lifetime.
#[derive(Debug, Clone, Copy)]
pub struct CodedMat {
    pub cw: *const c_void,
    pub rawtab: *const c_void,
    pub base: i32,
    pub ks: i32,
    pub nblk: i32,
    pub n: usize,
    pub k: usize,
}

// SAFETY: device addresses into a slab that outlives every user (the owner holds both).
unsafe impl Send for CodedMat {}
unsafe impl Sync for CodedMat {}

impl CodedMat {
    /// Rows `r0 .. r0 + n` of this matrix as a matrix of their own, for a reader that wants a slice of
    /// one packed matrix.  `None` for an empty or out-of-range slice.
    ///
    /// * A row consists of `ks * nblk` blocks, all a multiple of 16 bytes, so the view's `cw` stays 16-byte aligned.
    /// * A raw block's trailer indexes the **whole** matrix's raw table in block order (`reference_pack`:
    ///   `tr[4..8]` = the running raw-block count), so the view keeps the parent's `rawtab` and `base`.
    /// * The coded GEMM serves a view only when the call's own `(n, k)` has the K split the matrix was packed
    ///   with (`tenyak_skinny.cu:108`, `ks != skinny_ks(n, k)`); otherwise [`Lt::gemm_w`] streams the raw copy,
    ///   which the caller must point at the view's first row.
    pub fn rows(&self, r0: usize, n: usize) -> Option<CodedMat> {
        let end = r0.checked_add(n)?;
        if n == 0 || end > self.n || self.ks < 1 || self.nblk < 1 {
            return None;
        }
        let off = (self.ks as usize).checked_mul(self.nblk as usize)?.checked_mul(block_bytes(self.k))?.checked_mul(r0)?;
        // wrapping_add: `cw` is a device address, not a Rust allocation, so no in-bounds claim is made
        let cw = (self.cw as *const u8).wrapping_add(off) as *const c_void;
        Some(CodedMat { cw, n, ..*self })
    }
}

/// A weight operand for [`Lt::gemm_w`].
#[derive(Clone, Copy)]
pub enum W<'a> {
    Raw(*const c_void),
    /// `raw` is always valid: the coded GEMM declines (shape, M, K split, alignment, env) and the
    /// call streams the raw copy.
    Coded { raw: *const c_void, c: &'a CodedMat },
}

impl Lt {
    /// `C[m,n] = A[m,k] * W[n,k]^T`, as [`Lt::gemm_bf16_raw`]; a coded `W` is read through the coded
    /// skinny GEMM when it serves the call and bit-identically through the raw copy otherwise.
    pub fn gemm_w(
        &self,
        stream: &Stream,
        a: *const c_void,
        w: W<'_>,
        c: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> Result<(), i32> {
        match w {
            W::Raw(p) => self.gemm_bf16_raw(stream, a, p, c, m, n, k),
            W::Coded { raw, c: cm } => {
                // A prefix of the rows is a coded matrix too (MTP's `cols`, DFlash's 64k head); the
                // caller may not ask for more rows or another K than were packed.
                if n <= cm.n && k == cm.k {
                    let rc = unsafe {
                        ty_skinny_gemm_coded(
                            a,
                            cm.cw,
                            cm.rawtab,
                            cm.base,
                            cm.ks,
                            cm.nblk,
                            c,
                            m as c_int,
                            n as c_int,
                            k as c_int,
                            stream.as_ptr(),
                        )
                    };
                    if rc == 0 {
                        return Ok(());
                    }
                    if rc < 0 {
                        return Err(-rc);
                    }
                }
                self.gemm_bf16_raw(stream, a, raw, c, m, n, k)
            }
        }
    }
}

// ------------------------------------------------------------------ layout

#[derive(Debug, Clone, Copy)]
struct ItemLayout {
    nblk: usize,
    blocks: usize,
    cw_off: usize,
    raw_off: usize,
    raw_cap: usize,
}

/// Where every coded matrix lives in the one slab: each `cw` on a 2 MiB boundary (the rule
/// `ModelStore` measured an 8 % decode loss for), the raw tables after them, sized for the most
/// raw blocks the packer rule admits for that matrix ([`MAX_RAW_BLOCK_PCT`] or [`HC_RAW_BLOCK_PCT`]).
#[derive(Debug, Clone)]
pub struct SlabLayout {
    items: Vec<ItemLayout>,
    pub bytes: usize,
}

impl SlabLayout {
    /// `shapes`: (n, k, ks) per matrix, each under [`MAX_RAW_BLOCK_PCT`].
    pub fn new(shapes: &[(usize, usize, i32)]) -> Self {
        Self::with_reserve(shapes, &vec![100; shapes.len()])
    }

    /// [`SlabLayout::new`] with each matrix's raw-block share (percent) given.
    /// Shared by the packer, the dense-only projection and the full layout so
    /// all three walk the same source eligibility, divisors and alignment.
    pub fn with_raw_pcts(shapes: &[(usize, usize, i32)], raw_pcts: &[u64]) -> Self {
        assert_eq!(shapes.len(), raw_pcts.len(), "one raw-block share per matrix");
        Self::with_reserve(shapes, &raw_divisors(raw_pcts))
    }

    /// `divs[i]`: the raw table of matrix `i` holds `blocks / divs[i]` raw blocks (100 = the 1 % rule).
    fn with_reserve(shapes: &[(usize, usize, i32)], divs: &[usize]) -> Self {
        let mut items = Vec::with_capacity(shapes.len());
        let mut off = 0usize;
        for (i, &(n, k, ks)) in shapes.iter().enumerate() {
            let ks = ks as usize;
            let nblk = nblk_for(k, ks);
            let blocks = n * ks * nblk;
            off = off.next_multiple_of(ALIGN);
            items.push(ItemLayout { nblk, blocks, cw_off: off, raw_off: 0, raw_cap: blocks.div_ceil(divs[i].max(1)) });
            off += blocks * block_bytes(k);
        }
        off = off.next_multiple_of(ALIGN);
        for (it, &(_, k, _)) in items.iter_mut().zip(shapes) {
            it.raw_off = off;
            off += (it.raw_cap * raw_block_bytes(k)).next_multiple_of(256);
        }
        Self { items, bytes: off.next_multiple_of(ALIGN) }
    }

    /// The packer's four buffers for this layout, in allocation order: the slab, the
    /// device scratch and the pinned `down` / `up` mirrors.  `lists` is the raw-table
    /// reserve of every item, at least one each; the scratch and `down` hold the
    /// histograms, the per-item stats and the overflow lists, `up` the sorted lists.
    pub fn packer_rows(&self) -> Vec<BufRow> {
        let n = self.items.len();
        let lists: usize = self.items.iter().map(|it| it.raw_cap.max(1)).sum();
        let scratch = ((128 + STATS_PER_ITEM) * n * 8 + lists * 4).max(256);
        vec![
            BufRow::device("slab", self.bytes),
            BufRow::device("scratch", scratch),
            BufRow::pinned("down", scratch),
            BufRow::pinned("up", (lists * 4).max(256)),
        ]
    }
}

/// The raw-table divisor of each matrix: its raw table holds `blocks / div` blocks
/// (`100` = the 1 % rule, `25` = the hyper-connection one).  Shared by
/// [`slab_bytes_with`], [`CodedPacker::start_with`] and the engine's two projections.
pub fn raw_divisors(raw_pcts: &[u64]) -> Vec<usize> {
    raw_pcts.iter().map(|p| (100 / p.max(&1)) as usize).collect()
}

/// Bytes of the slab for these shapes (what the engine reserves before the warm budget).
pub fn slab_bytes(shapes: &[(usize, usize, i32)]) -> usize {
    SlabLayout::new(shapes).bytes
}

/// [`slab_bytes`] with the raw-block share (percent) each matrix is held to.
pub fn slab_bytes_with(shapes: &[(usize, usize, i32)], raw_pcts: &[u64]) -> usize {
    SlabLayout::with_raw_pcts(shapes, raw_pcts).bytes
}

// ------------------------------------------------------------------ packer

/// Which matrices the packer keeps coded.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PackRule {
    /// The speed rule: at most 0.1 % escapes and the item's own share of raw blocks
    /// ([`MAX_RAW_BLOCK_PCT`] for a decode GEMM's matrix, [`HC_RAW_BLOCK_PCT`] for a hyper-connection
    /// one), else the matrix stays raw.
    Speed,
    /// Keep every matrix that fits its raw-table reserve (tests that must exercise raw blocks).
    Any,
}

/// One matrix to pack: `w` is its raw bf16 device copy (row-major `[n][k]`, 16-byte aligned).
#[derive(Debug, Clone, Copy)]
pub struct PackItem {
    pub key: usize,
    pub w: *const c_void,
    pub n: usize,
    pub k: usize,
    pub ks: i32,
    /// Raw blocks (percent of all blocks) the speed rule admits for this matrix: [`MAX_RAW_BLOCK_PCT`]
    /// for a decode GEMM's matrix, [`HC_RAW_BLOCK_PCT`] for a hyper-connection one.
    pub raw_pct: u64,
}

/// What the packer found in one matrix.
#[derive(Debug, Clone, Copy, Default)]
pub struct ItemReport {
    pub key: usize,
    pub n: usize,
    pub k: usize,
    pub ks: i32,
    pub base: i32,
    pub escapes: u64,
    pub esc_blocks: u64,
    pub raw_blocks: u64,
    pub blocks: u64,
    /// false: the matrix broke the speed rule and stays raw (it has no entry in the set).
    pub accepted: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Phase {
    Hist,
    Encode,
    Fill,
    Done,
}

/// The finished slab.
pub struct CodedSet {
    _slab: DeviceBuf,
    mats: HashMap<usize, CodedMat>,
    pub report: Vec<ItemReport>,
    pub bytes: usize,
    pub seconds: f64,
}

impl CodedSet {
    pub fn get(&self, key: usize) -> Option<&CodedMat> {
        self.mats.get(&key)
    }
    /// The packer's findings for `key`.
    pub fn report_of(&self, key: usize) -> Option<&ItemReport> {
        self.report.iter().find(|r| r.key == key)
    }
    pub fn len(&self) -> usize {
        self.mats.len()
    }
    pub fn is_empty(&self) -> bool {
        self.mats.is_empty()
    }
}

pub struct CodedPacker {
    _drain: DrainOnDrop,
    slab: DeviceBuf,
    layout: SlabLayout,
    items: Vec<PackItem>,
    stream: Stream,
    ev: Event,
    phase: Phase,
    zero_trailer: bool,
    rule: PackRule,
    t0: Instant,
    // device scratch: hist [items][128] u64 | stats [items][4] u64 | ovf lists
    scratch: DeviceBuf,
    // host mirrors: `down` receives hist/stats/lists, `up` carries the sorted lists back
    down: PinnedBuf,
    up: PinnedBuf,
    list_off: Vec<usize>, // per item, in ints, within the list region
    bases: Vec<i32>,
    report: Vec<ItemReport>,
}

const STATS_PER_ITEM: usize = 4;

/// Drains the packer's side stream when the packer is dropped.  The stream reads the weights
/// and writes the slab, the scratch and the pinned mirrors, so it has to be idle before any
/// of them (or the weights' owner) goes away.  A field of its own, declared first, so the
/// drain runs before every other field drops and `into_set` can still move the slab out.
struct DrainOnDrop(*mut c_void);

impl Drop for DrainOnDrop {
    fn drop(&mut self) {
        let _ = unsafe { crate::ty_stream_sync(self.0) };
    }
}

impl CodedPacker {
    /// Allocate the slab and the scratch, and queue every histogram.  The weights `items[i].w`
    /// must be resident and unchanged until [`Self::poll`] reports done.
    pub fn start(items: Vec<PackItem>, zero_trailer: bool) -> Result<Self, String> {
        Self::start_with(items, zero_trailer, PackRule::Speed)
    }

    /// [`Self::start`] with an explicit [`PackRule`]; under `Any` the raw-table reserve covers
    /// every block so a test can force any number of raw blocks.
    pub fn start_with(items: Vec<PackItem>, zero_trailer: bool, rule: PackRule) -> Result<Self, String> {
        let t0 = Instant::now();
        let shapes: Vec<(usize, usize, i32)> = items.iter().map(|i| (i.n, i.k, i.ks)).collect();
        let divs: Vec<usize> = if rule == PackRule::Any {
            vec![1; items.len()]
        } else {
            raw_divisors(&items.iter().map(|i| i.raw_pct).collect::<Vec<u64>>())
        };
        let layout = SlabLayout::with_reserve(&shapes, &divs);
        let table = BufTable::from_rows("coded packer", layout.packer_rows());
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let slab = cur.alloc_device("slab", None).map_err(|e| match e {
            BufAllocError::Cuda { row, code } => {
                format!("coded slab {} MiB: cuda {code}", row.spec.bytes >> 20)
            }
            other => other.to_string(),
        })?;
        let ni = items.len();
        let hist_u64 = ni * 128;
        let mut list_off = Vec::with_capacity(ni);
        let mut lists = 0usize;
        for it in &layout.items {
            list_off.push(lists);
            lists += it.raw_cap.max(1);
        }
        // the table's `up` row is this same list total, one i32 per entry
        debug_assert_eq!(table.rows()[3].spec.bytes, (lists * 4).max(256));
        let scratch = cur.alloc_device("scratch", None).map_err(|e| match e {
            BufAllocError::Cuda { row, code } => {
                format!("coded scratch: cuda {code} ({} bytes)", row.spec.bytes)
            }
            other => other.to_string(),
        })?;
        let down = cur.alloc_pinned("down", None).map_err(|e| match e {
            BufAllocError::Cuda { row, code } => {
                format!("coded pinned: cuda {code} ({} bytes)", row.spec.bytes)
            }
            other => other.to_string(),
        })?;
        let up = cur.alloc_pinned("up", None).map_err(|e| match e {
            BufAllocError::Cuda { row, code } => {
                format!("coded pinned: cuda {code} ({} bytes)", row.spec.bytes)
            }
            other => other.to_string(),
        })?;
        cur.finish().map_err(|e| e.to_string())?;
        let observed = [
            BufObservation::root("slab", None, BufBacking::Device, slab.bytes(), slab.as_ptr()),
            BufObservation::root("scratch", None, BufBacking::Device, scratch.bytes(), scratch.as_ptr()),
            BufObservation::root("down", None, BufBacking::Pinned, down.bytes(), down.host_ptr() as *mut c_void),
            BufObservation::root("up", None, BufBacking::Pinned, up.bytes(), up.host_ptr() as *mut c_void),
        ];
        check_drift("coded packer", table.rows(), &observed).map_err(|e| e.to_string())?;
        let stream = Stream::new_nonblocking().map_err(|e| format!("coded stream: cuda {e}"))?;
        let ev = Event::new().map_err(|e| format!("coded event: cuda {e}"))?;
        let p = Self {
            _drain: DrainOnDrop(stream.as_ptr()),
            slab,
            layout,
            items,
            stream,
            ev,
            phase: Phase::Hist,
            zero_trailer,
            rule,
            t0,
            scratch,
            down,
            up,
            list_off,
            bases: vec![0; ni],
            report: Vec::new(),
        };
        // Every access to the slab, the scratch and the weights below runs on the non-blocking
        // `p.stream`, which does not order against the legacy default stream.  What was queued
        // there first (a `TENYAK_CHECK=poison=N` fill of the fresh buffers, the weights' own uploads) has
        // to be finished by the host before this stream starts; the zeroing goes on the stream.
        legacy_sync().map_err(|e| format!("coded legacy sync: cuda {e}"))?;
        memset_async(p.scratch.as_ptr(), 0, p.scratch.bytes(), &p.stream).map_err(|e| format!("coded scratch memset: cuda {e}"))?;
        for (i, it) in p.items.iter().enumerate() {
            let rc = unsafe { ty_codec_hist(it.w, it.n * it.k, p.hist_ptr(i), p.stream.as_ptr()) };
            if rc != 0 {
                return Err(format!("ty_codec_hist: {rc}"));
            }
        }
        // hist and stats are contiguous at the front of the scratch: one copy brings the hists down
        memcpy_async(p.down.host_ptr(), p.scratch.as_ptr(), hist_u64 * 8, MEMCPY_DEVICE_TO_HOST, &p.stream)
            .map_err(|e| format!("coded hist d2h: cuda {e}"))?;
        p.ev.record(&p.stream).map_err(|e| format!("coded event: cuda {e}"))?;
        Ok(p)
    }

    fn hist_ptr(&self, i: usize) -> *mut u64 {
        unsafe { (self.scratch.as_ptr() as *mut u64).add(i * 128) }
    }
    fn stats_off_u64(&self) -> usize {
        self.items.len() * 128
    }
    fn stats_ptr(&self, i: usize) -> *mut u64 {
        unsafe { (self.scratch.as_ptr() as *mut u64).add(self.stats_off_u64() + i * STATS_PER_ITEM) }
    }
    fn list_dev_ptr(&self, i: usize) -> *mut c_int {
        let base = (self.items.len() * (128 + STATS_PER_ITEM)) * 8;
        unsafe { (self.scratch.as_ptr() as *mut u8).add(base + self.list_off[i] * 4) as *mut c_int }
    }
    fn down_u64(&self, idx: usize) -> u64 {
        unsafe { *(self.down.host_ptr() as *const u64).add(idx) }
    }

    pub fn is_done(&self) -> bool {
        self.phase == Phase::Done
    }

    /// Advance to the next phase if the current one has finished on the GPU.  Never blocks.
    /// Returns whether the whole pack is done.
    pub fn poll(&mut self) -> Result<bool, String> {
        if self.phase == Phase::Done {
            return Ok(true);
        }
        if !self.ev.is_ready().map_err(|e| format!("coded event query: cuda {e}"))? {
            return Ok(false);
        }
        let ni = self.items.len();
        match self.phase {
            Phase::Hist => {
                for i in 0..ni {
                    // the best 8-wide window of exponent bits 7..1 (first one on a tie)
                    let h: Vec<u64> = (0..128).map(|b| self.down_u64(i * 128 + b)).collect();
                    let (mut best, mut base) = (0u64, 0i32);
                    for b in 0..=120usize {
                        let s: u64 = h[b..b + 8].iter().sum();
                        if s > best {
                            best = s;
                            base = b as i32;
                        }
                    }
                    self.bases[i] = base;
                }
                for i in 0..ni {
                    let it = self.items[i];
                    let lay = self.layout.items[i];
                    let cw = unsafe { (self.slab.as_ptr() as *mut u8).add(lay.cw_off) } as *mut c_void;
                    let rc = unsafe {
                        ty_codec_encode(
                            it.w,
                            it.n as c_int,
                            it.k as c_int,
                            it.ks,
                            lay.nblk as c_int,
                            self.bases[i],
                            cw,
                            self.stats_ptr(i),
                            self.list_dev_ptr(i),
                            lay.raw_cap as c_int,
                            self.stream.as_ptr(),
                        )
                    };
                    if rc != 0 {
                        return Err(format!("ty_codec_encode: {rc}"));
                    }
                }
                // stats and lists are contiguous after the hists
                let from = self.stats_off_u64() * 8;
                let bytes = self.scratch.bytes().min(self.down.bytes()) - from;
                let src = unsafe { (self.scratch.as_ptr() as *const u8).add(from) } as *const c_void;
                let dst = unsafe { (self.down.host_ptr() as *mut u8).add(from) } as *mut c_void;
                memcpy_async(dst, src, bytes, MEMCPY_DEVICE_TO_HOST, &self.stream).map_err(|e| format!("coded stats d2h: cuda {e}"))?;
                self.ev.record(&self.stream).map_err(|e| format!("coded event: cuda {e}"))?;
                self.phase = Phase::Encode;
                Ok(false)
            }
            Phase::Encode => {
                let list_base = ni * (128 + STATS_PER_ITEM) * 8;
                let mut report = Vec::with_capacity(ni);
                for i in 0..ni {
                    let it = self.items[i];
                    let lay = self.layout.items[i];
                    let so = self.stats_off_u64() + i * STATS_PER_ITEM;
                    let (esc, escb, raw) = (self.down_u64(so), self.down_u64(so + 1), self.down_u64(so + 2));
                    let weights = (it.n * it.k) as u64;
                    let blocks = lay.blocks as u64;
                    let within_rule = esc * 1000 <= weights * MAX_ESC_PER_MILLE && raw * 100 <= blocks * it.raw_pct;
                    let accepted = raw as usize <= lay.raw_cap && (within_rule || self.rule == PackRule::Any);
                    report.push(ItemReport {
                        key: it.key,
                        n: it.n,
                        k: it.k,
                        ks: it.ks,
                        base: self.bases[i],
                        escapes: esc,
                        esc_blocks: escb,
                        raw_blocks: raw,
                        blocks,
                        accepted,
                    });
                    if !accepted || raw == 0 {
                        continue;
                    }
                    // the raw blocks in block order: sort the list, send it back, fill the raw table
                    let src = unsafe { (self.down.host_ptr() as *const u8).add(list_base + self.list_off[i] * 4) as *const c_int };
                    let mut v: Vec<c_int> = unsafe { std::slice::from_raw_parts(src, raw as usize) }.to_vec();
                    v.sort_unstable();
                    let dst_host = unsafe { (self.up.host_ptr() as *mut u8).add(self.list_off[i] * 4) as *mut c_int };
                    unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), dst_host, v.len()) };
                    memcpy_async(self.list_dev_ptr(i) as *mut c_void, dst_host as *const c_void, v.len() * 4, MEMCPY_HOST_TO_DEVICE, &self.stream)
                        .map_err(|e| format!("coded list h2d: cuda {e}"))?;
                    let cw = unsafe { (self.slab.as_ptr() as *mut u8).add(lay.cw_off) } as *mut c_void;
                    let rt = unsafe { (self.slab.as_ptr() as *mut u8).add(lay.raw_off) } as *mut c_void;
                    let rc = unsafe {
                        ty_codec_raw_fill(it.w, it.n as c_int, it.k as c_int, it.ks, lay.nblk as c_int, cw, rt, self.list_dev_ptr(i), v.len() as c_int, self.stream.as_ptr())
                    };
                    if rc != 0 {
                        return Err(format!("ty_codec_raw_fill: {rc}"));
                    }
                }
                if self.zero_trailer {
                    for (i, r) in report.iter().enumerate() {
                        if r.accepted {
                            let lay = self.layout.items[i];
                            let cw = unsafe { (self.slab.as_ptr() as *mut u8).add(lay.cw_off) } as *mut c_void;
                            let rc = unsafe { ty_codec_zero_trailers(cw, lay.blocks, r.k as c_int, self.stream.as_ptr()) };
                            if rc != 0 {
                                return Err(format!("ty_codec_zero_trailers: {rc}"));
                            }
                        }
                    }
                }
                self.report = report;
                self.ev.record(&self.stream).map_err(|e| format!("coded event: cuda {e}"))?;
                self.phase = Phase::Fill;
                Ok(false)
            }
            Phase::Fill => {
                self.phase = Phase::Done;
                Ok(true)
            }
            Phase::Done => Ok(true),
        }
    }

    /// Block until the pack is done (tests and bench binaries; the engine uses [`Self::poll`]).
    pub fn wait(&mut self) -> Result<(), String> {
        while !self.is_done() {
            self.ev.sync().map_err(|e| format!("coded event sync: cuda {e}"))?;
            self.poll()?;
        }
        Ok(())
    }

    /// The finished set.  Panics unless done.
    pub fn into_set(self) -> CodedSet {
        assert!(self.phase == Phase::Done, "coded pack not finished");
        let mut mats = HashMap::new();
        for (i, r) in self.report.iter().enumerate() {
            if !r.accepted {
                continue;
            }
            let lay = self.layout.items[i];
            let it = self.items[i];
            let cw = unsafe { (self.slab.as_ptr() as *const u8).add(lay.cw_off) } as *const c_void;
            let rawtab = unsafe { (self.slab.as_ptr() as *const u8).add(lay.raw_off) } as *const c_void;
            mats.insert(it.key, CodedMat { cw, rawtab, base: r.base, ks: it.ks, nblk: lay.nblk as i32, n: it.n, k: it.k });
        }
        let bytes = self.layout.bytes;
        let seconds = self.t0.elapsed().as_secs_f64();
        CodedSet { _slab: self.slab, mats, report: self.report, bytes, seconds }
    }
}

// ------------------------------------------------------------ host reference

/// Host reference packer (tests): byte-for-byte what the device packer writes for a matrix whose
/// raw blocks the caller indexes in block order.  Returns (cw, rawtab as u16s, base, [esc, esc_blocks, raw_blocks]).
pub fn reference_pack(w: &[u16], n: usize, k: usize, ks_n: usize) -> (Vec<u8>, Vec<u16>, i32, [u64; 3]) {
    assert_eq!(w.len(), n * k);
    let mut hist = [0u64; 128];
    for &v in w {
        hist[((v >> 8) & 0x7f) as usize] += 1;
    }
    let (mut best, mut base) = (0u64, 0i32);
    for b in 0..=120usize {
        let s: u64 = hist[b..b + 8].iter().sum();
        if s > best {
            best = s;
            base = b as i32;
        }
    }
    let chunks = k / 8;
    let per = chunks.div_ceil(ks_n);
    let nblk = nblk_for(k, ks_n);
    let lane_chunks = chunks_per_lane(k);
    let weights = 32 * lane_chunks * 8;
    let block = block_bytes(k);
    let trailer = block - 16;
    let mut cw = vec![0u8; n * ks_n * nblk * block];
    let mut raw: Vec<u16> = Vec::new();
    let mut stats = [0u64; 3];
    for row in 0..n {
        for ks in 0..ks_n {
            let c0 = ks * per;
            let c1 = chunks.min(c0 + per);
            for b in 0..nblk {
                let blk = &mut cw[((row * ks_n + ks) * nblk + b) * block..][..block];
                let mut ents: Vec<u32> = Vec::new();
                let mut rawb = vec![0u16; weights];
                for lane in 0..32usize {
                    for t in 0..lane_chunks {
                        let c = c0 + lane + 32 * (lane_chunks * b + t);
                        if c >= c1 {
                            continue;
                        }
                        for e in 0..8usize {
                            let v = w[row * k + c * 8 + e];
                            rawb[lane * lane_chunks * 8 + t * 8 + e] = v;
                            let hb = (v >> 8) as i32;
                            let (s, e7) = (hb >> 7, hb & 0x7f);
                            let o = e7 - base;
                            let nib = ((s << 3) | o.clamp(0, 7)) as u8;
                            blk[lane * lane_chunks * 8 + t * 8 + e] = (v & 0xff) as u8;
                            blk[weights + lane * lane_chunks * 4 + t * 4 + (e & 3)] |= nib << (4 * (e >> 2));
                            if !(0..=7).contains(&o) {
                                ents.push((((lane << 5) | (t << 3) | e) as u32) << 8 | hb as u32);
                            }
                        }
                    }
                }
                stats[0] += ents.len() as u64;
                if !ents.is_empty() {
                    stats[1] += 1;
                }
                let tr = &mut blk[trailer..block];
                if ents.len() > MAX_ESC {
                    tr[0..4].copy_from_slice(&u32::MAX.to_le_bytes());
                    tr[4..8].copy_from_slice(&(stats[2] as u32).to_le_bytes());
                    stats[2] += 1;
                    raw.extend_from_slice(&rawb);
                } else {
                    tr[0..4].copy_from_slice(&(ents.len() as u32).to_le_bytes());
                    for (j, e) in ents.iter().enumerate() {
                        tr[4 + 4 * j..8 + 4 * j].copy_from_slice(&e.to_le_bytes());
                    }
                }
            }
        }
    }
    (cw, raw, base, stats)
}

/// Host decode of a reference-packed matrix back to bf16 bits (tests: the codec round-trips exactly).
pub fn reference_unpack(cw: &[u8], raw: &[u16], base: i32, n: usize, k: usize, ks_n: usize) -> Vec<u16> {
    let chunks = k / 8;
    let per = chunks.div_ceil(ks_n);
    let nblk = nblk_for(k, ks_n);
    let lane_chunks = chunks_per_lane(k);
    let weights = 32 * lane_chunks * 8;
    let block = block_bytes(k);
    let trailer = block - 16;
    let mut out = vec![0u16; n * k];
    for row in 0..n {
        for ks in 0..ks_n {
            let c0 = ks * per;
            let c1 = chunks.min(c0 + per);
            for b in 0..nblk {
                let blk = &cw[((row * ks_n + ks) * nblk + b) * block..][..block];
                let tr: Vec<u32> = (0..4).map(|j| u32::from_le_bytes(blk[trailer + 4 * j..trailer + 4 * (j + 1)].try_into().unwrap())).collect();
                for lane in 0..32usize {
                    for t in 0..lane_chunks {
                        let c = c0 + lane + 32 * (lane_chunks * b + t);
                        if c >= c1 {
                            continue;
                        }
                        for e in 0..8usize {
                            let dst = row * k + c * 8 + e;
                            if tr[0] == u32::MAX {
                                out[dst] = raw[tr[1] as usize * weights + lane * lane_chunks * 8 + t * 8 + e];
                                continue;
                            }
                            let lo = blk[lane * lane_chunks * 8 + t * 8 + e] as u16;
                            let nw = blk[weights + lane * lane_chunks * 4 + t * 4 + (e & 3)];
                            let nib = ((nw >> (4 * (e >> 2))) & 15) as i32;
                            let mut hb = (((nib & 7) + base) | ((nib >> 3) << 7)) as u16;
                            for j in 0..tr[0] as usize {
                                let ent = tr[1 + j];
                                let pos = ent >> 8;
                                if (pos >> 5) as usize == lane && ((pos >> 3) & 3) as usize == t && (pos & 7) as usize == e {
                                    hb = (ent & 0xff) as u16;
                                }
                            }
                            out[dst] = (hb << 8) | lo;
                        }
                    }
                }
            }
        }
    }
    out
}

/// `y[m][n] = x[m][k] . W[n][k]^T` straight through the coded kernel, for tests and benches.
/// `Ok(true)`: served; `Ok(false)`: the dispatcher declined (the caller must use the raw copy).
pub fn skinny_gemm_coded(s: &Stream, x: *const c_void, c: &CodedMat, y: *mut c_void, m: usize, n: usize) -> Result<bool, i32> {
    let rc = unsafe {
        ty_skinny_gemm_coded(x, c.cw, c.rawtab, c.base, c.ks, c.nblk, y, m as c_int, n as c_int, c.k as c_int, s.as_ptr())
    };
    match rc {
        0 => Ok(true),
        1 => Ok(false),
        neg => Err(-neg),
    }
}

/// [`skinny_gemm_coded`] with an explicit K-split threshold, returning the observed split
/// (`Ok(None)`: the dispatcher declined; the caller must use the raw copy).
pub fn skinny_gemm_coded_with_opts(
    s: &Stream,
    x: *const c_void,
    c: &CodedMat,
    y: *mut c_void,
    m: usize,
    n: usize,
    opts: SkinnyOpts,
) -> Result<Option<SkinnyKs>, i32> {
    let big_n = opts.big_n_code()?;
    let mut ran: c_int = 0;
    let rc = unsafe {
        ty_skinny_gemm_coded_opts(
            x, c.cw, c.rawtab, c.base, c.ks, c.nblk, y, m as c_int, n as c_int, c.k as c_int,
            big_n, &mut ran, s.as_ptr(),
        )
    };
    match rc {
        0 => Ok(SkinnyKs::from_bits(ran)),
        1 => Ok(None),
        neg => Err(-neg),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The packer's four buffers, in allocation order, sized from the layout the
    /// divisor rule produced.
    #[test]
    fn bufspec_coded_packer_rows() {
        let shapes = [(2048usize, 4096usize, 2i32), (256, 8192, 1)];
        let layout =
            SlabLayout::with_reserve(&shapes, &raw_divisors(&[MAX_RAW_BLOCK_PCT, HC_RAW_BLOCK_PCT]));
        let table = BufTable::from_rows("coded packer", layout.packer_rows());
        table.validate().unwrap();
        let rows = table.rows();
        assert_eq!(rows.len(), 4);
        assert_eq!(rows[0].key(), ("slab", None));
        assert_eq!(rows[0].spec.bytes, layout.bytes);
        assert_eq!(rows[1].key(), ("scratch", None));
        assert_eq!(rows[2].key(), ("down", None));
        assert_eq!(rows[3].key(), ("up", None));
        assert_eq!(rows[2].backing, BufBacking::Pinned);
        assert_eq!(rows[3].backing, BufBacking::Pinned);
        // one list slot per raw block the reserve admits, at least one per item
        let lists: usize = layout.items.iter().map(|it| it.raw_cap.max(1)).sum();
        let scratch = ((128 + STATS_PER_ITEM) * 2 * 8 + lists * 4).max(256);
        assert_eq!(rows[1].spec.bytes, scratch);
        assert_eq!(rows[2].spec.bytes, scratch);
        assert_eq!(rows[3].spec.bytes, (lists * 4).max(256));
        assert_eq!(table.total(BufBacking::Device).unwrap(), layout.bytes + scratch);
        assert_eq!(table.total(BufBacking::Pinned).unwrap(), scratch + (lists * 4).max(256));
        assert_eq!(table.committed().unwrap(), layout.bytes + scratch);
    }

    /// The divisor rule is shared: the 1 % rule, the hyper-connection one, and a
    /// zero share that still reserves one percent.
    #[test]
    fn bufspec_coded_divisors() {
        assert_eq!(raw_divisors(&[MAX_RAW_BLOCK_PCT, HC_RAW_BLOCK_PCT, 0]), vec![100, 25, 100]);
        assert_eq!(raw_divisors(&[]), Vec::<usize>::new());
        // the same divisors the layout walk uses
        let shapes = [(2048usize, 4096usize, 2i32)];
        assert_eq!(
            SlabLayout::with_reserve(&shapes, &raw_divisors(&[MAX_RAW_BLOCK_PCT])).bytes,
            slab_bytes_with(&shapes, &[MAX_RAW_BLOCK_PCT])
        );
    }

    /// The production default K split: KS1 from n = 3072, KS2 from n = 768 (or k < 1024), KS4 otherwise.
    fn default_split() {
        assert_eq!(skinny_ks(3072, 2048), 1);
        assert_eq!(skinny_ks(4096, 2048), 1);
        assert_eq!(skinny_ks(3071, 2048), 2);
        assert_eq!(skinny_ks(2048, 4096), 2);
        assert_eq!(skinny_ks(768, 4096), 2);
        assert_eq!(skinny_ks(767, 4096), 4);
        assert_eq!(skinny_ks(512, 128), 2);
    }

    /// (name, rows, K, KS) of the Inkling matrices (`models/inkling-2-mini`).
    const INKLING: [(&str, usize, usize, i32); 3] = [
        ("qrg_sink_w", 6552, 2304, 1),
        ("wo_ud", 2304, 3072, 2),
        ("lm_head", 200058, 2304, 1),
    ];

    /// The dense BF16 shapes of both Qwen4 checkpoints (115 matrices, all coded today).
    const QWEN4: [(usize, usize, i32); 5] = [(2048, 2048, 2), (2048, 4096, 2), (4096, 2048, 1), (8192, 2048, 1), (248320, 2048, 1)];

    /// The shapes of the tiny test models' candidates (`q_proj`, PLE key/value): K <= 256, so KS = 2 and one block.
    const TINY: [(usize, usize); 6] = [(64, 128), (128, 64), (128, 128), (128, 256), (256, 128), (512, 128)];

    #[test]
    fn plan_ks_uses_small_blocks_for_inkling_shapes() {
        default_split();
        for (name, n, k, ks) in INKLING {
            assert_eq!(skinny_ks(n, k), ks, "{name}: K split");
            assert!(coded_row_bytes(k, ks as usize) < 2 * k, "{name}");
            assert_eq!(plan_ks(n, k, false), Some(ks), "{name}");
            assert_eq!(plan_ks(n, k, true), Some(ks), "{name}: force");
        }
    }

    #[test]
    fn plan_ks_keeps_every_qwen4_shape() {
        default_split();
        for (n, k, ks) in QWEN4 {
            assert!(coded_row_bytes(k, ks as usize) < 2 * k, "{n}x{k}");
            for force in [false, true] {
                assert_eq!(plan_ks(n, k, force), Some(ks), "{n}x{k} force={force}");
            }
        }
    }

    #[test]
    fn plan_ks_accepts_nemochonk_shapes() {
        default_split();
        // (name, n, k, ks): the head, GDP input/wo, the stacked MoE router+down and the latent up.
        for (name, n, k, ks) in [
            ("head", 262144, 3072, 1),
            ("gdp input", 18528, 3072, 1),
            ("gdp wo", 3072, 1536, 1),
            ("moe stacked", 1280, 3072, 2),
            ("moe up", 3072, 768, 1),
        ] {
            assert_eq!(skinny_ks(n, k), ks, "{name}: K split");
            assert_eq!(plan_ks(n, k, false), Some(ks), "{name}");
            assert_eq!(plan_ks(n, k, true), Some(ks), "{name}: force");
            assert!(coded_row_bytes(k, ks as usize) < 2 * k, "{name}: row bytes");
            assert_eq!(block_bytes(k), if matches!(k, 768 | 1536 | 2304 | 3072) { 1168 } else { 1552 });
        }
        // The router alone (N = 512) is KS 4 and stays refused; pairing it with the down
        // projection makes the stacked 1,280-row matrix KS 2.
        assert_eq!(skinny_ks(512, 3072), 4);
        assert_eq!(plan_ks(512, 3072, true), None);
        assert_eq!(nblk_for(1536, 1), 2);
        assert_eq!(nblk_for(768, 1), 1);
        assert_eq!(nblk_for(3072, 2), 2);
        assert_eq!(coded_row_bytes(1536, 1), 2 * 1168);
        assert_eq!(coded_row_bytes(768, 1), 1168);
    }

    #[test]
    fn plan_ks_byte_rule_edges() {
        default_split();
        // KS 1: 2048 columns are 2 blocks (3104 B vs 4096 B); 2056 are 3 blocks (4656 B vs 4112 B); 1032 are 2 blocks (3104 B vs 2064 B)
        assert_eq!(plan_ks(4096, 2048, false), Some(1));
        assert_eq!(plan_ks(4096, 2056, false), None);
        assert_eq!(plan_ks(4096, 1032, false), None);
        // KS 2: 4096 columns use 6208 B vs 8192 B raw. The 1152-column K/V slices
        // require two 768-weight blocks each: 4672 B per row vs 4608 B raw.
        assert_eq!(plan_ks(2048, 4096, false), Some(2));
        assert_eq!(plan_ks(2048, 2304, false), None);
        assert_eq!(plan_ks(1024, 2304, false), None);
        // the comparison is strict: a coded row of exactly the raw bytes loses to the decode work
        assert_eq!(coded_row_bytes(776, 1), 1552);
        assert_eq!(coded_row_bytes(776, 1), 2 * 776);
        assert!(coded_row_bytes(784, 1) < 2 * 784);
        // K = 776 is below the K >= 1024 * KS shape floor: only `force` codes it
        assert_eq!(plan_ks(4096, 776, true), Some(1));
        assert_eq!(plan_ks(4096, 776, false), None);
        // a pure helper
        assert_eq!(coded_row_bytes(2048, 1), 2 * BLK);
        assert_eq!(coded_row_bytes(4096, 2), 4 * BLK);
        assert_eq!(block_bytes(2304), 1168);
        assert_eq!(coded_row_bytes(2304, 1), 3 * 1168);
        assert_eq!(coded_row_bytes(3072, 2), 4 * 1168);
    }

    /// The gate's tiny coded rows (`decodecheck coded`, `forwardcheck tiny, coded`, fast and sanitize) run under
    /// `TENYAK_CHECK=coded-force` and need `[coded] N/M` with N > 0.  No tiny matrix can save bytes (3,104 coded B/row
    /// against at most 512 raw), so they stay coded only because `force` lifts the byte rule too.
    #[test]
    fn plan_ks_tiny_fixture_shapes() {
        default_split();
        for (n, k) in TINY {
            assert!(coded_row_bytes(k, 2) >= 2 * k, "{n}x{k}");
            assert_eq!(plan_ks(n, k, false), None, "{n}x{k}");
            assert_eq!(plan_ks(n, k, true), Some(2), "{n}x{k} must stay coded under force");
        }
    }

    #[test]
    fn row_view_offsets() {
        let (cw, rawtab) = (0x10000 as *const c_void, 0x9000_0000 as *const c_void);
        let m = CodedMat { cw, rawtab, base: 5, ks: 2, nblk: 2, n: 2048, k: 4096 };
        let row = 2 * 2 * BLK;
        let v = m.rows(1024, 1024).expect("the V half");
        assert_eq!(v.cw as usize, cw as usize + 1024 * row);
        assert_eq!(v.cw as usize % 16, 0);
        assert_eq!((v.rawtab, v.base, v.ks, v.nblk, v.n, v.k), (rawtab, 5, 2, 2, 1024, 4096));
        // the whole matrix is the identity
        let all = m.rows(0, 2048).unwrap();
        assert_eq!((all.cw, all.rawtab, all.base, all.ks, all.nblk, all.n, all.k), (cw, rawtab, 5, 2, 2, 2048, 4096));
        assert!(m.rows(1024, 1025).is_none());
        assert!(m.rows(2048, 1).is_none());
        assert!(m.rows(0, 0).is_none());
        assert!(m.rows(usize::MAX, 2).is_none());
        assert!(m.rows(1, usize::MAX).is_none());
        // a view of a view stays inside it
        let vv = v.rows(512, 512).unwrap();
        assert_eq!(vv.cw as usize, cw as usize + (1024 + 512) * row);
        assert!(v.rows(512, 513).is_none());
        // an unpacked or corrupt descriptor offers no view
        assert!(CodedMat { ks: 0, ..m }.rows(0, 1).is_none());
        assert!(CodedMat { nblk: 0, ..m }.rows(0, 1).is_none());
    }

    /// bf16 with exponent window `0x30..0x37` (the packer's best window) and noise below it, `esc` positions
    /// pushed out of the window (an escape each).
    fn row_view_weights(n: usize, k: usize, esc: &[usize]) -> Vec<u16> {
        let mut s = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 33) as u16
        };
        let mut w: Vec<u16> = (0..n * k)
            .map(|_| {
                let r = next();
                ((r & 1) << 15) | ((0x30 + ((r >> 1) & 7)) << 8) | ((r >> 4) & 0xff)
            })
            .collect();
        for &i in esc {
            w[i] = (w[i] & 0x80ff) | (if i % 2 == 0 { 0x10 } else { 0x70 }) << 8;
        }
        w
    }

    /// A view's rows decode exactly from the parent's bytes and the parent's raw table: the raw blocks'
    /// trailers hold absolute indices into it.
    #[test]
    fn row_view_decodes_exactly() {
        let (n, k, ks) = (6usize, 2048usize, 2usize);
        let nblk = nblk_for(k, ks);
        assert_eq!(nblk, 1);
        // one block is (row, slice): 1,024 columns.  Blocks (1, 0) and (4, 1) get 8 escapes (> MAX_ESC: raw blocks 0 and 1);
        // (5, 0) gets 2 (patched by its trailer)
        let mut esc: Vec<usize> = (0..8).map(|j| k + j * 7).collect();
        esc.extend((0..8).map(|j| 4 * k + 1024 + j * 7));
        esc.extend([5 * k + 3, 5 * k + 900]);
        let w = row_view_weights(n, k, &esc);
        let (cw, raw, base, stats) = reference_pack(&w, n, k, ks);
        assert_eq!(base, 0x30);
        assert_eq!(stats[2], 2, "two raw blocks");
        let blk_off = |row: usize, slice: usize| ((row * ks + slice) * nblk) * BLK;
        let e0 = |row: usize, slice: usize| u32::from_le_bytes(cw[blk_off(row, slice) + 1536 + 4..][..4].try_into().unwrap());
        let flag = |row: usize, slice: usize| u32::from_le_bytes(cw[blk_off(row, slice) + 1536..][..4].try_into().unwrap());
        assert_eq!((flag(1, 0), e0(1, 0)), (u32::MAX, 0));
        assert_eq!((flag(4, 1), e0(4, 1)), (u32::MAX, 1), "a raw block past the view's first row: its index is the matrix's, not the view's");
        assert_eq!(flag(5, 0), 2);
        let m = CodedMat { cw: cw.as_ptr() as *const c_void, rawtab: raw.as_ptr() as *const c_void, base, ks: ks as i32, nblk: nblk as i32, n, k };
        for (r0, nv) in [(0, 6), (3, 3), (4, 1), (1, 4), (5, 1), (2, 2)] {
            let v = m.rows(r0, nv).unwrap();
            let row_bytes = ks * nblk * BLK;
            assert_eq!(v.cw as usize, cw[r0 * row_bytes..].as_ptr() as usize);
            let got = reference_unpack(&cw[r0 * row_bytes..], &raw, v.base, v.n, v.k, ks);
            assert_eq!(got, w[r0 * k..(r0 + nv) * k], "rows {r0}..{}", r0 + nv);
        }
    }
}
