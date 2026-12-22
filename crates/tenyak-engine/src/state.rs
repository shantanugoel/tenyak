//! Per-sequence state: the fixed-size DeltaNet recurrence and conv states, the
//! QSA KV cache with its indexer side-tables, the PLE dilated-conv state, and
//! the host-side n-gram context.
//!
//! Everything is preallocated for `slots` sequences and `max_len` tokens, and
//! addressed by slot index, so a sequence is bound to a slot for its lifetime
//! and "starting a new sequence" is just zeroing that slot's state.
//!
//! # Layout
//!
//! Every device buffer is **layer-major**: `[n_layer, slots, ...]`. The kernels
//! take one layer's array as a base pointer and index it by slot, so a layer's
//! slice has to be contiguous across slots:
//!
//! ```text
//! base(layer) + slot * per_slot_bytes
//! ```
//!
//! A slot-major layout (`[slots, n_layer, ...]`) would make each layer's array
//! strided, which is wrong for every buffer except `kv_len` once there is more
//! than one layer or more than one slot.

use std::os::raw::c_void;

use tenyak_cuda::bufspec::{
    check_drift, observe, BufBacking, BufCursor, BufObservation, BufRow, BufTable,
};
use knobs::Ns;
use tenyak_cuda::kernels::KvDtype;
use tenyak_cuda::{memset, DeviceBuf, Stream, VmmRange};
use tenyak_model::{ArchConfig, ModelConfig, TextConfig};

use crate::dense_kv::{checked_next_multiple_of, DenseKvConfig};
use crate::slots::{ResetScope, SlotCx, SlotState};

/// A `[n_layer, slots, ...]` buffer plus the size of one `(layer, slot)` slice.
pub struct Layered {
    buf: Backing,
    /// Bytes of one `(layer, slot)` slice.
    pub per: usize,
    /// Number of layers in this buffer.
    pub(crate) layers: usize,
    /// Number of slots in this buffer.
    slots: usize,
}

/// Where a [`Layered`] buffer's bytes live.
enum Backing {
    /// One `cudaMalloc`, all of it committed (the default).
    Dense(DeviceBuf),
    /// A reserved address range whose `(layer, slot)` slices are backed by
    /// physical memory on demand (the pooled KV cache, `--kv-cache-gb`).
    Paged(Paged),
}

/// The pages of a [`Backing::Paged`] buffer.
struct Paged {
    range: VmmRange,
    /// Per `(layer, slot)` slice: its mappings as `(start, len)` within the
    /// slice, from offset 0 upwards with no gaps, in the order made.
    maps: std::cell::RefCell<Vec<Vec<(usize, usize)>>>,
}

impl Layered {
    /// Build the buffer a row asks for: a device allocation, or a reservation
    /// whose `(layer, slot)` slices are backed on demand.  `per` is the size of
    /// one slice, and the row's bytes are `layers * slots * per` (a reservation
    /// is at least one page).  `what` names the buffer in errors.
    pub fn from_row(row: &BufRow, layers: usize, slots: usize, per: usize, what: &str) -> Result<Self, String> {
        let bytes = layers * slots * per;
        match row.backing {
            BufBacking::Device => {
                if row.spec.bytes != bytes {
                    return Err(format!(
                        "{what}: the row asks for {} bytes, the layout is {bytes}",
                        row.spec.bytes
                    ));
                }
                let b = DeviceBuf::new(bytes).map_err(|e| format!("alloc {what} ({bytes} bytes): {e}"))?;
                b.zero().map_err(|e| format!("zero {what}: {e}"))?;
                Ok(Self { buf: Backing::Dense(b), per, layers, slots })
            }
            BufBacking::Reserve => {
                let g = VmmRange::granularity();
                if g == 0 {
                    return Err(format!("{what}: the CUDA virtual memory API is not available"));
                }
                if !per.is_multiple_of(g) {
                    return Err(format!("{what}: slice of {per} bytes is not a multiple of the {g}-byte page"));
                }
                let want = bytes.max(g);
                if row.spec.bytes != want {
                    return Err(format!(
                        "{what}: the row asks for {} bytes, the layout reserves {want}",
                        row.spec.bytes
                    ));
                }
                let range = VmmRange::reserve(want).map_err(|e| format!("reserve {what} ({want} bytes): cuda {e}"))?;
                let maps = std::cell::RefCell::new(vec![Vec::new(); layers * slots]);
                Ok(Self { buf: Backing::Paged(Paged { range, maps }), per, layers, slots })
            }
            other => Err(format!("{what}: a layered buffer cannot be made of {other:?}")),
        }
    }

    pub fn new(layers: usize, slots: usize, per: usize, what: &'static str) -> Result<Self, String> {
        Self::from_row(&BufRow::device(what, layers * slots * per), layers, slots, per, what)
    }

    /// A buffer with the same layout whose slices take physical memory only
    /// as [`Layered::commit`] maps it.  `per` must be a multiple of the VMM
    /// granularity, so each slice starts on a page.
    pub fn new_paged(layers: usize, slots: usize, per: usize, what: &'static str) -> Result<Self, String> {
        let g = VmmRange::granularity().max(1);
        Self::from_row(&BufRow::reserve(what, (layers * slots * per).max(g)), layers, slots, per, what)
    }

    /// The bytes this buffer was requested with: the whole dense allocation,
    /// or the reserved range ([`Layered::bytes`] is what is backed).
    pub fn requested_bytes(&self) -> usize {
        match &self.buf {
            Backing::Dense(b) => b.bytes(),
            Backing::Paged(p) => p.range.bytes(),
        }
    }

    /// Whether dropping this buffer frees its bytes (a view would not).
    pub fn is_owned(&self) -> bool {
        match &self.buf {
            Backing::Dense(b) => b.is_owned(),
            Backing::Paged(_) => true,
        }
    }

    /// What this buffer's bytes are made of ([`BufBacking::Device`] or
    /// [`BufBacking::Reserve`]).
    pub fn backing(&self) -> BufBacking {
        match &self.buf {
            Backing::Dense(_) => BufBacking::Device,
            Backing::Paged(_) => BufBacking::Reserve,
        }
    }

    /// The buffer's base pointer: the dense allocation, or the reservation.
    pub fn base(&self) -> *mut c_void {
        match &self.buf {
            Backing::Dense(b) => b.as_ptr(),
            Backing::Paged(p) => p.range.as_ptr(),
        }
    }

    /// Pointer to `(layer, slot)`'s slice: `base(layer) + slot * per`.
    pub fn at(&self, layer: usize, slot: usize) -> *mut c_void {
        assert!(layer < self.layers, "layer {layer} out of range {}", self.layers);
        assert!(slot < self.slots, "slot {slot} out of range {}", self.slots);
        unsafe { (self.base() as *mut u8).add((layer * self.slots + slot) * self.per) as *mut c_void }
    }

    /// Device bytes held: the whole buffer, or what is mapped of a paged one.
    pub fn bytes(&self) -> usize {
        match &self.buf {
            Backing::Dense(b) => b.bytes(),
            Backing::Paged(p) => p.range.mapped_bytes(),
        }
    }

    pub fn is_paged(&self) -> bool {
        matches!(self.buf, Backing::Paged(_))
    }

    /// Bytes of `slot`'s slices that are backed, summed over layers (a
    /// dense buffer: all of them).
    pub fn committed(&self, slot: usize) -> usize {
        match &self.buf {
            Backing::Dense(_) => self.layers * self.per,
            Backing::Paged(p) => {
                let maps = p.maps.borrow();
                (0..self.layers).map(|l| top(&maps[l * self.slots + slot])).sum()
            }
        }
    }

    /// The bytes of every layer's slice of `slot` that are backed (the
    /// smallest over layers; they agree unless a mapping failed half-way).
    pub fn committed_per_layer(&self, slot: usize) -> usize {
        match &self.buf {
            Backing::Dense(_) => self.per,
            Backing::Paged(p) => {
                let maps = p.maps.borrow();
                (0..self.layers).map(|l| top(&maps[l * self.slots + slot])).min().unwrap_or(0)
            }
        }
    }

    /// `want` bytes per layer, rounded up to a page and capped at the slice.
    fn page_round(&self, want: usize) -> usize {
        want.next_multiple_of(VmmRange::granularity().max(1)).min(self.per)
    }

    /// New bytes [`Layered::commit`] of `want` per layer would map for `slot`.
    pub fn need(&self, slot: usize, want: usize) -> usize {
        match &self.buf {
            Backing::Dense(_) => 0,
            Backing::Paged(p) => {
                let want = self.page_round(want);
                let maps = p.maps.borrow();
                (0..self.layers).map(|l| want.saturating_sub(top(&maps[l * self.slots + slot]))).sum()
            }
        }
    }

    /// Back the first `want` bytes (rounded up to a page) of every layer's
    /// slice of `slot`; each layer's growth is one new mapping (two for the
    /// first: the first page alone, then the rest).  Returns the
    /// bytes mapped.  A dense buffer has nothing to do.
    ///
    /// Every mapping is a row of this call's table, in the order it is made;
    /// where it goes (the slice and its offset) stays in this buffer's own
    /// bookkeeping.
    pub fn commit(&self, slot: usize, want: usize) -> Result<usize, String> {
        let Backing::Paged(p) = &self.buf else { return Ok(0) };
        let want = self.page_round(want);
        let mut maps = p.maps.borrow_mut();
        let g = VmmRange::granularity().max(1);
        let mut table = BufTable::new("paged commit");
        let mut todo: Vec<(usize, usize, usize)> = Vec::new();
        for l in 0..self.layers {
            let mut have = top(&maps[l * self.slots + slot]);
            if have >= want {
                continue;
            }
            // the first page is a mapping of its own, so that releasing a
            // finished sequence down to it (a free slot keeps it) can unmap
            // the rest: a mapping is only ever released whole
            if have == 0 && want > g {
                table.push(BufRow::map_at("map", todo.len(), g));
                todo.push((l, 0, g));
                have = g;
            }
            table.push(BufRow::map_at("map", todo.len(), want - have));
            todo.push((l, have, want - have));
        }
        if todo.is_empty() {
            return Ok(0);
        }
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let mut added = 0usize;
        for (i, (l, at, len)) in todo.into_iter().enumerate() {
            let bytes = cur.next_map("map", Some(i)).map_err(|e| e.to_string())?;
            let off = (l * self.slots + slot) * self.per;
            p.range.map(off + at, bytes).map_err(|e| format!("map {bytes} bytes: cuda {e}"))?;
            maps[l * self.slots + slot].push((at, len));
            added += len;
        }
        cur.finish().map_err(|e| e.to_string())?;
        Ok(added)
    }

    /// Release `slot`'s mappings that lie wholly at or past `keep` bytes
    /// (rounded up to a page) in every layer; 0 releases all of them.
    /// Returns the bytes released.  Nothing may be using them: the caller
    /// has synchronised the stream.
    pub fn trim(&self, slot: usize, keep: usize) -> Result<usize, String> {
        let Backing::Paged(p) = &self.buf else { return Ok(0) };
        let keep = keep.next_multiple_of(VmmRange::granularity().max(1));
        let mut maps = p.maps.borrow_mut();
        let mut freed = 0usize;
        for l in 0..self.layers {
            let off = (l * self.slots + slot) * self.per;
            let m = &mut maps[l * self.slots + slot];
            while let Some(&(s, n)) = m.last() {
                if s < keep {
                    break;
                }
                p.range.unmap(off + s, n).map_err(|e| format!("unmap {n} bytes: cuda {e}"))?;
                m.pop();
                freed += n;
            }
        }
        Ok(freed)
    }

    /// Verification only (`kvpoolcheck`'s negative control): replace the
    /// physical page under byte `at` of layer `layer`'s slice of `slot` with
    /// a fresh, zeroed one, as a growth step that remapped a live page
    /// would.  The mapping that covers `at` is released and mapped again.
    pub fn remap_for_test(&self, layer: usize, slot: usize, at: usize) -> Result<(), String> {
        let Backing::Paged(p) = &self.buf else { return Err("not a paged buffer".into()) };
        let maps = p.maps.borrow();
        let off = (layer * self.slots + slot) * self.per;
        let &(s, n) = maps[layer * self.slots + slot]
            .iter()
            .find(|&&(s, n)| s <= at && at < s + n)
            .ok_or("no mapping covers that byte")?;
        p.range.unmap(off + s, n).map_err(|e| format!("unmap: cuda {e}"))?;
        let table = BufTable::from_rows("paged remap", [BufRow::map_at("map", 0, n)]);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let bytes = cur.next_map("map", Some(0)).map_err(|e| e.to_string())?;
        p.range.map(off + s, bytes).map_err(|e| format!("map: cuda {e}"))?;
        cur.finish().map_err(|e| e.to_string())?;
        // a fresh page's contents are undefined (it may even be the old
        // physical page); zero it so the control is deterministic
        let at = unsafe { (p.range.as_ptr() as *mut u8).add(off + s) } as *mut c_void;
        memset(at, 0, n).map_err(|e| format!("zero: cuda {e}"))?;
        Ok(())
    }
}

/// End of the last mapping of one slice (they are contiguous from 0).
fn top(m: &[(usize, usize)]) -> usize {
    m.last().map_or(0, |&(s, n)| s + n)
}

/// The per-layer state the QSA kernels read and write.
///
/// The kernels take one layer's whole `[slots, ...]` array and index it by
/// slot, so this bundles the layer-base pointers of one sparse-attention
/// layer.  The MTP head has its own QSA layer and therefore its own set.
#[derive(Clone, Copy)]
pub struct QsaState {
    pub kv_k: *mut c_void,
    pub kv_v: *mut c_void,
    /// The pooled indexer keys, one row per compression group.
    pub idx_k: *mut c_void,
    /// The raw indexer keys of the tokens that do not fill a complete group.
    pub idx_tail: *mut c_void,
    pub idx_tail_pos: *mut i32,
    pub idx_tail_len: *mut i32,
    pub idx_ngroups: *mut i32,
    pub kv_len: *mut i32,
    /// The KV rows' format and the bytes between two slots' rows.
    pub kv_dtype: KvDtype,
    pub kv_slot: usize,
}

/// Shared KV-cache bank, optionally carrying QSA sparse-indexer tables. Used
/// by Qwen4's trunk (`n_full` layers) and 1-layer MTP head, as well as dense
/// KV-only attention banks.
pub struct KvBank {
    /// `[layers, slots, max_len, kv_row]` in `kv_dtype`.
    pub(crate) kv_k: Layered,
    pub(crate) kv_v: Layered,
    /// bf16 `[layers, slots, max_groups, indexer_head_dim]` — pooled indexer keys (`None` for dense KV).
    pub idx_k: Option<Layered>,
    /// bf16 `[layers, slots, ratio, indexer_head_dim]` — incomplete group tail keys (`None` for dense KV).
    idx_tail: Option<Layered>,
    /// i32 `[layers, slots, ratio]` — positions of the tail tokens (`None` for dense KV).
    idx_tail_pos: Option<Layered>,
    /// i32 `[layers, slots]` (`None` for dense KV).
    idx_tail_len: Option<Layered>,
    /// i32 `[layers, slots]` — completed groups so far (`None` for dense KV).
    idx_ngroups: Option<Layered>,
    /// i32 `[layers, slots]` — KV length per layer per slot.
    pub(crate) kv_len: Layered,

    pub layers: usize,
    pub max_len: usize,
    pub max_groups: usize,
    pub kv_row: usize,
    pub group: usize,
    pub ratio: usize,
    pub paged: bool,
    pub kv_dtype: KvDtype,
}

/// The per-slice sizes a QSA bank's rows are made from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QsaBankSlices {
    /// Bytes of one token's row of `kv_k` (and of `kv_v`).
    pub kv_row: usize,
    /// One slice of `kv_k` (and of `kv_v`): `max_len` rows, whole pages when paged.
    pub kv_per: usize,
    pub idx_k_per: usize,
    pub idx_tail_per: usize,
    pub idx_tail_pos_per: usize,
    pub idx_tail_len_per: usize,
    pub idx_ngroups_per: usize,
    pub kv_len_per: usize,
    /// `indexer_compress_ratio`: tokens per pooled indexer key.
    pub ratio: usize,
    /// Bytes of one pooled indexer key (`indexer_head_dim * 2`).
    pub group: usize,
}

/// The per-slice sizes of a QSA bank for a VMM granularity `g` (pure: no
/// driver query, no allocation).
pub fn qsa_slices(
    cfg: &TextConfig,
    max_len: usize,
    max_groups: usize,
    paged: bool,
    kv_dtype: KvDtype,
    g: usize,
) -> Result<QsaBankSlices, String> {
    let ratio = cfg.indexer_compress_ratio;
    let idx_dim = cfg.indexer_head_dim;
    let kv_row = Qwen4StatePool::kv_row_bytes(cfg, kv_dtype)?;
    Ok(QsaBankSlices {
        kv_row,
        kv_per: kv_slice_bytes_g(max_len, kv_row, paged, g),
        idx_k_per: max_groups * idx_dim * 2,
        idx_tail_per: ratio * idx_dim * 2,
        idx_tail_pos_per: ratio * 4,
        idx_tail_len_per: 4,
        idx_ngroups_per: 4,
        kv_len_per: 4,
        ratio,
        group: idx_dim * 2,
    })
}

/// The eight ordered requests a QSA bank allocates: `kv_k`, `kv_v` and `idx_k`
/// (reservations when paged, at least one page), then the fixed per-slot
/// tables and `kv_len`.  Every row is `layers * slots` slices.
pub fn qsa_rows(s: &QsaBankSlices, layers: usize, slots: usize, paged: bool, g: usize) -> [BufRow; 8] {
    let positional = |name: &'static str, per: usize| {
        let bytes = layers * slots * per;
        if paged {
            BufRow::reserve(name, bytes.max(g.max(1)))
        } else {
            BufRow::device(name, bytes)
        }
    };
    let fixed = |name: &'static str, per: usize| BufRow::device(name, layers * slots * per);
    [
        positional("kv_k", s.kv_per),
        positional("kv_v", s.kv_per),
        positional("idx_k", s.idx_k_per),
        fixed("idx_tail", s.idx_tail_per),
        fixed("idx_tail_pos", s.idx_tail_pos_per),
        fixed("idx_tail_len", s.idx_tail_len_per),
        fixed("idx_ngroups", s.idx_ngroups_per),
        fixed("kv_len", s.kv_len_per),
    ]
}

/// The three ordered requests a dense KV-only bank allocates: `kv_k`, `kv_v`
/// (reservations when paged) and `kv_len`.
pub fn dense_rows(kv_per: usize, n_layers: usize, slots: usize, paged: bool, g: usize) -> [BufRow; 3] {
    dense_rows_checked(kv_per, n_layers, slots, paged, g)
        .unwrap_or_else(|e| panic!("dense_rows: {e}"))
}

pub(crate) fn dense_rows_checked(
    kv_per: usize,
    n_layers: usize,
    slots: usize,
    paged: bool,
    g: usize,
) -> Result<[BufRow; 3], String> {
    let pairs = n_layers
        .checked_mul(slots)
        .ok_or_else(|| "dense rows layers * slots overflows usize".to_string())?;
    let kv_bytes = pairs
        .checked_mul(kv_per)
        .ok_or_else(|| "dense rows KV bytes overflow usize".to_string())?;
    let len_bytes = pairs
        .checked_mul(4)
        .ok_or_else(|| "dense rows kv_len bytes overflow usize".to_string())?;
    let positional = |name: &'static str| {
        if paged {
            BufRow::reserve(name, kv_bytes.max(g.max(1)))
        } else {
            BufRow::device(name, kv_bytes)
        }
    };
    Ok([positional("kv_k"), positional("kv_v"), BufRow::device("kv_len", len_bytes)])
}

impl KvBank {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: &TextConfig,
        layers: usize,
        slots: usize,
        max_len: usize,
        max_groups: usize,
        paged: bool,
        kv_dtype: KvDtype,
        prefix: &str,
    ) -> Result<Self, String> {
        Self::new_qsa(cfg, layers, slots, max_len, max_groups, paged, kv_dtype, prefix)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_qsa(
        cfg: &TextConfig,
        layers: usize,
        slots: usize,
        max_len: usize,
        max_groups: usize,
        paged: bool,
        kv_dtype: KvDtype,
        prefix: &str,
    ) -> Result<Self, String> {
        let g = if paged { VmmRange::granularity() } else { 1 };
        let s = qsa_slices(cfg, max_len, max_groups, paged, kv_dtype, g)?;
        let table = BufTable::from_array("qwen4 kv bank", qsa_rows(&s, layers, slots, paged, g));
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let bank = Self::from_cursor(&mut cur, &s, layers, slots, max_len, max_groups, paged, kv_dtype, prefix)?;
        cur.finish().map_err(|e| e.to_string())?;
        Ok(bank)
    }

    /// Allocate the eight rows of [`qsa_rows`] from `cur`, in order.
    #[allow(clippy::too_many_arguments)]
    fn from_cursor(
        cur: &mut BufCursor<'_>,
        s: &QsaBankSlices,
        layers: usize,
        slots: usize,
        max_len: usize,
        max_groups: usize,
        paged: bool,
        kv_dtype: KvDtype,
        prefix: &str,
    ) -> Result<Self, String> {
        let positional = if paged { BufBacking::Reserve } else { BufBacking::Device };
        let lbl = |name: &str| {
            if prefix.is_empty() {
                name.to_string()
            } else {
                format!("{prefix} {name}")
            }
        };
        let mut next = |name: &'static str, backing: BufBacking, per: usize| -> Result<Layered, String> {
            let row = cur.next_root(name, None, backing).map_err(|e| e.to_string())?;
            Layered::from_row(row, layers, slots, per, &lbl(name))
        };
        Ok(Self {
            kv_k: next("kv_k", positional, s.kv_per)?,
            kv_v: next("kv_v", positional, s.kv_per)?,
            idx_k: Some(next("idx_k", positional, s.idx_k_per)?),
            idx_tail: Some(next("idx_tail", BufBacking::Device, s.idx_tail_per)?),
            idx_tail_pos: Some(next("idx_tail_pos", BufBacking::Device, s.idx_tail_pos_per)?),
            idx_tail_len: Some(next("idx_tail_len", BufBacking::Device, s.idx_tail_len_per)?),
            idx_ngroups: Some(next("idx_ngroups", BufBacking::Device, s.idx_ngroups_per)?),
            kv_len: next("kv_len", BufBacking::Device, s.kv_len_per)?,
            layers,
            max_len,
            max_groups,
            kv_row: s.kv_row,
            group: s.group,
            ratio: s.ratio,
            paged,
            kv_dtype,
        })
    }

    /// `max_len` rounded up so one `(layer, slot)` slice of bf16 KV rows
    /// (`nkv * hd * 2` bytes per row) is a whole multiple of the CUDA VMM
    /// mapping granularity.
    pub fn paged_max_len(nkv: usize, hd: usize, max_len: usize) -> usize {
        Self::paged_max_len_g(nkv, hd, max_len, VmmRange::granularity())
    }

    /// [`KvBank::paged_max_len`] for a VMM granularity `g` (pure: no driver
    /// query).
    pub fn paged_max_len_g(nkv: usize, hd: usize, max_len: usize, g: usize) -> usize {
        let g = g.max(1);
        let bf16_row = nkv * hd * 2;
        let unit = g / gcd(g, bf16_row.max(1));
        max_len.next_multiple_of(unit)
    }

    /// Create a dense KV-only bank with no sparse indexer tables.
    pub fn new_dense(
        slots: usize,
        max_len: usize,
        n_layers: usize,
        nkv: usize,
        hd: usize,
        kv_dtype: KvDtype,
        paged: bool,
    ) -> Result<Self, String> {
        let kv_row = kv_row_bytes(nkv, hd, kv_dtype)?;
        let max_len = if paged {
            Self::paged_max_len(nkv, hd, max_len)
        } else {
            max_len
        };
        let g = if paged { VmmRange::granularity() } else { 1 };
        let kv_per = kv_slice_bytes_g(max_len, kv_row, paged, g);
        let positional = if paged { BufBacking::Reserve } else { BufBacking::Device };
        let table = BufTable::from_array("dense kv bank", dense_rows(kv_per, n_layers, slots, paged, g));
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let mut next = |name: &'static str, backing: BufBacking, per: usize| -> Result<Layered, String> {
            let row = cur.next_root(name, None, backing).map_err(|e| e.to_string())?;
            Layered::from_row(row, n_layers, slots, per, name)
        };
        let bank = Self {
            kv_k: next("kv_k", positional, kv_per)?,
            kv_v: next("kv_v", positional, kv_per)?,
            idx_k: None,
            idx_tail: None,
            idx_tail_pos: None,
            idx_tail_len: None,
            idx_ngroups: None,
            kv_len: next("kv_len", BufBacking::Device, 4)?,
            layers: n_layers,
            max_len,
            max_groups: 0,
            kv_row,
            group: 0,
            ratio: 1,
            paged,
            kv_dtype,
        };
        cur.finish().map_err(|e| e.to_string())?;
        Ok(bank)
    }

    /// Allocate the three rows of [`dense_rows`] from `cur`, in order: a
    /// dense KV-only bank with no sparse indexer tables.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn from_dense_cursor(
        cur: &mut BufCursor<'_>,
        kv_per: usize,
        n_layers: usize,
        slots: usize,
        max_len: usize,
        kv_row: usize,
        paged: bool,
        kv_dtype: KvDtype,
    ) -> Result<Self, String> {
        let positional = if paged { BufBacking::Reserve } else { BufBacking::Device };
        let mut next = |name: &'static str, backing: BufBacking, per: usize| -> Result<Layered, String> {
            let row = cur.next_root(name, None, backing).map_err(|e| e.to_string())?;
            Layered::from_row(row, n_layers, slots, per, name)
        };
        Ok(Self {
            kv_k: next("kv_k", positional, kv_per)?,
            kv_v: next("kv_v", positional, kv_per)?,
            idx_k: None,
            idx_tail: None,
            idx_tail_pos: None,
            idx_tail_len: None,
            idx_ngroups: None,
            kv_len: next("kv_len", BufBacking::Device, 4)?,
            layers: n_layers,
            max_len,
            max_groups: 0,
            kv_row,
            group: 0,
            ratio: 1,
            paged,
            kv_dtype,
        })
    }

    pub fn has_idx(&self) -> bool {
        self.idx_k.is_some()
    }

    /// Layer-base pointer to `[slots, max_len, kv_row]` K cache for `layer`.
    pub fn kv_k_layer(&self, layer: usize) -> *mut c_void {
        self.kv_k.at(layer, 0)
    }

    /// Layer-base pointer to `[slots, max_len, kv_row]` V cache for `layer`.
    pub fn kv_v_layer(&self, layer: usize) -> *mut c_void {
        self.kv_v.at(layer, 0)
    }

    /// Layer-base pointer to `[slots]` KV lengths for `layer`.
    pub fn kv_len_layer(&self, layer: usize) -> *mut i32 {
        self.kv_len.at(layer, 0) as *mut i32
    }

    /// Stride in bytes between two slots' rows in `kv_k` / `kv_v`.
    pub fn kv_slot_bytes(&self) -> usize {
        self.kv_k.per
    }

    fn kv_want(&self, end: usize) -> (usize, usize) {
        let rows = (end + KV_PAD).min(self.max_len);
        let idx = if self.idx_k.is_some() {
            (rows.div_ceil(self.ratio) + 1).min(self.max_groups) * self.group
        } else {
            0
        };
        (rows * self.kv_row, idx)
    }

    pub fn kv_need(&self, slot: usize, end: usize) -> usize {
        let (kv, idx) = self.kv_want(end);
        self.kv_k.need(slot, kv)
            + self.kv_v.need(slot, kv)
            + self.idx_k.as_ref().map_or(0, |k| k.need(slot, idx))
    }

    pub fn kv_commit(&self, slot: usize, end: usize) -> Result<usize, String> {
        let (kv, idx) = self.kv_want(end);
        let idx_added = self.idx_k.as_ref().map_or(Ok(0), |k| k.commit(slot, idx))?;
        Ok(self.kv_k.commit(slot, kv)? + self.kv_v.commit(slot, kv)? + idx_added)
    }

    pub fn kv_trim(&self, slot: usize, keep: Option<usize>) -> Result<usize, String> {
        let (kv, idx) = keep.map_or((0, 0), |e| self.kv_want(e));
        let idx_freed = self.idx_k.as_ref().map_or(Ok(0), |k| k.trim(slot, idx))?;
        Ok(self.kv_k.trim(slot, kv)? + self.kv_v.trim(slot, kv)? + idx_freed)
    }

    pub fn kv_committed(&self, slot: usize) -> usize {
        self.kv_k.committed(slot)
            + self.kv_v.committed(slot)
            + self.idx_k.as_ref().map_or(0, |k| k.committed(slot))
    }

    pub fn kv_rows(&self, slot: usize) -> usize {
        if !self.paged {
            return self.max_len;
        }
        let kv = self.kv_k.committed_per_layer(slot).min(self.kv_v.committed_per_layer(slot))
            / self.kv_row.max(1);
        if let Some(idx_k) = &self.idx_k {
            let groups = idx_k.committed_per_layer(slot) / self.group.max(1);
            kv.min(groups.saturating_sub(1) * self.ratio)
        } else {
            kv
        }
    }

    pub fn kv_fresh(&self, end: usize) -> usize {
        if !self.paged {
            return 0;
        }
        let (kv, idx) = self.kv_want(end);
        let g = VmmRange::granularity().max(1);
        let r = |b: usize, per: usize| b.next_multiple_of(g).min(per);
        let idx_bytes = self.idx_k.as_ref().map_or(0, |k| r(idx, k.per));
        self.layers * (2 * r(kv, self.kv_k.per) + idx_bytes)
    }

    pub fn kv_remap_for_test(&self, qi: usize, slot: usize, row: usize) -> Result<(), String> {
        self.kv_k.remap_for_test(qi, slot, row * self.kv_row)
    }

    /// Layer-base pointers (slot 0) that batched QSA kernels index by slot.
    pub fn qsa_state(&self, qi: usize) -> QsaState {
        self.qsa_state_slot(qi, 0)
    }

    /// QSA pointers for a specific `(layer, slot)`.
    pub fn qsa_state_slot(&self, qi: usize, slot: usize) -> QsaState {
        QsaState {
            kv_k: self.kv_k.at(qi, slot),
            kv_v: self.kv_v.at(qi, slot),
            idx_k: self.idx_k.as_ref().expect("idx_k absent on dense KvBank").at(qi, slot),
            idx_tail: self.idx_tail.as_ref().expect("idx_tail absent on dense KvBank").at(qi, slot),
            idx_tail_pos: self
                .idx_tail_pos
                .as_ref()
                .expect("idx_tail_pos absent on dense KvBank")
                .at(qi, slot) as *mut i32,
            idx_tail_len: self
                .idx_tail_len
                .as_ref()
                .expect("idx_tail_len absent on dense KvBank")
                .at(qi, slot) as *mut i32,
            idx_ngroups: self
                .idx_ngroups
                .as_ref()
                .expect("idx_ngroups absent on dense KvBank")
                .at(qi, slot) as *mut i32,
            kv_len: self.kv_len.at(qi, slot) as *mut i32,
            kv_dtype: self.kv_dtype,
            kv_slot: self.kv_k.per,
        }
    }

    pub fn device_bytes(&self) -> usize {
        self.kv_k.bytes()
            + self.kv_v.bytes()
            + self.idx_k.as_ref().map_or(0, Layered::bytes)
            + self.idx_tail.as_ref().map_or(0, Layered::bytes)
            + self.idx_tail_pos.as_ref().map_or(0, Layered::bytes)
            + self.idx_tail_len.as_ref().map_or(0, Layered::bytes)
            + self.idx_ngroups.as_ref().map_or(0, Layered::bytes)
            + self.kv_len.bytes()
    }

    /// Fixed (non-positional) per-slot bytes across all layers of this bank.
    pub fn fixed_per_slot_bytes(&self) -> usize {
        [&self.idx_tail, &self.idx_tail_pos, &self.idx_tail_len, &self.idx_ngroups]
            .into_iter()
            .flatten()
            .map(|l| l.layers * l.per)
            .sum()
    }

    /// Positional bytes per token across all layers of this bank.
    pub fn per_token_bytes(&self) -> usize {
        self.layers
            * (2 * self.kv_row + self.idx_k.as_ref().map_or(0, |k| k.per / self.max_len.max(1)))
    }

    pub fn reset_slot(&self, slot: usize) -> Result<(), String> {
        let idx_k = self.idx_k.as_ref();
        let idx_tail = self.idx_tail.as_ref();
        let idx_tail_pos = self.idx_tail_pos.as_ref();
        let idx_tail_len = self.idx_tail_len.as_ref();
        let idx_ngroups = self.idx_ngroups.as_ref();
        for (l, positional, zero_only) in [
            (Some(&self.kv_k), true, false),
            (Some(&self.kv_v), true, false),
            (idx_k, true, false),
            (idx_tail, false, false),
            (idx_tail_pos, false, false),
            (idx_tail_len, false, false),
            (idx_ngroups, false, false),
            (Some(&self.kv_len), false, true),
        ] {
            let Some(l) = l else { continue };
            if l.per == 0 || l.layers == 0 {
                continue;
            }
            let value = if !zero_only && reset_poison(positional) { 0xFF } else { 0 };
            let n = l.committed_per_layer(slot);
            for layer in 0..l.layers {
                memset(l.at(layer, slot), value, n)
                    .map_err(|e| format!("reset qsa slot {slot}: {e}"))?;
            }
        }
        Ok(())
    }

    pub fn reset_slot_state(&self, slot: usize) -> Result<(), String> {
        for l in [
            self.idx_tail.as_ref(),
            self.idx_tail_pos.as_ref(),
            self.idx_tail_len.as_ref(),
            self.idx_ngroups.as_ref(),
            Some(&self.kv_len),
        ]
        .into_iter()
        .flatten()
        {
            if l.per == 0 || l.layers == 0 {
                continue;
            }
            for layer in 0..l.layers {
                memset(l.at(layer, slot), 0, l.per)
                    .map_err(|e| format!("reset qsa slot {slot}: {e}"))?;
            }
        }
        Ok(())
    }

    pub(crate) fn append_running_pieces(&self, slot: usize, out: &mut Vec<(*mut c_void, usize)>) {
        for l in 0..self.layers {
            if let (Some(tail), Some(pos), Some(tlen), Some(ng)) =
                (&self.idx_tail, &self.idx_tail_pos, &self.idx_tail_len, &self.idx_ngroups)
            {
                out.push((tail.at(l, slot), tail.per));
                out.push((pos.at(l, slot), pos.per));
                out.push((tlen.at(l, slot), tlen.per));
                out.push((ng.at(l, slot), ng.per));
            }
            out.push((self.kv_len.at(l, slot), self.kv_len.per));
        }
    }

    pub(crate) fn positional(&self, slot: usize, r: usize, kv: bool, idx: bool) -> Vec<(*mut c_void, usize)> {
        let mut v = Vec::new();
        for l in 0..self.kv_k.layers {
            if kv {
                v.push((self.kv_k.at(l, slot), r * self.kv_row));
                v.push((self.kv_v.at(l, slot), r * self.kv_row));
            }
            if idx {
                if let Some(idx_k) = &self.idx_k {
                    v.push((idx_k.at(l, slot), (r / self.ratio) * self.group));
                }
            }
        }
        v
    }

    pub(crate) fn pooled_keys(&self, slot: usize, r: usize) -> Vec<(*mut c_void, usize)> {
        let Some(idx_k) = &self.idx_k else {
            return Vec::new();
        };
        (0..idx_k.layers)
            .map(|l| (idx_k.at(l, slot), (r / self.ratio) * self.group))
            .collect()
    }
}

/// A positional KV bank the shared prefix code addresses through a trait
/// object: Qwen4's [`KvBank`] and NemoChonk's sparse bank.
pub(crate) trait PositionalBank: crate::kvpool::KvPages {
    /// The positional ranges `[0, r)` of `slot`: KV rows when `kv`, indexer
    /// rows when `idx`.
    fn positional(&self, slot: usize, r: usize, kv: bool, idx: bool) -> Vec<(*mut c_void, usize)>;
    /// The facts [`crate::prefixstore::AuxBank::layout`] hashes: the number
    /// of positional ranges and bytes of KV rows per token over all layers.
    fn layout_facts(&self, keys: bool) -> (usize, usize);
    fn is_paged(&self) -> bool;
}

impl PositionalBank for KvBank {
    fn positional(&self, slot: usize, r: usize, kv: bool, idx: bool) -> Vec<(*mut c_void, usize)> {
        KvBank::positional(self, slot, r, kv, idx)
    }

    fn layout_facts(&self, keys: bool) -> (usize, usize) {
        let per_layer = 2 + (keys && self.idx_k.is_some()) as usize;
        (
            self.kv_k.layers * per_layer,
            self.kv_k.layers * 2 * self.kv_row,
        )
    }

    fn is_paged(&self) -> bool {
        self.paged
    }
}

/// Bytes of one token's row of the K (or V) cache in `kv_dtype`.
pub fn kv_row_bytes(num_key_value_heads: usize, head_dim: usize, kv_dtype: KvDtype) -> Result<usize, String> {
    kv_dtype.row_bytes(num_key_value_heads, head_dim).ok_or_else(|| {
        format!(
            "KV cache dtype {} does not support {} kv heads of head_dim {}",
            kv_dtype.name(),
            num_key_value_heads,
            head_dim
        )
    })
}

/// What a [`Qwen4StatePool`] allocates, as arithmetic: no GPU, no allocation.
///
/// [`Qwen4StatePool::new`] and [`Qwen4StatePool::new_paged`] build the pool from this
/// and return an error if what they allocated differs from it, so the plan and
/// the allocation cannot drift.  `memplan` and `Qwen4Runner::check_memory`
/// use it to say what a configuration needs before anything is allocated
/// (issue #86; Inkling-2 has `Inkling2StatePlan`).
///
/// One field per `(layer, slot)` slice, with the layout the buffers have (see
/// [`Qwen4StatePool`]); the accessors below are the pool's accessors computed
/// without the pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4StatePlan {
    pub slots: usize,
    /// `max_len`, after a paged pool's rounding ([`Qwen4StatePool::paged_layout`]).
    pub max_len: usize,
    pub max_groups: usize,
    pub paged: bool,
    pub kv_dtype: KvDtype,
    /// Bytes of one token's row of `kv_k` (and of `kv_v`).
    pub kv_row: usize,
    pub n_linear: usize,
    pub n_full: usize,
    pub n_ple: usize,
    /// `indexer_compress_ratio`: tokens per pooled indexer key.
    pub ratio: usize,
    /// Bytes of one pooled indexer key (`indexer_head_dim * 2`).
    pub group: usize,
    /// The VMM granularity the layout was made for (read by [`Qwen4StatePlan::kv_fresh`] only).
    pub granularity: usize,
    pub gdn_state_per: usize,
    pub gdn_conv_per: usize,
    pub ple_conv_per: usize,
    /// One slice of `kv_k` (and of `kv_v`): `max_len` rows, whole pages when paged.
    pub kv_per: usize,
    pub idx_k_per: usize,
    pub idx_tail_per: usize,
    pub idx_tail_pos_per: usize,
    pub idx_tail_len_per: usize,
    pub idx_ngroups_per: usize,
    pub kv_len_per: usize,
}

impl Qwen4StatePlan {
    /// The plan for a VMM granularity `g` (pure; only a paged plan reads it).
    /// A paged plan with `g == 0` is refused, as [`Layered::new_paged`] does.
    pub fn with_granularity(
        cfg: &TextConfig,
        slots: usize,
        max_len: usize,
        paged: bool,
        kv_dtype: KvDtype,
        g: usize,
    ) -> Result<Self, String> {
        let ratio = cfg.indexer_compress_ratio;
        let (max_len, max_groups) = if paged {
            if g == 0 {
                return Err("kv_k: the CUDA virtual memory API is not available".into());
            }
            Qwen4StatePool::paged_layout_g(cfg, max_len, g)
        } else {
            (max_len, max_len.div_ceil(ratio) + 1)
        };
        let s = qsa_slices(cfg, max_len, max_groups, paged, kv_dtype, g)?;
        let n_linear = (0..cfg.num_hidden_layers).filter(|&l| !cfg.is_full_attention(l)).count();
        let hv = cfg.linear_num_value_heads;
        let dk = cfg.linear_key_head_dim;
        let dv = cfg.linear_value_head_dim;
        let conv_dim = dk * cfg.linear_num_key_heads * 2 + dv * hv;
        let hdim = cfg.hc_count * cfg.hidden_size;
        let ple_state = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;
        Ok(Self {
            slots,
            max_len,
            max_groups,
            paged,
            kv_dtype,
            kv_row: s.kv_row,
            n_linear,
            n_full: cfg.num_hidden_layers - n_linear,
            n_ple: cfg.ple_layer_ids.len(),
            ratio: s.ratio,
            group: s.group,
            granularity: g,
            gdn_state_per: hv * dk * dv * 4,
            gdn_conv_per: conv_dim * (cfg.linear_conv_kernel_dim - 1) * 2,
            ple_conv_per: hdim * ple_state * 2,
            kv_per: s.kv_per,
            idx_k_per: s.idx_k_per,
            idx_tail_per: s.idx_tail_per,
            idx_tail_pos_per: s.idx_tail_pos_per,
            idx_tail_len_per: s.idx_tail_len_per,
            idx_ngroups_per: s.idx_ngroups_per,
            kv_len_per: s.kv_len_per,
        })
    }

    /// The per-slice sizes of the QSA bank's rows ([`qsa_slices`]).
    pub fn qsa_slices(&self) -> QsaBankSlices {
        QsaBankSlices {
            kv_row: self.kv_row,
            kv_per: self.kv_per,
            idx_k_per: self.idx_k_per,
            idx_tail_per: self.idx_tail_per,
            idx_tail_pos_per: self.idx_tail_pos_per,
            idx_tail_len_per: self.idx_tail_len_per,
            idx_ngroups_per: self.idx_ngroups_per,
            kv_len_per: self.kv_len_per,
            ratio: self.ratio,
            group: self.group,
        }
    }

    /// The ordered requests [`Qwen4StatePool::build_from`] allocates from: the QSA
    /// bank's eight rows ([`qsa_rows`]), then the DeltaNet state and conv and
    /// the PLE conv.  Pure arithmetic: no GPU, no allocation.
    pub fn specs(&self) -> [BufRow; 11] {
        let s = self.qsa_slices();
        let bank = qsa_rows(&s, self.n_full, self.slots, self.paged, self.granularity.max(1));
        let fixed = |name: &'static str, layers: usize, per: usize| BufRow::device(name, layers * self.slots * per);
        [
            bank[0],
            bank[1],
            bank[2],
            bank[3],
            bank[4],
            bank[5],
            bank[6],
            bank[7],
            fixed("gdn_state", self.n_linear, self.gdn_state_per),
            fixed("gdn_conv", self.n_linear, self.gdn_conv_per),
            fixed("ple_conv", self.n_ple, self.ple_conv_per),
        ]
    }

    /// The plan the engine allocates: a paged one reads the driver's granularity.
    pub fn new(cfg: &TextConfig, slots: usize, max_len: usize, paged: bool, kv_dtype: KvDtype) -> Result<Self, String> {
        Self::with_granularity(cfg, slots, max_len, paged, kv_dtype, if paged { VmmRange::granularity() } else { 1 })
    }

    /// Device bytes the pool holds at construction ([`Qwen4StatePool::device_bytes`]):
    /// a paged pool's KV rows and pooled keys are reserved address space, backed
    /// only as they are committed.
    pub fn device_bytes(&self) -> usize {
        let (s, f, l) = (self.slots, self.n_full, self.n_linear);
        let mut b = l * s * (self.gdn_state_per + self.gdn_conv_per)
            + self.n_ple * s * self.ple_conv_per
            + f * s * (self.idx_tail_per + self.idx_tail_pos_per + self.idx_tail_len_per + self.idx_ngroups_per + self.kv_len_per);
        if !self.paged {
            b += f * s * (2 * self.kv_per + self.idx_k_per);
        }
        b
    }

    /// Bytes one sequence costs, as [`Qwen4StatePool::per_slot_bytes`]: the fixed
    /// part and the per-token part (the pooled keys' share is an integer floor).
    pub fn per_slot_bytes(&self) -> (usize, usize) {
        let fixed = self.n_linear * (self.gdn_state_per + self.gdn_conv_per)
            + self.n_ple * self.ple_conv_per
            + self.n_full * (self.idx_tail_per + self.idx_tail_pos_per + self.idx_tail_len_per + self.idx_ngroups_per);
        (fixed, self.n_full * (2 * self.kv_row + self.idx_k_per / self.max_len.max(1)))
    }

    /// Bytes of one slot's snapshot ([`Qwen4StatePool::snapshot_bytes`]).
    pub fn snapshot_bytes(&self) -> usize {
        (self.n_linear * (self.gdn_state_per + self.gdn_conv_per)
            + self.n_ple * self.ple_conv_per
            + self.n_full
                * (self.idx_tail_per + self.idx_tail_pos_per + self.idx_tail_len_per + self.idx_ngroups_per + self.kv_len_per))
            .max(4)
    }

    /// Bytes a slot with nothing backed maps to write rows below `end`
    /// ([`Qwen4StatePool::kv_fresh`]; 0 when not paged).
    pub fn kv_fresh(&self, end: usize) -> usize {
        if !self.paged {
            return 0;
        }
        let rows = (end + KV_PAD).min(self.max_len);
        let kv = rows * self.kv_row;
        let idx = (rows.div_ceil(self.ratio) + 1).min(self.max_groups) * self.group;
        let g = self.granularity.max(1);
        let r = |b: usize, per: usize| b.next_multiple_of(g).min(per);
        self.n_full * (2 * r(kv, self.kv_per) + r(idx, self.idx_k_per))
    }
}

pub struct Qwen4StatePool {
    pub slots: usize,
    pub max_len: usize,

    /// fp32 `[n_linear, slots, Hv, Dk, Dv]` — the DeltaNet recurrence.
    gdn_state: Layered,
    /// bf16 `[n_linear, slots, conv_dim, K-1]` — DeltaNet conv history.
    gdn_conv: Layered,

    /// Trunk QSA KV-cache and sparse-indexer bank (`n_full` layers).
    pub qsa: KvBank,

    /// bf16 `[n_ple, slots, hc_count*hidden, (k-1)*dilation]` — PLE conv state.
    ple_conv: Layered,

    /// Host-side, per slot: the last `ngram_size - 1` token ids.
    pub ngram_ctx: Vec<Vec<u64>>,
    /// Host-side, per slot: tokens written so far.
    pub seq_len: Vec<usize>,

    pub n_linear: usize,
    pub n_full: usize,
    pub n_ple: usize,
    pub max_groups: usize,
    /// `indexer_compress_ratio`: tokens per pooled indexer key.
    pub ratio: usize,
    /// The KV rows and pooled indexer keys are paged (`--kv-cache-gb`):
    /// backed on demand, see [`Qwen4StatePool::new_paged`].
    pub paged: bool,
    /// The KV rows' format (`--kv-cache-dtype`); the pooled indexer keys
    /// are bf16 whatever it is.
    pub kv_dtype: KvDtype,
    /// Bytes of one token's row of `kv_k` (and of `kv_v`).
    pub kv_row: usize,
}

/// Rows a paged slot is committed past the end of the rows it is about to
/// write: the speculative steps' draft and verify rows (at most
/// `SPEC_MAX_K + 1`) and the MTP head's draft rows fall inside it, so one
/// growth check per step covers everything the step writes.
pub const KV_PAD: usize = 128;


impl Qwen4StatePool {
    pub fn new(cfg: &TextConfig, slots: usize, max_len: usize, kv_dtype: KvDtype) -> Result<Self, String> {
        Self::build_from(cfg, &Qwen4StatePlan::new(cfg, slots, max_len, false, kv_dtype)?)
    }

    /// What [`Qwen4StatePool::new`] (or, `paged`, [`Qwen4StatePool::new_paged`]) would
    /// allocate, without allocating or touching the GPU (a paged plan asks
    /// the driver for its granularity: [`Qwen4StatePlan::with_granularity`] takes it).
    pub fn plan(cfg: &TextConfig, slots: usize, max_len: usize, paged: bool, kv_dtype: KvDtype) -> Result<Qwen4StatePlan, String> {
        Qwen4StatePlan::new(cfg, slots, max_len, paged, kv_dtype)
    }

    /// [`Qwen4StatePool::plan`]'s [`Qwen4StatePlan::device_bytes`].
    pub fn plan_bytes(cfg: &TextConfig, slots: usize, max_len: usize, paged: bool, kv_dtype: KvDtype) -> Result<usize, String> {
        Ok(Self::plan(cfg, slots, max_len, paged, kv_dtype)?.device_bytes())
    }

    /// Bytes of one token's row of the K (or V) cache in `kv_dtype`.
    pub fn kv_row_bytes(cfg: &TextConfig, kv_dtype: KvDtype) -> Result<usize, String> {
        kv_row_bytes(cfg.num_key_value_heads, cfg.head_dim(), kv_dtype)
    }

    /// Bytes of one token's row of the K (or V) cache in `kv_dtype` for any model arch.
    pub fn kv_row_bytes_for_model(cfg: &ModelConfig, kv_dtype: KvDtype) -> Result<usize, String> {
        match &cfg.arch {
            ArchConfig::NemoChonk(_) => {
                let caps = cfg.caps();
                if !caps.supports_kv(kv_dtype) {
                    return Err(caps.kv_refusal(kv_dtype));
                }
                let bytes = tenyak_model::nemochonk::NemoConfig::kv_row_bytes(kv_dtype);
                // FP8 stores both K and V in one row; BF16 has two banks.
                Ok(if kv_dtype == KvDtype::Bf16 { bytes / 2 } else { bytes })
            }
            ArchConfig::Qwen4Moe(tc) => Self::kv_row_bytes(tc, kv_dtype),
            ArchConfig::Inkling2Loop(tc) => {
                kv_row_bytes(tc.num_key_value_heads, tc.head_dim, kv_dtype)
            }
        }
    }

    /// The layout of a paged pool for `max_len`: `max_len` and `max_groups`
    /// rounded up so that one slot's KV rows and its pooled keys are whole
    /// pages (2 MiB on GB10: 2048 rows, 8192 groups), which is what lets each
    /// slice be mapped on its own.  The kernels take both as the per-slot
    /// stride, so nothing else changes.  (A quantised KV cache keeps this
    /// `max_len` and rounds each slot's slice of rows up to a page instead:
    /// its rows are not a power of two, and its kernels take the stride in
    /// bytes.)
    pub fn paged_layout(cfg: &TextConfig, max_len: usize) -> (usize, usize) {
        Self::paged_layout_g(cfg, max_len, VmmRange::granularity())
    }

    /// [`Qwen4StatePool::paged_layout`] for a VMM granularity `g` (pure: no driver
    /// query).
    pub fn paged_layout_g(cfg: &TextConfig, max_len: usize, g: usize) -> (usize, usize) {
        let g = g.max(1);
        let group = cfg.indexer_head_dim * 2;
        let unit = g / gcd(g, group.max(1));
        let len = KvBank::paged_max_len_g(cfg.num_key_value_heads, cfg.head_dim(), max_len, g);
        let groups = (len.div_ceil(cfg.indexer_compress_ratio) + 1).next_multiple_of(unit);
        (len, groups)
    }

    /// A pool whose KV rows and pooled indexer keys (the per-token part) are
    /// reserved address space, backed page by page as [`Qwen4StatePool::kv_commit`]
    /// asks, at [`Qwen4StatePool::paged_layout`]'s `max_len`.  Everything else is
    /// allocated for every slot as in [`Qwen4StatePool::new`].
    pub fn new_paged(cfg: &TextConfig, slots: usize, max_len: usize, kv_dtype: KvDtype) -> Result<Self, String> {
        Self::build_from(cfg, &Qwen4StatePlan::new(cfg, slots, max_len, true, kv_dtype)?)
    }

    /// Allocate the pool `plan` describes, and check that what was allocated
    /// is what it says (the allocation order is the QSA bank, then the
    /// DeltaNet state and conv, then the PLE conv).  Every buffer is
    /// allocated from [`Qwen4StatePlan::specs`], in the table's order.
    pub(crate) fn build_from(cfg: &TextConfig, plan: &Qwen4StatePlan) -> Result<Self, String> {
        let slots = plan.slots;
        let table = BufTable::from_array("qwen4 state", plan.specs());
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let qsa = KvBank::from_cursor(
            &mut cur,
            &plan.qsa_slices(),
            plan.n_full,
            slots,
            plan.max_len,
            plan.max_groups,
            plan.paged,
            plan.kv_dtype,
            "",
        )?;
        let ngram_ctx = (0..slots).map(|_| vec![0u64; cfg.ngram_size - 1]).collect();
        let mut next = |name: &'static str, layers: usize, per: usize| -> Result<Layered, String> {
            let row = cur.next_root(name, None, BufBacking::Device).map_err(|e| e.to_string())?;
            Layered::from_row(row, layers, slots, per, name)
        };
        let pool = Self {
            slots,
            max_len: plan.max_len,
            gdn_state: next("gdn_state", plan.n_linear, plan.gdn_state_per)?,
            gdn_conv: next("gdn_conv", plan.n_linear, plan.gdn_conv_per)?,
            qsa,
            ple_conv: next("ple_conv", plan.n_ple, plan.ple_conv_per)?,
            ngram_ctx,
            seq_len: vec![0; slots],
            n_linear: plan.n_linear,
            n_full: plan.n_full,
            n_ple: plan.n_ple,
            max_groups: plan.max_groups,
            ratio: plan.ratio,
            paged: plan.paged,
            kv_dtype: plan.kv_dtype,
            kv_row: plan.kv_row,
        };
        cur.finish().map_err(|e| e.to_string())?;
        // The table is what `memplan` and the startup check count: what was
        // allocated must be exactly what it asked for, key for key.
        // the observations come from the live buffers alone: a buffer the
        // table does not know about is drift, not a truncated zip
        check_drift("qwen4 state", table.rows(), &pool.observations()).map_err(|e| e.to_string())?;
        pool.check_plan(plan)?;
        Ok(pool)
    }

    /// The live buffers as `check_drift` observations, in the order
    /// [`Qwen4StatePlan::specs`] asks for them: the ownership comes from each
    /// buffer, never from the table.
    pub fn observations(&self) -> Vec<BufObservation> {
        let q = &self.qsa;
        let mut v = Vec::with_capacity(11);
        for (name, l) in [
            ("kv_k", Some(&q.kv_k)),
            ("kv_v", Some(&q.kv_v)),
            ("idx_k", q.idx_k.as_ref()),
            ("idx_tail", q.idx_tail.as_ref()),
            ("idx_tail_pos", q.idx_tail_pos.as_ref()),
            ("idx_tail_len", q.idx_tail_len.as_ref()),
            ("idx_ngroups", q.idx_ngroups.as_ref()),
            ("kv_len", Some(&q.kv_len)),
        ] {
            if let Some(l) = l {
                v.push(observe(name, None, l.backing(), l.requested_bytes(), l.base(), l.is_owned(), None));
            }
        }
        for (name, l) in [("gdn_state", &self.gdn_state), ("gdn_conv", &self.gdn_conv), ("ple_conv", &self.ple_conv)] {
            v.push(observe(name, None, l.backing(), l.requested_bytes(), l.base(), l.is_owned(), None));
        }
        v
    }

    /// The live buffers in the order [`Qwen4StatePlan::specs`] asks for them: the
    /// name, what backs them, the bytes they were requested with (the whole
    /// dense allocation, or the reserved range) and their base pointer.
    pub fn buffers(&self) -> Vec<(&'static str, BufBacking, usize, *mut c_void)> {
        let q = &self.qsa;
        let mut v = Vec::with_capacity(11);
        for (name, l) in [
            ("kv_k", Some(&q.kv_k)),
            ("kv_v", Some(&q.kv_v)),
            ("idx_k", q.idx_k.as_ref()),
            ("idx_tail", q.idx_tail.as_ref()),
            ("idx_tail_pos", q.idx_tail_pos.as_ref()),
            ("idx_tail_len", q.idx_tail_len.as_ref()),
            ("idx_ngroups", q.idx_ngroups.as_ref()),
            ("kv_len", Some(&q.kv_len)),
        ] {
            if let Some(l) = l {
                v.push((name, l.backing(), l.requested_bytes(), l.base()));
            }
        }
        for (name, l) in [("gdn_state", &self.gdn_state), ("gdn_conv", &self.gdn_conv), ("ple_conv", &self.ple_conv)] {
            v.push((name, l.backing(), l.requested_bytes(), l.base()));
        }
        v
    }

    /// `Err` when this pool is not what `plan` says: every quantity the plan
    /// answers is read back from the allocation (a drifted `memplan` would be
    /// a wrong refusal, or none).
    fn check_plan(&self, plan: &Qwen4StatePlan) -> Result<(), String> {
        let idx_per = self.qsa.idx_k.as_ref().map(|k| k.per);
        // `snapshot_bytes(0)` reads slot 0's pointers, which a pool of no slots has none of
        let snap = (self.slots > 0).then(|| self.snapshot_bytes(0));
        let ok = self.device_bytes() == plan.device_bytes()
            && self.per_slot_bytes() == plan.per_slot_bytes()
            && snap.is_none_or(|b| b == plan.snapshot_bytes())
            && (self.max_len, self.max_groups) == (plan.max_len, plan.max_groups)
            && self.qsa.kv_slot_bytes() == plan.kv_per
            && idx_per == Some(plan.idx_k_per)
            && [0, plan.max_len].iter().all(|&e| self.kv_fresh(e) == plan.kv_fresh(e));
        if ok {
            return Ok(());
        }
        Err(format!(
            "qwen4 state plan drifted from the pool (plan / pool): device {} / {}, per slot {:?} / {:?},              snapshot {} / {:?}, max_len {} / {}, max_groups {} / {}, kv slice {} / {}, indexer slice {} / {:?}",
            plan.device_bytes(),
            self.device_bytes(),
            plan.per_slot_bytes(),
            self.per_slot_bytes(),
            plan.snapshot_bytes(),
            snap,
            plan.max_len,
            self.max_len,
            plan.max_groups,
            self.max_groups,
            plan.kv_per,
            self.qsa.kv_slot_bytes(),
            plan.idx_k_per,
            idx_per
        ))
    }

    // ---- the paged KV cache ---------------------------------------------

    /// Bytes [`Qwen4StatePool::kv_commit`] of `end` would map for `slot` (0 when
    /// not paged).
    pub fn kv_need(&self, slot: usize, end: usize) -> usize {
        self.qsa.kv_need(slot, end)
    }

    /// Back `slot`'s KV rows and pooled keys for rows below `end` (plus the
    /// slack), in every layer.  Returns the bytes mapped.
    pub fn kv_commit(&self, slot: usize, end: usize) -> Result<usize, String> {
        self.qsa.kv_commit(slot, end)
    }

    /// Release `slot`'s pages past those rows below `keep` need (`None`:
    /// all of them).  The stream must be idle.  Returns the bytes released.
    pub fn kv_trim(&self, slot: usize, keep: Option<usize>) -> Result<usize, String> {
        self.qsa.kv_trim(slot, keep)
    }

    /// Bytes of `slot`'s KV rows and pooled keys that are backed.
    pub fn kv_committed(&self, slot: usize) -> usize {
        self.qsa.kv_committed(slot)
    }

    /// Rows of `slot` that may be written and read (everything when not
    /// paged).
    pub fn kv_rows(&self, slot: usize) -> usize {
        self.qsa.kv_rows(slot)
    }

    /// Bytes [`Qwen4StatePool::kv_commit`] would map for a slot that has nothing
    /// backed, to write rows below `end`.
    pub fn kv_fresh(&self, end: usize) -> usize {
        self.qsa.kv_fresh(end)
    }

    /// Verification only: see [`Layered::remap_for_test`] (KV keys of
    /// sparse-attention layer `qi`, the page under row `row`).
    pub fn kv_remap_for_test(&self, qi: usize, slot: usize, row: usize) -> Result<(), String> {
        self.qsa.kv_remap_for_test(qi, slot, row)
    }

    // ---- per-(layer, slot) pointers ------------------------------------

    /// DeltaNet recurrence for DeltaNet layer `gi`, slot `slot`.
    pub fn gdn_state(&self, gi: usize, slot: usize) -> *mut f32 {
        self.gdn_state.at(gi, slot) as *mut f32
    }
    /// DeltaNet conv history for DeltaNet layer `gi`, slot `slot`.
    pub fn gdn_conv(&self, gi: usize, slot: usize) -> *mut c_void {
        self.gdn_conv.at(gi, slot)
    }

    /// The QSA state of sparse-attention layer `qi`.
    pub fn qsa_state(&self, qi: usize) -> QsaState {
        self.qsa.qsa_state(qi)
    }

    // ---- per-layer bases ------------------------------------------------

    /// fp32 `[slots, Hv, Dk, Dv]` for DeltaNet layer `gi`.
    pub fn gdn_state_layer(&self, gi: usize) -> *mut f32 {
        self.gdn_state.at(gi, 0) as *mut f32
    }
    /// bf16 `[slots, conv_dim, K-1]` for DeltaNet layer `gi`.
    pub fn gdn_conv_layer(&self, gi: usize) -> *mut c_void {
        self.gdn_conv.at(gi, 0)
    }
    /// bf16 `[slots, hc_count*hidden, (k-1)*dilation]` for PLE layer `pi`.
    pub fn ple_conv_layer(&self, pi: usize) -> *mut c_void {
        self.ple_conv.at(pi, 0)
    }

    // ---- accounting -----------------------------------------------------

    /// Device bytes held by the pool.
    pub fn device_bytes(&self) -> usize {
        self.gdn_state.bytes() + self.gdn_conv.bytes() + self.ple_conv.bytes() + self.qsa.device_bytes()
    }

    /// Bytes one sequence costs, split into the fixed part and the per-token part.
    pub fn per_slot_bytes(&self) -> (usize, usize) {
        let fixed = self.gdn_state.layers * self.gdn_state.per
            + self.gdn_conv.layers * self.gdn_conv.per
            + self.ple_conv.layers * self.ple_conv.per
            + self.qsa.fixed_per_slot_bytes();
        (fixed, self.qsa.per_token_bytes())
    }

    /// Zero one slot's device state, so a reused slot never inherits the
    /// previous sequence's recurrence, conv history, KV or indexer tables.
    ///
    /// `TENYAK_CHECK=reset-poison` (verification only) fills the positional
    /// buffers (KV rows, pooled indexer keys) with bf16 NaN instead of
    /// zeros: a kernel that read a row at or past `kv_len` / `ngroups` would
    /// then turn the logits into NaN.  That is how
    /// [`Qwen4StatePool::reset_slot_state`] (which leaves those buffers alone) was
    /// shown to be enough.  `TENYAK_CHECK=reset-poison=all` poisons every buffer,
    /// the control that shows the poison does reach the logits when read.
    pub fn reset_slot(&self, slot: usize) -> Result<(), String> {
        let value = if reset_poison(false) { 0xFF } else { 0 };
        for l in [&self.gdn_state, &self.gdn_conv, &self.ple_conv] {
            if l.per == 0 || l.layers == 0 {
                continue;
            }
            for layer in 0..l.layers {
                memset(l.at(layer, slot), value, l.per)
                    .map_err(|e| format!("reset slot {slot}: {e}"))?;
            }
        }
        self.qsa.reset_slot(slot)
    }

    /// Zero only the parts of one slot's state that are not addressed by
    /// position: the DeltaNet recurrence and conv history, the PLE conv, the
    /// indexer tail and group counters, and `kv_len`.
    pub fn reset_slot_state(&self, slot: usize) -> Result<(), String> {
        for l in [&self.gdn_state, &self.gdn_conv, &self.ple_conv] {
            if l.per == 0 || l.layers == 0 {
                continue;
            }
            for layer in 0..l.layers {
                memset(l.at(layer, slot), 0, l.per)
                    .map_err(|e| format!("reset slot {slot}: {e}"))?;
            }
        }
        self.qsa.reset_slot_state(slot)
    }

    /// The device pieces of one slot's recurrent state, in a fixed order.
    pub(crate) fn pieces(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        let mut v: Vec<(*mut c_void, usize)> = Vec::new();
        for l in 0..self.gdn_state.layers {
            v.push((self.gdn_state.at(l, slot), self.gdn_state.per));
        }
        for l in 0..self.gdn_conv.layers {
            v.push((self.gdn_conv.at(l, slot), self.gdn_conv.per));
        }
        for l in 0..self.ple_conv.layers {
            v.push((self.ple_conv.at(l, slot), self.ple_conv.per));
        }
        self.qsa.append_running_pieces(slot, &mut v);
        v
    }

    /// The device ranges of one slot that hold its first `r` positions.
    pub(crate) fn positional(&self, slot: usize, r: usize, idx: bool) -> Vec<(*mut c_void, usize)> {
        self.qsa.positional(slot, r, true, idx)
    }

    /// [`Qwen4StatePool::positional`]'s pooled-key ranges alone.
    pub(crate) fn pooled_keys(&self, slot: usize, r: usize) -> Vec<(*mut c_void, usize)> {
        self.qsa.pooled_keys(slot, r)
    }

    /// How many bytes one slot's snapshot needs.
    pub fn snapshot_bytes(&self, slot: usize) -> usize {
        self.pieces(slot).iter().map(|(_, n)| n).sum::<usize>().max(4)
    }

    /// Save one slot's recurrent state into `data`.
    ///
    /// The caller owns the buffer: a speculative step takes a snapshot and
    /// restores it again a moment later, and allocating (and freeing) the
    /// buffer each time costs more than the copy itself.
    pub fn snapshot_into(
        &self,
        slot: usize,
        stream: &Stream,
        data: &DeviceBuf,
    ) -> Result<(), String> {
        self.snapshot_into_from(slot, stream, data, 0)
    }

    /// One DeltaNet layer's recurrent state for one slot, in bytes.  The
    /// snapshot starts with these, layer by layer.
    pub fn gdn_state_bytes(&self) -> usize {
        self.gdn_state.per
    }

    /// [`Qwen4StatePool::snapshot_into`] without the DeltaNet recurrent states:
    /// the speculative verify's recurrent kernel saves those itself
    /// ([`Qwen4StatePool::gdn_state_bytes`] per layer from the start of `data`)
    /// as it loads them.
    pub fn snapshot_into_except_gdn(
        &self,
        slot: usize,
        stream: &Stream,
        data: &DeviceBuf,
    ) -> Result<(), String> {
        self.snapshot_into_from(slot, stream, data, self.gdn_state.layers)
    }

    fn snapshot_into_from(
        &self,
        slot: usize,
        stream: &Stream,
        data: &DeviceBuf,
        skip: usize,
    ) -> Result<(), String> {
        self.snapshot_at(slot, stream, data, 0, skip == 0)
    }

    /// [`Qwen4StatePool::snapshot_into`] (or, without `with_gdn`,
    /// [`Qwen4StatePool::snapshot_into_except_gdn`]) into `data` at byte offset
    /// `at`: a multi-sequence verify keeps one snapshot per sequence.
    pub fn snapshot_at(
        &self,
        slot: usize,
        stream: &Stream,
        data: &DeviceBuf,
        at: usize,
        with_gdn: bool,
    ) -> Result<(), String> {
        let skip = if with_gdn { 0 } else { self.gdn_state.layers };
        if data.bytes() < at + self.snapshot_bytes(slot) {
            return Err(format!(
                "the snapshot buffer holds {} bytes, but the state needs {} at offset {at}",
                data.bytes(),
                self.snapshot_bytes(slot)
            ));
        }
        let pieces = self.pieces(slot);
        let mut off = at;
        for (i, (src, n)) in pieces.iter().enumerate() {
            if i >= skip {
                let dst = unsafe { data.as_ptr().add(off) };
                copy_device_to_device(stream, dst, *src, *n)
                    .map_err(|e| format!("snapshot copy: {e}"))?;
            }
            off += n;
        }
        Ok(())
    }
}

/// Positional rows, running-state pieces and host metadata a prefix-cache
/// snapshot, store entry or slot copy moves.  Implemented by each model's
/// state pool so the shared prefix code is architecture-agnostic.
pub(crate) trait PrefixState {
    /// The running-state pieces of a slot's live state, in snapshot order.
    fn pieces_at(&self, slot: usize) -> Vec<(*mut c_void, usize)>;
    /// The positional KV rows `[0, r)` of the trunk's sparse layers.
    fn kv_ranges(&self, slot: usize, r: usize) -> Vec<(*mut c_void, usize)>;
    /// The positional pooled/raw indexer rows `[0, r)` of the trunk.
    fn idx_ranges(&self, slot: usize, r: usize) -> Vec<(*mut c_void, usize)>;
    /// Bytes one token's trunk KV rows take.
    fn kv_token_bytes(&self) -> usize;
    /// Leading snapshot pieces to skip for the `Fault::SkipRecurrent` control.
    fn skip_recurrent_pieces(&self) -> usize;
    /// Host-side state that belongs in a snapshot (the n-gram context).
    fn capture_point_meta(&self, _slot: usize) -> Vec<u8> {
        Vec::new()
    }
    fn restore_point_meta(&mut self, _slot: usize, _meta: &[u8]) {}
}

impl PrefixState for Qwen4StatePool {
    fn pieces_at(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        self.pieces(slot)
    }
    fn kv_ranges(&self, slot: usize, r: usize) -> Vec<(*mut c_void, usize)> {
        self.positional(slot, r, false)
    }
    fn idx_ranges(&self, slot: usize, r: usize) -> Vec<(*mut c_void, usize)> {
        self.pooled_keys(slot, r)
    }
    fn kv_token_bytes(&self) -> usize {
        self.n_full * 2 * self.kv_row
    }
    fn skip_recurrent_pieces(&self) -> usize {
        self.n_linear
    }
    fn capture_point_meta(&self, slot: usize) -> Vec<u8> {
        let u32s: Vec<u32> = self.ngram_ctx[slot].iter().map(|&x| x as u32).collect();
        crate::runner::encode_u32_slice(&u32s)
    }
    fn restore_point_meta(&mut self, slot: usize, meta: &[u8]) {
        self.ngram_ctx[slot] = crate::runner::decode_u32_slice(meta)
            .into_iter()
            .map(|x| x as u64)
            .collect();
    }
}

impl SlotState for Qwen4StatePool {
    /// Without `keep` the length and the n-gram context start over.
    fn claim(&mut self, slot: usize, keep: bool, cx: &SlotCx) {
        if !keep {
            self.seq_len[slot] = 0;
            self.ngram_ctx[slot] = vec![cx.eos; self.ngram_ctx[slot].len()];
        }
    }

    fn reset(&mut self, slot: usize, scope: ResetScope) -> Result<(), String> {
        match scope {
            ResetScope::All => self.reset_slot(slot),
            ResetScope::State => self.reset_slot_state(slot),
        }
    }

    fn free(&mut self, slot: usize) {
        self.seq_len[slot] = 0;
    }
}

/// `TENYAK_CHECK=reset-poison`: see [`Qwen4StatePool::reset_slot`].  The bare key poisons the
/// positional buffers, `all` (the control) every buffer.
pub(crate) fn reset_poison(positional: bool) -> bool {
    static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let level = *P.get_or_init(|| match knobs::ns::value(Ns::Check, "reset-poison") {
        Some("") => 1,
        Some("all") => 2,
        _ => 0,
    });
    level == 2 || (level == 1 && positional)
}

/// Copy `bytes` from one device range to another.
pub(crate) fn copy_device_to_device(
    stream: &Stream,
    dst: *mut c_void,
    src: *const c_void,
    bytes: usize,
) -> Result<(), String> {
    tenyak_cuda::memcpy_async(
        dst,
        src,
        bytes,
        tenyak_cuda::MEMCPY_DEVICE_TO_DEVICE,
        stream,
    )
    .map_err(|e| format!("device copy: {e}"))
}

/// A saved copy of one slot's recurrent state.
///
/// Restoring it and replaying the accepted tokens is how a speculative
/// forward that turned out to be wrong is undone: the DeltaNet recurrence and
/// the conv histories have no inverse, so the only way back to the state at
/// the accepted length is to recompute it.
///
/// The buffer is the caller's, so a snapshot can be taken and restored
/// without allocating.
pub struct Qwen4StateSnapshot;

impl Qwen4StateSnapshot {
    /// Copy a saved state back over `slot`.
    pub fn restore(
        pool: &Qwen4StatePool,
        slot: usize,
        stream: &Stream,
        data: &DeviceBuf,
    ) -> Result<(), String> {
        Self::restore_at(pool, slot, stream, data, 0)
    }

    /// [`Qwen4StateSnapshot::restore`] from byte offset `at` of `data`.
    pub fn restore_at(
        pool: &Qwen4StatePool,
        slot: usize,
        stream: &Stream,
        data: &DeviceBuf,
        at: usize,
    ) -> Result<(), String> {
        let pieces = pool.pieces(slot);
        let mut off = at;
        for (dst, n) in &pieces {
            let src = unsafe { data.as_ptr().add(off) };
            copy_device_to_device(stream, *dst, src, *n)
                .map_err(|e| format!("restore: {e}"))?;
            off += n;
        }
        Ok(())
    }
}

/// Pure layout of a dense full-attention KV-only state pool (issue #237).
///
/// Unlike [`Qwen4StatePlan`] it has no DeltaNet recurrence, PLE conv or QSA
/// sparse indexer: the only state is the K/V cache and one `kv_len` per
/// layer.  Its [`DenseKvStatePlan::specs`] are the three rows `kv_k`, `kv_v`
/// and `kv_len` from [`dense_rows`], all positive for a positive geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseKvStatePlan {
    pub slots: usize,
    /// `max_len`, after the paged layout's rounding (`KvBank::paged_max_len_g`).
    pub max_len: usize,
    pub paged: bool,
    pub kv_dtype: KvDtype,
    /// Bytes of one token's row of `kv_k` (and of `kv_v`).
    pub kv_row: usize,
    pub n_layers: usize,
    /// One `(layer, slot)` slice of `kv_k` (and of `kv_v`): `max_len` rows,
    /// whole pages when paged.
    pub kv_per: usize,
    pub kv_len_per: usize,
    /// The VMM granularity the layout was made for (read by `kv_fresh` only).
    pub granularity: usize,
}

impl DenseKvStatePlan {
    /// The plan for a VMM granularity `g` (pure; only a paged plan reads it).
    /// A paged plan with `g == 0` is refused, as [`KvBank::new_dense`] does.
    pub fn with_granularity(
        cfg: &DenseKvConfig,
        slots: usize,
        max_len: usize,
        paged: bool,
        kv_dtype: KvDtype,
        g: usize,
    ) -> Result<Self, String> {
        cfg.validate()?;
        if slots == 0 || max_len == 0 {
            return Err("dense-KV state needs a positive slot count and context length".into());
        }
        if slots > 1_000_000 || max_len > 1 << 30 {
            return Err("dense-KV state dimensions are out of range".into());
        }
        if paged && g == 0 {
            return Err("kv_k: the CUDA virtual memory API is not available".into());
        }
        if paged && (!g.is_power_of_two() || g > 1 << 30) {
            return Err("dense-KV paged KV needs a power-of-two granularity up to 1 GiB".into());
        }
        let kv_row = kv_row_bytes(cfg.num_key_value_heads, cfg.head_dim, kv_dtype)?;
        let max_len = if paged {
            KvBank::paged_max_len_g(cfg.num_key_value_heads, cfg.head_dim, max_len, g)
        } else {
            max_len
        };
        let raw_slice = max_len
            .checked_mul(kv_row)
            .ok_or_else(|| "dense-KV KV slice bytes overflow usize".to_string())?;
        let kv_per = if paged {
            checked_next_multiple_of(raw_slice, g)
                .ok_or_else(|| "dense-KV KV slice rounding overflows usize".to_string())?
        } else {
            raw_slice
        };
        let pairs = cfg
            .num_hidden_layers
            .checked_mul(slots)
            .ok_or_else(|| "dense-KV layers * slots overflows usize".to_string())?;
        let _snapshot = cfg
            .num_hidden_layers
            .checked_mul(4)
            .ok_or_else(|| "dense-KV snapshot bytes overflow usize".to_string())?;
        let _per_token = cfg
            .num_hidden_layers
            .checked_mul(2)
            .and_then(|v| v.checked_mul(kv_row))
            .ok_or_else(|| "dense-KV per-slot bytes overflow usize".to_string())?;
        let kv_len = pairs
            .checked_mul(4)
            .ok_or_else(|| "dense-KV kv_len bytes overflow usize".to_string())?;
        let kv_total = pairs
            .checked_mul(kv_per)
            .ok_or_else(|| "dense-KV state KV bytes overflow usize".to_string())?;
        if !paged {
            let _ = kv_total
                .checked_mul(2)
                .and_then(|v| v.checked_add(kv_len))
                .ok_or_else(|| "dense-KV state device bytes overflow usize".to_string())?;
        }
        Ok(Self {
            slots,
            max_len,
            paged,
            kv_dtype,
            kv_row,
            n_layers: cfg.num_hidden_layers,
            kv_per,
            kv_len_per: 4,
            granularity: g,
        })
    }

    /// The plan the engine allocates: a paged one reads the driver's granularity.
    pub fn new(
        cfg: &DenseKvConfig,
        slots: usize,
        max_len: usize,
        paged: bool,
        kv_dtype: KvDtype,
    ) -> Result<Self, String> {
        Self::with_granularity(cfg, slots, max_len, paged, kv_dtype, if paged { VmmRange::granularity() } else { 1 })
    }

    /// The ordered requests [`DenseKvStatePool::build_from`] allocates from:
    /// `kv_k`, `kv_v` and `kv_len` (the dense KV-only bank).
    pub fn specs(&self) -> [BufRow; 3] {
        dense_rows_checked(self.kv_per, self.n_layers, self.slots, self.paged, self.granularity.max(1))
            .expect("DenseKvStatePlan validated at construction")
    }

    /// Bytes the pool holds at construction: dense K/V and all `kv_len`, or
    /// just the `kv_len` rows for a paged pool (reservations back on demand).
    pub fn device_bytes(&self) -> usize {
        let kv_len = self.n_layers * self.slots * self.kv_len_per;
        if self.paged {
            kv_len
        } else {
            kv_len + self.n_layers * self.slots * 2 * self.kv_per
        }
    }

    /// Bytes one sequence costs, split into the fixed part and the per-token
    /// part (the fixed part excludes `kv_len`, matching `KvBank`).
    pub fn per_slot_bytes(&self) -> (usize, usize) {
        (0, self.n_layers * 2 * self.kv_row)
    }

    /// Bytes of one slot's snapshot: one i32 `kv_len` per layer.
    pub fn snapshot_bytes(&self) -> usize {
        (self.n_layers * self.kv_len_per).max(4)
    }

    /// Bytes a slot with nothing backed maps to write rows below `end` (0
    /// when dense): the page-rounded K/V rows, including the bank's
    /// speculative [`KV_PAD`].
    pub fn kv_fresh(&self, end: usize) -> usize {
        if !self.paged {
            return 0;
        }
        let rows = end.saturating_add(KV_PAD).min(self.max_len);
        let kv = rows.checked_mul(self.kv_row).unwrap_or(self.kv_per);
        let r = checked_next_multiple_of(kv, self.granularity.max(1))
            .unwrap_or(self.kv_per)
            .min(self.kv_per);
        self.n_layers.saturating_mul(2).saturating_mul(r)
    }
}

/// A dense full-attention KV-only state pool (issue #237): the shared dense
/// [`KvBank`] plus per-slot sequence lengths.  No GDN/PLE/indexer buffers.
pub struct DenseKvStatePool {
    pub slots: usize,
    pub max_len: usize,
    pub paged: bool,
    pub kv_dtype: KvDtype,
    pub kv_row: usize,
    pub bank: KvBank,
    pub seq_len: Vec<usize>,
}

impl DenseKvStatePool {
    pub fn new(
        cfg: &DenseKvConfig,
        slots: usize,
        max_len: usize,
        kv_dtype: KvDtype,
    ) -> Result<Self, String> {
        Self::build_from(&DenseKvStatePlan::new(cfg, slots, max_len, false, kv_dtype)?)
    }

    pub fn new_paged(
        cfg: &DenseKvConfig,
        slots: usize,
        max_len: usize,
        kv_dtype: KvDtype,
    ) -> Result<Self, String> {
        Self::build_from(&DenseKvStatePlan::new(cfg, slots, max_len, true, kv_dtype)?)
    }

    /// What [`DenseKvStatePool::new`] (or `paged`, `new_paged`) would allocate,
    /// without allocating or touching the GPU.
    pub fn plan(
        cfg: &DenseKvConfig,
        slots: usize,
        max_len: usize,
        paged: bool,
        kv_dtype: KvDtype,
    ) -> Result<DenseKvStatePlan, String> {
        DenseKvStatePlan::new(cfg, slots, max_len, paged, kv_dtype)
    }

    pub fn plan_bytes(
        cfg: &DenseKvConfig,
        slots: usize,
        max_len: usize,
        paged: bool,
        kv_dtype: KvDtype,
    ) -> Result<usize, String> {
        Ok(Self::plan(cfg, slots, max_len, paged, kv_dtype)?.device_bytes())
    }

    /// Allocate the pool `plan` describes from its ordered request table and
    /// check that the allocation matches both the table and the plan.
    pub fn build_from(plan: &DenseKvStatePlan) -> Result<Self, String> {
        if plan.paged && plan.granularity != VmmRange::granularity() {
            return Err(format!(
                "dense kv state plan drift: paged granularity {} != driver granularity {}",
                plan.granularity,
                VmmRange::granularity()
            ));
        }
        let table = BufTable::from_array("dense kv state", plan.specs());
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let bank = KvBank::from_dense_cursor(
            &mut cur,
            plan.kv_per,
            plan.n_layers,
            plan.slots,
            plan.max_len,
            plan.kv_row,
            plan.paged,
            plan.kv_dtype,
        )?;
        cur.finish().map_err(|e| e.to_string())?;
        let pool = Self {
            slots: plan.slots,
            max_len: plan.max_len,
            paged: plan.paged,
            kv_dtype: plan.kv_dtype,
            kv_row: plan.kv_row,
            bank,
            seq_len: vec![0; plan.slots],
        };
        check_drift("dense kv state", table.rows(), &pool.observations()).map_err(|e| e.to_string())?;
        pool.check_plan(plan)?;
        Ok(pool)
    }

    pub fn observations(&self) -> Vec<BufObservation> {
        [("kv_k", &self.bank.kv_k), ("kv_v", &self.bank.kv_v), ("kv_len", &self.bank.kv_len)]
            .into_iter()
            .map(|(name, l)| {
                observe(name, None, l.backing(), l.requested_bytes(), l.base(), l.is_owned(), None)
            })
            .collect()
    }

    pub fn buffers(&self) -> [(&'static str, BufBacking, usize, *mut c_void); 3] {
        [
            ("kv_k", self.bank.kv_k.backing(), self.bank.kv_k.requested_bytes(), self.bank.kv_k.base()),
            ("kv_v", self.bank.kv_v.backing(), self.bank.kv_v.requested_bytes(), self.bank.kv_v.base()),
            ("kv_len", self.bank.kv_len.backing(), self.bank.kv_len.requested_bytes(), self.bank.kv_len.base()),
        ]
    }

    fn check_plan(&self, plan: &DenseKvStatePlan) -> Result<(), String> {
        let snap = self.snapshot_bytes(0);
        let ok = self.slots == plan.slots
            && self.max_len == plan.max_len
            && self.paged == plan.paged
            && self.kv_dtype == plan.kv_dtype
            && self.kv_row == plan.kv_row
            && self.bank.layers == plan.n_layers
            && self.bank.kv_slot_bytes() == plan.kv_per
            && self.bank.kv_len.per == plan.kv_len_per
            && self.device_bytes() == plan.device_bytes()
            && self.per_slot_bytes() == plan.per_slot_bytes()
            && snap == plan.snapshot_bytes()
            && (!plan.paged || plan.granularity == VmmRange::granularity())
            && [0, plan.max_len].iter().all(|&e| self.kv_fresh(e) == plan.kv_fresh(e));
        if ok {
            return Ok(());
        }
        Err(format!(
            "dense kv state plan drifted from the pool: device {} / {}, per slot {:?} / {:?}, snapshot {} / {snap}, max_len {} / {}, kv slice {} / {}, layers {} / {}",
            plan.device_bytes(), self.device_bytes(), plan.per_slot_bytes(), self.per_slot_bytes(),
            plan.snapshot_bytes(), plan.max_len, self.max_len, plan.kv_per,
            self.bank.kv_slot_bytes(), plan.n_layers, self.bank.layers,
        ))
    }

    pub fn kv_k_layer(&self, layer: usize) -> *mut c_void {
        self.bank.kv_k_layer(layer)
    }

    pub fn kv_v_layer(&self, layer: usize) -> *mut c_void {
        self.bank.kv_v_layer(layer)
    }

    pub fn kv_len_layer(&self, layer: usize) -> *mut i32 {
        self.bank.kv_len_layer(layer)
    }

    pub fn kv_slot_bytes(&self) -> usize {
        self.bank.kv_slot_bytes()
    }

    pub fn kv_need(&self, slot: usize, end: usize) -> usize {
        self.bank.kv_need(slot, end)
    }

    pub fn kv_commit(&self, slot: usize, end: usize) -> Result<usize, String> {
        self.bank.kv_commit(slot, end)
    }

    pub fn kv_trim(&self, slot: usize, keep: Option<usize>) -> Result<usize, String> {
        self.bank.kv_trim(slot, keep)
    }

    pub fn kv_committed(&self, slot: usize) -> usize {
        self.bank.kv_committed(slot)
    }

    pub fn kv_rows(&self, slot: usize) -> usize {
        self.bank.kv_rows(slot)
    }

    pub fn kv_fresh(&self, end: usize) -> usize {
        self.bank.kv_fresh(end)
    }

    pub fn reset_slot(&self, slot: usize) -> Result<(), String> {
        self.bank.reset_slot(slot)
    }

    pub fn reset_slot_state(&self, slot: usize) -> Result<(), String> {
        self.bank.reset_slot_state(slot)
    }

    pub fn device_bytes(&self) -> usize {
        self.bank.device_bytes()
    }

    pub fn per_slot_bytes(&self) -> (usize, usize) {
        (self.bank.fixed_per_slot_bytes(), self.bank.per_token_bytes())
    }

    pub fn snapshot_bytes(&self, slot: usize) -> usize {
        self.pieces(slot).iter().map(|(_, n)| n).sum::<usize>().max(4)
    }

    pub(crate) fn pieces(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        let mut v = Vec::new();
        self.bank.append_running_pieces(slot, &mut v);
        v
    }

    pub(crate) fn positional(&self, slot: usize, r: usize) -> Vec<(*mut c_void, usize)> {
        self.bank.positional(slot, r, true, false)
    }
}

impl PrefixState for DenseKvStatePool {
    fn pieces_at(&self, slot: usize) -> Vec<(*mut c_void, usize)> {
        self.pieces(slot)
    }
    fn kv_ranges(&self, slot: usize, r: usize) -> Vec<(*mut c_void, usize)> {
        self.positional(slot, r)
    }
    fn idx_ranges(&self, _slot: usize, _r: usize) -> Vec<(*mut c_void, usize)> {
        Vec::new()
    }
    fn kv_token_bytes(&self) -> usize {
        self.bank.layers * 2 * self.kv_row
    }
    fn skip_recurrent_pieces(&self) -> usize {
        0
    }
}

impl SlotState for DenseKvStatePool {
    fn claim(&mut self, slot: usize, keep: bool, _cx: &SlotCx) {
        if !keep {
            self.seq_len[slot] = 0;
        }
    }

    fn reset(&mut self, slot: usize, scope: ResetScope) -> Result<(), String> {
        match scope {
            ResetScope::All => self.reset_slot(slot),
            ResetScope::State => self.reset_slot_state(slot),
        }
    }

    fn free(&mut self, slot: usize) {
        self.seq_len[slot] = 0;
    }
}

/// Bytes of one `(layer, slot)` slice of KV rows: `max_len` rows, rounded
/// up to whole pages when paged (a no-op for bf16, whose paged `max_len` is
/// already a whole number of pages).  Pure: the caller passes the VMM
/// granularity `g` (the engine's is the driver's, `memplan`'s 2 MiB).
pub(crate) fn kv_slice_bytes_g(max_len: usize, row: usize, paged: bool, g: usize) -> usize {
    let b = max_len * row;
    if paged { b.next_multiple_of(g.max(1)) } else { b }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}

#[cfg(test)]
mod tests {
    //! CPU only: the plan is arithmetic.  Whether the pool the plan builds is
    //! the pool it describes is checked by `Qwen4StatePool::build_from` on every
    //! engine start (the `fast` and `correct` gate stages build real pools).
    use super::*;
    use crate::testcfg;

    /// What the layout doc comments on [`Qwen4StatePool`], [`KvBank`] and
    /// [`Qwen4StatePool::paged_layout`] say, written out here from scratch: nothing
    /// below calls a `Qwen4StatePlan` helper.
    struct Want {
        device: usize,
        fixed: usize,
        per_token: usize,
        snapshot: usize,
        max_len: usize,
        max_groups: usize,
        /// `kv_fresh(end)` for a slot with nothing backed.
        fresh: Box<dyn Fn(usize) -> usize>,
    }

    fn want(tc: &TextConfig, slots: usize, len: usize, paged: bool, dt: KvDtype, g: usize) -> Want {
        let lin = tc.layer_types.iter().filter(|t| t.as_str() == "linear_attention").count();
        let full = tc.layer_types.len() - lin;
        let ple = tc.ple_layer_ids.len();
        let (hv, dk, dv) = (tc.linear_num_value_heads, tc.linear_key_head_dim, tc.linear_value_head_dim);
        // fp32 [n_linear, slots, Hv, Dk, Dv]
        let gdn_state = hv * dk * dv * 4;
        // bf16 [n_linear, slots, conv_dim, K-1], conv_dim = q + k + v channels
        let conv_dim = 2 * dk * tc.linear_num_key_heads + dv * hv;
        let gdn_conv = conv_dim * (tc.linear_conv_kernel_dim - 1) * 2;
        // bf16 [n_ple, slots, hc_count*hidden, (k-1)*dilation], the dilation being the n-gram size
        let ple_conv = tc.hc_count * tc.hidden_size * (tc.ple_conv_kernel_size - 1) * tc.ngram_size * 2;
        let (ratio, idx_dim) = (tc.indexer_compress_ratio, tc.indexer_head_dim);
        let row = Qwen4StatePool::kv_row_bytes(tc, dt).unwrap();
        // a paged pool rounds `max_len` up until a slot's bf16 rows are whole pages, and
        // `max_groups` until its pooled keys are
        let (max_len, max_groups) = if paged {
            let bf16_row = tc.num_key_value_heads * tc.head_dim() * 2;
            let rows = (1..).find(|n| (n * bf16_row).is_multiple_of(g)).unwrap();
            let group_bytes = idx_dim * 2;
            let groups = (1..).find(|n| (n * group_bytes).is_multiple_of(g)).unwrap();
            let max_len = len.div_ceil(rows) * rows;
            (max_len, (max_len.div_ceil(ratio) + 1).div_ceil(groups) * groups)
        } else {
            (len, len.div_ceil(ratio) + 1)
        };
        // bf16 [full, slots, max_len, kv_row] twice; a quantised row is not a power of two,
        // so a paged slice is rounded up to a page
        let kv_slice = if paged { (max_len * row).div_ceil(g) * g } else { max_len * row };
        // bf16 [full, slots, max_groups, indexer_head_dim]
        let idx_k = max_groups * idx_dim * 2;
        // bf16 [full, slots, ratio, indexer_head_dim]; i32 [.., ratio]; three i32 [full, slots]
        let tails = ratio * idx_dim * 2 + ratio * 4 + 4 + 4;
        let kv_len = 4;
        let running = lin * (gdn_state + gdn_conv) + ple * ple_conv;
        let dense_kv = if paged { 0 } else { full * slots * (2 * kv_slice + idx_k) };
        Want {
            device: slots * running + full * slots * (tails + kv_len) + dense_kv,
            fixed: running + full * tails,
            // the pooled keys' share per token is the integer floor
            per_token: full * (2 * row + idx_k / max_len.max(1)),
            snapshot: (running + full * (tails + kv_len)).max(4),
            max_len,
            max_groups,
            fresh: Box::new(move |end| {
                if !paged {
                    return 0;
                }
                // the rows below `end` and the speculative pad (`KV_PAD`), at most the slice
                let rows = (end + 128).min(max_len);
                let groups = (rows.div_ceil(ratio) + 1).min(max_groups);
                let pages = |bytes: usize, slice: usize| (bytes.div_ceil(g) * g).min(slice);
                full * (2 * pages(rows * row, kv_slice) + pages(groups * idx_dim * 2, idx_k))
            }),
        }
    }

    #[test]
    fn plan_matches_layout() {
        const G: usize = 2 << 20;
        let mut n = 0;
        for (name, tc) in testcfg::all() {
            let real = name == "qwen4-35b-a3b";
            let lens: &[usize] = if real { &[1, 4097, 131072, 720896, 1048576] } else { &[1, 4097, 131072] };
            for slots in [1, 4] {
                for &len in lens {
                    for dt in KvDtype::ALL {
                        if dt.row_bytes(tc.num_key_value_heads, tc.head_dim()).is_none() {
                            continue;
                        }
                        for (paged, g) in [(false, 1), (true, G), (true, 64 << 10)] {
                            let ctx = format!("{name} {slots}x{len} {} paged={paged} g={g}", dt.name());
                            let p = Qwen4StatePlan::with_granularity(&tc, slots, len, paged, dt, g).unwrap_or_else(|e| panic!("{ctx}: {e}"));
                            let w = want(&tc, slots, len, paged, dt, g);
                            assert_eq!(p.device_bytes(), w.device, "{ctx}: device_bytes");
                            assert_eq!(p.per_slot_bytes(), (w.fixed, w.per_token), "{ctx}: per_slot_bytes");
                            assert_eq!(p.snapshot_bytes(), w.snapshot, "{ctx}: snapshot_bytes");
                            assert_eq!((p.max_len, p.max_groups), (w.max_len, w.max_groups), "{ctx}: layout");
                            for end in [0, 1, 4096, w.max_len] {
                                assert_eq!(p.kv_fresh(end), (w.fresh)(end), "{ctx}: kv_fresh({end})");
                            }
                            n += 1;
                        }
                    }
                }
            }
        }
        assert!(n > 200, "{n} cases");
    }

    /// The numbers `DESIGN.md` and the saved `memplan` logs give for the real
    /// model, as bytes.
    #[test]
    fn real_anchors() {
        let tc = testcfg::real();
        let plan = |slots, len, paged, dt| Qwen4StatePlan::with_granularity(&tc, slots, len, paged, dt, 2 << 20).unwrap();
        let p = plan(1, 4096, false, KvDtype::Bf16);
        // 30 DeltaNet layers x (2 MiB state + 48 KiB conv) + the PLE conv + 10 layers of indexer tails
        assert_eq!(p.per_slot_bytes(), (64_547_056, 21_120));
        assert_eq!(p.kv_row, 1024);
        // 4 slots x 128k, bf16: 10.55 GiB (the `state:` line of `memplan`)
        assert_eq!(plan(4, 131072, false, KvDtype::Bf16).device_bytes(), 11_331_161_184);
        // the recommended and the model maximum
        assert_eq!(plan(4, 720896, false, KvDtype::Bf16).device_bytes(), 61_159_492_704);
        assert_eq!(plan(4, 1048576, false, KvDtype::Bf16).device_bytes(), 88_841_899_104);
        // the quantised rows: 512 value bytes + 8 of scales, padded to 16; and 256 + 32 + 8, padded
        assert_eq!(plan(1, 4096, false, KvDtype::Fp8).kv_row, 528);
        assert_eq!(plan(1, 4096, false, KvDtype::Nvfp4).kv_row, 304);
        // the same state with fp8 KV rows, each value the `state:` line of the
        // `memplan` binary prints (43.99, 27.58 and 30.32 GiB)
        for (len, bytes, printed) in [
            (1_048_576, 47_234_403_424u64, "43.99"),
            (655_360, 29_618_326_624, "27.58"),
            (720_896, 32_554_339_424, "30.32"),
        ] {
            let got = plan(4, len, false, KvDtype::Fp8).device_bytes() as u64;
            assert_eq!(got, bytes, "4 slots x {len} tokens, fp8 KV");
            assert_eq!(format!("{:.2}", got as f64 / (1u64 << 30) as f64), printed, "4 slots x {len} tokens, fp8 KV");
        }
    }

    #[test]
    fn paged_g0_refuses() {
        let tc = testcfg::real();
        let e = Qwen4StatePlan::with_granularity(&tc, 4, 131072, true, KvDtype::Bf16, 0).unwrap_err();
        assert!(e.contains("virtual memory API is not available"), "{e}");
        // a dense plan does not read the granularity
        assert!(Qwen4StatePlan::with_granularity(&tc, 4, 131072, false, KvDtype::Bf16, 0).is_ok());
    }

    /// A pool of no slots is a plan of its fixed buffers' zero bytes, not a panic.
    #[test]
    fn no_slots() {
        let tc = testcfg::real();
        let p = Qwen4StatePlan::with_granularity(&tc, 0, 4096, false, KvDtype::Bf16, 1).unwrap();
        assert_eq!(p.device_bytes(), 0);
        assert_eq!(p.per_slot_bytes().0, 64_547_056);
        let p = Qwen4StatePlan::with_granularity(&tc, 0, 4096, true, KvDtype::Fp8, 2 << 20).unwrap();
        assert_eq!(p.device_bytes(), 0);
        assert_eq!(p.kv_fresh(0), (Qwen4StatePlan::with_granularity(&tc, 1, 4096, true, KvDtype::Fp8, 2 << 20).unwrap()).kv_fresh(0));
    }

    /// The request table `Qwen4StatePool::build_from` allocates from: the QSA
    /// bank's eight rows, then the DeltaNet state and conv and the PLE conv,
    /// summing to the arithmetic written out above (`want`).  Only the KV rows
    /// and the pooled keys can be reservations, and only when paged.
    #[test]
    fn bufspec_state_table() {
        const G: usize = 2 << 20;
        let mut n = 0;
        for (name, tc) in testcfg::all() {
            for slots in [0usize, 1, 4] {
                for &len in &[1usize, 4097, 131072] {
                    for dt in KvDtype::ALL {
                        if dt.row_bytes(tc.num_key_value_heads, tc.head_dim()).is_none() {
                            continue;
                        }
                        for (paged, g) in [(false, 1), (true, G), (true, 64 << 10)] {
                            let ctx = format!("{name} {slots}x{len} {} paged={paged} g={g}", dt.name());
                            let p = Qwen4StatePlan::with_granularity(&tc, slots, len, paged, dt, g)
                                .unwrap_or_else(|e| panic!("{ctx}: {e}"));
                            let w = want(&tc, slots, len, paged, dt, g);
                            let table = BufTable::from_array("qwen4 state", p.specs());
                            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
                            let r = table.rows();
                            assert_eq!(r.len(), 11, "{ctx}");
                            let names: Vec<&str> = r.iter().map(|row| row.spec.name).collect();
                            assert_eq!(
                                names,
                                [
                                    "kv_k", "kv_v", "idx_k", "idx_tail", "idx_tail_pos", "idx_tail_len",
                                    "idx_ngroups", "kv_len", "gdn_state", "gdn_conv", "ple_conv",
                                ],
                                "{ctx}"
                            );
                            let (s, f, l) = (p.slots, p.n_full, p.n_linear);
                            let slices = [
                                f * s * p.kv_per,
                                f * s * p.kv_per,
                                f * s * p.idx_k_per,
                                f * s * p.idx_tail_per,
                                f * s * p.idx_tail_pos_per,
                                f * s * p.idx_tail_len_per,
                                f * s * p.idx_ngroups_per,
                                f * s * p.kv_len_per,
                                l * s * p.gdn_state_per,
                                l * s * p.gdn_conv_per,
                                p.n_ple * s * p.ple_conv_per,
                            ];
                            for (i, (row, bytes)) in r.iter().zip(slices).enumerate() {
                                let positional = i < 3;
                                let backing = if paged && positional { BufBacking::Reserve } else { BufBacking::Device };
                                assert_eq!(row.backing, backing, "{ctx}: {}", row.spec.name);
                                assert!(row.index.is_none(), "{ctx}");
                                // a reservation is at least one page
                                let want_bytes = if backing == BufBacking::Reserve { bytes.max(g) } else { bytes };
                                assert_eq!(row.spec.bytes, want_bytes, "{ctx}: {}", row.spec.name);
                            }
                            let fixed = table.total(BufBacking::Device).unwrap();
                            let reserved = table.total(BufBacking::Reserve).unwrap();
                            assert_eq!(table.committed().unwrap(), fixed, "{ctx}");
                            if paged {
                                // a paged pool commits only its fixed buffers; the KV rows are address space
                                assert_eq!(fixed, w.device, "{ctx}: device bytes");
                                assert!(reserved >= 3 * g, "{ctx}: three reservations of at least one page");
                            } else {
                                assert_eq!(reserved, 0, "{ctx}");
                                assert_eq!(fixed, w.device, "{ctx}: device bytes");
                            }
                            // the plan's own arithmetic is the table's
                            assert_eq!(fixed, p.device_bytes(), "{ctx}");
                            n += 1;
                        }
                    }
                }
            }
        }
        assert!(n > 100, "{n} cases");
    }

    #[test]
    fn dense_kv_state_plan_specs_and_accounting() {
        let cfg = crate::dense_kv::test_config();
        let mut n = 0;
        for dt in KvDtype::ALL {
            let row = kv_row_bytes(cfg.num_key_value_heads, cfg.head_dim, dt).unwrap();
            for (paged, g) in [(false, 1), (true, 64 << 10), (true, 2 << 20)] {
                for len in [1, 4097, 65536] {
                    let p = DenseKvStatePlan::with_granularity(&cfg, 2, len, paged, dt, g).unwrap();
                    let rows = p.specs();
                    assert_eq!(rows.iter().map(|r| r.spec.name).collect::<Vec<_>>(),
                               ["kv_k", "kv_v", "kv_len"]);
                    assert!(rows.iter().all(|r| r.spec.bytes > 0), "zero row in {p:?}");
                    let table = BufTable::from_array("dense kv state", rows);
                    table.validate().unwrap();
                    let max_len = if paged {
                        KvBank::paged_max_len_g(cfg.num_key_value_heads, cfg.head_dim, len, g)
                    } else {
                        len
                    };
                    let kv_per = kv_slice_bytes_g(max_len, row, paged, g);
                    assert_eq!(p.max_len, max_len);
                    assert_eq!(p.kv_row, row);
                    assert_eq!(p.kv_per, kv_per);
                    assert_eq!(p.per_slot_bytes(), (0, cfg.num_hidden_layers * 2 * row));
                    assert_eq!(p.snapshot_bytes(), cfg.num_hidden_layers * 4);
                    let device = cfg.num_hidden_layers * 2 * 4
                        + if paged { 0 } else { cfg.num_hidden_layers * 2 * 2 * kv_per };
                    assert_eq!(p.device_bytes(), device);
                    assert_eq!(table.total(BufBacking::Device).unwrap(), device);
                    if paged {
                        let r = table.rows();
                        assert_eq!(r[0].backing, BufBacking::Reserve);
                        assert_eq!(r[1].backing, BufBacking::Reserve);
                        assert_eq!(r[2].backing, BufBacking::Device);
                        let fresh = |end: usize| {
                            let bytes = ((end + KV_PAD).min(max_len) * row)
                                .next_multiple_of(g)
                                .min(kv_per);
                            cfg.num_hidden_layers * 2 * bytes
                        };
                        for end in [0, 1, 4096, max_len] {
                            assert_eq!(p.kv_fresh(end), fresh(end), "kv_fresh({end})");
                        }
                    } else {
                        assert!(table.rows().iter().all(|r| r.backing == BufBacking::Device));
                        assert_eq!(p.kv_fresh(4096), 0);
                    }
                    n += 1;
                }
            }
        }
        assert!(n > 20, "{n} cases");
        assert!(DenseKvStatePlan::with_granularity(&cfg, 2, 4096, true, KvDtype::Bf16, 0)
            .unwrap_err().contains("virtual memory API"));
        assert!(DenseKvStatePlan::with_granularity(&cfg, 0, 4096, false, KvDtype::Bf16, 1).is_err());
        assert!(DenseKvStatePlan::with_granularity(&cfg, 2, 0, false, KvDtype::Bf16, 1).is_err());
        assert!(DenseKvStatePlan::with_granularity(&cfg, 2, 1 << 57, false, KvDtype::Bf16, 1).is_err());
        let mut huge = cfg.clone();
        huge.num_hidden_layers = 1 << 27;
        assert!(DenseKvStatePlan::with_granularity(
            &huge, 1, 1 << 30, true, KvDtype::Bf16, 64 << 10,
        ).is_err(), "paged aggregate reservation overflow");
        // A paged plan built for another granularity is refused before allocating.
        let driver_g = VmmRange::granularity();
        let other_g = if driver_g == 64 << 10 { 2 << 20 } else { 64 << 10 };
        let wrong_g = DenseKvStatePlan::with_granularity(&cfg, 2, 4096, true, KvDtype::Bf16, other_g).unwrap();
        let err = match DenseKvStatePool::build_from(&wrong_g) {
            Err(e) => e,
            Ok(_) => panic!("a paged plan for another granularity must be refused"),
        };
        assert!(err.contains("granularity"), "{err}");
    }
}
