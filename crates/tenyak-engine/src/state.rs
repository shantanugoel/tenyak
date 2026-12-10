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

use tenyak_cuda::kernels::KvDtype;
use tenyak_cuda::{memset, DeviceBuf, Stream, VmmRange};
use tenyak_model::{ArchConfig, ModelConfig, TextConfig};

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
    pub fn new(layers: usize, slots: usize, per: usize, what: &str) -> Result<Self, String> {
        let bytes = layers * slots * per;
        let b = DeviceBuf::new(bytes).map_err(|e| format!("alloc {what} ({bytes} bytes): {e}"))?;
        b.zero().map_err(|e| format!("zero {what}: {e}"))?;
        Ok(Self { buf: Backing::Dense(b), per, layers, slots })
    }

    /// A buffer with the same layout whose slices take physical memory only
    /// as [`Layered::commit`] maps it.  `per` must be a multiple of the VMM
    /// granularity, so each slice starts on a page.
    pub fn new_paged(layers: usize, slots: usize, per: usize, what: &str) -> Result<Self, String> {
        let g = VmmRange::granularity();
        if g == 0 {
            return Err(format!("{what}: the CUDA virtual memory API is not available"));
        }
        if !per.is_multiple_of(g) {
            return Err(format!("{what}: slice of {per} bytes is not a multiple of the {g}-byte page"));
        }
        let bytes = layers * slots * per;
        let range = VmmRange::reserve(bytes.max(g)).map_err(|e| format!("reserve {what} ({bytes} bytes): cuda {e}"))?;
        let maps = std::cell::RefCell::new(vec![Vec::new(); layers * slots]);
        Ok(Self { buf: Backing::Paged(Paged { range, maps }), per, layers, slots })
    }

    fn base(&self) -> *mut c_void {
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
    pub fn commit(&self, slot: usize, want: usize) -> Result<usize, String> {
        let Backing::Paged(p) = &self.buf else { return Ok(0) };
        let want = self.page_round(want);
        let mut maps = p.maps.borrow_mut();
        let mut added = 0usize;
        for l in 0..self.layers {
            let m = &mut maps[l * self.slots + slot];
            let mut have = top(m);
            if have >= want {
                continue;
            }
            let off = (l * self.slots + slot) * self.per;
            // the first page is a mapping of its own, so that releasing a
            // finished sequence down to it (a free slot keeps it) can unmap
            // the rest: a mapping is only ever released whole
            let g = VmmRange::granularity().max(1);
            if have == 0 && want > g {
                p.range.map(off, g).map_err(|e| format!("map {g} bytes: cuda {e}"))?;
                m.push((0, g));
                added += g;
                have = g;
            }
            p.range.map(off + have, want - have).map_err(|e| format!("map {} bytes: cuda {e}", want - have))?;
            m.push((have, want - have));
            added += want - have;
        }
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
        p.range.map(off + s, n).map_err(|e| format!("map: cuda {e}"))?;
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
    kv_k: Layered,
    kv_v: Layered,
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
    kv_len: Layered,

    pub layers: usize,
    pub max_len: usize,
    pub max_groups: usize,
    pub kv_row: usize,
    pub group: usize,
    pub ratio: usize,
    pub paged: bool,
    pub kv_dtype: KvDtype,
}

/// Backward-compatible alias for [`KvBank`].
pub type QsaBank = KvBank;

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
        let ratio = cfg.indexer_compress_ratio;
        let idx_dim = cfg.indexer_head_dim;
        let positional = if paged { Layered::new_paged } else { Layered::new };
        let kv_row = StatePool::kv_row_bytes(cfg, kv_dtype)?;
        let kv_per = kv_slice_bytes(max_len, kv_row, paged);
        let lbl = |name: &str| {
            if prefix.is_empty() {
                name.to_string()
            } else {
                format!("{prefix} {name}")
            }
        };
        Ok(Self {
            kv_k: positional(layers, slots, kv_per, &lbl("kv_k"))?,
            kv_v: positional(layers, slots, kv_per, &lbl("kv_v"))?,
            idx_k: Some(positional(layers, slots, max_groups * idx_dim * 2, &lbl("idx_k"))?),
            idx_tail: Some(Layered::new(layers, slots, ratio * idx_dim * 2, &lbl("idx_tail"))?),
            idx_tail_pos: Some(Layered::new(layers, slots, ratio * 4, &lbl("idx_tail_pos"))?),
            idx_tail_len: Some(Layered::new(layers, slots, 4, &lbl("idx_tail_len"))?),
            idx_ngroups: Some(Layered::new(layers, slots, 4, &lbl("idx_ngroups"))?),
            kv_len: Layered::new(layers, slots, 4, &lbl("kv_len"))?,
            layers,
            max_len,
            max_groups,
            kv_row,
            group: idx_dim * 2,
            ratio,
            paged,
            kv_dtype,
        })
    }

    /// `max_len` rounded up so one `(layer, slot)` slice of bf16 KV rows
    /// (`nkv * hd * 2` bytes per row) is a whole multiple of the CUDA VMM
    /// mapping granularity.
    pub fn paged_max_len(nkv: usize, hd: usize, max_len: usize) -> usize {
        let g = VmmRange::granularity().max(1);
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
        let positional = if paged { Layered::new_paged } else { Layered::new };
        let kv_per = kv_slice_bytes(max_len, kv_row, paged);
        Ok(Self {
            kv_k: positional(n_layers, slots, kv_per, "kv_k")?,
            kv_v: positional(n_layers, slots, kv_per, "kv_v")?,
            idx_k: None,
            idx_tail: None,
            idx_tail_pos: None,
            idx_tail_len: None,
            idx_ngroups: None,
            kv_len: Layered::new(n_layers, slots, 4, "kv_len")?,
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

pub struct StatePool {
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
    /// Host-side, per slot: whether it is in use.
    pub in_use: Vec<bool>,

    pub n_linear: usize,
    pub n_full: usize,
    pub n_ple: usize,
    pub max_groups: usize,
    /// `indexer_compress_ratio`: tokens per pooled indexer key.
    pub ratio: usize,
    /// The KV rows and pooled indexer keys are paged (`--kv-cache-gb`):
    /// backed on demand, see [`StatePool::new_paged`].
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


impl StatePool {
    pub fn new(cfg: &TextConfig, slots: usize, max_len: usize, kv_dtype: KvDtype) -> Result<Self, String> {
        let max_groups = max_len.div_ceil(cfg.indexer_compress_ratio) + 1;
        Self::build(cfg, slots, max_len, max_groups, false, kv_dtype)
    }

    /// Bytes of one token's row of the K (or V) cache in `kv_dtype`.
    pub fn kv_row_bytes(cfg: &TextConfig, kv_dtype: KvDtype) -> Result<usize, String> {
        kv_row_bytes(cfg.num_key_value_heads, cfg.head_dim(), kv_dtype)
    }

    /// Bytes of one token's row of the K (or V) cache in `kv_dtype` for any model arch.
    pub fn kv_row_bytes_for_model(cfg: &ModelConfig, kv_dtype: KvDtype) -> Result<usize, String> {
        match &cfg.arch {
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
        let g = VmmRange::granularity().max(1);
        let group = cfg.indexer_head_dim * 2;
        let unit = g / gcd(g, group.max(1));
        let len = KvBank::paged_max_len(cfg.num_key_value_heads, cfg.head_dim(), max_len);
        let groups = (len.div_ceil(cfg.indexer_compress_ratio) + 1).next_multiple_of(unit);
        (len, groups)
    }

    /// A pool whose KV rows and pooled indexer keys (the per-token part) are
    /// reserved address space, backed page by page as [`StatePool::kv_commit`]
    /// asks, at [`StatePool::paged_layout`]'s `max_len`.  Everything else is
    /// allocated for every slot as in [`StatePool::new`].
    pub fn new_paged(cfg: &TextConfig, slots: usize, max_len: usize, kv_dtype: KvDtype) -> Result<Self, String> {
        let (len, groups) = Self::paged_layout(cfg, max_len);
        Self::build(cfg, slots, len, groups, true, kv_dtype)
    }

    fn build(
        cfg: &TextConfig,
        slots: usize,
        max_len: usize,
        max_groups: usize,
        paged: bool,
        kv_dtype: KvDtype,
    ) -> Result<Self, String> {
        let n_linear = (0..cfg.num_hidden_layers).filter(|&l| !cfg.is_full_attention(l)).count();
        let n_full = cfg.num_hidden_layers - n_linear;
        let n_ple = cfg.ple_layer_ids.len();

        let hv = cfg.linear_num_value_heads;
        let dk = cfg.linear_key_head_dim;
        let dv = cfg.linear_value_head_dim;
        let conv_dim = dk * cfg.linear_num_key_heads * 2 + dv * hv;
        let ratio = cfg.indexer_compress_ratio;
        let qsa = QsaBank::new(cfg, n_full, slots, max_len, max_groups, paged, kv_dtype, "")?;
        let kv_row = qsa.kv_row;

        let hdim = cfg.hc_count * cfg.hidden_size;
        let ple_state = (cfg.ple_conv_kernel_size - 1) * cfg.ngram_size;

        let ngram_ctx = (0..slots).map(|_| vec![0u64; cfg.ngram_size - 1]).collect();

        Ok(Self {
            slots,
            max_len,
            gdn_state: Layered::new(n_linear, slots, hv * dk * dv * 4, "gdn_state")?,
            gdn_conv: Layered::new(
                n_linear,
                slots,
                conv_dim * (cfg.linear_conv_kernel_dim - 1) * 2,
                "gdn_conv",
            )?,
            qsa,
            ple_conv: Layered::new(n_ple, slots, hdim * ple_state * 2, "ple_conv")?,
            ngram_ctx,
            seq_len: vec![0; slots],
            in_use: vec![false; slots],
            n_linear,
            n_full,
            n_ple,
            max_groups,
            ratio,
            paged,
            kv_dtype,
            kv_row,
        })
    }

    // ---- the paged KV cache ---------------------------------------------

    /// Bytes [`StatePool::kv_commit`] of `end` would map for `slot` (0 when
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

    /// Bytes [`StatePool::kv_commit`] would map for a slot that has nothing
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

    pub fn alloc_slot(&mut self, eos: u64) -> Option<usize> {
        let slot = self.in_use.iter().position(|u| !*u)?;
        self.in_use[slot] = true;
        self.seq_len[slot] = 0;
        self.ngram_ctx[slot] = vec![eos; self.ngram_ctx[slot].len()];
        Some(slot)
    }

    /// Take `slot` for a new sequence.  With `keep`, the slot's length and
    /// n-gram context stay as they are (a prefix-cache hit resumes from
    /// them); otherwise they start over as in [`StatePool::alloc_slot`].
    pub fn claim_slot(&mut self, slot: usize, eos: u64, keep: bool) -> Result<(), String> {
        if self.in_use[slot] {
            return Err(format!("slot {slot} is in use"));
        }
        self.in_use[slot] = true;
        if !keep {
            self.seq_len[slot] = 0;
            self.ngram_ctx[slot] = vec![eos; self.ngram_ctx[slot].len()];
        }
        Ok(())
    }

    pub fn free_slot(&mut self, slot: usize) {
        self.in_use[slot] = false;
        self.seq_len[slot] = 0;
    }

    /// Zero one slot's device state, so a reused slot never inherits the
    /// previous sequence's recurrence, conv history, KV or indexer tables.
    ///
    /// `TENYAK_RESET_POISON=1` (verification only) fills the positional
    /// buffers (KV rows, pooled indexer keys) with bf16 NaN instead of
    /// zeros: a kernel that read a row at or past `kv_len` / `ngroups` would
    /// then turn the logits into NaN.  That is how
    /// [`StatePool::reset_slot_state`] (which leaves those buffers alone) was
    /// shown to be enough.  `TENYAK_RESET_POISON=all` poisons every buffer,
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

    /// [`StatePool::positional`]'s pooled-key ranges alone.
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

    /// [`StatePool::snapshot_into`] without the DeltaNet recurrent states:
    /// the speculative verify's recurrent kernel saves those itself
    /// ([`StatePool::gdn_state_bytes`] per layer from the start of `data`)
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

    /// [`StatePool::snapshot_into`] (or, without `with_gdn`,
    /// [`StatePool::snapshot_into_except_gdn`]) into `data` at byte offset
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

/// `TENYAK_RESET_POISON`: see [`StatePool::reset_slot`].  `1` poisons the
/// positional buffers, `all` (the control) every buffer.
pub(crate) fn reset_poison(positional: bool) -> bool {
    static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let level = *P.get_or_init(|| match std::env::var("TENYAK_RESET_POISON").as_deref() {
        Ok("1") => 1,
        Ok("all") => 2,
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
pub struct StateSnapshot;

impl StateSnapshot {
    /// Copy a saved state back over `slot`.
    pub fn restore(
        pool: &StatePool,
        slot: usize,
        stream: &Stream,
        data: &DeviceBuf,
    ) -> Result<(), String> {
        Self::restore_at(pool, slot, stream, data, 0)
    }

    /// [`StateSnapshot::restore`] from byte offset `at` of `data`.
    pub fn restore_at(
        pool: &StatePool,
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

/// Bytes of one `(layer, slot)` slice of KV rows: `max_len` rows, rounded
/// up to whole pages when paged (a no-op for bf16, whose paged `max_len` is
/// already a whole number of pages).
pub(crate) fn kv_slice_bytes(max_len: usize, row: usize, paged: bool) -> usize {
    let b = max_len * row;
    if paged { b.next_multiple_of(VmmRange::granularity().max(1)) } else { b }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}
