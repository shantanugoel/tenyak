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

use tenyak_cuda::{memset, DeviceBuf, Stream};
use tenyak_model::TextConfig;

/// A `[n_layer, slots, ...]` buffer plus the size of one `(layer, slot)` slice.
pub struct Layered {
    buf: DeviceBuf,
    /// Bytes of one `(layer, slot)` slice.
    pub per: usize,
    /// Number of layers in this buffer.
    layers: usize,
    /// Number of slots in this buffer.
    slots: usize,
}

impl Layered {
    pub fn new(layers: usize, slots: usize, per: usize, what: &str) -> Result<Self, String> {
        let bytes = layers * slots * per;
        let b = DeviceBuf::new(bytes).map_err(|e| format!("alloc {what} ({bytes} bytes): {e}"))?;
        b.zero().map_err(|e| format!("zero {what}: {e}"))?;
        Ok(Self { buf: b, per, layers, slots })
    }

    /// Pointer to `(layer, slot)`'s slice: `base(layer) + slot * per`.
    pub fn at(&self, layer: usize, slot: usize) -> *mut c_void {
        assert!(layer < self.layers, "layer {layer} out of range {}", self.layers);
        assert!(slot < self.slots, "slot {slot} out of range {}", self.slots);
        unsafe { (self.buf.as_ptr() as *mut u8).add((layer * self.slots + slot) * self.per) as *mut c_void }
    }

    pub fn bytes(&self) -> usize {
        self.buf.bytes()
    }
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
}

pub struct StatePool {
    pub slots: usize,
    pub max_len: usize,

    /// fp32 `[n_linear, slots, Hv, Dk, Dv]` — the DeltaNet recurrence.
    gdn_state: Layered,
    /// bf16 `[n_linear, slots, conv_dim, K-1]` — DeltaNet conv history.
    gdn_conv: Layered,

    /// bf16 `[n_full, slots, max_len, nkv, head_dim]`
    kv_k: Layered,
    /// bf16 `[n_full, slots, max_len, nkv, head_dim]`
    kv_v: Layered,
    /// bf16 `[n_full, slots, max_groups, indexer_head_dim]` — pooled indexer keys.
    idx_k: Layered,
    /// bf16 `[n_full, slots, ratio, indexer_head_dim]` — the raw indexer keys
    /// of the tokens that do not yet fill a complete group.
    idx_tail: Layered,
    /// i32 `[n_full, slots, ratio]` — positions of the tail tokens.
    idx_tail_pos: Layered,
    /// i32 `[n_full, slots]`
    idx_tail_len: Layered,
    /// i32 `[n_full, slots]` — completed groups so far.
    idx_ngroups: Layered,
    /// i32 `[n_full, slots]` — KV length per layer per slot, maintained by the
    /// attention kernel (atomicMax of pos+1).
    kv_len: Layered,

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
}


impl StatePool {
    pub fn new(cfg: &TextConfig, slots: usize, max_len: usize) -> Result<Self, String> {
        let n_linear = (0..cfg.num_hidden_layers).filter(|&l| !cfg.is_full_attention(l)).count();
        let n_full = cfg.num_hidden_layers - n_linear;
        let n_ple = cfg.ple_layer_ids.len();

        let hv = cfg.linear_num_value_heads;
        let dk = cfg.linear_key_head_dim;
        let dv = cfg.linear_value_head_dim;
        let conv_dim = dk * cfg.linear_num_key_heads * 2 + dv * hv;
        let nkv = cfg.num_key_value_heads;
        let hd = cfg.head_dim();
        let ratio = cfg.indexer_compress_ratio;
        let max_groups = max_len.div_ceil(ratio) + 1;
        let idx_dim = cfg.indexer_head_dim;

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
            kv_k: Layered::new(n_full, slots, max_len * nkv * hd * 2, "kv_k")?,
            kv_v: Layered::new(n_full, slots, max_len * nkv * hd * 2, "kv_v")?,
            idx_k: Layered::new(n_full, slots, max_groups * idx_dim * 2, "idx_k")?,
            idx_tail: Layered::new(n_full, slots, ratio * idx_dim * 2, "idx_tail")?,
            idx_tail_pos: Layered::new(n_full, slots, ratio * 4, "idx_tail_pos")?,
            idx_tail_len: Layered::new(n_full, slots, 4, "idx_tail_len")?,
            idx_ngroups: Layered::new(n_full, slots, 4, "idx_ngroups")?,
            kv_len: Layered::new(n_full, slots, 4, "kv_len")?,
            ple_conv: Layered::new(n_ple, slots, hdim * ple_state * 2, "ple_conv")?,
            ngram_ctx,
            seq_len: vec![0; slots],
            in_use: vec![false; slots],
            n_linear,
            n_full,
            n_ple,
            max_groups,
            ratio,
        })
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
    pub fn kv_k(&self, qi: usize, slot: usize) -> *mut c_void {
        self.kv_k.at(qi, slot)
    }
    pub fn kv_v(&self, qi: usize, slot: usize) -> *mut c_void {
        self.kv_v.at(qi, slot)
    }
    pub fn idx_k(&self, qi: usize, slot: usize) -> *mut c_void {
        self.idx_k.at(qi, slot)
    }
    pub fn idx_tail(&self, qi: usize, slot: usize) -> *mut c_void {
        self.idx_tail.at(qi, slot)
    }
    pub fn idx_tail_pos(&self, qi: usize, slot: usize) -> *mut i32 {
        self.idx_tail_pos.at(qi, slot) as *mut i32
    }
    pub fn idx_tail_len(&self, qi: usize, slot: usize) -> *mut i32 {
        self.idx_tail_len.at(qi, slot) as *mut i32
    }
    pub fn idx_ngroups(&self, qi: usize, slot: usize) -> *mut i32 {
        self.idx_ngroups.at(qi, slot) as *mut i32
    }
    pub fn kv_len(&self, qi: usize, slot: usize) -> *mut i32 {
        self.kv_len.at(qi, slot) as *mut i32
    }
    pub fn ple_conv(&self, pi: usize, slot: usize) -> *mut c_void {
        self.ple_conv.at(pi, slot)
    }

    /// The QSA state of sparse-attention layer `qi`.
    pub fn qsa_state(&self, qi: usize) -> QsaState {
        QsaState {
            kv_k: self.kv_k.at(qi, 0),
            kv_v: self.kv_v.at(qi, 0),
            idx_k: self.idx_k.at(qi, 0),
            idx_tail: self.idx_tail.at(qi, 0),
            idx_tail_pos: self.idx_tail_pos.at(qi, 0) as *mut i32,
            idx_tail_len: self.idx_tail_len.at(qi, 0) as *mut i32,
            idx_ngroups: self.idx_ngroups.at(qi, 0) as *mut i32,
            kv_len: self.kv_len.at(qi, 0) as *mut i32,
        }
    }

    // ---- per-layer bases ------------------------------------------------
    //
    // The batched kernels take one layer's whole `[slots, ...]` array and index
    // it with a per-token slot id, so a call that mixes streams passes the layer
    // base instead of a single slot's slice.  `at(layer, 0)` *is* that base.

    /// fp32 `[slots, Hv, Dk, Dv]` for DeltaNet layer `gi`.
    pub fn gdn_state_layer(&self, gi: usize) -> *mut f32 {
        self.gdn_state.at(gi, 0) as *mut f32
    }
    /// bf16 `[slots, conv_dim, K-1]` for DeltaNet layer `gi`.
    pub fn gdn_conv_layer(&self, gi: usize) -> *mut c_void {
        self.gdn_conv.at(gi, 0)
    }
    pub fn kv_k_layer(&self, qi: usize) -> *mut c_void {
        self.kv_k.at(qi, 0)
    }
    pub fn kv_v_layer(&self, qi: usize) -> *mut c_void {
        self.kv_v.at(qi, 0)
    }
    pub fn idx_k_layer(&self, qi: usize) -> *mut c_void {
        self.idx_k.at(qi, 0)
    }
    pub fn idx_tail_layer(&self, qi: usize) -> *mut c_void {
        self.idx_tail.at(qi, 0)
    }
    pub fn idx_tail_pos_layer(&self, qi: usize) -> *mut i32 {
        self.idx_tail_pos.at(qi, 0) as *mut i32
    }
    pub fn idx_tail_len_layer(&self, qi: usize) -> *mut i32 {
        self.idx_tail_len.at(qi, 0) as *mut i32
    }
    pub fn idx_ngroups_layer(&self, qi: usize) -> *mut i32 {
        self.idx_ngroups.at(qi, 0) as *mut i32
    }
    pub fn kv_len_layer(&self, qi: usize) -> *mut i32 {
        self.kv_len.at(qi, 0) as *mut i32
    }
    /// bf16 `[slots, hc_count*hidden, (k-1)*dilation]` for PLE layer `pi`.
    pub fn ple_conv_layer(&self, pi: usize) -> *mut c_void {
        self.ple_conv.at(pi, 0)
    }

    // ---- accounting -----------------------------------------------------

    fn layered(&self) -> [&Layered; 10] {
        [
            &self.gdn_state,
            &self.gdn_conv,
            &self.kv_k,
            &self.kv_v,
            &self.idx_k,
            &self.idx_tail,
            &self.idx_tail_pos,
            &self.idx_tail_len,
            &self.idx_ngroups,
            &self.ple_conv,
        ]
    }

    /// Device bytes held by the pool.
    pub fn device_bytes(&self) -> usize {
        self.layered().iter().map(|l| l.buf.bytes()).sum::<usize>() + self.kv_len.buf.bytes()
    }

    /// Bytes one sequence costs, split into the fixed part and the per-token part.
    pub fn per_slot_bytes(&self) -> (usize, usize) {
        let fixed: usize = [0usize, 1, 5, 6, 7, 8, 9]
            .iter()
            .map(|&i| {
                let l = self.layered()[i];
                l.layers * l.per
            })
            .sum();
        let per_token: usize = [2usize, 3, 4]
            .iter()
            .map(|&i| {
                let l = self.layered()[i];
                l.layers * l.per
            })
            .sum::<usize>()
            / self.max_len.max(1);
        (fixed, per_token)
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
        for (i, l) in self.layered().iter().enumerate() {
            if l.per == 0 || l.layers == 0 {
                continue;
            }
            let value = if reset_poison(POSITIONAL.contains(&i)) { 0xFF } else { 0 };
            for layer in 0..l.layers {
                let p = l.at(layer, slot);
                memset(p, value, l.per).map_err(|e| format!("reset slot {slot}: {e}"))?;
            }
        }
        for layer in 0..self.kv_len.layers {
            let p = self.kv_len.at(layer, slot);
            memset(p, 0, 4).map_err(|e| format!("reset kv_len: {e}"))?;
        }
        Ok(())
    }

    /// Zero only the parts of one slot's state that are not addressed by
    /// position: the DeltaNet recurrence and conv history, the PLE conv, the
    /// indexer tail and group counters, and `kv_len`.  The KV rows and the
    /// pooled indexer keys are left as they are: every kernel reads them only
    /// below `kv_len` / `ngroups` (checked with `TENYAK_RESET_POISON`), and a
    /// new sequence overwrites each row before it reads it.  At 128k this
    /// skips a 2.6 GiB memset per slot.
    pub fn reset_slot_state(&self, slot: usize) -> Result<(), String> {
        for (i, l) in self.layered().iter().enumerate() {
            if l.per == 0 || l.layers == 0 || POSITIONAL.contains(&i) {
                continue;
            }
            for layer in 0..l.layers {
                memset(l.at(layer, slot), 0, l.per).map_err(|e| format!("reset slot {slot}: {e}"))?;
            }
        }
        for layer in 0..self.kv_len.layers {
            memset(self.kv_len.at(layer, slot), 0, 4).map_err(|e| format!("reset kv_len: {e}"))?;
        }
        Ok(())
    }

    /// The device pieces of one slot's recurrent state, in a fixed order.
    ///
    /// These are the parts a forward pass *changes irreversibly*: the
    /// DeltaNet recurrence, the two conv histories, and the indexer's
    /// compression-group bookkeeping.  The KV cache is not among them — its
    /// rows are addressed by position, so a rejected row is simply
    /// overwritten by the next write.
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
        for l in 0..self.idx_tail.layers {
            v.push((self.idx_tail.at(l, slot), self.idx_tail.per));
            v.push((self.idx_tail_pos.at(l, slot), self.idx_tail_pos.per));
            v.push((self.idx_tail_len.at(l, slot), self.idx_tail_len.per));
            v.push((self.idx_ngroups.at(l, slot), self.idx_ngroups.per));
            v.push((self.kv_len.at(l, slot), self.kv_len.per));
        }
        v
    }

    /// The device ranges of one slot that hold its first `r` positions: the
    /// KV rows `[0, r)` of every QSA layer (k, then v) and the pooled indexer
    /// keys of the `r / ratio` complete groups, per layer.  Copying them and a
    /// snapshot taken at `r` from one slot to another gives the second slot
    /// the first one's state at `r` (the per-slot layout is contiguous, so
    /// each range is one copy).  `idx`: include the pooled keys.
    pub(crate) fn positional(&self, slot: usize, r: usize, idx: bool) -> Vec<(*mut c_void, usize)> {
        let row = self.kv_k.per / self.max_len.max(1);
        let group = self.idx_k.per / self.max_groups.max(1);
        let mut v = Vec::new();
        for l in 0..self.kv_k.layers {
            v.push((self.kv_k.at(l, slot), r * row));
            v.push((self.kv_v.at(l, slot), r * row));
            if idx {
                v.push((self.idx_k.at(l, slot), (r / self.ratio) * group));
            }
        }
        v
    }

    /// [`StatePool::positional`]'s pooled-key ranges alone.
    pub(crate) fn pooled_keys(&self, slot: usize, r: usize) -> Vec<(*mut c_void, usize)> {
        let group = self.idx_k.per / self.max_groups.max(1);
        (0..self.idx_k.layers).map(|l| (self.idx_k.at(l, slot), (r / self.ratio) * group)).collect()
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

/// Indices into [`StatePool::layered`] of the buffers addressed by position
/// (KV rows, pooled indexer keys): a cut-back leaves them as they are.
const POSITIONAL: [usize; 3] = [2, 3, 4];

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

/// `cudaMemcpyDeviceToDevice`.
const MEMCPY_DEVICE_TO_DEVICE: i32 = 3;

/// Copy `bytes` from one device range to another.
pub(crate) fn copy_device_to_device(
    stream: &Stream,
    dst: *mut c_void,
    src: *mut c_void,
    bytes: usize,
) -> Result<(), String> {
    tenyak_cuda::memcpy_async(
        dst,
        src as *const c_void,
        bytes,
        MEMCPY_DEVICE_TO_DEVICE,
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
