//! NemoChonk sparse layers: FP8 projections, indexer/KV cache rows, exact
//! selection and attention over the selected rows.

use std::ffi::c_void;

use tenyak_cuda::bufspec::{BufRow, BufTable};
use tenyak_cuda::{nemochonk, DeviceBuf, Stream};
use tenyak_model::ModelStore;

use super::cuda;
use super::state::SparseStateView;

pub(crate) const SCORE_TILE: usize = 8;

#[derive(Clone, Copy)]
pub(crate) struct SparseWeights {
    pub(crate) wq: usize,
    pub(crate) wq_s: usize,
    pub(crate) wk: usize,
    pub(crate) wk_s: usize,
    pub(crate) wv: usize,
    pub(crate) wv_s: usize,
    pub(crate) wo: usize,
    pub(crate) wo_s: usize,
    pub(crate) wq_b: usize,
    pub(crate) wq_b_s: usize,
    pub(crate) kw: usize,
    pub(crate) q_norm: usize,
    pub(crate) q_norm_b: usize,
    pub(crate) k_norm: usize,
    pub(crate) k_norm_b: usize,
}

impl SparseWeights {
    /// Resolve a sparse attention layer's weights from a name prefix such as
    /// `layers.5.attention` or `mtp_layers.0.attention`.
    pub(crate) fn resolve(store: &ModelStore, prefix: &str) -> Result<Self, String> {
        let id = |name: &str| {
            store
                .require(&format!("{prefix}.{name}"))
                .map(|t| t.id)
        };
        Ok(Self {
            wq: id("wq.weight")?,
            wq_s: id("wq.weight_scale")?,
            wk: id("wk.weight")?,
            wk_s: id("wk.weight_scale")?,
            wv: id("wv.weight")?,
            wv_s: id("wv.weight_scale")?,
            wo: id("wo.weight")?,
            wo_s: id("wo.weight_scale")?,
            wq_b: id("indexer.wq_b.weight")?,
            wq_b_s: id("indexer.wq_b.weight_scale")?,
            kw: id("indexer.wk_weights.weight")?,
            q_norm: id("indexer.q_input_norm.weight")?,
            q_norm_b: id("indexer.q_input_norm.bias")?,
            k_norm: id("indexer.k_norm.weight")?,
            k_norm_b: id("indexer.k_norm.bias")?,
        })
    }
}


pub(crate) struct SparseWorkspace {
    pub(crate) capacity: usize,
    pub(crate) hidden: usize,
    pub(crate) max_len: usize,
    pub(crate) topk: usize,
    pub(crate) batch_rows: usize,
    pub(crate) ntile_max: usize,
    /// bf16 q/k/v projections and attention output, row-major.
    pub(crate) q: DeviceBuf,
    pub(crate) k: DeviceBuf,
    pub(crate) v: DeviceBuf,
    pub(crate) attn: DeviceBuf,
    pub(crate) q_in_normed: DeviceBuf,
    pub(crate) quant_q: DeviceBuf,
    pub(crate) quant_s: DeviceBuf,
    pub(crate) q_lin: DeviceBuf,
    pub(crate) kw_lin: DeviceBuf,
    pub(crate) q_fp8: DeviceBuf,
    pub(crate) scaled_w: DeviceBuf,
    pub(crate) index_rows: DeviceBuf,
    pub(crate) scores: DeviceBuf,
    pub(crate) tmax: DeviceBuf,
    pub(crate) selected: DeviceBuf,
    pub(crate) union_ws: DeviceBuf,
    pub(crate) positions: DeviceBuf,
    tree_masks: DeviceBuf,
    pub(crate) decode_partial: DeviceBuf,
    pub(crate) decode_ml: DeviceBuf,
}

const SELECTED_Q: usize = 16 * 256;

impl SparseWorkspace {
    pub(crate) fn specs(
        capacity: usize,
        hidden: usize,
        max_len: usize,
        topk: usize,
        score_bytes: usize,
    ) -> BufTable {
        assert!(capacity >= 1 && hidden >= 1 && max_len >= 1 && topk >= 1);
        let ntile_max = max_len.div_ceil(SCORE_TILE).max(1);
        let per_row = max_len * 4 + ntile_max * 4;
        let batch_rows = (score_bytes / per_row).clamp(1, capacity).max(capacity.min(16));
        let decode_rows = capacity.min(16);
        let decode_chunks = topk.div_ceil(64).max(1);
        let union_groups = capacity.div_ceil(8);
        let union_bytes = union_groups * (8 * topk * 4 + 4);
        BufTable::from_rows(
            "nemochonk sparse",
            [
                BufRow::device("q", capacity * SELECTED_Q * 2),
                BufRow::device("k", capacity * 256 * 2),
                BufRow::device("v", capacity * 256 * 2),
                BufRow::device("attn", capacity * SELECTED_Q * 2),
                BufRow::device("q_in_normed", capacity * hidden * 2),
                BufRow::device("quant_q", capacity * SELECTED_Q.max(hidden)),
                BufRow::device("quant_s", capacity * (SELECTED_Q.max(hidden) / 32)),
                BufRow::device("q_lin", capacity * 512 * 2),
                BufRow::device("kw_lin", capacity * 132 * 2),
                BufRow::device("q_fp8", capacity * 512),
                BufRow::device("scaled_w", capacity * 4 * 4),
                BufRow::device("index_rows", capacity * 132),
                BufRow::device("scores", batch_rows * max_len * 4),
                BufRow::device("tmax", batch_rows * ntile_max * 4),
                BufRow::device("selected", capacity * topk * 4),
                BufRow::device("union_ws", union_bytes),
                BufRow::device("positions", capacity.max(decode_rows) * 4),
                BufRow::device("tree_masks", 16 * 4),
                BufRow::device("decode_partial", decode_rows * decode_chunks * 16 * 256 * 4),
                BufRow::device("decode_ml", decode_rows * decode_chunks * 16 * 2 * 4),
            ],
        )
    }

    pub(crate) fn new(
        capacity: usize,
        hidden: usize,
        max_len: usize,
        topk: usize,
        score_bytes: usize,
    ) -> Result<Self, String> {
        let table = Self::specs(capacity, hidden, max_len, topk, score_bytes);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        macro_rules! alloc {
            ($name:literal) => {
                cur.alloc_device($name, None).map_err(|e| e.to_string())?
            };
        }
        let q = alloc!("q");
        let k = alloc!("k");
        let v = alloc!("v");
        let attn = alloc!("attn");
        let q_in_normed = alloc!("q_in_normed");
        let quant_q = alloc!("quant_q");
        let quant_s = alloc!("quant_s");
        let q_lin = alloc!("q_lin");
        let kw_lin = alloc!("kw_lin");
        let q_fp8 = alloc!("q_fp8");
        let scaled_w = alloc!("scaled_w");
        let index_rows = alloc!("index_rows");
        let scores = alloc!("scores");
        let tmax = alloc!("tmax");
        let selected = alloc!("selected");
        let union_ws = alloc!("union_ws");
        let positions = alloc!("positions");
        let tree_masks = alloc!("tree_masks");
        let decode_partial = alloc!("decode_partial");
        let decode_ml = alloc!("decode_ml");
        cur.finish().map_err(|e| e.to_string())?;
        let ntile_max = max_len.div_ceil(SCORE_TILE).max(1);
        let batch_rows = scores.bytes() / (max_len * 4);
        Ok(Self {
            capacity,
            hidden,
            max_len,
            topk,
            batch_rows,
            ntile_max,
            q,
            k,
            v,
            attn,
            q_in_normed,
            quant_q,
            quant_s,
            q_lin,
            kw_lin,
            q_fp8,
            scaled_w,
            index_rows,
            scores,
            tmax,
            selected,
            union_ws,
            positions,
            tree_masks,
            decode_partial,
            decode_ml,
        })
    }

    fn w(store: &ModelStore, id: usize) -> Result<*mut c_void, String> {
        store.device_ptr(id)
    }

    fn quantize(&self, stream: &Stream, input: *const c_void, rows: usize, cols: usize) -> Result<(), String> {
        cuda("sparse ", 
            "quantize",
            nemochonk::mxfp8_quant(
                stream,
                input,
                self.quant_q.as_ptr(),
                self.quant_s.as_ptr(),
                rows,
                cols,
            ),
        )
    }

    fn fp8_linear(
        &self,
        stream: &Stream,
        store: &ModelStore,
        w: usize,
        w_s: usize,
        out: *mut c_void,
        rows: usize,
        n: usize,
        k: usize,
        prefill: bool,
    ) -> Result<(), String> {
        let wq = Self::w(store, w)?;
        let ws = Self::w(store, w_s)?;
        match (prefill, rows <= crate::ROW_INVARIANT_MAX_T) {
            (false, _) | (true, true) => cuda("sparse ", 
                "fp8 linear decode",
                nemochonk::fp8_linear_decode(
                    stream,
                    self.quant_q.as_ptr(),
                    self.quant_s.as_ptr(),
                    wq,
                    ws,
                    out,
                    rows,
                    n,
                    k,
                ),
            ),
            (true, false) => cuda("sparse ", 
                "fp8 linear prefill",
                nemochonk::fp8_prefill_gemm(
                    stream,
                    self.quant_q.as_ptr(),
                    self.quant_s.as_ptr(),
                    wq,
                    ws,
                    out,
                    rows,
                    n,
                    k,
                ),
            ),
        }
    }

    fn indexer_q_projection(
        &self, stream: &Stream, store: &ModelStore, weights: &SparseWeights, rows: usize,
    ) -> Result<(), String> {
        cuda("sparse ", 
            "indexer query projection",
            nemochonk::fp8_linear_serial(
                stream,
                self.quant_q.as_ptr(),
                self.quant_s.as_ptr(),
                Self::w(store, weights.wq_b)?,
                Self::w(store, weights.wq_b_s)?,
                self.q_lin.as_ptr(),
                rows,
                512,
                self.hidden,
            ),
        )
    }

    fn indexer_key_projection(
        &self, stream: &Stream, store: &ModelStore, weights: &SparseWeights, input: *const c_void, rows: usize,
    ) -> Result<(), String> {
        cuda("sparse ", "indexer key projection", nemochonk::bf16_linear_serial(
            stream, input, Self::w(store, weights.kw)?,
            self.kw_lin.as_ptr(), rows, 132, self.hidden,
        ))
    }

    /// Projections and cache writes for a prefill chunk (one slot) or a decode
    /// batch (per-row slots/positions). Leaves q_fp8, scaled_w, index_rows and
    /// caches ready for scoring.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        &self,
        stream: &Stream,
        store: &ModelStore,
        weights: &SparseWeights,
        state: SparseStateView,
        input: *const c_void,
        rows: usize,
        slot0: i32,
        pos0: i32,
        slots: *const i32,
        positions: *const i32,
        prefill: bool,
    ) -> Result<(), String> {
        assert!(rows >= 1 && rows <= self.capacity);
        let h = self.hidden;
        // q/k/v share one MXFP8 rounding of the normed hidden state.
        self.quantize(stream, input, rows, h)?;
        let q = self.q.as_ptr();
        let k = self.k.as_ptr();
        let v = self.v.as_ptr();
        self.fp8_linear(stream, store, weights.wq, weights.wq_s, q, rows, 4096, h, prefill)?;
        self.fp8_linear(stream, store, weights.wk, weights.wk_s, k, rows, 256, h, prefill)?;
        self.fp8_linear(stream, store, weights.wv, weights.wv_s, v, rows, 256, h, prefill)?;

        // Indexer: LayerNorm then wq_b (FP8), and [wk; weights_proj] in bf16.
        let w = |id| Self::w(store, id);
        cuda("sparse ", 
            "indexer q layer norm",
            nemochonk::layer_norm(
                stream,
                input,
                w(weights.q_norm)?,
                w(weights.q_norm_b)?,
                self.q_in_normed.as_ptr(),
                rows,
                h,
                1e-6,
            ),
        )?;
        self.quantize(stream, self.q_in_normed.as_ptr(), rows, h)?;
        self.indexer_q_projection(stream, store, weights, rows)?;
        self.indexer_key_projection(stream, store, weights, input, rows)?;
        cuda("sparse ", 
            "indexer prep",
            nemochonk::indexer_prep(
                stream,
                self.q_lin.as_ptr(),
                self.kw_lin.as_ptr(),
                w(weights.k_norm)?,
                w(weights.k_norm_b)?,
                self.q_fp8.as_ptr(),
                self.scaled_w.as_ptr(),
                self.index_rows.as_ptr(),
                rows,
            ),
        )?;
        self.cache_write(stream, state, rows, slot0, pos0, slots, positions)
    }

    /// Cache fill only: K/V and the indexer row for rows whose query never runs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_fill(
        &self,
        stream: &Stream,
        store: &ModelStore,
        weights: &SparseWeights,
        state: SparseStateView,
        input: *const c_void,
        rows: usize,
        slot0: i32,
        pos0: i32,
        slots: *const i32,
        positions: *const i32,
        prefill: bool,
    ) -> Result<(), String> {
        assert!(rows >= 1 && rows <= self.capacity);
        let h = self.hidden;
        self.quantize(stream, input, rows, h)?;
        let k = self.k.as_ptr();
        let v = self.v.as_ptr();
        self.fp8_linear(stream, store, weights.wk, weights.wk_s, k, rows, 256, h, prefill)?;
        self.fp8_linear(stream, store, weights.wv, weights.wv_s, v, rows, 256, h, prefill)?;
        let w = |id| Self::w(store, id);
        self.indexer_key_projection(stream, store, weights, input, rows)?;
        cuda("sparse ", 
            "indexer prep k",
            nemochonk::indexer_prep_k(
                stream,
                self.kw_lin.as_ptr(),
                w(weights.k_norm)?,
                w(weights.k_norm_b)?,
                self.index_rows.as_ptr(),
                rows,
            ),
        )?;
        self.cache_write(stream, state, rows, slot0, pos0, slots, positions)
    }

    #[allow(clippy::too_many_arguments)]
    fn cache_write(
        &self,
        stream: &Stream,
        state: SparseStateView,
        rows: usize,
        slot0: i32,
        pos0: i32,
        slots: *const i32,
        positions: *const i32,
    ) -> Result<(), String> {
        let fp8_kv = state.dtype == crate::KvDtype::Fp8;
        cuda("sparse ", 
            "cache write",
            nemochonk::sparse_cache_write(
                stream,
                self.k.as_ptr(),
                self.v.as_ptr(),
                self.index_rows.as_ptr(),
                state.kv,
                state.k,
                state.v,
                state.indexer,
                slots,
                positions,
                rows,
                slot0,
                pos0,
                state.kv_slot_bytes,
                state.index_slot_bytes,
                fp8_kv,
            ),
        )
    }

    /// Score and select for a contiguous prefill chunk in row batches: the
    /// tensor-core prefill scorer writes scores/tmax, then the threshold
    /// selector picks each row's positions.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_prefill(
        &self,
        stream: &Stream,
        state: SparseStateView,
        slot: usize,
        offset: usize,
        rows: usize,
    ) -> Result<(), String> {
        let topk = self.topk;
        let mut b0 = 0usize;
        let mut pos_host = vec![0i32; self.batch_rows];
        while b0 < rows {
            let n = (rows - b0).min(self.batch_rows);
            for i in 0..n {
                pos_host[i] = (offset + b0 + i) as i32;
            }
            self.positions.copy_from_host(&pos_host[..n]).map_err(|e| e.to_string())?;
            let max_vis = offset + b0 + n;
            let ntiles = max_vis.div_ceil(64).max(1);
            let ntile_max = self.ntile_max;
            let q = unsafe { (self.q_fp8.as_ptr() as *const u8).add(b0 * 512) };
            let sw = unsafe { (self.scaled_w.as_ptr() as *const f32).add(b0 * 4) };
            let pos0 = offset + b0;
            let n_tiles_vis = max_vis.div_ceil(SCORE_TILE).max(1);
            let qblock_rows = 32;
            let qblocks = n.div_ceil(qblock_rows);
            let align16 = |x: usize| (x + 15) & !15;
            let off_surv_cnt = align16(n * topk * 4);
            let off_union_cnt = align16(off_surv_cnt + n * 4);
            let off_union_tiles = align16(off_union_cnt + qblocks * 4);
            let off_union_masks = align16(off_union_tiles + qblocks * n_tiles_vis * 4);
            let union_needed = off_union_masks + qblocks * n_tiles_vis * 8;
            let out = unsafe { (self.selected.as_ptr() as *mut i32).add(b0 * topk) };
            // Lossless tmax-only + union-MMA rescore: avoids dense score writes at
            // long context (>= 192k), where the union of surviving 8-key tiles is a
            // small fraction of the sequence.
            if max_vis > 196608 && topk == 2048 && union_needed <= self.union_ws.bytes() {
                let ubase = self.union_ws.as_ptr() as *mut u8;
                let surv_tiles = ubase as *mut i32;
                let surv_cnt = unsafe { ubase.add(off_surv_cnt) as *mut i32 };
                let union_cnt = unsafe { ubase.add(off_union_cnt) as *mut i32 };
                let union_tiles = unsafe { ubase.add(off_union_tiles) as *mut i32 };
                let union_masks = unsafe { ubase.add(off_union_masks) as *mut c_void };
                cuda(
                    "sparse ",
                    "score prefill tmax",
                    nemochonk::score_prefill_tmax(
                        stream,
                        q.cast(),
                        sw,
                        state.indexer,
                        state.index_slot_bytes,
                        slot,
                        pos0,
                        n,
                        max_vis,
                        ntiles,
                        self.tmax.as_ptr().cast(),
                        ntile_max,
                    ),
                )?;
                cuda(
                    "sparse ",
                    "select surv tiles",
                    nemochonk::select_surv_tiles(
                        stream,
                        self.tmax.as_ptr().cast(),
                        self.positions.as_ptr().cast(),
                        surv_tiles,
                        surv_cnt,
                        n,
                        ntile_max,
                        topk,
                        SCORE_TILE,
                    ),
                )?;
                cuda(
                    "sparse ",
                    "build union tiles",
                    nemochonk::build_union_tiles(
                        stream,
                        surv_tiles,
                        surv_cnt,
                        union_tiles,
                        union_masks,
                        union_cnt,
                        n,
                        topk,
                        n_tiles_vis,
                        qblock_rows,
                    ),
                )?;
                cuda(
                    "sparse ",
                    "rescore union",
                    nemochonk::rescore_union(
                        stream,
                        q.cast(),
                        sw,
                        state.indexer,
                        state.index_slot_bytes,
                        slot,
                        pos0,
                        n,
                        max_vis,
                        union_tiles,
                        union_masks,
                        union_cnt,
                        n_tiles_vis,
                        self.scores.as_ptr().cast(),
                        self.max_len,
                    ),
                )?;
                cuda(
                    "sparse ",
                    "select prefill from surv",
                    nemochonk::select_rows_from_surv(
                        stream,
                        self.scores.as_ptr().cast(),
                        surv_tiles,
                        surv_cnt,
                        self.positions.as_ptr().cast(),
                        out,
                        n,
                        self.max_len,
                        topk,
                        topk,
                        SCORE_TILE,
                    ),
                )?;
            } else {
                if max_vis > topk {
                    cuda("sparse ", 
                        "score prefill",
                        nemochonk::score_prefill(
                            stream,
                            q.cast(),
                            sw,
                            state.indexer,
                            state.index_slot_bytes,
                            slot,
                            pos0,
                            n,
                            max_vis,
                            ntiles,
                            self.scores.as_ptr().cast(),
                            self.tmax.as_ptr().cast(),
                            self.max_len,
                            ntile_max,
                        ),
                    )?;
                }
                cuda("sparse ", 
                    "select prefill",
                    nemochonk::select_rows(
                        stream,
                        self.scores.as_ptr().cast(),
                        self.tmax.as_ptr().cast(),
                        self.positions.as_ptr().cast(),
                        out,
                        n,
                        self.max_len,
                        ntile_max,
                        topk,
                        topk,
                        SCORE_TILE,
                    ),
                )?;
            }
            b0 += n;
        }
        Ok(())
    }

    /// Score and select a decode batch: per-row q over `positions[row]+1`
    /// visible positions from its slot's indexer cache.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_decode(
        &self,
        stream: &Stream,
        state: SparseStateView,
        rows: usize,
        slots: *const i32,
        positions: *const i32,
        max_vis: usize,
    ) -> Result<(), String> {
        assert!(rows >= 1 && rows <= self.capacity.min(16));
        if max_vis > self.topk {
            cuda("sparse ", 
                "score decode",
                nemochonk::score_decode(
                    stream,
                    self.q_fp8.as_ptr(),
                    self.scaled_w.as_ptr().cast(),
                    state.indexer,
                    state.index_slot_bytes,
                    slots,
                    positions,
                    std::ptr::null(),
                    0,
                    self.scores.as_ptr().cast(),
                    self.tmax.as_ptr().cast(),
                    self.max_len,
                    self.ntile_max,
                    rows,
                    self.topk,
                    max_vis,
                ),
            )?;
        }
        cuda("sparse ", 
            "select decode",
            nemochonk::select_rows(
                stream,
                self.scores.as_ptr().cast(),
                self.tmax.as_ptr().cast(),
                positions,
                self.selected.as_ptr().cast(),
                rows,
                self.max_len,
                self.ntile_max,
                self.topk,
                self.topk,
                SCORE_TILE,
            ),
        )
    }
    /// Upload the per-row ancestor masks for a tree verify.
    pub(crate) fn set_tree_masks(
        &self,
        _stream: &Stream,
        masks: &[i32],
    ) -> Result<(), String> {
        cuda("sparse ", "tree masks", self.tree_masks.copy_from_host(masks))
    }

    /// Short-context tree selection: contiguous prefix plus each row's
    /// ancestors, in ascending physical position order.
    pub(crate) fn select_decode_tree(
        &self,
        stream: &Stream,
        state: SparseStateView,
        rows: usize,
        slots: *const i32,
        positions: *const i32,
        base: usize,
        max_vis: usize,
    ) -> Result<(), String> {
        assert!(rows >= 1 && rows <= self.capacity.min(16));
        if base + rows <= self.topk {
            return cuda(
                "sparse ",
                "select decode tree",
                nemochonk::select_rows_tree(
                    stream,
                    self.selected.as_ptr().cast(),
                    self.tree_masks.as_ptr().cast(),
                    rows,
                    base,
                    self.topk,
                ),
            );
        }
        if base < self.topk {
            return Err(format!(
                "tree verify base {base} is inside the top-k boundary {}",
                self.topk
            ));
        }
        cuda("sparse ", 
            "score decode tree",
            nemochonk::score_decode(
                stream,
                self.q_fp8.as_ptr(),
                self.scaled_w.as_ptr().cast(),
                state.indexer,
                state.index_slot_bytes,
                slots,
                positions,
                self.tree_masks.as_ptr().cast(),
                base,
                self.scores.as_ptr().cast(),
                self.tmax.as_ptr().cast(),
                self.max_len,
                self.ntile_max,
                rows,
                self.topk,
                max_vis,
            ),
        )?;
        cuda("sparse ", 
            "select decode tree",
            nemochonk::select_rows(
                stream,
                self.scores.as_ptr().cast(),
                self.tmax.as_ptr().cast(),
                positions,
                self.selected.as_ptr().cast(),
                rows,
                self.max_len,
                self.ntile_max,
                self.topk,
                self.topk,
                SCORE_TILE,
            ),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_decode(
        &self,
        stream: &Stream,
        state: SparseStateView,
        rows: usize,
        slots: *const i32,
    ) -> Result<(), String> {
        let fp8 = state.dtype == crate::KvDtype::Fp8;
        cuda("sparse ", 
            "attention decode",
            nemochonk::attention_decode(
                stream,
                self.q.as_ptr(),
                state.kv,
                state.k,
                state.v,
                state.kv_slot_bytes,
                slots,
                self.selected.as_ptr().cast(),
                rows,
                self.topk,
                self.topk,
                fp8,
                self.decode_partial.as_ptr(),
                self.decode_ml.as_ptr(),
                self.attn.as_ptr(),
            ),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill(
        &self,
        stream: &Stream,
        store: &ModelStore,
        weights: &SparseWeights,
        state: SparseStateView,
        slot: usize,
        input: *const c_void,
        output: *mut c_void,
        offset: usize,
        rows: usize,
    ) -> Result<(), String> {
        self.prepare(
            stream,
            store,
            weights,
            state,
            input,
            rows,
            slot as i32,
            offset as i32,
            std::ptr::null(),
            std::ptr::null(),
            true,
        )?;
        self.select_prefill(stream, state, slot, offset, rows)?;
        self.finish_prefill(
            stream,
            store,
            weights,
            state,
            slot,
            self.selected.as_ptr().cast(),
            rows,
            output,
        )
    }

    /// Attention over an explicit selection (the layer uses its own; the
    /// check's negative control replaces it) followed by wo.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finish_prefill(
        &self,
        stream: &Stream,
        store: &ModelStore,
        weights: &SparseWeights,
        state: SparseStateView,
        slot: usize,
        selected: *const i32,
        rows: usize,
        output: *mut c_void,
    ) -> Result<(), String> {
        let fp8 = state.dtype == crate::KvDtype::Fp8;
        cuda("sparse ", 
            "attention prefill",
            nemochonk::attention_prefill(
                stream,
                self.q.as_ptr(),
                state.kv,
                state.k,
                state.v,
                state.kv_slot_bytes,
                slot,
                selected,
                rows,
                self.topk,
                fp8,
                self.union_ws.as_ptr(),
                self.attn.as_ptr(),
            ),
        )?;
        self.quantize(stream, self.attn.as_ptr(), rows, SELECTED_Q)?;
        self.fp8_linear(
            stream,
            store,
            weights.wo,
            weights.wo_s,
            output,
            rows,
            self.hidden,
            SELECTED_Q,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_impl(
        &self,
        stream: &Stream,
        store: &ModelStore,
        weights: &SparseWeights,
        state: SparseStateView,
        input: *const c_void,
        output: *mut c_void,
        rows: usize,
        slots: *const i32,
        positions: *const i32,
        base: usize,
        max_vis: usize,
        tree: bool,
    ) -> Result<(), String> {
        self.prepare(
            stream,
            store,
            weights,
            state,
            input,
            rows,
            0,
            0,
            slots,
            positions,
            false,
        )?;
        if tree {
            self.select_decode_tree(stream, state, rows, slots, positions, base, max_vis)?;
        } else {
            self.select_decode(stream, state, rows, slots, positions, max_vis)?;
        }
        self.attention_decode(stream, state, rows, slots)?;
        self.quantize(stream, self.attn.as_ptr(), rows, SELECTED_Q)?;
        self.fp8_linear(
            stream,
            store,
            weights.wo,
            weights.wo_s,
            output,
            rows,
            self.hidden,
            SELECTED_Q,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode(
        &self,
        stream: &Stream,
        store: &ModelStore,
        weights: &SparseWeights,
        state: SparseStateView,
        input: *const c_void,
        output: *mut c_void,
        rows: usize,
        slots: *const i32,
        positions: *const i32,
        max_vis: usize,
    ) -> Result<(), String> {
        self.decode_impl(
            stream, store, weights, state, input, output, rows, slots, positions, 0, max_vis,
            false,
        )
    }

    /// Decode tree verification: rows are written at physical positions
    /// `base + row` and each row selects only its ancestor mask.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_tree(
        &self,
        stream: &Stream,
        store: &ModelStore,
        weights: &SparseWeights,
        state: SparseStateView,
        input: *const c_void,
        output: *mut c_void,
        rows: usize,
        slots: *const i32,
        positions: *const i32,
        base: usize,
        max_vis: usize,
    ) -> Result<(), String> {
        if base + rows > self.topk && base < self.topk {
            return Err(format!(
                "tree verify base {base} is inside the top-k boundary {}",
                self.topk
            ));
        }
        self.decode_impl(
            stream, store, weights, state, input, output, rows, slots, positions, base, max_vis,
            true,
        )
    }
}
