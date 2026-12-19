//! NemoChonk sparse layers: FP8 projections, indexer/KV cache rows, exact
//! selection and attention over the selected rows.

use std::ffi::c_void;

use tenyak_cuda::bufspec::{BufRow, BufTable};
use tenyak_cuda::{kernels, nemochonk, DeviceBuf, Lt, Stream};
use tenyak_model::nemochonk::NemoConfig as C;
use tenyak_model::ModelStore;

use super::state::SparseLayerView;

pub(crate) const DECODE_TILE: usize = 8;
pub(crate) const PREFILL_TILE: usize = 8;

pub(crate) struct SparseWeights<'a> {
    pub(crate) store: &'a ModelStore,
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

impl<'a> SparseWeights<'a> {
    pub(crate) fn resolve(store: &'a ModelStore, layer: usize, _cfg: &C) -> Result<Self, String> {
        let id = |name: &str| {
            store
                .require(&format!("layers.{layer}.attention.{name}"))
                .map(|t| t.id)
        };
        Ok(Self {
            store,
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
    pub(crate) ntile_dec: usize,
    pub(crate) ntile_pre: usize,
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
    pub(crate) q_scale: DeviceBuf,
    pub(crate) scaled_w: DeviceBuf,
    pub(crate) index_rows: DeviceBuf,
    pub(crate) scores: DeviceBuf,
    pub(crate) tmax: DeviceBuf,
    pub(crate) selected: DeviceBuf,
    pub(crate) positions: DeviceBuf,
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
        let ntile_dec = max_len.div_ceil(DECODE_TILE).max(1);
        let per_row = max_len * 4 + ntile_dec * 4;
        let batch_rows = (score_bytes / per_row).clamp(1, capacity).max(capacity.min(16));
        let decode_rows = capacity.min(16);
        let decode_chunks = topk.div_ceil(64).max(1);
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
                BufRow::device("q_scale", capacity * 4 * 4),
                BufRow::device("scaled_w", capacity * 4 * 4),
                BufRow::device("index_rows", capacity * 132),
                BufRow::device("scores", batch_rows * max_len * 4),
                BufRow::device("tmax", batch_rows * ntile_dec * 4),
                BufRow::device("selected", capacity * topk * 4),
                BufRow::device("positions", capacity.max(decode_rows) * 4),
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
        let q_scale = alloc!("q_scale");
        let scaled_w = alloc!("scaled_w");
        let index_rows = alloc!("index_rows");
        let scores = alloc!("scores");
        let tmax = alloc!("tmax");
        let selected = alloc!("selected");
        let positions = alloc!("positions");
        let decode_partial = alloc!("decode_partial");
        let decode_ml = alloc!("decode_ml");
        cur.finish().map_err(|e| e.to_string())?;
        let ntile_dec = max_len.div_ceil(DECODE_TILE).max(1);
        let ntile_pre = max_len.div_ceil(PREFILL_TILE).max(1);
        let per_row = max_len * 4 + ntile_dec * 4;
        let batch_rows = (score_bytes / per_row).clamp(1, capacity).max(capacity.min(16));
        Ok(Self {
            capacity,
            hidden,
            max_len,
            topk,
            batch_rows,
            ntile_dec,
            ntile_pre,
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
            q_scale,
            scaled_w,
            index_rows,
            scores,
            tmax,
            selected,
            positions,
            decode_partial,
            decode_ml,
        })
    }

    fn cuda<T>(op: &'static str, r: tenyak_cuda::CudaResult<T>) -> Result<T, String> {
        r.map_err(|e| format!("NemoChonk sparse {op}: CUDA error {e}"))
    }

    fn w(weights: &SparseWeights<'_>, id: usize) -> Result<*mut c_void, String> {
        weights.store.device_ptr(id)
    }

    fn quantize(&self, stream: &Stream, input: *const c_void, rows: usize, cols: usize) -> Result<(), String> {
        Self::cuda(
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
        lt: Option<&Lt>,
        weights: &SparseWeights<'_>,
        w: usize,
        w_s: usize,
        out: *mut c_void,
        rows: usize,
        n: usize,
        k: usize,
        prefill: bool,
    ) -> Result<(), String> {
        let wq = Self::w(weights, w)?;
        let ws = Self::w(weights, w_s)?;
        match (prefill, rows <= crate::ROW_INVARIANT_MAX_T) {
            (false, _) | (true, true) => Self::cuda(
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
                    false,
                ),
            ),
            (true, false) => {
                let _ = lt;
                Self::cuda(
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
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn fp8_linear_kahan(
        &self,
        stream: &Stream,
        weights: &SparseWeights<'_>,
        w: usize,
        w_s: usize,
        out: *mut c_void,
        rows: usize,
        n: usize,
        k: usize,
    ) -> Result<(), String> {
        Self::cuda(
            "fp8 linear kahan",
            nemochonk::fp8_linear_kahan(
                stream,
                self.quant_q.as_ptr(),
                self.quant_s.as_ptr(),
                Self::w(weights, w)?,
                Self::w(weights, w_s)?,
                out,
                rows,
                n,
                k,
            ),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn bf16_linear(
        &self,
        stream: &Stream,
        lt: &Lt,
        weights: &SparseWeights<'_>,
        w: usize,
        input: *const c_void,
        out: *mut c_void,
        rows: usize,
        n: usize,
        k: usize,
        prefill: bool,
    ) -> Result<(), String> {
        let _ = lt;
        let ww = Self::w(weights, w)?;
        if prefill && rows > crate::ROW_INVARIANT_MAX_T {
            Self::cuda(
                "bf16 linear prefill",
                nemochonk::bf16_linear_kahan(stream, input, ww, out, rows, n, k),
            )
        } else {
            Self::cuda(
                "bf16 linear decode",
                kernels::skinny_gemm(stream, input, ww, out, rows, n, k),
            )
        }
    }

    /// Projections and cache writes for a prefill chunk (one slot) or a decode
    /// batch (per-row slots/positions). Leaves q_fp8, scaled_w, index_rows and
    /// caches ready for scoring.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare(
        &self,
        stream: &Stream,
        lt: &Lt,
        weights: &SparseWeights<'_>,
        state: SparseLayerView,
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
        self.fp8_linear(stream, Some(lt), weights, weights.wq, weights.wq_s, q, rows, 4096, h, prefill)?;
        self.fp8_linear(stream, Some(lt), weights, weights.wk, weights.wk_s, k, rows, 256, h, prefill)?;
        self.fp8_linear(stream, Some(lt), weights, weights.wv, weights.wv_s, v, rows, 256, h, prefill)?;

        // Indexer: LayerNorm then wq_b (FP8), and [wk; weights_proj] in bf16.
        let w = |id| Self::w(weights, id);
        Self::cuda(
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
        self.fp8_linear_kahan(
            stream,
            weights,
            weights.wq_b,
            weights.wq_b_s,
            self.q_lin.as_ptr(),
            rows,
            512,
            h,
        )?;
        self.bf16_linear(stream, lt, weights, weights.kw, input, self.kw_lin.as_ptr(), rows, 132, h, prefill)?;
        Self::cuda(
            "indexer prep",
            nemochonk::indexer_prep(
                stream,
                self.q_lin.as_ptr(),
                self.kw_lin.as_ptr(),
                w(weights.k_norm)?,
                w(weights.k_norm_b)?,
                self.q_fp8.as_ptr(),
                self.q_scale.as_ptr(),
                self.scaled_w.as_ptr(),
                self.index_rows.as_ptr(),
                rows,
            ),
        )?;
        let fp8_kv = state.dtype == crate::KvDtype::Fp8;
        Self::cuda(
            "cache write",
            nemochonk::sparse_cache_write(
                stream,
                k,
                v,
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
        )?;
        Ok(())
    }

    /// Score and select for a contiguous prefill chunk in row batches. Uses
    /// the tile-max threshold path; the final MMA scorer replaces the scorer
    /// call but keeps the same score/tmax layout.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn select_prefill(
        &self,
        stream: &Stream,
        state: SparseLayerView,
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
            let ntile_max = self.ntile_pre;
            let qblocks = n.div_ceil(64);
            let nchunks = (96usize.div_ceil(qblocks)).clamp(1, ntiles);
            let chunk_tiles = ntiles.div_ceil(nchunks);
            let q = unsafe { (self.q_fp8.as_ptr() as *const u8).add(b0 * 512) };
            let sw = unsafe { (self.scaled_w.as_ptr() as *const f32).add(b0 * 4) };
            if max_vis > topk {
                Self::cuda(
                    "score prefill",
                    nemochonk::score_prefill(
                        stream,
                        q.cast(),
                        sw,
                        state.indexer,
                        state.index_slot_bytes,
                        slot,
                        offset + b0,
                        n,
                        max_vis,
                        ntiles,
                        chunk_tiles,
                        self.scores.as_ptr().cast(),
                        self.tmax.as_ptr().cast(),
                        self.max_len,
                        ntile_max,
                    ),
                )?;
            }
            let out = unsafe { (self.selected.as_ptr() as *mut i32).add(b0 * topk) };
            Self::cuda(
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
                    PREFILL_TILE,
                ),
            )?;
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
        state: SparseLayerView,
        rows: usize,
        slots: *const i32,
        positions: *const i32,
        max_vis: usize,
    ) -> Result<(), String> {
        assert!(rows >= 1 && rows <= self.capacity.min(16));
        if max_vis > self.topk {
            Self::cuda(
                "score decode",
                nemochonk::score_decode(
                    stream,
                    self.q_fp8.as_ptr(),
                    self.scaled_w.as_ptr().cast(),
                    state.indexer,
                    state.index_slot_bytes,
                    slots,
                    positions,
                    self.scores.as_ptr().cast(),
                    self.tmax.as_ptr().cast(),
                    self.max_len,
                    self.ntile_dec,
                    rows,
                    self.topk,
                    max_vis,
                ),
            )?;
        }
        Self::cuda(
            "select decode",
            nemochonk::select_rows(
                stream,
                self.scores.as_ptr().cast(),
                self.tmax.as_ptr().cast(),
                positions,
                self.selected.as_ptr().cast(),
                rows,
                self.max_len,
                self.ntile_dec,
                self.topk,
                self.topk,
                DECODE_TILE,
            ),
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention_decode(
        &self,
        stream: &Stream,
        state: SparseLayerView,
        rows: usize,
        slots: *const i32,
    ) -> Result<(), String> {
        let fp8 = state.dtype == crate::KvDtype::Fp8;
        Self::cuda(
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
        lt: &Lt,
        weights: &SparseWeights<'_>,
        state: SparseLayerView,
        slot: usize,
        input: *const c_void,
        output: *mut c_void,
        offset: usize,
        rows: usize,
    ) -> Result<(), String> {
        self.prepare(
            stream,
            lt,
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
            lt,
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
        lt: &Lt,
        weights: &SparseWeights<'_>,
        state: SparseLayerView,
        slot: usize,
        selected: *const i32,
        rows: usize,
        output: *mut c_void,
    ) -> Result<(), String> {
        let fp8 = state.dtype == crate::KvDtype::Fp8;
        Self::cuda(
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
                self.topk,
                fp8,
                self.attn.as_ptr(),
            ),
        )?;
        self.quantize(stream, self.attn.as_ptr(), rows, SELECTED_Q)?;
        self.fp8_linear(
            stream,
            Some(lt),
            weights,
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
    pub(crate) fn decode(
        &self,
        stream: &Stream,
        lt: &Lt,
        weights: &SparseWeights<'_>,
        state: SparseLayerView,
        input: *const c_void,
        output: *mut c_void,
        rows: usize,
        slots: *const i32,
        positions: *const i32,
        max_vis: usize,
    ) -> Result<(), String> {
        self.prepare(
            stream,
            lt,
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
        self.select_decode(stream, state, rows, slots, positions, max_vis)?;
        self.attention_decode(stream, state, rows, slots)?;
        self.quantize(stream, self.attn.as_ptr(), rows, SELECTED_Q)?;
        self.fp8_linear(
            stream,
            Some(lt),
            weights,
            weights.wo,
            weights.wo_s,
            output,
            rows,
            self.hidden,
            SELECTED_Q,
            false,
        )
    }

}
