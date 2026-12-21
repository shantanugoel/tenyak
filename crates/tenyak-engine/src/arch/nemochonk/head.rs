//! NemoChonk output head: BF16 weights, FP32 logits, computed only for the
//! requested hidden rows.

use std::cell::Cell;
use std::ffi::c_void;

use tenyak_cuda::bufspec::{BufRow, BufTable};
use tenyak_cuda::coded::CodedMat;
use tenyak_cuda::{inkling2, nemochonk, ops, DeviceBuf, Lt, Stream};
use tenyak_model::ModelStore;

/// Certified INT8 `lm_head` screen capacity per hidden row; mirrors
/// `ScreenCap` in `kernels/tenyak_nemochonk_screen.cu`.
pub(crate) const SCREEN_CAP: usize = 4096;
/// At most this many hidden rows are screened in one head call (the
/// speculative verify width); mirrors `ScreenRowsMax` in the screen kernel.
pub(crate) const SCREEN_ROWS_MAX: usize = crate::ROW_INVARIANT_MAX_T;

#[derive(Clone, Copy)]
pub(crate) struct HeadWeights {
    pub(crate) weight: usize,
    pub vocab: usize,
    pub hidden: usize,
}

impl HeadWeights {
    pub(crate) fn resolve(store: &ModelStore) -> Result<Self, String> {
        let t = store.require("output.weight")?;
        Ok(Self { weight: t.id, vocab: t.shape[0], hidden: t.shape[1] })
    }
}

pub(crate) struct HeadWorkspace {
    max_rows: usize,
    hidden: usize,
    vocab: usize,
    screen_rows: usize,
    indices: DeviceBuf,
    gathered: DeviceBuf,
    screen_q: DeviceBuf,
    screen_scale: DeviceBuf,
    screen_err: DeviceBuf,
    screen_l: DeviceBuf,
    screen_u: DeviceBuf,
    screen_l1: DeviceBuf,
    screen_block_max: DeviceBuf,
    screen_threshold: DeviceBuf,
    screen_counts: DeviceBuf,
    screen_cands: DeviceBuf,
    screen_clog: DeviceBuf,
    screen_ready: Cell<bool>,
}

impl HeadWorkspace {
    pub(crate) fn specs(max_rows: usize, hidden: usize, vocab: usize) -> BufTable {
        assert!(max_rows >= 1 && hidden.is_multiple_of(8) && vocab >= 1);
        let screen_rows = max_rows.min(SCREEN_ROWS_MAX);
        let nblocks = vocab.div_ceil(8).max(1);
        BufTable::from_rows(
            "nemochonk head",
            [
                BufRow::device("indices", max_rows * 4),
                BufRow::device("gathered", max_rows * hidden * 2),
                BufRow::device("screen_q", vocab * hidden),
                BufRow::device("screen_scale", vocab * 4),
                BufRow::device("screen_err", vocab * 4),
                BufRow::device("screen_l", screen_rows * vocab * 4),
                BufRow::device("screen_u", screen_rows * vocab * 4),
                BufRow::device("screen_l1", screen_rows * 4),
                BufRow::device("screen_block_max", screen_rows * nblocks * 4),
                BufRow::device("screen_threshold", screen_rows * 4),
                BufRow::device("screen_counts", screen_rows * 4),
                BufRow::device("screen_cands", screen_rows * SCREEN_CAP * 4),
                BufRow::device("screen_clog", screen_rows * SCREEN_CAP * 4),
            ],
        )
    }

    pub(crate) fn new(max_rows: usize, hidden: usize, vocab: usize) -> Result<Self, String> {
        let table = Self::specs(max_rows, hidden, vocab);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        macro_rules! alloc {
            ($name:literal) => {
                cur.alloc_device($name, None).map_err(|e| e.to_string())?
            };
        }
        let indices = alloc!("indices");
        let gathered = alloc!("gathered");
        let screen_q = alloc!("screen_q");
        let screen_scale = alloc!("screen_scale");
        let screen_err = alloc!("screen_err");
        let screen_l = alloc!("screen_l");
        let screen_u = alloc!("screen_u");
        let screen_l1 = alloc!("screen_l1");
        let screen_block_max = alloc!("screen_block_max");
        let screen_threshold = alloc!("screen_threshold");
        let screen_counts = alloc!("screen_counts");
        let screen_cands = alloc!("screen_cands");
        let screen_clog = alloc!("screen_clog");
        cur.finish().map_err(|e| e.to_string())?;
        Ok(Self {
            max_rows,
            hidden,
            vocab,
            screen_rows: max_rows.min(SCREEN_ROWS_MAX),
            indices,
            gathered,
            screen_q,
            screen_scale,
            screen_err,
            screen_l,
            screen_u,
            screen_l1,
            screen_block_max,
            screen_threshold,
            screen_counts,
            screen_cands,
            screen_clog,
            screen_ready: Cell::new(false),
        })
    }

    fn screen_eligible(&self, rows: usize) -> bool {
        self.vocab >= 3072
            && self.hidden >= 16
            && self.hidden.is_multiple_of(16)
            && rows >= 1
            && rows <= self.screen_rows
    }

    /// Run the certified screen and exact rescore.  `Ok(true)` means `out`
    /// holds the partial logits row (exact survivors, -inf elsewhere) and
    /// greedy selection is certified; `Ok(false)` asks for the full head.
    fn try_screen(
        &self,
        stream: &Stream,
        w: *const c_void,
        x: *const c_void,
        out: *mut f32,
        rows: usize,
    ) -> Result<bool, String> {
        if !self.screen_eligible(rows) {
            return Ok(false);
        }
        if !self.screen_ready.get() {
            nemochonk::head_screen_quantize(
                stream,
                w,
                self.screen_q.as_ptr(),
                self.screen_scale.as_ptr().cast::<f32>(),
                self.screen_err.as_ptr().cast::<f32>(),
                self.vocab,
                self.hidden,
            )
            .map_err(|e| format!("NemoChonk head screen quantize: CUDA error {e}"))?;
            self.screen_ready.set(true);
        }
        let nblocks = self.vocab.div_ceil(8).max(1);
        nemochonk::head_screen_l1(
            stream,
            x,
            self.screen_l1.as_ptr().cast::<f32>(),
            rows,
            self.hidden,
        )
        .map_err(|e| format!("NemoChonk head screen l1: CUDA error {e}"))?;
        nemochonk::head_screen_score(
            stream,
            x,

            self.screen_q.as_ptr(),
            self.screen_scale.as_ptr().cast::<f32>(),
            self.screen_err.as_ptr().cast::<f32>(),
            self.screen_l1.as_ptr().cast::<f32>(),
            self.screen_l.as_ptr().cast::<f32>(),
            self.screen_u.as_ptr().cast::<f32>(),
            self.screen_block_max.as_ptr().cast::<f32>(),
            rows,
            self.hidden,
            self.vocab,
            nblocks,
        )
        .map_err(|e| format!("NemoChonk head screen score: CUDA error {e}"))?;
        nemochonk::head_screen_threshold(
            stream,
            self.screen_block_max.as_ptr().cast::<f32>(),
            self.screen_threshold.as_ptr().cast::<f32>(),
            self.screen_counts.as_ptr().cast::<i32>(),
            rows,
            nblocks,
        )
        .map_err(|e| format!("NemoChonk head screen threshold: CUDA error {e}"))?;
        nemochonk::head_screen_select(
            stream,
            self.screen_u.as_ptr().cast::<f32>(),
            self.screen_threshold.as_ptr().cast::<f32>(),
            self.screen_cands.as_ptr().cast::<i32>(),
            self.screen_counts.as_ptr().cast::<i32>(),
            rows,
            self.vocab,
            SCREEN_CAP,
        )
        .map_err(|e| format!("NemoChonk head screen select: CUDA error {e}"))?;
        stream
            .sync()
            .map_err(|e| format!("NemoChonk head screen sync: CUDA error {e}"))?;
        let mut counts = vec![0i32; rows];
        self.screen_counts
            .copy_to_host(&mut counts)
            .map_err(|e| format!("NemoChonk head screen counts: CUDA error {e}"))?;
        let mut max_count = 0usize;
        for &c in &counts {
            let cu = c.max(0) as usize;
            if cu == 0 || cu > SCREEN_CAP {
                return Ok(false);
            }
            max_count = max_count.max(cu);
        }
        nemochonk::head_screen_rescore(
            stream,
            x,
            w,
            self.screen_cands.as_ptr().cast::<i32>(),
            self.screen_counts.as_ptr().cast::<i32>(),
            self.screen_clog.as_ptr().cast::<f32>(),
            rows,
            self.vocab,
            self.hidden,
            SCREEN_CAP,
            max_count,
        )
        .map_err(|e| format!("NemoChonk head screen rescore: CUDA error {e}"))?;
        nemochonk::head_screen_fill(stream, out, rows * self.vocab)
            .map_err(|e| format!("NemoChonk head screen fill: CUDA error {e}"))?;
        nemochonk::head_screen_scatter(
            stream,
            self.screen_cands.as_ptr().cast::<i32>(),
            self.screen_clog.as_ptr().cast::<f32>(),
            self.screen_counts.as_ptr().cast::<i32>(),
            out,
            rows,
            self.vocab,
            SCREEN_CAP,
            max_count,
        )
        .map_err(|e| format!("NemoChonk head screen scatter: CUDA error {e}"))?;
        Ok(true)
    }

    pub(crate) fn stage_rows(&self, rows: &[usize]) -> Result<(), String> {
        assert!(rows.len() <= self.max_rows);
        let idx: Vec<i32> = rows.iter().map(|&r| r as i32).collect();
        self.indices
            .copy_from_host(&idx)
            .map_err(|e| format!("NemoChonk head indices: {e}"))
    }

    pub(crate) fn project(
        &self,
        stream: &Stream,
        lt: &Lt,
        store: &ModelStore,
        weights: &HeadWeights,
        coded: Option<&CodedMat>,
        hidden: *const c_void,
        count: usize,
        out: *mut f32,
        greedy: bool,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        assert_eq!(weights.hidden, self.hidden);
        ops::gather_rows(
            stream,
            hidden,
            self.indices.as_ptr(),
            self.gathered.as_ptr(),
            count,
            self.hidden,
        )
        .map_err(|e| format!("NemoChonk head gather: CUDA error {e}"))?;
        let w = store
            .device_ptr(weights.weight)
            .map_err(|e| format!("NemoChonk head weight: {e}"))?;
        if greedy
            && count <= crate::ROW_INVARIANT_MAX_T
            && self.try_screen(stream, w, self.gathered.as_ptr(), out, count)?
        {
            return Ok(());
        }
        if count <= crate::ROW_INVARIANT_MAX_T {
            if let Some(cm) = coded {
                let ran = inkling2::lm_head_f32_coded(
                    stream,
                    self.gathered.as_ptr(),
                    cm,
                    out,
                    count,
                    weights.vocab,
                    self.hidden,
                    0.0,
                )
                .map_err(|e| format!("NemoChonk coded head: CUDA error {e}"))?;
                if ran {
                    return Ok(());
                }
            }
            inkling2::lm_head_f32_softcap(
                stream,
                self.gathered.as_ptr(),
                w,
                out,
                count,
                weights.vocab,
                self.hidden,
                0.0,
            )
            .map_err(|e| format!("NemoChonk head skinny: CUDA error {e}"))
        } else {
            lt.gemm_bf16_f32(
                stream,
                self.gathered.as_ptr(),
                w,
                out,
                count,
                weights.vocab,
                self.hidden,
            )
            .map_err(|e| format!("NemoChonk head GEMM: CUDA error {e}"))
        }
    }
}
