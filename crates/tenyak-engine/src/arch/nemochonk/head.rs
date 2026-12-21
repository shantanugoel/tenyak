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

/// Optional certified INT8 output-head screen workspace.  Allocated only when
/// the memory planner keeps the screen; the ordinary head works without it.
pub(crate) struct ScreenWorkspace {
    max_rows: usize,
    hidden: usize,
    vocab: usize,
    screen_rows: usize,
    q: DeviceBuf,
    scale: DeviceBuf,
    err: DeviceBuf,
    u: DeviceBuf,
    l1: DeviceBuf,
    block_max: DeviceBuf,
    threshold: DeviceBuf,
    counts: DeviceBuf,
    cands: DeviceBuf,
    ready: Cell<bool>,
}

impl ScreenWorkspace {
    pub(crate) fn supported(hidden: usize, vocab: usize) -> bool {
        vocab >= 3072 && hidden >= 16 && hidden.is_multiple_of(16)
    }

    pub(crate) fn specs(max_rows: usize, hidden: usize, vocab: usize) -> BufTable {
        assert!(max_rows >= 1 && hidden.is_multiple_of(8) && vocab >= 1);
        assert!(Self::supported(hidden, vocab));
        let screen_rows = max_rows.min(SCREEN_ROWS_MAX);
        let nblocks = vocab.div_ceil(8).max(1);
        BufTable::from_rows(
            "nemochonk head screen",
            [
                BufRow::device("screen_q", vocab * hidden),
                BufRow::device("screen_scale", vocab * 4),
                BufRow::device("screen_err", vocab * 4),
                BufRow::device("screen_u", screen_rows * vocab * 4),
                BufRow::device("screen_l1", screen_rows * 4),
                BufRow::device("screen_block_max", screen_rows * nblocks * 4),
                BufRow::device("screen_threshold", screen_rows * 4),
                BufRow::device("screen_counts", screen_rows * 4),
                BufRow::device("screen_cands", screen_rows * SCREEN_CAP * 4),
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
        let q = alloc!("screen_q");
        let scale = alloc!("screen_scale");
        let err = alloc!("screen_err");
        let u = alloc!("screen_u");
        let l1 = alloc!("screen_l1");
        let block_max = alloc!("screen_block_max");
        let threshold = alloc!("screen_threshold");
        let counts = alloc!("screen_counts");
        let cands = alloc!("screen_cands");
        cur.finish().map_err(|e| e.to_string())?;
        Ok(Self {
            max_rows,
            hidden,
            vocab,
            screen_rows: max_rows.min(SCREEN_ROWS_MAX),
            q,
            scale,
            err,
            u,
            l1,
            block_max,
            threshold,
            counts,
            cands,
            ready: Cell::new(false),
        })
    }

    fn eligible(&self, rows: usize) -> bool {
        rows >= 1 && rows <= self.screen_rows && rows <= self.max_rows
    }

    /// Run the certified screen and exact rescore. `Ok(true)` means `out`
    /// holds the exact survivors and -inf elsewhere; `Ok(false)` asks for the
    /// ordinary full head.
    fn try_screen(
        &self,
        stream: &Stream,
        w: *const c_void,
        x: *const c_void,
        out: *mut f32,
        rows: usize,
    ) -> Result<bool, String> {
        if !self.eligible(rows) {
            return Ok(false);
        }
        if !self.ready.get() {
            nemochonk::head_screen_quantize(
                stream,
                w,
                self.q.as_ptr(),
                self.scale.as_ptr().cast::<f32>(),
                self.err.as_ptr().cast::<f32>(),
                self.vocab,
                self.hidden,
            )
            .map_err(|e| format!("NemoChonk head screen quantize: CUDA error {e}"))?;
            self.ready.set(true);
        }
        let nblocks = self.vocab.div_ceil(8).max(1);
        nemochonk::head_screen_l1(stream, x, self.l1.as_ptr().cast::<f32>(), rows, self.hidden)
            .map_err(|e| format!("NemoChonk head screen l1: CUDA error {e}"))?;
        nemochonk::head_screen_score(
            stream,
            x,
            self.q.as_ptr(),
            self.scale.as_ptr().cast::<f32>(),
            self.err.as_ptr().cast::<f32>(),
            self.l1.as_ptr().cast::<f32>(),
            self.u.as_ptr().cast::<f32>(),
            self.block_max.as_ptr().cast::<f32>(),
            rows,
            self.hidden,
            self.vocab,
            nblocks,
        )
        .map_err(|e| format!("NemoChonk head screen score: CUDA error {e}"))?;
        nemochonk::head_screen_threshold(
            stream,
            self.block_max.as_ptr().cast::<f32>(),
            self.threshold.as_ptr().cast::<f32>(),
            self.counts.as_ptr().cast::<i32>(),
            rows,
            nblocks,
        )
        .map_err(|e| format!("NemoChonk head screen threshold: CUDA error {e}"))?;
        nemochonk::head_screen_select(
            stream,
            self.u.as_ptr().cast::<f32>(),
            self.threshold.as_ptr().cast::<f32>(),
            self.cands.as_ptr().cast::<i32>(),
            self.counts.as_ptr().cast::<i32>(),
            rows,
            self.vocab,
            SCREEN_CAP,
        )
        .map_err(|e| format!("NemoChonk head screen select: CUDA error {e}"))?;
        stream
            .sync()
            .map_err(|e| format!("NemoChonk head screen sync: CUDA error {e}"))?;
        let mut counts = vec![0i32; rows];
        self.counts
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
        nemochonk::head_screen_fill(stream, out, rows * self.vocab)
            .map_err(|e| format!("NemoChonk head screen fill: CUDA error {e}"))?;
        nemochonk::head_screen_rescore(
            stream,
            x,
            w,
            self.cands.as_ptr().cast::<i32>(),
            self.counts.as_ptr().cast::<i32>(),
            out,
            rows,
            self.vocab,
            self.hidden,
            SCREEN_CAP,
            max_count,
        )
        .map_err(|e| format!("NemoChonk head screen rescore: CUDA error {e}"))?;
        Ok(true)
    }
}

pub(crate) struct HeadWorkspace {
    max_rows: usize,
    hidden: usize,
    indices: DeviceBuf,
    gathered: DeviceBuf,
    screen: Option<ScreenWorkspace>,
}

impl HeadWorkspace {
    pub(crate) fn specs(max_rows: usize, hidden: usize, vocab: usize) -> BufTable {
        assert!(max_rows >= 1 && hidden.is_multiple_of(8) && vocab >= 1);
        BufTable::from_rows(
            "nemochonk head",
            [
                BufRow::device("indices", max_rows * 4),
                BufRow::device("gathered", max_rows * hidden * 2),
            ],
        )
    }

    pub(crate) fn new(
        max_rows: usize,
        hidden: usize,
        vocab: usize,
        screen: bool,
    ) -> Result<Self, String> {
        let table = Self::specs(max_rows, hidden, vocab);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let indices = cur.alloc_device("indices", None).map_err(|e| e.to_string())?;
        let gathered = cur.alloc_device("gathered", None).map_err(|e| e.to_string())?;
        cur.finish().map_err(|e| e.to_string())?;
        let screen = (screen && ScreenWorkspace::supported(hidden, vocab))
            .then(|| ScreenWorkspace::new(max_rows, hidden, vocab))
            .transpose()?;
        Ok(Self { max_rows, hidden, indices, gathered, screen })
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
        if greedy && count <= crate::ROW_INVARIANT_MAX_T {
            if let Some(screen) = &self.screen {
                if screen.try_screen(stream, w, self.gathered.as_ptr(), out, count)? {
                    return Ok(());
                }
            }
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
