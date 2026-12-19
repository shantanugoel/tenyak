//! NemoChonk output head: BF16 weights, FP32 logits, computed only for the
//! requested hidden rows.

use std::ffi::c_void;

use tenyak_cuda::bufspec::{BufRow, BufTable};
use tenyak_cuda::inkling2;
use tenyak_cuda::{nemochonk, DeviceBuf, Lt, Stream};
use tenyak_model::ModelStore;

pub(crate) struct HeadWeights<'a> {
    pub(crate) store: &'a ModelStore,
    pub(crate) weight: usize,
    pub vocab: usize,
    pub hidden: usize,
}

impl<'a> HeadWeights<'a> {
    pub(crate) fn resolve(store: &'a ModelStore) -> Result<Self, String> {
        let t = store.require("output.weight")?;
        Ok(Self {
            store,
            weight: t.id,
            vocab: t.shape[0],
            hidden: t.shape[1],
        })
    }
}

pub(crate) struct HeadWorkspace {
    max_rows: usize,
    hidden: usize,
    indices: DeviceBuf,
    gathered: DeviceBuf,
}

impl HeadWorkspace {
    pub(crate) fn specs(max_rows: usize, hidden: usize) -> BufTable {
        assert!(max_rows >= 1 && hidden.is_multiple_of(8));
        BufTable::from_rows(
            "nemochonk head",
            [
                BufRow::device("indices", max_rows * 4),
                BufRow::device("gathered", max_rows * hidden * 2),
            ],
        )
    }

    pub(crate) fn new(max_rows: usize, hidden: usize) -> Result<Self, String> {
        let table = Self::specs(max_rows, hidden);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let indices = cur
            .alloc_device("indices", None)
            .map_err(|e| e.to_string())?;
        let gathered = cur
            .alloc_device("gathered", None)
            .map_err(|e| e.to_string())?;
        cur.finish().map_err(|e| e.to_string())?;
        Ok(Self {
            max_rows,
            hidden,
            indices,
            gathered,
        })
    }

    /// `out` receives `row_indices.len()` rows of `vocab` FP32 logits, in the
    /// order requested. Rows not listed are never read or computed.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn logits(
        &self,
        stream: &Stream,
        lt: &Lt,
        weights: &HeadWeights<'_>,
        hidden: *const c_void,
        hidden_rows: usize,
        row_indices: &[usize],
        out: *mut f32,
    ) -> Result<(), String> {
        if row_indices.is_empty() {
            return Ok(());
        }
        assert!(row_indices.len() <= self.max_rows);
        assert_eq!(weights.hidden, self.hidden);
        assert!(self.hidden.is_multiple_of(8));
        for &r in row_indices {
            assert!(r < hidden_rows);
        }
        self.stage_rows(row_indices)?;
        self.project(stream, lt, weights, hidden, row_indices.len(), out)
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
        weights: &HeadWeights<'_>,
        hidden: *const c_void,
        count: usize,
        out: *mut f32,
    ) -> Result<(), String> {
        nemochonk::gather_rows(
            stream,
            hidden,
            self.indices.as_ptr() as *const i32,
            self.gathered.as_ptr(),
            count,
            self.hidden,
        )
        .map_err(|e| format!("NemoChonk head gather: CUDA error {e}"))?;
        let w = weights
            .store
            .device_ptr(weights.weight)
            .map_err(|e| format!("NemoChonk head weight: {e}"))?;
        if count <= crate::ROW_INVARIANT_MAX_T {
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
