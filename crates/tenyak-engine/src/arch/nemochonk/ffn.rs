//! NemoChonk dense and shared experts: MXFP8 inputs, FP8 weights, clamped
//! squared-ReLU activation between the two projections.

use std::ffi::c_void;

use tenyak_cuda::bufspec::{BufRow, BufTable};
use tenyak_cuda::{nemochonk, DeviceBuf, Stream};
use tenyak_model::ModelStore;

pub(crate) struct FfnWeights<'a> {
    pub(crate) store: &'a ModelStore,
    pub(crate) w1: usize,
    pub(crate) w1_scale: usize,
    pub(crate) w2: usize,
    pub(crate) w2_scale: usize,
    pub hidden: usize,
    pub inter: usize,
}

impl<'a> FfnWeights<'a> {
    pub(crate) fn resolve(store: &'a ModelStore, prefix: &str) -> Result<Self, String> {
        let id = |name: &str| {
            store
                .require(&format!("{prefix}.{name}"))
                .map(|t| t.id)
        };
        let (w1, w1_scale) = (id("w1.weight")?, id("w1.weight_scale")?);
        let (w2, w2_scale) = (id("w2.weight")?, id("w2.weight_scale")?);
        let inter = store.require(&format!("{prefix}.w1.weight"))?.shape[0];
        let hidden = store.require(&format!("{prefix}.w1.weight"))?.shape[1];
        Ok(Self {
            store,
            w1,
            w1_scale,
            w2,
            w2_scale,
            hidden,
            inter,
        })
    }
}


#[derive(Clone, Copy)]
pub(crate) struct FfnWeightIds {
    pub(crate) w1: usize,
    pub(crate) w1_scale: usize,
    pub(crate) w2: usize,
    pub(crate) w2_scale: usize,
    pub(crate) hidden: usize,
    pub(crate) inter: usize,
}

impl FfnWeights<'_> {
    pub(crate) fn ids(&self) -> FfnWeightIds {
        FfnWeightIds {
            w1: self.w1,
            w1_scale: self.w1_scale,
            w2: self.w2,
            w2_scale: self.w2_scale,
            hidden: self.hidden,
            inter: self.inter,
        }
    }
}

impl FfnWeightIds {
    pub(crate) fn bind<'a>(&self, store: &'a ModelStore) -> FfnWeights<'a> {
        FfnWeights {
            store,
            w1: self.w1,
            w1_scale: self.w1_scale,
            w2: self.w2,
            w2_scale: self.w2_scale,
            hidden: self.hidden,
            inter: self.inter,
        }
    }
}

pub(crate) struct FfnWorkspace {
    pub(crate) capacity: usize,
    pub(crate) hidden: usize,
    pub(crate) inter_cap: usize,
    pub(crate) q_in: DeviceBuf,
    pub(crate) s_in: DeviceBuf,
    pub(crate) h1: DeviceBuf,
    pub(crate) q_act: DeviceBuf,
    pub(crate) s_act: DeviceBuf,
}

impl FfnWorkspace {
    pub(crate) fn specs(capacity: usize, hidden: usize, inter_cap: usize) -> BufTable {
        assert!(capacity >= 1 && hidden.is_multiple_of(128) && inter_cap.is_multiple_of(128));
        BufTable::from_rows(
            "nemochonk FFN",
            [
                BufRow::device("q_in", capacity * hidden),
                BufRow::device("s_in", capacity * (hidden / 32)),
                BufRow::device("h1", capacity * inter_cap * 2),
                BufRow::device("q_act", capacity * inter_cap),
                BufRow::device("s_act", capacity * (inter_cap / 32)),
            ],
        )
    }

    pub(crate) fn new(capacity: usize, hidden: usize, inter_cap: usize) -> Result<Self, String> {
        let table = Self::specs(capacity, hidden, inter_cap);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let q_in = cur.alloc_device("q_in", None).map_err(|e| e.to_string())?;
        let s_in = cur.alloc_device("s_in", None).map_err(|e| e.to_string())?;
        let h1 = cur.alloc_device("h1", None).map_err(|e| e.to_string())?;
        let q_act = cur.alloc_device("q_act", None).map_err(|e| e.to_string())?;
        let s_act = cur.alloc_device("s_act", None).map_err(|e| e.to_string())?;
        cur.finish().map_err(|e| e.to_string())?;
        Ok(Self {
            capacity,
            hidden,
            inter_cap,
            q_in,
            s_in,
            h1,
            q_act,
            s_act,
        })
    }

    fn cuda<T>(op: &'static str, result: tenyak_cuda::CudaResult<T>) -> Result<T, String> {
        result.map_err(|e| format!("NemoChonk FFN {op}: CUDA error {e}"))
    }

    fn check(&self, weights: &FfnWeights<'_>, rows: usize, max_rows: usize) {
        assert!(self.capacity >= max_rows);
        assert!(rows >= 1 && rows <= max_rows);
        assert_eq!(weights.hidden, self.hidden);
        assert!(weights.inter <= self.inter_cap);
        assert!(weights.hidden.is_multiple_of(128) && weights.inter.is_multiple_of(128));
    }

    fn w(weights: &FfnWeights<'_>, id: usize) -> Result<*mut c_void, String> {
        weights.store.device_ptr(id)
    }

    pub(crate) fn decode(
        &self,
        stream: &Stream,
        weights: &FfnWeights<'_>,
        input: *const c_void,
        output: *mut c_void,
        rows: usize,
    ) -> Result<(), String> {
        self.check(weights, rows, self.capacity.min(crate::ROW_INVARIANT_MAX_T));
        let (hidden, inter) = (weights.hidden, weights.inter);
        Self::cuda(
            "decode quantize",
            nemochonk::mxfp8_quant(stream, input, self.q_in.as_ptr(), self.s_in.as_ptr(), rows, hidden),
        )?;
        Self::cuda(
            "decode w1",
            nemochonk::fp8_linear_decode(
                stream,
                self.q_in.as_ptr(),
                self.s_in.as_ptr(),
                Self::w(weights, weights.w1)?,
                Self::w(weights, weights.w1_scale)?,
                self.h1.as_ptr(),
                rows,
                inter,
                hidden,
            ),
        )?;
        Self::cuda(
            "decode activation",
            nemochonk::act_quant(
                stream,
                self.h1.as_ptr(),
                self.q_act.as_ptr(),
                self.s_act.as_ptr(),
                rows,
                inter,
            ),
        )?;
        Self::cuda(
            "decode w2",
            nemochonk::fp8_linear_decode(
                stream,
                self.q_act.as_ptr(),
                self.s_act.as_ptr(),
                Self::w(weights, weights.w2)?,
                Self::w(weights, weights.w2_scale)?,
                output,
                rows,
                hidden,
                inter,
            ),
        )
    }

    pub(crate) fn prefill(
        &self,
        stream: &Stream,
        weights: &FfnWeights<'_>,
        input: *const c_void,
        output: *mut c_void,
        rows: usize,
    ) -> Result<(), String> {
        self.check(weights, rows, self.capacity);
        let (hidden, inter) = (weights.hidden, weights.inter);
        Self::cuda(
            "prefill quantize",
            nemochonk::mxfp8_quant(stream, input, self.q_in.as_ptr(), self.s_in.as_ptr(), rows, hidden),
        )?;
        let gemm = |xq: *const c_void,
                    xs: *const c_void,
                    wq: *const c_void,
                    ws: *const c_void,
                    out: *mut c_void,
                    n: usize,
                    k: usize,
                    op: &'static str| {
            nemochonk::fp8_prefill_gemm(stream, xq, xs, wq, ws, out, rows, n, k)
                .map_err(|e| format!("NemoChonk FFN prefill {op}: CUDA error {e}"))
        };
        // w1: [rows, hidden] x w1 [inter, hidden]^T -> [rows, inter] bf16.
        gemm(
            self.q_in.as_ptr(),
            self.s_in.as_ptr(),
            Self::w(weights, weights.w1)?,
            Self::w(weights, weights.w1_scale)?,
            self.h1.as_ptr(),
            inter,
            hidden,
            "w1",
        )?;
        Self::cuda(
            "prefill activation",
            nemochonk::act_quant(
                stream,
                self.h1.as_ptr(),
                self.q_act.as_ptr(),
                self.s_act.as_ptr(),
                rows,
                inter,
            ),
        )?;
        // w2: [rows, inter] x w2 [hidden, inter]^T -> [rows, hidden] bf16.
        gemm(
            self.q_act.as_ptr(),
            self.s_act.as_ptr(),
            Self::w(weights, weights.w2)?,
            Self::w(weights, weights.w2_scale)?,
            output,
            hidden,
            inter,
            "w2",
        )?;
        Ok(())
    }
}

