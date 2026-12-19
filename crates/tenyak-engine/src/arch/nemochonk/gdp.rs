//! GDP projections and workspace shared by prefill and decode.

use std::ffi::c_void;
use std::ptr;

use tenyak_cuda::bufspec::{BufRow, BufTable};
use tenyak_cuda::{kernels, nemochonk, DeviceBuf, Lt, Stream};
use tenyak_model::{nemochonk::NemoConfig as C, ModelStore};

const GATE: usize = C::GDP_HEADS * C::GDP_V;
const CHUNK_STEPS: usize = 32;
pub(crate) const MAX_CHUNK_ROWS: usize = 65_535;
const PROJECTION: usize = C::CONV_CHANNELS + GATE + C::GDP_HEADS * (1 + C::GDP_UPDATES);

pub(crate) struct GdpWeights<'a> {
    store: &'a ModelStore,
    input: usize,
    conv: usize,
    a_log: usize,
    dt_bias: usize,
    norm: usize,
    output: usize,
}

impl<'a> GdpWeights<'a> {
    pub(crate) fn resolve(store: &'a ModelStore, sublayer: usize) -> Result<Self, String> {
        let id = |name: &str| {
            store
                .require(&format!("layers.{sublayer}.attention.{name}"))
                .map(|t| t.id)
        };
        Ok(Self {
            store,
            input: id("input.weight")?,
            conv: id("conv1d.weight")?,
            a_log: id("decay.A_log")?,
            dt_bias: id("decay.dt_bias")?,
            norm: id("o_norm.weight")?,
            output: id("wo.weight")?,
        })
    }
}

pub(crate) struct GdpWorkspace {
    capacity: usize,
    projection: DeviceBuf,
    qkv: DeviceBuf,
    recurrent: DeviceBuf,
    normed: DeviceBuf,
}

pub(crate) struct GdpPrefillWorkspace {
    expanded: DeviceBuf,
    state_work: DeviceBuf,
    chunk: DeviceBuf,
}

impl GdpPrefillWorkspace {
    pub(crate) fn specs(capacity: usize) -> BufTable {
        let steps = capacity * C::GDP_UPDATES;
        let h = C::GDP_HEADS;
        let q = h * C::GDP_K;
        // Expanded q, k, v, decay, beta, output; fp32 A_log/dt_bias and slot IDs.
        let expanded = steps * (2 * q + 2 * GATE + 2 * h) * size_of::<u16>()
            + 2 * h * size_of::<f32>()
            + steps * size_of::<i32>();
        BufTable::from_rows(
            "nemochonk GDP prefill",
            [
                BufRow::device("expanded", expanded),
                BufRow::device("state_work", C::GDP_STATE_BYTES),
                BufRow::device(
                    "chunk",
                    kernels::gdn_chunk_workspace_bytes_ex(steps, h, CHUNK_STEPS),
                ),
            ],
        )
    }

    pub(crate) fn new(capacity: usize) -> Result<Self, String> {
        assert!((1..=MAX_CHUNK_ROWS).contains(&capacity));
        let table = Self::specs(capacity);
        let mut alloc = table.cursor().map_err(|e| e.to_string())?;
        let workspace = Self {
            expanded: alloc
                .alloc_device("expanded", None)
                .map_err(|e| e.to_string())?,
            state_work: alloc
                .alloc_device("state_work", None)
                .map_err(|e| e.to_string())?,
            chunk: alloc
                .alloc_device("chunk", None)
                .map_err(|e| e.to_string())?,
        };
        alloc.finish().map_err(|e| e.to_string())?;
        Ok(workspace)
    }
}

pub(crate) struct GdpState<'a> {
    pub(crate) conv: &'a DeviceBuf,
    pub(crate) input: &'a DeviceBuf,
    pub(crate) output: &'a DeviceBuf,
}

#[derive(Clone, Copy)]
pub(crate) struct GdpBanks {
    pub(crate) conv: *mut c_void,
    pub(crate) input: *mut c_void,
    pub(crate) output: *mut c_void,
}

impl GdpState<'_> {
    fn at(&self, slot: usize) -> GdpBanks {
        let offset = |buf: &DeviceBuf, stride| {
            assert!((slot + 1) * stride <= buf.bytes());
            buf.as_ptr().wrapping_byte_add(slot * stride)
        };
        GdpBanks {
            conv: offset(self.conv, C::CONV_STATE_BYTES),
            input: offset(self.input, C::GDP_STATE_BYTES),
            output: offset(self.output, C::GDP_STATE_BYTES),
        }
    }
}

pub(crate) struct GdpCapture<'a> {
    pub(crate) g: &'a DeviceBuf,
    pub(crate) beta: &'a DeviceBuf,
}

impl GdpCapture<'_> {
    fn pointers(capture: Option<Self>) -> (*mut f32, *mut f32) {
        capture.map_or((ptr::null_mut(), ptr::null_mut()), |c| {
            (c.g.as_ptr().cast(), c.beta.as_ptr().cast())
        })
    }
}

fn cuda<T>(op: &'static str, result: tenyak_cuda::CudaResult<T>) -> Result<T, String> {
    result.map_err(|e| format!("NemoChonk GDP {op}: CUDA error {e}"))
}

impl GdpWorkspace {
    pub(crate) fn specs(capacity: usize) -> BufTable {
        let bf16 = |rows, width| rows * width * size_of::<u16>();
        let decode_capacity = capacity.min(crate::ROW_INVARIANT_MAX_T);
        BufTable::from_rows(
            "nemochonk GDP",
            [
                BufRow::device("projection", bf16(capacity, PROJECTION)),
                BufRow::device("qkv", bf16(decode_capacity, C::CONV_CHANNELS)),
                BufRow::device("recurrent", bf16(decode_capacity, GATE)),
                BufRow::device("normed", bf16(capacity, GATE)),
            ],
        )
    }

    pub(crate) fn new(capacity: usize) -> Result<Self, String> {
        let table = Self::specs(capacity);
        let mut alloc = table.cursor().map_err(|e| e.to_string())?;
        let workspace = Self {
            capacity,
            projection: alloc
                .alloc_device("projection", None)
                .map_err(|e| e.to_string())?,
            qkv: alloc.alloc_device("qkv", None).map_err(|e| e.to_string())?,
            recurrent: alloc
                .alloc_device("recurrent", None)
                .map_err(|e| e.to_string())?,
            normed: alloc
                .alloc_device("normed", None)
                .map_err(|e| e.to_string())?,
        };
        alloc.finish().map_err(|e| e.to_string())?;
        Ok(workspace)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode(
        &self,
        stream: &Stream,
        weights: &GdpWeights<'_>,
        state: GdpState<'_>,
        slots: &DeviceBuf,
        input: *const c_void,
        output: *mut c_void,
        rows: usize,
        hidden: usize,
        capture: Option<GdpCapture<'_>>,
    ) -> Result<(), String> {
        self.decode_slots(
            stream,
            weights,
            state.at(0),
            slots.as_ptr().cast(),
            ptr::null(),
            input,
            output,
            rows,
            hidden,
            capture,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_slots(
        &self,
        stream: &Stream,
        weights: &GdpWeights<'_>,
        state: GdpBanks,
        slots: *const i32,
        positions: *const i32,
        input: *const c_void,
        output: *mut c_void,
        rows: usize,
        hidden: usize,
        capture: Option<GdpCapture<'_>>,
    ) -> Result<(), String> {
        assert!((1..=self.capacity.min(crate::ROW_INVARIANT_MAX_T)).contains(&rows));
        let w = |id| weights.store.device_ptr(id);
        cuda(
            "input projection",
            kernels::skinny_gemm(
                stream,
                input,
                w(weights.input)?,
                self.projection.as_ptr(),
                rows,
                PROJECTION,
                hidden,
            ),
        )?;
        let (g, beta) = GdpCapture::pointers(capture);
        cuda(
            "decode",
            nemochonk::gdp_decode(
                stream,
                self.projection.as_ptr(),
                w(weights.conv)?,
                w(weights.a_log)?,
                w(weights.dt_bias)?,
                w(weights.norm)?,
                slots,
                positions,
                state.conv,
                state.input.cast(),
                state.output.cast(),
                self.qkv.as_ptr(),
                self.recurrent.as_ptr(),
                self.normed.as_ptr(),
                g,
                beta,
                rows,
            ),
        )?;
        cuda(
            "output projection",
            kernels::skinny_gemm(
                stream,
                self.normed.as_ptr(),
                w(weights.output)?,
                output,
                rows,
                hidden,
                GATE,
            ),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill(
        &self,
        stream: &Stream,
        lt: &Lt,
        weights: &GdpWeights<'_>,
        workspace: &GdpPrefillWorkspace,
        state: GdpState<'_>,
        slot: usize,
        input: *const c_void,
        output: *mut c_void,
        rows: usize,
        hidden: usize,
        capture: Option<GdpCapture<'_>>,
    ) -> Result<(), String> {
        self.prefill_slot(
            stream,
            lt,
            weights,
            workspace,
            state.at(slot),
            input,
            output,
            rows,
            hidden,
            capture,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill_slot(
        &self,
        stream: &Stream,
        lt: &Lt,
        weights: &GdpWeights<'_>,
        workspace: &GdpPrefillWorkspace,
        state: GdpBanks,
        input: *const c_void,
        output: *mut c_void,
        rows: usize,
        hidden: usize,
        capture: Option<GdpCapture<'_>>,
    ) -> Result<(), String> {
        assert!((1..=self.capacity).contains(&rows));
        let w = |id| weights.store.device_ptr(id);
        cuda(
            "prefill input projection",
            lt.gemm_bf16_raw(
                stream,
                input,
                w(weights.input)?,
                self.projection.as_ptr(),
                rows,
                PROJECTION,
                hidden,
            ),
        )?;
        let (g, beta) = GdpCapture::pointers(capture);
        let chunk_bytes =
            kernels::gdn_chunk_workspace_bytes_ex(rows * C::GDP_UPDATES, C::GDP_HEADS, CHUNK_STEPS);
        assert!(chunk_bytes <= workspace.chunk.bytes());
        cuda(
            "prefill",
            nemochonk::gdp_prefill(
                stream,
                self.projection.as_ptr(),
                w(weights.conv)?,
                w(weights.a_log)?,
                w(weights.dt_bias)?,
                w(weights.norm)?,
                state.conv,
                state.input.cast(),
                state.output.cast(),
                workspace.expanded.as_ptr(),
                workspace.state_work.as_ptr().cast(),
                workspace.chunk.as_ptr(),
                chunk_bytes,
                self.normed.as_ptr(),
                g,
                beta,
                rows,
            ),
        )?;
        cuda(
            "prefill output projection",
            lt.gemm_bf16_raw(
                stream,
                self.normed.as_ptr(),
                w(weights.output)?,
                output,
                rows,
                hidden,
                GATE,
            ),
        )
    }
}
