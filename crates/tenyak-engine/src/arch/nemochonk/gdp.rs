//! GDP projections and workspace shared by prefill and decode.

use std::ffi::c_void;
use std::ptr;

use tenyak_cuda::bufspec::{BufRow, BufTable};
use tenyak_cuda::coded::W;
use tenyak_cuda::{kernels, nemochonk, DeviceBuf, Lt, Stream};
use crate::coded::CodedState;
use tenyak_model::{nemochonk::NemoConfig as C, ModelStore};

use super::cuda;

const GATE: usize = C::GDP_HEADS * C::GDP_V;
const CHUNK_STEPS: usize = 32;
pub(crate) const MAX_CHUNK_ROWS: usize = 65_535;
pub(crate) const PROJECTION: usize = C::CONV_CHANNELS + GATE + C::GDP_HEADS * (1 + C::GDP_UPDATES);

#[derive(Clone, Copy)]
pub(crate) struct GdpWeights {
    input: usize,
    conv: usize,
    a_log: usize,
    dt_bias: usize,
    norm: usize,
    output: usize,
}

impl GdpWeights {
    pub(crate) fn resolve(store: &ModelStore, sublayer: usize) -> Result<Self, String> {
        let id = |name: &str| {
            store
                .require(&format!("layers.{sublayer}.attention.{name}"))
                .map(|t| t.id)
        };
        Ok(Self {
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
    pub(crate) fn expanded_ptr(&self) -> *mut c_void {
        self.expanded.as_ptr()
    }

    pub(crate) fn expanded_bytes(&self) -> usize {
        self.expanded.bytes()
    }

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

#[derive(Clone, Copy)]
pub(crate) struct GdpBanks {
    pub(crate) conv_in: *mut c_void,
    pub(crate) conv_out: *mut c_void,
    pub(crate) input: *mut f32,
    pub(crate) output: *mut f32,
}

#[derive(Clone, Copy)]
pub(crate) struct GdpDecodeBanks {
    pub(crate) conv: [*mut c_void; 2],
    pub(crate) state: [*mut f32; 2],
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

    pub(crate) fn projection_ptr(&self) -> *const c_void {
        self.projection.as_ptr()
    }

    pub(crate) fn projection_mut(&self) -> *mut c_void {
        self.projection.as_ptr()
    }

    /// Replay the conv and state kernels over precomputed projection rows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn replay(
        &self,
        stream: &Stream,
        store: &ModelStore,
        weights: &GdpWeights,
        state: GdpDecodeBanks,
        slots: *const i32,
        banks: *const i32,
        group_starts: *const i32,
        ngroups: usize,
        projection: *const c_void,
        rows: usize,
    ) -> Result<(), String> {
        assert!((1..=self.capacity.min(crate::ROW_INVARIANT_MAX_T)).contains(&rows));
        let w = |id| store.device_ptr(id);
        cuda("GDP ", 
            "replay",
            nemochonk::gdp_decode(
                stream,
                projection,
                w(weights.conv)?,
                w(weights.a_log)?,
                w(weights.dt_bias)?,
                w(weights.norm)?,
                slots,
                banks,
                group_starts,
                ngroups,
                state.conv[0],
                state.conv[1],
                state.state[0],
                state.state[1],
                self.qkv.as_ptr(),
                self.recurrent.as_ptr(),
                self.normed.as_ptr(),
                ptr::null_mut(),
                ptr::null_mut(),
                rows,
            ),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode(
        &self,
        stream: &Stream,
        store: &ModelStore,
        weights: &GdpWeights,
        coded: Option<(&Lt, &CodedState)>,
        state: GdpDecodeBanks,
        slots: *const i32,
        banks: *const i32,
        group_starts: *const i32,
        ngroups: usize,
        input: *const c_void,
        output: *mut c_void,
        rows: usize,
        hidden: usize,
        capture: Option<GdpCapture<'_>>,
    ) -> Result<(), String> {
        assert!((1..=self.capacity.min(crate::ROW_INVARIANT_MAX_T)).contains(&rows));
        let w = |id| store.device_ptr(id);
        let gemm = |id: usize,
                    x: *const c_void,
                    y: *mut c_void,
                    n: usize,
                    k: usize,
                    op: &'static str|
         -> Result<(), String> {
            let raw = w(id)?;
            if let Some((lt, coded)) = coded {
                if let Some(cm) = coded.get(id) {
                    return lt
                        .gemm_w(stream, x, W::Coded { raw, c: cm }, y, rows, n, k)
                        .map_err(|e| format!("NemoChonk GDP {op}: CUDA error {e}"));
                }
            }
            cuda("GDP ", op, kernels::skinny_gemm(stream, x, raw, y, rows, n, k))
        };
        gemm(
            weights.input,
            input,
            self.projection.as_ptr(),
            PROJECTION,
            hidden,
            "input projection",
        )?;
        let (g, beta) = GdpCapture::pointers(capture);
        cuda("GDP ", 
            "decode",
            nemochonk::gdp_decode(
                stream,
                self.projection.as_ptr(),
                w(weights.conv)?,
                w(weights.a_log)?,
                w(weights.dt_bias)?,
                w(weights.norm)?,
                slots,
                banks,
                group_starts,
                ngroups,
                state.conv[0],
                state.conv[1],
                state.state[0],
                state.state[1],
                self.qkv.as_ptr(),
                self.recurrent.as_ptr(),
                self.normed.as_ptr(),
                g,
                beta,
                rows,
            ),
        )?;
        gemm(
            weights.output,
            self.normed.as_ptr(),
            output,
            hidden,
            GATE,
            "output projection",
        )
    }

    /// Tree verification decode: row 0 is the root anchor, rows `1..=primary_len`
    /// the primary chain and `alt_row` the root's alternate child.  The
    /// persistent banks are left for replay of the accepted path.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_tree(
        &self,
        stream: &Stream,
        store: &ModelStore,
        weights: &GdpWeights,
        coded: Option<(&Lt, &CodedState)>,
        state: GdpDecodeBanks,
        slots: *const i32,
        banks: *const i32,
        input: *const c_void,
        output: *mut c_void,
        rows: usize,
        hidden: usize,
        primary_len: usize,
        alt_row: usize,
        capture: Option<GdpCapture<'_>>,
    ) -> Result<(), String> {
        assert!((1..=self.capacity.min(crate::ROW_INVARIANT_MAX_T)).contains(&rows));
        let w = |id| store.device_ptr(id);
        let gemm = |id: usize,
                    x: *const c_void,
                    y: *mut c_void,
                    n: usize,
                    k: usize,
                    op: &'static str|
         -> Result<(), String> {
            let raw = w(id)?;
            if let Some((lt, coded)) = coded {
                if let Some(cm) = coded.get(id) {
                    return lt
                        .gemm_w(stream, x, W::Coded { raw, c: cm }, y, rows, n, k)
                        .map_err(|e| format!("NemoChonk GDP {op}: CUDA error {e}"));
                }
            }
            cuda("GDP ", op, kernels::skinny_gemm(stream, x, raw, y, rows, n, k))
        };
        gemm(
            weights.input,
            input,
            self.projection.as_ptr(),
            PROJECTION,
            hidden,
            "input projection",
        )?;
        let (g, beta) = GdpCapture::pointers(capture);
        cuda("GDP ", 
            "decode tree",
            nemochonk::gdp_decode_tree(
                stream,
                self.projection.as_ptr(),
                w(weights.conv)?,
                w(weights.a_log)?,
                w(weights.dt_bias)?,
                w(weights.norm)?,
                slots,
                banks,
                state.conv,
                state.state,
                self.qkv.as_ptr(),
                self.recurrent.as_ptr(),
                self.normed.as_ptr(),
                g,
                beta,
                rows,
                primary_len,
                alt_row,
            ),
        )?;
        gemm(
            weights.output,
            self.normed.as_ptr(),
            output,
            hidden,
            GATE,
            "output projection",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prefill(
        &self,
        stream: &Stream,
        lt: &Lt,
        store: &ModelStore,
        weights: &GdpWeights,
        workspace: &GdpPrefillWorkspace,
        state: GdpBanks,
        input: *const c_void,
        output: *mut c_void,
        rows: usize,
        hidden: usize,
        capture: Option<GdpCapture<'_>>,
    ) -> Result<(), String> {
        assert!((1..=self.capacity).contains(&rows));
        let w = |id| store.device_ptr(id);
        cuda("GDP ", 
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
        cuda("GDP ", 
            "prefill",
            nemochonk::gdp_prefill(
                stream,
                self.projection.as_ptr(),
                w(weights.conv)?,
                w(weights.a_log)?,
                w(weights.dt_bias)?,
                w(weights.norm)?,
                state.conv_in,
                state.conv_out,
                state.input,
                state.output,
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
        cuda("GDP ", 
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
