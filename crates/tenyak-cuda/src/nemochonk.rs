//! CUDA entry points for the NemoChonk trunk.

use std::os::raw::{c_int, c_void};

use crate::{CudaResult, Stream};

extern "C" {
    fn ty_nemo_gdp_decode(
        projection: *const c_void,
        conv_weight: *const c_void,
        a_log: *const c_void,
        dt_bias: *const c_void,
        norm_weight: *const c_void,
        slots: *const i32,
        conv_state: *mut c_void,
        state_in: *const f32,
        state_out: *mut f32,
        qkv: *mut c_void,
        recurrent: *mut c_void,
        out: *mut c_void,
        g_capture: *mut f32,
        beta_capture: *mut f32,
        rows: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_gdp_prefill(
        projection: *const c_void,
        conv_weight: *const c_void,
        a_log: *const c_void,
        dt_bias: *const c_void,
        norm_weight: *const c_void,
        conv_state: *mut c_void,
        state_in: *const f32,
        state_out: *mut f32,
        expanded: *mut c_void,
        state_work: *mut f32,
        workspace: *mut c_void,
        workspace_bytes: usize,
        out: *mut c_void,
        g_capture: *mut f32,
        beta_capture: *mut f32,
        rows: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_residual(
        streams: *mut c_void,
        write_logit: *const c_void,
        retention_logit: *const c_void,
        update: *const c_void,
        extra: *const c_void,
        read_logit: *const c_void,
        weight: *const c_void,
        out: *mut c_void,
        mix: *mut f32,
        read2_logit: *const c_void,
        weight2: *const c_void,
        out2: *mut c_void,
        mix2: *mut f32,
        rows: c_int,
        h: c_int,
        stream: *mut c_void,
    ) -> c_int;
}

/// One token per distinct slot. GDP states are `[slots, 24, 64, 128]` in
/// fp32; convolution history is in chronological order, with three raw rows.
#[allow(clippy::too_many_arguments)]
pub fn gdp_decode(
    stream: &Stream,
    projection: *const c_void,
    conv_weight: *const c_void,
    a_log: *const c_void,
    dt_bias: *const c_void,
    norm_weight: *const c_void,
    slots: *const i32,
    conv_state: *mut c_void,
    state_in: *const f32,
    state_out: *mut f32,
    qkv: *mut c_void,
    recurrent: *mut c_void,
    out: *mut c_void,
    g_capture: *mut f32,
    beta_capture: *mut f32,
    rows: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_gdp_decode(
            projection,
            conv_weight,
            a_log,
            dt_bias,
            norm_weight,
            slots,
            conv_state,
            state_in,
            state_out,
            qkv,
            recurrent,
            out,
            g_capture,
            beta_capture,
            rows as c_int,
            stream.as_ptr(),
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// Chunked GDP for a contiguous sequence. All state pointers refer to that
/// sequence's slot. `expanded` holds the three GDN rows per token.
#[allow(clippy::too_many_arguments)]
pub fn gdp_prefill(
    stream: &Stream,
    projection: *const c_void,
    conv_weight: *const c_void,
    a_log: *const c_void,
    dt_bias: *const c_void,
    norm_weight: *const c_void,
    conv_state: *mut c_void,
    state_in: *const f32,
    state_out: *mut f32,
    expanded: *mut c_void,
    state_work: *mut f32,
    workspace: *mut c_void,
    workspace_bytes: usize,
    out: *mut c_void,
    g_capture: *mut f32,
    beta_capture: *mut f32,
    rows: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_gdp_prefill(
            projection,
            conv_weight,
            a_log,
            dt_bias,
            norm_weight,
            conv_state,
            state_in,
            state_out,
            expanded,
            state_work,
            workspace,
            workspace_bytes,
            out,
            g_capture,
            beta_capture,
            rows as c_int,
            stream.as_ptr(),
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

#[derive(Default)]
pub struct ResidualRead {
    pub logit: *const c_void,
    pub weight: *const c_void,
    pub output: *mut c_void,
    pub mix_capture: *mut f32,
}

#[derive(Default)]
pub struct ResidualWrite {
    pub logit: *const c_void,
    pub retention_logit: *const c_void,
    pub update: *const c_void,
    pub extra: *const c_void,
}

/// Optionally write the bf16 residual, then read it with one or two norms.
pub fn residual(
    stream: &Stream,
    streams: *mut c_void,
    write: Option<ResidualWrite>,
    read: ResidualRead,
    read2: Option<ResidualRead>,
    rows: usize,
    hidden: usize,
) -> CudaResult<()> {
    let write = write.unwrap_or_default();
    let read2 = read2.unwrap_or_default();
    let rc = unsafe {
        ty_nemo_residual(
            streams,
            write.logit,
            write.retention_logit,
            write.update,
            write.extra,
            read.logit,
            read.weight,
            read.output,
            read.mix_capture,
            read2.logit,
            read2.weight,
            read2.output,
            read2.mix_capture,
            rows as c_int,
            hidden as c_int,
            stream.as_ptr(),
        )
    };
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}
