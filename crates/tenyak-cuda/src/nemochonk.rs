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
