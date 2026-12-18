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
    fn ty_nemo_mxfp8_quant(
        x: *const c_void,
        q: *mut c_void,
        s: *mut c_void,
        rows: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_act_quant(
        h: *const c_void,
        q: *mut c_void,
        s: *mut c_void,
        rows: c_int,
        cols: c_int,
        in_f32: c_int,
        round_bf16: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_fp8_linear_decode(
        xq: *const c_void,
        xs: *const c_void,
        wq: *const c_void,
        ws: *const c_void,
        out: *mut c_void,
        rows: c_int,
        n: c_int,
        k: c_int,
        out_f32: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_stacked_decode(
        x: *const c_void,
        w: *const c_void,
        router: *mut f32,
        latent: *mut c_void,
        rows: c_int,
        experts: c_int,
        latent_n: c_int,
        hidden: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_stacked_split(
        tmp: *const f32,
        router: *mut f32,
        latent: *mut c_void,
        rows: c_int,
        experts: c_int,
        latent_n: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_gather_rows(
        src: *const c_void,
        indices: *const c_int,
        dst: *mut c_void,
        rows: c_int,
        h: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_expert_list(
        expert_count: *const c_int,
        expert_offset: *const c_int,
        list: *mut c_int,
        used_count: *mut c_int,
        experts: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_decode_group(
        topk_ids: *const c_int,
        dst2src: *mut c_int,
        pair_token: *mut c_int,
        list: *mut c_int,
        used_count: *mut c_int,
        rows: c_int,
        topk: c_int,
        experts: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_experts_decode_w1(
        xq: *const c_void,
        xs: *const c_void,
        table: *const c_void,
        dst2src: *const c_int,
        pair_token: *const c_int,
        list: *const c_int,
        used_count: *const c_int,
        out_q: *mut c_void,
        out_s: *mut c_void,
        n: c_int,
        k: c_int,
        max_used: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_experts_decode_w2(
        mid_q: *const c_void,
        mid_s: *const c_void,
        table: *const c_void,
        dst2src: *const c_int,
        list: *const c_int,
        used_count: *const c_int,
        out: *mut f32,
        n: c_int,
        k: c_int,
        max_used: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_moe_combine_norm(
        y2: *const f32,
        src2dst: *const c_int,
        topk_w: *const f32,
        norm_w: *const c_void,
        latent_sum: *mut f32,
        normed: *mut c_void,
        rows: c_int,
        topk: c_int,
        latent: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_expert_w1_mxfp4(
        xq: *const c_void,
        xs: *const c_void,
        table: *const c_void,
        tile_expert: *const c_int,
        tile_start: *const c_int,
        tile_count: *const c_int,
        pair_token: *const c_int,
        out_q: *mut c_void,
        out_s: *mut c_void,
        n: c_int,
        k: c_int,
        max_tiles: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_expert_w2_mxfp4(
        mid_q: *const c_void,
        mid_s: *const c_void,
        table: *const c_void,
        tile_expert: *const c_int,
        tile_start: *const c_int,
        tile_count: *const c_int,
        out: *mut f32,
        n: c_int,
        k: c_int,
        max_tiles: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_fp8_prefill_gemm(
        xq: *const c_void,
        xs: *const c_void,
        wq: *const c_void,
        ws: *const c_void,
        out: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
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

#[allow(clippy::too_many_arguments)]
pub fn mxfp8_quant(
    stream: &Stream,
    x: *const c_void,
    q: *mut c_void,
    s: *mut c_void,
    rows: usize,
    k: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_mxfp8_quant(x, q, s, rows as c_int, k as c_int, stream.as_ptr())
    };
    if rc == 0 { Ok(()) } else { Err(rc) }
}

#[allow(clippy::too_many_arguments)]
pub fn act_quant(
    stream: &Stream,
    h: *const c_void,
    q: *mut c_void,
    s: *mut c_void,
    rows: usize,
    cols: usize,
    in_f32: bool,
    round_bf16: bool,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_act_quant(
            h,
            q,
            s,
            rows as c_int,
            cols as c_int,
            in_f32 as c_int,
            round_bf16 as c_int,
            stream.as_ptr(),
        )
    };
    if rc == 0 { Ok(()) } else { Err(rc) }
}

#[allow(clippy::too_many_arguments)]
pub fn fp8_linear_decode(
    stream: &Stream,
    xq: *const c_void,
    xs: *const c_void,
    wq: *const c_void,
    ws: *const c_void,
    out: *mut c_void,
    rows: usize,
    n: usize,
    k: usize,
    out_f32: bool,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_fp8_linear_decode(
            xq,
            xs,
            wq,
            ws,
            out,
            rows as c_int,
            n as c_int,
            k as c_int,
            out_f32 as c_int,
            stream.as_ptr(),
        )
    };
    if rc == 0 { Ok(()) } else { Err(rc) }
}

#[allow(clippy::too_many_arguments)]
pub fn stacked_decode(
    stream: &Stream,
    x: *const c_void,
    w: *const c_void,
    router: *mut f32,
    latent: *mut c_void,
    rows: usize,
    experts: usize,
    latent_n: usize,
    hidden: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_stacked_decode(
            x,
            w,
            router,
            latent,
            rows as c_int,
            experts as c_int,
            latent_n as c_int,
            hidden as c_int,
            stream.as_ptr(),
        )
    };
    if rc == 0 { Ok(()) } else { Err(rc) }
}

pub fn stacked_split(
    stream: &Stream,
    tmp: *const f32,
    router: *mut f32,
    latent: *mut c_void,
    rows: usize,
    experts: usize,
    latent_n: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_stacked_split(
            tmp,
            router,
            latent,
            rows as c_int,
            experts as c_int,
            latent_n as c_int,
            stream.as_ptr(),
        )
    };
    if rc == 0 { Ok(()) } else { Err(rc) }
}

pub fn gather_rows(
    stream: &Stream,
    src: *const c_void,
    indices: *const i32,
    dst: *mut c_void,
    rows: usize,
    h: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_gather_rows(
            src,
            indices,
            dst,
            rows as c_int,
            h as c_int,
            stream.as_ptr(),
        )
    };
    if rc == 0 { Ok(()) } else { Err(rc) }
}

pub fn expert_list(
    stream: &Stream,
    expert_count: *const i32,
    expert_offset: *const i32,
    list: *mut i32,
    used_count: *mut i32,
    experts: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_expert_list(
            expert_count,
            expert_offset,
            list,
            used_count,
            experts as c_int,
            stream.as_ptr(),
        )
    };
    if rc == 0 { Ok(()) } else { Err(rc) }
}

#[allow(clippy::too_many_arguments)]
pub fn experts_decode_w1(
    stream: &Stream,
    xq: *const c_void,
    xs: *const c_void,
    table: *const c_void,
    dst2src: *const i32,
    pair_token: *const i32,
    list: *const i32,
    used_count: *const i32,
    out_q: *mut c_void,
    out_s: *mut c_void,
    n: usize,
    k: usize,
    max_used: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_experts_decode_w1(
            xq,
            xs,
            table,
            dst2src,
            pair_token,
            list,
            used_count,
            out_q,
            out_s,
            n as c_int,
            k as c_int,
            max_used as c_int,
            stream.as_ptr(),
        )
    };
    if rc == 0 { Ok(()) } else { Err(rc) }
}

#[allow(clippy::too_many_arguments)]
pub fn experts_decode_w2(
    stream: &Stream,
    mid_q: *const c_void,
    mid_s: *const c_void,
    table: *const c_void,
    dst2src: *const i32,
    list: *const i32,
    used_count: *const i32,
    out: *mut f32,
    n: usize,
    k: usize,
    max_used: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_experts_decode_w2(
            mid_q,
            mid_s,
            table,
            dst2src,
            list,
            used_count,
            out,
            n as c_int,
            k as c_int,
            max_used as c_int,
            stream.as_ptr(),
        )
    };
    if rc == 0 { Ok(()) } else { Err(rc) }
}

#[allow(clippy::too_many_arguments)]
pub fn moe_combine_norm(
    stream: &Stream,
    y2: *const f32,
    src2dst: *const i32,
    topk_w: *const f32,
    norm_w: *const c_void,
    latent_sum: *mut f32,
    normed: *mut c_void,
    rows: usize,
    topk: usize,
    latent: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_moe_combine_norm(
            y2,
            src2dst,
            topk_w,
            norm_w,
            latent_sum,
            normed,
            rows as c_int,
            topk as c_int,
            latent as c_int,
            stream.as_ptr(),
        )
    };
    if rc == 0 { Ok(()) } else { Err(rc) }
}

#[allow(clippy::too_many_arguments)]
pub fn expert_w1_mxfp4(
    stream: &Stream,
    xq: *const c_void,
    xs: *const c_void,
    table: *const c_void,
    tile_expert: *const i32,
    tile_start: *const i32,
    tile_count: *const i32,
    pair_token: *const i32,
    out_q: *mut c_void,
    out_s: *mut c_void,
    n: usize,
    k: usize,
    max_tiles: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_expert_w1_mxfp4(
            xq,
            xs,
            table,
            tile_expert,
            tile_start,
            tile_count,
            pair_token,
            out_q,
            out_s,
            n as c_int,
            k as c_int,
            max_tiles as c_int,
            stream.as_ptr(),
        )
    };
    if rc == 0 { Ok(()) } else { Err(rc) }
}

#[allow(clippy::too_many_arguments)]
pub fn expert_w2_mxfp4(
    stream: &Stream,
    mid_q: *const c_void,
    mid_s: *const c_void,
    table: *const c_void,
    tile_expert: *const i32,
    tile_start: *const i32,
    tile_count: *const i32,
    out: *mut f32,
    n: usize,
    k: usize,
    max_tiles: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_expert_w2_mxfp4(
            mid_q,
            mid_s,
            table,
            tile_expert,
            tile_start,
            tile_count,
            out,
            n as c_int,
            k as c_int,
            max_tiles as c_int,
            stream.as_ptr(),
        )
    };
    if rc == 0 { Ok(()) } else { Err(rc) }
}

#[allow(clippy::too_many_arguments)]
pub fn decode_group(
    stream: &Stream,
    topk_ids: *const i32,
    dst2src: *mut i32,
    pair_token: *mut i32,
    list: *mut i32,
    used_count: *mut i32,
    rows: usize,
    topk: usize,
    experts: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_decode_group(
            topk_ids,
            dst2src,
            pair_token,
            list,
            used_count,
            rows as c_int,
            topk as c_int,
            experts as c_int,
            stream.as_ptr(),
        )
    };
    if rc == 0 { Ok(()) } else { Err(rc) }
}

/// Dense MXFP8 prefill GEMM: `out[m,n] = dequant(x)[m,k] * dequant(w)[n,k]^T`,
/// bf16 output. Requires N % 64 == 0 and K % 128 == 0.
#[allow(clippy::too_many_arguments)]
pub fn fp8_prefill_gemm(
    stream: &Stream,
    xq: *const c_void,
    xs: *const c_void,
    wq: *const c_void,
    ws: *const c_void,
    out: *mut c_void,
    m: usize,
    n: usize,
    k: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_fp8_prefill_gemm(
            xq,
            xs,
            wq,
            ws,
            out,
            m as c_int,
            n as c_int,
            k as c_int,
            stream.as_ptr(),
        )
    };
    if rc == 0 { Ok(()) } else { Err(rc) }
}
