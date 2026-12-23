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
        banks: *const i32,
        group_starts: *const i32,
        ngroups: c_int,
        conv_bank0: *mut c_void,
        conv_bank1: *mut c_void,
        state_bank0: *mut f32,
        state_bank1: *mut f32,
        qkv: *mut c_void,
        recurrent: *mut c_void,
        out: *mut c_void,
        g_capture: *mut f32,
        beta_capture: *mut f32,
        rows: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_gdp_decode_tree(
        projection: *const c_void,
        conv_weight: *const c_void,
        a_log: *const c_void,
        dt_bias: *const c_void,
        norm_weight: *const c_void,
        slots: *const c_int,
        banks: *const c_int,
        conv_bank0: *mut c_void,
        conv_bank1: *mut c_void,
        state_bank0: *mut f32,
        state_bank1: *mut f32,
        qkv: *mut c_void,
        recurrent: *mut c_void,
        out: *mut c_void,
        g_capture: *mut f32,
        beta_capture: *mut f32,
        rows: c_int,
        primary_len: c_int,
        alt_row: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_gdp_prefill(
        projection: *const c_void,
        conv_weight: *const c_void,
        a_log: *const c_void,
        dt_bias: *const c_void,
        norm_weight: *const c_void,
        conv_in: *mut c_void,
        conv_out: *mut c_void,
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
    fn ty_nemo_mtp_norm(
        x: *const c_void,
        weight: *const c_void,
        out: *mut c_void,
        rows: c_int,
        h: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_mtp_add_norm(
        a: *const c_void,
        b: *const c_void,
        weight: *const c_void,
        residual: *mut c_void,
        out: *mut c_void,
        rows: c_int,
        h: c_int,
        eps: f32,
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
    fn ty_nemo_router_topk(
        logits: *const f32,
        bias: *const f32,
        weights: *mut f32,
        indices: *mut i32,
        T: c_int,
        E: c_int,
        top_k: c_int,
        route_scale: f32,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_stacked_decode_coded(
        x: *const c_void,
        cw: *const c_void,
        rawtab: *const c_void,
        base: c_int,
        ks: c_int,
        nblk: c_int,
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
    fn ty_nemo_repack_w2_q(
        src: *const c_void,
        dst: *mut c_void,
        experts: c_int,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_repack_w2_s(
        src: *const c_void,
        dst: *mut c_void,
        experts: c_int,
        n: c_int,
        k: c_int,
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
        act_mask: *mut c_void,
        raw: *mut f32,
        n: c_int,
        k: c_int,
        max_used: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_experts_decode_w2(
        mid_q: *const c_void,
        mid_s: *const c_void,
        act_mask: *const c_void,
        table: *const c_void,
        dst2src: *const c_int,
        list: *const c_int,
        used_count: *const c_int,
        out: *mut f32,
        n: c_int,
        k: c_int,
        max_used: c_int,
        max_cnt: c_int,
        split_k: c_int,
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
        split_k: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_head_quantize(
        w: *const c_void,
        q: *mut c_void,
        s: *mut c_void,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_head_score(
        x: *const c_void,
        q: *const c_void,
        s: *const c_void,
        logits: *mut f32,
        rows: c_int,
        cols: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_head_svd_quant_u(
        u_f32: *const f32,
        u_fp8: *mut c_void,
        u_scale: *mut f32,
        rows: c_int,
        rank: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_head_svd_project(
        x: *const c_void,
        v_r: *const c_void,
        h_proj: *mut f32,
        rows: c_int,
        rank: c_int,
        hidden: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_head_svd_score(
        h_proj: *const f32,
        u_fp8: *const c_void,
        u_scale: *const f32,
        logits: *mut f32,
        rows: c_int,
        cols: c_int,
        rank: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_head_svd_select_rescore(
        logits: *const f32,
        x: *const c_void,
        w: *const c_void,
        hist_buf: *mut c_int,
        cand_i: *mut c_int,
        cand_v: *mut f32,
        cand_scores: *mut f32,
        sm_m: *mut f32,
        sm_s: *mut f32,
        out_tok: *mut c_int,
        out_prob: *mut f32,
        out_alt_tok: *mut c_int,
        out_alt_prob: *mut f32,
        rows: c_int,
        cols: c_int,
        h: c_int,
        k_short: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_head_topk(
        logits: *const f32,
        part_v: *mut f32,
        part_i: *mut c_int,
        part_m: *mut f32,
        part_s: *mut f32,
        cand_i: *mut c_int,
        cand_v: *mut f32,
        sm_m: *mut f32,
        sm_s: *mut f32,
        rows: c_int,
        cols: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_head_rescore(
        x: *const c_void,
        w: *const c_void,
        cand_i: *const c_int,
        cand_v: *const f32,
        sm_m: *const f32,
        sm_s: *const f32,
        cand_scores: *mut f32,
        out_tok: *mut c_int,
        out_prob: *mut f32,
        out_alt_tok: *mut c_int,
        out_alt_prob: *mut f32,
        rows: c_int,
        cols: c_int,
        h: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_expert_w1_mxfp4(
        xq: *const c_void,
        xs: *const c_void,
        table: *const c_void,
        expert_offset: *const c_int,
        expert_count: *const c_int,
        pair_token: *const c_int,
        out_q: *mut c_void,
        out_s: *mut c_void,
        n: c_int,
        k: c_int,
        experts: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_expert_w2_mxfp4(
        mid_q: *const c_void,
        mid_s: *const c_void,
        table: *const c_void,
        expert_offset: *const c_int,
        expert_count: *const c_int,
        out: *mut f32,
        n: c_int,
        k: c_int,
        experts: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_expert_w2_kmajor_mxfp4(
        mid_q: *const c_void,
        mid_s: *const c_void,
        table: *const c_void,
        expert_offset: *const c_int,
        expert_count: *const c_int,
        out: *mut f32,
        n: c_int,
        k: c_int,
        experts: c_int,
        stream: *mut c_void,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn ty_nemo_fp8_linear_serial(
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
    #[allow(clippy::too_many_arguments)]
    fn ty_nemo_bf16_linear_serial(
        x: *const c_void,
        w: *const c_void,
        out: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        stream: *mut c_void,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn ty_nemo_score_prefill(
        q_fp8: *const c_void,
        scaled_w: *const f32,
        index_layer: *const c_void,
        index_slot_bytes: i64,
        slot: c_int,
        pos0: c_int,
        nrows: c_int,
        max_vis: c_int,
        ntiles: c_int,
        scores: *mut f32,
        tmax: *mut i32,
        score_stride: c_int,
        ntile_max: c_int,
        stream: *mut c_void,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn ty_nemo_score_prefill_tmax(
        q_fp8: *const c_void,
        scaled_w: *const f32,
        index_layer: *const c_void,
        index_slot_bytes: i64,
        slot: c_int,
        pos0: c_int,
        nrows: c_int,
        max_vis: c_int,
        ntiles: c_int,
        tmax: *mut i32,
        ntile_max: c_int,
        stream: *mut c_void,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn ty_nemo_rescore_union(
        q_fp8: *const c_void,
        scaled_w: *const f32,
        index_layer: *const c_void,
        index_slot_bytes: i64,
        slot: c_int,
        pos0: c_int,
        nrows: c_int,
        max_vis: c_int,
        union_tiles: *const c_int,
        union_masks: *const c_void,
        union_cnt: *const c_int,
        n_tiles: c_int,
        scores: *mut f32,
        score_stride: c_int,
        stream: *mut c_void,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn ty_nemo_attention_decode(
        q: *const c_void,
        kv: *const c_void,
        k_bank: *const c_void,
        v_bank: *const c_void,
        kv_slot_bytes: i64,
        slots: *const i32,
        selected: *const i32,
        rows: c_int,
        idx_width: c_int,
        topk: c_int,
        fp8_kv: c_int,
        partial: *mut c_void,
        ml: *mut c_void,
        out: *mut c_void,
        stream: *mut c_void,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn ty_nemo_attention_prefill(
        q: *const c_void,
        kv: *const c_void,
        k_bank: *const c_void,
        v_bank: *const c_void,
        kv_slot_bytes: i64,
        slot: c_int,
        selected: *const i32,
        rows: c_int,
        idx_width: c_int,
        fp8_kv: c_int,
        union_ws: *mut c_void,
        out: *mut c_void,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_layer_norm(
        x: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        out: *mut c_void,
        rows: c_int,
        width: c_int,
        eps: f32,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_indexer_prep(
        q_lin: *const c_void,
        kw_lin: *const c_void,
        k_norm_w: *const c_void,
        k_norm_b: *const c_void,
        q_fp8: *mut c_void,
        scaled_w: *mut c_void,
        index_rows: *mut c_void,
        rows: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_indexer_prep_k(
        kw_lin: *const c_void,
        k_norm_w: *const c_void,
        k_norm_b: *const c_void,
        index_rows: *mut c_void,
        rows: c_int,
        stream: *mut c_void,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn ty_nemo_sparse_cache_write(
        k: *const c_void,
        v: *const c_void,
        index_rows: *const c_void,
        kv: *mut c_void,
        k_bank: *mut c_void,
        v_bank: *mut c_void,
        indexer: *mut c_void,
        slots: *const i32,
        positions: *const i32,
        rows: c_int,
        slot0: c_int,
        pos0: c_int,
        kv_slot_bytes: i64,
        index_slot_bytes: i64,
        fp8_kv: c_int,
        stream: *mut c_void,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn ty_nemo_score_decode(
        q_fp8: *const c_void,
        scaled_w: *const f32,
        index_layer: *const c_void,
        index_slot_bytes: i64,
        slots: *const i32,
        positions: *const i32,
        tree_masks: *const i32,
        tree_base: c_int,
        scores: *mut f32,
        tmax: *mut i32,
        score_stride: c_int,
        ntile_max: c_int,
        rows: c_int,
        topk: c_int,
        max_vis: c_int,
        stream: *mut c_void,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn ty_nemo_select_rows(
        scores: *const f32,
        tmax: *const i32,
        positions: *const i32,
        out: *mut i32,
        rows: c_int,
        score_stride: c_int,
        ntile_max: c_int,
        topk: c_int,
        idx_width: c_int,
        tile: c_int,
        stream: *mut c_void,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn ty_nemo_select_surv_tiles(
        tmax: *const i32,
        positions: *const i32,
        surv_tiles: *mut c_int,
        surv_cnt: *mut c_int,
        rows: c_int,
        ntile_max: c_int,
        topk: c_int,
        tile: c_int,
        stream: *mut c_void,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn ty_nemo_select_rows_from_surv(
        scores: *const f32,
        surv_tiles: *const c_int,
        surv_cnt: *const c_int,
        positions: *const i32,
        out: *mut i32,
        rows: c_int,
        score_stride: c_int,
        topk: c_int,
        idx_width: c_int,
        tile: c_int,
        stream: *mut c_void,
    ) -> c_int;
    #[allow(clippy::too_many_arguments)]
    fn ty_nemo_build_union_tiles(
        surv_tiles: *const c_int,
        surv_cnt: *const c_int,
        union_tiles: *mut c_int,
        union_masks: *mut c_void,
        union_cnt: *mut c_int,
        rows: c_int,
        topk: c_int,
        n_tiles: c_int,
        qblock_rows: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_select_rows_tree(
        out: *mut c_int,
        masks: *const c_int,
        rows: c_int,
        base: c_int,
        idx_width: c_int,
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
    fn ty_nemo_head_screen_quantize(
        w: *const c_void,
        q: *mut c_void,
        scale: *mut f32,
        err: *mut f32,
        vocab: c_int,
        hidden: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_head_screen_l1(
        x: *const c_void,
        l1: *mut f32,
        rows: c_int,
        hidden: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_head_screen_score(
        x: *const c_void,
        q: *const c_void,
        scale: *const f32,
        err: *const f32,
        l1: *const f32,
        hi_out: *mut f32,
        block_max: *mut f32,
        rows: c_int,
        hidden: c_int,
        vocab: c_int,
        nblocks: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_head_screen_threshold(
        block_max: *const f32,
        threshold: *mut f32,
        counts: *mut c_int,
        rows: c_int,
        nblocks: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_head_screen_select(
        hi_out: *const f32,
        threshold: *const f32,
        cands: *mut c_int,
        counts: *mut c_int,
        rows: c_int,
        vocab: c_int,
        cap: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_head_screen_rescore(
        x: *const c_void,
        w: *const c_void,
        cands: *const c_int,
        counts: *const c_int,
        out: *mut f32,
        rows: c_int,
        vocab: c_int,
        hidden: c_int,
        cap: c_int,
        max_count: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_nemo_head_screen_fill(out: *mut f32, n: c_int, stream: *mut c_void) -> c_int;
}

/// Groups of consecutive rows of one slot. GDP states are `[slots, 24, 64, 128]`
/// in fp32; convolution history is in chronological order, with three raw rows.
#[allow(clippy::too_many_arguments)]
pub fn gdp_decode(
    stream: &Stream,
    projection: *const c_void,
    conv_weight: *const c_void,
    a_log: *const c_void,
    dt_bias: *const c_void,
    norm_weight: *const c_void,
    slots: *const i32,
    banks: *const i32,
    group_starts: *const i32,
    ngroups: usize,
    conv_bank0: *mut c_void,
    conv_bank1: *mut c_void,
    state_bank0: *mut f32,
    state_bank1: *mut f32,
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
            banks,
            group_starts,
            ngroups as c_int,
            conv_bank0,
            conv_bank1,
            state_bank0,
            state_bank1,
            qkv,
            recurrent,
            out,
            g_capture,
            beta_capture,
            rows as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn gdp_decode_tree(
    stream: &Stream,
    projection: *const c_void,
    conv_weight: *const c_void,
    a_log: *const c_void,
    dt_bias: *const c_void,
    norm_weight: *const c_void,
    slots: *const i32,
    banks: *const i32,
    conv: [*mut c_void; 2],
    state: [*mut f32; 2],
    qkv: *mut c_void,
    recurrent: *mut c_void,
    out: *mut c_void,
    g_capture: *mut f32,
    beta_capture: *mut f32,
    rows: usize,
    primary_len: usize,
    alt_row: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_gdp_decode_tree(
            projection,
            conv_weight,
            a_log,
            dt_bias,
            norm_weight,
            slots,
            banks,
            conv[0],
            conv[1],
            state[0],
            state[1],
            qkv,
            recurrent,
            out,
            g_capture,
            beta_capture,
            rows as c_int,
            primary_len as c_int,
            alt_row as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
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
    conv_in: *mut c_void,
    conv_out: *mut c_void,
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
            conv_in,
            conv_out,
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
    check(rc)
}

#[derive(Default)]
pub struct ResidualRead {
    pub logit: *const c_void,
    pub weight: *const c_void,
    pub output: *mut c_void,
    pub mix_capture: *mut f32,
}

fn check(rc: c_int) -> CudaResult<()> {
    if rc != 0 {
        Err(rc)
    } else {
        Ok(())
    }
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
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn mtp_norm(
    stream: &Stream,
    x: *const c_void,
    weight: *const c_void,
    out: *mut c_void,
    rows: usize,
    h: usize,
    eps: f32,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_mtp_norm(
            x,
            weight,
            out,
            rows as c_int,
            h as c_int,
            eps,
            stream.as_ptr(),
        )
    };
    check(rc)
}

pub fn mtp_add_norm(
    stream: &Stream,
    a: *const c_void,
    b: *const c_void,
    weight: *const c_void,
    residual: *mut c_void,
    out: *mut c_void,
    rows: usize,
    h: usize,
    eps: f32,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_mtp_add_norm(
            a,
            b,
            weight,
            residual,
            out,
            rows as c_int,
            h as c_int,
            eps,
            stream.as_ptr(),
        )
    };
    check(rc)
}

pub fn mxfp8_quant(
    stream: &Stream,
    x: *const c_void,
    q: *mut c_void,
    s: *mut c_void,
    rows: usize,
    k: usize,
) -> CudaResult<()> {
    let rc = unsafe { ty_nemo_mxfp8_quant(x, q, s, rows as c_int, k as c_int, stream.as_ptr()) };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn act_quant(
    stream: &Stream,
    h: *const c_void,
    q: *mut c_void,
    s: *mut c_void,
    rows: usize,
    cols: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_act_quant(
            h,
            q,
            s,
            rows as c_int,
            cols as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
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
            stream.as_ptr(),
        )
    };
    check(rc)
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
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn router_topk(
    stream: &Stream,
    logits: *const f32,
    bias: *const f32,
    weights: *mut f32,
    indices: *mut i32,
    t: usize,
    e: usize,
    top_k: usize,
    route_scale: f32,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_router_topk(
            logits,
            bias,
            weights,
            indices,
            t as c_int,
            e as c_int,
            top_k as c_int,
            route_scale,
            stream.as_ptr(),
        )
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn stacked_decode_coded(
    stream: &Stream,
    x: *const c_void,
    cw: *const c_void,
    rawtab: *const c_void,
    base: i32,
    ks: i32,
    nblk: i32,
    router: *mut f32,
    latent: *mut c_void,
    rows: usize,
    experts: usize,
    latent_n: usize,
    hidden: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_stacked_decode_coded(
            x,
            cw,
            rawtab,
            base as c_int,
            ks as c_int,
            nblk as c_int,
            router,
            latent,
            rows as c_int,
            experts as c_int,
            latent_n as c_int,
            hidden as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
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
    check(rc)
}

pub fn repack_w2_q(
    stream: &Stream,
    src: *const c_void,
    dst: *mut c_void,
    experts: usize,
    n: usize,
    k: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_repack_w2_q(
            src,
            dst,
            experts as c_int,
            n as c_int,
            k as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

pub fn repack_w2_s(
    stream: &Stream,
    src: *const c_void,
    dst: *mut c_void,
    experts: usize,
    n: usize,
    k: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_repack_w2_s(
            src,
            dst,
            experts as c_int,
            n as c_int,
            k as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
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
    act_mask: *mut c_void,
    raw: *mut f32,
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
            act_mask,
            raw,
            n as c_int,
            k as c_int,
            max_used as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn experts_decode_w2(
    stream: &Stream,
    mid_q: *const c_void,
    mid_s: *const c_void,
    act_mask: *const c_void,
    table: *const c_void,
    dst2src: *const i32,
    list: *const i32,
    used_count: *const i32,
    out: *mut f32,
    n: usize,
    k: usize,
    max_used: usize,
    max_cnt: usize,
    split_k: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_experts_decode_w2(
            mid_q,
            mid_s,
            act_mask,
            table,
            dst2src,
            list,
            used_count,
            out,
            n as c_int,
            k as c_int,
            max_used as c_int,
            max_cnt as c_int,
            split_k as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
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
    split_k: usize,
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
            split_k as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn expert_w1_mxfp4(
    stream: &Stream,
    xq: *const c_void,
    xs: *const c_void,
    table: *const c_void,
    expert_offset: *const i32,
    expert_count: *const i32,
    pair_token: *const i32,
    out_q: *mut c_void,
    out_s: *mut c_void,
    n: usize,
    k: usize,
    experts: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_expert_w1_mxfp4(
            xq,
            xs,
            table,
            expert_offset,
            expert_count,
            pair_token,
            out_q,
            out_s,
            n as c_int,
            k as c_int,
            experts as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn expert_w2_mxfp4(
    stream: &Stream,
    mid_q: *const c_void,
    mid_s: *const c_void,
    table: *const c_void,
    expert_offset: *const i32,
    expert_count: *const i32,
    out: *mut f32,
    n: usize,
    k: usize,
    experts: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_expert_w2_mxfp4(
            mid_q,
            mid_s,
            table,
            expert_offset,
            expert_count,
            out,
            n as c_int,
            k as c_int,
            experts as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn expert_w2_kmajor_mxfp4(
    stream: &Stream,
    mid_q: *const c_void,
    mid_s: *const c_void,
    table: *const c_void,
    expert_offset: *const i32,
    expert_count: *const i32,
    out: *mut f32,
    n: usize,
    k: usize,
    experts: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_expert_w2_kmajor_mxfp4(
            mid_q,
            mid_s,
            table,
            expert_offset,
            expert_count,
            out,
            n as c_int,
            k as c_int,
            experts as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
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
    check(rc)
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
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn layer_norm(
    stream: &Stream,
    x: *const c_void,
    weight: *const c_void,
    bias: *const c_void,
    out: *mut c_void,
    rows: usize,
    width: usize,
    eps: f32,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_layer_norm(
            x,
            weight,
            bias,
            out,
            rows as c_int,
            width as c_int,
            eps,
            stream.as_ptr(),
        )
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn indexer_prep(
    stream: &Stream,
    q_lin: *const c_void,
    kw_lin: *const c_void,
    k_norm_w: *const c_void,
    k_norm_b: *const c_void,
    q_fp8: *mut c_void,
    scaled_w: *mut c_void,
    index_rows: *mut c_void,
    rows: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_indexer_prep(
            q_lin,
            kw_lin,
            k_norm_w,
            k_norm_b,
            q_fp8,
            scaled_w,
            index_rows,
            rows as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

pub fn indexer_prep_k(
    stream: &Stream,
    kw_lin: *const c_void,
    k_norm_w: *const c_void,
    k_norm_b: *const c_void,
    index_rows: *mut c_void,
    rows: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_indexer_prep_k(
            kw_lin,
            k_norm_w,
            k_norm_b,
            index_rows,
            rows as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn sparse_cache_write(
    stream: &Stream,
    k: *const c_void,
    v: *const c_void,
    index_rows: *const c_void,
    kv: *mut c_void,
    k_bank: *mut c_void,
    v_bank: *mut c_void,
    indexer: *mut c_void,
    slots: *const i32,
    positions: *const i32,
    rows: usize,
    slot0: i32,
    pos0: i32,
    kv_slot_bytes: usize,
    index_slot_bytes: usize,
    fp8_kv: bool,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_sparse_cache_write(
            k,
            v,
            index_rows,
            kv,
            k_bank,
            v_bank,
            indexer,
            slots,
            positions,
            rows as c_int,
            slot0,
            pos0,
            kv_slot_bytes as i64,
            index_slot_bytes as i64,
            fp8_kv as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn score_decode(
    stream: &Stream,
    q_fp8: *const c_void,
    scaled_w: *const f32,
    index_layer: *const c_void,
    index_slot_bytes: usize,
    slots: *const i32,
    positions: *const i32,
    tree_masks: *const i32,
    tree_base: usize,
    scores: *mut f32,
    tmax: *mut i32,
    score_stride: usize,
    ntile_max: usize,
    rows: usize,
    topk: usize,
    max_vis: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_score_decode(
            q_fp8,
            scaled_w,
            index_layer,
            index_slot_bytes as i64,
            slots,
            positions,
            tree_masks,
            tree_base as c_int,
            scores,
            tmax,
            score_stride as c_int,
            ntile_max as c_int,
            rows as c_int,
            topk as c_int,
            max_vis as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn select_rows(
    stream: &Stream,
    scores: *const f32,
    tmax: *const i32,
    positions: *const i32,
    out: *mut i32,
    rows: usize,
    score_stride: usize,
    ntile_max: usize,
    topk: usize,
    idx_width: usize,
    tile: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_select_rows(
            scores,
            tmax,
            positions,
            out,
            rows as c_int,
            score_stride as c_int,
            ntile_max as c_int,
            topk as c_int,
            idx_width as c_int,
            tile as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn select_surv_tiles(
    stream: &Stream,
    tmax: *const i32,
    positions: *const i32,
    surv_tiles: *mut i32,
    surv_cnt: *mut i32,
    rows: usize,
    ntile_max: usize,
    topk: usize,
    tile: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_nemo_select_surv_tiles(
            tmax,
            positions,
            surv_tiles,
            surv_cnt,
            rows as c_int,
            ntile_max as c_int,
            topk as c_int,
            tile as c_int,
            stream.as_ptr(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn select_rows_from_surv(
    stream: &Stream,
    scores: *const f32,
    surv_tiles: *const i32,
    surv_cnt: *const i32,
    positions: *const i32,
    out: *mut i32,
    rows: usize,
    score_stride: usize,
    topk: usize,
    idx_width: usize,
    tile: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_nemo_select_rows_from_surv(
            scores,
            surv_tiles,
            surv_cnt,
            positions,
            out,
            rows as c_int,
            score_stride as c_int,
            topk as c_int,
            idx_width as c_int,
            tile as c_int,
            stream.as_ptr(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn build_union_tiles(
    stream: &Stream,
    surv_tiles: *const i32,
    surv_cnt: *const i32,
    union_tiles: *mut i32,
    union_masks: *mut c_void,
    union_cnt: *mut i32,
    rows: usize,
    topk: usize,
    n_tiles: usize,
    qblock_rows: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_nemo_build_union_tiles(
            surv_tiles,
            surv_cnt,
            union_tiles,
            union_masks,
            union_cnt,
            rows as c_int,
            topk as c_int,
            n_tiles as c_int,
            qblock_rows as c_int,
            stream.as_ptr(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn select_rows_tree(
    stream: &Stream,
    out: *mut i32,
    masks: *const i32,
    rows: usize,
    base: usize,
    idx_width: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_nemo_select_rows_tree(
            out,
            masks,
            rows as c_int,
            base as c_int,
            idx_width as c_int,
            stream.as_ptr(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn fp8_linear_serial(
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
        ty_nemo_fp8_linear_serial(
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
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn bf16_linear_serial(
    stream: &Stream,
    x: *const c_void,
    w: *const c_void,
    out: *mut c_void,
    m: usize,
    n: usize,
    k: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_bf16_linear_serial(
            x,
            w,
            out,
            m as c_int,
            n as c_int,
            k as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn score_prefill(
    stream: &Stream,
    q_fp8: *const c_void,
    scaled_w: *const f32,
    index_layer: *const c_void,
    index_slot_bytes: usize,
    slot: usize,
    pos0: usize,
    nrows: usize,
    max_vis: usize,
    ntiles: usize,
    scores: *mut f32,
    tmax: *mut i32,
    score_stride: usize,
    ntile_max: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_score_prefill(
            q_fp8,
            scaled_w,
            index_layer,
            index_slot_bytes as i64,
            slot as c_int,
            pos0 as c_int,
            nrows as c_int,
            max_vis as c_int,
            ntiles as c_int,
            scores,
            tmax,
            score_stride as c_int,
            ntile_max as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn score_prefill_tmax(
    stream: &Stream,
    q_fp8: *const c_void,
    scaled_w: *const f32,
    index_layer: *const c_void,
    index_slot_bytes: usize,
    slot: usize,
    pos0: usize,
    nrows: usize,
    max_vis: usize,
    ntiles: usize,
    tmax: *mut i32,
    ntile_max: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_nemo_score_prefill_tmax(
            q_fp8,
            scaled_w,
            index_layer,
            index_slot_bytes as i64,
            slot as c_int,
            pos0 as c_int,
            nrows as c_int,
            max_vis as c_int,
            ntiles as c_int,
            tmax,
            ntile_max as c_int,
            stream.as_ptr(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn rescore_union(
    stream: &Stream,
    q_fp8: *const c_void,
    scaled_w: *const f32,
    index_layer: *const c_void,
    index_slot_bytes: usize,
    slot: usize,
    pos0: usize,
    nrows: usize,
    max_vis: usize,
    union_tiles: *const i32,
    union_masks: *const c_void,
    union_cnt: *const i32,
    n_tiles: usize,
    scores: *mut f32,
    score_stride: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_nemo_rescore_union(
            q_fp8,
            scaled_w,
            index_layer,
            index_slot_bytes as i64,
            slot as c_int,
            pos0 as c_int,
            nrows as c_int,
            max_vis as c_int,
            union_tiles,
            union_masks,
            union_cnt,
            n_tiles as c_int,
            scores,
            score_stride as c_int,
            stream.as_ptr(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn attention_prefill(
    stream: &Stream,
    q: *const c_void,
    kv: *const c_void,
    k_bank: *const c_void,
    v_bank: *const c_void,
    kv_slot_bytes: usize,
    slot: usize,
    selected: *const i32,
    rows: usize,
    idx_width: usize,
    fp8_kv: bool,
    union_ws: *mut c_void,
    out: *mut c_void,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_attention_prefill(
            q,
            kv,
            k_bank,
            v_bank,
            kv_slot_bytes as i64,
            slot as c_int,
            selected,
            rows as c_int,
            idx_width as c_int,
            fp8_kv as c_int,
            union_ws,
            out,
            stream.as_ptr(),
        )
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn attention_decode(
    stream: &Stream,
    q: *const c_void,
    kv: *const c_void,
    k_bank: *const c_void,
    v_bank: *const c_void,
    kv_slot_bytes: usize,
    slots: *const i32,
    selected: *const i32,
    rows: usize,
    idx_width: usize,
    topk: usize,
    fp8_kv: bool,
    partial: *mut c_void,
    ml: *mut c_void,
    out: *mut c_void,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_attention_decode(
            q,
            kv,
            k_bank,
            v_bank,
            kv_slot_bytes as i64,
            slots,
            selected,
            rows as c_int,
            idx_width as c_int,
            topk as c_int,
            fp8_kv as c_int,
            partial,
            ml,
            out,
            stream.as_ptr(),
        )
    };
    check(rc)
}

pub fn head_quantize(
    stream: &Stream,
    w: *const c_void,
    q: *mut c_void,
    s: *mut c_void,
    n: usize,
    k: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_head_quantize(w, q, s, n as c_int, k as c_int, stream.as_ptr())
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn head_score(
    stream: &Stream,
    x: *const c_void,
    q: *const c_void,
    s: *const c_void,
    logits: *mut f32,
    rows: usize,
    cols: usize,
    k: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_head_score(
            x,
            q,
            s,
            logits,
            rows as c_int,
            cols as c_int,
            k as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

pub fn head_svd_quant_u(
    stream: &Stream,
    u_f32: *const f32,
    u_fp8: *mut c_void,
    u_scale: *mut f32,
    rows: usize,
    rank: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_head_svd_quant_u(
            u_f32,
            u_fp8,
            u_scale,
            rows as c_int,
            rank as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

pub fn head_svd_project(
    stream: &Stream,
    x: *const c_void,
    v_r: *const c_void,
    h_proj: *mut f32,
    rows: usize,
    rank: usize,
    hidden: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_head_svd_project(
            x,
            v_r,
            h_proj,
            rows as c_int,
            rank as c_int,
            hidden as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn head_svd_score(
    stream: &Stream,
    h_proj: *const f32,
    u_fp8: *const c_void,
    u_scale: *const f32,
    logits: *mut f32,
    rows: usize,
    cols: usize,
    rank: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_head_svd_score(
            h_proj,
            u_fp8,
            u_scale,
            logits,
            rows as c_int,
            cols as c_int,
            rank as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn head_svd_select_rescore(
    stream: &Stream,
    logits: *const f32,
    x: *const c_void,
    w: *const c_void,
    hist_buf: *mut i32,
    cand_i: *mut i32,
    cand_v: *mut f32,
    cand_scores: *mut f32,
    sm_m: *mut f32,
    sm_s: *mut f32,
    out_tok: *mut i32,
    out_prob: *mut f32,
    out_alt_tok: *mut i32,
    out_alt_prob: *mut f32,
    rows: usize,
    cols: usize,
    h: usize,
    k_short: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_head_svd_select_rescore(
            logits,
            x,
            w,
            hist_buf,
            cand_i,
            cand_v,
            cand_scores,
            sm_m,
            sm_s,
            out_tok,
            out_prob,
            out_alt_tok,
            out_alt_prob,
            rows as c_int,
            cols as c_int,
            h as c_int,
            k_short as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn head_topk(
    stream: &Stream,
    logits: *const f32,
    part_v: *mut f32,
    part_i: *mut i32,
    part_m: *mut f32,
    part_s: *mut f32,
    cand_i: *mut i32,
    cand_v: *mut f32,
    sm_m: *mut f32,
    sm_s: *mut f32,
    rows: usize,
    cols: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_head_topk(
            logits,
            part_v,
            part_i,
            part_m,
            part_s,
            cand_i,
            cand_v,
            sm_m,
            sm_s,
            rows as c_int,
            cols as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

#[allow(clippy::too_many_arguments)]
pub fn head_rescore(
    stream: &Stream,
    x: *const c_void,
    w: *const c_void,
    cand_i: *const i32,
    cand_v: *const f32,
    sm_m: *const f32,
    sm_s: *const f32,
    cand_scores: *mut f32,
    out_tok: *mut i32,
    out_prob: *mut f32,
    out_alt_tok: *mut i32,
    out_alt_prob: *mut f32,
    rows: usize,
    cols: usize,
    h: usize,
) -> CudaResult<()> {
    let rc = unsafe {
        ty_nemo_head_rescore(
            x,
            w,
            cand_i,
            cand_v,
            sm_m,
            sm_s,
            cand_scores,
            out_tok,
            out_prob,
            out_alt_tok,
            out_alt_prob,
            rows as c_int,
            cols as c_int,
            h as c_int,
            stream.as_ptr(),
        )
    };
    check(rc)
}

/// Quantise the raw BF16 output head into the certified INT8 screen copy.
#[allow(clippy::too_many_arguments)]
pub fn head_screen_quantize(
    stream: &Stream,
    w: *const c_void,
    q: *mut c_void,
    scale: *mut f32,
    err: *mut f32,
    vocab: usize,
    hidden: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_nemo_head_screen_quantize(
            w,
            q,
            scale,
            err,
            vocab as c_int,
            hidden as c_int,
            stream.as_ptr(),
        )
    })
}

/// Per-row L1 norms of the hidden rows used by the screen margin.
#[allow(clippy::too_many_arguments)]
pub fn head_screen_l1(
    stream: &Stream,
    x: *const c_void,
    l1: *mut f32,
    rows: usize,
    hidden: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_nemo_head_screen_l1(
            x,
            l1,
            rows as c_int,
            hidden as c_int,
            stream.as_ptr(),
        )
    })
}

/// Certified logit interval screen over every vocabulary row.
#[allow(clippy::too_many_arguments)]
pub fn head_screen_score(
    stream: &Stream,
    x: *const c_void,
    q: *const c_void,
    scale: *const f32,
    err: *const f32,
    l1: *const f32,
    hi_out: *mut f32,
    block_max: *mut f32,
    rows: usize,
    hidden: usize,
    vocab: usize,
    nblocks: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_nemo_head_screen_score(
            x,
            q,
            scale,
            err,
            l1,
            hi_out,
            block_max,
            rows as c_int,
            hidden as c_int,
            vocab as c_int,
            nblocks as c_int,
            stream.as_ptr(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn head_screen_threshold(
    stream: &Stream,
    block_max: *const f32,
    threshold: *mut f32,
    counts: *mut i32,
    rows: usize,
    nblocks: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_nemo_head_screen_threshold(
            block_max,
            threshold,
            counts,
            rows as c_int,
            nblocks as c_int,
            stream.as_ptr(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn head_screen_select(
    stream: &Stream,
    hi_out: *const f32,
    threshold: *const f32,
    cands: *mut i32,
    counts: *mut i32,
    rows: usize,
    vocab: usize,
    cap: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_nemo_head_screen_select(
            hi_out,
            threshold,
            cands,
            counts,
            rows as c_int,
            vocab as c_int,
            cap as c_int,
            stream.as_ptr(),
        )
    })
}

#[allow(clippy::too_many_arguments)]
pub fn head_screen_rescore(
    stream: &Stream,
    x: *const c_void,
    w: *const c_void,
    cands: *const i32,
    counts: *const i32,
    clog: *mut f32,
    rows: usize,
    vocab: usize,
    hidden: usize,
    cap: usize,
    max_count: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_nemo_head_screen_rescore(
            x,
            w,
            cands,
            counts,
            clog,
            rows as c_int,
            vocab as c_int,
            hidden as c_int,
            cap as c_int,
            max_count as c_int,
            stream.as_ptr(),
        )
    })
}

pub fn head_screen_fill(stream: &Stream, out: *mut f32, n: usize) -> CudaResult<()> {
    check(unsafe { ty_nemo_head_screen_fill(out, n as c_int, stream.as_ptr()) })
}
