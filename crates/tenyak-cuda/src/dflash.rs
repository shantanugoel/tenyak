//! FFI over the DFlash2 draft-model kernels (`kernels/tenyak_dflash.cu`).
//! Layouts are documented at the top of the `.cu` file.

use std::os::raw::{c_int, c_void};

use crate::{CudaResult, Stream};

extern "C" {
    fn ty_df_tap_copy(
        src: *const c_void,
        dst: *mut c_void,
        rows: c_int,
        h: c_int,
        ntap: c_int,
        tap: c_int,
        s: *mut c_void,
    ) -> c_int;
    fn ty_df_qk_norm_rope(
        qkv: *mut c_void,
        rows: c_int,
        ld: c_int,
        qw: *const c_void,
        kw: *const c_void,
        pos0: c_int,
        theta: f32,
        eps: f32,
        s: *mut c_void,
    ) -> c_int;
    fn ty_df_qk_norm_rope_ex(
        qkv: *mut c_void,
        rows: c_int,
        ld: c_int,
        qw: *const c_void,
        kw: *const c_void,
        nq: c_int,
        nkv: c_int,
        hd: c_int,
        pos0: c_int,
        theta: f32,
        eps: f32,
        s: *mut c_void,
    ) -> c_int;
    fn ty_df_ctx_write(
        kv: *const c_void,
        n: c_int,
        nlayer: c_int,
        kw: *const c_void,
        pos: *const c_int,
        slot: *const c_int,
        cache: *mut c_void,
        ring: c_int,
        theta: f32,
        eps: f32,
        s: *mut c_void,
    ) -> c_int;
    fn ty_df_ctx_write_ex(
        k_src: *const c_void,
        v_src: *const c_void,
        n: c_int,
        kw: *const c_void,
        pos: *const c_int,
        slot: *const c_int,
        cache_k: *mut c_void,
        cache_v: *mut c_void,
        interleaved: c_int,
        slot_stride_k: usize,
        slot_stride_v: usize,
        cap: c_int,
        nkv: c_int,
        hd: c_int,
        kv_src_stride: usize,
        theta: f32,
        eps: f32,
        s: *mut c_void,
    ) -> c_int;
    fn ty_df_ctx_write_kvq(
        kv: *const c_void,
        n: c_int,
        kw: *const c_void,
        pos: *const c_int,
        slot: *const c_int,
        cache_k: *mut c_void,
        cache_v: *mut c_void,
        slot_bytes: usize,
        nkv: c_int,
        hd: c_int,
        theta: f32,
        eps: f32,
        s: *mut c_void,
    ) -> c_int;
    fn ty_df_conv(
        x: *const c_void,
        proj: *const c_void,
        side: c_int,
        base: *const c_void,
        out: *mut c_void,
        rows: c_int,
        block: c_int,
        h: c_int,
        group: c_int,
        s: *mut c_void,
    ) -> c_int;
    fn ty_df_attn(
        qkv: *const c_void,
        ld: c_int,
        cache_l: *const c_void,
        ring: c_int,
        a: c_int,
        rows: c_int,
        window: c_int,
        nsplit: c_int,
        scratch_ml: *mut c_void,
        scratch_acc: *mut c_void,
        out: *mut c_void,
        s: *mut c_void,
    ) -> c_int;
    fn ty_df_attn_ex(
        qkv: *const c_void,
        ld: c_int,
        cache_k: *const c_void,
        cache_v: *const c_void,
        interleaved: c_int,
        ring: c_int,
        a: c_int,
        rows: c_int,
        window: c_int,
        is_causal: c_int,
        window_anchor_at_start: c_int,
        nq: c_int,
        nkv: c_int,
        hd: c_int,
        nsplit: c_int,
        scratch_ml: *mut c_void,
        scratch_acc: *mut c_void,
        out: *mut c_void,
        s: *mut c_void,
    ) -> c_int;
    fn ty_df_attn_kvq(
        qkv: *const c_void,
        ld: c_int,
        cache_k: *const c_void,
        cache_v: *const c_void,
        row_bytes: usize,
        a: c_int,
        rows: c_int,
        nq: c_int,
        nkv: c_int,
        hd: c_int,
        nsplit: c_int,
        scratch_ml: *mut c_void,
        scratch_acc: *mut c_void,
        out: *mut c_void,
        s: *mut c_void,
    ) -> c_int;
    fn ty_df_topk16(
        x: *const c_void,
        rows: c_int,
        cols: c_int,
        ld: c_int,
        scratch_v: *mut c_void,
        scratch_i: *mut c_void,
        out_v: *mut f32,
        out_i: *mut c_int,
        s: *mut c_void,
    ) -> c_int;
    fn ty_df_select(
        cand: *const c_int,
        unary: *const f32,
        hp: *const c_void,
        p: *const c_void,
        sc: *const c_void,
        rank: c_int,
        n: c_int,
        anchor: *const c_int,
        out: *mut c_int,
        s: *mut c_void,
    ) -> c_int;
    fn ty_df_add_offset(ix: *mut c_void, n: c_int, off: c_int, stream: *mut c_void) -> c_int;
    fn ty_df_merge16(
        va: *const c_void,
        ia: *const c_void,
        vb: *const c_void,
        ib: *const c_void,
        out_v: *mut c_void,
        out_i: *mut c_void,
        rows: c_int,
        s: *mut c_void,
    ) -> c_int;
    fn ty_dspark_mix_rmsnorm(
        taps: *const c_void,
        alpha_f32: *const f32,
        norm_w: *const c_void,
        out: *mut c_void,
        rows: c_int,
        ntaps: c_int,
        h: c_int,
        eps: f32,
        s: *mut c_void,
    ) -> c_int;
    fn ty_dspark_mix_rmsnorm_indexed(
        taps: *const c_void,
        alpha_f32: *const f32,
        norm_w: *const c_void,
        out: *mut c_void,
        rows: c_int,
        ntaps: c_int,
        h: c_int,
        eps: f32,
        src_row_idx_opt: *const c_int,
        dst_row_idx_opt: *const c_int,
        s: *mut c_void,
    ) -> c_int;
    fn ty_dspark_swiglu_concat(
        gu: *const c_void,
        out: *mut c_void,
        rows: c_int,
        inter: c_int,
        s: *mut c_void,
    ) -> c_int;
    fn ty_dspark_build_block_embeds(
        anchor_embed: *const c_void,
        embed_norm_w: *const c_void,
        mask_embed: *const c_void,
        out: *mut c_void,
        bs: c_int,
        block_size: c_int,
        h: c_int,
        eps: f32,
        s: *mut c_void,
    ) -> c_int;
    fn ty_dspark_rnn_inputs(
        state: *const c_void,
        prev_tokens: *const c_int,
        markov_w1: *const c_void,
        hidden: *const c_void,
        f_rnn: *const c_void,
        out: *mut c_void,
        bs: c_int,
        rank: c_int,
        h: c_int,
        hidden_stride: c_int,
        s: *mut c_void,
    ) -> c_int;
    fn ty_dspark_rnn_gates(
        proj: *const c_void,
        state: *const c_void,
        new_state: *mut c_void,
        latent: *mut c_void,
        bs: c_int,
        rank: c_int,
        s: *mut c_void,
    ) -> c_int;
    fn ty_dspark_fold_fp64(
        unembed: *const c_void,
        hidden_out_w: *const c_void,
        hidden_out_b: *const c_void,
        fold_w: *mut c_void,
        fold_b: *mut c_void,
        vocab: c_int,
        h: c_int,
        rank: c_int,
        s: *mut c_void,
    ) -> c_int;
    fn ty_dspark_fold_step_argmax_ex(
        base_logits: *const c_void,
        base_is_f32: c_int,
        base_tail_opt: *const c_void,
        tail_start: c_int,
        tail_len: c_int,
        ld_tail: c_int,
        latent: *const c_void,
        fold_w: *const c_void,
        fold_b: *const c_void,
        out_tok: *mut c_int,
        out_prob_opt: *mut f32,
        out_logits_f32_opt: *mut f32,
        scratch_val: *mut c_void,
        scratch_idx: *mut c_void,
        bs: c_int,
        prefix_cols: c_int,
        ld_base: c_int,
        rank: c_int,
        softcap: f32,
        s: *mut c_void,
    ) -> c_int;
}

fn check(rc: c_int) -> CudaResult<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(rc)
    }
}

/// `dst[r, tap*h ..] = src[r, ..]` for `rows` rows (`dst` row stride `ntap*h`).
pub fn tap_copy(
    s: &Stream,
    src: *const c_void,
    dst: *mut c_void,
    rows: usize,
    h: usize,
    ntap: usize,
    tap: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_df_tap_copy(
            src,
            dst,
            rows as c_int,
            h as c_int,
            ntap as c_int,
            tap as c_int,
            s.as_ptr(),
        )
    })
}

/// Per-head RMSNorm + NeoX rope of the q and k heads of a `[rows, ld]` qkv block, in place.
pub fn qk_norm_rope(
    s: &Stream,
    qkv: *mut c_void,
    rows: usize,
    ld: usize,
    qw: *const c_void,
    kw: *const c_void,
    pos0: usize,
    theta: f32,
    eps: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_df_qk_norm_rope(
            qkv,
            rows as c_int,
            ld as c_int,
            qw,
            kw,
            pos0 as c_int,
            theta,
            eps,
            s.as_ptr(),
        )
    })
}

/// k_norm + rope the context K of every layer and store K/V into the per-slot ring.
pub fn ctx_write(
    s: &Stream,
    kv: *const c_void,
    n: usize,
    nlayer: usize,
    kw: *const c_void,
    pos: *const c_int,
    slot: *const c_int,
    cache: *mut c_void,
    ring: usize,
    theta: f32,
    eps: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_df_ctx_write(
            kv,
            n as c_int,
            nlayer as c_int,
            kw,
            pos,
            slot,
            cache,
            ring as c_int,
            theta,
            eps,
            s.as_ptr(),
        )
    })
}

/// Grouped dynamic conv, `side` 0 (input) or 1 (output).
pub fn conv(
    s: &Stream,
    x: *const c_void,
    proj: *const c_void,
    side: usize,
    base: *const c_void,
    out: *mut c_void,
    rows: usize,
    block: usize,
    h: usize,
    group: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_df_conv(
            x,
            proj,
            side as c_int,
            base,
            out,
            rows as c_int,
            block as c_int,
            h as c_int,
            group as c_int,
            s.as_ptr(),
        )
    })
}

/// Block attention over the ring + the causal block.
pub fn attn(
    s: &Stream,
    qkv: *const c_void,
    ld: usize,
    cache_l: *const c_void,
    ring: usize,
    a: usize,
    rows: usize,
    window: usize,
    nsplit: usize,
    scratch_ml: *mut c_void,
    scratch_acc: *mut c_void,
    out: *mut c_void,
) -> CudaResult<()> {
    check(unsafe {
        ty_df_attn(
            qkv,
            ld as c_int,
            cache_l,
            ring as c_int,
            a as c_int,
            rows as c_int,
            window as c_int,
            nsplit as c_int,
            scratch_ml,
            scratch_acc,
            out,
            s.as_ptr(),
        )
    })
}

/// Row-wise top-16 (descending) over the first `cols` of a `[rows, ld]` bf16 matrix.
pub fn topk16(
    s: &Stream,
    x: *const c_void,
    rows: usize,
    cols: usize,
    ld: usize,
    scratch_v: *mut c_void,
    scratch_i: *mut c_void,
    out_v: *mut f32,
    out_i: *mut c_int,
) -> CudaResult<()> {
    check(unsafe {
        ty_df_topk16(
            x,
            rows as c_int,
            cols as c_int,
            ld as c_int,
            scratch_v,
            scratch_i,
            out_v,
            out_i,
            s.as_ptr(),
        )
    })
}

/// Greedy walk of the candidate selector's lattice.
/// Merge two top-16 sets per row into the row's top-16 (descending).
/// Add `off` to each of `n` ints in place.  Used to rebase the control-token
/// topk's slice-relative column indices to real token ids.
pub fn add_offset(s: &Stream, ix: *mut c_int, n: usize, off: i32) -> CudaResult<()> {
    check(unsafe { ty_df_add_offset(ix as *mut c_void, n as c_int, off as c_int, s.as_ptr()) })
}

pub fn merge16(
    s: &Stream,
    va: *const c_void,
    ia: *const c_void,
    vb: *const c_void,
    ib: *const c_void,
    out_v: *mut f32,
    out_i: *mut c_int,
    rows: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_df_merge16(
            va,
            ia,
            vb,
            ib,
            out_v as *mut c_void,
            out_i as *mut c_void,
            rows as c_int,
            s.as_ptr(),
        )
    })
}

pub fn select(
    s: &Stream,
    cand: *const c_int,
    unary: *const f32,
    hp: *const c_void,
    p: *const c_void,
    sc: *const c_void,
    rank: usize,
    n: usize,
    anchor: *const c_int,
    out: *mut c_int,
) -> CudaResult<()> {
    check(unsafe {
        ty_df_select(
            cand,
            unary,
            hp,
            p,
            sc,
            rank as c_int,
            n as c_int,
            anchor,
            out,
            s.as_ptr(),
        )
    })
}

/// Scratch the topk kernels need, in bytes: (values, indices).
pub fn topk_scratch_bytes(rows: usize) -> (usize, usize) {
    (rows * 32 * 16 * 4, rows * 32 * 16 * 4)
}

/// Generalized per-head RMSNorm + NeoX RoPE for arbitrary `(nq, nkv)` and `hd in {64, 128}`.
#[allow(clippy::too_many_arguments)]
pub fn qk_norm_rope_ex(
    s: &Stream,
    qkv: *mut c_void,
    rows: usize,
    ld: usize,
    qw: *const c_void,
    kw: *const c_void,
    nq: usize,
    nkv: usize,
    hd: usize,
    pos0: usize,
    theta: f32,
    eps: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_df_qk_norm_rope_ex(
            qkv,
            rows as c_int,
            ld as c_int,
            qw,
            kw,
            nq as c_int,
            nkv as c_int,
            hd as c_int,
            pos0 as c_int,
            theta,
            eps,
            s.as_ptr(),
        )
    })
}

/// Generalized context K/V write supporting interleaved ring (`interleaved = true, cap > 0`)
/// or separate K/V bank (`interleaved = false, cap = 0`). `slot_stride_k/v` and
/// `kv_src_stride` are in bf16 elements (pass `0` for `kv_src_stride` to default to `nkv * hd`,
/// or `2 * nkv * hd` with `v_src == null` when K and V are packed per row).
#[allow(clippy::too_many_arguments)]
pub fn ctx_write_ex(
    s: &Stream,
    k_src: *const c_void,
    v_src: *const c_void,
    n: usize,
    kw: *const c_void,
    pos: *const c_int,
    slot: *const c_int,
    cache_k: *mut c_void,
    cache_v: *mut c_void,
    interleaved: bool,
    slot_stride_k: usize,
    slot_stride_v: usize,
    cap: usize,
    nkv: usize,
    hd: usize,
    kv_src_stride: usize,
    theta: f32,
    eps: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_df_ctx_write_ex(
            k_src,
            v_src,
            n as c_int,
            kw,
            pos,
            slot,
            cache_k,
            cache_v,
            interleaved as c_int,
            slot_stride_k,
            slot_stride_v,
            cap as c_int,
            nkv as c_int,
            hd as c_int,
            kv_src_stride,
            theta,
            eps,
            s.as_ptr(),
        )
    })
}

/// Normalize and rotate K, then write packed BF16 K/V source rows into the
/// separate FP8 context banks. The per-slot destination stride is in bytes.
#[allow(clippy::too_many_arguments)]
pub fn ctx_write_kvq(
    s: &Stream,
    kv: *const c_void,
    n: usize,
    kw: *const c_void,
    pos: *const c_int,
    slot: *const c_int,
    cache_k: *mut c_void,
    cache_v: *mut c_void,
    slot_bytes: usize,
    nkv: usize,
    hd: usize,
    theta: f32,
    eps: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_df_ctx_write_kvq(
            kv, n as c_int, kw, pos, slot, cache_k, cache_v, slot_bytes,
            nkv as c_int, hd as c_int, theta, eps, s.as_ptr(),
        )
    })
}

/// Generalized block attention over context cache + block (`is_causal` / `window_anchor_at_start`).
/// Pass `window = 0` for full (non-windowed) attention.
#[allow(clippy::too_many_arguments)]
pub fn attn_ex(
    s: &Stream,
    qkv: *const c_void,
    ld: usize,
    cache_k: *const c_void,
    cache_v: *const c_void,
    interleaved: bool,
    ring: usize,
    a: usize,
    rows: usize,
    window: usize,
    is_causal: bool,
    window_anchor_at_start: bool,
    nq: usize,
    nkv: usize,
    hd: usize,
    nsplit: usize,
    scratch_ml: *mut c_void,
    scratch_acc: *mut c_void,
    out: *mut c_void,
) -> CudaResult<()> {
    check(unsafe {
        ty_df_attn_ex(
            qkv,
            ld as c_int,
            cache_k,
            cache_v,
            interleaved as c_int,
            ring as c_int,
            a as c_int,
            rows as c_int,
            window as c_int,
            is_causal as c_int,
            window_anchor_at_start as c_int,
            nq as c_int,
            nkv as c_int,
            hd as c_int,
            nsplit as c_int,
            scratch_ml,
            scratch_acc,
            out,
            s.as_ptr(),
        )
    })
}

/// Full, noncausal DSpark attention over separate FP8 context K/V rows and
/// the BF16 draft block. `ld` counts BF16 elements, `row_bytes` counts bytes.
#[allow(clippy::too_many_arguments)]
pub fn attn_kvq(
    s: &Stream,
    qkv: *const c_void,
    ld: usize,
    cache_k: *const c_void,
    cache_v: *const c_void,
    row_bytes: usize,
    a: usize,
    rows: usize,
    nq: usize,
    nkv: usize,
    hd: usize,
    nsplit: usize,
    scratch_ml: *mut c_void,
    scratch_acc: *mut c_void,
    out: *mut c_void,
) -> CudaResult<()> {
    check(unsafe {
        ty_df_attn_kvq(
            qkv, ld as c_int, cache_k, cache_v, row_bytes, a as c_int, rows as c_int,
            nq as c_int, nkv as c_int, hd as c_int, nsplit as c_int, scratch_ml,
            scratch_acc, out, s.as_ptr(),
        )
    })
}

/// Mix `[rows, ntaps, h]` bf16 taps by `alpha_f32[ntaps]` and apply plain RMSNorm (`norm_w`).
#[allow(clippy::too_many_arguments)]
pub fn dspark_mix_rmsnorm(
    s: &Stream,
    taps: *const c_void,
    alpha_f32: *const f32,
    norm_w: *const c_void,
    out: *mut c_void,
    rows: usize,
    ntaps: usize,
    h: usize,
    eps: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_dspark_mix_rmsnorm(
            taps,
            alpha_f32,
            norm_w,
            out,
            rows as c_int,
            ntaps as c_int,
            h as c_int,
            eps,
            s.as_ptr(),
        )
    })
}

/// Mix indexed `[*, ntaps, h]` bf16 taps by `alpha_f32[ntaps]` and apply plain RMSNorm (`norm_w`),
/// reading from `src_row_idx_opt[r]` (or `r` if null) and writing to `dst_row_idx_opt[r]` (or `r` if null).
#[allow(clippy::too_many_arguments)]
pub fn dspark_mix_rmsnorm_indexed(
    s: &Stream,
    taps: *const c_void,
    alpha_f32: *const f32,
    norm_w: *const c_void,
    out: *mut c_void,
    rows: usize,
    ntaps: usize,
    h: usize,
    eps: f32,
    src_row_idx_opt: *const c_int,
    dst_row_idx_opt: *const c_int,
) -> CudaResult<()> {
    check(unsafe {
        ty_dspark_mix_rmsnorm_indexed(
            taps,
            alpha_f32,
            norm_w,
            out,
            rows as c_int,
            ntaps as c_int,
            h as c_int,
            eps,
            src_row_idx_opt,
            dst_row_idx_opt,
            s.as_ptr(),
        )
    })
}

/// Fused SwiGLU over packed `[rows, 2 * inter]` BF16 (`[gate | up]` per row) -> `[rows, inter]` BF16.
pub fn dspark_swiglu_concat(
    s: &Stream,
    gu: *const c_void,
    out: *mut c_void,
    rows: usize,
    inter: usize,
) -> CudaResult<()> {
    check(unsafe { ty_dspark_swiglu_concat(gu, out, rows as c_int, inter as c_int, s.as_ptr()) })
}

/// Build `[bs * block_size, h]` draft block embeddings (`embed_norm(anchor)` at row 0, `mask_embed` elsewhere).
#[allow(clippy::too_many_arguments)]
pub fn dspark_build_block_embeds(
    s: &Stream,
    anchor_embed: *const c_void,
    embed_norm_w: *const c_void,
    mask_embed: *const c_void,
    out: *mut c_void,
    bs: usize,
    block_size: usize,
    h: usize,
    eps: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_dspark_build_block_embeds(
            anchor_embed,
            embed_norm_w,
            mask_embed,
            out,
            bs as c_int,
            block_size as c_int,
            h as c_int,
            eps,
            s.as_ptr(),
        )
    })
}

/// Concatenate `[state, markov_w1[prev_tokens], hidden, f_rnn]` into `[bs, 2*rank + 2*h]`.
/// Passing `state == null` writes zeros for the initial state slice.
#[allow(clippy::too_many_arguments)]
pub fn dspark_rnn_inputs(
    s: &Stream,
    state: *const c_void,
    prev_tokens: *const c_int,
    markov_w1: *const c_void,
    hidden: *const c_void,
    f_rnn: *const c_void,
    out: *mut c_void,
    bs: usize,
    rank: usize,
    h: usize,
    hidden_stride: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_dspark_rnn_inputs(
            state,
            prev_tokens,
            markov_w1,
            hidden,
            f_rnn,
            out,
            bs as c_int,
            rank as c_int,
            h as c_int,
            hidden_stride as c_int,
            s.as_ptr(),
        )
    })
}

/// Apply DSpark Markov RNN gating with exact intermediate BF16 roundings.
/// Passing `state == null` treats the input state as zero.
pub fn dspark_rnn_gates(
    s: &Stream,
    proj: *const c_void,
    state: *const c_void,
    new_state: *mut c_void,
    latent: *mut c_void,
    bs: usize,
    rank: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_dspark_rnn_gates(
            proj,
            state,
            new_state,
            latent,
            bs as c_int,
            rank as c_int,
            s.as_ptr(),
        )
    })
}

/// Pre-fold `unembed[:vocab, h]` with `hidden_out_w[h, rank]` and `hidden_out_b[h]` in FP64 -> BF16.
#[allow(clippy::too_many_arguments)]
pub fn dspark_fold_fp64(
    s: &Stream,
    unembed: *const c_void,
    hidden_out_w: *const c_void,
    hidden_out_b: *const c_void,
    fold_w: *mut c_void,
    fold_b: *mut c_void,
    vocab: usize,
    h: usize,
    rank: usize,
) -> CudaResult<()> {
    check(unsafe {
        ty_dspark_fold_fp64(
            unembed,
            hidden_out_w,
            hidden_out_b,
            fold_w,
            fold_b,
            vocab as c_int,
            h as c_int,
            rank as c_int,
            s.as_ptr(),
        )
    })
}

/// Two-slice fused Markov fold step + argmax + optional softmax probability `p(tok)`.
#[allow(clippy::too_many_arguments)]
pub fn dspark_fold_step_argmax_ex(
    s: &Stream,
    base_logits: *const c_void,
    base_is_f32: bool,
    base_tail_opt: *const c_void,
    tail_start: usize,
    tail_len: usize,
    ld_tail: usize,
    latent: *const c_void,
    fold_w: *const c_void,
    fold_b: *const c_void,
    out_tok: *mut c_int,
    out_prob_opt: *mut f32,
    out_logits_f32_opt: *mut f32,
    scratch_val: *mut c_void,
    scratch_idx: *mut c_void,
    bs: usize,
    prefix_cols: usize,
    ld_base: usize,
    rank: usize,
    softcap: f32,
) -> CudaResult<()> {
    check(unsafe {
        ty_dspark_fold_step_argmax_ex(
            base_logits,
            base_is_f32 as c_int,
            base_tail_opt,
            tail_start as c_int,
            tail_len as c_int,
            ld_tail as c_int,
            latent,
            fold_w,
            fold_b,
            out_tok,
            out_prob_opt,
            out_logits_f32_opt,
            scratch_val,
            scratch_idx,
            bs as c_int,
            prefix_cols as c_int,
            ld_base as c_int,
            rank as c_int,
            softcap,
            s.as_ptr(),
        )
    })
}

/// Scratch bytes `(values, indices)` required by [`dspark_fold_step_argmax_ex`]
/// (sized for value + online softmax `(max, sumexp)` per chunk).
pub fn dspark_fold_scratch_bytes(bs: usize) -> (usize, usize) {
    (bs * 256 * 3 * 4, bs * 256 * 4)
}
