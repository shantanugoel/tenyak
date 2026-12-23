/*
 * tenyak_api.h -- the C ABI between the CUDA kernels (kernels/*.cu) and Rust
 * (crates/tenyak-cuda/src/*.rs).
 *
 * Every .cu that defines an extern "C" function (all but the skinny shards
 * tenyak_skinny_s*.cu and tenyak_skinny_coded_s*.cu, which define none) includes this header first, so nvcc
 * itself rejects a definition whose parameter types, constness, arity or
 * return type differ from the prototype here, and -Werror=missing-declarations (build.rs) rejects an
 * extern "C" definition that has no prototype. build.rs checks the Rust side:
 * every `extern "C"` declaration in crates/tenyak-cuda/src/*.rs must match the
 * prototype of the same name, and every prototype below must have a Rust
 * declaration unless it is marked TY_CUDA_ONLY (CUDA-internal: called across
 * translation units, or by a hand-built test, never from Rust). A mismatch
 * fails the build with both signatures.
 *
 * Style (the checker's parser is strict): one prototype per statement,
 * `ret name(type name, ...);`, `void` for an empty list, types only from this
 * table -- void, char, int, float, size_t, long long, int64_t,
 * unsigned long long, uint64_t, TyLt -- with `const` and `*` (`void **` is the
 * deepest). Write the parameter names; they are not compared but they are the
 * documentation. Add a new `extern "C"` function here (in the section of the
 * .cu that defines it) before writing the definition.
 *
 * Not here: C++-only declarations (tenyak_skinny_launch.h) and the device
 * descriptor structs copied as raw bytes (SconvDesc, pinned by static_asserts
 * in tenyak_inkling2_misc.cu and const asserts in inkling2.rs).
 */
#pragma once
#include <stddef.h>
#include <stdint.h>

/* marks a prototype with no Rust binding */
#define TY_CUDA_ONLY

/* The exactness window: up to this many rows, every kernel on the speculative verify path computes
 * each row as a one-row call does, so speculative output == plain output (`rowinv` checks it).
 * Mirrors tenyak_engine::ROW_INVARIANT_MAX_T (a Rust unit test checks the two agree). Kernel
 * template capacities that merely equal it (skinny launch_m<1..16>, HC small T <= 16, the Inkling
 * lm-head launch_lm_m<1..16>) stay literals, each guarded by a static_assert. */
#define TY_ROW_INVARIANT_MAX_T 16

#ifdef __cplusplus
extern "C" {
#endif

/* opaque cuBLASLt matmul handle (defined in tenyak_shim.cu, LtHandle in Rust) */
typedef struct TyLt TyLt;

/* ---- tenyak_nemochonk.cu ---- */
int ty_nemo_mtp_norm(const void *x, const void *weight, void *out, int rows, int h, float eps,
                     void *stream);
int ty_nemo_mtp_add_norm(const void *a, const void *b, const void *weight, void *residual,
                         void *out, int rows, int h, float eps, void *stream);
int ty_nemo_gdp_decode(const void *projection, const void *conv_weight, const void *a_log,
                       const void *dt_bias, const void *norm_weight, const int *slots,
                       const int *banks, const int *group_starts, int ngroups, void *conv_bank0,
                       void *conv_bank1, float *state_bank0, float *state_bank1, void *qkv,
                       void *recurrent, void *out, float *g_capture, float *beta_capture,
                       int rows, void *stream);
int ty_nemo_gdp_decode_tree(const void *projection, const void *conv_weight, const void *a_log,
                            const void *dt_bias, const void *norm_weight, const int *slots,
                            const int *banks, void *conv_bank0, void *conv_bank1,
                            float *state_bank0, float *state_bank1, void *qkv, void *recurrent,
                            void *out, float *g_capture, float *beta_capture, int rows,
                            int primary_len, int alt_row, void *stream);

int ty_nemo_gdp_prefill(const void *projection, const void *conv_weight, const void *a_log,
                        const void *dt_bias, const void *norm_weight, void *conv_in, void *conv_out,
                        const float *state_in, float *state_out, void *expanded, float *state_work,
                        void *workspace, size_t workspace_bytes, void *out, float *g_capture,
                        float *beta_capture, int rows, void *stream);

int ty_nemo_residual(void *streams, const void *write_logit, const void *retention_logit,
                      const void *update, const void *extra, const void *read_logit,
                      const void *weight, void *out, float *mix, const void *read2_logit,
                      const void *weight2, void *out2, float *mix2, int rows, int h, void *stream);

int ty_nemo_mxfp8_quant(const void *x, void *q, void *s, int rows, int k, void *stream);
int ty_nemo_act_quant(const void *h, void *q, void *s, int rows, int cols, void *stream);
int ty_nemo_fp8_linear_decode(const void *xq, const void *xs, const void *wq, const void *ws,
                              void *out, int rows, int n, int k, void *stream);
int ty_nemo_stacked_decode(const void *x, const void *w, float *router, void *latent, int rows,
                           int experts, int latent_n, int hidden, void *stream);
int ty_nemo_router_topk(const float *logits, const float *bias, float *weights, int *indices,
                        int T, int E, int top_k, float route_scale, void *stream);
int ty_nemo_stacked_split(const float *tmp, float *router, void *latent, int rows, int experts,
                          int latent_n, void *stream);
int ty_nemo_decode_group(const int *topk_ids, int *dst2src, int *pair_token, int *list,
                         int *used_count, int rows, int topk, int experts, void *stream);
int ty_nemo_repack_w2_q(const void *src, void *dst, int experts, int n, int k, void *stream);
int ty_nemo_repack_w2_s(const void *src, void *dst, int experts, int n, int k, void *stream);
int ty_nemo_experts_decode_w1(const void *xq, const void *xs, const void *table,
                              const int *dst2src, const int *pair_token, const int *list,
                              const int *used_count, void *out_q, void *out_s, void *act_mask,
                              float *raw, int n, int k, int max_used, void *stream);
int ty_nemo_experts_decode_w2(const void *mid_q, const void *mid_s, const void *act_mask,
                              const void *table, const int *dst2src, const int *list,
                              const int *used_count, float *out, int n, int k, int max_used,
                              int max_cnt, int split_k, void *stream);
int ty_nemo_moe_combine_norm(const float *y2, const int *src2dst, const float *topk_w,
                             const void *norm_w, float *latent_sum, void *normed, int rows,
                             int topk, int latent, int split_k, void *stream);
int ty_nemo_head_quantize(const void *w, void *q, void *s, int n, int k, void *stream);
int ty_nemo_head_score(const void *x, const void *q, const void *s, float *logits, int rows,
                       int cols, int k, void *stream);
int ty_nemo_head_svd_quant_u(const float *u_f32, void *u_fp8, float *u_scale, int rows, int rank,
                             void *stream);
int ty_nemo_head_svd_project(const void *x, const void *v_r, float *h_proj, int rows, int rank,
                             int hidden, void *stream);
int ty_nemo_head_svd_score(const float *h_proj, const void *u_fp8, const float *u_scale,
                           float *logits, int rows, int cols, int rank, void *stream);
int ty_nemo_head_svd_select_rescore(const float *logits, const void *x, const void *w,
                                    int *hist_buf, int *cand_i, float *cand_v, float *cand_scores,
                                    float *sm_m, float *sm_s, int *out_tok, float *out_prob,
                                    int *out_alt_tok, float *out_alt_prob, int rows, int cols,
                                    int h, int k_short, void *stream);
int ty_nemo_head_topk(const float *logits, float *part_v, int *part_i, float *part_m,
                      float *part_s, int *cand_i, float *cand_v, float *sm_m, float *sm_s,
                      int rows, int cols, void *stream);
int ty_nemo_head_rescore(const void *x, const void *w, const int *cand_i, const float *cand_v,
                         const float *sm_m, const float *sm_s, float *cand_scores,
                         int *out_tok, float *out_prob, int *out_alt_tok, float *out_alt_prob,
                         int rows, int cols, int h, void *stream);

/* ---- tenyak_nemochonk_coded.cu ---- */
TY_CUDA_ONLY int ty_skinny_gemm_coded_extra(const void *x, const void *cw, const void *rawtab,
                                            int base, int ks, int nblk, void *y, int m, int n,
                                            int k, void *stream);
TY_CUDA_ONLY int ty_nemo_lm_head_f32_coded_extra(const void *x, const void *cw,
                                                 const void *rawtab, int base, int ks, int nblk,
                                                 float *out, int m, int n, int k, float cap,
                                                 void *stream);
int ty_nemo_stacked_decode_coded(const void *x, const void *cw, const void *rawtab, int base,
                                 int ks, int nblk, float *router, void *latent, int rows,
                                 int experts, int latent_n, int hidden, void *stream);

/* ---- tenyak_nemochonk_sparse.cu ---- */
int ty_nemo_fp8_linear_serial(const void *xq, const void *xs, const void *wq, const void *ws,
                              void *out, int M, int N, int K, void *stream);
int ty_nemo_bf16_linear_serial(const void *x, const void *w, void *out, int M, int N, int K,
                              void *stream);
int ty_nemo_layer_norm(const void *x, const void *weight, const void *bias, void *out, int rows,
                       int width, float eps, void *stream);
int ty_nemo_indexer_prep(const void *q_lin, const void *kw_lin, const void *k_norm_w,
                         const void *k_norm_b, void *q_fp8, void *scaled_w,
                         void *index_rows, int rows, void *stream);
int ty_nemo_indexer_prep_k(const void *kw_lin, const void *k_norm_w, const void *k_norm_b,
                           void *index_rows, int rows, void *stream);
int ty_nemo_sparse_cache_write(const void *k, const void *v, const void *index_rows, void *kv,
                               void *k_bank, void *v_bank, void *indexer, const int *slots,
                               const int *positions, int rows, int slot0, int pos0,
                               long long kv_slot_bytes, long long index_slot_bytes, int fp8_kv,
                               void *stream);
int ty_nemo_score_decode(const void *q_fp8, const float *scaled_w, const void *index_layer,
                         long long index_slot_bytes, const int *slots, const int *positions,
                         const int *tree_masks, int tree_base, float *scores, int *tmax,
                         int score_stride, int ntile_max, int rows, int topk, int max_vis,
                         void *stream);
int ty_nemo_select_rows(const float *scores, const int *tmax, const int *positions, int *out,
                        int rows, int score_stride, int ntile_max, int topk, int idx_width,
                        int tile, void *stream);
int ty_nemo_select_surv_tiles(const int *tmax, const int *positions, int *surv_tiles, int *surv_cnt,
                              int rows, int ntile_max, int topk, int tile, void *stream);
int ty_nemo_select_rows_from_surv(const float *scores, const int *surv_tiles, const int *surv_cnt,
                                  const int *positions, int *out, int rows, int score_stride,
                                  int topk, int idx_width, int tile, void *stream);
int ty_nemo_build_union_tiles(const int *surv_tiles, const int *surv_cnt, int *union_tiles,
                              void *union_masks, int *union_cnt, int rows, int topk, int n_tiles,
                              int qblock_rows, void *stream);
int ty_nemo_select_rows_tree(int *out, const int *masks, int rows, int base, int idx_width,
                             void *stream);

/* ---- tenyak_nemochonk_mma.cu ---- */
int ty_nemo_expert_w1_mxfp4(const void *xq, const void *xs, const void *table,
                            const int *expert_offset, const int *expert_count,
                            const int *pair_token, void *out_q, void *out_s, int N, int K,
                            int experts, void *stream);
int ty_nemo_expert_w2_mxfp4(const void *mid_q, const void *mid_s, const void *table,
                            const int *expert_offset, const int *expert_count, float *out,
                            int N, int K, int experts, void *stream);
int ty_nemo_expert_w2_kmajor_mxfp4(const void *mid_q, const void *mid_s, const void *table,
                                   const int *expert_offset, const int *expert_count, float *out,
                                   int N, int K, int experts, void *stream);
int ty_nemo_fp8_prefill_gemm(const void *xq, const void *xs, const void *wq, const void *ws,
                               void *out, int M, int N, int K, void *stream);

/* ---- tenyak_nemochonk_screen.cu ---- */
int ty_nemo_head_screen_quantize(const void *w, void *q, float *scale, float *err, int vocab,
                                 int hidden, void *stream);
int ty_nemo_head_screen_l1(const void *x, float *l1, int rows, int hidden, void *stream);
int ty_nemo_head_screen_score(const void *x, const void *q, const float *scale, const float *err,
                              const float *l1, float *hi_out, float *block_max, int rows,
                              int hidden, int vocab, int nblocks, void *stream);
int ty_nemo_head_screen_threshold(const float *block_max, float *threshold, int *counts, int rows,
                                  int nblocks, void *stream);
int ty_nemo_head_screen_select(const float *hi_out, const float *threshold, int *cands,
                               int *counts, int rows, int vocab, int cap, void *stream);
int ty_nemo_head_screen_rescore(const void *x, const void *w, const int *cands, const int *counts,
                                float *clog, int rows, int vocab, int hidden, int cap,
                                int max_count, void *stream);
int ty_nemo_head_screen_fill(float *out, int n, void *stream);

/* ---- tenyak_nemochonk_sparse_mma.cu ---- */
int ty_nemo_score_prefill(const void *q_fp8, const float *scaled_w, const void *index_layer,
                          long long index_slot_bytes, int slot, int pos0, int nrows, int max_vis,
                          int ntiles, float *scores, int *tmax, int score_stride, int ntile_max,
                          void *stream);
int ty_nemo_score_prefill_tmax(const void *q_fp8, const float *scaled_w, const void *index_layer,
                               long long index_slot_bytes, int slot, int pos0, int nrows,
                               int max_vis, int ntiles, int *tmax, int ntile_max, void *stream);
int ty_nemo_rescore_union(const void *q_fp8, const float *scaled_w, const void *index_layer,
                          long long index_slot_bytes, int slot, int pos0, int nrows, int max_vis,
                          const int *union_tiles, const void *union_masks, const int *union_cnt,
                          int n_tiles, float *scores, int score_stride, void *stream);
int ty_nemo_attention_prefill(const void *q, const void *kv, const void *k_bank,
                              const void *v_bank, long long kv_slot_bytes, int slot,
                              const int *selected, int rows, int idx_width, int fp8_kv,
                              void *union_ws, void *out, void *stream);
int ty_nemo_attention_decode(const void *q, const void *kv, const void *k_bank,
                             const void *v_bank, long long kv_slot_bytes, const int *slots,
                             const int *selected, int rows, int idx_width, int topk, int fp8_kv,
                             void *partial, void *ml, void *out, void *stream);

/* ---- tenyak_dflash.cu ---- */
int ty_df_tap_copy(const void *src, void *dst, int rows, int h, int ntap, int tap, void *stream);
int ty_df_qk_norm_rope(void *qkv, int rows, int ld, const void *qw, const void *kw, int pos0,
                       float theta, float eps, void *stream);
int ty_df_qk_norm_rope_ex(void *qkv, int rows, int ld, const void *qw, const void *kw, int nq,
                          int nkv, int hd, int pos0, float theta, float eps, void *stream);
int ty_df_ctx_write(const void *kv, int n, int nlayer, const void *kw, const int *pos,
                    const int *slot, void *cache, int ring, float theta, float eps, void *stream);
int ty_df_ctx_write_ex(const void *k_src, const void *v_src, int n, const void *kw, const int *pos,
                       const int *slot, void *cache_k, void *cache_v, int interleaved,
                       size_t slot_stride_k, size_t slot_stride_v, int cap, int nkv, int hd,
                       size_t kv_src_stride, float theta, float eps, void *stream);
int ty_df_ctx_write_kvq(const void *kv, int n, const void *kw,
                        const int *pos, const int *slot, void *cache_k, void *cache_v,
                        size_t slot_bytes, int nkv, int hd, float theta, float eps, void *stream);
int ty_df_conv(const void *x, const void *proj, int side, const void *base, void *out, int rows,
               int block, int h, int group, void *stream);
int ty_df_attn_ex(const void *qkv, int ld, const void *cache_k, const void *cache_v,
                  int interleaved, int ring, int a, int rows, int window, int is_causal,
                  int window_anchor_at_start, int nq, int nkv, int hd, int nsplit,
                  void *scratch_ml, void *scratch_acc, void *out, void *stream);
int ty_df_attn_kvq(const void *qkv, int ld, const void *cache_k, const void *cache_v,
                   size_t row_bytes, int a, int rows, int nq, int nkv, int hd, int nsplit,
                   void *scratch_ml, void *scratch_acc, void *out, void *stream);
int ty_df_attn(const void *qkv, int ld, const void *cache_l, int ring, int a, int rows, int window,
               int nsplit, void *scratch_ml, void *scratch_acc, void *out, void *stream);
int ty_df_add_offset(void *ix, int n, int off, void *stream);
int ty_df_merge16(const void *va, const void *ia, const void *vb, const void *ib, void *out_v,
                  void *out_i, int rows, void *stream);
int ty_df_topk16(const void *x, int rows, int cols, int ld, void *scratch_v, void *scratch_i,
                 float *out_v, int *out_i, void *stream);
int ty_df_select(const int *cand, const float *unary, const void *hp, const void *P, const void *S,
                 int rank, int n, const int *anchor, int *out, void *stream);
int ty_dspark_mix_rmsnorm_indexed(const void *taps, const float *alpha_f32, const void *norm_w,
                                  void *out, int rows, int ntaps, int h, float eps,
                                  const int *src_row_idx_opt, const int *dst_row_idx_opt,
                                  void *stream);
int ty_dspark_mix_rmsnorm(const void *taps, const float *alpha_f32, const void *norm_w, void *out,
                          int rows, int ntaps, int h, float eps, void *stream);
int ty_dspark_swiglu_concat(const void *gu, void *out, int rows, int inter, void *stream);
int ty_dspark_build_block_embeds(const void *anchor_embed, const void *embed_norm_w,
                                 const void *mask_embed, void *out, int bs, int block_size, int h,
                                 float eps, void *stream);
int ty_dspark_rnn_inputs(const void *state, const int *prev_tokens, const void *markov_w1,
                         const void *hidden, const void *f_rnn, void *out, int bs, int rank, int h,
                         int hidden_stride, void *stream);
int ty_dspark_rnn_gates(const void *proj, const void *state, void *new_state, void *latent, int bs,
                        int rank, void *stream);
int ty_dspark_fold_fp64(const void *unembed, const void *hidden_out_w, const void *hidden_out_b,
                        void *fold_w, void *fold_b, int vocab, int h, int rank, void *stream);
int ty_dspark_fold_step_argmax_ex(const void *base_logits, int base_is_f32,
                                  const void *base_tail_opt, int tail_start, int tail_len,
                                  int ld_tail, const void *latent, const void *fold_w,
                                  const void *fold_b, int *out_tok, float *out_prob_opt,
                                  float *out_logits_f32_opt, void *scratch_val, void *scratch_idx,
                                  int bs, int prefix_cols, int ld_base, int rank, float softcap,
                                  void *stream);

/* ---- tenyak_gdn.cu ---- */
TY_CUDA_ONLY size_t ty_gdn_workspace_bytes(int T);
TY_CUDA_ONLY size_t ty_gdn_chunk_workspace_bytes(int T);
size_t ty_gdn_chunk_workspace_bytes_ex(int T, int Hv, int chunk_size);
int ty_gdn_chunk(const void *q_raw, const void *k_raw, const void *v_raw, const void *a,
                 const void *b, const float *A_log, const float *dt_bias, const int *slot,
                 float *state, void *out, void *workspace, size_t workspace_bytes, int T, int Hk,
                 int Hv, int Dk, int Dv, int chunk_size, void *stream);
/* NemoChonk's three-update expansion: only expanded rows with row % q_period == q_phase
 * carry a nonzero query (and only rows with row % out_period == out_phase have their
 * output read).  Other q rows are zero-filled in shared memory and other output rows are
 * not stored.  A period <= 0 disables the pattern. */
TY_CUDA_ONLY int ty_gdn_chunk_pat(const void *q_raw, const void *k_raw, const void *v_raw, const void *a,
                     const void *b, const float *A_log, const float *dt_bias, const int *slot,
                     float *state, void *out, void *workspace, size_t workspace_bytes, int T,
                     int Hk, int Hv, int Dk, int Dv, int chunk_size, int q_period, int q_phase,
                     int out_period, int out_phase, void *stream);
/* Checked dispatcher behind ty_gdn_chunk: `inv` and `chunk2` are 0/1, -1 = the production default
 * (both on).  Invalid options return -4 before any launch.  `ran` (optional, host stack) receives
 * TY_GDN_RAN_* after a successful launch only: INV = the prepass inverse, CHUNK = the plain
 * k_gdn_chunk launch, CHUNK2 = a templated k_gdn_chunk2 launch (a fallback never sets CHUNK2). */
#define TY_GDN_RAN_INV 1
#define TY_GDN_RAN_CHUNK 2
#define TY_GDN_RAN_CHUNK2 4
int ty_gdn_chunk_opts(const void *q_raw, const void *k_raw, const void *v_raw, const void *a,
                      const void *b, const float *A_log, const float *dt_bias, const int *slot,
                      float *state, void *out, void *workspace, size_t workspace_bytes, int T,
                      int Hk, int Hv, int Dk, int Dv, int chunk_size, int inv, int chunk2,
                      int *ran, void *stream);
int ty_gdn_recurrent_snap(const void *q_raw, const void *k_raw, const void *v_raw, const void *a,
                          const void *b, const float *A_log, const float *dt_bias, const int *slot,
                          float *state, void *out, float *snap, long long snap_stride,
                          void *workspace, size_t workspace_bytes, int T, int Hk, int Hv, int Dk,
                          int Dv, void *stream);
int ty_gdn_recurrent(const void *q_raw, const void *k_raw, const void *v_raw, const void *a,
                     const void *b, const float *A_log, const float *dt_bias, const int *slot,
                     float *state, void *out, void *workspace, size_t workspace_bytes, int T,
                     int Hk, int Hv, int Dk, int Dv, void *stream);

/* ---- tenyak_hc.cu ---- */
int ty_hc_small_ok(int T, int h, int hc, int lowr);
/* the shapes the coded down / up kernels of ty_hc_fused_small handle (on top of ty_hc_small_ok) */
int ty_hc_small_coded_ok(int h, int hc, int lowr);
/* cdown_* / cup_*: the coded copy (tenyak_coded_fmt.h, KS = 1) of w_down [lowr, hc*h] and of w_up
 * [hc*h, lowr] viewed as [hc*h/4, 1024] (cw, rawtab, exponent base 0..120, blocks per row), or cw ==
 * NULL for the raw matrix; the outputs are bit-identical either way.  Returns -1 for a call it does
 * not handle (also coded arguments that do not fit ty_hc_small_coded_ok). */
int ty_hc_fused_small(const void *x, const void *w_norm, const void *w_down, const void *w_up,
                      const void *w_inj, const void *cdown_cw, const void *cdown_rawtab,
                      int cdown_base, int cdown_nblk, const void *cup_cw, const void *cup_rawtab,
                      int cup_base, int cup_nblk, void *low, void *mixed, void *inj, float *inv,
                      int inv_ready, int T, int h, int hc, int lowr, float eps, void *stream);
int ty_hc_stats(const void *x, float *inv, int rows, int h, int hc, float eps, void *stream);
int ty_hc_post_stats(const void *hyper, const void *block_out, const void *inj, void *out,
                     float *inv, int rows, int h, int hc, float eps, void *stream);
int ty_hc_fused_ok(int h, int hc, int lowr);
int ty_hc_fused(const void *x, const float *inv, const void *w_norm, const void *w_down,
                const void *w_up, const void *w_inj, void *low, void *mixed, void *inj, int T,
                int h, int hc, int lowr, void *stream);

/* ---- tenyak_inkling2_attnres.cu ---- */
int ty_inkling_attn_res(const void *b0, const void *b1, const void *b2, const void *b3,
                        const void *partial, const float *queries, const void *norm_weights,
                        void *out, int T, int H, int num_blocks, int num_q, int partial_is_f32,
                        float eps, void *stream);
/* `_ref`: the original serial-reduction kernels, kept as the bit reference
 * (inkattncheck).  `_negctl`: the batched kernel with one reduction tree changed, the check's negative
 * control: it returns -3 for a shape it does not cover (H > 2304, num_q not 1 or 3). */
int ty_inkling_attn_res_ref(const void *b0, const void *b1, const void *b2, const void *b3,
                            const void *partial, const float *queries, const void *norm_weights,
                            void *out, int T, int H, int num_blocks, int num_q, int partial_is_f32,
                            float eps, void *stream);
int ty_inkling_attn_res_negctl(const void *b0, const void *b1, const void *b2, const void *b3,
                               const void *partial, const float *queries, const void *norm_weights,
                               void *out, int T, int H, int num_blocks, int num_q,
                               int partial_is_f32, float eps, void *stream);
int ty_inkling_cross_pass_msgs_layer(const void *b_prev, const void *partial_prev,
                                     const float *q_mlp_queries, const float *kv_queries,
                                     float *msg_out, int T, int H, int layer_idx,
                                     int partial_is_f32, float eps, void *stream);
int ty_inkling_cross_pass_msgs_layer_ref(const void *b_prev, const void *partial_prev,
                                         const float *q_mlp_queries, const float *kv_queries,
                                         float *msg_out, int T, int H, int layer_idx,
                                         int partial_is_f32, float eps, void *stream);
int ty_inkling_cross_pass_msgs_layer_negctl(const void *b_prev, const void *partial_prev,
                                            const float *q_mlp_queries, const float *kv_queries,
                                            float *msg_out, int T, int H, int layer_idx,
                                            int partial_is_f32, float eps, void *stream);

/* ---- tenyak_inkling2_msggate.cu ---- */
int ty_inkling_msg_gate_prep(const float *h, const float *m, void *out, int T, int H, float eps,
                             void *stream);
int ty_inkling_msg_gate_prep_ref(const float *h, const float *m, void *out, int T, int H,
                                 float eps, void *stream);
int ty_inkling_msg_gate_prep_negctl(const float *h, const float *m, void *out, int T, int H,
                                    float eps, void *stream);
int ty_inkling_msg_gate_up_apply(const float *h, const float *m, const void *msg_low,
                                 const void *forget_w, const void *gain_w, const void *norm_w,
                                 void *out, float *tmp_f32, int T, int H, int gate_rank, float eps,
                                 void *stream);

/* ---- tenyak_inkling2_msggate_fused.cu ---- */
/* The fused decode message-gate chain (#70): one row (T = 1) of a gate in two launches instead of
 * the four of the section above, for one gate (G = 1) or a group of three (G = 3, a q/k/v
 * triplet).  Bit-identical to ty_inkling_msg_gate_prep + ty_skinny_gemm + ty_inkling_msg_gate_up_apply
 * on the same pointers; every other shape keeps that chain.
 *
 * gate_ptrs is a host array of G*7 device pointers, 7 per gate in the order h, m, down_w,
 * forget_w, gain_w, norm_w, out.  It is read once at enqueue (copied into the kernel's
 * parameters), so a stack array is fine under graph capture.
 *
 * Scratch: `low` holds the [G, rank] BF16 down output (at least G * rank * 2 bytes, 16-byte
 * aligned); `tmp` holds the tile values [G * H], then the tile sums [18 * G], then one unsigned
 * ticket per gate, i.e. at least G * H + 19 * G floats.  Nothing else is read or written.
 *
 * `_ok` never launches: it returns 1 when the chain covers this exact call (G 1 or 3, T == 1,
 * H == 2304, rank == 64, finite eps, every pointer non-null and aligned as the kernels assume,
 * the scratch big enough, and the old chain's down GEMV routed to the kernel whose order was
 * copied) and 0 otherwise.  `_decode` runs that same predicate, then launches: 0 on success, -3
 * when the predicate refuses or `mode` is outside 0..=2 (nothing launched in either case), or a
 * positive CUDA error code.  `mode`: 0 production, 1 NegDown and 2 NegTile (inkattncheck's
 * negative controls, each a pure summation-order change of one reduction). */
int ty_inkling_msg_gate_decode_ok(const void *const *gate_ptrs, int G, int T, int H, int rank,
                                  float eps, const void *low, size_t low_bytes, const float *tmp,
                                  size_t tmp_floats);
int ty_inkling_msg_gate_decode(int mode, const void *const *gate_ptrs, int G, int T, int H, int rank,
                               float eps, void *low, size_t low_bytes, float *tmp, size_t tmp_floats,
                               void *stream);

/* ---- tenyak_inkling2_attn.cu ---- */
size_t ty_inkling_attn_decode_workspace_bytes(int max_T, int nq, int hd, int max_splits);
int ty_inkling_attn_decode(const void *q, const void *kv_k, const void *kv_v,
                           const void *rel_logits, const void *sink, const void *gate_attn,
                           void *out, const int *seq_ids, const int *positions, void *workspace,
                           size_t workspace_bytes, int T, int nq, int nkv, int hd, int rel_extent,
                           int window, int ring_cap, int kv_fmt, int64_t kv_slot_bytes,
                           int rel_is_f32, int max_splits, void *stream);
int ty_inkling_attn_prefill(const void *q, const void *r, const void *rel_proj, const void *sink,
                            const void *gate_attn, const void *kv_k, const void *kv_v,
                            const void *ws_k, const void *ws_v, void *out, const int *seq_ids,
                            const int *positions, int T, int nq, int nkv, int hd, int d_rel,
                            int rel_extent, int window, int ring_cap, int kv_fmt,
                            int64_t kv_slot_bytes, int rel_transposed, void *stream);
int ty_inkling_rel_logits_pos(const void *r, const void *proj, const int *positions, float *out,
                              int T, int nq, int d_rel, int rel_extent, void *stream);

/* ---- tenyak_inkling2_head.cu ---- */
int ty_inkling_router_topk(const float *logits, const float *bias, float *weights, int *indices,
                           int T, int E, int top_k, float route_scale, void *stream);
int ty_inkling_moe_combine(const void *expert_out, const float *router_w, void *out, int T,
                           int top_k, int H, void *stream);
int ty_inkling_lm_head_f32_coded(const void *x, const void *cw, const void *rawtab, int base,
                                 int ks, int nblk, float *out, int m, int n, int k, float cap, void *stream);
int ty_inkling_lm_head_f32_softcap(const void *x, const void *w, float *out, int T, int V_unpad,
                                   int H, float cap, void *stream);
int ty_inkling_softcap_f32(float *x, size_t n, float cap, void *stream);

/* ---- tenyak_inkling2_misc.cu ---- */
int ty_inkling_split_qrg_sink(const void *src, void *q, void *r, void *gate, void *sink, int T,
                              int q_dim, int r_dim, int nq, void *stream);
int ty_inkling_split_kv(const void *src, void *k, void *v, int T, int kv_dim, void *stream);
// kv_fmt is KvDtype::code (0 bf16, 1 fp8); kv_slot_bytes the byte stride between slots of the
// global cache (read only when ring_cap == 0).  ty_inkling_qkvr_prep, ty_inkling_attn_decode and
// ty_inkling_attn_prefill return -1 for an unknown kv_fmt, fp8 with ring_cap > 0 / null cache
// pointers / hd % 32 != 0 / a 4-byte-misaligned stride or pointer, and bf16 with an odd stride.
int ty_inkling_qkvr_prep(void *q, void *k, void *v, void *r, const void *q_scale,
                         const void *rel_scale, void *kv_k, void *kv_v, const int *seq_ids,
                         const int *positions, int T, int nq, int nkv, int hd, int d_rel,
                         int ring_cap, int kv_fmt, int64_t kv_slot_bytes, float qk_clip_thresh,
                         float rel_clip_thresh, int is_global, float log_n_floor, float log_alpha,
                         float eps, void *stream);
int ty_inkling_swa_ring_commit(const void *ws_k, const void *ws_v, void *kv_k, void *kv_v,
                               const int *seq_ids, const int *positions, int T, int nkv, int hd,
                               int ring_cap, int window, void *stream);
int ty_inkling_sconv_static(const void *x, const void *w, const void *residual, void *out,
                            float *conv_state, const int *seq_ids, const int *positions, int T,
                            int C, int out_mode, void *stream);
int ty_inkling_sconv_dynamic(const void *x, const void *static_w, const void *dyn_w,
                             const void *residual, void *out, float *conv_state,
                             const int *seq_ids, const int *positions, int T, int C, int nkv,
                             int out_mode, void *stream);
int ty_inkling_add_bf16_to_f32(const void *src, float *dst, size_t n, void *stream);
int ty_inkling_sconv_snapshot_batched(const void *descs, int n_convs, int slot, void *snap_out,
                                      int max_c, int state_len, void *stream);
int ty_inkling_sconv_rollback_batched(const void *descs, int n_convs, int slot,
                                      const void *pre_base, int max_c, int row_off, int committed,
                                      int state_len, void *stream);

/* ---- tenyak_inkling2_mma.cu ---- */
/* The format-named entry points below forward to these old exports, which stay
   in the archive for the C++ checks; Rust calls only the format-named names. */
TY_CUDA_ONLY int ty_inkling_quant_nvfp4(const void *x, void *x_q, void *x_s, float *x_amax,
                                        int R, int K, void *stream);
TY_CUDA_ONLY int ty_inkling_quant_mxfp8(const void *x, void *x_q, void *x_s, int R, int K,
                                        void *stream);
TY_CUDA_ONLY int ty_inkling_swiglu_quant_nvfp4(const void *w13_out, void *mid_q, void *mid_s,
                                               float *mid_amax, int R, int I, float gate_cap,
                                               float up_cap, int in_is_f32, void *stream);
TY_CUDA_ONLY int ty_inkling_swiglu_quant_mxfp8(const void *w13_out, void *mid_q, void *mid_s,
                                               int R, int I, float gate_cap, float up_cap,
                                               int in_is_f32, void *stream);
TY_CUDA_ONLY int ty_inkling_swiglu_interleaved_bf16(const void *w13_out, void *out, int R, int I,
                                                    float gate_cap, float up_cap, void *stream);
TY_CUDA_ONLY int ty_inkling_moed_w13_nvfp4(const void *x_q, const void *x_s, const float *x_amax,
                                           const void *w_q, const void *w_s, const float *w_amax,
                                           const float *w_denom, const int *router_idx, void *out,
                                           int T, int E, int top_k, int H, int I, float gate_cap,
                                           float up_cap, void *stream);
TY_CUDA_ONLY int ty_inkling_moed_w2_nvfp4(const void *mid_q, const void *mid_s,
                                          const float *mid_amax, const void *w_q, const void *w_s,
                                          const float *w_amax, const float *w_denom,
                                          const int *router_idx, const float *router_w, void *out,
                                          int T, int E, int top_k, int H, int I, void *stream);
TY_CUDA_ONLY int ty_inkling_moed_w13_mxfp8(const void *x_q, const void *x_s, const void *w_q,
                                           const void *w_s, const int *router_idx, void *out,
                                           int T, int E, int top_k, int H, int I, float gate_cap,
                                           float up_cap, void *stream);
TY_CUDA_ONLY int ty_inkling_moed_w2_mxfp8(const void *mid_q, const void *mid_s, const void *w_q,
                                          const void *w_s, const int *router_idx,
                                          const float *router_w, void *out, int T, int E, int top_k,
                                          int H, int I, void *stream);
TY_CUDA_ONLY int ty_inkling_moe_gemm_nvfp4(const void *x_q, const void *x_s,
                                           const float *x_amax, const void *w_q, const void *w_s,
                                           const float *w_amax, const float *w_denom,
                                           const int *tile_expert, const int *tile_start,
                                           const int *tile_count, const int *pair_token, void *out,
                                           int N, int K, int max_tiles, int BM, void *stream);
TY_CUDA_ONLY int ty_inkling_moe_gemm_mxfp8(const void *x_q, const void *x_s, const void *w_q,
                                           const void *w_s, const int *tile_expert,
                                           const int *tile_start, const int *tile_count,
                                           const int *pair_token, void *out, int N, int K,
                                           int max_tiles, int BM, void *stream);
int ty_nvfp4_quant(const void *x, void *x_q, void *x_s, float *x_amax, int R, int K,
                   void *stream);
int ty_mxfp8_quant(const void *x, void *x_q, void *x_s, int R, int K, void *stream);
int ty_nvfp4_swiglu_quant(const void *w13_out, void *mid_q, void *mid_s, float *mid_amax, int R,
                          int I, float gate_cap, float up_cap, int in_is_f32, void *stream);
int ty_mxfp8_swiglu_quant(const void *w13_out, void *mid_q, void *mid_s, int R, int I,
                          float gate_cap, float up_cap, int in_is_f32, void *stream);
int ty_bf16_swiglu_interleaved(const void *w13_out, void *out, int R, int I, float gate_cap,
                               float up_cap, void *stream);
int ty_nvfp4_moed_w13(const void *x_q, const void *x_s, const float *x_amax, const void *w_q,
                      const void *w_s, const float *w_amax, const float *w_denom,
                      const int *router_idx, void *out, int T, int E, int top_k, int H, int I,
                      float gate_cap, float up_cap, void *stream);
int ty_nvfp4_moed_w2(const void *mid_q, const void *mid_s, const float *mid_amax,
                     const void *w_q, const void *w_s, const float *w_amax, const float *w_denom,
                     const int *router_idx, const float *router_w, void *out, int T, int E,
                     int top_k, int H, int I, void *stream);
int ty_mxfp8_moed_w13(const void *x_q, const void *x_s, const void *w_q, const void *w_s,
                      const int *router_idx, void *out, int T, int E, int top_k, int H, int I,
                      float gate_cap, float up_cap, void *stream);
int ty_mxfp8_moed_w2(const void *mid_q, const void *mid_s, const void *w_q, const void *w_s,
                     const int *router_idx, const float *router_w, void *out, int T, int E,
                     int top_k, int H, int I, void *stream);
int ty_nvfp4_moe_gemm(const void *x_q, const void *x_s, const float *x_amax, const void *w_q,
                      const void *w_s, const float *w_amax, const float *w_denom,
                      const int *tile_expert, const int *tile_start, const int *tile_count,
                      const int *pair_token, void *out, int N, int K, int max_tiles, int BM,
                      void *stream);
int ty_mxfp8_moe_gemm(const void *x_q, const void *x_s, const void *w_q, const void *w_s,
                      const int *tile_expert, const int *tile_start, const int *tile_count,
                      const int *pair_token, void *out, int N, int K, int max_tiles, int BM,
                      void *stream);
int ty_inkling_moe_tile_bm(int T);
size_t ty_inkling_moe_max_tiles(int T, int E, int top_k, int BM);
int ty_inkling_moe_sort(const int *router_idx, int *dst2src, int *src2dst, int *pair_token,
                        int *expert_count, int *expert_offset, int *tile_expert, int *tile_start,
                        int *tile_count, int T, int E, int top_k, int BM, void *stream);
int ty_inkling_moe_scatter_reduce(const void *y_sorted, const int *dst2src, const float *router_w,
                                  void *out, float *acc_f32, int T, int top_k, int H, void *stream);
int ty_inkling_moe_combine_sorted(const void *y_sorted, const int *src2dst, const float *router_w,
                                  void *out, int T, int top_k, int H, void *stream);

/* ---- tenyak_moe.cu ---- */
int ty_moe_route(const void *logits, float *weights, void *weights_bf16, int *indices, int T,
                 int E, int K, int norm_topk_prob, void *stream);
size_t ty_moe_workspace_bytes(int T, int E, int K, int H, int I);
TY_CUDA_ONLY int ty_moe_sort_pairs(const void *indices, const void *weights_bf16, void *workspace,
                                   size_t workspace_bytes, int T, int E, int K, int BM, void *stream);
int ty_moe_experts(const void *x, const void *weights_bf16, const int *indices,
                   const void *gate_up_proj, const void *down_proj, void *out, void *workspace,
                   size_t workspace_bytes, int T, int E, int K, int H, int I, void *stream);
int ty_moe_experts_ex(const void *x, const void *weights_bf16, const int *indices,
                      const void *gate_up_proj, const void *down_proj, void *out, void *workspace,
                      size_t workspace_bytes, int T, int E, int K, int H, int I,
                      const void *sh_out, const void *sh_gate_logit, void *dbg_experts, void *stream);
/* Checked dispatcher behind ty_moe_experts / ty_moe_experts_ex (BF16 routed experts): `pipe` is
 * 0/1, -1 = production default (on); `pipe_min_t` is >= 0, -1 = default (256).  Invalid options
 * return -4 before any launch.  `ran` (optional, host stack) receives TY_MOE_RAN_* after a
 * successful launch only: BM16/BM64 grouped or the BM128 pipelined kernel.  FP8 stays always
 * pipelined (ty_moe_experts_fp8). */
#define TY_MOE_RAN_BM16 1
#define TY_MOE_RAN_BM64 2
#define TY_MOE_RAN_BM128_PIPE 4
int ty_moe_experts_ex_opts(const void *x, const void *weights_bf16, const int *indices,
                           const void *gate_up_proj, const void *down_proj, void *out,
                           void *workspace, size_t workspace_bytes, int T, int E, int K, int H,
                           int I, const void *sh_out, const void *sh_gate_logit, void *dbg_experts,
                           int pipe, int pipe_min_t, int *ran, void *stream);
int ty_moe_decode_ok(int T, int K, int H, int I, int Is);
size_t ty_moe_decode_workspace_bytes(int T, int K, int I, int Is);
int ty_moe_decode(const void *x, const int *idx, const void *wts, const void *Wgu, const void *Wd,
                  const void *Wsg, const void *Wsu, const void *Wsd, const void *Wse, void *out,
                  void *dbg_experts, void *dbg_shared, void *workspace, size_t workspace_bytes,
                  int T, int K, int H, int I, int Is, void *stream);
int ty_moe_decode_fp8(const void *x, const int *idx, const void *wts, const void *Wgu,
                      const float *Sgu, const void *Wd, const float *Sd, const void *Wsg,
                      const void *Wsu, const void *Wsd, const void *Wse, void *out,
                      void *dbg_experts, void *dbg_shared, void *workspace, size_t workspace_bytes,
                      int T, int K, int H, int I, int Is, void *stream);
int ty_moe_experts_fp8(const void *x, const void *weights_bf16, const int *indices,
                       const void *gate_up_proj, const float *gate_up_scale, const void *down_proj,
                       const float *down_scale, void *out, void *workspace, size_t workspace_bytes,
                       int T, int E, int K, int H, int I, const void *sh_out,
                       const void *sh_gate_logit, void *dbg_experts, void *stream);
int ty_fp8_dequant(const void *q, const float *s, void *out, size_t R, int C, void *stream);

/* ---- tenyak_nvfp4.cu ---- */
int ty_nvfp4_quantize(const void *x, void *q, void *s, size_t rows, int dim, int blk,
                      int scale_dtype, float global_scale, void *stream);
int ty_nvfp4_dequantize(const void *q, const void *s, void *out, size_t rows, int dim, int blk,
                        int scale_dtype, float global_scale, void *stream);
size_t ty_nvfp4_bytes(size_t rows, int dim, int blk, int scale_dtype);

/* ---- tenyak_ops.cu ---- */
int ty_rmsnorm(const void *x, const void *w, void *out, int rows, int dim, float eps, int add_one,
               void *stream);
int ty_rmsnorm_grouped(const void *x, const void *w, void *out, int rows, int dim, int group,
                       float eps, void *stream);
int ty_silu_scale(void *x, size_t n, float scale, void *stream);
int ty_sigmoid(void *x, size_t n, void *stream);
int ty_sigmoid_scale(const void *x, void *out, size_t n, float scale, void *stream);
int ty_mul(const void *a, const void *b, void *out, size_t n, void *stream);
int ty_add(const void *a, const void *b, void *out, size_t n, void *stream);
int ty_gather_rows(const void *table, const void *idx, void *out, int rows, int dim, void *stream);
int ty_repeat_streams(const void *x, void *out, int rows, int dim, int hc, void *stream);
int ty_hc_mix_reduce_sigmoid(const void *w, const void *normed, void *out, int rows, int dim,
                             int hc, void *stream);
int ty_hc_mix_reduce(const void *w, const void *normed, void *out, int rows, int dim, int hc,
                     void *stream);
int ty_hc_post(const void *hyper, const void *block_out, const void *inj, void *out, int rows,
               int dim, int hc, void *stream);
int ty_causal_conv1d(const void *x, const void *w, void *state, void *out, int T, int C, int K,
                     int silu, void *stream);
int ty_rope_partial(const void *x, const float *cos_tab, const float *sin_tab, const int *pos,
                    void *out, int rows, int heads, int dim, int rotary_dim, void *stream);
int ty_mul_row_scalar(const void *a, const void *b, void *out, int rows, int cols, void *stream);
int ty_silu_mul(const void *a, const void *b, void *out, size_t n, void *stream);
int ty_scale(void *x, size_t n, float scale, void *stream);
int ty_argmax(const void *x, int *out_idx, void *out_val, int rows, int cols, void *stream);
int ty_norm_gated(const void *x, const void *w, const void *gate, void *out, int rows, int dim,
                  float eps, int activation, void *stream);
int ty_conv1d_split3(const void *x, const void *w, void *state_base, const int *group_start,
                     const int *group_slot, void *a, void *b, void *c, int T, int d0, int d1,
                     int d2, int K, int silu, int n_groups, void *stream);

/* ---- tenyak_ple.cu ---- */
int ty_ple_gate(const void *key, const void *query, const void *value, void *out, int rows, int hc,
                int dim, void *stream);
int ty_causal_conv1d_dilated(const void *x, const void *w, void *state, void *out, int T, int C,
                             int K, int D, int silu, void *stream);
int ty_causal_conv1d_dilated_slots(const void *x, const void *w, void *state_base,
                                   const int *group_start, const int *group_slot, void *out, int T,
                                   int C, int K, int D, int silu, int n_groups, void *stream);

/* ---- tenyak_qsa.cu ---- */
int ty_qsa_norm_heads(const void *x, const void *w, void *out, int T, int H, int D, float eps,
                      void *stream);
int ty_qsa_rope_qk(void *q, void *k, const float *cos_tab, const float *sin_tab,
                   const int *pos, int T, int Hq, int Hkv, int D, int rotary_dim, void *stream);
int ty_qsa_q_prep(const void *x, const void *w, void *out, const float *cos_tab,
                  const float *sin_tab, const int *pos, int T, int H, int D, int rotary_dim,
                  float eps, void *stream);
int ty_qsa_indexer_workspace(int T, int S, int max_groups, size_t *bytes);
int ty_qsa_indexer(const void *qk_raw, const void *q_norm_w, const void *k_norm_w,
                   const float *cos_tab, const float *sin_tab, const int *slot, const int *pos,
                   const int *rope_pos, void *idx_k_cache, void *idx_tail_k, int *idx_tail_pos,
                   int *idx_tail_len, int *idx_ngroups, int *out_idx, void *workspace,
                   size_t workspace_bytes, int T, int S, int max_groups, int Hq_idx, int Hkv_idx,
                   int D_idx, int rotary_dim, int budget, int compress_ratio, float eps,
                   void *stream);
size_t ty_qsa_attention_workspace_bytes(int max_T, int S, int Hq, int Hkv, int D, int W);
int ty_kv_row_bytes(int kv_fmt, int Hkv, int D);
int ty_qsa_kv_write(const void *k, const void *v, void *k_cache, void *v_cache, const int *slot,
                    const int *pos, int *kv_len, int T, int Hkv, int D, int max_len, int kv_fmt,
                    long long slot_bytes, void *stream);
int ty_qsa_attention_gated_kv(const void *q, const void *k, const void *v, const int *out_idx,
                              void *k_cache, void *v_cache, const int *slot, const int *pos,
                              int *kv_len, void *out, int T, int S, int max_len, int Hq, int Hkv,
                              int D, int W, const void *gate, int gate_ld, int kv_fmt,
                              long long slot_bytes, void *workspace, size_t workspace_bytes,
                              void *stream);
int ty_qsa_attention(const void *q, const void *k, const void *v, const int *out_idx,
                     void *k_cache, void *v_cache, const int *slot, const int *pos, int *kv_len,
                     void *out, int T, int S, int max_len, int Hq, int Hkv, int D, int W,
                     void *workspace, size_t workspace_bytes, void *stream);
/* Checked dispatchers behind ty_qsa_attention_gated_kv / ty_qsa_attention.  `mode`: -1 = the
 * production default (TC-eligible), 0 = TC-eligible, 1 = FMA, 2 = BF16 legacy; `combine`: -1 =
 * default (two-pass), 0 = two-pass, 1 = online.  Invalid options return -4 before any launch.
 * `ran` (optional, host stack) receives TY_QSA_RAN_* after a successful launch only; TC is
 * recorded only from ty_qsa_attention_tc_kv's `ran`. */
#define TY_QSA_RAN_TC 1
#define TY_QSA_RAN_LEGACY 2
#define TY_QSA_RAN_FMA_SINGLE 4
#define TY_QSA_RAN_FMA_SPLIT 8
#define TY_QSA_RAN_COMB_ONLINE 16
#define TY_QSA_RAN_COMB_TWOPASS 32
int ty_qsa_attention_gated_kv_opts(const void *q, const void *k, const void *v,
                                   const int *out_idx, void *k_cache, void *v_cache,
                                   const int *slot, const int *pos, int *kv_len, void *out,
                                   int T, int S, int max_len, int Hq, int Hkv, int D, int W,
                                   const void *gate, int gate_ld, int kv_fmt,
                                   long long slot_bytes, void *workspace,
                                   size_t workspace_bytes, int mode, int combine, int *ran,
                                   void *stream);
int ty_qsa_attention_opts(const void *q, const void *k, const void *v, const int *out_idx,
                          void *k_cache, void *v_cache, const int *slot, const int *pos,
                          int *kv_len, void *out, int T, int S, int max_len, int Hq, int Hkv,
                          int D, int W, void *workspace, size_t workspace_bytes, int mode,
                          int combine, int *ran, void *stream);

/* Test entry: one scoring launch over a finished pool, scorer picked by `mode` (no environment):
 * 0 = the legacy k_qsa_score with the production chunking, 1 = the decode scorer k_qsa_score_dec with
 * the production grid (-1 if the shape has no instance), -1 = the decode scorer with the head sum
 * reversed (negative control).  scores is [T][max_groups]; groups past a row's visible count are not
 * written.  rpos may be null (= pos).  Hkv_idx is 1. */
int ty_qsa_score_rows(const void *qk_raw, const void *q_norm_w, const void *idx_k_cache,
                      const float *cos_tab, const float *sin_tab, const int *slot, const int *pos,
                      const int *rpos, float *scores, int T, int Hq_idx, int D_idx,
                      int rotary_dim, int compress_ratio, int max_groups, float eps, int mode,
                      void *stream);

/* ---- tenyak_qsa_select.cu ---- */
/* Test entry: one select over a finished score matrix [T][max_groups] (rows whose visible group
 * count is cg = min((pos[t]+1)/ratio, max_groups)).  mode 0 = the legacy one-block-per-row kernel,
 * 1 = multi-block, 2 = tile-max (its 8-group maxima are derived from `scores` by a helper kernel),
 * -1 = multi-block with the tie choice reversed (the check's negative control). */
int ty_qsa_select_rows_workspace(int T, int max_groups, int budget, int compress_ratio,
                                 size_t *bytes);
int ty_qsa_select_rows(const float *scores, const int *pos, int *out_idx, void *ws,
                       size_t ws_bytes, int T, int max_groups, int budget, int compress_ratio,
                       int mode, void *stream);

/* ---- tenyak_qsa_tc.cu ---- */
TY_CUDA_ONLY size_t ty_qsa_tc_workspace_bytes(int T, int S, int W);
TY_CUDA_ONLY int ty_qsa_attention_tc_kv(const void *q, const int *out_idx, const void *k_cache,
                                        const void *v_cache, const int *slot, const int *pos,
                                        void *out, int T, int S, int max_len, int Hq, int Hkv,
                                        int D, int W, const void *gate, int gate_ld, int kv_fmt,
                                        long long slot_bytes, void *workspace,
                                        size_t workspace_bytes, void *stream, int *ran);

/* ---- tenyak_shim.cu ---- */
/* #108: the entry `key` of a TENYAK_DEBUG / TENYAK_CHECK value: 1 and its value ("" when bare)
 * copied into buf (NUL-terminated, truncated to cap - 1; buf may be NULL when cap == 0), else 0.
 * Lookup only: Rust refused any invalid value at start-up.  Pure; the Rust tests bind it. */
int ty_ns_find(const char *text, const char *key, char *buf, size_t cap);
/* ty_ns_find over getenv(ns).  No allocation: the caller passes a stack buffer. */
TY_CUDA_ONLY int ty_ns_get(const char *ns, const char *key, char *buf, size_t cap);
int ty_device_info(char *name, int name_len, int *cc_major, int *cc_minor, size_t *total_mem,
                   int *sm_count);
int ty_mem_info(size_t *free_bytes, size_t *total_bytes);
int ty_malloc(void **p, size_t bytes);
int ty_free(void *p);
int ty_ipc_get(void *p, void *handle);
int ty_ipc_open(void **p, const void *handle);
int ty_ipc_close(void *p);
int ty_host_to_device(void *dst, const void *src, size_t bytes);
int ty_device_to_host(void *dst, const void *src, size_t bytes);
int ty_memset(void *dst, int value, size_t bytes);
int ty_memset_async(void *dst, int value, size_t bytes, void *stream);
int ty_stream_create(void **s);
int ty_stream_create_nb(void **s);
int ty_stream_destroy(void *s);
int ty_stream_sync(void *s);
int ty_device_sync(void);
int ty_event_create(void **ev);
int ty_event_destroy(void *ev);
int ty_event_record(void *ev, void *stream);
int ty_stream_wait_event(void *stream, void *ev);
int ty_event_sync(void *ev);
int ty_event_query(void *ev);
int ty_host_register(void *p, size_t bytes);
int ty_host_unregister(void *p);
int ty_host_device_ptr(void **dp, void *p);
size_t ty_vmm_granularity(void);
int ty_vmm_reserve(void **va, size_t bytes);
int ty_vmm_map(void *va, size_t bytes, unsigned long long *handle);
int ty_vmm_unmap(void *va, size_t bytes, unsigned long long handle);
int ty_vmm_free(void *va, size_t bytes);
int ty_malloc_host(void **p, size_t bytes);
int ty_free_host(void *p);
int ty_memcpy_async(void *dst, const void *src, size_t bytes, int kind, void *stream);
int ty_sum_f32(const float *x, float *out, size_t n, void *stream);
TyLt *ty_lt_create(size_t workspace_mb);
void ty_lt_destroy(TyLt *lt);
int ty_lt_gemm_bf16(TyLt *lt, void *stream, const void *A, const void *W, void *C, int m, int n,
                    int k);
int ty_lt_gemm_bf16_bias(TyLt *lt, void *stream, const void *A, const void *W, const void *bias,
                         void *C, int m, int n, int k);
int ty_lt_gemm_bf16_f32(TyLt *lt, void *stream, const void *A, const void *W, float *C, int m,
                        int n, int k);
int ty_lt_gemm_tn_bf16_f32(TyLt *lt, void *stream, const void *A, const void *B, float *C, int m,
                           int n, int k, float beta);
/* The effective cuBLASLt picks, in order (host only; the prefix store's build
 * identity binds an entry to the picks it was computed with): the pins
 * (ty_lt_set_pins) in file order, then the cache's and this process's picks that
 * no pin covers. ty_lt_pick_count loads the pick cache as the first tuned GEMM
 * would and returns how many picks there are; ty_lt_picks copies picks
 * [start, start+cap) as five ints each (m n k ws_mb idx) and returns how many
 * it copied. Both return 0 when tuning is off (TENYAK_LT_TUNE=0). Load the pins
 * before the first of these calls. */
int ty_lt_pick_count(void);
int ty_lt_picks(int start, int *out, int cap);
/* "<GPU name, non-alnum as _>-<cuBLASLt version>", the key of the cache file and
 * of the checked-in pick table. */
int ty_lt_host_key(char *buf, int len);
/* The checked-in pick table: '#' comments and "m n k ws_mb index" rows. A second
 * call with the same bytes does nothing; 1 = other bytes, 2 = malformed or
 * repeated row. */
int ty_lt_set_pins(const char *text, size_t len);
/* ltcheck's probes of the candidate list the engine picks from, C[m,n] =
 * A[m,k] W[n,k]^T: info = candidates, then the reduction scheme, tile id, stages
 * and split-K of `idx` (-1 when unknown or out of range). */
int ty_lt_cand_info(TyLt *lt, int m, int n, int k, int idx, int *info);
int ty_lt_cand_run(TyLt *lt, void *stream, const void *A, const void *W, void *C, int m, int n,
                   int k, int idx);
int ty_graph_begin(void *stream);
int ty_graph_end(void *stream, void **exec);
int ty_graph_launch(void *exec, void *stream);
int ty_graph_destroy(void *exec);

/* ---- tenyak_skinny.cu ---- */
/* y[m][n] = x[m][k] . W[n][k]^T for m <= 16: bf16 in, fp32 accumulate, bf16 out, row-major.
 * Return 0 on success, 1 when the shape is not handled here (the caller falls
 * back), or a negative CUDA error. */
int ty_skinny_gemm_fp8(const void *x, const void *w, float scale, void *y, int m, int n, int k,
                       void *stream);
int ty_skinny_gemm(const void *x, const void *w, void *y, int m, int n, int k, void *stream);
/* Checked dispatchers behind the raw skinny GEMMs, the coded GEMM and ty_skinny_ks: `big_n` is
 * the K-split threshold, -1 = the production default (3072), otherwise a positive integer;
 * invalid options return -2 before any launch.  `ran` (optional, host stack) receives
 * TY_SKINNY_RAN_* after a successful launch only (a decline sets no bit). */
#define TY_SKINNY_RAN_KS1 1
#define TY_SKINNY_RAN_KS2 2
#define TY_SKINNY_RAN_KS4 4
int ty_skinny_gemm_fp8_opts(const void *x, const void *w, float scale, void *y, int m, int n,
                            int k, int big_n, int *ran, void *stream);
int ty_skinny_gemm_opts(const void *x, const void *w, void *y, int m, int n, int k, int big_n,
                        int *ran, void *stream);
/* Same contract as ty_skinny_gemm with W in the lossless 12-bit coded layout (tenyak_coded_fmt.h);
 * the result is bit-identical to ty_skinny_gemm on the raw weights. `base`: the matrix's exponent
 * window start (0..120); `ks`/`nblk`: the K split and blocks per (row, slice) it was packed with.
 * Returns 1 when the caller must use the raw weights instead (m, k, ks, alignment, env). */
int ty_skinny_gemm_coded(const void *x, const void *cw, const void *rawtab, int base, int ks,
                         int nblk, void *y, int m, int n, int k, void *stream);
int ty_skinny_gemm_coded_opts(const void *x, const void *cw, const void *rawtab, int base, int ks,
                              int nblk, void *y, int m, int n, int k, int big_n, int *ran,
                              void *stream);
/* the K split (1, 2 or 4) ty_skinny_gemm uses for an (n, k) GEMM at the given threshold */
int ty_skinny_ks(int n, int k);
int ty_skinny_ks_opts(int n, int k, int big_n);

/* ---- tenyak_codec.cu ---- (device packer of the coded layout; see its header) */
int ty_codec_hist(const void *w, size_t count, unsigned long long *hist, void *stream);
int ty_codec_encode(const void *w, int n, int k, int ks, int nblk, int base, void *cw,
                    unsigned long long *stats, int *ovf_list, int ovf_cap, void *stream);
int ty_codec_raw_fill(const void *w, int n, int k, int ks, int nblk, void *cw, void *rawtab,
                      const int *ovf_sorted, int count, void *stream);
int ty_codec_zero_trailers(void *cw, size_t nblocks, int k, void *stream);

/* ---- tenyak_vision.cu ---- */
int ty_vision_layernorm(const void *x, const void *w, const void *b, void *out, int rows, int dim,
                        float eps, void *stream);
int ty_vision_gelu_tanh(void *x, size_t n, void *stream);
int ty_vision_gelu_erf(void *x, size_t n, void *stream);
int ty_vision_silu(void *x, size_t n, void *stream);
int ty_vision_pos_embed(const void *table, const void *indices, const void *weights, void *out,
                        int patches, int dim, void *stream);
int ty_vision_rope_axial(const void *src, void *dst, const void *cos, const void *sin, int tokens,
                         int heads, int dim, int src_col, int src_row, int dst_col, int dst_row,
                         void *stream);
int ty_vision_rope_pairwise(const void *src, void *dst, const void *cos, const void *sin,
                            int tokens, int heads, int dim, int src_col, int src_row, int dst_col,
                            int dst_row, void *stream);
int ty_vision_layerscale_add(const void *x, const void *gamma, void *resid, int rows, int dim,
                             void *stream);
int ty_vision_unmerge_patches(const void *pixel_values, void *out, int n_tokens, int merge,
                              int patch, int channels, void *stream);
int ty_vision_scatter_cls_and_patches(const void *class_emb, const void *cls_pos_emb,
                                      const void *patch_emb, const void *pos_emb,
                                      const void *cu_seqlens, const void *patch_index, void *out,
                                      int num_images, int num_patches, int dim, void *stream);
int ty_vision_gather_patches(const void *src, const void *patch_index, void *out, int num_patches,
                             int dim, void *stream);
int ty_vision_nemo_merge(const void *src, void *dst, int rows, int cols, int hidden,
                         int patch_major, void *stream);
int ty_vision_attn(const void *q, const void *k, const void *v, const void *cu_seqlens, void *out,
                   int tokens, int heads, int dim, int num_segments, int max_seg_len, int q_col,
                   int q_row, int k_col, int k_row, int v_col, int v_row, float scale, int variant,
                   void *stream);

#ifdef __cplusplus
}
#endif
