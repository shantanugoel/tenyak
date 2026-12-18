//! Real-shape timings for the NemoChonk FFN, router, expert and head kernels.
//! Run through tools/gpu --exclusive with --needs-gib 70.

use std::path::Path;
use std::time::Instant;

use tenyak_cuda::{inkling2, inkling2_mma, kernels, nemochonk, DeviceBuf, Lt, Stream};
use tenyak_model::config::ArchConfig;
use tenyak_model::store::{StoreOptions, StorePolicy};
use tenyak_model::{ModelConfig, ModelStore};

use super::ffn::{FfnWeights, FfnWorkspace};
use super::head::{HeadWeights, HeadWorkspace};
use super::moe::{MoeWeights, MoeWorkspace};

const MAX_ROWS: usize = 8192;
const PREFILL_BM: usize = 64;

fn bench<F: FnMut()>(
    stream: &Stream,
    name: &str,
    rows: usize,
    shape: &str,
    bytes: u64,
    iters: usize,
    warmup: usize,
    mut f: F,
) -> f64 {
    for _ in 0..warmup {
        f();
    }
    stream.sync().unwrap();
    let t = Instant::now();
    for _ in 0..iters {
        f();
    }
    stream.sync().unwrap();
    let ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
    let gbps = bytes as f64 / (ms * 1e6);
    println!(
        "bench {name:<26} rows={rows:5} shape={shape:<18} ms={ms:9.4} bytes={bytes:11} GB/s={gbps:7.1}"
    );
    ms
}

fn fp8_w_bytes(n: usize, k: usize) -> u64 {
    (n * k + n * (k / 32)) as u64
}

fn fp8_x_bytes(r: usize, k: usize) -> u64 {
    (r * k + r * (k / 32)) as u64
}

fn used_experts(ids: &[i32], experts: usize) -> usize {
    let mut seen = vec![false; experts];
    for &e in ids {
        if e >= 0 && (e as usize) < experts {
            seen[e as usize] = true;
        }
    }
    seen.into_iter().filter(|&v| v).count()
}

pub fn run(model_dir: &Path) -> Result<(), String> {
    let cfg = ModelConfig::from_dir(model_dir).map_err(|e| format!("config: {e}"))?;
    let ArchConfig::NemoChonk(ncfg) = &cfg.arch else {
        return Err("nemobench expects a NemoChonk checkpoint".into());
    };
    let options = StoreOptions { include_mtp: false };
    let store = ModelStore::open_with_policy(
        model_dir,
        StorePolicy::from_config(&cfg, false),
        options,
    )
    .map_err(|e| format!("open store: {e}"))?;
    let dense_spec = ncfg
        .blocks
        .iter()
        .find(|b| matches!(b.ffn, Some(tenyak_model::nemochonk::NemoFfn::Dense(_))))
        .ok_or("no dense block")?;
    let dense_layer = match dense_spec.ffn.unwrap() {
        tenyak_model::nemochonk::NemoFfn::Dense(l) => l,
        _ => unreachable!(),
    };
    let moe_spec = ncfg
        .blocks
        .iter()
        .find(|b| b.ffn == Some(tenyak_model::nemochonk::NemoFfn::Moe))
        .ok_or("no MoE block")?;
    let dense = FfnWeights::resolve(&store, &format!("layers.{dense_layer}.ffn.ffn"))?;
    let shared = FfnWeights::resolve(
        &store,
        &format!("layers.{}.shared_experts", moe_spec.sublayer),
    )?;
    let moe = MoeWeights::resolve(&store, moe_spec.sublayer, ncfg)?;
    let head = HeadWeights::resolve(&store)?;

    let stream = Stream::new().unwrap();
    let lt = Lt::new(32).unwrap();
    let inter_cap = ncfg.dense.max(ncfg.expert_hidden);
    let ffn = FfnWorkspace::new(MAX_ROWS, ncfg.hidden, inter_cap)?;
    let mw = MoeWorkspace::new(ncfg, MAX_ROWS)?;
    let head_ws = HeadWorkspace::new(MAX_ROWS, ncfg.hidden)?;
    let big_bf16 = DeviceBuf::new(MAX_ROWS * inter_cap * 2).unwrap();
    big_bf16.zero().unwrap();
    ffn.q_in.zero().unwrap();
    ffn.s_in.zero().unwrap();
    ffn.q_act.zero().unwrap();
    ffn.s_act.zero().unwrap();
    mw.xq.zero().unwrap();
    mw.xs.zero().unwrap();
    mw.latent_in.zero().unwrap();
    mw.normed.zero().unwrap();
    mw.router_logits.zero().unwrap();
    mw.latent_sum.zero().unwrap();
    mw.y2.zero().unwrap();
    mw.topk_ids.zero().unwrap();
    mw.topk_weights.zero().unwrap();
    mw.routed_out.zero().unwrap();

    let (hidden, vocab) = (ncfg.hidden, ncfg.vocab);
    let (experts, topk, latent, inter) = (
        ncfg.experts,
        ncfg.expert_topk,
        ncfg.expert_latent,
        ncfg.expert_hidden,
    );
    let w = |id| store.device_ptr(id).unwrap();
    let dense_w1 = w(dense.w1);
    let dense_w1s = w(dense.w1_scale);
    let dense_w2 = w(dense.w2);
    let dense_w2s = w(dense.w2_scale);
    let shared_w1 = w(shared.w1);
    let shared_w1s = w(shared.w1_scale);
    let shared_w2 = w(shared.w2);
    let shared_w2s = w(shared.w2_scale);
    let up_w = w(moe.up);
    let routed_norm = w(moe.routed_norm);

    println!("nemobench: hidden {hidden}, dense {}, experts {experts}, top_k {topk}, inter {inter}, latent {latent}, vocab {vocab}", ncfg.dense);
    println!("bytes = unique weight + activation input bytes read (writes excluded); grouped prefill tiles may reload tiles from DRAM");

    // 1. MXFP8 input rounding.
    for &r in &[1usize, 4, 16, 8192] {
        let iters = if r <= 16 { 100 } else { 5 };
        bench(
            &stream,
            "mxfp8_quant",
            r,
            &format!("k={hidden}"),
            (r * hidden * 2) as u64,
            iters,
            2,
            || {
                nemochonk::mxfp8_quant(
                    &stream,
                    big_bf16.as_ptr(),
                    ffn.q_in.as_ptr(),
                    ffn.s_in.as_ptr(),
                    r,
                    hidden,
                )
                .unwrap();
            },
        );
    }

    // 2. Clamped activation + MXFP8 rounding (dense and shared widths).
    for (tag, cols) in [("dense", ncfg.dense), ("shared", ncfg.expert_hidden)] {
        for &r in &[1usize, 4, 16, 8192] {
            let iters = if r <= 16 { 100 } else { 5 };
            bench(
                &stream,
                "act_quant",
                r,
                &format!("{tag} c={cols}"),
                (r * cols * 2) as u64,
                iters,
                2,
                || {
                    nemochonk::act_quant(
                        &stream,
                        big_bf16.as_ptr(),
                        ffn.q_act.as_ptr(),
                        ffn.s_act.as_ptr(),
                        r,
                        cols,
                        false,
                        true,
                    )
                    .unwrap();
                },
            );
        }
    }

    // 3. FP8 linear decode (1..16 rows).
    for (tag, w1, w1s, w2, w2s, n1, n2) in [
        (
            "dense",
            dense_w1,
            dense_w1s,
            dense_w2,
            dense_w2s,
            ncfg.dense,
            hidden,
        ),
        (
            "shared",
            shared_w1,
            shared_w1s,
            shared_w2,
            shared_w2s,
            ncfg.expert_hidden,
            hidden,
        ),
    ] {
        for &r in &[1usize, 4, 16] {
            let iters = if r <= 4 { 100 } else { 50 };
            bench(
                &stream,
                "fp8_linear_decode_w1",
                r,
                &format!("{tag} n={n1} k={hidden}"),
                fp8_w_bytes(n1, hidden) + fp8_x_bytes(r, hidden),
                iters,
                2,
                || {
                    nemochonk::fp8_linear_decode(
                        &stream,
                        ffn.q_in.as_ptr(),
                        ffn.s_in.as_ptr(),
                        w1,
                        w1s,
                        ffn.h1.as_ptr(),
                        r,
                        n1,
                        hidden,
                        false,
                    )
                    .unwrap();
                },
            );
            bench(
                &stream,
                "fp8_linear_decode_w2",
                r,
                &format!("{tag} n={n2} k={n1}"),
                fp8_w_bytes(n2, n1) + fp8_x_bytes(r, n1),
                iters,
                2,
                || {
                    nemochonk::fp8_linear_decode(
                        &stream,
                        ffn.q_act.as_ptr(),
                        ffn.s_act.as_ptr(),
                        w2,
                        w2s,
                        ffn.h1.as_ptr(),
                        r,
                        n2,
                        n1,
                        false,
                    )
                    .unwrap();
                },
            );
        }
    }

    // 4. FP8 prefill GEMMs on tensor cores (8,192 rows, existing grouped MXFP8 kernel).
    let tiles = MAX_ROWS.div_ceil(PREFILL_BM);
    let te: Vec<i32> = vec![0; tiles];
    let ts: Vec<i32> = (0..tiles).map(|t| (t * PREFILL_BM) as i32).collect();
    let tc: Vec<i32> = (0..tiles)
        .map(|t| (MAX_ROWS - t * PREFILL_BM).min(PREFILL_BM) as i32)
        .collect();
    ffn.tile_expert.copy_from_host(&te).unwrap();
    ffn.tile_start.copy_from_host(&ts).unwrap();
    ffn.tile_count.copy_from_host(&tc).unwrap();
    for (tag, w1, w1s, w2, w2s, n1, n2) in [
        (
            "dense",
            dense_w1,
            dense_w1s,
            dense_w2,
            dense_w2s,
            ncfg.dense,
            hidden,
        ),
        (
            "shared",
            shared_w1,
            shared_w1s,
            shared_w2,
            shared_w2s,
            ncfg.expert_hidden,
            hidden,
        ),
    ] {
        bench(
            &stream,
            "fp8_prefill_w1_mma",
            MAX_ROWS,
            &format!("{tag} n={n1} k={hidden}"),
            fp8_w_bytes(n1, hidden) + fp8_x_bytes(MAX_ROWS, hidden),
            3,
            1,
            || unsafe {
                inkling2_mma::moe_gemm_mxfp8(
                    &stream,
                    ffn.q_in.as_ptr(),
                    ffn.s_in.as_ptr(),
                    w1,
                    w1s,
                    ffn.tile_expert.as_ptr().cast(),
                    ffn.tile_start.as_ptr().cast(),
                    ffn.tile_count.as_ptr().cast(),
                    std::ptr::null(),
                    ffn.h1.as_ptr(),
                    n1,
                    hidden,
                    tiles,
                    PREFILL_BM,
                )
                .unwrap();
            },
        );
        bench(
            &stream,
            "fp8_prefill_w2_mma",
            MAX_ROWS,
            &format!("{tag} n={n2} k={n1}"),
            fp8_w_bytes(n2, n1) + fp8_x_bytes(MAX_ROWS, n1),
            3,
            1,
            || unsafe {
                inkling2_mma::moe_gemm_mxfp8(
                    &stream,
                    ffn.q_act.as_ptr(),
                    ffn.s_act.as_ptr(),
                    w2,
                    w2s,
                    ffn.tile_expert.as_ptr().cast(),
                    ffn.tile_start.as_ptr().cast(),
                    ffn.tile_count.as_ptr().cast(),
                    std::ptr::null(),
                    ffn.h1.as_ptr(),
                    n2,
                    n1,
                    tiles,
                    PREFILL_BM,
                )
                .unwrap();
            },
        );
    }

    // 5. Stacked router/latent matrix (1280 x 3072 bf16).
    for &r in &[1usize, 4, 16] {
        let iters = if r <= 4 { 100 } else { 50 };
        bench(
            &stream,
            "stacked_decode",
            r,
            &format!("n={} k={hidden}", experts + latent),
            (r * hidden * 2 + (experts + latent) * hidden * 2) as u64,
            iters,
            2,
            || {
                nemochonk::stacked_decode(
                    &stream,
                    big_bf16.as_ptr(),
                    w(moe.input),
                    mw.router_logits.as_ptr() as *mut f32,
                    mw.latent_in.as_ptr(),
                    r,
                    experts,
                    latent,
                    hidden,
                )
                .unwrap();
            },
        );
    }
    bench(
        &stream,
        "stacked_prefill",
        MAX_ROWS,
        &format!("n={} k={hidden}", experts + latent),
        (MAX_ROWS * hidden * 2 + (experts + latent) * hidden * 2) as u64,
        3,
        1,
        || {
            mw.router_latent_prefill(
                &stream,
                &lt,
                &moe,
                big_bf16.as_ptr(),
                mw.router_logits.as_ptr() as *mut f32,
                mw.latent_in.as_ptr(),
                MAX_ROWS,
            )
            .unwrap();
        },
    );

    // 6. Router top-k.
    for &r in &[1usize, 4, 16, 8192] {
        let iters = if r <= 16 { 50 } else { 5 };
        bench(
            &stream,
            "router_topk",
            r,
            &format!("e={experts} k={topk}"),
            (r * experts * 4 + experts * 4) as u64,
            iters,
            2,
            || {
                inkling2::router_topk(
                    &stream,
                    mw.router_logits.as_ptr() as *const f32,
                    w(moe.bias) as *const f32,
                    mw.topk_weights.as_ptr() as *mut f32,
                    mw.topk_ids.as_ptr() as *mut i32,
                    r,
                    experts,
                    topk,
                    3.16,
                )
                .unwrap();
            },
        );
    }

    // 7. Routed experts decode (1, 4, 16 rows) and prefill (8,192 rows).
    mw.fill_table(&moe)?;
    let mut used_by_rows = Vec::new();
    let mut w1_ms_by_rows = Vec::new();
    let mut w2_ms_by_rows = Vec::new();
    for &r in &[1usize, 4, 16] {
        let p = r * topk;
        let ids: Vec<i32> = (0..r)
            .flat_map(|row| {
                (0..topk).map(move |slot| (((row % 8) * topk + slot) % experts) as i32)
            })
            .collect();
        let wts: Vec<f32> = (0..p).map(|i| 1.0f32 / (1 + (i % topk)) as f32).collect();
        mw.topk_ids.copy_from_host(&ids).unwrap();
        mw.topk_weights.copy_from_host(&wts).unwrap();
        let used = used_experts(&ids, experts);
        used_by_rows.push(used);
        let iters = if r <= 4 { 50 } else { 30 };
        bench(
            &stream,
            "decode_group",
            r,
            &format!("used={used} e={experts}"),
            0,
            iters,
            2,
            || {
                nemochonk::decode_group(
                    &stream,
                    mw.topk_ids.as_ptr() as *const i32,
                    mw.dst2src.as_ptr() as *mut i32,
                    mw.pair_token.as_ptr() as *mut i32,
                    mw.expert_list.as_ptr() as *mut i32,
                    mw.used_count.as_ptr() as *mut i32,
                    r,
                    topk,
                    experts,
                )
                .unwrap();
            },
        );
        // Group metadata outside the per-kernel timing.
        nemochonk::decode_group(
            &stream,
            mw.topk_ids.as_ptr() as *const i32,
            mw.dst2src.as_ptr() as *mut i32,
            mw.pair_token.as_ptr() as *mut i32,
            mw.expert_list.as_ptr() as *mut i32,
            mw.used_count.as_ptr() as *mut i32,
            r,
            topk,
            experts,
        )
        .unwrap();
        let m1 = bench(
            &stream,
            "experts_decode_w1",
            r,
            &format!("used={used} k={latent} n={inter}"),
            used as u64
                * (inter as u64 * (latent as u64 / 2) + inter as u64 * (latent as u64 / 32))
                + (r * latent + r * (latent / 32)) as u64,
            iters,
            2,
            || {
                nemochonk::experts_decode_w1(
                    &stream,
                    mw.xq.as_ptr(),
                    mw.xs.as_ptr(),
                    mw.table.as_ptr(),
                    mw.dst2src.as_ptr() as *const i32,
                    mw.pair_token.as_ptr() as *const i32,
                    mw.expert_list.as_ptr() as *const i32,
                    mw.used_count.as_ptr() as *const i32,
                    mw.mid_q.as_ptr(),
                    mw.mid_s.as_ptr(),
                    inter,
                    latent,
                    p,
                )
                .unwrap();
            },
        );
        let m2 = bench(
            &stream,
            "experts_decode_w2",
            r,
            &format!("used={used} n={latent} k={inter}"),
            used as u64
                * (latent as u64 * (inter as u64 / 2) + latent as u64 * (inter as u64 / 32))
                + (p * inter + p * (inter / 32)) as u64,
            iters,
            2,
            || {
                nemochonk::experts_decode_w2(
                    &stream,
                    mw.mid_q.as_ptr(),
                    mw.mid_s.as_ptr(),
                    mw.table.as_ptr(),
                    mw.dst2src.as_ptr() as *const i32,
                    mw.expert_list.as_ptr() as *const i32,
                    mw.used_count.as_ptr() as *const i32,
                    mw.y2.as_ptr() as *mut f32,
                    latent,
                    inter,
                    p,
                )
                .unwrap();
            },
        );
        w1_ms_by_rows.push(m1);
        w2_ms_by_rows.push(m2);
        bench(
            &stream,
            "combine_norm",
            r,
            &format!("k={topk} l={latent}"),
            (p * latent * 4 + latent * 2) as u64,
            iters,
            2,
            || {
                nemochonk::moe_combine_norm(
                    &stream,
                    mw.y2.as_ptr() as *const f32,
                    std::ptr::null(),
                    mw.topk_weights.as_ptr() as *const f32,
                    routed_norm as *const std::ffi::c_void,
                    mw.latent_sum.as_ptr() as *mut f32,
                    mw.normed.as_ptr(),
                    r,
                    topk,
                    latent,
                )
                .unwrap();
            },
        );
        bench(
            &stream,
            "experts_decode_path",
            r,
            &format!("used={used}"),
            used as u64
                * (inter as u64 * (latent as u64 / 2)
                    + inter as u64 * (latent as u64 / 32)
                    + latent as u64 * (inter as u64 / 2)
                    + latent as u64 * (inter as u64 / 32)),
            iters,
            2,
            || {
                mw.experts_decode(
                    &stream,
                    &moe,
                    mw.latent_in.as_ptr(),
                    mw.topk_ids.as_ptr() as *const i32,
                    mw.topk_weights.as_ptr() as *const f32,
                    mw.latent_sum.as_ptr() as *mut f32,
                    mw.normed.as_ptr(),
                    r,
                )
                .unwrap();
            },
        );
    }
    let row1_bytes = used_by_rows[0] as f64
        * (inter as f64 * (latent as f64 / 2.0)
            + inter as f64 * (latent as f64 / 32.0)
            + latent as f64 * (inter as f64 / 2.0)
            + latent as f64 * (inter as f64 / 32.0));
    let floor_ms = row1_bytes / 198.0e9 * 1e3;
    let row1_kernel_ms = w1_ms_by_rows[0] + w2_ms_by_rows[0];
    println!(
        "decode target experts rows=1: used_experts={} bytes={:.0} floor_bytes/198GBs={:.4} ms w1+w2={:.4} ms ratio={:.3} <= 1.3 {}",
        used_by_rows[0],
        row1_bytes,
        floor_ms,
        row1_kernel_ms,
        row1_kernel_ms / floor_ms,
        if row1_kernel_ms <= 1.3 * floor_ms { "PASS" } else { "FAIL" }
    );

    // Expert prefill at 8,192 rows.
    let p_prefill = MAX_ROWS * topk;
    let ids: Vec<i32> = (0..p_prefill)
        .map(|p| (p % experts) as i32)
        .collect();
    let wts: Vec<f32> = (0..p_prefill).map(|i| 1.0f32 / (1 + (i % topk)) as f32).collect();
    mw.topk_ids.copy_from_host(&ids).unwrap();
    mw.topk_weights.copy_from_host(&wts).unwrap();
    let used_all = used_experts(&ids, experts);
    nemochonk::mxfp8_quant(
        &stream,
        mw.latent_in.as_ptr(),
        mw.xq.as_ptr(),
        mw.xs.as_ptr(),
        MAX_ROWS,
        latent,
    )
    .unwrap();
    let max_tiles_prefill = inkling2_mma::moe_max_tiles(MAX_ROWS, experts, topk, PREFILL_BM);
    unsafe {
        inkling2_mma::moe_sort(
            &stream,
            mw.topk_ids.as_ptr() as *const i32,
            mw.dst2src.as_ptr() as *mut i32,
            mw.src2dst.as_ptr() as *mut i32,
            mw.pair_token.as_ptr() as *mut i32,
            mw.expert_count.as_ptr() as *mut i32,
            mw.expert_offset.as_ptr() as *mut i32,
            mw.tile_expert.as_ptr() as *mut i32,
            mw.tile_start.as_ptr() as *mut i32,
            mw.tile_count.as_ptr() as *mut i32,
            MAX_ROWS,
            experts,
            topk,
            PREFILL_BM,
        )
        .unwrap();
    }
    bench(
        &stream,
        "experts_prefill_w1_mma",
        MAX_ROWS,
        &format!("used={used_all} k={latent} n={inter}"),
        used_all as u64
            * (inter as u64 * (latent as u64 / 2) + inter as u64 * (latent as u64 / 32))
            + (MAX_ROWS * latent + MAX_ROWS * (latent / 32)) as u64,
        2,
        1,
        || {
            nemochonk::expert_w1_mxfp4(
                &stream,
                mw.xq.as_ptr(),
                mw.xs.as_ptr(),
                mw.table.as_ptr(),
                mw.tile_expert.as_ptr() as *const i32,
                mw.tile_start.as_ptr() as *const i32,
                mw.tile_count.as_ptr() as *const i32,
                mw.pair_token.as_ptr() as *const i32,
                mw.mid_q.as_ptr(),
                mw.mid_s.as_ptr(),
                inter,
                latent,
                max_tiles_prefill,
            )
            .unwrap();
        },
    );
    bench(
        &stream,
        "experts_prefill_w2_mma",
        MAX_ROWS,
        &format!("used={used_all} n={latent} k={inter}"),
        used_all as u64
            * (latent as u64 * (inter as u64 / 2) + latent as u64 * (inter as u64 / 32))
            + (p_prefill * inter + p_prefill * (inter / 32)) as u64,
        2,
        1,
        || {
            nemochonk::expert_w2_mxfp4(
                &stream,
                mw.mid_q.as_ptr(),
                mw.mid_s.as_ptr(),
                mw.table.as_ptr(),
                mw.tile_expert.as_ptr() as *const i32,
                mw.tile_start.as_ptr() as *const i32,
                mw.tile_count.as_ptr() as *const i32,
                mw.y2.as_ptr() as *mut f32,
                latent,
                inter,
                max_tiles_prefill,
            )
            .unwrap();
        },
    );
    bench(
        &stream,
        "combine_norm",
        MAX_ROWS,
        &format!("k={topk} l={latent}"),
        (p_prefill * latent * 4 + latent * 2) as u64,
        2,
        1,
        || {
            nemochonk::moe_combine_norm(
                &stream,
                mw.y2.as_ptr() as *const f32,
                mw.src2dst.as_ptr() as *const i32,
                mw.topk_weights.as_ptr() as *const f32,
                routed_norm as *const std::ffi::c_void,
                mw.latent_sum.as_ptr() as *mut f32,
                mw.normed.as_ptr(),
                MAX_ROWS,
                topk,
                latent,
            )
            .unwrap();
        },
    );
    bench(
        &stream,
        "experts_prefill_path",
        MAX_ROWS,
        &format!("used={used_all}"),
        used_all as u64
            * (inter as u64 * (latent as u64 / 2)
                + inter as u64 * (latent as u64 / 32)
                + latent as u64 * (inter as u64 / 2)
                + latent as u64 * (inter as u64 / 32)),
        2,
        1,
        || {
            mw.experts_prefill(
                &stream,
                &moe,
                mw.latent_in.as_ptr(),
                mw.topk_ids.as_ptr() as *const i32,
                mw.topk_weights.as_ptr() as *const f32,
                mw.latent_sum.as_ptr() as *mut f32,
                mw.normed.as_ptr(),
                MAX_ROWS,
            )
            .unwrap();
        },
    );

    // 8. Latent norm + up projection.
    for &r in &[1usize, 4, 16] {
        let iters = if r <= 4 { 100 } else { 50 };
        bench(
            &stream,
            "up_decode",
            r,
            &format!("n={hidden} k={latent}"),
            (hidden * latent * 2 + r * latent * 2) as u64,
            iters,
            2,
            || {
                kernels::skinny_gemm(
                    &stream,
                    mw.normed.as_ptr(),
                    up_w,
                    mw.routed_out.as_ptr(),
                    r,
                    hidden,
                    latent,
                )
                .unwrap();
            },
        );
    }
    bench(
        &stream,
        "up_prefill",
        MAX_ROWS,
        &format!("n={hidden} k={latent}"),
        (hidden * latent * 2 + MAX_ROWS * latent * 2) as u64,
        2,
        1,
        || {
            lt.gemm_bf16_raw(
                &stream,
                mw.normed.as_ptr(),
                up_w,
                mw.routed_out.as_ptr(),
                MAX_ROWS,
                hidden,
                latent,
            )
            .unwrap();
        },
    );

    // 9. Output head: selected rows only; full-vocab logits for the requested rows.
    let logits = DeviceBuf::new(MAX_ROWS * vocab * 4).unwrap();
    for &r in &[1usize, 4, 16] {
        let order: Vec<usize> = (0..r).collect();
        let iters = if r <= 4 { 20 } else { 10 };
        bench(
            &stream,
            "head",
            r,
            &format!("vocab={vocab} h={hidden}"),
            (vocab * hidden * 2 + r * hidden * 2) as u64,
            iters,
            2,
            || {
                head_ws
                    .logits(
                        &stream,
                        &lt,
                        &head,
                        big_bf16.as_ptr(),
                        r,
                        &order,
                        logits.as_ptr() as *mut f32,
                    )
                    .unwrap();
            },
        );
    }
    {
        let order: Vec<usize> = (0..MAX_ROWS).collect();
        bench(
            &stream,
            "head_all_rows",
            MAX_ROWS,
            &format!("vocab={vocab} h={hidden}"),
            (vocab * hidden * 2 + MAX_ROWS * hidden * 2) as u64,
            1,
            1,
            || {
                head_ws
                    .logits(
                        &stream,
                        &lt,
                        &head,
                        big_bf16.as_ptr(),
                        MAX_ROWS,
                        &order,
                        logits.as_ptr() as *mut f32,
                    )
                    .unwrap();
            },
        );
    }
    {
        let one = [MAX_ROWS - 1usize];
        bench(
            &stream,
            "head_selected_1_of_8192",
            1,
            &format!("input_rows={MAX_ROWS}"),
            (vocab * hidden * 2 + hidden * 2) as u64,
            10,
            2,
            || {
                head_ws
                    .logits(
                        &stream,
                        &lt,
                        &head,
                        big_bf16.as_ptr(),
                        MAX_ROWS,
                        &one,
                        logits.as_ptr() as *mut f32,
                    )
                    .unwrap();
            },
        );
    }

    // 10. Full routed decode/prefill paths at a few row counts.
    for &r in &[1usize, 4, 16] {
        let iters = if r <= 4 { 20 } else { 10 };
        bench(
            &stream,
            "routed_decode_path",
            r,
            &format!("hidden={hidden}"),
            0,
            iters,
            1,
            || {
                mw.routed_decode(&stream, &moe, big_bf16.as_ptr(), r).unwrap();
            },
        );
    }
    bench(
        &stream,
        "routed_prefill_path",
        MAX_ROWS,
        &format!("hidden={hidden}"),
        0,
        1,
        1,
        || {
            mw.routed_prefill(&stream, &lt, &moe, big_bf16.as_ptr(), MAX_ROWS)
                .unwrap();
        },
    );

    let _ = p_prefill;
    Ok(())
}
