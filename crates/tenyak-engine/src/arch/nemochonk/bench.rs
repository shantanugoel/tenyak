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

    // 4. FP8 prefill GEMMs on tensor cores (8,192 rows, BM=256 dense tile).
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
            || {
                nemochonk::fp8_prefill_gemm(
                    &stream,
                    ffn.q_in.as_ptr(),
                    ffn.s_in.as_ptr(),
                    w1,
                    w1s,
                    ffn.h1.as_ptr(),
                    MAX_ROWS,
                    n1,
                    hidden,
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
            || {
                nemochonk::fp8_prefill_gemm(
                    &stream,
                    ffn.q_act.as_ptr(),
                    ffn.s_act.as_ptr(),
                    w2,
                    w2s,
                    ffn.h1.as_ptr(),
                    MAX_ROWS,
                    n2,
                    n1,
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

    // 8b. Sparse attention: decode indexer scan/select, decode attention and
    // prefill scoring/selection and attention at long contexts.
    {
        use crate::arch::nemochonk::sparse::{SparseWorkspace, DECODE_TILE, PREFILL_TILE};
        use crate::arch::nemochonk::state::SparseLayerView;
        let max_ctx = 1_048_576usize;
        let topk = ncfg.index_topk;
        let idx_row = 132usize;
        let idx_slot = max_ctx * idx_row;
        let kv_row = 528usize;
        let kv_slot = max_ctx * kv_row;
        let ws = SparseWorkspace::new(MAX_ROWS, hidden, max_ctx, topk, 256 << 20).unwrap();
        let mut host_q = vec![0u8; MAX_ROWS * 512];
        let mut seed = 0x9e3779b97f4a7c15u64;
        for b in &mut host_q {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let mut v = ((seed >> 24) as u8) & 0x3f;
            if v == 0x3f { v = 0x3e; }
            *b = v;
        }
        ws.q_fp8.copy_from_host(&host_q).unwrap();
        let mut host_sw = vec![0f32; MAX_ROWS * 4];
        for (i, v) in host_sw.iter_mut().enumerate() {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let u = ((seed >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
            *v = if i % 7 == 0 { -u * 0.05 } else { u * 0.05 };
        }
        ws.scaled_w.copy_from_host(&host_sw).unwrap();
        // Deterministic non-repeating index cache over four slots, with
        // power-of-two scales in [2^-9, 2^6].
        let mut host_idx = vec![0u8; 4 * idx_slot];
        for slot in 0..4usize {
            for p in 0..max_ctx {
                let off = slot * idx_slot + p * idx_row;
                for w in 0..16usize {
                    seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                    let mut v = seed;
                    for b in 0..8usize {
                        let mut c = (v & 0xff) as u8;
                        if (c & 0x7f) == 0x7f { c ^= 1; }
                        host_idx[off + w * 8 + b] = c;
                        v >>= 8;
                    }
                }
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                let exp = 118u32 + ((seed >> 56) as u32 % 15);
                host_idx[off + 128..off + 132].copy_from_slice(&(exp << 23).to_le_bytes());
            }
        }
        let index_bank = DeviceBuf::new(4 * idx_slot).unwrap();
        index_bank.copy_from_host(&host_idx).unwrap();
        drop(host_idx);
        let state = SparseLayerView {
            kv: std::ptr::null_mut(),
            k: std::ptr::null_mut(),
            v: std::ptr::null_mut(),
            indexer: index_bank.as_ptr(),
            kv_slot_bytes: kv_slot,
            index_slot_bytes: idx_slot,
            kv_row,
            index_row: idx_row,
            dtype: crate::KvDtype::Fp8,
        };
        let slots_dev = DeviceBuf::new(16).unwrap();
        let pos_dev = DeviceBuf::new(16).unwrap();
        for (rows, slot_ids) in [(1usize, vec![0i32]), (4usize, vec![0, 1, 2, 3])] {
            slots_dev.copy_from_host(&slot_ids).unwrap();
            for &ctx in &[8192usize, 65536, 262144, 1_048_576] {
                let pos = vec![(ctx - 1) as i32; rows];
                pos_dev.copy_from_host(&pos).unwrap();
                let bytes = rows as u64 * ctx as u64 * idx_row as u64;
                let iters = if ctx >= 1_048_576 { 2 } else if ctx >= 262_144 { 3 } else { 5 };
                bench(
                    &stream,
                    "sparse_decode_select",
                    rows,
                    &format!("ctx={ctx}"),
                    bytes,
                    iters,
                    1,
                    || {
                        ws.select_decode(
                            &stream,
                            state,
                            rows,
                            slots_dev.as_ptr().cast(),
                            pos_dev.as_ptr().cast(),
                            ctx,
                        )
                        .unwrap();
                    },
                );
            }
        }
        // Split decode selection at 1M context into score and select kernels.
        {
            let rows = 1usize;
            slots_dev.copy_from_host(&[0i32]).unwrap();
            pos_dev.copy_from_host(&[(1_048_576usize - 1) as i32]).unwrap();
            let ctx = 1_048_576usize;
            stream.sync().unwrap();
            let t = Instant::now();
            nemochonk::score_decode(
                &stream, ws.q_fp8.as_ptr().cast(), ws.scaled_w.as_ptr().cast(),
                state.indexer, state.index_slot_bytes,
                slots_dev.as_ptr().cast(), pos_dev.as_ptr().cast(),
                ws.scores.as_ptr().cast(), ws.tmax.as_ptr().cast(),
                ws.max_len, ws.ntile_dec, rows, topk, ctx,
            ).unwrap();
            stream.sync().unwrap();
            let t_score = t.elapsed();
            let t = Instant::now();
            nemochonk::select_rows(
                &stream, ws.scores.as_ptr().cast(), ws.tmax.as_ptr().cast(),
                pos_dev.as_ptr().cast(), ws.selected.as_ptr().cast(),
                rows, ws.max_len, ws.ntile_dec, topk, topk, DECODE_TILE,
            ).unwrap();
            stream.sync().unwrap();
            let t_sel = t.elapsed();
            println!("split decode select: score {:.3} ms, select {:.3} ms",
                t_score.as_secs_f64()*1e3, t_sel.as_secs_f64()*1e3);
        }
        // Decode attention over 2,048 selected rows per query from 528-byte cache rows.
        let kval = DeviceBuf::new(4 * kv_slot).unwrap();
        kval.zero().unwrap();
        let mut host_sel = vec![0i32; 4 * topk];
        let step = max_ctx / topk;
        for r in 0..4usize {
            for i in 0..topk {
                host_sel[r * topk + i] = (i * step + r * 7) as i32;
            }
        }
        ws.selected.copy_from_host(&host_sel).unwrap();
        for (rows, slot_ids) in [(1usize, vec![0i32]), (4usize, vec![0, 1, 2, 3])] {
            slots_dev.copy_from_host(&slot_ids).unwrap();
            let bytes = rows as u64 * topk as u64 * kv_row as u64;
            bench(
                &stream,
                "sparse_decode_attn",
                rows,
                &format!("sel={topk}"),
                bytes,
                20,
                3,
                || {
                    nemochonk::attention_decode(
                        &stream,
                        ws.q.as_ptr(),
                        kval.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        kv_slot,
                        slots_dev.as_ptr().cast(),
                        ws.selected.as_ptr().cast(),
                        rows,
                        topk,
                        topk,
                        true,
                        ws.decode_partial.as_ptr(),
                        ws.decode_ml.as_ptr(),
                        ws.attn.as_ptr(),
                    )
                    .unwrap();
                },
            );
        }
        // Prefill: 8,192-row chunk at 8k, 64k and 256k contexts.
        let mut host_pre_sel = vec![0i32; MAX_ROWS * topk];
        for r in 0..MAX_ROWS {
            let last = 262_144 + r;
            let first = last + 1 - topk;
            for i in 0..topk {
                host_pre_sel[r * topk + i] = (first + i) as i32;
            }
        }
        ws.selected.copy_from_host(&host_pre_sel).unwrap();
        drop(host_pre_sel);
        ws.q.zero().unwrap();
        for &ctx in &[8192usize, 65536, 262144] {
            let qblocks = MAX_ROWS.div_ceil(64) as u64;
            let bytes = qblocks * idx_row as u64 * (ctx as u64 + MAX_ROWS as u64 / 2) + (MAX_ROWS * 512) as u64;
            let iters = if ctx >= 262_144 { 2 } else if ctx >= 65_536 { 3 } else { 5 };
            bench(
                &stream,
                "sparse_prefill_select",
                MAX_ROWS,
                &format!("ctx={ctx}"),
                bytes,
                iters,
                1,
                || {
                    ws.select_prefill(&stream, state, 0, ctx, MAX_ROWS).unwrap();
                },
            );
            if ctx == 262_144 {
                let mut b0 = 0usize;
                let mut t_score = std::time::Duration::ZERO;
                let mut t_sel = std::time::Duration::ZERO;
                let mut pos_host = vec![0i32; ws.batch_rows];
                while b0 < MAX_ROWS {
                    let n = (MAX_ROWS - b0).min(ws.batch_rows);
                    for i in 0..n { pos_host[i] = (ctx + b0 + i) as i32; }
                    ws.positions.copy_from_host(&pos_host[..n]).unwrap();
                    let max_vis = ctx + b0 + n;
                    let ntiles = max_vis.div_ceil(64).max(1);
                    let ntile_max = ws.ntile_pre;
                    let qblocks = n.div_ceil(64);
                    let nchunks = (96usize.div_ceil(qblocks)).clamp(1, ntiles);
                    let chunk_tiles = ntiles.div_ceil(nchunks);
                    let q = unsafe { (ws.q_fp8.as_ptr() as *const u8).add(b0 * 512) };
                    let sw = unsafe { (ws.scaled_w.as_ptr() as *const f32).add(b0 * 4) };
                    stream.sync().unwrap();
                    let t = Instant::now();
                    nemochonk::score_prefill(
                        &stream, q.cast(), sw, state.indexer, state.index_slot_bytes,
                        0, ctx + b0, n, max_vis, ntiles, chunk_tiles,
                        ws.scores.as_ptr().cast(), ws.tmax.as_ptr().cast(),
                        ws.max_len, ntile_max,
                    ).unwrap();
                    stream.sync().unwrap();
                    t_score += t.elapsed();
                    let out = unsafe { (ws.selected.as_ptr() as *mut i32).add(b0 * topk) };
                    let t = Instant::now();
                    nemochonk::select_rows(
                        &stream, ws.scores.as_ptr().cast(), ws.tmax.as_ptr().cast(),
                        ws.positions.as_ptr().cast(), out, n, ws.max_len, ntile_max,
                        topk, topk, PREFILL_TILE,
                    ).unwrap();
                    stream.sync().unwrap();
                    t_sel += t.elapsed();
                    b0 += n;
                }
                println!("split prefill select: score {:.3} ms, select {:.3} ms (batches {})",
                    t_score.as_secs_f64()*1e3, t_sel.as_secs_f64()*1e3, MAX_ROWS.div_ceil(ws.batch_rows));
            }
            let attn_bytes = MAX_ROWS as u64 * topk as u64 * kv_row as u64;
            let iters = if ctx >= 262_144 { 2 } else if ctx >= 65_536 { 3 } else { 5 };
            bench(
                &stream,
                "sparse_prefill_attn",
                MAX_ROWS,
                &format!("ctx={ctx} sel={topk}"),
                attn_bytes,
                iters,
                1,
                || {
                    nemochonk::attention_prefill(
                        &stream,
                        ws.q.as_ptr(),
                        kval.as_ptr(),
                        std::ptr::null(),
                        std::ptr::null(),
                        kv_slot,
                        0,
                        ws.selected.as_ptr().cast(),
                        MAX_ROWS,
                        topk,
                        topk,
                        true,
                        ws.attn.as_ptr(),
                    )
                    .unwrap();
                },
            );
        }
        let _ = PREFILL_TILE;
        let _ = ws.max_len;
        let _ = (ws.ntile_pre, ws.ntile_dec);
    }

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
