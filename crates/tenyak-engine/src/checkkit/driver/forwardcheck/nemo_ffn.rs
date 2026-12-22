//! Teacher-forced checks of NemoChonk FFN, router, routed experts and head.

use std::collections::hash_map::DefaultHasher;
use std::ffi::c_void;
use std::hash::Hasher;
use std::path::Path;

use tenyak_cuda::testutil::{download, round_bf16, to_bf16};
use tenyak_cuda::bf16_to_f32;
use tenyak_cuda::nemochonk::{self, ResidualRead, ResidualWrite};
use tenyak_cuda::{DeviceBuf, Lt, Stream};
use tenyak_model::nemochonk::{NemoConfig as C, NemoFfn};
use tenyak_model::ModelStore;

use crate::arch::nemochonk::ffn::{FfnWeights, FfnWorkspace};
use crate::arch::nemochonk::head::{HeadWeights, HeadWorkspace};
use crate::arch::nemochonk::moe::{MoeWeights, MoeWorkspace};
use crate::golden::Golden;

use super::nemo_common::same_bits;
use super::nemo_gdp::relative_l2;

// Tolerances derived from bf16 rounding, not from the observed errors.
// A bf16 value has half an ulp of at most 2^-8 relative; two computations that
// each round a bf16 result once can differ by at most 2^-7 relative per value.
const BF16_OUT_BOUND: f64 = 1.0 / 128.0;
// The router and head are f32 dot products of exact bf16 inputs and weights;
// only the f32 accumulation order differs (K * 2^-24 worst, sqrt(K) typical).
const F32_DOT_BOUND: f64 = 1.0e-5;
// Sigmoid/division over those logits changes by at most a quarter of the logit
// difference; the same f32 arithmetic bound covers it.
const ROUTER_SCORE_BOUND: f64 = 1.0e-5;
// Both expert projections take MXFP8 inputs; each input block rounds to E4M3 at
// most 2^-4 relative, so two stages bound the fork-vs-FP8 difference at 2^-3.
const EXPERT_FORK_BOUND: f64 = 2.0 / 16.0;

struct Errors {
    worst: Vec<(&'static str, f64, f64)>,
    ok: bool,
}

impl Errors {
    fn new(items: &[(&'static str, f64)]) -> Self {
        Self {
            worst: items.iter().map(|&(n, b)| (n, 0.0, b)).collect(),
            ok: true,
        }
    }

    fn check(&mut self, name: &'static str, got: &[f32], want: &[f32]) {
        let err = relative_l2(got, want);
        let finite = got.iter().all(|v| v.is_finite()) && err.is_finite();
        let entry = self
            .worst
            .iter_mut()
            .find(|(n, _, _)| *n == name)
            .unwrap_or_else(|| panic!("unknown quantity {name}"));
        entry.1 = entry.1.max(err);
        if !finite || err > entry.2 {
            self.ok = false;
            println!("{name}: rel L2 {err:.3e} > bound {:.1e} (non-finite {})", entry.2, !finite);
        }
    }

    fn report(&mut self, label: &str) {
        for (name, got, bound) in &self.worst {
            let pass = got.is_finite() && *got <= *bound;
            self.ok &= pass;
            println!(
                "{label} {name:18} max rel L2 {got:.3e} <= {bound:.1e} {}",
                if pass { "PASS" } else { "FAIL" }
            );
        }
    }
}

struct TinyFixture {
    stream: Stream,
    lt: Lt,
    hidden: usize,
    ffn: FfnWorkspace,
    moe: MoeWorkspace,
    expert_table: DeviceBuf,
    head: HeadWorkspace,
    input: DeviceBuf,
    output: DeviceBuf,
    latent_input: DeviceBuf,
    ids: DeviceBuf,
    wts: DeviceBuf,
    logits: DeviceBuf,
    quant_q: DeviceBuf,
    quant_s: DeviceBuf,
    fp8_checked: usize,
    fp8_blocks: usize,
}

impl TinyFixture {
    fn new(cfg: &C, rows: usize, head_rows: usize) -> Self {
        let inter_cap = cfg.dense.max(cfg.expert_hidden);
        let hidden = cfg.hidden;
        let vocab = cfg.vocab;
        let stream = Stream::new().unwrap();
        let lt = Lt::new(32).unwrap();
        let ffn = FfnWorkspace::new(rows, hidden, inter_cap).unwrap();
        let moe = MoeWorkspace::new(cfg, rows).unwrap();
        let head = HeadWorkspace::new(head_rows, hidden, vocab, false).unwrap();
        let max_k = hidden.max(cfg.expert_hidden);
        let quant_q = DeviceBuf::new(rows * max_k).unwrap();
        let quant_s = DeviceBuf::new(rows * (max_k / 32)).unwrap();
        Self {
            stream,
            lt,
            hidden,
            ffn,
            moe,
            expert_table: DeviceBuf::new(cfg.experts * 4 * size_of::<u64>()).unwrap(),
            head,
            input: DeviceBuf::new(rows * hidden * 2).unwrap(),
            output: DeviceBuf::new(rows * hidden * 2).unwrap(),
            latent_input: DeviceBuf::new(rows * cfg.expert_latent * 2).unwrap(),
            ids: DeviceBuf::new(rows * cfg.expert_topk * 4).unwrap(),
            wts: DeviceBuf::new(rows * cfg.expert_topk * 4).unwrap(),
            logits: DeviceBuf::new(head_rows * vocab * 4).unwrap(),
            quant_q,
            quant_s,
            fp8_checked: 0,
            fp8_blocks: 0,
        }
    }

    fn upload(&self, buf: &DeviceBuf, v: &[f32]) {
        buf.copy_from_host(&to_bf16(v)).unwrap();
    }

    fn download_f32(&self, buf: &DeviceBuf, n: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; n];
        buf.copy_to_host(&mut v).unwrap();
        v
    }

    fn upload_i32(&self, buf: &DeviceBuf, v: &[i32]) {
        buf.copy_from_host(v).unwrap();
    }

    fn download_i32(&self, buf: &DeviceBuf, n: usize) -> Vec<i32> {
        let mut v = vec![0i32; n];
        buf.copy_to_host(&mut v).unwrap();
        v
    }

    fn check_fp8_codes(&mut self, x: &[f32], rows: usize, k: usize, tag: &str) {
        self.upload(&self.input, x);
        nemochonk::mxfp8_quant(
            &self.stream,
            self.input.as_ptr(),
            self.quant_q.as_ptr(),
            self.quant_s.as_ptr(),
            rows,
            k,
        )
        .unwrap();
        self.stream.sync().unwrap();
        let mut q = vec![0u8; rows * k];
        let mut s = vec![0u8; rows * (k / 32)];
        self.quant_q.copy_to_host(&mut q[..rows * k]).unwrap();
        self.quant_s.copy_to_host(&mut s[..rows * (k / 32)]).unwrap();
        let (rq, rs) = host_mxfp8_codes(x, rows, k);
        assert_eq!(q.len(), rq.len(), "{tag}: q length");
        let mismatches = q.iter().zip(&rq).filter(|(a, b)| a != b).count()
            + s.iter().zip(&rs).filter(|(a, b)| a != b).count();
        self.fp8_checked += q.len() + s.len();
        self.fp8_blocks += rows * (k / 32);
        if mismatches != 0 {
            let first = q.iter().zip(&rq).position(|(a, b)| a != b);
            let first_s = s.iter().zip(&rs).position(|(a, b)| a != b);
            println!(
                "FP8 codes differ in {tag}: {mismatches} bytes (first q {first:?} scale {first_s:?})"
            );
        }
        assert_eq!(mismatches, 0, "{tag}: FP8 codes must be byte-equal");
    }

}

// Host transcription of tiny.py mxfp8_quantize_wide, used only to prove the
// kernel's codes are byte-equal to the reference rule.
fn host_mxfp8_codes(x: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
    let mut q = vec![0u8; rows * k];
    let mut scales = vec![0u8; rows * (k / 32)];
    for r in 0..rows {
        for b in 0..k / 32 {
            let src = &x[(r * k + b * 32)..(r * k + b * 32 + 32)];
            let mut amax = 0f32;
            for &v in src {
                amax = amax.max(v.abs());
            }
            let raw = amax * (1.0f32 / 448.0);
            let bits = raw.to_bits();
            let exponent = (bits >> 23) & 0xff;
            let mantissa = bits & 0x7fffff;
            let round_up = mantissa != 0 && (exponent != 0 || mantissa > 0x400000);
            let e = (exponent + u32::from(round_up)).min(254) as u8;
            let inv = if e == 0 {
                0f32
            } else {
                f32::from_bits((254u32 - e as u32) << 23)
            };
            scales[r * (k / 32) + b] = e;
            for i in 0..32 {
                let v = (src[i] * inv).clamp(-448.0, 448.0);
                q[r * k + b * 32 + i] = f32_to_e4m3(v);
            }
        }
    }
    (q, scales)
}

fn f32_to_e4m3(v: f32) -> u8 {
    let sign = if v.is_sign_negative() { 0x80 } else { 0 };
    let x = v.abs();
    let mag = if x < 0.015625 {
        (x * 512.0).round_ties_even() as u8
    } else if x >= 448.0 {
        0x7e
    } else {
        let bits = x.to_bits();
        (((bits + 0x7ffff + ((bits >> 20) & 1)) >> 20) - (120 << 3)) as u8
    };
    sign | mag
}

fn compare_bits(name: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{name}: length");
    assert!(same_bits(got, want), "{name}: values differ in bits");
}

fn hash_f32(h: &mut DefaultHasher, v: &[f32]) {
    for x in v {
        h.write_u32(x.to_bits());
    }
}

fn hash_i32(h: &mut DefaultHasher, v: &[i32]) {
    for x in v {
        h.write_i32(*x);
    }
}

pub(in crate::checkkit::driver) fn run_tiny(cfg: &C, store: &ModelStore, dir: &Path) -> bool {
    let forward = Golden::open(&dir.join("forward.safetensors")).unwrap();
    let decode = Golden::open(&dir.join("decode.safetensors")).unwrap();
    let rows = forward.shape("input_ids").unwrap()[0];
    let mut fx = TinyFixture::new(cfg, rows, rows);
    let mut errs = Errors::new(&[
        ("ffn_out", BF16_OUT_BOUND),
        ("shared_out", BF16_OUT_BOUND),
        ("router_logits", F32_DOT_BOUND),
        ("router_keys", ROUTER_SCORE_BOUND),
        ("topk_weights", ROUTER_SCORE_BOUND),
        ("routed_input", BF16_OUT_BOUND),
        ("routed_weighted", BF16_OUT_BOUND),
        ("routed_output", BF16_OUT_BOUND),
        ("logits", F32_DOT_BOUND),
    ]);
    let mut digest = DefaultHasher::new();
    let mut ids_all_equal = true;

    // Prefill + 16 decode steps of every FFN-bearing block.
    let steps = 1 + decode
        .names()
        .iter()
        .filter(|n| n.ends_with(".input_token"))
        .count();
    assert_eq!(steps, 17);
    for (block, spec) in cfg.blocks.iter().enumerate() {
        if spec.ffn.is_none() {
            continue;
        }
        for step in 0..steps {
            let (golden, prefix, decode_step) = if step == 0 {
                (&forward, format!("block.{block}"), false)
            } else {
                (&decode, format!("step.{}.block.{block}", step - 1), true)
            };
            let count = if decode_step { 1 } else { rows };
            let f = |name: &str| golden.f32s(&format!("{prefix}.{name}")).unwrap();
            match spec.ffn.unwrap() {
                NemoFfn::Dense(layer) => {
                    let weights =
                        FfnWeights::resolve(store, &format!("layers.{layer}.ffn.ffn")).unwrap();
                    let x = f("ffn_input");
                    fx.check_fp8_codes(&x, count, fx.hidden, &format!("dense {block}.{step}"));
                    fx.upload(&fx.input, &x);
                    if decode_step {
                        fx.ffn
                            .decode(
                                &fx.stream, store,
                                &weights,
                                fx.input.as_ptr(),
                                fx.output.as_ptr(),
                                count,
                            )
                            .unwrap();
                    } else {
                        fx.ffn
                            .prefill(
                                &fx.stream, store,
                                &weights,
                                fx.input.as_ptr(),
                                fx.output.as_ptr(),
                                count,
                            )
                            .unwrap();
                    }
                    fx.stream.sync().unwrap();
                    let got = download(&fx.output, count * fx.hidden);
                    let want = f("mlp_output");
                    errs.check("ffn_out", &got, &want);
                    if decode_step {
                        hash_f32(&mut digest, &got);
                    }
                }
                NemoFfn::Moe => {
                    let layer = spec.sublayer;
                    let moe = MoeWeights::resolve(store, &format!("layers.{layer}"), cfg).unwrap();
                    // Shared expert.
                    let shared = FfnWeights::resolve(
                        store,
                        &format!("layers.{layer}.shared_experts"),
                    )
                    .unwrap();
                    let ff_in = f("ffn_input");
                    fx.check_fp8_codes(
                        &ff_in,
                        count,
                        fx.hidden,
                        &format!("shared {block}.{step}"),
                    );
                    fx.upload(&fx.input, &ff_in);
                    if decode_step {
                        fx.ffn
                            .decode(
                                &fx.stream, store,
                                &shared,
                                fx.input.as_ptr(),
                                fx.output.as_ptr(),
                                count,
                            )
                            .unwrap();
                    } else {
                        fx.ffn
                            .prefill(
                                &fx.stream, store,
                                &shared,
                                fx.input.as_ptr(),
                                fx.output.as_ptr(),
                                count,
                            )
                            .unwrap();
                    }
                    fx.stream.sync().unwrap();
                    let got_shared = download(&fx.output, count * fx.hidden);
                    errs.check("shared_out", &got_shared, &f("shared_output"));
                    if decode_step {
                        hash_f32(&mut digest, &got_shared);
                    }

                    // Router + latent down projection from the shortcut read.
                    let shortcut = f("entry.shortcut_normed");
                    fx.upload(&fx.input, &shortcut);
                    if decode_step {
                        fx.moe.router_latent_decode(
                            &fx.stream, store,
                            &moe, None,
                            fx.input.as_ptr(),
                            fx.moe.router_logits.as_ptr() as *mut f32,
                            fx.moe.latent_in.as_ptr(),
                            count,
                        )
                        .unwrap();
                    } else {
                        fx.moe.router_latent_prefill(
                            &fx.stream,
                            &fx.lt,
                            store,
                            &moe,
                            fx.input.as_ptr(),
                            fx.moe.router_logits.as_ptr() as *mut f32,
                            fx.moe.latent_in.as_ptr(),
                            count,
                        )
                        .unwrap();
                    }
                    fx.stream.sync().unwrap();
                    let logits = fx.download_f32(
                        &fx.moe.router_logits,
                        count * cfg.experts,
                    );
                    let want_logits = f("router_logits");
                    errs.check("router_logits", &logits, &want_logits);
                    let bias = store
                        .host_bytes(store.require(&format!("layers.{layer}.router_biases")).unwrap().id)
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b))
                        .collect::<Vec<_>>();
                    let mut keys = vec![0f32; logits.len()];
                    for (i, &l) in logits.iter().enumerate() {
                        keys[i] = 1.0f32 / (1.0f32 + (-l).exp()) + bias[i % cfg.experts];
                    }
                    errs.check("router_keys", &keys, &f("router_keys"));
                    let latent = download(&fx.moe.latent_in, count * cfg.expert_latent);
                    errs.check("routed_input", &latent, &f("routed_input"));

                    // Route our logits.
                    fx.moe.route(
                        &fx.stream, store,
                        &moe,
                        fx.moe.router_logits.as_ptr() as *const f32,
                        fx.moe.topk_ids.as_ptr() as *mut i32,
                        fx.moe.topk_weights.as_ptr() as *mut f32,
                        count,
                    )
                    .unwrap();
                    fx.stream.sync().unwrap();
                    let ids = fx.download_i32(&fx.moe.topk_ids, count * cfg.expert_topk);
                    let want_ids = golden
                        .i32s(&format!("{prefix}.topk_ids"))
                        .unwrap();
                    if ids != want_ids {
                        ids_all_equal = false;
                        println!(
                            "router ids differ at block {block} step {step}: got {:?} want {:?}",
                            &ids[..cfg.expert_topk.min(ids.len())],
                            &want_ids[..cfg.expert_topk.min(want_ids.len())]
                        );
                    }
                    let wts = fx.download_f32(&fx.moe.topk_weights, count * cfg.expert_topk);
                    errs.check("topk_weights", &wts, &f("topk_weights"));

                    // Experts, teacher-forced with the golden latent input and routes.
                    let golden_latent = f("routed_input");
                    MoeWorkspace::fill_table(store, &moe, &fx.expert_table).unwrap();
                    fx.upload(&fx.latent_input, &golden_latent);
                    fx.upload_i32(&fx.ids, &want_ids);
                    let want_w = f("topk_weights");
                    fx.wts.copy_from_host(&want_w).unwrap();
                    if decode_step {
                        fx.moe.experts_decode(
                            &fx.stream, store,
                            &moe,
                            &fx.expert_table,
                            fx.latent_input.as_ptr(),
                            fx.ids.as_ptr() as *const i32,
                            fx.wts.as_ptr() as *const f32,
                            fx.moe.latent_sum.as_ptr() as *mut f32,
                            fx.moe.normed.as_ptr(),
                            count,
                        )
                        .unwrap();
                    } else {
                        fx.moe.experts_prefill(
                            &fx.stream, store,
                            &moe,
                            &fx.expert_table,
                            fx.latent_input.as_ptr(),
                            fx.ids.as_ptr() as *const i32,
                            fx.wts.as_ptr() as *const f32,
                            fx.moe.latent_sum.as_ptr() as *mut f32,
                            fx.moe.normed.as_ptr(),
                            count,
                        )
                        .unwrap();
                    }
                    fx.stream.sync().unwrap();
                    let latent_sum = fx.download_f32(
                        &fx.moe.latent_sum,
                        count * cfg.expert_latent,
                    );
                    errs.check("routed_weighted", &latent_sum, &f("routed_weighted"));
                    if decode_step {
                        hash_f32(&mut digest, &logits);
                        hash_i32(&mut digest, &ids);
                        hash_f32(&mut digest, &wts);
                        hash_f32(&mut digest, &latent);
                        hash_f32(&mut digest, &latent_sum);
                    }
                    // Norm is already in moe.normed; run the up projection.
                    if decode_step {
                        fx.moe.up_decode(
                            &fx.stream, store,
                            &moe, None,
                            fx.moe.normed.as_ptr(),
                            fx.output.as_ptr(),
                            count,
                        )
                        .unwrap();
                    } else {
                        fx.moe.up_prefill(
                            &fx.stream,
                            &fx.lt,
                            store,
                            &moe,
                            fx.moe.normed.as_ptr(),
                            fx.output.as_ptr(),
                            count,
                        )
                        .unwrap();
                    }
                    fx.stream.sync().unwrap();
                    let routed = download(&fx.output, count * fx.hidden);
                    errs.check("routed_output", &routed, &f("routed_output"));
                    if decode_step {
                        hash_f32(&mut digest, &routed);
                    }
                }
            }
        }
    }

    // Head: all prefill rows, then each decode step's one row.
    let head = HeadWeights::resolve(store).unwrap();
    let want = forward.f32s("logits").unwrap();
    let want_shape = forward.shape("logits").unwrap();
    assert_eq!(want_shape, vec![rows, cfg.vocab]);
    let fin = forward.f32s("final_hidden").unwrap();
    fx.upload(&fx.input, &fin);
    let order: Vec<usize> = (0..rows).collect();
    assert!(order.iter().all(|&r| r < rows));
    fx.head.stage_rows(&order).unwrap();
    fx.head
        .project(
            &fx.stream,
            &fx.lt,
            store,
            &head, None,
            fx.input.as_ptr(),
            order.len(),
            fx.logits.as_ptr() as *mut f32,
            false,
        )
        .unwrap();
    fx.stream.sync().unwrap();
    let got = fx.download_f32(&fx.logits, rows * cfg.vocab);
    errs.check("logits", &got, &want);
    for step in 0..16 {
        let prefix = format!("step.{step}");
        let f = |name: &str| decode.f32s(&format!("{prefix}.{name}")).unwrap();
        let fin = f("final_hidden");
        fx.upload(&fx.input, &fin);
        let order = [0usize];
        assert!(order.iter().all(|&r| r < 1));
        fx.head.stage_rows(&order).unwrap();
        fx.head
            .project(
                &fx.stream,
                &fx.lt,
                store,
                &head, None,
                fx.input.as_ptr(),
                order.len(),
                fx.logits.as_ptr() as *mut f32,
                false,
            )
            .unwrap();
        fx.stream.sync().unwrap();
        let got = fx.download_f32(&fx.logits, cfg.vocab);
        let want = f("logits");
        errs.check("logits", &got, &want);
        hash_f32(&mut digest, &got);
    }

    // Decode row invariance: each row alone equals the same row in a batch of 4.
    let inv = decode_row_invariance(cfg, store, &forward, &mut fx);
    let raw_w1 = raw_w1_row_invariance(cfg, store, &forward, &mut fx);
    let b0 = cfg
        .blocks
        .iter()
        .find(|b| matches!(b.ffn, Some(NemoFfn::Dense(_))))
        .unwrap();
    let layer0 = match b0.ffn.unwrap() {
        NemoFfn::Dense(l) => l,
        _ => unreachable!(),
    };
    let dense = FfnWeights::resolve(store, &format!("layers.{layer0}.ffn.ffn")).unwrap();
    let dense_block = find_block(cfg, b0);
    let dense_x = forward
        .f32s(&format!("block.{dense_block}.ffn_input"))
        .unwrap();
    let dense_want = forward
        .f32s(&format!("block.{dense_block}.mlp_output"))
        .unwrap();
    let mut batch_out = Vec::new();
    let mut solo_ok = true;
    for r in 0..4 {
        let slice = &dense_x[r * fx.hidden..(r + 1) * fx.hidden];
        let want = &dense_want[r * fx.hidden..(r + 1) * fx.hidden];
        fx.upload(&fx.input, slice);
        fx.ffn
            .decode(
                &fx.stream,
                store,
                &dense,
                fx.input.as_ptr(),
                fx.output.as_ptr(),
                1,
            )
            .unwrap();
        fx.stream.sync().unwrap();
        let solo1 = download(&fx.output, fx.hidden);
        fx.ffn
            .decode(
                &fx.stream,
                store,
                &dense,
                fx.input.as_ptr(),
                fx.output.as_ptr(),
                1,
            )
            .unwrap();
        fx.stream.sync().unwrap();
        let solo2 = download(&fx.output, fx.hidden);
        compare_bits("dense solo repeat", &solo1, &solo2);
        let e1 = relative_l2(&solo1, want);
        let e2 = relative_l2(&solo2, want);
        let good = solo1.iter().all(|v| v.is_finite())
            && solo2.iter().all(|v| v.is_finite())
            && e1.is_finite()
            && e2.is_finite()
            && e1 <= BF16_OUT_BOUND
            && e2 <= BF16_OUT_BOUND;
        if !good {
            solo_ok = false;
            println!(
                "NemoChonk tiny dense solo row {r}: rel L2 {e1:.3e} / {e2:.3e} > {BF16_OUT_BOUND:.1e}"
            );
        }
        batch_out.push(solo1);
    }
    fx.upload(&fx.input, &dense_x[..4 * fx.hidden]);
    fx.ffn
        .decode(
            &fx.stream,
            store,
            &dense,
            fx.input.as_ptr(),
            fx.output.as_ptr(),
            4,
        )
        .unwrap();
    fx.stream.sync().unwrap();
    let batch = download(&fx.output, 4 * fx.hidden);
    for r in 0..4 {
        compare_bits(
            "dense row invariance",
            &batch_out[r],
            &batch[r * fx.hidden..(r + 1) * fx.hidden],
        );
        let want = &dense_want[r * fx.hidden..(r + 1) * fx.hidden];
        let e = relative_l2(&batch[r * fx.hidden..(r + 1) * fx.hidden], want);
        if !e.is_finite() || e > BF16_OUT_BOUND {
            solo_ok = false;
            println!(
                "NemoChonk tiny dense batch row {r}: rel L2 {e:.3e} > {BF16_OUT_BOUND:.1e}"
            );
        }
    }
    let exact = inv
        && solo_ok
        && batch
            .chunks_exact(fx.hidden)
            .zip(&batch_out)
            .all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));

    // Negative control: zeroing the dense input must break the output bound.
    let zero = vec![0f32; fx.hidden];
    fx.upload(&fx.input, &zero);
    fx.ffn
        .decode(
            &fx.stream,
            store,
            &dense,
            fx.input.as_ptr(),
            fx.output.as_ptr(),
            1,
        )
        .unwrap();
    fx.stream.sync().unwrap();
    let negative = relative_l2(
        &download(&fx.output, fx.hidden),
        &dense_want[..fx.hidden],
    );
    let negative_ok = negative.is_finite() && negative > BF16_OUT_BOUND;
    let negs = ffn_negative_controls(cfg, store, &forward, &mut fx);

    errs.report("tiny");
    let ok = errs.ok
        && ids_all_equal
        && exact
        && raw_w1
        && negative_ok
        && negs
        && fx.fp8_checked > 0
        && fx.fp8_blocks > 0;
    println!(
        "NemoChonk tiny FP8 input codes byte-equal: {} bytes in {} blocks",
        fx.fp8_checked, fx.fp8_blocks
    );
    println!(
        "NemoChonk tiny router ids equal: {ids_all_equal}; decode row invariance (dense + MoE + head): {inv}; batch4 dense bit-exact: {}",
        batch
            .chunks_exact(fx.hidden)
            .zip(&batch_out)
            .all(|(a, b)| a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()))
    );
    println!(
        "NemoChonk tiny negative control (zero dense input) rel L2 {negative:.3e} > {:.1e}: {}",
        BF16_OUT_BOUND,
        if negative_ok { "rejected as expected" } else { "DID NOT FAIL" }
    );
    println!("NemoChonk tiny decode digest {:016x}", digest.finish());
    println!(
        "NemoChonk FFN/router/experts/head tiny: {}",
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn ffn_negative_controls(
    cfg: &C,
    store: &ModelStore,
    forward: &Golden,
    fx: &mut TinyFixture,
) -> bool {
    let block = cfg
        .blocks
        .iter()
        .enumerate()
        .find(|(_, b)| b.ffn == Some(NemoFfn::Moe))
        .map(|(i, _)| i)
        .unwrap();
    let prefix = format!("block.{block}");
    let f = |name: &str| forward.f32s(&format!("{prefix}.{name}")).unwrap();
    let spec = &cfg.blocks[block];
    let layer = spec.sublayer;
    let moe = MoeWeights::resolve(store, &format!("layers.{layer}"), cfg).unwrap();
    let hidden = fx.hidden;
    let latent = cfg.expert_latent;
    let topk = cfg.expert_topk;
    let rows = forward
        .shape(&format!("{prefix}.entry.shortcut_normed"))
        .unwrap()[0];
    assert!(rows >= 2, "negative controls need two rows");

    // Router: a different row's shortcut as row 0 must miss both bounds.
    let shortcut = f("entry.shortcut_normed");
    fx.upload(&fx.input, &shortcut[hidden..2 * hidden]);
    fx.moe
        .router_latent_decode(
            &fx.stream, store,
            &moe, None,
            fx.input.as_ptr(),
            fx.moe.router_logits.as_ptr() as *mut f32,
            fx.moe.latent_in.as_ptr(),
            1,
        )
        .unwrap();
    fx.stream.sync().unwrap();
    let bad_logits = fx.download_f32(&fx.moe.router_logits, cfg.experts);
    let want_logits = f("router_logits");
    let logit_err = relative_l2(&bad_logits, &want_logits[..cfg.experts]);
    let bias = store
        .host_bytes(store.require(&format!("layers.{layer}.router_biases")).unwrap().id)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect::<Vec<_>>();
    let bad_keys: Vec<f32> = bad_logits
        .iter()
        .enumerate()
        .map(|(i, &l)| 1.0f32 / (1.0f32 + (-l).exp()) + bias[i])
        .collect();
    let want_keys = f("router_keys");
    let key_err = relative_l2(&bad_keys, &want_keys[..cfg.experts]);
    let router_ok = logit_err.is_finite()
        && key_err.is_finite()
        && logit_err > F32_DOT_BOUND
        && key_err > ROUTER_SCORE_BOUND;
    println!(
        "NemoChonk tiny negative control router (row 1 as row 0): logits rel L2 {logit_err:.3e} > {F32_DOT_BOUND:.1e}, keys {key_err:.3e} > {ROUTER_SCORE_BOUND:.1e}: {}",
        if router_ok { "DETECTED" } else { "MISSED" }
    );

    // Experts: a different row's latent input with the golden route must miss
    // the routed-weighted bound.
    let routed_in = f("routed_input");
    fx.upload(&fx.latent_input, &routed_in[latent..2 * latent]);
    let want_ids = forward.i32s(&format!("{prefix}.topk_ids")).unwrap();
    fx.upload_i32(&fx.ids, &want_ids[..topk]);
    let want_w = f("topk_weights");
    fx.wts.copy_from_host(&want_w[..topk]).unwrap();
    MoeWorkspace::fill_table(store, &moe, &fx.expert_table).unwrap();
    fx.moe
        .experts_decode(
            &fx.stream, store,
            &moe,
            &fx.expert_table,
            fx.latent_input.as_ptr(),
            fx.ids.as_ptr() as *const i32,
            fx.wts.as_ptr() as *const f32,
            fx.moe.latent_sum.as_ptr() as *mut f32,
            fx.moe.normed.as_ptr(),
            1,
        )
        .unwrap();
    fx.stream.sync().unwrap();
    let bad_sum = fx.download_f32(&fx.moe.latent_sum, latent);
    let want_sum = f("routed_weighted");
    let exp_err = relative_l2(&bad_sum, &want_sum[..latent]);
    let experts_ok = bad_sum.iter().all(|v| v.is_finite())
        && exp_err.is_finite()
        && exp_err > BF16_OUT_BOUND;
    println!(
        "NemoChonk tiny negative control experts (row 1 latent input): rel L2 {exp_err:.3e} > {BF16_OUT_BOUND:.1e}: {}",
        if experts_ok { "DETECTED" } else { "MISSED" }
    );

    // Head: a different row's hidden state as row 0 must miss the logits bound.
    let head = HeadWeights::resolve(store).unwrap();
    let fin = forward.f32s("final_hidden").unwrap();
    fx.upload(&fx.input, &fin[hidden..2 * hidden]);
    let order = [0usize];
    assert!(order.iter().all(|&r| r < 1));
    fx.head.stage_rows(&order).unwrap();
    fx.head
        .project(
            &fx.stream,
            &fx.lt,
            store,
            &head, None,
            fx.input.as_ptr(),
            order.len(),
            fx.logits.as_ptr() as *mut f32,
            false,
        )
        .unwrap();
    fx.stream.sync().unwrap();
    let bad_head = fx.download_f32(&fx.logits, cfg.vocab);
    let want_head = forward.f32s("logits").unwrap();
    let head_err = relative_l2(&bad_head, &want_head[..cfg.vocab]);
    let head_ok = bad_head.iter().all(|v| v.is_finite())
        && head_err.is_finite()
        && head_err > F32_DOT_BOUND;
    println!(
        "NemoChonk tiny negative control head (row 1 hidden state): rel L2 {head_err:.3e} > {F32_DOT_BOUND:.1e}: {}",
        if head_ok { "DETECTED" } else { "MISSED" }
    );
    router_ok && experts_ok && head_ok
}

fn find_block(cfg: &C, spec: &tenyak_model::nemochonk::NemoBlock) -> usize {
    cfg.blocks
        .iter()
        .position(|b| b.sublayer == spec.sublayer)
        .unwrap()
}

fn decode_row_invariance(
    cfg: &C,
    store: &ModelStore,
    forward: &Golden,
    fx: &mut TinyFixture,
) -> bool {
    let block = cfg
        .blocks
        .iter()
        .enumerate()
        .find(|(_, b)| b.ffn == Some(NemoFfn::Moe))
        .map(|(i, _)| i)
        .unwrap();
    let spec = &cfg.blocks[block];
    let layer = spec.sublayer;
    let moe = MoeWeights::resolve(store, &format!("layers.{layer}"), cfg).unwrap();
    let shortcut = forward
        .f32s(&format!("block.{block}.entry.shortcut_normed"))
        .unwrap();
    let hidden = fx.hidden;
    let latent = cfg.expert_latent;
    let experiments = cfg.experts;
    let topk = cfg.expert_topk;
    let mut ok = true;
    let mut solo_vals: Vec<(Vec<f32>, Vec<i32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> =
        Vec::new();
    let mut downs = Vec::new();
    MoeWorkspace::fill_table(store, &moe, &fx.expert_table).unwrap();
    for r in 0..4 {
        // Copy the target shortcut row into the reusable input buffer.
        fx.upload(&fx.input, &shortcut[r * hidden..(r + 1) * hidden]);
        fx.moe.routed_decode(&fx.stream, store, &moe, None, None, &fx.expert_table, fx.input.as_ptr(), 1).unwrap();
        fx.stream.sync().unwrap();
        let router = fx.download_f32(&fx.moe.router_logits, experiments);
        let ids = fx.download_i32(&fx.moe.topk_ids, topk);
        let wts = fx.download_f32(&fx.moe.topk_weights, topk);
        let latent_in = download(&fx.moe.latent_in, latent);
        let sum = fx.download_f32(&fx.moe.latent_sum, latent);
        let normed = download(&fx.moe.normed, latent);
        let routed = download(&fx.moe.routed_out, hidden);
        solo_vals.push((router, ids, wts, latent_in, sum, normed));
        downs.push(routed);
    }
    fx.upload(&fx.input, &shortcut[..4 * hidden]);
    fx.moe.routed_decode(&fx.stream, store, &moe, None, None, &fx.expert_table, fx.input.as_ptr(), 4).unwrap();
    fx.stream.sync().unwrap();
    let router = fx.download_f32(&fx.moe.router_logits, 4 * experiments);
    let ids = fx.download_i32(&fx.moe.topk_ids, 4 * topk);
    let wts = fx.download_f32(&fx.moe.topk_weights, 4 * topk);
    let latent_in = download(&fx.moe.latent_in, 4 * latent);
    let sum = fx.download_f32(&fx.moe.latent_sum, 4 * latent);
    let normed = download(&fx.moe.normed, 4 * latent);
    let routed = download(&fx.moe.routed_out, 4 * hidden);
    for r in 0..4 {
        let (s_router, s_ids, s_wts, s_latent_in, s_sum, s_normed) = &solo_vals[r];
        compare_bits("router logits row", &router[r * experiments..(r + 1) * experiments], s_router);
        if ids[r * topk..(r + 1) * topk] != s_ids[..] {
            ok = false;
        }
        compare_bits("router weights row", &wts[r * topk..(r + 1) * topk], s_wts);
        compare_bits("latent in row", &latent_in[r * latent..(r + 1) * latent], s_latent_in);
        compare_bits("latent sum row", &sum[r * latent..(r + 1) * latent], s_sum);
        compare_bits("normed row", &normed[r * latent..(r + 1) * latent], s_normed);
        compare_bits("routed out row", &routed[r * hidden..(r + 1) * hidden], &downs[r]);
    }
    // Head row selection: one asked row alone equals the same row in a batch of 4.
    let head = HeadWeights::resolve(store).unwrap();
    let fin = forward.f32s("final_hidden").unwrap();
    fx.upload(&fx.input, &fin[..4 * hidden]);
    let one = [2usize];
    assert!(one.iter().all(|&r| r < 4));
    fx.head.stage_rows(&one).unwrap();
    fx.head
        .project(
            &fx.stream,
            &fx.lt,
            store,
            &head, None,
            fx.input.as_ptr(),
            one.len(),
            fx.logits.as_ptr() as *mut f32,
            false,
        )
        .unwrap();
    fx.stream.sync().unwrap();
    let solo_head = fx.download_f32(&fx.logits, cfg.vocab);
    let four = [0usize, 1, 2, 3];
    assert!(four.iter().all(|&r| r < 4));
    fx.head.stage_rows(&four).unwrap();
    fx.head
        .project(
            &fx.stream,
            &fx.lt,
            store,
            &head, None,
            fx.input.as_ptr(),
            four.len(),
            fx.logits.as_ptr() as *mut f32,
            false,
        )
        .unwrap();
    fx.stream.sync().unwrap();
    let batch_head = fx.download_f32(&fx.logits, 4 * cfg.vocab);
    compare_bits(
        "head row selection",
        &batch_head[2 * cfg.vocab..3 * cfg.vocab],
        &solo_head,
    );
    ok
}

/// Raw fp32 w1 sums for 1, 2, 3 and 16 rows sharing one expert must be
/// bit-identical row by row: the grouped decode kernel may not change its
/// arithmetic with the number of rows in the expert's group.
fn raw_w1_row_invariance(
    cfg: &C,
    store: &ModelStore,
    forward: &Golden,
    fx: &mut TinyFixture,
) -> bool {
    let block = cfg
        .blocks
        .iter()
        .enumerate()
        .find(|(_, b)| b.ffn == Some(NemoFfn::Moe))
        .map(|(i, _)| i)
        .unwrap();
    let spec = &cfg.blocks[block];
    let layer = spec.sublayer;
    let moe = MoeWeights::resolve(store, &format!("layers.{layer}"), cfg).unwrap();
    let latent = cfg.expert_latent;
    let inter = cfg.expert_hidden;
    let rows_max = 16usize;
    let routed = forward
        .f32s(&format!("block.{block}.routed_input"))
        .unwrap();
    fx.upload(&fx.latent_input, &routed[..rows_max * latent]);
    nemochonk::mxfp8_quant(
        &fx.stream,
        fx.latent_input.as_ptr(),
        fx.moe.xq.as_ptr(),
        fx.moe.xs.as_ptr(),
        rows_max,
        latent,
    )
    .unwrap();
    MoeWorkspace::fill_table(store, &moe, &fx.expert_table).unwrap();
    let raw = DeviceBuf::new(rows_max * inter * 4).unwrap();
    let streams = [1usize, 2, 3, 16];
    let mut results: Vec<(usize, Vec<f32>)> = Vec::new();
    for &cnt in &streams {
        let idx: Vec<i32> = (0..cnt as i32).collect();
        fx.moe.dst2src.copy_from_host(&idx[..cnt]).unwrap();
        fx.moe.pair_token.copy_from_host(&idx[..cnt]).unwrap();
        fx.moe
            .expert_list
            .copy_from_host(&[0i32, 0, cnt as i32])
            .unwrap();
        fx.moe.used_count.copy_from_host(&[1i32]).unwrap();
        raw.zero().unwrap();
        nemochonk::experts_decode_w1(
            &fx.stream,
            fx.moe.xq.as_ptr(),
            fx.moe.xs.as_ptr(),
            fx.expert_table.as_ptr(),
            fx.moe.dst2src.as_ptr() as *const i32,
            fx.moe.pair_token.as_ptr() as *const i32,
            fx.moe.expert_list.as_ptr() as *const i32,
            fx.moe.used_count.as_ptr() as *const i32,
            fx.moe.mid_q.as_ptr(),
            fx.moe.mid_s.as_ptr(),
            std::ptr::null_mut(),
            raw.as_ptr() as *mut f32,
            inter,
            latent,
            1,
        )
        .unwrap();
        fx.stream.sync().unwrap();
        let mut vals = vec![0f32; cnt * inter];
        raw.copy_to_host(&mut vals[..cnt * inter]).unwrap();
        results.push((cnt, vals));
    }
    let (_, base) = results.last().unwrap();
    let finite = results
        .iter()
        .all(|(_, v)| v.iter().all(|x| x.is_finite()));
    let nonzero = base.iter().any(|x| x.abs() > 0.0);
    let mut diffs = 0usize;
    for (cnt, vals) in &results {
        for r in 0..*cnt {
            let want = &base[r * inter..(r + 1) * inter];
            let got = &vals[r * inter..(r + 1) * inter];
            diffs += got
                .iter()
                .zip(want)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
        }
    }
    let ok = finite && nonzero && diffs == 0;
    println!(
        "NemoChonk tiny expert decode raw w1 sums row-invariant for 1/2/3/16 rows: {ok} (finite {finite}, nonzero {nonzero}, differing bits {diffs})"
    );
    ok
}

fn read_bf16_bits(golden: &Golden, name: &str) -> Vec<u16> {
    let raw = golden.raw(name).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(raw.len() % 2, 0, "{name}: BF16 byte length");
    raw.as_chunks::<2>()
        .0
        .iter()
        .map(|b| u16::from_le_bytes(*b))
        .collect()
}

fn bits_to_f32(bits: &[u16]) -> Vec<f32> {
    bits.iter().map(|&b| bf16_to_f32(b)).collect()
}

#[allow(clippy::too_many_arguments)]
fn prepare_real_inputs(
    stream: &Stream,
    store: &ModelStore,
    cfg: &C,
    golden: &Golden,
    call: usize,
    block: usize,
    rows: usize,
    token_ids: &[i64],
    embed_raw: &[u8],
    streams: &DeviceBuf,
    update: &DeviceBuf,
    shortcut: &DeviceBuf,
    ffn_in: &DeviceBuf,
) -> Result<(), String> {
    let spec = &cfg.blocks[block];
    let sublayer = spec.sublayer;
    let hidden = cfg.hidden;
    let prev_bits = if block == 0 {
        assert_eq!(token_ids.len(), rows);
        let mut out = Vec::with_capacity(rows * 3 * hidden);
        for &id in token_ids {
            let off = (id as usize)
                .checked_mul(hidden * 2)
                .ok_or("token id out of range")?;
            let row = embed_raw
                .get(off..off + hidden * 2)
                .ok_or("token id out of range")?;
            let bits: Vec<u16> = row
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| u16::from_le_bytes(*b))
                .collect();
            for _ in 0..3 {
                out.extend_from_slice(&bits);
            }
        }
        out
    } else {
        read_bf16_bits(golden, &format!("call{call}.block{}.out.0", block - 1))
    };
    assert_eq!(prev_bits.len(), rows * 3 * hidden);
    streams.copy_from_host(&prev_bits).map_err(|e| e.to_string())?;
    let mixer_bits = read_bf16_bits(golden, &format!("call{call}.block{block}.mixer.out"));
    assert_eq!(mixer_bits.len(), rows * hidden);
    update.copy_from_host(&mixer_bits).map_err(|e| e.to_string())?;
    let ptr = |name: &str| -> Result<*const c_void, String> {
        let id = store.require(&format!("layers.{sublayer}.{name}"))?.id;
        Ok(store.device_ptr(id)? as *const c_void)
    };
    if matches!(spec.ffn, Some(NemoFfn::Moe)) {
        let read = ResidualRead {
            logit: ptr("shortcut_moe_reader.read_logit")?,
            weight: ptr("shortcut_moe_pre_norm.weight")?,
            output: shortcut.as_ptr(),
            mix_capture: std::ptr::null_mut(),
        };
        nemochonk::residual(stream, streams.as_ptr(), None, read, None, rows, hidden)
            .map_err(|e| format!("residual shortcut: CUDA error {e}"))?;
    }
    let ffn_layer = match spec.ffn {
        Some(NemoFfn::Dense(l)) => l,
        Some(NemoFfn::Moe) => sublayer,
        None => unreachable!(),
    };
    let write = ResidualWrite {
        logit: ptr("attention_connection.writer.write_logit")?,
        retention_logit: ptr("attention_connection.writer.discount.retention_logit")?,
        update: update.as_ptr() as *const c_void,
        extra: std::ptr::null(),
    };
    let ffn_logit = store.require(&format!(
        "layers.{ffn_layer}.ffn_connection.reader.read_logit"
    ))?;
    let ffn_weight = store.require(&format!("layers.{ffn_layer}.ffn_norm.weight"))?;
    let read = ResidualRead {
        logit: store.device_ptr(ffn_logit.id)? as *const c_void,
        weight: store.device_ptr(ffn_weight.id)? as *const c_void,
        output: ffn_in.as_ptr(),
        mix_capture: std::ptr::null_mut(),
    };
    nemochonk::residual(stream, streams.as_ptr(), Some(write), read, None, rows, hidden)
        .map_err(|e| format!("residual ffn read: CUDA error {e}"))
}

fn check_real_capture(cfg: &C, store: &ModelStore, capture: &Path) -> bool {
    let golden = Golden::open(&capture.join("text600.safetensors")).expect("real capture");
    let ref_golden = Golden::open(&capture.join("fp8_experts.safetensors")).ok();
    let sidecar: serde_json::Value = serde_json::from_slice(
        &std::fs::read(capture.join("text600.json")).expect("text600.json"),
    )
    .expect("text600.json json");
    let prompt_ids: Vec<i64> = sidecar["prompt_ids"]
        .as_array()
        .expect("prompt_ids")
        .iter()
        .map(|v| v.as_i64().expect("prompt id"))
        .collect();
    let out_ids: Vec<i64> = sidecar["out_ids"]
        .as_array()
        .expect("out_ids")
        .iter()
        .map(|v| v.as_i64().expect("out id"))
        .collect();
    assert_eq!(prompt_ids.len(), 600);
    assert!(out_ids.len() >= 7);
    let rows_max = golden.shape("call0.block0.mixer.out").unwrap()[0];
    let fx = TinyFixture::new(cfg, rows_max, 1);
    let streams = DeviceBuf::new(rows_max * 3 * cfg.hidden * 2).unwrap();
    let update = DeviceBuf::new(rows_max * cfg.hidden * 2).unwrap();
    let shortcut = DeviceBuf::new(rows_max * cfg.hidden * 2).unwrap();
    let ffn_in = DeviceBuf::new(rows_max * cfg.hidden * 2).unwrap();
    let embed_info = store.require("tok_embeddings.weight").unwrap();
    assert_eq!(embed_info.shape, vec![cfg.vocab, cfg.hidden]);
    let embed_owned = (embed_info.pieces.len() > 1).then(|| store.host_copy(embed_info.id));
    let embed_raw = embed_owned
        .as_deref()
        .unwrap_or_else(|| store.host_bytes(embed_info.id));
    assert_eq!(embed_raw.len(), cfg.vocab * cfg.hidden * 2);

    let mut errs = Errors::new(&[
        ("dense_out", BF16_OUT_BOUND),
        ("shared_out", BF16_OUT_BOUND),
        ("router_logits", F32_DOT_BOUND),
        ("latent_input", BF16_OUT_BOUND),
        ("experts_fork", EXPERT_FORK_BOUND),
        ("experts_up_fork", EXPERT_FORK_BOUND),
        ("expert_ref_latent", BF16_OUT_BOUND),
        ("expert_ref_normed", BF16_OUT_BOUND),
        ("expert_ref_up", BF16_OUT_BOUND),
        ("head_logits", F32_DOT_BOUND),
    ]);
    let mut ids_equal = true;
    let mut route_ref_weight_err = 0f64;
    let mut dense_blocks = 0usize;
    let mut moe_blocks = 0usize;
    let mut calls = 0usize;
    let mut fp8_bytes = 0usize;
    let mut fp8_mismatch = 0usize;
    let mut ref_blocks = 0usize;
    let head = HeadWeights::resolve(store).unwrap();
    for call in 0..8 {
        let rows = golden
            .shape(&format!("call{call}.block0.mixer.out"))
            .unwrap()[0];
        let token_ids: Vec<i64> = if call == 0 {
            prompt_ids.clone()
        } else {
            vec![out_ids[call - 1]]
        };
        calls += 1;
        for (block, spec) in cfg.blocks.iter().enumerate() {
            if spec.ffn.is_none() {
                continue;
            }
            prepare_real_inputs(
                &fx.stream,
                store,
                cfg,
                &golden,
                call,
                block,
                rows,
                &token_ids,
                embed_raw,
                &streams,
                &update,
                &shortcut,
                &ffn_in,
            )
            .unwrap();
            let is_decode = call > 0;
            match spec.ffn.unwrap() {
                NemoFfn::Dense(layer) => {
                    dense_blocks += 1;
                    let weights =
                        FfnWeights::resolve(store, &format!("layers.{layer}.ffn.ffn")).unwrap();
                    if is_decode {
                        fx.ffn
                            .decode(
                                &fx.stream, store,
                                &weights,
                                ffn_in.as_ptr(),
                                fx.output.as_ptr(),
                                rows,
                            )
                            .unwrap();
                    } else {
                        fx.ffn
                            .prefill(
                                &fx.stream, store,
                                &weights,
                                ffn_in.as_ptr(),
                                fx.output.as_ptr(),
                                rows,
                            )
                            .unwrap();
                    }
                    fx.stream.sync().unwrap();
                    let got = download(&fx.output, rows * cfg.hidden);
                    let want = bits_to_f32(&read_bf16_bits(
                        &golden,
                        &format!("call{call}.block{block}.ffn.out"),
                    ));
                    errs.check("dense_out", &got, &want);
                }
                NemoFfn::Moe => {
                    moe_blocks += 1;
                    let layer = spec.sublayer;
                    let moe = MoeWeights::resolve(store, &format!("layers.{layer}"), cfg).unwrap();
                    let shortcut_bits = read_bf16_bits(
                        &golden,
                        &format!("call{call}.block{block}.ffn.in.1"),
                    );
                    assert_eq!(shortcut_bits.len(), rows * cfg.hidden);
                    shortcut.copy_from_host(&shortcut_bits).unwrap();
                    if is_decode {
                        fx.moe
                            .router_latent_decode(
                                &fx.stream, store,
                                &moe, None,
                                shortcut.as_ptr(),
                                fx.moe.router_logits.as_ptr() as *mut f32,
                                fx.moe.latent_in.as_ptr(),
                                rows,
                            )
                            .unwrap();
                    } else {
                        fx.moe
                            .router_latent_prefill(
                                &fx.stream,
                                &fx.lt,
                                store,
                                &moe,
                                shortcut.as_ptr(),
                                fx.moe.router_logits.as_ptr() as *mut f32,
                                fx.moe.latent_in.as_ptr(),
                                rows,
                            )
                            .unwrap();
                    }
                    fx.stream.sync().unwrap();
                    let logits = fx.download_f32(&fx.moe.router_logits, rows * cfg.experts);
                    let want_logits = golden
                        .f32s(&format!("call{call}.block{block}.gate.out.0"))
                        .unwrap();
                    errs.check("router_logits", &logits, &want_logits);
                    let latent = download(&fx.moe.latent_in, rows * cfg.expert_latent);
                    let want_latent = bits_to_f32(&read_bf16_bits(
                        &golden,
                        &format!("call{call}.block{block}.experts.in.0"),
                    ));
                    errs.check("latent_input", &latent, &want_latent);

                    fx.moe
                        .route(
                            &fx.stream, store,
                            &moe,
                            fx.moe.router_logits.as_ptr() as *const f32,
                            fx.moe.topk_ids.as_ptr() as *mut i32,
                            fx.moe.topk_weights.as_ptr() as *mut f32,
                            rows,
                        )
                        .unwrap();
                    fx.stream.sync().unwrap();
                    let ids = fx.download_i32(&fx.moe.topk_ids, rows * cfg.expert_topk);
                    let wts = fx.download_f32(&fx.moe.topk_weights, rows * cfg.expert_topk);
                    if let Some(r) = &ref_golden {
                        let pre = format!("call{call}.block{block}");
                        if r.has(&format!("{pre}.route_ids")) {
                            ref_blocks += 1;
                            let want_ids = r.i32s(&format!("{pre}.route_ids")).unwrap();
                            if ids != want_ids {
                                ids_equal = false;
                                println!(
                                    "{pre}: router ids differ: got {:?} want {:?}",
                                    &ids[..cfg.expert_topk],
                                    &want_ids[..cfg.expert_topk]
                                );
                            }
                            let want_w = r.f32s(&format!("{pre}.route_weights")).unwrap();
                            route_ref_weight_err =
                                route_ref_weight_err.max(relative_l2(&wts, &want_w));
                            fp8_bytes += rows * cfg.expert_latent
                                + rows * (cfg.expert_latent / 32);
                            let want_q = r.raw(&format!("{pre}.input_q")).unwrap();
                            let want_s = r.raw(&format!("{pre}.input_s")).unwrap();
                            let latent_bits = read_bf16_bits(
                                &golden,
                                &format!("{pre}.experts.in.0"),
                            );
                            fx.latent_input.copy_from_host(&latent_bits).unwrap();
                            nemochonk::mxfp8_quant(
                                &fx.stream,
                                fx.latent_input.as_ptr(),
                                fx.quant_q.as_ptr(),
                                fx.quant_s.as_ptr(),
                                rows,
                                cfg.expert_latent,
                            )
                            .unwrap();
                            fx.stream.sync().unwrap();
                            let mut q = vec![0u8; rows * cfg.expert_latent];
                            let mut s = vec![0u8; rows * (cfg.expert_latent / 32)];
                            fx.quant_q.copy_to_host(&mut q).unwrap();
                            fx.quant_s.copy_to_host(&mut s).unwrap();
                            if q != want_q || s != want_s {
                                fp8_mismatch += q
                                    .iter()
                                    .zip(want_q)
                                    .filter(|(a, b)| a != b)
                                    .count()
                                    + s.iter()
                                        .zip(want_s)
                                        .filter(|(a, b)| a != b)
                                        .count();
                            }
                        }
                    }

                    // Teacher-forced expert input from the capture.
                    let latent_bits = read_bf16_bits(
                        &golden,
                        &format!("call{call}.block{block}.experts.in.0"),
                    );
                    fx.latent_input.copy_from_host(&latent_bits).unwrap();
                    MoeWorkspace::fill_table(store, &moe, &fx.expert_table).unwrap();
                    if is_decode {
                        fx.moe
                            .experts_decode(
                                &fx.stream, store,
                                &moe,
                                &fx.expert_table,
                                fx.latent_input.as_ptr(),
                                fx.moe.topk_ids.as_ptr() as *const i32,
                                fx.moe.topk_weights.as_ptr() as *const f32,
                                fx.moe.latent_sum.as_ptr() as *mut f32,
                                fx.moe.normed.as_ptr(),
                                rows,
                            )
                            .unwrap();
                    } else {
                        fx.moe
                            .experts_prefill(
                                &fx.stream, store,
                                &moe,
                                &fx.expert_table,
                                fx.latent_input.as_ptr(),
                                fx.moe.topk_ids.as_ptr() as *const i32,
                                fx.moe.topk_weights.as_ptr() as *const f32,
                                fx.moe.latent_sum.as_ptr() as *mut f32,
                                fx.moe.normed.as_ptr(),
                                rows,
                            )
                            .unwrap();
                    }
                    fx.stream.sync().unwrap();
                    let latent_sum =
                        fx.download_f32(&fx.moe.latent_sum, rows * cfg.expert_latent);
                    let want_experts = bits_to_f32(&read_bf16_bits(
                        &golden,
                        &format!("call{call}.block{block}.experts.out"),
                    ));
                    errs.check(
                        "experts_fork",
                        &round_bf16(&latent_sum),
                        &want_experts,
                    );
                    let normed = download(&fx.moe.normed, rows * cfg.expert_latent);
                    if is_decode {
                        fx.moe
                            .up_decode(
                                &fx.stream, store,
                                &moe, None,
                                fx.moe.normed.as_ptr(),
                                fx.output.as_ptr(),
                                rows,
                            )
                            .unwrap();
                    } else {
                        fx.moe
                            .up_prefill(
                                &fx.stream,
                                &fx.lt,
                                store,
                                &moe,
                                fx.moe.normed.as_ptr(),
                                fx.output.as_ptr(),
                                rows,
                            )
                            .unwrap();
                    }
                    fx.stream.sync().unwrap();
                    let up = download(&fx.output, rows * cfg.hidden);
                    let want_up = bits_to_f32(&read_bf16_bits(
                        &golden,
                        &format!("call{call}.block{block}.routed_expert_up_proj.out.0"),
                    ));
                    errs.check("experts_up_fork", &up, &want_up);
                    if let Some(r) = &ref_golden {
                        let pre = format!("call{call}.block{block}");
                        if r.has(&format!("{pre}.latent_sum")) {
                            let want_ls = r.f32s(&format!("{pre}.latent_sum")).unwrap();
                            errs.check("expert_ref_latent", &latent_sum, &want_ls);
                            let want_norm = r.f32s(&format!("{pre}.routed_normed")).unwrap();
                            errs.check("expert_ref_normed", &normed, &want_norm);
                            let want_out = r.f32s(&format!("{pre}.routed_output")).unwrap();
                            errs.check("expert_ref_up", &up, &want_out);
                        }
                    }

                    // Shared expert.
                    let shared = FfnWeights::resolve(
                        store,
                        &format!("layers.{layer}.shared_experts"),
                    )
                    .unwrap();
                    if is_decode {
                        fx.ffn
                            .decode(
                                &fx.stream, store,
                                &shared,
                                ffn_in.as_ptr(),
                                fx.output.as_ptr(),
                                rows,
                            )
                            .unwrap();
                    } else {
                        fx.ffn
                            .prefill(
                                &fx.stream, store,
                                &shared,
                                ffn_in.as_ptr(),
                                fx.output.as_ptr(),
                                rows,
                            )
                            .unwrap();
                    }
                    fx.stream.sync().unwrap();
                    let got_shared = download(&fx.output, rows * cfg.hidden);
                    let want_shared = bits_to_f32(&read_bf16_bits(
                        &golden,
                        &format!("call{call}.block{block}.shared_experts.out"),
                    ));
                    errs.check("shared_out", &got_shared, &want_shared);
                }
            }
        }
        // Head on the captured last hidden state.
        let fin_bits = read_bf16_bits(&golden, &format!("call{call}.final_hidden"));
        assert_eq!(fin_bits.len(), cfg.hidden);
        fx.input.copy_from_host(&fin_bits).unwrap();
        let order = [0usize];
        assert!(order.iter().all(|&r| r < 1));
        fx.head.stage_rows(&order).unwrap();
        fx.head
            .project(
                &fx.stream,
                &fx.lt,
                store,
                &head, None,
                fx.input.as_ptr(),
                order.len(),
                fx.logits.as_ptr() as *mut f32,
                false,
            )
            .unwrap();
        fx.stream.sync().unwrap();
        let got_logits = fx.download_f32(&fx.logits, cfg.vocab);
        let want_logits = golden.f32s(&format!("call{call}.logits")).unwrap();
        errs.check("head_logits", &got_logits, &want_logits);
    }
    errs.report(&format!("real {}", capture.display()));
    let route_w_ok = route_ref_weight_err <= ROUTER_SCORE_BOUND;
    let ok = errs.ok
        && ids_equal
        && route_w_ok
        && fp8_mismatch == 0
        && ref_blocks == 4
        && fp8_bytes > 0
        && dense_blocks == 4 * calls
        && moe_blocks == 28 * calls;
    println!(
        "NemoChonk real {}: dense block-calls {dense_blocks}, MoE block-calls {moe_blocks}, calls {calls}, ref blocks {ref_blocks}",
        capture.display()
    );
    println!(
        "NemoChonk real {}: router ids equal {ids_equal}, reference route weights rel L2 {route_ref_weight_err:.3e} <= {ROUTER_SCORE_BOUND:.1e} {}",
        capture.display(),
        if route_w_ok { "PASS" } else { "FAIL" }
    );
    println!(
        "NemoChonk real {}: FP8 input codes byte-equal {} bytes, mismatches {fp8_mismatch} {}",
        capture.display(),
        fp8_bytes,
        if fp8_mismatch == 0 { "PASS" } else { "FAIL" }
    );
    println!(
        "NemoChonk FFN/router/experts/head real {}: {}",
        capture.display(),
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

pub(in crate::checkkit::driver) fn run_real(cfg: &C, store: &ModelStore, dir: &Path) -> bool {
    let mut ok = check_real_capture(cfg, store, dir);
    if dir.file_name().and_then(|s| s.to_str()) == Some("real") {
        if let Some(parent) = dir.parent() {
            let sibling = parent.join("real2");
            if sibling.join("text600.safetensors").is_file() {
                ok &= check_real_capture(cfg, store, &sibling);
            }
        }
    }
    ok
}
