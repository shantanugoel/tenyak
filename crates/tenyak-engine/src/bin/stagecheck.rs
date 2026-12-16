//! Stage checks against the oracle goldens for every part of the forward pass
//! this crate owns outright: the embedding gather, the hyper-connection mix,
//! the PLE layer, the attention-side projections, the router and the LM head.
//!
//! These do not need the GDN / QSA / MoE kernels, because the oracle dumps the
//! *input* and the *output* of each of those stages:
//!   * `layer.{i}.hidden_in` / `layer.{i}.hidden_out` are the wide
//!     hyper-connection stream around layer `i`;
//!   * `router.{i}.logits` is the router GEMM of the MLP hyper-connection mix,
//!     so it checks that whole path;
//!   * `deltanet.{i}.conv_state` is `in_proj_qkv` of the attention mix, and
//!     `qsa.{i}.keys` / `.values` are `k_proj`+`k_norm`+RoPE and `v_proj` of it;
//!   * `ple.conv_state` is the PLE dilated-conv state after the sequence.
//!
//! Run with:
//!   ./target/release/stagecheck tools/oracle/tiny-model-stacked tools/oracle/goldens/tiny-bf16

use std::os::raw::c_void;
use std::path::Path;
use std::sync::Arc;

use tenyak_cuda::{bf16_to_f32, f32_to_bf16, ops, DeviceBuf, Lt, Stream};
use tenyak_engine::golden::{compare, compare_chained, Golden};
use tenyak_engine::hc::hyper_connection;
use tenyak_engine::weights::PleWeights;
use tenyak_engine::{RopeTable, Qwen4Weights};
use tenyak_model::{Config, ModelStore, NgramHasher, TextConfig};

fn upload_bf16(v: &[f32]) -> DeviceBuf {
    let bits: Vec<u16> = v.iter().map(|x| f32_to_bf16(*x)).collect();
    let b = DeviceBuf::new(bits.len() * 2).expect("alloc");
    b.copy_from_host(&bits).expect("h2d");
    b
}

fn download_bf16(b: &DeviceBuf, n: usize) -> Vec<f32> {
    let mut bits = vec![0u16; n];
    b.copy_to_host(&mut bits).expect("d2h");
    bits.into_iter().map(bf16_to_f32).collect()
}

/// The PLE layer, minus the n-gram gather (the caller supplies `ple_emb`).
fn run_ple(
    lt: &Lt,
    s: &Stream,
    store: &ModelStore,
    tc: &TextConfig,
    ple: &PleWeights,
    ple_emb: &DeviceBuf,
    hidden_in: &DeviceBuf,
    ple_state: &DeviceBuf,
    out: &DeviceBuf,
    t: usize,
    hdim: usize,
    h: usize,
    hc: usize,
) -> Result<(), String> {
    let pe = tc.ple_embed_dim();
    let key = DeviceBuf::new(t * hdim * 2).map_err(|e| format!("{e}"))?;
    let val = DeviceBuf::new(t * h * 2).map_err(|e| format!("{e}"))?;
    let key_n = DeviceBuf::new(t * hdim * 2).map_err(|e| format!("{e}"))?;
    let q_n = DeviceBuf::new(t * hdim * 2).map_err(|e| format!("{e}"))?;
    let gated = DeviceBuf::new(t * hdim * 2).map_err(|e| format!("{e}"))?;
    let gated_n = DeviceBuf::new(t * hdim * 2).map_err(|e| format!("{e}"))?;
    let conv = DeviceBuf::new(t * hdim * 2).map_err(|e| format!("{e}"))?;

    let w_key = store.device_ptr(ple.key_proj.data_id())?;
    let w_val = store.device_ptr(ple.value_proj.data_id())?;
    let w_nk = store.device_ptr(ple.norm_key)?;
    let w_nq = store.device_ptr(ple.norm_query)?;
    let w_nc = store.device_ptr(ple.norm_conv)?;
    let w_conv = store.device_ptr(ple.conv)?;

    lt.gemm_bf16_raw(s, ple_emb.as_ptr() as *const c_void, w_key as *const c_void, key.as_ptr(), t, hdim, pe)
        .map_err(|e| format!("ple key: {e}"))?;
    lt.gemm_bf16_raw(s, ple_emb.as_ptr() as *const c_void, w_val as *const c_void, val.as_ptr(), t, h, pe)
        .map_err(|e| format!("ple value: {e}"))?;
    ops::rmsnorm_grouped(s, key.as_ptr() as *const c_void, w_nk as *const c_void, key_n.as_ptr(), t, hdim, h, tc.rms_norm_eps)
        .map_err(|e| format!("ple norm_key: {e}"))?;
    ops::rmsnorm_grouped(s, hidden_in.as_ptr() as *const c_void, w_nq as *const c_void, q_n.as_ptr(), t, hdim, h, tc.rms_norm_eps)
        .map_err(|e| format!("ple norm_query: {e}"))?;
    ops::ple_gate(s, key_n.as_ptr() as *const c_void, q_n.as_ptr() as *const c_void, val.as_ptr() as *const c_void, gated.as_ptr(), t, hc, h)
        .map_err(|e| format!("ple gate: {e}"))?;
    ops::rmsnorm_grouped(s, gated.as_ptr() as *const c_void, w_nc as *const c_void, gated_n.as_ptr(), t, hdim, h, tc.rms_norm_eps)
        .map_err(|e| format!("ple norm_conv: {e}"))?;
    ops::causal_conv1d_dilated(
        s,
        gated_n.as_ptr() as *const c_void,
        w_conv as *const c_void,
        ple_state.as_ptr(),
        conv.as_ptr(),
        t,
        hdim,
        tc.ple_conv_kernel_size,
        tc.ngram_size,
        true,
    )
    .map_err(|e| format!("ple conv: {e}"))?;
    ops::add(s, gated.as_ptr() as *const c_void, conv.as_ptr() as *const c_void, out.as_ptr(), t * hdim)
        .map_err(|e| format!("ple add: {e}"))?;
    Ok(())
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: stagecheck <model-dir> <oracle-dump-dir>");
        std::process::exit(2);
    }
    let model_dir = Path::new(&args[1]);
    let dump_dir = Path::new(&args[2]);

    let cfg = Config::load(model_dir).expect("config");
    let tc = &cfg.text_config;
    let store = Arc::new(ModelStore::open(model_dir).expect("store"));
    let w = Qwen4Weights::resolve(store.clone(), tc).expect("weights");
    let s = Stream::new().expect("stream");
    let lt = Lt::new(32).expect("cublaslt");

    let g = Golden::open(&dump_dir.join("forward_seq48.safetensors")).expect("golden");
    let ids64 = g.i64s("input_ids").expect("input_ids");
    let t = ids64.len();
    let h = tc.hidden_size;
    let hc = tc.hc_count;
    let hdim = hc * h;
    let low = tc.hc_lowrank;
    let e = tc.num_experts;
    let v = tc.vocab_size;
    println!("T={t} h={h} hc={hc} hdim={hdim} lowrank={low} experts={e} vocab={v}");

    let mut ok = true;

    // ---- embedding gather ---------------------------------------------
    {
        let ids: Vec<i32> = ids64.iter().map(|x| *x as i32).collect();
        let dids = DeviceBuf::new(t * 4).unwrap();
        dids.copy_from_host(&ids).unwrap();
        let demb = DeviceBuf::new(t * h * 2).unwrap();
        let table = store.device_ptr(w.embed_tokens.data_id()).expect("embed ptr");
        ops::gather_rows(&s, table as *const c_void, dids.as_ptr() as *const c_void, demb.as_ptr(), t, h)
            .expect("gather");
        s.sync().unwrap();
        ok &= compare("embed_tokens.out", &download_bf16(&demb, t * h), &g.f32s("embed_tokens.out").unwrap());
    }

    // ---- n-gram embeddings for the PLE layer --------------------------
    let ple_layer = tc.ple_layer_ids.first().map(|x| x - 1);
    let ple_emb = ple_layer.map(|l| {
        let idx = tc.ple_index_for_layer(l).unwrap();
        let hasher = NgramHasher::from_store(&store, tc, l, idx).expect("hasher");
        let table = store.ngram.as_ref().expect("n-gram table");
        let heads = hasher.ngram_heads;
        let ctx = vec![hasher.eos; hasher.context_len];
        let ids: Vec<u64> = ids64.iter().map(|x| *x as u64).collect();
        let mut rows = Vec::new();
        hasher.rows(&ctx, &ids, &mut rows);
        let mut host = vec![0u8; t * heads * table.row_bytes];
        for (i, r) in rows.iter().enumerate() {
            store
                .gather_ngram_row(*r as usize, &mut host[i * table.row_bytes..(i + 1) * table.row_bytes])
                .expect("row");
        }
        let bits: Vec<u16> = host.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
        let b = DeviceBuf::new(bits.len() * 2).unwrap();
        b.copy_from_host(&bits).unwrap();
        s.sync().unwrap();
        ok &= compare(
            "ple.ngram_embeddings (host gather)",
            &download_bf16(&b, t * heads * table.dim),
            &g.f32s(&format!("ple.ngram_embeddings.layer{l}")).unwrap(),
        );
        b
    });
    let ple_state = ple_layer.map(|_| {
        let l = (tc.ple_conv_kernel_size - 1) * tc.ngram_size;
        let b = DeviceBuf::new(hdim * l * 2).unwrap();
        b.zero().unwrap();
        b
    });

    // scratch for the hyper-connection
    let normed = DeviceBuf::new(t * hdim * 2).unwrap();
    let lowrank = DeviceBuf::new(t * low * 2).unwrap();
    let mix_w = DeviceBuf::new(t * hdim * 2).unwrap();
    let hc_inv = DeviceBuf::new(t * hc * 4).unwrap();
    let mixed = DeviceBuf::new(t * h * 2).unwrap();
    let inj = DeviceBuf::new(t * hc * 2).unwrap();

    // ---- attention-side projections, per layer -----------------------
    // `layer.{i}.hidden_in` is the input to layer i's *attention* hyper-connection
    // (after the PLE residual, on PLE layers). The oracle dumps the results of
    // the projections it feeds, so this checks the projections, the per-head
    // norms, the RoPE application and the whole PLE path.
    let rope = RopeTable::new(tc, &s, t).expect("rope");
    let positions: Vec<i32> = (0..t as i32).collect();
    let dpos = DeviceBuf::new(t * 4).unwrap();
    dpos.copy_from_host(&positions).unwrap();

    for (l, lw) in w.layers.iter().enumerate() {
        let hidden_host = g.f32s(&format!("layer.{l}.hidden_in")).unwrap();
        assert_eq!(hidden_host.len(), t * hdim);
        let hidden_in = upload_bf16(&hidden_host);

        let hidden = if let Some(ple) = &lw.ple {
            let out = DeviceBuf::new(t * hdim * 2).unwrap();
            run_ple(
                &lt, &s, &store, tc, ple, ple_emb.as_ref().unwrap(), &hidden_in,
                ple_state.as_ref().unwrap(), &out, t, hdim, h, hc,
            )
            .expect("ple");
            s.sync().unwrap();
            let want = g.f32s("ple.conv_state").unwrap();
            let sl = (tc.ple_conv_kernel_size - 1) * tc.ngram_size;
            assert_eq!(want.len(), hdim * sl);
            ok &= compare(
                "ple.conv_state",
                &download_bf16(ple_state.as_ref().unwrap(), hdim * sl),
                &want,
            );
            let sum = DeviceBuf::new(t * hdim * 2).unwrap();
            ops::add(&s, hidden_in.as_ptr() as *const c_void, out.as_ptr() as *const c_void, sum.as_ptr(), t * hdim)
                .expect("ple residual");
            sum
        } else {
            hidden_in
        };

        hyper_connection(
            &lt, &s, &store, &lw.attn_hc, (None, None), hidden.as_ptr() as *const c_void,
            normed.as_ptr(), lowrank.as_ptr(), mix_w.as_ptr(), mixed.as_ptr(), inj.as_ptr(),
            t, hdim, h, hc, low, tc.rms_norm_eps, hc_inv.as_ptr() as *mut f32, false,
        )
        .expect("attn hc");

        if let Some(gdn) = &lw.gdn {
            let conv_dim = tc.linear_key_head_dim * tc.linear_num_key_heads * 2
                + tc.linear_value_head_dim * tc.linear_num_value_heads;
            let wqkv = store.device_ptr(gdn.in_proj_qkv.data_id()).expect("qkv ptr");
            let qkv = DeviceBuf::new(t * conv_dim * 2).unwrap();
            lt.gemm_bf16_raw(&s, mixed.as_ptr() as *const c_void, wqkv as *const c_void, qkv.as_ptr(), t, conv_dim, h)
                .expect("qkv gemm");
            s.sync().unwrap();
            let got = download_bf16(&qkv, t * conv_dim);
            // upstream keeps the last `linear_conv_kernel_dim` tokens, channel-major
            let k = tc.linear_conv_kernel_dim;
            let want = g.f32s(&format!("deltanet.{l}.conv_state")).unwrap();
            assert_eq!(want.len(), conv_dim * k);
            let mut cmp_got = Vec::with_capacity(want.len());
            let mut cmp_want = Vec::with_capacity(want.len());
            for c in 0..conv_dim {
                for j in 0..k {
                    cmp_got.push(got[(t - k + j) * conv_dim + c]);
                    cmp_want.push(want[c * k + j]);
                }
            }
            ok &= compare(&format!("deltanet.{l}.conv_state (in_proj_qkv)"), &cmp_got, &cmp_want);
        }

        if let Some(qsa) = &lw.qsa {
            let nkv = tc.num_key_value_heads;
            let hd = tc.head_dim();
            let rd = tc.rotary_dim();

            let wk = store.device_ptr(qsa.k_proj.data_id()).expect("k ptr");
            let wv = store.device_ptr(qsa.v_proj.data_id()).expect("v ptr");
            let kbuf = DeviceBuf::new(t * nkv * hd * 2).unwrap();
            let vbuf = DeviceBuf::new(t * nkv * hd * 2).unwrap();
            lt.gemm_bf16_raw(&s, mixed.as_ptr() as *const c_void, wk as *const c_void, kbuf.as_ptr(), t, nkv * hd, h)
                .expect("k gemm");
            lt.gemm_bf16_raw(&s, mixed.as_ptr() as *const c_void, wv as *const c_void, vbuf.as_ptr(), t, nkv * hd, h)
                .expect("v gemm");

            let wkn = store.device_ptr(qsa.k_norm).expect("k_norm ptr");
            let kn = DeviceBuf::new(t * nkv * hd * 2).unwrap();
            ops::rmsnorm(&s, kbuf.as_ptr() as *const c_void, wkn as *const c_void, kn.as_ptr(), t * nkv, hd, tc.rms_norm_eps, true)
                .expect("k_norm");
            let kr = DeviceBuf::new(t * nkv * hd * 2).unwrap();
            ops::rope_partial(
                &s, kn.as_ptr() as *const c_void,
                rope.cos.as_ptr() as *const f32, rope.sin.as_ptr() as *const f32,
                dpos.as_ptr() as *const i32, kr.as_ptr(), t, nkv, hd, rd,
            )
            .expect("rope k");
            s.sync().unwrap();

            let got_k = download_bf16(&kr, t * nkv * hd);
            let got_v = download_bf16(&vbuf, t * nkv * hd);
            // oracle layout: [1, kv_heads, kv_len, head_dim]
            let want_k = g.f32s(&format!("qsa.{l}.keys")).unwrap();
            let want_v = g.f32s(&format!("qsa.{l}.values")).unwrap();
            assert_eq!(want_k.len(), nkv * t * hd);
            let mut cmp_k = Vec::with_capacity(want_k.len());
            let mut cmp_v = Vec::with_capacity(want_v.len());
            for hh in 0..nkv {
                for r in 0..t {
                    for d in 0..hd {
                        cmp_k.push(got_k[(r * nkv + hh) * hd + d]);
                        cmp_v.push(got_v[(r * nkv + hh) * hd + d]);
                    }
                }
            }
            ok &= compare(&format!("qsa.{l}.keys (k_proj+k_norm+rope)"), &cmp_k, &want_k);
            ok &= compare(&format!("qsa.{l}.values (v_proj)"), &cmp_v, &want_v);
        }
    }

    // ---- per-layer: hidden_out -> mlp hyper-connection -> router -------
    for (l, lw) in w.layers.iter().enumerate() {
        let name = format!("layer.{l}.hidden_out");
        let hidden_host = g.f32s(&name).unwrap();
        assert_eq!(hidden_host.len(), t * hdim, "{name} size");
        let hidden = upload_bf16(&hidden_host);

        hyper_connection(
            &lt, &s, &store, &lw.mlp_hc, (None, None), hidden.as_ptr() as *const c_void,
            normed.as_ptr(), lowrank.as_ptr(), mix_w.as_ptr(), mixed.as_ptr(), inj.as_ptr(),
            t, hdim, h, hc, low, tc.rms_norm_eps, hc_inv.as_ptr() as *mut f32, false,
        )
        .expect("mlp hc");

        let router = store.device_ptr(lw.moe.router.data_id()).expect("router ptr");
        let logits = DeviceBuf::new(t * e * 2).unwrap();
        lt.gemm_bf16_raw(&s, mixed.as_ptr() as *const c_void, router as *const c_void, logits.as_ptr(), t, e, h)
            .expect("router gemm");
        s.sync().unwrap();
        // hyper-connection (rmsnorm + two GEMMs) then the router GEMM: three
        // bf16 stages between the golden hidden state and these logits.
        ok &= compare_chained(
            &format!("router.{l}.logits (via mlp hyper-conn)"),
            &download_bf16(&logits, t * e),
            &g.f32s(&format!("router.{l}.logits")).unwrap(),
            3,
        );
    }

    // ---- router semantics (host reference) ----------------------------
    // Uses the oracle's own router logits, so this isolates softmax -> top-k ->
    // renormalise -> bf16 cast, independent of the GEMM above.
    {
        let k = tc.num_experts_per_tok;
        for l in 0..w.layers.len() {
            let logits = g.f32s(&format!("router.{l}.logits")).unwrap();
            let want_probs = g.f32s(&format!("router.{l}.probs")).unwrap();
            let want_idx = g.i64s(&format!("router.{l}.topk_indices")).unwrap();
            let want_w = g.f32s(&format!("router.{l}.topk_weights")).unwrap();

            let mut got_probs = Vec::with_capacity(t * e);
            let mut got_idx = Vec::with_capacity(t * k);
            let mut got_w = Vec::with_capacity(t * k);
            for r in 0..t {
                let row = &logits[r * e..(r + 1) * e];
                let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = row.iter().map(|x| (*x - max).exp()).collect();
                let sum: f32 = exps.iter().sum();
                let probs: Vec<f32> = exps.iter().map(|x| x / sum).collect();
                got_probs.extend_from_slice(&probs);
                // stable top-k: value desc, index asc
                let mut order: Vec<usize> = (0..e).collect();
                order.sort_by(|a, b| probs[*b].partial_cmp(&probs[*a]).unwrap().then(a.cmp(b)));
                let sel: Vec<usize> = order[..k].to_vec();
                let sel_sum: f32 = sel.iter().map(|i| probs[*i]).sum();
                for i in &sel {
                    got_idx.push(*i as i64);
                    let wv = if tc.norm_topk_prob { probs[*i] / sel_sum } else { probs[*i] };
                    got_w.push(bf16_to_f32(f32_to_bf16(wv)));
                }
            }
            ok &= compare(&format!("router.{l}.probs"), &got_probs, &want_probs);
            let same_idx = got_idx == want_idx;
            println!("{:<40} {}", format!("router.{l}.topk_indices"), if same_idx { "ok" } else { "FAIL" });
            ok &= same_idx;
            ok &= compare(&format!("router.{l}.topk_weights"), &got_w, &want_w);
        }
    }

    // ---- final mixer + lm head ----------------------------------------
    {
        let last = w.layers.len() - 1;
        let hidden_host = g.f32s(&format!("layer.{last}.hidden_out")).unwrap();
        let hidden = upload_bf16(&hidden_host);
        hyper_connection(
            &lt, &s, &store, &w.final_hc, (None, None), hidden.as_ptr() as *const c_void,
            normed.as_ptr(), lowrank.as_ptr(), mix_w.as_ptr(), mixed.as_ptr(), inj.as_ptr(),
            t, hdim, h, hc, low, tc.rms_norm_eps, hc_inv.as_ptr() as *mut f32, false,
        )
        .expect("final hc");
        s.sync().unwrap();
        ok &= compare("final_hidden_state", &download_bf16(&mixed, t * h), &g.f32s("final_hidden_state").unwrap());

        let head = store.device_ptr(w.lm_head.data_id()).expect("lm_head ptr");
        let logits = DeviceBuf::new(t * v * 2).unwrap();
        lt.gemm_bf16_raw(&s, mixed.as_ptr() as *const c_void, head as *const c_void, logits.as_ptr(), t, v, h)
            .expect("lm_head gemm");
        s.sync().unwrap();
        ok &= compare("logits", &download_bf16(&logits, t * v), &g.f32s("logits").unwrap());

        let idx = DeviceBuf::new(t * 4).unwrap();
        ops::argmax(&s, logits.as_ptr() as *const c_void, idx.as_ptr() as *mut i32, std::ptr::null_mut(), t, v)
            .expect("argmax");
        s.sync().unwrap();
        let mut got = vec![0i32; t];
        idx.copy_to_host(&mut got).unwrap();
        let want_logits = g.f32s("logits").unwrap();
        let want: Vec<i32> = (0..t)
            .map(|r| {
                let row = &want_logits[r * v..(r + 1) * v];
                let mut best = (0usize, f32::NEG_INFINITY);
                for (i, x) in row.iter().enumerate() {
                    if *x > best.1 {
                        best = (i, *x);
                    }
                }
                best.0 as i32
            })
            .collect();
        let same = got == want;
        println!("{:<40} {}", "argmax(logits) vs oracle", if same { "ok" } else { "FAIL" });
        ok &= same;
    }

    println!("\n{}", if ok { "stage checks passed" } else { "STAGE CHECKS FAILED" });
    if !ok {
        std::process::exit(1);
    }
}
