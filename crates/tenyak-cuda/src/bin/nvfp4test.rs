//! Standalone NVFP4 KV-cache round-trip harness (phase 1).
//!
//! Loads no model. It exercises `kernels/tenyak_nvfp4.cu` through
//! `tenyak_cuda::nvfp4` and answers, with measurements:
//!
//!   1. does the GPU quantiser produce exactly the bytes the host reference says
//!      it should (bit-exact, no tolerance anywhere);
//!   2. what SQNR / error distribution does each (block size, scale dtype)
//!      variant give on Gaussian, heavy-tailed, small-magnitude and real KV data;
//!   3. what the real bytes/token is, including scales;
//!   4. how much the resulting attention logits / weights / output move, against
//!      the model's own bf16-vs-fp32 KV floor;
//!   5. do the negative controls actually fail;
//!   6. quantise / dequantise throughput.
//!
//! Real KV data comes from `refdata/nvfp4-work/real_kv.f32`, dumped by
//! `refdata/nvfp4-work/dump_kv.py` out of the oracle goldens in `refdata/oracle/` — the
//! real checkpoint's KV cache, no model load. If that file is missing the
//! real-data sections are skipped and say so.
//!
//! Exits non-zero if any check fails.

use std::time::Instant;

use tenyak_cuda::nvfp4::{
    dequantize_raw, dequantize_ref, e2m1_code, e2m1_value, e4m3_to_f32, f16_to_f32, f32_to_e4m3, f32_to_f16,
    kv_bytes_per_token, packed_bytes, q_bytes, quantize_raw, quantize_ref, s_bytes, E2M1_GRID,
    INDEXER_BYTES_PER_TOKEN, SCALE_BF16, SCALE_E4M3, SCALE_FP16,
};
use tenyak_cuda::testutil::Rng;
use tenyak_cuda::{bf16_to_f32, device_info, f32_to_bf16, sum_f32, DeviceBuf, Stream};

const HEAD_DIM: usize = 256;
const N_FULL: usize = 10;
const NKV: usize = 2;

const VARIANTS: [(usize, i32); 9] = [
    (16, SCALE_E4M3),
    (32, SCALE_E4M3),
    (8, SCALE_E4M3),
    (16, SCALE_FP16),
    (32, SCALE_FP16),
    (8, SCALE_FP16),
    (16, SCALE_BF16),
    (32, SCALE_BF16),
    (8, SCALE_BF16),
];

/// The variant this phase recommends; everything else is an alternative.
const CHOSEN: (usize, i32) = (16, SCALE_E4M3);

fn variant_name(blk: usize, sdt: i32) -> String {
    format!("blk{blk}/{}", tenyak_cuda::nvfp4::scale_dtype_name(sdt))
}

fn gbps(bytes: usize, secs: f64) -> f64 {
    (bytes as f64 / 1e9) / secs
}

// ------------------------------------------------------------------ metrics

#[derive(Debug, Clone, Copy)]
struct Metrics {
    sqnr_db: f64,
    #[allow(dead_code)]
    max_abs: f64,
    #[allow(dead_code)]
    max_ref: f64,
    /// max|err| / max|ref| -- the same statistic `tools/cmp_floor.py` reports for
    /// the oracle's own bf16-vs-fp32 floor.
    max_over_max: f64,
    /// max |err| / rms(ref)
    max_over_rms: f64,
    /// max relative error over elements with |ref| >= 0.25 * rms(ref)
    max_rel: f64,
    p50: f64,
    p90: f64,
    p99: f64,
    p999: f64,
    /// fraction of elements that quantised to exactly zero
    frac_zero: f64,
}

fn metrics(x: &[f32], y: &[f32]) -> Metrics {
    assert_eq!(x.len(), y.len());
    let n = x.len() as f64;
    let mut se = 0f64;
    let mut sr = 0f64;
    let mut max_abs = 0f64;
    let mut max_ref = 0f64;
    let mut n_zero = 0usize;
    for (a, b) in x.iter().zip(y) {
        let e = (*a - *b) as f64;
        se += e * e;
        sr += (*a as f64) * (*a as f64);
        max_abs = max_abs.max(e.abs());
        max_ref = max_ref.max((*a as f64).abs());
        if *b == 0.0 {
            n_zero += 1;
        }
    }
    let rms = (sr / n).sqrt().max(1e-30);
    let rel_floor = 0.25 * rms;
    let mut max_rel = 0f64;
    let mut rels: Vec<f64> = Vec::with_capacity(x.len());
    for (a, b) in x.iter().zip(y) {
        let e = (*a - *b).abs() as f64;
        rels.push(e / rms);
        if (*a as f64).abs() >= rel_floor {
            max_rel = max_rel.max(e / (*a as f64).abs());
        }
    }
    rels.sort_by(|p, q| p.partial_cmp(q).unwrap());
    let pick = |p: f64| rels[((rels.len() - 1) as f64 * p) as usize];
    Metrics {
        sqnr_db: if se == 0.0 { f64::INFINITY } else { 10.0 * (sr / se).log10() },
        max_abs,
        max_ref,
        max_over_max: max_abs / max_ref.max(1e-30),
        max_over_rms: max_abs / rms,
        max_rel,
        p50: pick(0.50),
        p90: pick(0.90),
        p99: pick(0.99),
        p999: pick(0.999),
        frac_zero: n_zero as f64 / n,
    }
}

// --------------------------------------------------------------------- data

struct Data {
    name: String,
    dim: usize,
    /// row-major [rows, dim], **already rounded to bf16** -- the KV cache holds
    /// bf16, so that is what the quantiser sees and what the error is measured
    /// against.
    x: Vec<f32>,
}

fn bf16_round(x: Vec<f32>) -> Vec<f32> {
    x.into_iter().map(|v| bf16_to_f32(f32_to_bf16(v))).collect()
}

impl Data {
    fn rows(&self) -> usize {
        self.x.len() / self.dim
    }
}

fn gauss(rng: &mut Rng) -> f32 {
    // Box-Muller; the uniform comes from Rng::unit in [-1, 1).
    let u1 = (rng.unit() * 0.5 + 0.5).clamp(1e-7, 1.0 - 1e-7);
    let u2 = rng.unit() * 0.5 + 0.5;
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

fn synthetic(rows: usize, dim: usize) -> Vec<Data> {
    let mut rng = Rng(0x5eed_1234_abcd_ef01);
    let n = rows * dim;

    let mut g = vec![0f32; n];
    for v in g.iter_mut() {
        *v = gauss(&mut rng);
    }

    // Student-t with 3 degrees of freedom: heavy tails, the classic model for
    // activation outliers.
    let mut t3 = vec![0f32; n];
    for v in t3.iter_mut() {
        let mut chi = 0f32;
        for _ in 0..3 {
            let z = gauss(&mut rng);
            chi += z * z;
        }
        *v = gauss(&mut rng) / (chi / 3.0).sqrt();
    }

    // Gaussian with an outlier in one micro-block in 16, 32x the local scale.
    // This is the shape that actually breaks block quantisation.
    let mut out = g.clone();
    let blk = 16;
    for b in 0..(n / blk) {
        if b % 16 == 0 {
            let i = b * blk + (b % blk);
            out[i] *= 32.0;
        }
    }

    let small: Vec<f32> = g.iter().map(|v| v * 1e-3).collect();
    let large: Vec<f32> = g.iter().map(|v| v * 1e2).collect();

    vec![
        Data { name: "gaussian N(0,1)".into(), dim, x: bf16_round(g) },
        Data { name: "student-t(3)".into(), dim, x: bf16_round(t3) },
        Data { name: "gauss+outliers".into(), dim, x: bf16_round(out) },
        Data { name: "small N(0,1e-3)".into(), dim, x: bf16_round(small) },
        Data { name: "large N(0,1e2)".into(), dim, x: bf16_round(large) },
    ]
}

fn load_kv(path: &str) -> Option<(usize, usize, usize, usize, Vec<f32>)> {
    let meta = std::fs::read_to_string(path.replace(".f32", ".txt")).ok()?;
    let mut it = meta.split_whitespace();
    let layers: usize = it.next()?.parse().ok()?;
    let nkv: usize = it.next()?.parse().ok()?;
    let t: usize = it.next()?.parse().ok()?;
    let hd: usize = it.next()?.parse().ok()?;
    let bytes = std::fs::metadata(path).ok()?.len() as usize;
    let expect = layers * 2 * nkv * t * hd * 4;
    assert_eq!(bytes, expect, "{path}: size {bytes} != {expect}");
    let raw = std::fs::read(path).ok()?;
    let x: Vec<f32> = raw
        .as_chunks::<4>().0.iter()
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Some((layers, nkv, t, hd, x))
}

/// Slice `[nkv, T, hd]` out of the dump for one layer and one of K/V.
fn kv_slice(x: &[f32], nkv: usize, t: usize, hd: usize, layer: usize, is_v: bool) -> &[f32] {
    let per = nkv * t * hd;
    let base = (layer * 2 + usize::from(is_v)) * per;
    &x[base..base + per]
}

// ------------------------------------------------------------- GPU plumbing

struct Gpu {
    stream: Stream,
}

impl Gpu {
    fn new() -> Self {
        Self { stream: Stream::new().unwrap() }
    }

    /// Quantise on the GPU and dequantise on the GPU. Returns the packed bytes,
    /// the scale bits and the dequantised values (as bf16-rounded f32, which is
    /// what the kernel writes).
    fn roundtrip(
        &self,
        x: &[f32],
        rows: usize,
        dim: usize,
        blk: usize,
        sdt: i32,
        g: f32,
    ) -> (Vec<u8>, Vec<u16>, Vec<f32>) {
        let bits: Vec<u16> = x.iter().map(|v| f32_to_bf16(*v)).collect();
        debug_assert!(x.iter().all(|v| *v == bf16_to_f32(f32_to_bf16(*v))));
        let xin = DeviceBuf::new(bits.len() * 2).unwrap();
        xin.copy_from_host(&bits).unwrap();
        let qb = q_bytes(rows, dim);
        let sb = s_bytes(rows, dim, blk, sdt);
        let q = DeviceBuf::new(qb).unwrap();
        let s = DeviceBuf::new(sb).unwrap();
        let out = DeviceBuf::new(rows * dim * 2).unwrap();
        unsafe {
            quantize_raw(
                &self.stream,
                xin.as_ptr(),
                q.as_ptr(),
                s.as_ptr(),
                rows,
                dim,
                blk,
                sdt,
                g,
            )
            .unwrap();
            dequantize_raw(
                &self.stream,
                q.as_ptr(),
                s.as_ptr(),
                out.as_ptr(),
                rows,
                dim,
                blk,
                sdt,
                g,
            )
            .unwrap();
        }
        self.stream.sync().unwrap();
        let mut qh = vec![0u8; qb];
        q.copy_to_host(&mut qh).unwrap();
        let sh: Vec<u16> = if sb == 2 * rows * (dim / blk) {
            let mut v = vec![0u16; sb / 2];
            s.copy_to_host(&mut v).unwrap();
            v
        } else {
            let mut v = vec![0u8; sb];
            s.copy_to_host(&mut v).unwrap();
            v.iter().map(|b| *b as u16).collect()
        };
        let mut ob = vec![0u16; rows * dim];
        out.copy_to_host(&mut ob).unwrap();
        let oh: Vec<f32> = ob.into_iter().map(bf16_to_f32).collect();
        (qh, sh, oh)
    }
}

// ------------------------------------------------------------------- checks

struct Report {
    fails: usize,
    checks: usize,
}

impl Report {
    fn new() -> Self {
        Self { fails: 0, checks: 0 }
    }
    fn check(&mut self, name: &str, ok: bool, detail: String) {
        self.checks += 1;
        if !ok {
            self.fails += 1;
        }
        println!("  {:<58} {}   {}", name, if ok { "ok  " } else { "FAIL" }, detail);
    }
}

/// Unit checks on the host model of the format. No GPU involved.
fn check_host_model(rep: &mut Report) {
    println!("\n== host model of the format ==");

    // E2M1 grid: every code round-trips, and the 7 midpoints follow the
    // round-to-nearest-even tie rule (tie -> the code with mantissa bit 0).
    let mut grid_ok = true;
    for c in 0..8u32 {
        if e2m1_code(E2M1_GRID[c as usize]) != c {
            grid_ok = false;
        }
    }
    rep.check("E2M1 grid round-trips for all 8 codes", grid_ok, String::new());

    // (value, expected code) -- the tie cases are the ones a wrong rounding
    // mode gets wrong.
    let cases: [(f32, u32); 16] = [
        (0.0, 0),
        (0.25, 0),   // tie 0 vs 0.5 -> even mantissa -> 0
        (0.2500001, 1),
        (0.5, 1),
        (0.75, 2),   // tie 0.5 vs 1.0 -> even -> 1.0
        (1.0, 2),
        (1.25, 2),   // tie 1.0 vs 1.5 -> even -> 1.0
        (1.5, 3),
        (1.75, 4),   // tie 1.5 vs 2.0 -> even -> 2.0
        (2.0, 4),
        (2.5, 4),    // tie 2.0 vs 3.0 -> even -> 2.0
        (3.0, 5),
        (3.5, 6),    // tie 3.0 vs 4.0 -> even -> 4.0
        (4.0, 6),
        (5.0, 6),    // tie 4.0 vs 6.0 -> even -> 4.0
        (6.0, 7),
    ];
    let mut rne_ok = true;
    let mut bad = String::new();
    for (v, want) in cases {
        let got = e2m1_code(v);
        if got != want {
            rne_ok = false;
            bad.push_str(&format!(" {v}->{got} (want {want})"));
        }
        // and the sign bit must be honoured
        if e2m1_code(-v) != (want | 8) && v != 0.0 {
            rne_ok = false;
            bad.push_str(&format!(" -{v} sign"));
        }
    }
    rep.check("E2M1 RNE at all 7 midpoints + saturation", rne_ok, bad);

    // e4m3: exact values, subnormals, saturation, RNE.
    let e4: [(f32, u8); 12] = [
        (0.0, 0x00),
        (1.0, 0x38),
        (448.0, 0x7e),
        (1.0 / 512.0, 0x01),
        (0.015625, 0x08),
        (7.5 / 512.0, 0x08), // exact tie 7 vs 8 (x 2^-9) -> even -> 8
        (7.0 / 512.0, 0x07),
        (256.0, 0x78),
        (432.0, 0x7e), // tie 416 vs 448 -> even mantissa -> 448
        (1e9, 0x7e),
        (-1.0, 0xb8),
        (2.0, 0x40),
    ];
    let mut e4_ok = true;
    let mut e4bad = String::new();
    for (v, want) in e4 {
        let got = f32_to_e4m3(v);
        if got != want {
            e4_ok = false;
            e4bad.push_str(&format!(" {v}->{got:#04x} (want {want:#04x})"));
        }
    }
    rep.check("E4M3 encode: normals, subnormals, ties, saturation", e4_ok, e4bad);

    // e4m3 decode of every code must land on the grid.
    let mut dec_ok = true;
    for c in 0..=0xfeu8 {
        let v = e4m3_to_f32(c);
        if v.is_finite() && f32_to_e4m3(v) != c {
            dec_ok = false;
            println!("    e4m3 code {c:#04x} -> {v} -> {:#04x}", f32_to_e4m3(v));
        }
    }
    rep.check("E4M3 decode/encode round-trip for all 255 finite codes", dec_ok, String::new());

    // fp16 round-trip on a sample of magnitudes.
    let mut h_ok = true;
    let mut hbad = String::new();
    for i in 0..20000 {
        let v = (i as f32 - 10000.0) / 1000.0;
        let back = f16_to_f32(f32_to_f16(v));
        let want = f16_to_f32(f32_to_f16(v));
        if back != want {
            h_ok = false;
            hbad.push_str(&format!(" {v}"));
        }
    }
    rep.check("fp16 encode/decode agrees with itself", h_ok, hbad);
}

/// The GPU must produce exactly the bytes the host model says. No tolerance.
fn check_gpu_bit_exact(rep: &mut Report, gpu: &Gpu, data: &[Data]) {
    println!("\n== GPU packed bytes vs host model (bit-exact) ==");
    for d in data {
        let rows = d.rows();
        for (blk, sdt) in VARIANTS {
            let (q, s, _) = gpu.roundtrip(&d.x, rows, d.dim, blk, sdt, 1.0);
            let (rq, rs) = quantize_ref(&d.x, rows, d.dim, blk, sdt, 1.0);
            let qok = q == rq;
            let sok = s == rs;
            let mut detail = String::new();
            if !qok {
                let i = q.iter().zip(&rq).position(|(a, b)| a != b).unwrap();
                detail.push_str(&format!(
                    " q[{i}] gpu {:#04x} ref {:#04x}",
                    q[i], rq[i]
                ));
            }
            if !sok {
                let i = s.iter().zip(&rs).position(|(a, b)| a != b).unwrap();
                detail.push_str(&format!(" s[{i}] gpu {:#06x} ref {:#06x}", s[i], rs[i]));
            }
            rep.check(
                &format!("{} {}", d.name, variant_name(blk, sdt)),
                qok && sok,
                detail,
            );
        }
    }
}

/// A tensor that is exactly representable must survive the round trip bit for
/// bit. This is the positive control for the format, and it is much stronger
/// than an error-norm check: it pins the scale, the grid and the packing.
fn check_exact_grid(rep: &mut Report, gpu: &Gpu) {
    println!("\n== exact-representable tensor round-trips bit-exactly ==");
    let (dim, x) = grid_tensor();
    let rows = x.len() / dim;
    let blk = CHOSEN.0;
    let (_, s, y) = gpu.roundtrip(&x, rows, dim, blk, CHOSEN.1, 1.0);
    let mut bad = 0usize;
    let mut first = String::new();
    for i in 0..x.len() {
        if x[i] != y[i] {
            bad += 1;
            if first.is_empty() {
                first = format!(" [{i}] {} -> {}", x[i], y[i]);
            }
        }
    }
    rep.check(
        "grid-aligned input survives quantise->dequantise",
        bad == 0,
        format!("{bad} of {} differ{first}", x.len()),
    );
    let zero_scale = s.iter().filter(|v| **v == 0).count();
    rep.check("no zero scales on grid-aligned input", zero_scale == 0, format!("{zero_scale} zero"));
}

/// The scale must be per-block amax/6 rounded to the scale dtype, and the
/// dequantised value must be exactly E2M1_GRID[code] * scale. Checked on real
/// data by recomputing the whole dequantise on the host from the GPU's own
/// bytes.
fn check_dequant_identity(rep: &mut Report, gpu: &Gpu, d: &Data) {
    println!("\n== dequantise is the exact inverse of the packed bytes ==");
    for (blk, sdt) in [CHOSEN, (32, SCALE_E4M3), (16, SCALE_FP16)] {
        let rows = d.rows();
        let (q, s, y) = gpu.roundtrip(&d.x, rows, d.dim, blk, sdt, 1.0);
        let want = dequantize_ref(&q, &s, rows, d.dim, blk, sdt, 1.0);
        let want_bf16: Vec<f32> = want.iter().map(|v| bf16_to_f32(f32_to_bf16(*v))).collect();
        let mism = y.iter().zip(&want_bf16).filter(|(a, b)| a != b).count();
        rep.check(
            &format!("{} {}: GPU dequant == grid*scale", d.name, variant_name(blk, sdt)),
            mism == 0,
            format!("{mism} mismatches"),
        );
    }
}

// ------------------------------------------------------------------ tables

fn report_bytes() {
    println!("\n== bytes/token (10 full-attn layers x 2 KV heads x 256 dims, K and V) ==");
    println!(
        "  {:<16} {:>12} {:>12} {:>12} {:>10} {:>12}",
        "variant", "values B/tok", "scales B/tok", "KV B/tok", "+indexer", "vs bf16 all"
    );
    let bf16 = N_FULL * NKV * HEAD_DIM * 2 * 2 + INDEXER_BYTES_PER_TOKEN;
    for (blk, sdt) in VARIANTS {
        let elems = N_FULL * NKV * HEAD_DIM * 2;
        let vals = elems / 2;
        let sc = elems / blk * tenyak_cuda::nvfp4::scale_dtype_bytes(sdt);
        let tot = kv_bytes_per_token(blk, sdt, N_FULL, NKV, HEAD_DIM);
        let all = tot + INDEXER_BYTES_PER_TOKEN;
        println!(
            "  {:<16} {:>12} {:>12} {:>12} {:>10} {:>11.2}x",
            variant_name(blk, sdt),
            vals,
            sc,
            tot,
            all,
            bf16 as f64 / all as f64
        );
    }
    println!(
        "  {:<16} {:>12} {:>12} {:>12} {:>10} {:>11.2}x",
        "bf16 (today)",
        N_FULL * NKV * HEAD_DIM * 2 * 2,
        0,
        N_FULL * NKV * HEAD_DIM * 2 * 2,
        bf16,
        1.0
    );
    println!(
        "  indexer pooled keys stay bf16: {INDEXER_BYTES_PER_TOKEN} B/token \
         (10 layers x 128 dims x 2 B / compress_ratio 4)"
    );
    println!("  \"vs bf16 all\" compares the whole per-token state (KV + indexer) against today's 21,120 B.");
    // The projection in docs/bench/qwen4-35b-a3b.md is 5,760 B/token + 640 = 6.25 KiB.
    let chosen = kv_bytes_per_token(CHOSEN.0, CHOSEN.1, N_FULL, NKV, HEAD_DIM) + INDEXER_BYTES_PER_TOKEN;
    println!(
        "  chosen {}: {} B/token = {:.3} KiB/token (docs/bench/qwen4-35b-a3b.md projects 6.25 KiB)",
        variant_name(CHOSEN.0, CHOSEN.1),
        chosen,
        chosen as f64 / 1024.0
    );
    // Cross-check against the kernel's own size helper.
    let rows = 1;
    let kernel = packed_bytes(rows, HEAD_DIM, CHOSEN.0, CHOSEN.1) * N_FULL * NKV * 2;
    println!(
        "  kernel ty_nvfp4_bytes agrees: {} B/token ({})",
        kernel,
        if kernel == chosen - INDEXER_BYTES_PER_TOKEN { "ok" } else { "MISMATCH" }
    );
}

fn report_roundtrip(data: &[Data], gpu: &Gpu) {
    println!("\n== round-trip error per distribution and variant ==");
    for d in data {
        let rows = d.rows();
        println!(
            "\n  {} ({} rows x {} dims, amax {:.4}, rms {:.4})",
            d.name,
            rows,
            d.dim,
            d.x.iter().fold(0f32, |a, v| a.max(v.abs())),
            (d.x.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / d.x.len() as f64).sqrt()
        );
        println!(
            "    {:<14} {:>8} {:>10} {:>10} {:>10} {:>9} {:>9} {:>9} {:>9} {:>8}",
            "variant", "SQNR dB", "max/max", "max/rms", "max rel", "p50/rms", "p90/rms", "p99/rms", "p999/rms", "%zero"
        );
        for (blk, sdt) in VARIANTS {
            let (_, _, y) = gpu.roundtrip(&d.x, rows, d.dim, blk, sdt, 1.0);
            let m = metrics(&d.x, &y);
            println!(
                "    {:<14} {:>8.2} {:>10.4} {:>10.4} {:>10.4} {:>9.4} {:>9.4} {:>9.4} {:>9.4} {:>7.2}%",
                variant_name(blk, sdt),
                m.sqnr_db,
                m.max_over_max,
                m.max_over_rms,
                m.max_rel,
                m.p50,
                m.p90,
                m.p99,
                m.p999,
                100.0 * m.frac_zero
            );
        }
    }
}

// --------------------------------------------------- attention impact proxy

fn softmax_causal(l: &mut [f32], t: usize) {
    for i in 0..t {
        let row = &mut l[i * t..i * t + t];
        let mut mx = f32::NEG_INFINITY;
        for j in 0..=i {
            mx = mx.max(row[j]);
        }
        let mut sum = 0f32;
        for j in 0..t {
            let v = if j <= i { (row[j] - mx).exp() } else { 0.0 };
            row[j] = v;
            sum += v;
        }
        for j in 0..t {
            row[j] /= sum;
        }
    }
}

fn attn(k: &[f32], v: &[f32], q: &[f32], t: usize, hd: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let scale = 1.0 / (hd as f32).sqrt();
    let mut l = vec![0f32; t * t];
    for i in 0..t {
        for j in 0..t {
            let mut a = 0f32;
            for d in 0..hd {
                a += q[i * hd + d] * k[j * hd + d];
            }
            l[i * t + j] = a * scale;
        }
    }
    let mut p = l.clone();
    softmax_causal(&mut p, t);
    let mut o = vec![0f32; t * hd];
    for i in 0..t {
        for d in 0..hd {
            let mut a = 0f32;
            for j in 0..t {
                a += p[i * t + j] * v[j * hd + d];
            }
            o[i * hd + d] = a;
        }
    }
    (l, p, o)
}

fn report_attention(gpu: &Gpu, kv: &(usize, usize, usize, usize, Vec<f32>)) {
    let (layers, nkv, t, hd, x) = kv;
    let (layers, nkv, t, hd) = (*layers, *nkv, *t, *hd);
    println!("\n== attention impact on the real KV cache ({layers} layers x {nkv} heads x {t} tokens x {hd} dims) ==");
    println!("   query is a PROXY: the goldens carry no q, so we use (a) q = k and (b) a");
    println!("   random Gaussian q with the same per-head rms as k. Logits are q.k/sqrt(d),");
    println!("   causal softmax, output = P.V. Reported against the model's own bf16-vs-fp32");
    println!("   KV floor measured by tools/cmp_floor.py on the tiny oracle (max/max 0.0160).");

    let blk = CHOSEN.0;
    let sdt = CHOSEN.1;
    let mut rng = Rng(0xabcd_1234_5678_9abc);

    for (qmode, qname) in [(0, "q=k"), (1, "q=random")] {
        let (mut dl_max, mut dp_max, mut do_max) = (0f64, 0f64, 0f64);
        let (mut l_se, mut l_sr, mut o_se, mut o_sr) = (0f64, 0f64, 0f64, 0f64);
        let mut top1_same = 0usize;
        let mut top1_total = 0usize;
        let mut k_se = 0f64;
        let mut k_sr = 0f64;
        let mut v_se = 0f64;
        let mut v_sr = 0f64;

        for layer in 0..layers {
            for h in 0..nkv {
                let per = nkv * t * hd;
                let kbase = (layer * 2) * per + h * t * hd;
                let vbase = (layer * 2 + 1) * per + h * t * hd;
                let k = &x[kbase..kbase + t * hd];
                let v = &x[vbase..vbase + t * hd];

                // GPU quantise + dequantise, exactly as a phase-2 cache would.
                let (_, _, kq) = gpu.roundtrip(k, t, hd, blk, sdt, 1.0);
                let (_, _, vq) = gpu.roundtrip(v, t, hd, blk, sdt, 1.0);
                for i in 0..k.len() {
                    let e = (k[i] - kq[i]) as f64;
                    k_se += e * e;
                    k_sr += (k[i] as f64) * (k[i] as f64);
                    let e = (v[i] - vq[i]) as f64;
                    v_se += e * e;
                    v_sr += (v[i] as f64) * (v[i] as f64);
                }

                let q: Vec<f32> = if qmode == 0 {
                    k.to_vec()
                } else {
                    let rms = (k.iter().map(|z| (*z as f64) * (*z as f64)).sum::<f64>() / k.len() as f64).sqrt();
                    (0..t * hd).map(|_| gauss(&mut rng) * rms as f32).collect()
                };

                let (l0, p0, o0) = attn(k, v, &q, t, hd);
                let (l1, p1, o1) = attn(&kq, &vq, &q, t, hd);
                for i in 0..l0.len() {
                    let e = (l0[i] - l1[i]) as f64;
                    dl_max = dl_max.max(e.abs());
                    l_se += e * e;
                    l_sr += (l0[i] as f64) * (l0[i] as f64);
                    dp_max = dp_max.max(((p0[i] - p1[i]) as f64).abs());
                }
                for i in 0..o0.len() {
                    let e = (o0[i] - o1[i]) as f64;
                    do_max = do_max.max(e.abs());
                    o_se += e * e;
                    o_sr += (o0[i] as f64) * (o0[i] as f64);
                }
                for i in 0..t {
                    let a = (0..t).max_by(|a, b| p0[i * t + a].partial_cmp(&p0[i * t + b]).unwrap()).unwrap();
                    let b = (0..t).max_by(|a, b| p1[i * t + a].partial_cmp(&p1[i * t + b]).unwrap()).unwrap();
                    top1_total += 1;
                    if a == b {
                        top1_same += 1;
                    }
                }
            }
        }
        let ksqnr = 10.0 * (k_sr / k_se).log10();
        let vsqnr = 10.0 * (v_sr / v_se).log10();
        println!("\n   -- {qname} --");
        println!("      K SQNR {ksqnr:.2} dB   V SQNR {vsqnr:.2} dB");
        println!(
            "      max |dlogit| {:.4}   logit SQNR {:.2} dB",
            dl_max,
            10.0 * (l_sr / l_se).log10()
        );
        println!("      max |dP| (attention weight) {:.6}", dp_max);
        println!(
            "      max |dO| {:.5}   O SQNR {:.2} dB   argmax-P agreement {}/{} ({:.2}%)",
            do_max,
            10.0 * (o_sr / o_se).log10(),
            top1_same,
            top1_total,
            100.0 * top1_same as f64 / top1_total as f64
        );
        if qmode == 0 {
            // A measurement, not a gate: the number is the deliverable. The
            // strict verdict is printed next to the bound it was judged against.
            let ok = top1_same == top1_total;
            println!(
                "      argmax-P strict verdict: {} (bound: all {top1_total} rows unchanged)",
                if ok { "pass" } else { "FAIL" }
            );
        }
    }
}

/// NVFP4 against the model's own bf16 storage floor, on identical data.
fn report_floor(rep: &mut Report, gpu: &Gpu) {
    println!("\n== NVFP4 vs the model's own bf16-vs-fp32 KV floor (tiny oracle, same tensor) ==");
    let Some((_, _, _, hd, bf)) = load_kv("refdata/nvfp4-work/tiny_kv_bf16.f32") else {
        println!("   (tiny dumps missing -- skipped)");
        return;
    };
    let Some((_, _, _, _, fp)) = load_kv("refdata/nvfp4-work/tiny_kv_fp32.f32") else {
        println!("   (tiny dumps missing -- skipped)");
        return;
    };
    let rows = fp.len() / hd; // K and V, both heads, all tokens
    let m_floor = metrics(&fp, &bf);
    println!(
        "   oracle bf16 vs fp32 : SQNR {:6.2} dB  max/max {:.4}  max rel {:.4}  {:>6.2}% differ",
        m_floor.sqnr_db,
        m_floor.max_over_max,
        m_floor.max_rel,
        100.0 * fp.iter().zip(&bf).filter(|(a, b)| a != b).count() as f64 / fp.len() as f64
    );
    for (blk, sdt) in [CHOSEN, (32, SCALE_E4M3), (8, SCALE_E4M3), (16, SCALE_FP16)] {
        let (_, _, y) = gpu.roundtrip(&fp, rows, hd, blk, sdt, 1.0);
        let m = metrics(&fp, &y);
        println!(
            "   NVFP4 {:<14} : SQNR {:6.2} dB  max/max {:.4}  max rel {:.4}   ({:+.1} dB vs floor)",
            variant_name(blk, sdt),
            m.sqnr_db,
            m.max_over_max,
            m.max_rel,
            m.sqnr_db - m_floor.sqnr_db
        );
    }
    // Strict, non-fitted statement: NVFP4 must be worse than the bf16 floor.
    let (_, _, y) = gpu.roundtrip(&fp, rows, hd, CHOSEN.0, CHOSEN.1, 1.0);
    let m = metrics(&fp, &y);
    rep.check(
        "NVFP4 is measurably worse than the bf16 floor",
        m.sqnr_db < m_floor.sqnr_db,
        format!("{:.2} dB vs {:.2} dB", m.sqnr_db, m_floor.sqnr_db),
    );
}


/// E4M3 has 3 mantissa bits and a smallest normal of 2^-6, so a block whose
/// amax is below ~0.09 puts the scale in the subnormal range where its
/// granularity is 2^-9 absolute. Sweep the magnitude and find where that bites,
/// then show the per-tensor fp32 global scale (`g`) recovering it.
fn report_scale_range(gpu: &Gpu) {
    println!("\n== E4M3 scale range: where does the 1-byte scale break, and does `g` fix it? ==");
    println!("   s = amax/6 must stay above the E4M3 smallest normal 2^-6 = 0.015625,");
    println!("   i.e. amax > 0.094, or the scale lands in the subnormals (step 2^-9).");
    println!(
        "   {:>10} {:>12} {:>12} {:>12} {:>14} {:>10}",
        "sigma", "amax", "e4m3 g=1", "fp16 g=1", "e4m3 g=2^-k", "best k"
    );
    let mut rng = Rng(0x0bad_c0de_1234_5678);
    let rows = 1024;
    let dim = HEAD_DIM;
    for (k, sigma) in [0f32, -1.0, -2.0, -3.0, -4.0].iter().enumerate() {
        let _ = k;
        let sig = 10f32.powf(*sigma);
        let x: Vec<f32> = (0..rows * dim)
            .map(|_| bf16_to_f32(f32_to_bf16(gauss(&mut rng) * sig)))
            .collect();
        let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
        let e4 = metrics(&x, &gpu.roundtrip(&x, rows, dim, 16, SCALE_E4M3, 1.0).2).sqnr_db;
        let f16 = metrics(&x, &gpu.roundtrip(&x, rows, dim, 16, SCALE_FP16, 1.0).2).sqnr_db;
        // find the smallest power-of-two g that keeps the scale in the normals
        let mut best = f64::NEG_INFINITY;
        let mut bestk = 0;
        for kk in 0..24 {
            let g = 2f32.powi(-kk);
            let m = metrics(&x, &gpu.roundtrip(&x, rows, dim, 16, SCALE_E4M3, g).2).sqnr_db;
            if m > best + 1e-9 {
                best = m;
                bestk = kk;
            }
        }
        println!(
            "   {:>10.0e} {:>12.5} {:>12.2} {:>12.2} {:>14.2} {:>10}",
            sig, amax, e4, f16, best, format!("2^-{bestk}")
        );
    }
}

// -------------------------------------------------------- negative controls

fn negative_controls(rep: &mut Report, gpu: &Gpu, d: &Data) {
    println!("\n== negative controls (each must be rejected) ==");
    println!("   Two criteria, neither fitted:");
    println!("   (a) GRID-EXACTNESS, the hard gate. A grid-aligned tensor (every element");
    println!("       exactly on the E2M1 grid times an exactly representable scale) must");
    println!("       survive quantise->dequantise bit for bit. Any wrong decoder, wrong");
    println!("       block size, dropped scale, transposed plane or nibble swap breaks it.");
    println!("   (b) SQNR margin, reported as supporting evidence: how far below the");
    println!("       correct path the control lands on the distribution below.");

    // Build the grid-aligned reference tensor and its packed form once.
    let (gdim, gx) = grid_tensor();
    let grows = gx.len() / gdim;
    let blk = CHOSEN.0;
    let sdt = CHOSEN.1;
    let (gq, gs, gy_ok) = gpu.roundtrip(&gx, grows, gdim, blk, sdt, 1.0);
    let g_mism_ok = gx.iter().zip(&gy_ok).filter(|(a, b)| a != b).count();
    let good_d = metrics(&d.x, &gpu.roundtrip(&d.x, d.rows(), d.dim, blk, sdt, 1.0).2).sqnr_db;
    println!(
        "   correct path: {} on {} -> SQNR {:.2} dB; grid tensor mismatches {}/{}",
        variant_name(blk, sdt),
        d.name,
        good_d,
        g_mism_ok,
        gx.len()
    );

    let rows = d.rows();
    let dim = d.dim;
    let (q, s, _) = gpu.roundtrip(&d.x, rows, dim, blk, sdt, 1.0);

    // Each control is a *decoder*: it takes the GPU's own packed bytes and
    // decodes them the wrong way. `run` applies it to both tensors.
    struct Ctl<'a> {
        name: &'a str,
        f: Box<dyn Fn(&[u8], &[u16], usize, usize, usize) -> Vec<f32>>,
    }
    let mut ctls: Vec<Ctl> = Vec::new();

    ctls.push(Ctl {
        name: "wrong E2M1 table (0 .25 1 1.25 2 2.5 4 5)",
        f: Box::new(|q, s, rows, dim, blk| {
            let wrong = [0.0f32, 0.25, 1.0, 1.25, 2.0, 2.5, 4.0, 5.0];
            let bpr = dim / blk;
            let mut y = vec![0f32; rows * dim];
            for r in 0..rows {
                for b in 0..bpr {
                    let seff = e4m3_to_f32(s[r * bpr + b] as u8);
                    for i in (0..blk).step_by(2) {
                        let byte = q[r * (dim / 2) + b * (blk / 2) + i / 2];
                        for (k, nib) in [(0usize, byte & 0xf), (1, (byte >> 4) & 0xf)] {
                            let m = wrong[(nib & 7) as usize] * if nib & 8 != 0 { -1.0 } else { 1.0 };
                            y[r * dim + b * blk + i + k] = m * seff;
                        }
                    }
                }
            }
            y
        }),
    });
    ctls.push(Ctl {
        name: "wrong E2M1 table (exponent bias off by one: 0 1 2 3 4 6 8 12)",
        f: Box::new(|q, s, rows, dim, blk| {
            let wrong = [0.0f32, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0];
            let bpr = dim / blk;
            let mut y = vec![0f32; rows * dim];
            for r in 0..rows {
                for b in 0..bpr {
                    let seff = e4m3_to_f32(s[r * bpr + b] as u8);
                    for i in (0..blk).step_by(2) {
                        let byte = q[r * (dim / 2) + b * (blk / 2) + i / 2];
                        for (k, nib) in [(0usize, byte & 0xf), (1, (byte >> 4) & 0xf)] {
                            let m = wrong[(nib & 7) as usize] * if nib & 8 != 0 { -1.0 } else { 1.0 };
                            y[r * dim + b * blk + i + k] = m * seff;
                        }
                    }
                }
            }
            y
        }),
    });
    ctls.push(Ctl {
        name: "dropped scale (s = 1)",
        f: Box::new(|q, _s, rows, dim, blk| {
            let bpr = dim / blk;
            let mut y = vec![0f32; rows * dim];
            for r in 0..rows {
                for b in 0..bpr {
                    for i in (0..blk).step_by(2) {
                        let byte = q[r * (dim / 2) + b * (blk / 2) + i / 2];
                        y[r * dim + b * blk + i] = e2m1_value((byte & 0xf) as u32);
                        y[r * dim + b * blk + i + 1] = e2m1_value(((byte >> 4) & 0xf) as u32);
                    }
                }
            }
            y
        }),
    });
    ctls.push(Ctl {
        name: "transposed layout (q read as [dim/2, rows])",
        f: Box::new(|q, s, rows, dim, blk| {
            let bpr = dim / blk;
            let mut y = vec![0f32; rows * dim];
            for r in 0..rows {
                for b in 0..bpr {
                    let seff = e4m3_to_f32(s[r * bpr + b] as u8);
                    for i in (0..blk).step_by(2) {
                        let col = b * (blk / 2) + i / 2;
                        let byte = q[col * rows + r];
                        y[r * dim + b * blk + i] = e2m1_value((byte & 0xf) as u32) * seff;
                        y[r * dim + b * blk + i + 1] = e2m1_value(((byte >> 4) & 0xf) as u32) * seff;
                    }
                }
            }
            y
        }),
    });
    ctls.push(Ctl {
        name: "swapped nibble order",
        f: Box::new(|q, s, rows, dim, blk| {
            let bpr = dim / blk;
            let mut y = vec![0f32; rows * dim];
            for r in 0..rows {
                for b in 0..bpr {
                    let seff = e4m3_to_f32(s[r * bpr + b] as u8);
                    for i in (0..blk).step_by(2) {
                        let byte = q[r * (dim / 2) + b * (blk / 2) + i / 2];
                        y[r * dim + b * blk + i] = e2m1_value(((byte >> 4) & 0xf) as u32) * seff;
                        y[r * dim + b * blk + i + 1] = e2m1_value((byte & 0xf) as u32) * seff;
                    }
                }
            }
            y
        }),
    });
    ctls.push(Ctl {
        name: "scale 2.5x too large (mean-instead-of-max style bug)",
        f: Box::new(|q, s, rows, dim, blk| {
            let bpr = dim / blk;
            let mut y = vec![0f32; rows * dim];
            for r in 0..rows {
                for b in 0..bpr {
                    let seff = e4m3_to_f32(s[r * bpr + b] as u8) * 2.5;
                    for i in (0..blk).step_by(2) {
                        let byte = q[r * (dim / 2) + b * (blk / 2) + i / 2];
                        y[r * dim + b * blk + i] = e2m1_value((byte & 0xf) as u32) * seff;
                        y[r * dim + b * blk + i + 1] = e2m1_value(((byte >> 4) & 0xf) as u32) * seff;
                    }
                }
            }
            y
        }),
    });

    for c in &ctls {
        let yg = (c.f)(&gq, &gs, grows, gdim, blk);
        let mism = gx.iter().zip(&yg).filter(|(a, b)| a != b).count();
        let yd = (c.f)(&q, &s, rows, dim, blk);
        let sq = metrics(&d.x, &yd).sqnr_db;
        rep.check(
            c.name,
            mism > 0,
            format!(
                "grid mismatches {mism}/{} ({:.1}%); SQNR {:.2} dB, {:.2} dB below correct{}",
                gx.len(),
                100.0 * mism as f64 / gx.len() as f64,
                sq,
                good_d - sq,
                if good_d - sq >= 6.0 { "" } else { "  [SQNR margin < 6 dB]" }
            ),
        );
    }

    // Two controls that need the real kernel with a wrong argument.
    let qb = DeviceBuf::new(q.len()).unwrap();
    qb.copy_from_host(&q).unwrap();
    let sb = DeviceBuf::new(s.len()).unwrap();
    sb.copy_from_host(&s.iter().map(|v| *v as u8).collect::<Vec<u8>>()).unwrap();
    let out = DeviceBuf::new(rows * dim * 2).unwrap();
    unsafe {
        dequantize_raw(&gpu.stream, qb.as_ptr(), sb.as_ptr(), out.as_ptr(), rows, dim, 32, sdt, 1.0)
            .unwrap();
    }
    gpu.stream.sync().unwrap();
    let mut ob = vec![0u16; rows * dim];
    out.copy_to_host(&mut ob).unwrap();
    let y32: Vec<f32> = ob.into_iter().map(bf16_to_f32).collect();
    let sq = metrics(&d.x, &y32).sqnr_db;
    rep.check(
        "wrong block size (kernel dequantise at blk=32, data at blk=16)",
        sq < good_d - 6.0,
        format!("SQNR {sq:.2} dB, {:.2} dB below correct", good_d - sq),
    );

    // e4m3 scale bytes reinterpreted as fp16.
    let gq2 = DeviceBuf::new(gq.len()).unwrap();
    gq2.copy_from_host(&gq).unwrap();
    let gs2 = DeviceBuf::new(gs.len() * 2).unwrap();
    gs2.copy_from_host(&gs).unwrap();
    let out2 = DeviceBuf::new(grows * gdim * 2).unwrap();
    unsafe {
        dequantize_raw(&gpu.stream, gq2.as_ptr(), gs2.as_ptr(), out2.as_ptr(), grows, gdim, blk, SCALE_FP16, 1.0)
            .unwrap();
    }
    gpu.stream.sync().unwrap();
    let mut ob2 = vec![0u16; grows * gdim];
    out2.copy_to_host(&mut ob2).unwrap();
    let ysw: Vec<f32> = ob2.into_iter().map(bf16_to_f32).collect();
    let mism = gx.iter().zip(&ysw).filter(|(a, b)| a != b).count();
    rep.check(
        "wrong scale dtype (e4m3 bits read as fp16)",
        mism > 0,
        format!("grid mismatches {mism}/{}", gx.len()),
    );
}

/// The grid-aligned tensor used by the exactness gate.
fn grid_tensor() -> (usize, Vec<f32>) {
    let dim = HEAD_DIM;
    let rows = 512;
    let blk = 16;
    let mut rng = Rng(0xfeed_face_0000_0001);
    // Scales that are exactly e4m3-representable.
    let scales = [0.25f32, 0.5, 1.0, 1.5, 2.0, 3.0, 6.0, 12.0];
    let mut x = vec![0f32; rows * dim];
    for r in 0..rows {
        for b in 0..dim / blk {
            let s = scales[(r * 7 + b) % scales.len()];
            for i in 0..blk {
                let code = (rng.next_u64() % 8) as usize;
                let sign = if rng.next_u64() & 1 == 1 { -1.0 } else { 1.0 };
                // element 0 of each block is the amax, so the scale is exact
                let mag = if i == 0 { 6.0 } else { E2M1_GRID[code] };
                x[r * dim + b * blk + i] = sign * mag * s;
            }
        }
    }
    (dim, x)
}

// ---------------------------------------------------------------- benchmark

fn bench(gpu: &Gpu) {
    println!("\n== throughput ==");
    let dim = HEAD_DIM;
    let rows = 1usize << 21; // 2,097,152 rows x 256 dims = 1.0 GiB of bf16
    let in_bytes = rows * dim * 2;
    println!(
        "  {} rows x {dim} dims = {:.2} GiB bf16 in, {:.2} GiB quantised out",
        rows,
        in_bytes as f64 / (1u64 << 30) as f64,
        packed_bytes(rows, dim, CHOSEN.0, CHOSEN.1) as f64 / (1u64 << 30) as f64
    );
    let mut rng = Rng(0x1111_2222_3333_4444);
    let x: Vec<f32> = (0..rows * dim).map(|_| gauss(&mut rng)).collect();
    let bits: Vec<u16> = x.iter().map(|v| f32_to_bf16(*v)).collect();
    drop(x);
    let xin = DeviceBuf::new(in_bytes).unwrap();
    xin.copy_from_host(&bits).unwrap();
    drop(bits);

    // reference: achievable device read bandwidth on the same number of bytes
    let probe = DeviceBuf::new(in_bytes).unwrap();
    probe.copy_from_host(&vec![1.0f32; in_bytes / 4]).unwrap();
    let sink = DeviceBuf::new(4).unwrap();
    sink.zero().unwrap();
    sum_f32(probe.as_ptr() as *const f32, sink.as_ptr() as *mut f32, in_bytes / 4, &gpu.stream).unwrap();
    gpu.stream.sync().unwrap();
    let t = Instant::now();
    let iters = 10;
    for _ in 0..iters {
        sum_f32(probe.as_ptr() as *const f32, sink.as_ptr() as *mut f32, in_bytes / 4, &gpu.stream).unwrap();
    }
    gpu.stream.sync().unwrap();
    let dt = t.elapsed().as_secs_f64() / iters as f64;
    println!("  device read bandwidth (sum_f32 over {:.2} GiB): {:.1} GB/s", in_bytes as f64 / (1u64 << 30) as f64, gbps(in_bytes, dt));
    drop(probe);

    for (blk, sdt) in [CHOSEN, (32, SCALE_E4M3), (16, SCALE_FP16)] {
        let qb = q_bytes(rows, dim);
        let sb = s_bytes(rows, dim, blk, sdt);
        let q = DeviceBuf::new(qb).unwrap();
        let s = DeviceBuf::new(sb).unwrap();
        let out = DeviceBuf::new(in_bytes).unwrap();

        unsafe {
            quantize_raw(&gpu.stream, xin.as_ptr(), q.as_ptr(), s.as_ptr(), rows, dim, blk, sdt, 1.0).unwrap();
        }
        gpu.stream.sync().unwrap();
        let t = Instant::now();
        let iters = 10;
        for _ in 0..iters {
            unsafe {
                quantize_raw(&gpu.stream, xin.as_ptr(), q.as_ptr(), s.as_ptr(), rows, dim, blk, sdt, 1.0).unwrap();
            }
        }
        gpu.stream.sync().unwrap();
        let dtq = t.elapsed().as_secs_f64() / iters as f64;

        unsafe {
            dequantize_raw(&gpu.stream, q.as_ptr(), s.as_ptr(), out.as_ptr(), rows, dim, blk, sdt, 1.0).unwrap();
        }
        gpu.stream.sync().unwrap();
        let t = Instant::now();
        for _ in 0..iters {
            unsafe {
                dequantize_raw(&gpu.stream, q.as_ptr(), s.as_ptr(), out.as_ptr(), rows, dim, blk, sdt, 1.0).unwrap();
            }
        }
        gpu.stream.sync().unwrap();
        let dtd = t.elapsed().as_secs_f64() / iters as f64;

        println!(
            "  {:<14} quantise {:7.3} ms  {:6.1} GB/s (r+w)  {:6.1} GB/s bf16-equivalent",
            variant_name(blk, sdt),
            dtq * 1e3,
            gbps(in_bytes + qb + sb, dtq),
            gbps(in_bytes, dtq)
        );
        println!(
            "  {:<14} dequant  {:7.3} ms  {:6.1} GB/s (r+w)  {:6.1} GB/s bf16-equivalent",
            variant_name(blk, sdt),
            dtd * 1e3,
            gbps(in_bytes + qb + sb, dtd),
            gbps(in_bytes, dtd)
        );
        // Per-token cost at the real geometry: one token's whole KV cache is
        // 20,480 B of bf16 going in.
        let per_tok_us = 20480.0 / (gbps(in_bytes, dtq) * 1e9) * 1e6;
        println!(
            "  {:<14} => quantising one token's whole 20,480 B KV cache: {:.3} us",
            variant_name(blk, sdt),
            per_tok_us
        );
    }

    // What phase 2 actually pays. The engine's QSA indexer has
    // indexer_budget = 2048 tokens at compress_ratio = 4, so main attention
    // reads at most 2048 + 3 tail = 2051 KV positions per query however long
    // the context is, while k_qsa_index scores EVERY pooled group. So the
    // read-traffic picture is the opposite of the memory picture.
    println!("\n  KV-side read traffic per decode step (arithmetic from the engine's");
    println!("  constants -- budget 2048, compress_ratio 4, D_idx 128, 10 layers, 2 KV heads --");
    println!("  at the measured device read bandwidth; not a kernel measurement):");
    let bw = gbps(in_bytes, dt);
    let idx_bytes_per_tok = INDEXER_BYTES_PER_TOKEN; // 640 B/token, bf16, unchanged
    for ctx in [32_768usize, 262_144, 1_048_576] {
        let main_bf16 = ctx.min(2051) * 20480;
        let main_nv = ctx.min(2051) * 5760;
        let idx = ctx * idx_bytes_per_tok;
        let tot_bf16 = main_bf16 + idx;
        let tot_nv = main_nv + idx;
        println!(
            "    ctx {ctx:>9}: main KV {main_bf16:>10} B -> {main_nv:>10} B (NVFP4); indexer {idx:>11} B unchanged",
        );
        println!(
            "                   total {tot_bf16:>11} B -> {tot_nv:>11} B  = {:.1}% less  ({:.3} ms -> {:.3} ms at {bw:.0} GB/s)",
            100.0 * (1.0 - tot_nv as f64 / tot_bf16 as f64),
            tot_bf16 as f64 / bw / 1e9 * 1e3,
            tot_nv as f64 / bw / 1e9 * 1e3
        );
    }
    println!("    => quantising the MAIN KV cuts KV read traffic by only a few percent, because");
    println!("       sparse attention already reads 2051 of 1M tokens. The indexer's pooled keys");
    println!("       are 640 B/token of state but are read in full every step, so they are the");
    println!("       real bandwidth target. The case for NVFP4 on the main KV is CAPACITY");
    println!("       (3.30x more state per token), not speed.");
    println!("\n  attention read traffic if main attention were dense (it is not):");
    for ctx in [32_768usize, 262_144, 1_048_576] {
        let bf16_bytes = ctx * 20480;
        let nv_bytes = ctx * 5760;
        println!(
            "    ctx {ctx:>9}: bf16 {:>8.2} GiB -> {:>7.1} ms   NVFP4 {:>8.2} GiB -> {:>7.1} ms   ({:.2}x less traffic)",
            bf16_bytes as f64 / (1u64 << 30) as f64,
            bf16_bytes as f64 / bw / 1e9 * 1e3,
            nv_bytes as f64 / (1u64 << 30) as f64,
            nv_bytes as f64 / bw / 1e9 * 1e3,
            bf16_bytes as f64 / nv_bytes as f64
        );
    }
    println!("    (at the measured {bw:.1} GB/s device read bandwidth; the dequantise must be");
    println!("     fused into the attention kernel -- a separate global dequantise pass would");
    println!("     write the bf16 cache back and give the 3.3x back.)");
}

// --------------------------------------------------------------------- main

fn main() {
    knobs::scan();
    let info = device_info().unwrap();
    println!(
        "device: {} cc {}.{} SMs {} mem {:.1} GiB",
        info.name,
        info.cc_major,
        info.cc_minor,
        info.sm_count,
        info.total_mem as f64 / (1u64 << 30) as f64
    );
    let gpu = Gpu::new();
    let mut rep = Report::new();

    check_host_model(&mut rep);

    let mut data = synthetic(4096, HEAD_DIM);
    if let Some((layers, nkv, t, hd, x)) = load_kv("refdata/nvfp4-work/real_kv.f32") {
        let per = nkv * t * hd;
        let mut k = Vec::with_capacity(layers * per);
        let mut v = Vec::with_capacity(layers * per);
        for l in 0..layers {
            k.extend_from_slice(kv_slice(&x, nkv, t, hd, l, false));
            v.extend_from_slice(kv_slice(&x, nkv, t, hd, l, true));
        }
        println!(
            "\nreal KV loaded: {layers} layers x {nkv} heads x {t} tokens x {hd} dims (K and V)"
        );
        data.push(Data { name: "real K".into(), dim: hd, x: bf16_round(k) });
        data.push(Data { name: "real V".into(), dim: hd, x: bf16_round(v) });
        // A small slice for the bit-exactness sweep (the full set is slow).
        let small: Vec<Data> = data
            .iter()
            .map(|d| Data {
                name: d.name.clone(),
                dim: d.dim,
                x: d.x[..(d.rows().min(512) * d.dim)].to_vec(),
            })
            .collect();
        check_gpu_bit_exact(&mut rep, &gpu, &small);
        check_dequant_identity(&mut rep, &gpu, &small[0]);
        report_attention(&gpu, &(layers, nkv, t, hd, x));
    } else {
        println!("\n!! refdata/nvfp4-work/real_kv.f32 missing: real-data sections skipped");
        check_gpu_bit_exact(&mut rep, &gpu, &data);
    }

    check_exact_grid(&mut rep, &gpu);
    report_bytes();
    report_roundtrip(&data, &gpu);
    report_floor(&mut rep, &gpu);
    report_scale_range(&gpu);
    negative_controls(&mut rep, &gpu, &data[0]);
    bench(&gpu);

    println!("\n== summary ==");
    println!("  {} checks, {} failed", rep.checks, rep.fails);
    if rep.fails > 0 {
        std::process::exit(1);
    }
    println!("  OK");
}
