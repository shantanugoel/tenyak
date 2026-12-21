//! CPU-reference check of the NemoChonk draft-head and MXFP4 prefill expert
//! kernels: quantise, score, top-k (ties to lowest id), exact rescore and the
//! packed-e2m1 expert GEMM, with row independence and deliberate-fault controls.

use std::ffi::c_void;

use tenyak_cuda::nemochonk::{
    attention_prefill, expert_w1_mxfp4, expert_w2_mxfp4, fp8_prefill_gemm, head_quantize,
    head_rescore, head_score, head_topk,
};
use tenyak_cuda::nvfp4::{e2m1_value, e4m3_to_f32, f32_to_e4m3};
use tenyak_cuda::testutil::to_bf16;
use tenyak_cuda::{bf16_to_f32, f32_to_bf16, DeviceBuf, Stream};

const H: usize = 128;
const VOCAB: usize = 300;
const ROWS: usize = 3;
const K: usize = 64;
const CHUNKS: usize = 64;

fn val(i: usize) -> f32 {
    let x = (i as u64)
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((x >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    (u * 2.0 - 1.0) * 0.75
}

fn f32_bits_eq(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.to_bits() == y.to_bits())
}

fn rel_l2(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    let (mut e, mut n) = (0.0f64, 0.0f64);
    for (&a, &b) in got.iter().zip(want) {
        e += (f64::from(a) - f64::from(b)).powi(2);
        n += f64::from(b).powi(2);
    }
    if n == 0.0 {
        e.sqrt()
    } else {
        (e / n).sqrt()
    }
}

/// Top-k at the real vocabulary sizes: full 64-chunk splits (2,048 and 4,096
/// columns per chunk), ties inside and across chunks, >64 maxima in one chunk
/// and duplicated maxima.  Runs only the top-k kernels; the logits are built
/// here so the reference is computed without a GPU score pass.
fn large_topk_case(stream: &Stream, cols: usize, rows: usize, one_pat: usize) -> bool {
    const CHUNKS: usize = 64;
    let per = cols / CHUNKS;
    let mut logits = vec![0f32; rows * cols];
    for r in 0..rows {
        let pat = if rows == 1 { one_pat } else { r % 2 };
        let row = &mut logits[r * cols..(r + 1) * cols];
        let mut s = 0x9e37_79b9_7f4a_7c15u64 ^ (r as u64).wrapping_mul(0x2545_f491_4f6c_dd1d);
        for v in row.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = (((s >> 40) as u32) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
        }
        if pat == 0 {
            for &p in &[5usize, per * 7 + 3, cols - 9] {
                row[p] = 10.0;
            }
            let c2 = 2 * per;
            for &d in &[1usize, 5, 9, 13, 17] {
                row[c2 + d] = 7.0;
            }
            for (i, &ch) in [4usize, 9, 12, 30, 50, 62].iter().enumerate() {
                row[ch * per + 10 + i * 3] = 6.0;
            }
        } else {
            for &p in &[20 * per + 7, 40 * per + 11] {
                row[p] = 10.0;
            }
            let c7 = 7 * per;
            for i in 0..73usize {
                row[c7 + i * 3] = 9.0;
            }
        }
    }
    let logits_buf = DeviceBuf::new(rows * cols * 4).unwrap();
    logits_buf.copy_from_host(&logits).unwrap();
    let part_v = DeviceBuf::new(rows * CHUNKS * K * 4).unwrap();
    let part_i = DeviceBuf::new(rows * CHUNKS * K * 4).unwrap();
    let part_m = DeviceBuf::new(rows * CHUNKS * 4).unwrap();
    let part_s = DeviceBuf::new(rows * CHUNKS * 4).unwrap();
    let cand_i = DeviceBuf::new(rows * K * 4).unwrap();
    let cand_v = DeviceBuf::new(rows * K * 4).unwrap();
    let sm_m = DeviceBuf::new(rows * 4).unwrap();
    let sm_s = DeviceBuf::new(rows * 4).unwrap();
    head_topk(
        stream,
        logits_buf.as_ptr().cast(),
        part_v.as_ptr().cast(),
        part_i.as_ptr().cast(),
        part_m.as_ptr().cast(),
        part_s.as_ptr().cast(),
        cand_i.as_ptr().cast(),
        cand_v.as_ptr().cast(),
        sm_m.as_ptr().cast(),
        sm_s.as_ptr().cast(),
        rows,
        cols,
    )
    .unwrap();
    stream.sync().unwrap();
    let mut got_i = vec![0i32; rows * K];
    cand_i.copy_to_host(&mut got_i).unwrap();
    let mut got_v = vec![0f32; rows * K];
    cand_v.copy_to_host(&mut got_v).unwrap();
    let mut ok = true;
    for r in 0..rows {
        let row = &logits[r * cols..(r + 1) * cols];
        let mut all: Vec<(f32, i32)> = row.iter().enumerate().map(|(i, &v)| (v, i as i32)).collect();
        all.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        for j in 0..K {
            let (wv, wi) = all[j];
            let gi = got_i[r * K + j];
            let gv = got_v[r * K + j];
            if gi != wi || gv.to_bits() != wv.to_bits() {
                println!(
                    "nemoheadcheck large topk cols {cols} rows {rows} pattern {} row {r} slot {j}: got {gi} {gv} want {wi} {wv}",
                    if rows == 1 { one_pat } else { r % 2 }
                );
                ok = false;
                break;
            }
        }
    }
    ok
}


fn e8m0_from_amax(amax: f32) -> u8 {
    let bits = (amax * (1.0 / 448.0)).to_bits();
    let exponent = (bits >> 23) & 0xff;
    let mantissa = bits & 0x7f_ffff;
    let round_up = mantissa != 0 && (exponent != 0 || mantissa > 0x40_0000);
    (exponent + u32::from(round_up)).min(254) as u8
}

fn inv_e8m0(e: u8) -> f32 {
    if e == 0 {
        0.0
    } else {
        f32::from_bits((254u32 - u32::from(e)) << 23)
    }
}

fn scale_e8m0(e: u8) -> f32 {
    if e == 0 {
        0.0
    } else {
        f32::from_bits(u32::from(e) << 23)
    }
}

fn quantize32(vals: &[f32]) -> ([u8; 32], u8) {
    let mut amax = 0f32;
    for &v in vals {
        amax = amax.max(v.abs());
    }
    let e = e8m0_from_amax(amax);
    let inv = inv_e8m0(e);
    let mut q = [0u8; 32];
    for i in 0..32 {
        let v = (vals[i] * inv).clamp(-448.0, 448.0);
        q[i] = f32_to_e4m3(v);
    }
    (q, e)
}

/// splitmix-style host generator, returning one of the exact E4M3 values.
fn exact_e4m3(i: usize) -> u8 {
    const POS: [u8; 8] = [0x00, 0x30, 0x34, 0x38, 0x3c, 0x40, 0x44, 0x48];
    let x = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15).rotate_left(17);
    let code = POS[(x as usize >> 8) & 7];
    if (x >> 5) & 1 != 0 {
        code | 0x80
    } else {
        code
    }
}

fn check_expert_prefill(stream: &Stream) -> bool {
    const E: usize = 4;
    const TOK: usize = 8;
    const K: usize = 768; // w1 input width, 24 MXFP8 blocks
    const N1: usize = 256; // w1 output width; 2 weight-column blocks of 128
    const N2: usize = 128; // w2 output width
    const K32: usize = K / 32;
    const K2: usize = N1; // w2 input width
    const K32_2: usize = K2 / 32;
    // Covers multiple token-row chunks (300 > RN=128), a zero-row expert, a
    // short expert and a one-row expert, and both weight-column blocks of w1.
    let counts = [300usize, 0, 4, 1];
    let mut offsets = [0usize; E];
    let mut pairs = 0usize;
    for e in 0..E {
        offsets[e] = pairs;
        pairs += counts[e];
    }
    let pair_token: Vec<i32> = (0..pairs).map(|p| ((p * 7 + 3) % TOK) as i32).collect();
    let counts_i32: Vec<i32> = counts.iter().map(|&c| c as i32).collect();
    let offsets_i32: Vec<i32> = offsets.iter().map(|&o| o as i32).collect();
    let mut w1 = Vec::new();
    let mut s1 = Vec::new();
    let mut w2 = Vec::new();
    let mut s2 = Vec::new();
    let mut wbufs = Vec::new();
    for e in 0..E {
        let mut a = vec![0u8; N1 * (K / 2)];
        for (i, b) in a.iter_mut().enumerate() {
            let x = (i as u64)
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add((e as u64 + 1) * 0xbf58_476d_1ce4_e5b9);
            let lo = ((x >> 32) & 0xf) as u8;
            let hi = ((x >> 36) & 0xf) as u8;
            *b = lo | (hi << 4);
        }
        let mut as_ = vec![127u8; N1 * K32];
        for (i, v) in as_.iter_mut().enumerate() {
            *v = match (i + e) % 3 {
                0 => 126,
                1 => 127,
                _ => 128,
            };
        }
        let mut b = vec![0u8; N2 * (K2 / 2)];
        for (i, byte) in b.iter_mut().enumerate() {
            let x = (i as u64)
                .wrapping_mul(0x94d0_49bb_1331_11eb)
                .wrapping_add((e as u64 + 17) * 0xbf58_476d_1ce4_e5b9);
            let lo = ((x >> 32) & 0xf) as u8;
            let hi = ((x >> 36) & 0xf) as u8;
            *byte = lo | (hi << 4);
        }
        let mut bs = vec![127u8; N2 * K32_2];
        for (i, v) in bs.iter_mut().enumerate() {
            *v = match (i + 2 * e) % 3 {
                0 => 127,
                1 => 128,
                _ => 126,
            };
        }
        let bw1 = DeviceBuf::new(a.len().max(256)).unwrap();
        bw1.copy_from_host(&a).unwrap();
        let bs1 = DeviceBuf::new(as_.len().max(256)).unwrap();
        bs1.copy_from_host(&as_).unwrap();
        let bw2 = DeviceBuf::new(b.len().max(256)).unwrap();
        bw2.copy_from_host(&b).unwrap();
        let bs2 = DeviceBuf::new(bs.len().max(256)).unwrap();
        bs2.copy_from_host(&bs).unwrap();
        w1.push(a);
        s1.push(as_);
        w2.push(b);
        s2.push(bs);
        wbufs.push((bw1, bs1, bw2, bs2));
    }
    let mut ptr_vals = Vec::with_capacity(E * 4);
    for (bw1, bs1, bw2, bs2) in &wbufs {
        ptr_vals.push(bw1.as_ptr() as usize as u64);
        ptr_vals.push(bs1.as_ptr() as usize as u64);
        ptr_vals.push(bw2.as_ptr() as usize as u64);
        ptr_vals.push(bs2.as_ptr() as usize as u64);
    }
    let table = DeviceBuf::new(E * 4 * 8).unwrap();
    table.copy_from_host(&ptr_vals).unwrap();

    let xq_host: Vec<u8> = (0..TOK * K).map(exact_e4m3).collect();
    let xs_host = vec![122u8; TOK * K32];
    let xq = DeviceBuf::new(xq_host.len()).unwrap();
    xq.copy_from_host(&xq_host).unwrap();
    let xs = DeviceBuf::new(xs_host.len()).unwrap();
    xs.copy_from_host(&xs_host).unwrap();
    let offset_buf = DeviceBuf::new(E * 4).unwrap();
    offset_buf.copy_from_host(&offsets_i32).unwrap();
    let count_buf = DeviceBuf::new(E * 4).unwrap();
    count_buf.copy_from_host(&counts_i32).unwrap();
    let pair_buf = DeviceBuf::new(pairs * 4).unwrap();
    pair_buf.copy_from_host(&pair_token).unwrap();

    // ---- CPU reference for w1: rows -> clamped_relu2 -> MXFP8 quantise
    let mut raw1 = vec![0f32; pairs * N1];
    for e in 0..E {
        for j in 0..counts[e] {
            let p = offsets[e] + j;
            let tok = pair_token[p] as usize;
            for n in 0..N1 {
                let mut acc = 0f32;
                for kb in 0..K32 {
                    let mut sum = 0f32;
                    for x in 0..32 {
                        let k = kb * 32 + x;
                        let byte = w1[e][n * (K / 2) + k / 2];
                        let code = if k % 2 == 0 { byte & 0xf } else { byte >> 4 };
                        let w = e2m1_value(u32::from(code));
                        let a = e4m3_to_f32(xq_host[tok * K + k]);
                        sum += w * a;
                    }
                    let sc = scale_e8m0(s1[e][n * K32 + kb]) * scale_e8m0(xs_host[tok * K32 + kb]);
                    acc += sum * sc;
                }
                raw1[p * N1 + n] = {
                    let c = 16.0 * (acc / 16.0).tanh();
                    let r = c.max(0.0);
                    r * r
                };
            }
        }
    }
    let mut q1_ref = vec![0u8; pairs * N1];
    let mut sq1_ref = vec![0u8; pairs * K32_2]; // N1/32 blocks
    for p in 0..pairs {
        for b in 0..N1 / 32 {
            let vals = &raw1[p * N1 + b * 32..p * N1 + (b + 1) * 32];
            let (q, e) = quantize32(vals);
            q1_ref[p * N1 + b * 32..p * N1 + (b + 1) * 32].copy_from_slice(&q);
            sq1_ref[p * (N1 / 32) + b] = e;
        }
    }
    let mid_q = DeviceBuf::new(pairs * N1).unwrap();
    let mid_s = DeviceBuf::new(pairs * (N1 / 32)).unwrap();
    expert_w1_mxfp4(
        stream,
        xq.as_ptr(),
        xs.as_ptr(),
        table.as_ptr(),
        offset_buf.as_ptr() as *const i32,
        count_buf.as_ptr() as *const i32,
        pair_buf.as_ptr() as *const i32,
        mid_q.as_ptr(),
        mid_s.as_ptr(),
        N1,
        K,
        E,
    )
    .unwrap();
    stream.sync().unwrap();
    let mut q1_got = vec![0u8; pairs * N1];
    mid_q.copy_to_host(&mut q1_got).unwrap();
    let mut sq1_got = vec![0u8; pairs * (N1 / 32)];
    mid_s.copy_to_host(&mut sq1_got).unwrap();
    let mut qbad = 0usize;
    let mut sbad = 0usize;
    let (mut e2, mut n2) = (0f64, 0f64);
    for p in 0..pairs {
        for b in 0..N1 / 32 {
            let eg = sq1_got[p * (N1 / 32) + b];
            let er = sq1_ref[p * (N1 / 32) + b];
            if eg != er {
                sbad += 1;
            }
            let sg = scale_e8m0(eg);
            let sr = scale_e8m0(er);
            for i in 0..32 {
                let idx = p * N1 + b * 32 + i;
                if q1_got[idx] != q1_ref[idx] {
                    qbad += 1;
                }
                let vg = f64::from(e4m3_to_f32(q1_got[idx]) * sg);
                let vr = f64::from(e4m3_to_f32(q1_ref[idx]) * sr);
                e2 += (vg - vr).powi(2);
                n2 += vr.powi(2);
            }
        }
    }
    let rel = if n2 > 0.0 { (e2 / n2).sqrt() } else { e2.sqrt() };
    let w1_ok = rel <= 1e-3;
    println!(
        "nemoheadcheck expert w1 (e2m1 expanded to e4m3 vs CPU ref): q bytes {qbad}/{} scales {sbad}/{} rel L2 {rel:.3e} <= 1e-3: {}",
        pairs * N1,
        pairs * (N1 / 32),
        if w1_ok { "PASS" } else { "FAIL" }
    );

    // ---- CPU reference for w2 using the device w1 output as its input
    let mut raw2 = vec![0f32; pairs * N2];
    let mut mid_deq = vec![0f32; pairs * N1];
    for p in 0..pairs {
        for n in 0..N1 {
            let e = sq1_got[p * (N1 / 32) + n / 32];
            mid_deq[p * N1 + n] = e4m3_to_f32(q1_got[p * N1 + n]) * scale_e8m0(e);
        }
    }
    for e in 0..E {
        for j in 0..counts[e] {
            let p = offsets[e] + j;
            for n in 0..N2 {
                let mut acc = 0f32;
                for kb in 0..K32_2 {
                    let mut sum = 0f32;
                    for x in 0..32 {
                        let k = kb * 32 + x;
                        let byte = w2[e][n * (K2 / 2) + k / 2];
                        let code = if k % 2 == 0 { byte & 0xf } else { byte >> 4 };
                        let w = e2m1_value(u32::from(code));
                        let a = mid_deq[p * N1 + k];
                        sum += w * a;
                    }
                    // mid_deq already carries the activation block scale;
                    // multiply only the weight block scale here.
                    let sc = scale_e8m0(s2[e][n * K32_2 + kb]);
                    acc += sum * sc;
                }
                raw2[p * N2 + n] = acc;
            }
        }
    }
    let out2 = DeviceBuf::new(pairs * N2 * 4).unwrap();
    expert_w2_mxfp4(
        stream,
        mid_q.as_ptr(),
        mid_s.as_ptr(),
        table.as_ptr(),
        offset_buf.as_ptr() as *const i32,
        count_buf.as_ptr() as *const i32,
        out2.as_ptr() as *mut f32,
        N2,
        N1,
        E,
    )
    .unwrap();
    stream.sync().unwrap();
    let mut got2 = vec![0f32; pairs * N2];
    out2.copy_to_host(&mut got2).unwrap();
    let rel2 = rel_l2(&got2, &raw2);
    let w2_ok = rel2 <= 1e-5;
    println!(
        "nemoheadcheck expert w2 (e2m1 expanded to e4m3 vs CPU ref): rel L2 {rel2:.3e} <= 1e-5: {}",
        if w2_ok { "PASS" } else { "FAIL" }
    );

    // ---- deliberate faults: flip one packed weight nibble in expert 0 w1,
    // and one packed intermediate byte in w2's input.
    let mut w1_bad = w1.clone();
    for b in &mut w1_bad[0][..K / 2] {
        *b ^= 0x88; // negate every weight of output row 0
    }
    let bw1_bad = DeviceBuf::new(w1_bad[0].len()).unwrap();
    bw1_bad.copy_from_host(&w1_bad[0]).unwrap();
    let mut ptr_bad = ptr_vals.clone();
    ptr_bad[0] = bw1_bad.as_ptr() as usize as u64;
    let table_bad = DeviceBuf::new(E * 4 * 8).unwrap();
    table_bad.copy_from_host(&ptr_bad).unwrap();
    let mid_q_bad = DeviceBuf::new(pairs * N1).unwrap();
    let mid_s_bad = DeviceBuf::new(pairs * (N1 / 32)).unwrap();
    expert_w1_mxfp4(
        stream,
        xq.as_ptr(),
        xs.as_ptr(),
        table_bad.as_ptr(),
        offset_buf.as_ptr() as *const i32,
        count_buf.as_ptr() as *const i32,
        pair_buf.as_ptr() as *const i32,
        mid_q_bad.as_ptr(),
        mid_s_bad.as_ptr(),
        N1,
        K,
        E,
    )
    .unwrap();
    stream.sync().unwrap();
    let mut q1_bad = vec![0u8; pairs * N1];
    mid_q_bad.copy_to_host(&mut q1_bad).unwrap();
    let mut f1 = 0usize;
    for i in 0..q1_got.len() {
        if q1_got[i] != q1_bad[i] {
            f1 += 1;
        }
    }
    let caught1 = f1 > 0;
    println!(
        "nemoheadcheck expert deliberate fault (negated packed w1 row): {f1} output bytes differ: {}",
        if caught1 { "DETECTED" } else { "MISSED" }
    );

    let mut q1_fault = q1_got.clone();
    for i in 0..32 {
        q1_fault[i] = 0x7e; // saturate the first block of pair 0 to the largest finite E4M3 value
    }
    let mid_q_fault = DeviceBuf::new(pairs * N1).unwrap();
    mid_q_fault.copy_from_host(&q1_fault).unwrap();
    let out2_fault = DeviceBuf::new(pairs * N2 * 4).unwrap();
    expert_w2_mxfp4(
        stream,
        mid_q_fault.as_ptr(),
        mid_s.as_ptr(),
        table.as_ptr(),
        offset_buf.as_ptr() as *const i32,
        count_buf.as_ptr() as *const i32,
        out2_fault.as_ptr() as *mut f32,
        N2,
        N1,
        E,
    )
    .unwrap();
    stream.sync().unwrap();
    let mut got2_fault = vec![0f32; pairs * N2];
    out2_fault.copy_to_host(&mut got2_fault).unwrap();
    let delta2 = rel_l2(&got2_fault, &got2);
    let caught2 = delta2.is_finite() && delta2 > 1e-3;
    println!(
        "nemoheadcheck expert deliberate fault (flipped mid_q byte): rel L2 {delta2:.3e} > 1e-3: {}",
        if caught2 { "DETECTED" } else { "MISSED" }
    );
    w1_ok && w2_ok && caught1 && caught2
}

fn check_dense_prefill(stream: &Stream) -> bool {
    const M: usize = 5;
    const K: usize = 128;
    const K32: usize = K / 32;
    let mut ok = true;
    for &(n, fault_row) in &[(192usize, 64usize), (8192usize, 8191usize)] {
        let xq_host: Vec<u8> = (0..M * K).map(|i| exact_e4m3(i + 17)).collect();
        let xs_host: Vec<u8> = (0..M * K32)
            .map(|i| [126u8, 127, 125][i % 3])
            .collect();
        let wq_host: Vec<u8> = (0..n * K).map(|i| exact_e4m3(i * 3 + 5)).collect();
        let ws_host: Vec<u8> = (0..n * K32)
            .map(|i| [127u8, 126, 128][i % 3])
            .collect();
        let xq = DeviceBuf::new(xq_host.len()).unwrap();
        xq.copy_from_host(&xq_host).unwrap();
        let xs = DeviceBuf::new(xs_host.len()).unwrap();
        xs.copy_from_host(&xs_host).unwrap();
        let wq = DeviceBuf::new(wq_host.len()).unwrap();
        wq.copy_from_host(&wq_host).unwrap();
        let ws = DeviceBuf::new(ws_host.len()).unwrap();
        ws.copy_from_host(&ws_host).unwrap();
        let out = DeviceBuf::new(M * n * 2).unwrap();
        fp8_prefill_gemm(
            stream,
            xq.as_ptr(),
            xs.as_ptr(),
            wq.as_ptr(),
            ws.as_ptr(),
            out.as_ptr(),
            M,
            n,
            K,
        )
        .unwrap();
        stream.sync().unwrap();
        let mut got = vec![0u16; M * n];
        out.copy_to_host(&mut got).unwrap();

        // CPU reference: 32-wide block sums in K order, scaled per block.
        let mut want = vec![0f32; M * n];
        for r in 0..M {
            for c in 0..n {
                let mut acc = 0f32;
                for kb in 0..K32 {
                    let mut sum = 0f32;
                    for x in 0..32 {
                        let k = kb * 32 + x;
                        let a = e4m3_to_f32(xq_host[r * K + k]);
                        let w = e4m3_to_f32(wq_host[c * K + k]);
                        sum += a * w;
                    }
                    let sx = scale_e8m0(xs_host[r * K32 + kb]);
                    let sw = scale_e8m0(ws_host[c * K32 + kb]);
                    acc += sum * (sx * sw);
                }
                want[r * n + c] = acc;
            }
        }
        let got_f: Vec<f32> = got.iter().map(|&b| bf16_to_f32(b)).collect();
        let rel = rel_l2(&got_f, &want);
        let branch = if n >= 8192 { "tall" } else { "wide" };
        let passed = rel.is_finite() && rel <= 1e-2;
        println!(
            "nemoheadcheck dense prefill {branch} tile (M={M} N={n} K={K} vs CPU ref): rel L2 {rel:.3e} <= 1e-2: {}",
            if passed { "PASS" } else { "FAIL" }
        );
        ok &= passed;

        let mut ws_bad = ws_host.clone();
        ws_bad[fault_row * K32 + 1] = 120;
        let ws_fault = DeviceBuf::new(ws_bad.len()).unwrap();
        ws_fault.copy_from_host(&ws_bad).unwrap();
        let out_fault = DeviceBuf::new(M * n * 2).unwrap();
        fp8_prefill_gemm(
            stream,
            xq.as_ptr(),
            xs.as_ptr(),
            wq.as_ptr(),
            ws_fault.as_ptr(),
            out_fault.as_ptr(),
            M,
            n,
            K,
        )
        .unwrap();
        stream.sync().unwrap();
        let mut got_fault = vec![0u16; M * n];
        out_fault.copy_to_host(&mut got_fault).unwrap();
        let base_f: Vec<f32> = got.iter().map(|&b| bf16_to_f32(b)).collect();
        let fault_f: Vec<f32> = got_fault.iter().map(|&b| bf16_to_f32(b)).collect();
        let delta = rel_l2(&fault_f, &base_f);
        let caught = delta.is_finite() && delta > 1e-3;
        println!(
            "nemoheadcheck dense prefill {branch} deliberate fault (changed weight scale byte): rel L2 {delta:.3e} > 1e-3: {}",
            if caught { "DETECTED" } else { "MISSED" }
        );
        ok &= caught;
    }
    ok
}

/// Sparse attention prefill (tile-union kernel) against a CPU reference on
/// small shapes, with a deliberate selection fault.
fn check_sparse_attention(stream: &Stream) -> bool {
    const ROWS: usize = 10;
    const IDXW: usize = 96;
    const CTX: usize = 200;
    const D: usize = 256;
    const HEADS: usize = 16;
    const BOUND: f64 = 1.0 / 128.0;
    let mut seed = 0x1234_5678u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    let mut selected = vec![-1i32; ROWS * IDXW];
    for r in 0..ROWS {
        if r < 4 {
            let vis = 5 * (r + 1);
            for i in 0..vis {
                selected[r * IDXW + i] = i as i32;
            }
        } else {
            let mut seen = [false; CTX];
            let mut v = Vec::new();
            while v.len() < IDXW {
                let p = (next() as usize) % CTX;
                if !seen[p] {
                    seen[p] = true;
                    v.push(p as i32);
                }
            }
            v.sort_unstable();
            selected[r * IDXW..(r + 1) * IDXW].copy_from_slice(&v);
        }
    }
    let q_raw: Vec<f32> = (0..ROWS * HEADS * D)
        .map(|_| (next() as f32 / u32::MAX as f32) * 2.0 - 1.0)
        .collect();
    let q_bits = to_bf16(&q_raw);
    let q_f: Vec<f32> = q_bits.iter().map(|&b| bf16_to_f32(b)).collect();
    let mut kv_host = vec![0u8; CTX * 528];
    for r in 0..CTX {
        for j in 0..512 {
            let x = (next() as f32 / u32::MAX as f32) * 4.0 - 2.0;
            kv_host[r * 528 + j] = f32_to_e4m3(x);
        }
        for j in 0..4 {
            let s = 0.25 + (next() as f32 / u32::MAX as f32) * 0.75;
            kv_host[r * 528 + 512 + j * 4..r * 528 + 512 + j * 4 + 4]
                .copy_from_slice(&s.to_le_bytes());
        }
    }
    let kb_raw: Vec<f32> = (0..CTX * D)
        .map(|_| (next() as f32 / u32::MAX as f32) * 2.0 - 1.0)
        .collect();
    let vb_raw: Vec<f32> = (0..CTX * D)
        .map(|_| (next() as f32 / u32::MAX as f32) * 2.0 - 1.0)
        .collect();
    let kb_bits = to_bf16(&kb_raw);
    let vb_bits = to_bf16(&vb_raw);

    let bf16_round = |x: f32| bf16_to_f32(f32_to_bf16(x));
    let reference = |sel: &[i32], fp8: bool| -> Vec<f32> {
        let mut out = vec![0f32; ROWS * HEADS * D];
        let kv_f32 = |row: usize| -> ([f32; D], [f32; D]) {
            if fp8 {
                let base = &kv_host[row * 528..];
                let ks = [
                    f32::from_le_bytes(base[512..516].try_into().unwrap()),
                    f32::from_le_bytes(base[516..520].try_into().unwrap()),
                ];
                let vs = [
                    f32::from_le_bytes(base[520..524].try_into().unwrap()),
                    f32::from_le_bytes(base[524..528].try_into().unwrap()),
                ];
                let mut k = [0f32; D];
                let mut v = [0f32; D];
                for d in 0..D {
                    k[d] = bf16_round(e4m3_to_f32(base[d]) * ks[d / 128]);
                    v[d] = bf16_round(e4m3_to_f32(base[256 + d]) * vs[d / 128]);
                }
                (k, v)
            } else {
                let mut k = [0f32; D];
                let mut v = [0f32; D];
                for d in 0..D {
                    k[d] = bf16_to_f32(kb_bits[row * D + d]);
                    v[d] = bf16_to_f32(vb_bits[row * D + d]);
                }
                (k, v)
            }
        };
        for r in 0..ROWS {
            let keys: Vec<(usize, [f32; D], [f32; D])> = sel[r * IDXW..(r + 1) * IDXW]
                .iter()
                .filter(|&&p| p >= 0)
                .map(|&p| {
                    let (k, v) = kv_f32(p as usize);
                    (p as usize, k, v)
                })
                .collect();
            for h in 0..HEADS {
                let qrow = &q_f[(r * HEADS + h) * D..(r * HEADS + h + 1) * D];
                let scores: Vec<f64> = keys
                    .iter()
                    .map(|(_, k, _)| {
                        let dot: f64 = qrow
                            .iter()
                            .zip(k)
                            .map(|(&a, &b)| f64::from(a) * f64::from(b))
                            .sum();
                        dot / 16.0
                    })
                    .collect();
                let mx = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let p: Vec<f64> = scores.iter().map(|&s| (s - mx).exp()).collect();
                let l: f64 = p.iter().sum();
                let pb: Vec<f32> = p
                    .iter()
                    .map(|&x| bf16_to_f32(f32_to_bf16(x as f32)))
                    .collect();
                for d in 0..D {
                    let mut o = 0f64;
                    for (i, (_, _, v)) in keys.iter().enumerate() {
                        o += f64::from(pb[i]) * f64::from(v[d]);
                    }
                    let val = if l > 0.0 { (o / l) as f32 } else { 0.0 };
                    out[(r * HEADS + h) * D + d] = bf16_to_f32(f32_to_bf16(val));
                }
            }
        }
        out
    };
    let rel = |got: &[f32], want: &[f32], range: std::ops::Range<usize>| -> f64 {
        let (mut e, mut n) = (0f64, 0f64);
        for i in range {
            let d = f64::from(got[i]) - f64::from(want[i]);
            e += d * d;
            n += f64::from(want[i]) * f64::from(want[i]);
        }
        if n > 0.0 { (e / n).sqrt() } else { e.sqrt() }
    };

    let qbuf = DeviceBuf::new(ROWS * HEADS * D * 2).unwrap();
    qbuf.copy_from_host(&q_bits).unwrap();
    let kvbuf = DeviceBuf::new(kv_host.len()).unwrap();
    kvbuf.copy_from_host(&kv_host).unwrap();
    let kbuf = DeviceBuf::new(kb_bits.len() * 2).unwrap();
    kbuf.copy_from_host(&kb_bits).unwrap();
    let vbuf = DeviceBuf::new(vb_bits.len() * 2).unwrap();
    vbuf.copy_from_host(&vb_bits).unwrap();
    let selbuf = DeviceBuf::new(selected.len() * 4).unwrap();
    selbuf.copy_from_host(&selected).unwrap();
    let groups = ROWS.div_ceil(8);
    let union_bytes = groups * (8 * IDXW * 4 + 4);
    let union_ws = DeviceBuf::new(union_bytes).unwrap();
    let outbuf = DeviceBuf::new(ROWS * HEADS * D * 2).unwrap();
    let mut ok = true;
    let mut fp8_got = vec![0f32; ROWS * HEADS * D];
    for fp8 in [true, false] {
        let (kv_ptr, kb_ptr, vb_ptr, slot_bytes): (
            *const c_void,
            *const c_void,
            *const c_void,
            i64,
        ) = if fp8 {
            (
                kvbuf.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                (CTX * 528) as i64,
            )
        } else {
            (
                std::ptr::null(),
                kbuf.as_ptr(),
                vbuf.as_ptr(),
                (CTX * 512) as i64,
            )
        };
        attention_prefill(
            stream,
            qbuf.as_ptr(),
            kv_ptr,
            kb_ptr,
            vb_ptr,
            slot_bytes as usize,
            0,
            selbuf.as_ptr().cast(),
            ROWS,
            IDXW,
            fp8,
            union_ws.as_ptr(),
            outbuf.as_ptr(),
        )
        .unwrap();
        stream.sync().unwrap();
        let mut got_bits = vec![0u16; ROWS * HEADS * D];
        outbuf.copy_to_host(&mut got_bits).unwrap();
        let got: Vec<f32> = got_bits.iter().map(|&b| bf16_to_f32(b)).collect();
        let want = reference(&selected, fp8);
        let err = rel(&got, &want, 0..got.len());
        let pass = err.is_finite() && err <= BOUND;
        println!(
            "nemoheadcheck sparse attention prefill ({} KV vs CPU ref): rel L2 {err:.3e} <= {BOUND:.1e}: {}",
            if fp8 { "fp8" } else { "bf16" },
            if pass { "PASS" } else { "FAIL" }
        );
        ok &= pass;
        if fp8 {
            fp8_got = got;
        }
    }

    // Deliberate fault: replace one selected position of the last row with a
    // visible position it did not select; that row's output must move.
    let mut bad = selected.clone();
    let row = ROWS - 1;
    let first = bad[row * IDXW];
    let mut replacement = 0i32;
    while bad[row * IDXW..(row + 1) * IDXW].contains(&replacement) {
        replacement += 1;
    }
    bad[row * IDXW] = replacement;
    selbuf.copy_from_host(&bad).unwrap();
    attention_prefill(
        stream,
        qbuf.as_ptr(),
        kvbuf.as_ptr(),
        std::ptr::null(),
        std::ptr::null(),
        CTX * 528,
        0,
        selbuf.as_ptr().cast(),
        ROWS,
        IDXW,
        true,
        union_ws.as_ptr(),
        outbuf.as_ptr(),
    )
    .unwrap();
    stream.sync().unwrap();
    let mut bad_bits = vec![0u16; ROWS * HEADS * D];
    outbuf.copy_to_host(&mut bad_bits).unwrap();
    let bad_f: Vec<f32> = bad_bits.iter().map(|&b| bf16_to_f32(b)).collect();
    let range = row * HEADS * D..(row + 1) * HEADS * D;
    let delta = rel(&bad_f, &fp8_got, range);
    let caught = delta.is_finite() && delta > BOUND;
    println!(
        "nemoheadcheck sparse attention deliberate fault (row {row} selected {first} -> {replacement}): rel L2 {delta:.3e} > {BOUND:.1e}: {}",
        if caught { "DETECTED" } else { "MISSED" }
    );
    ok &= caught;
    ok
}

fn main() {
    knobs::scan();
    let stream = Stream::new().unwrap();
    let wf_host: Vec<f32> = (0..VOCAB * H).map(val).collect();
    let xf_host: Vec<f32> = (0..ROWS * H).map(|i| val(i + 7_000_000)).collect();
    let w_bits = to_bf16(&wf_host);
    let x_bits = to_bf16(&xf_host);
    let wf: Vec<f32> = w_bits.iter().map(|&b| bf16_to_f32(b)).collect();
    let xf: Vec<f32> = x_bits.iter().map(|&b| bf16_to_f32(b)).collect();
    let wbuf = DeviceBuf::new(VOCAB * H * 2).unwrap();
    wbuf.copy_from_host(&w_bits).unwrap();
    let xbuf = DeviceBuf::new(ROWS * H * 2).unwrap();
    xbuf.copy_from_host(&x_bits).unwrap();

    let qbuf = DeviceBuf::new(VOCAB * (H / 2)).unwrap();
    let sbuf = DeviceBuf::new(VOCAB * (H / 64) * 4).unwrap();
    head_quantize(
        &stream,
        wbuf.as_ptr(),
        qbuf.as_ptr(),
        sbuf.as_ptr(),
        VOCAB,
        H,
    )
    .unwrap();
    stream.sync().unwrap();
    let mut q_got = vec![0u8; VOCAB * (H / 2)];
    qbuf.copy_to_host(&mut q_got).unwrap();
    let mut s_got = vec![0f32; VOCAB * (H / 64)];
    sbuf.copy_to_host(&mut s_got).unwrap();

    // CPU quantise reference.
    let mut q_ref = vec![0u8; VOCAB * (H / 2)];
    let mut s_ref = vec![0f32; VOCAB * (H / 64)];
    for r in 0..VOCAB {
        for b in 0..H / 64 {
            let block = &wf[r * H + b * 64..r * H + (b + 1) * 64];
            let amax = block.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let sc = amax / 7.0f32;
            s_ref[r * (H / 64) + b] = sc;
            for j in 0..64 {
                let q = if sc > 0.0 {
                    ((block[j] / sc).round_ties_even() as i32).clamp(-7, 7)
                } else {
                    0
                };
                let nib = (q + 7) as u8;
                let byte = &mut q_ref[r * (H / 2) + b * 32 + j / 2];
                if j % 2 == 0 {
                    *byte |= nib;
                } else {
                    *byte |= nib << 4;
                }
            }
        }
    }
    let q_ok = q_got == q_ref;
    let s_ok = f32_bits_eq(&s_got, &s_ref);
    println!(
        "nemoheadcheck quantise: packed bytes {} scales {}: {}",
        if q_ok { "exact" } else { "DIFFER" },
        if s_ok { "exact" } else { "DIFFER" },
        if q_ok && s_ok { "PASS" } else { "FAIL" }
    );
    let mut ok = q_ok && s_ok;

    // Score, top-k and rescore buffers.
    let logits = DeviceBuf::new(ROWS * VOCAB * 4).unwrap();
    let part_v = DeviceBuf::new(ROWS * CHUNKS * K * 4).unwrap();
    let part_i = DeviceBuf::new(ROWS * CHUNKS * K * 4).unwrap();
    let part_m = DeviceBuf::new(ROWS * CHUNKS * 4).unwrap();
    let part_s = DeviceBuf::new(ROWS * CHUNKS * 4).unwrap();
    let cand_i = DeviceBuf::new(ROWS * K * 4).unwrap();
    let cand_v = DeviceBuf::new(ROWS * K * 4).unwrap();
    let cand_scores = DeviceBuf::new(ROWS * K * 4).unwrap();
    let sm_m = DeviceBuf::new(ROWS * 4).unwrap();
    let sm_s = DeviceBuf::new(ROWS * 4).unwrap();
    let out_tok = DeviceBuf::new(ROWS * 4).unwrap();
    let out_prob = DeviceBuf::new(ROWS * 4).unwrap();

    head_score(
        &stream,
        xbuf.as_ptr(),
        qbuf.as_ptr(),
        sbuf.as_ptr(),
        logits.as_ptr().cast(),
        ROWS,
        VOCAB,
        H,
    )
    .unwrap();
    stream.sync().unwrap();
    let mut l_got = vec![0f32; ROWS * VOCAB];
    logits.copy_to_host(&mut l_got).unwrap();
    let mut l_ref = vec![0f32; ROWS * VOCAB];
    for r in 0..ROWS {
        for c in 0..VOCAB {
            let mut acc = 0.0f64;
            for b in 0..H / 64 {
                let sc = f64::from(s_ref[c * (H / 64) + b]);
                for j in 0..64 {
                    let byte = q_ref[c * (H / 2) + b * 32 + j / 2];
                    let nib = if j % 2 == 0 { byte & 15 } else { byte >> 4 } as i32;
                    let w = f64::from((nib - 7) as f32) * sc;
                    acc += w * f64::from(xf[r * H + b * 64 + j]);
                }
            }
            l_ref[r * VOCAB + c] = acc as f32;
        }
    }
    let score_err = rel_l2(&l_got, &l_ref);
    let score_ok = score_err.is_finite() && score_err <= 1e-4;
    println!(
        "nemoheadcheck score: max rel L2 {score_err:.3e} <= 1e-4: {}",
        if score_ok { "PASS" } else { "FAIL" }
    );
    ok &= score_ok;

    head_topk(
        &stream,
        logits.as_ptr().cast(),
        part_v.as_ptr().cast(),
        part_i.as_ptr().cast(),
        part_m.as_ptr().cast(),
        part_s.as_ptr().cast(),
        cand_i.as_ptr().cast(),
        cand_v.as_ptr().cast(),
        sm_m.as_ptr().cast(),
        sm_s.as_ptr().cast(),
        ROWS,
        VOCAB,
    )
    .unwrap();
    stream.sync().unwrap();
    let mut ci_got = vec![0i32; ROWS * K];
    cand_i.copy_to_host(&mut ci_got).unwrap();
    let mut cv_got = vec![0f32; ROWS * K];
    cand_v.copy_to_host(&mut cv_got).unwrap();
    let mut mm_got = vec![0f32; ROWS];
    sm_m.copy_to_host(&mut mm_got).unwrap();
    let mut ms_got = vec![0f32; ROWS];
    sm_s.copy_to_host(&mut ms_got).unwrap();

    // CPU top-k (value descending, ties to the lower id) and softmax stats.
    let mut topk_ok = true;
    let mut sm_ok = true;
    let kk = K.min(VOCAB);
    for r in 0..ROWS {
        let row = &l_got[r * VOCAB..(r + 1) * VOCAB];
        let mut ids: Vec<i32> = (0..VOCAB as i32).collect();
        ids.sort_by(|&a, &b| {
            let va = row[a as usize];
            let vb = row[b as usize];
            vb.total_cmp(&va).then(a.cmp(&b))
        });
        for j in 0..K {
            let want_id = if j < kk { ids[j] } else { -1 };
            let got_id = ci_got[r * K + j];
            let want_v = if j < kk { row[ids[j] as usize] } else { f32::NEG_INFINITY };
            let got_v = cv_got[r * K + j];
            if got_id != want_id || (j < kk && got_v.to_bits() != want_v.to_bits()) {
                println!(
                    "nemoheadcheck topk row {r} slot {j}: got {got_id} {} want {want_id} {want_v}",
                    got_v
                );
                topk_ok = false;
            }
        }
        let m = row.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
        if mm_got[r].to_bits() != m.to_bits() {
            println!("nemoheadcheck softmax row {r}: max {} vs {m}", mm_got[r]);
            sm_ok = false;
        }
        let s_ref: f64 = row.iter().map(|&v| (f64::from(v) - f64::from(m)).exp()).sum();
        let s_rel = ((f64::from(ms_got[r]) - s_ref) / s_ref).abs();
        if !(s_rel <= 1e-5) {
            println!("nemoheadcheck softmax row {r}: sumexp {:.8} vs {:.8}", ms_got[r], s_ref);
            sm_ok = false;
        }
    }
    println!(
        "nemoheadcheck topk: ids/values {}; softmax stats {}: {}",
        if topk_ok { "exact" } else { "DIFFER" },
        if sm_ok { "exact-max/1e-5-sum" } else { "DIFFER" },
        if topk_ok && sm_ok { "PASS" } else { "FAIL" }
    );
    ok &= topk_ok && sm_ok;

    // Exact rescore + confidence.
    head_rescore(
        &stream,
        xbuf.as_ptr(),
        wbuf.as_ptr(),
        cand_i.as_ptr().cast(),
        cand_v.as_ptr().cast(),
        sm_m.as_ptr().cast(),
        sm_s.as_ptr().cast(),
        cand_scores.as_ptr().cast(),
        out_tok.as_ptr().cast(),
        out_prob.as_ptr().cast(),
        std::ptr::null_mut(),
        std::ptr::null_mut(),
        ROWS,
        VOCAB,
        H,
    )
    .unwrap();
    stream.sync().unwrap();
    let mut cs_got = vec![0f32; ROWS * K];
    cand_scores.copy_to_host(&mut cs_got).unwrap();
    let mut tok_got = vec![0i32; ROWS];
    out_tok.copy_to_host(&mut tok_got).unwrap();
    let mut prob_got = vec![0f32; ROWS];
    out_prob.copy_to_host(&mut prob_got).unwrap();
    let mut rescore_ok = true;
    let mut conf_ok = true;
    for r in 0..ROWS {
        let mut best_id = -1i32;
        let mut best_v = f32::NEG_INFINITY;
        let mut best_exact = 0.0f32;
        let mut exact_vec = vec![f32::NEG_INFINITY; K];
        for j in 0..K {
            let id = ci_got[r * K + j];
            if id < 0 {
                continue;
            }
            let mut acc = 0.0f64;
            for d in 0..H {
                acc += f64::from(xf[r * H + d]) * f64::from(wf[id as usize * H + d]);
            }
            let want = acc as f32;
            let e = ((f64::from(cs_got[r * K + j]) - f64::from(want))
                / f64::from(want).abs().max(1.0))
            .abs();
            if !(e <= 1e-4) {
                println!(
                    "nemoheadcheck rescore row {r} cand {id}: got {} want {want}",
                    cs_got[r * K + j]
                );
                rescore_ok = false;
            }
            exact_vec[j] = cs_got[r * K + j];
            if best_id < 0
                || exact_vec[j] > best_v
                || (exact_vec[j] == best_v && id < best_id)
            {
                best_v = exact_vec[j];
                best_id = id;
                best_exact = exact_vec[j];
            }
        }
        if tok_got[r] != best_id {
            println!(
                "nemoheadcheck rescore row {r}: token {} vs {best_id}",
                tok_got[r]
            );
            rescore_ok = false;
        }
        let mut m = mm_got[r];
        for j in 0..K {
            if ci_got[r * K + j] >= 0 && exact_vec[j] > m {
                m = exact_vec[j];
            }
        }
        let mut z = f64::from(ms_got[r]) * (f64::from(mm_got[r]) - f64::from(m)).exp();
        for j in 0..K {
            if ci_got[r * K + j] < 0 {
                continue;
            }
            z += (f64::from(exact_vec[j]) - f64::from(m)).exp();
            z -= (f64::from(cv_got[r * K + j]) - f64::from(m)).exp();
        }
        let p_ref = (f64::from(best_exact) - f64::from(m)).exp() / z;
        if (f64::from(prob_got[r]) - p_ref).abs() > 1e-5 {
            println!(
                "nemoheadcheck confidence row {r}: got {} want {p_ref}",
                prob_got[r]
            );
            conf_ok = false;
        }
    }
    println!(
        "nemoheadcheck rescore: exact scores/tokens {}; confidence {}: {}",
        if rescore_ok { "PASS" } else { "FAIL" },
        if conf_ok { "PASS" } else { "FAIL" },
        if rescore_ok && conf_ok { "PASS" } else { "FAIL" }
    );
    ok &= rescore_ok && conf_ok;

    // Row independence: one row called alone must equal that row of the batch.
    {
        let row = 1usize;
        let x1 = DeviceBuf::new(H * 2).unwrap();
        let x_off = unsafe { (xbuf.as_ptr() as *const u8).add(row * H * 2) } as *const c_void;
        let mut tmp = vec![0u8; H * 2];
        let rc = unsafe { tenyak_cuda::device_to_host(tmp.as_mut_ptr().cast(), x_off, H * 2) };
        assert_eq!(rc, 0);
        x1.copy_from_host(&tmp).unwrap();
        let l1 = DeviceBuf::new(VOCAB * 4).unwrap();
        head_score(
            &stream,
            x1.as_ptr(),
            qbuf.as_ptr(),
            sbuf.as_ptr(),
            l1.as_ptr().cast(),
            1,
            VOCAB,
            H,
        )
        .unwrap();
        stream.sync().unwrap();
        let mut l1h = vec![0f32; VOCAB];
        l1.copy_to_host(&mut l1h).unwrap();
        let score_same = l1h
            .iter()
            .zip(&l_got[row * VOCAB..(row + 1) * VOCAB])
            .all(|(a, b)| a.to_bits() == b.to_bits());
        head_topk(
            &stream,
            l1.as_ptr().cast(),
            part_v.as_ptr().cast(),
            part_i.as_ptr().cast(),
            part_m.as_ptr().cast(),
            part_s.as_ptr().cast(),
            cand_i.as_ptr().cast(),
            cand_v.as_ptr().cast(),
            sm_m.as_ptr().cast(),
            sm_s.as_ptr().cast(),
            1,
            VOCAB,
        )
        .unwrap();
        head_rescore(
            &stream,
            x1.as_ptr(),
            wbuf.as_ptr(),
            cand_i.as_ptr().cast(),
            cand_v.as_ptr().cast(),
            sm_m.as_ptr().cast(),
            sm_s.as_ptr().cast(),
            cand_scores.as_ptr().cast(),
            out_tok.as_ptr().cast(),
            out_prob.as_ptr().cast(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            1,
            VOCAB,
            H,
        )
        .unwrap();
        stream.sync().unwrap();
        let mut ci1 = vec![0i32; K];
        cand_i.copy_to_host(&mut ci1).unwrap();
        let mut cs1 = vec![0f32; K];
        cand_scores.copy_to_host(&mut cs1).unwrap();
        let mut t1 = vec![0i32; 1];
        out_tok.copy_to_host(&mut t1).unwrap();
        let mut p1 = vec![0f32; 1];
        out_prob.copy_to_host(&mut p1).unwrap();
        let row_same = ci1 == ci_got[row * K..(row + 1) * K]
            && f32_bits_eq(&cs1, &cs_got[row * K..(row + 1) * K])
            && t1[0] == tok_got[row]
            && p1[0].to_bits() == prob_got[row].to_bits();
        println!(
            "nemoheadcheck row independence (one row == row 1 of {ROWS}): scores {} topk/rescore {}: {}",
            if score_same { "bit-exact" } else { "DIFFER" },
            if row_same { "bit-exact" } else { "DIFFER" },
            if score_same && row_same { "PASS" } else { "FAIL" }
        );
        ok &= score_same && row_same;
    }

    // Tie rule test: three equal candidates across chunk boundaries.
    {
        let mut tie = vec![-1.0f32; VOCAB];
        tie[5] = 2.0;
        tie[100] = 2.0;
        tie[200] = 2.0;
        let tbuf = DeviceBuf::new(VOCAB * 4).unwrap();
        tbuf.copy_from_host(&tie).unwrap();
        head_topk(
            &stream,
            tbuf.as_ptr().cast(),
            part_v.as_ptr().cast(),
            part_i.as_ptr().cast(),
            part_m.as_ptr().cast(),
            part_s.as_ptr().cast(),
            cand_i.as_ptr().cast(),
            cand_v.as_ptr().cast(),
            sm_m.as_ptr().cast(),
            sm_s.as_ptr().cast(),
            1,
            VOCAB,
        )
        .unwrap();
        stream.sync().unwrap();
        let mut ids = vec![0i32; K];
        cand_i.copy_to_host(&mut ids).unwrap();
        let tie_ok = ids[0] == 5 && ids[1] == 100 && ids[2] == 200;
        println!(
            "nemoheadcheck topk tie rule (lowest id): {:?}: {}",
            &ids[..3],
            if tie_ok { "PASS" } else { "FAIL" }
        );
        ok &= tie_ok;
    }

    // Top-k at the real vocabulary sizes (131,072 and 262,144 columns, 1 and 16 rows).
    {
        let mut large_ok = true;
        for cols in [131_072usize, 262_144] {
            for rows in [1usize, 16] {
                // One row: both patterns.  16 rows: the helper alternates both across rows.
                let pats: &[usize] = if rows == 1 { &[0, 1] } else { &[0] };
                for &pat in pats {
                    large_ok &= large_topk_case(&stream, cols, rows, pat);
                }
            }
        }
        println!(
            "nemoheadcheck large topk (131,072/262,144 columns, 1/16 rows, ties/duplicates): {}",
            if large_ok { "PASS" } else { "FAIL" }
        );
        ok &= large_ok;
    }

    // Deliberate fault: flip one nibble in the copy, score must move.
    {
        let mut q_bad = q_got.clone();
        let victim = 123usize;
        for b in &mut q_bad[victim * (H / 2)..(victim + 1) * (H / 2)] {
            *b = 0x77;
        }
        let qbad = DeviceBuf::new(VOCAB * (H / 2)).unwrap();
        qbad.copy_from_host(&q_bad).unwrap();
        let lbad = DeviceBuf::new(ROWS * VOCAB * 4).unwrap();
        head_score(
            &stream,
            xbuf.as_ptr(),
            qbad.as_ptr(),
            sbuf.as_ptr(),
            lbad.as_ptr().cast(),
            ROWS,
            VOCAB,
            H,
        )
        .unwrap();
        stream.sync().unwrap();
        let mut lb = vec![0f32; ROWS * VOCAB];
        lbad.copy_to_host(&mut lb).unwrap();
        let delta = rel_l2(&lb, &l_got);
        let caught = delta.is_finite() && delta > 1e-3;
        println!(
            "nemoheadcheck deliberate fault (flipped packed nibble): rel L2 {delta:.3e} > 1e-3: {}",
            if caught { "DETECTED" } else { "MISSED" }
        );
        ok &= caught;
    }

    // New MXFP4 prefill expert kernel (packed e2m1 expanded to e4m3) against a CPU reference.
    ok &= check_expert_prefill(&stream);
    // Dense MXFP8 prefill GEMM tiles against a CPU reference, both dispatch branches.
    ok &= check_dense_prefill(&stream);
    // Sparse attention prefill tile-union kernel against a CPU reference.
    ok &= check_sparse_attention(&stream);

    println!("nemoheadcheck: {}", if ok { "PASS" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
