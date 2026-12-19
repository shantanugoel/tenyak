//! CPU-reference check of the NemoChonk draft-head kernels: quantise, score,
//! top-k (ties to lowest id) and exact rescore, with row independence and a
//! deliberate-fault control.

use std::ffi::c_void;

use tenyak_cuda::nemochonk::{head_quantize, head_rescore, head_score, head_topk};
use tenyak_cuda::testutil::to_bf16;
use tenyak_cuda::{bf16_to_f32, DeviceBuf, Stream};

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

    println!("nemoheadcheck: {}", if ok { "PASS" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
