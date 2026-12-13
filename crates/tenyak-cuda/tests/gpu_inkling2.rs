//! The Inkling-2-Mini kernel GPU tests: the short-conv rollback across its edge
//! cases and the decode attention against an f64 CPU reference.  Run by the
//! gate's `fast` stage under its lease; they take no lock (each is one stream on
//! synthetic buffers, as when they lived in the crate).

use std::os::raw::c_void;

use tenyak_cuda::inkling2::{
    attn_decode, attn_decode_workspace_bytes, sconv_rollback_batched, SconvDesc,
};
use tenyak_cuda::{bf16_to_f32, f32_to_bf16, kernels::KvDtype, DeviceBuf, Stream};

/// `sconv_rollback_batched` for every `committed` in `0..=4` (the pre-state rows that
/// survive, then the `hist` rows that follow) over two convs of different widths: the
/// narrower one hits the `c >= d.c` early return, and the other slot stays untouched.
#[test]
fn gpu_sconv_rollback_edge_cases() {
    let stream = Stream::new().expect("stream");
    let state_len = 3usize;
    let row_off = 2usize;
    let t_verify = 7usize;
    let slot = 1usize;
    let n_slots = 2usize;
    let sentinel = -7.0f32;
    let max_c = 16usize;

    // conv 0: c = 16, conv 1: c = 8 (< max_c); each with its own pre-state and history
    struct Conv {
        c: usize,
        pre: Vec<f32>,
        hist: Vec<f32>,
        snap_off: usize,
        hist_buf: DeviceBuf,
        state_buf: DeviceBuf,
    }
    let mut convs: Vec<Conv> = Vec::new();
    let mut snap_off = 0usize;
    for (c, pre0, pre_step, h0, h_step) in
        [(16usize, 100.0f32, 0.25f32, -3.0f32, 0.5f32), (8, 200.0, 0.5, 1.0, 0.25)]
    {
        let pre: Vec<f32> = (0..state_len * c).map(|i| pre0 + i as f32 * pre_step).collect();
        let hist: Vec<f32> = (0..t_verify * c)
            .map(|i| bf16_to_f32(f32_to_bf16(h0 + (i as f32) * h_step)))
            .collect();
        let hist_bf16: Vec<u16> = hist.iter().map(|&v| f32_to_bf16(v)).collect();
        let hist_buf = DeviceBuf::new(hist_bf16.len() * 2).expect("hist");
        hist_buf.copy_from_host(&hist_bf16).expect("hist h2d");
        let state_buf = DeviceBuf::new(n_slots * state_len * c * 4).expect("state");
        convs.push(Conv { c, pre, hist, snap_off, hist_buf, state_buf });
        snap_off += state_len * c;
    }
    let pre_all: Vec<f32> = convs.iter().flat_map(|v| v.pre.iter().copied()).collect();
    let pre_buf = DeviceBuf::new(pre_all.len() * 4).expect("pre");
    pre_buf.copy_from_host(&pre_all).expect("pre h2d");
    let descs: Vec<SconvDesc> = convs
        .iter()
        .map(|v| SconvDesc {
            state_base: v.state_buf.as_ptr() as *mut f32,
            hist_base: v.hist_buf.as_ptr() as *const c_void,
            slot_stride_f32: (state_len * v.c) as u64,
            snap_off_f32: v.snap_off as u32,
            c: v.c as i32,
        })
        .collect();
    let desc_buf = DeviceBuf::new(descs.len() * std::mem::size_of::<SconvDesc>()).expect("descs");
    desc_buf.copy_from_host(&descs).expect("descs h2d");

    for committed in [0usize, 1, 2, 3, 4] {
        // each iteration starts from a state buffer that nothing has written
        for v in &convs {
            v.state_buf
                .copy_from_host(&vec![sentinel; n_slots * state_len * v.c])
                .expect("state reset");
        }
        unsafe {
            sconv_rollback_batched(
                &stream,
                desc_buf.as_ptr() as *const SconvDesc,
                convs.len(),
                slot,
                pre_buf.as_ptr() as *const c_void,
                max_c,
                row_off,
                committed,
                state_len,
            )
        }
        .expect("sconv_rollback_batched");
        stream.sync().expect("sync");

        for (ci, v) in convs.iter().enumerate() {
            let c = v.c;
            let mut got = vec![0.0f32; n_slots * state_len * c];
            v.state_buf.copy_to_host(&mut got).expect("state d2h");
            let (other, mine) = got.split_at(state_len * c);
            assert!(
                other.iter().all(|&x| x == sentinel),
                "conv {ci} committed={committed}: slot 0 was written"
            );
            for j in 0..state_len {
                for col in 0..c {
                    let idx = committed + j;
                    let want = if idx < state_len {
                        v.pre[idx * c + col]
                    } else {
                        v.hist[(row_off + idx - state_len) * c + col]
                    };
                    assert_eq!(
                        mine[j * c + col],
                        want,
                        "mismatch at conv={ci} committed={committed} j={j} col={col}"
                    );
                }
            }
        }
    }
}

/// Deterministic value in [-1, 1], already a bf16.
fn hval(seed: u64, a: usize, b: usize, c: usize, d: usize) -> f32 {
    let mut x = seed ^ ((a as u64) << 48) ^ ((b as u64) << 24) ^ ((c as u64) << 12) ^ d as u64;
    x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x ^= x >> 29;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 32;
    bf16_to_f32(f32_to_bf16(((x >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0))
}

/// `ty_inkling_attn_decode` (grouped split-K path for hd 128, per-head
/// path otherwise) against an f64 CPU reference: short and long rows,
/// split tails, ring wrap-around, rel logits / sink / gate on and off,
/// n_rep 1..5; and every row of a batch equal bitwise to the row alone.
#[test]
fn gpu_attn_decode_vs_reference() {
    let stream = Stream::new().expect("stream");
    struct Case {
        hd: usize,
        rel_extent: usize,
        rel_f32: bool,
        nrep: usize,
        window: usize,
        ring_cap: usize,
        rel: bool,
        sink: bool,
        gate: bool,
        positions: Vec<usize>,
    }
    let long = vec![0, 1, 2, 3, 6, 14, 127, 128, 129, 512, 1023, 1024, 5000, 16_383, 20_000];
    let c = |hd, rel_extent, rel_f32, nrep, window, ring_cap, rel, sink, gate, positions: Vec<usize>| Case {
        hd,
        rel_extent,
        rel_f32,
        nrep,
        window,
        ring_cap,
        rel,
        sink,
        gate,
        positions,
    };
    let cases = [
        c(128, 64, true, 3, 0, 0, true, true, true, long.clone()),
        c(128, 64, true, 3, 0, 0, false, false, false, long.clone()),
        // rel logits spanning several splits (Inkling-2-Mini: 1024), bf16 rel logits
        c(128, 1024, true, 3, 0, 0, true, true, true, vec![0, 300, 1023, 1024, 1500, 7000]),
        c(128, 300, false, 3, 0, 0, true, true, true, vec![2, 299, 300, 650, 2000]),
        c(128, 64, true, 1, 0, 0, true, true, false, vec![0, 200, 3000]),
        c(128, 64, true, 2, 0, 0, true, false, true, vec![5, 777]),
        c(128, 64, true, 4, 0, 0, true, true, true, vec![1, 129, 4097]),
        // per-q-head fallbacks: n_rep 5, hd 64, a window of one split
        c(128, 64, true, 5, 0, 0, true, true, true, vec![3, 1500]),
        c(64, 64, true, 3, 0, 0, true, true, true, vec![0, 255, 256, 3000]),
        c(128, 64, true, 3, 100, 132, true, true, true, vec![0, 99, 100, 131, 132, 500]),
        c(128, 1024, true, 3, 1024, 1056, true, true, true, vec![0, 7, 1023, 1024, 1056, 1057, 3000, 9999]),
        c(128, 64, true, 3, 200, 232, true, true, true, vec![50, 199, 200, 201, 431, 700]),
    ];
    for (ci, c) in cases.iter().enumerate() {
        let (hd, rel_extent) = (c.hd, c.rel_extent);
        let nkv = 2usize;
        let nq = nkv * c.nrep;
        let t_n = c.positions.len();
        let seed = 0x5eed_0000 + ci as u64;
        // one slot per row; global rows store keys 0..=p, ring rows the last ring_cap
        let max_p = *c.positions.iter().max().unwrap();
        let per_slot = if c.ring_cap > 0 { c.ring_cap } else { max_p + 1 };
        let row = nkv * hd;
        let mut kh = vec![0u16; t_n * per_slot * row];
        let mut vh = vec![0u16; t_n * per_slot * row];
        for (t, &p_q) in c.positions.iter().enumerate() {
            let lo = if c.ring_cap > 0 { p_q.saturating_sub(c.ring_cap - 1) } else { 0 };
            for p in lo..=p_q {
                let phys = if c.ring_cap > 0 { p % c.ring_cap } else { p };
                for h in 0..nkv {
                    for d in 0..hd {
                        let i = (t * per_slot + phys) * row + h * hd + d;
                        kh[i] = f32_to_bf16(hval(seed, 1 + t, p, h, d));
                        vh[i] = f32_to_bf16(hval(seed, 100 + t, p, h, d));
                    }
                }
            }
        }
        let qf: Vec<f32> = (0..t_n * nq * hd).map(|i| hval(seed, 7, i / hd, 0, i % hd)).collect();
        let relf: Vec<f32> = (0..t_n * nq * rel_extent).map(|i| hval(seed, 8, i, 0, 0) * 3.0).collect();
        let sinkf: Vec<f32> = (0..t_n * nq).map(|i| hval(seed, 9, i, 0, 0) * 4.0).collect();
        let gatef: Vec<f32> = (0..t_n * nq * hd).map(|i| hval(seed, 10, i, 0, 0) * 2.0).collect();
        let up16 = |v: &[f32]| {
            let b = DeviceBuf::new(v.len().max(1) * 2).unwrap();
            b.copy_from_host(&v.iter().map(|&x| f32_to_bf16(x)).collect::<Vec<u16>>()).unwrap();
            b
        };
        let kb = DeviceBuf::new(kh.len() * 2).unwrap();
        kb.copy_from_host(&kh).unwrap();
        let vb = DeviceBuf::new(vh.len() * 2).unwrap();
        vb.copy_from_host(&vh).unwrap();
        let qb = up16(&qf);
        let sinkb = up16(&sinkf);
        let gateb = up16(&gatef);
        let rel_elt = if c.rel_f32 { 4 } else { 2 };
        let relb = if c.rel_f32 {
            let b = DeviceBuf::new(relf.len() * 4).unwrap();
            b.copy_from_host(&relf).unwrap();
            b
        } else {
            up16(&relf)
        };
        // the reference sees the logits at the precision the kernel reads
        let relf: Vec<f32> = if c.rel_f32 { relf } else { relf.iter().map(|&x| bf16_to_f32(f32_to_bf16(x))).collect() };
        let ws_bytes = attn_decode_workspace_bytes(16, nq, hd, 128);
        let wsb = DeviceBuf::new(ws_bytes.max(4)).unwrap();
        let outb = DeviceBuf::new(t_n * nq * hd * 2).unwrap();
        let idb = DeviceBuf::new(t_n * 4).unwrap();
        let posb = DeviceBuf::new(t_n * 4).unwrap();
        let kv_slot_bytes = if c.ring_cap > 0 { 0 } else { (per_slot * row * 2) as i64 };

        // run rows [t0, t0 + n) as one batch; slot = row index
        let run = |t0: usize, n: usize| -> Vec<u16> {
            let ids: Vec<i32> = (t0..t0 + n).map(|t| t as i32).collect();
            let pos: Vec<i32> = c.positions[t0..t0 + n].iter().map(|&p| p as i32).collect();
            idb.copy_from_host(&ids).unwrap();
            posb.copy_from_host(&pos).unwrap();
            // poison the workspace and the output: nothing may read a split
            // slot it did not write, and every output element must be written
            wsb.copy_from_host(&vec![f32::NAN; ws_bytes.max(4) / 4]).unwrap();
            outb.copy_from_host(&vec![0x7fc1u16; t_n * nq * hd]).unwrap();
            let off = |b: &DeviceBuf, per_row: usize| unsafe { (b.as_ptr() as *const u8).add(t0 * per_row) } as *const c_void;
            attn_decode(
                &stream,
                off(&qb, nq * hd * 2),
                kb.as_ptr() as *const c_void,
                vb.as_ptr() as *const c_void,
                if c.rel { off(&relb, nq * rel_extent * rel_elt) } else { std::ptr::null() },
                if c.sink { off(&sinkb, nq * 2) } else { std::ptr::null() },
                if c.gate { off(&gateb, nq * hd * 2) } else { std::ptr::null() },
                unsafe { (outb.as_ptr() as *mut u8).add(t0 * nq * hd * 2) } as *mut c_void,
                idb.as_ptr() as *const i32,
                posb.as_ptr() as *const i32,
                wsb.as_ptr(),
                ws_bytes,
                n,
                nq,
                nkv,
                hd,
                if c.rel { rel_extent } else { 0 },
                c.window,
                c.ring_cap,
                KvDtype::Bf16,
                kv_slot_bytes,
                c.rel_f32,
                128,
            )
            .expect("attn_decode");
            stream.sync().expect("sync");
            let mut all = vec![0u16; t_n * nq * hd];
            outb.copy_to_host(&mut all).unwrap();
            all[t0 * nq * hd..(t0 + n) * nq * hd].to_vec()
        };

        let mut batched = Vec::new();
        for t0 in (0..t_n).step_by(16) {
            batched.extend(run(t0, (t_n - t0).min(16)));
        }
        for t in 0..t_n {
            let alone = run(t, 1);
            assert_eq!(&batched[t * nq * hd..(t + 1) * nq * hd], &alone[..], "case {ci} row {t}: batched != alone");
        }

        let scale = 1.0 / (hd as f64).sqrt();
        let mut worst = 0.0f64;
        for (t, &p_q) in c.positions.iter().enumerate() {
            let lo = if c.window > 0 { (p_q + 1).saturating_sub(c.window) } else { 0 };
            for h in 0..nq {
                let kvh = h / c.nrep;
                let qi = (t * nq + h) * hd;
                let mut sc = Vec::with_capacity(p_q + 1 - lo);
                for p in lo..=p_q {
                    let phys = if c.ring_cap > 0 { p % c.ring_cap } else { p };
                    let kr = (t * per_slot + phys) * row + kvh * hd;
                    let mut dot = 0.0f64;
                    for d in 0..hd {
                        dot += qf[qi + d] as f64 * bf16_to_f32(kh[kr + d]) as f64;
                    }
                    let mut s = dot * scale;
                    let dist = p_q - p;
                    if c.rel && dist < rel_extent {
                        s += relf[(t * nq + h) * rel_extent + dist] as f64;
                    }
                    sc.push(s);
                }
                let sink = if c.sink { sinkf[t * nq + h] as f64 } else { f64::NEG_INFINITY };
                let mx = sc.iter().cloned().fold(sink, f64::max);
                let mut l = (sink - mx).exp();
                let w: Vec<f64> = sc.iter().map(|&s| (s - mx).exp()).collect();
                l += w.iter().sum::<f64>();
                for d in 0..hd {
                    let mut a = 0.0f64;
                    for (j, p) in (lo..=p_q).enumerate() {
                        let phys = if c.ring_cap > 0 { p % c.ring_cap } else { p };
                        a += w[j] * bf16_to_f32(vh[(t * per_slot + phys) * row + kvh * hd + d]) as f64;
                    }
                    let g = if c.gate { 1.0 / (1.0 + (-(gatef[qi + d] as f64)).exp()) } else { 1.0 };
                    let want = a / l * g;
                    let got = bf16_to_f32(batched[qi + d]) as f64;
                    let err = (got - want).abs();
                    worst = worst.max(err);
                    assert!(
                        err <= 4e-3 + 8e-3 * want.abs(),
                        "case {ci} row {t} (p {p_q}) head {h} dim {d}: got {got} want {want}"
                    );
                }
            }
        }
        eprintln!(
            "attn_decode case {ci} (hd {hd}, nrep {}, window {}, ring {}, rel {}): worst abs err {worst:.2e}",
            c.nrep, c.window, c.ring_cap, c.rel_extent
        );
    }
}
