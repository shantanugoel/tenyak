//! Kernel-level check of the tensor-core tile-union QSA attention
//! (`kernels/tenyak_qsa_tc.cu`) at the real model's shapes.
//!
//! Builds a synthetic KV cache and indexer selections with the real structure
//! (top-512 groups of 4 tokens, scored by a smooth function so adjacent queries
//! share most groups, plus the tail group), runs the FMA kernel and the
//! tensor-core kernel on the same inputs, and compares both against an fp64
//! CPU reference on sampled rows.  A negative control corrupts one selection
//! and must be detected.  The large `--t` case runs, and a T=64, Hkv=2 case
//! with full scratch always runs too: it reaches the tensor-core path and the
//! two-chunk FMA split, so both combines (two-pass and online) are exercised.
//! Legacy runs between two modern calls to catch a stale cached mode.  Every
//! call reports its observed path through `QsaRan`.
//!
//! ```text
//! ./target/release/qsatccheck [--ctx 16384] [--t 1024] [--bench 3]
//! ```

use std::os::raw::c_void;
use std::time::Instant;

use tenyak_cuda::kernels::{
    self, QsaAttnMode, QsaAttnOpts, QsaCombine, QsaRan,
};
use tenyak_cuda::testutil::{diff, worse, Diff};
use tenyak_cuda::{bf16_to_f32, f32_to_bf16, DeviceBuf, Stream};

struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

fn arg(args: &[String], name: &str, d: usize) -> usize {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(|v| v.parse().unwrap())
        .unwrap_or(d)
}

fn hash(a: u64) -> f32 {
    let mut r = Rng(a);
    r.unit()
}

#[derive(Default)]
struct PathTally {
    tc: usize,
    legacy: usize,
    fma_single: usize,
    fma_split_twopass: usize,
    fma_split_online: usize,
    unexpected: usize,
}

fn tally(t: &mut PathTally, ran: QsaRan) {
    if ran.tc && !ran.legacy && !ran.fma_single && !ran.fma_split {
        t.tc += 1;
    } else if ran.legacy && !ran.tc && !ran.fma_single && !ran.fma_split {
        t.legacy += 1;
    } else if ran.fma_single && !ran.tc && !ran.legacy && !ran.fma_split {
        t.fma_single += 1;
    } else if ran.fma_split && ran.comb_twopass && !ran.comb_online && !ran.tc && !ran.legacy {
        t.fma_split_twopass += 1;
    } else if ran.fma_split && ran.comb_online && !ran.comb_twopass && !ran.tc && !ran.legacy {
        t.fma_split_online += 1;
    } else {
        t.unexpected += 1;
    }
}

fn modern_fma_ok(ran: QsaRan, split: bool) -> bool {
    if split {
        ran.fma_split && !ran.fma_single && !ran.tc && !ran.legacy
    } else {
        ran.fma_single && !ran.fma_split && !ran.tc && !ran.legacy
    }
}

/// The combine verifier: the two-pass arm must have run the split + two-pass combine and the
/// online arm the split + online combine with equal outputs.
fn verify_combine_pair(a: QsaRan, b: QsaRan, equal: bool) -> bool {
    equal
        && a.fma_split
        && a.comb_twopass
        && !a.comb_online
        && b.fma_split
        && b.comb_online
        && !b.comb_twopass
}

fn run_case(
    ctx: usize,
    t: usize,
    bench: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    budget: usize,
    ratio: usize,
    tally_acc: &mut PathTally,
) -> (bool, bool) {
    let w = budget + ratio - 1;
    let max_len = ctx + 8;
    let p0 = ctx - t;
    let mut rng = Rng(42);

    let kv_n = max_len * hkv * d;
    let kc: Vec<f32> = (0..kv_n).map(|_| rng.unit()).collect();
    let vc: Vec<f32> = (0..kv_n).map(|_| rng.unit()).collect();
    let qv: Vec<f32> = (0..t * hq * d).map(|_| rng.unit() * 0.6).collect();
    let rb = |x: f32| bf16_to_f32(f32_to_bf16(x));
    let kc: Vec<f32> = kc.into_iter().map(rb).collect();
    let vc: Vec<f32> = vc.into_iter().map(rb).collect();
    let qv: Vec<f32> = qv.into_iter().map(rb).collect();

    let gsel = budget / ratio;
    let mut idx = vec![-1i32; t * w];
    for r in 0..t {
        let p = p0 + r;
        let qc = p + 1;
        let cg = qc / ratio;
        let row = &mut idx[r * w..(r + 1) * w];
        let k_sel = gsel.min(cg);
        let mut gs: Vec<(f32, usize)> = (0..cg)
            .map(|g| {
                let s = hash(g as u64 * 7 + 1) + 0.15 * hash((g as u64) << 20 ^ (p as u64 / 16));
                (s, g)
            })
            .collect();
        gs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        for (j, &(_, g)) in gs.iter().take(k_sel).enumerate() {
            for e in 0..ratio {
                row[j * ratio + e] = (g * ratio + e) as i32;
            }
        }
        for e in 0..ratio - 1 {
            let tp = cg * ratio + e;
            row[budget + e] = if tp < qc { tp as i32 } else { -1 };
        }
    }

    let up_bf = |v: &[f32]| {
        let bits: Vec<u16> = v.iter().map(|x| f32_to_bf16(*x)).collect();
        let b = DeviceBuf::new(bits.len() * 2).unwrap();
        b.copy_from_host(&bits).unwrap();
        b
    };
    let up_i = |v: &[i32]| {
        let b = DeviceBuf::new(v.len() * 4).unwrap();
        b.copy_from_host(v).unwrap();
        b
    };
    let s = Stream::new().unwrap();
    let kcd = up_bf(&kc);
    let vcd = up_bf(&vc);
    let qd = up_bf(&qv);
    let krows: Vec<f32> = kc[p0 * hkv * d..(p0 + t) * hkv * d].to_vec();
    let vrows: Vec<f32> = vc[p0 * hkv * d..(p0 + t) * hkv * d].to_vec();
    let kr = up_bf(&krows);
    let vr = up_bf(&vrows);
    let slot = up_i(&vec![0i32; t]);
    let pos = up_i(&(0..t).map(|r| (p0 + r) as i32).collect::<Vec<_>>());
    let kvlen = up_i(&[p0 as i32]);

    // Full scratch for this T: the T=64 case gets the two-chunk split and the
    // tensor-core workspace, not the one-block fallback.
    let ws_bytes = kernels::qsa_attention_workspace_bytes(t, 1, hq, hkv, d, w);
    let attn_ws = DeviceBuf::new(ws_bytes.max(256)).unwrap();

    let run = |sel: &DeviceBuf, opts: QsaAttnOpts, iters: usize| -> (Vec<f32>, f64, QsaRan) {
        let out = DeviceBuf::new(t * hq * d * 2).unwrap();
        let mut best = f64::MAX;
        let mut ran = QsaRan::default();
        for _ in 0..iters.max(1) {
            s.sync().unwrap();
            let t0 = Instant::now();
            ran = kernels::qsa_attention_with_opts(
                &s,
                qd.as_ptr() as *const c_void,
                kr.as_ptr() as *const c_void,
                vr.as_ptr() as *const c_void,
                sel.as_ptr() as *const i32,
                kcd.as_ptr(),
                vcd.as_ptr(),
                slot.as_ptr() as *const i32,
                pos.as_ptr() as *const i32,
                kvlen.as_ptr() as *mut i32,
                out.as_ptr(),
                t,
                1,
                max_len,
                hq,
                hkv,
                d,
                w,
                attn_ws.as_ptr(),
                ws_bytes,
                opts,
            )
            .unwrap();
            s.sync().unwrap();
            best = best.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        let mut bits = vec![0u16; t * hq * d];
        out.copy_to_host(&mut bits).unwrap();
        (bits.into_iter().map(bf16_to_f32).collect(), best, ran)
    };
    let tc_opts = QsaAttnOpts { mode: QsaAttnMode::Tc, combine: QsaCombine::TwoPass };
    let legacy_opts = QsaAttnOpts { mode: QsaAttnMode::Legacy, combine: QsaCombine::TwoPass };
    let fma_two = QsaAttnOpts { mode: QsaAttnMode::Fma, combine: QsaCombine::TwoPass };
    let fma_online = QsaAttnOpts { mode: QsaAttnMode::Fma, combine: QsaCombine::Online };

    let seld = up_i(&idx);
    // modern -> legacy -> modern: the two modern calls must take the same path
    // (no stale cached mode) and match each other bit for bit
    let (o_tc1, ms_tc1, ran_tc1) = run(&seld, tc_opts, bench);
    let (_o_leg, ms_leg, ran_leg) = run(&seld, legacy_opts, bench);
    let (o_tc2, ms_tc2, ran_tc2) = run(&seld, tc_opts, bench);
    let (o_fma, ms_fma, ran_fma) = run(&seld, fma_two, bench);
    let (o_onl, ms_onl, ran_onl) = run(&seld, fma_online, bench);
    for ran in [ran_tc1, ran_leg, ran_tc2, ran_fma, ran_onl] {
        tally(tally_acc, ran);
    }

    let split = t * hkv < 192;
    let modern_tc = if t >= 64 {
        ran_tc1.tc && !ran_tc1.legacy && !ran_tc1.fma_single && !ran_tc1.fma_split
    } else {
        modern_fma_ok(ran_tc1, split)
    };
    let arms_ok = modern_tc
        && ran_tc1 == ran_tc2
        && ran_leg.legacy
        && !ran_leg.tc
        && !ran_leg.fma_single
        && !ran_leg.fma_split
        && modern_fma_ok(ran_fma, split)
        && (!split || (ran_fma.comb_twopass && !ran_fma.comb_online))
        && modern_fma_ok(ran_onl, split)
        && (!split || (ran_onl.comb_online && !ran_onl.comb_twopass));
    let tc_equal = o_tc1.iter().zip(&o_tc2).all(|(a, b)| a.to_bits() == b.to_bits());

    println!(
        "ctx {ctx} T {t}: fma(two-pass) {ms_fma:.2} ms  fma(online) {ms_onl:.2} ms  tc {ms_tc1:.2} ms  legacy {ms_leg:.2} ms  tc-modern-seq ms {ms_tc2:.2}  -> {:.2}x",
        ms_fma / ms_tc1
    );
    println!(
        "  paths: tc={ran_tc1:?} legacy={ran_leg:?} fma-two={ran_fma:?} fma-online={ran_onl:?} tc2={ran_tc2:?} modern-equal={tc_equal}"
    );

    // fp64 reference on sampled rows
    let scale = 1.0 / (d as f64).sqrt();
    let reference = |sel: &[i32], r: usize, h: usize| -> Vec<f64> {
        let kvh = h / (hq / hkv);
        let qrow = &qv[(r * hq + h) * d..(r * hq + h + 1) * d];
        let ps: Vec<i32> = sel[r * w..(r + 1) * w].iter().copied().filter(|&p| p >= 0).collect();
        let sc: Vec<f64> = ps
            .iter()
            .map(|&p| {
                let kr = &kc[(p as usize * hkv + kvh) * d..(p as usize * hkv + kvh + 1) * d];
                qrow.iter().zip(kr).map(|(a, b)| *a as f64 * *b as f64).sum::<f64>() * scale
            })
            .collect();
        let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
        let z: f64 = e.iter().sum();
        let mut o = vec![0f64; d];
        for (j, &p) in ps.iter().enumerate() {
            let vr = &vc[(p as usize * hkv + kvh) * d..(p as usize * hkv + kvh + 1) * d];
            for i in 0..d {
                o[i] += e[j] / z * vr[i] as f64;
            }
        }
        o
    };
    let sample: Vec<usize> = (0..48).map(|i| (i * 7919 + 13) % t).chain([0, t - 1]).collect();
    let (mut d_fma, mut d_tc, mut d_onl) = (Diff::new(), Diff::new(), Diff::new());
    for &r in &sample {
        for h in 0..hq {
            let rf = reference(&idx, r, h);
            for i in 0..d {
                let k = (r * hq + h) * d + i;
                d_fma.push(o_fma[k] as f64, rf[i]);
                d_tc.push(o_tc1[k] as f64, rf[i]);
                d_onl.push(o_onl[k] as f64, rf[i]);
            }
        }
    }
    let (e_fma, e_tc, e_onl, mref) = (d_fma.max_abs, d_tc.max_abs, d_onl.max_abs, d_fma.scale);
    let e_ab = diff(&o_fma, &o_tc1).max_abs;
    let e_onl_all = diff(&o_onl, &o_fma).max_abs;
    let ulp = mref * 2f64.powi(-8);
    println!(
        "  vs fp64 reference (sampled {} rows x {hq} heads): fma {e_fma:.3e}  fma(online) {e_onl:.3e}  tc {e_tc:.3e}  max|ref| {mref:.3e}  bf16 ulp@max {ulp:.3e}",
        sample.len()
    );
    println!("  fma vs tc, all rows: max abs {e_ab:.3e}");
    // no bound over all rows, but a non-finite value in any arm fails; `e.max(ulp)` would drop a NaN `e`
    let finite = [e_fma, e_onl].iter().all(|e| e.is_finite()) && e_ab.is_finite() && e_onl_all.is_finite();
    let ok = finite
        && e_tc <= 2.0 * ulp
        && e_tc <= 2.0 * e_fma.max(ulp)
        && e_fma <= 2.0 * e_onl.max(ulp)
        && e_onl <= 2.0 * e_fma.max(ulp)
        && tc_equal;
    let combine_ok = finite && e_fma <= 2.0 * e_onl.max(ulp) && e_onl <= 2.0 * e_fma.max(ulp);
    let combine_verdict = !split || verify_combine_pair(ran_fma, ran_onl, combine_ok);

    // negative control: drop one selected group from one row -> must differ
    let mut bad = idx.clone();
    let r_bad = t / 2;
    for e in 0..ratio {
        bad[r_bad * w + e] = -1;
    }
    let badd = up_i(&bad);
    let (o_bad, _, ran_bad) = run(&badd, tc_opts, 1);
    tally(tally_acc, ran_bad);
    let (lo, hi) = (r_bad * hq * d, (r_bad + 1) * hq * d);
    let row = diff(&o_bad[lo..hi], &o_tc1[lo..hi]).max_abs;
    let (before, after) = (diff(&o_bad[..lo], &o_tc1[..lo]).max_abs, diff(&o_bad[hi..], &o_tc1[hi..]).max_abs);
    let other = if worse(after, before) { after } else { before };
    let neg_ok = row > 0.0 && other == 0.0;
    println!(
        "negative control (row {r_bad} loses one group): row diff {row:.3e} (must be > 0), other rows {other:.3e} (must be 0) -> {}",
        if neg_ok { "rejected" } else { "NOT DETECTED" }
    );
    (ok && combine_verdict, arms_ok && neg_ok)
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    let ctx = arg(&args, "--ctx", 16384);
    let t = arg(&args, "--t", 1024);
    let bench = arg(&args, "--bench", 3);
    let (hq, hkv, d, budget, ratio) = (16usize, 2usize, 256usize, 2048usize, 4usize);
    let mut tally_acc = PathTally::default();
    let mut ts = vec![t];
    if t != 64 {
        ts.push(64);
    }
    let ncases = ts.len();
    let need_single = ts.iter().any(|&tt| tt * hkv >= 192);
    let (mut ok, mut arms_ok) = (true, true);
    for tt in ts {
        let (case_ok, case_arms) = run_case(ctx, tt, bench, hq, hkv, d, budget, ratio, &mut tally_acc);
        ok &= case_ok;
        arms_ok &= case_arms;
    }
    println!(
        "qsatc path tally: tc={} legacy={} fma_single={} fma_split+two-pass={} fma_split+online={} unexpected={}",
        tally_acc.tc,
        tally_acc.legacy,
        tally_acc.fma_single,
        tally_acc.fma_split_twopass,
        tally_acc.fma_split_online,
        tally_acc.unexpected
    );
    // the verifier must reject the same arm twice and a zero mask
    let two_pass = QsaRan { fma_split: true, comb_twopass: true, ..QsaRan::default() };
    let online = QsaRan { fma_split: true, comb_online: true, ..QsaRan::default() };
    let zero = QsaRan::default();
    let verifier_ok = verify_combine_pair(two_pass, online, true)
        && !verify_combine_pair(two_pass, two_pass, true)
        && !verify_combine_pair(online, online, true)
        && !verify_combine_pair(zero, zero, true)
        && !verify_combine_pair(zero, online, true);
    println!(
        "verifier controls: same arm twice rejected, zero mask rejected -> {}",
        if verifier_ok { "ok" } else { "FAILED" }
    );
    let tally_ok = tally_acc.unexpected == 0
        && tally_acc.tc > 0
        && tally_acc.legacy >= ncases
        && (!need_single || tally_acc.fma_single > 0)
        && tally_acc.fma_split_twopass > 0
        && tally_acc.fma_split_online > 0;
    let pass = ok && arms_ok && verifier_ok && tally_ok;
    println!("{}", if pass { "qsatccheck: PASS" } else { "qsatccheck: FAIL" });
    if !pass {
        std::process::exit(1);
    }
}
