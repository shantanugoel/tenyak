//! A/B check of the fused hyper-connection kernels (`kernels/tenyak_hc.cu`)
//! against the unfused path (`crates/tenyak-engine/src/hc.rs`: grouped
//! rmsnorm, cuBLASLt down, silu, cuBLASLt up, mix+sigmoid, inject GEMM, scale,
//! sigmoid) at the real model's shapes, plus an fp64 reference with upstream's
//! bf16 roundings on sampled rows, `hc_post_stats` against `hc_post`, and two
//! negative controls.
//!
//! ```text
//! ./target/release/hccheck [--t 4096] [--bench 5]
//! ```

use std::os::raw::c_void;
use std::time::Instant;

use tenyak_cuda::{bf16_to_f32, f32_to_bf16, ops, DeviceBuf, Lt, Stream};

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
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(d)
}
fn rb(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}
fn rbd(x: f64) -> f64 {
    rb(x as f32) as f64
}
fn up_bf(v: &[f32]) -> DeviceBuf {
    let bits: Vec<u16> = v.iter().map(|x| f32_to_bf16(*x)).collect();
    let b = DeviceBuf::new(bits.len() * 2).unwrap();
    b.copy_from_host(&bits).unwrap();
    b
}
fn down_bf(b: &DeviceBuf, n: usize) -> Vec<f32> {
    let mut bits = vec![0u16; n];
    b.copy_to_host(&mut bits).unwrap();
    bits.into_iter().map(bf16_to_f32).collect()
}
fn cmp(a: &[f32], b: &[f32]) -> (f64, usize) {
    let mut m = 0f64;
    let mut n = 0usize;
    for (x, y) in a.iter().zip(b) {
        let d = (x - y).abs() as f64;
        if d > 0.0 {
            n += 1;
        }
        m = m.max(d);
    }
    (m, n)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let t = arg(&args, "--t", 4096);
    let bench = arg(&args, "--bench", 5);
    let (h, hc, low) = (2048usize, 4usize, 256usize);
    let hd = h * hc;
    let eps = 1e-6f32;
    let mut rng = Rng(11);
    // per-row, per-stream scales so the RMS actually varies
    let mut x = vec![0f32; t * hd];
    for r in 0..t {
        for c in 0..hc {
            let sc = 0.2 + 3.0 * (rng.unit() + 1.0);
            for k in 0..h {
                x[r * hd + c * h + k] = rb(rng.unit() * sc);
            }
        }
    }
    let wn: Vec<f32> = (0..hd).map(|_| rb(rng.unit() * 0.3)).collect();
    let wdn: Vec<f32> = (0..low * hd).map(|_| rb(rng.unit() * 0.03)).collect();
    let wup: Vec<f32> = (0..hd * low).map(|_| rb(rng.unit() * 0.3)).collect();
    let winj: Vec<f32> = (0..hc * hd).map(|_| rb(rng.unit() * 0.03)).collect();
    let blk: Vec<f32> = (0..t * h).map(|_| rb(rng.unit())).collect();

    let s = Stream::new().unwrap();
    let lt = Lt::new(64).unwrap();
    let xd = up_bf(&x);
    let wnd = up_bf(&wn);
    let wdd = up_bf(&wdn);
    let wud = up_bf(&wup);
    let wid = up_bf(&winj);
    let blkd = up_bf(&blk);
    let normed = DeviceBuf::new(t * hd * 2).unwrap();
    let mixw = DeviceBuf::new(t * hd * 2).unwrap();
    let low_o = DeviceBuf::new(t * low * 2).unwrap();
    let low_n = DeviceBuf::new(t * low * 2).unwrap();
    let mixed_o = DeviceBuf::new(t * h * 2).unwrap();
    let mixed_n = DeviceBuf::new(t * h * 2).unwrap();
    let inj_o = DeviceBuf::new(t * hc * 2).unwrap();
    let inj_n = DeviceBuf::new(t * hc * 2).unwrap();
    let inv = DeviceBuf::new(t * hc * 4).unwrap();
    let inv2 = DeviceBuf::new(t * hc * 4).unwrap();
    let post_o = DeviceBuf::new(t * hd * 2).unwrap();
    let post_n = DeviceBuf::new(t * hd * 2).unwrap();
    let p = |b: &DeviceBuf| b.as_ptr() as *const c_void;

    let old = || {
        ops::rmsnorm_grouped(&s, p(&xd), p(&wnd), normed.as_ptr(), t, hd, h, eps).unwrap();
        lt.gemm_bf16_raw(&s, p(&normed), p(&wdd), low_o.as_ptr(), t, low, hd).unwrap();
        ops::silu_scale(&s, low_o.as_ptr(), t * low, 1.0 / hc as f32).unwrap();
        lt.gemm_bf16_raw(&s, p(&low_o), p(&wud), mixw.as_ptr(), t, hd, low).unwrap();
        ops::hc_mix_reduce_sigmoid(&s, p(&mixw), p(&normed), mixed_o.as_ptr(), t, h, hc).unwrap();
        lt.gemm_bf16_raw(&s, p(&normed), p(&wid), inj_o.as_ptr(), t, hc, hd).unwrap();
        ops::scale(&s, inj_o.as_ptr(), t * hc, 1.0 / hc as f32).unwrap();
        ops::sigmoid_scale(&s, p(&inj_o), inj_o.as_ptr(), t * hc, 2.0).unwrap();
    };
    let small = t <= 16;
    let fused = |xb: &DeviceBuf, wnb: &DeviceBuf, stats: bool| {
        if small {
            ops::hc_fused_small(
                &s, p(xb), p(wnb), p(&wdd), p(&wud), p(&wid),
                low_n.as_ptr(), mixed_n.as_ptr(), inj_n.as_ptr(), inv.as_ptr() as *mut f32, !stats, t, h, hc, low, eps,
            )
            .unwrap();
            return;
        }
        if stats {
            ops::hc_stats(&s, p(xb), inv.as_ptr() as *mut f32, t, h, hc, eps).unwrap();
        }
        ops::hc_fused(
            &s, p(xb), inv.as_ptr() as *const f32, p(wnb), p(&wdd), p(&wud), p(&wid),
            low_n.as_ptr(), mixed_n.as_ptr(), inj_n.as_ptr(), t, h, hc, low,
        )
        .unwrap();
    };
    let time = |f: &dyn Fn()| -> f64 {
        let mut best = f64::MAX;
        for _ in 0..bench.max(1) {
            s.sync().unwrap();
            let t0 = Instant::now();
            f();
            s.sync().unwrap();
            best = best.min(t0.elapsed().as_secs_f64() * 1e3);
        }
        best
    };
    assert!(ops::hc_fused_ok(h, hc, low));
    if small {
        assert!(ops::hc_small_ok(t, h, hc, low));
        println!("(t <= 16: testing the decode-sized kernels)");
    }
    let ms_old = time(&old);
    let ms_new = time(&|| fused(&xd, &wnd, true));
    let ms_core = time(&|| fused(&xd, &wnd, false));
    let ms_stats = time(&|| ops::hc_stats(&s, p(&xd), inv.as_ptr() as *mut f32, t, h, hc, eps).unwrap());
    println!(
        "T {t}: unfused {ms_old:.3} ms  fused {ms_new:.3} ms (stats {ms_stats:.3} + kernels {ms_core:.3})  -> {:.2}x ({:.2}x when hc_post supplies the stats)",
        ms_old / ms_new,
        ms_old / ms_core
    );
    old();
    fused(&xd, &wnd, true);
    s.sync().unwrap();
    let lo = down_bf(&low_o, t * low);
    let ln = down_bf(&low_n, t * low);
    let mo = down_bf(&mixed_o, t * h);
    let mn = down_bf(&mixed_n, t * h);
    let io = down_bf(&inj_o, t * hc);
    let inn = down_bf(&inj_n, t * hc);
    let (dl, nl) = cmp(&lo, &ln);
    let (dm, nm) = cmp(&mo, &mn);
    let (di, ni) = cmp(&io, &inn);
    println!("unfused vs fused: low max {dl:.3e} ({nl} of {} differ)  mixed max {dm:.3e} ({nm} of {})  inj max {di:.3e} ({ni} of {})", lo.len(), mo.len(), io.len());

    // fp64 reference with upstream's roundings on sampled rows
    let mut rows: Vec<usize> = vec![0usize, 1, t / 3, t / 2, t - 1].into_iter().filter(|&r| r < t).collect();
    rows.dedup();
    let (mut el, mut em, mut ei) = ([0f64; 2], [0f64; 2], [0f64; 2]);
    let (mut ml, mut mm) = (0f64, 0f64);
    for &r in &rows {
        let xr = &x[r * hd..(r + 1) * hd];
        let mut nv = vec![0f64; hd];
        for c in 0..hc {
            let ss: f64 = xr[c * h..(c + 1) * h].iter().map(|v| (*v as f64) * (*v as f64)).sum();
            let iv = 1.0 / (ss / h as f64 + eps as f64).sqrt();
            for k in 0..h {
                let q = c * h + k;
                nv[q] = rbd((xr[q] as f64 * iv) * (1.0 + wn[q] as f64));
            }
        }
        let mut lv = vec![0f64; low];
        for n in 0..low {
            let a: f64 = (0..hd).map(|k| nv[k] * wdn[n * hd + k] as f64).sum();
            let v = rbd(a) / hc as f64;
            lv[n] = rbd(v / (1.0 + (-v).exp()));
            ml = ml.max(lv[n].abs());
            el[0] = el[0].max((lo[r * low + n] as f64 - lv[n]).abs());
            el[1] = el[1].max((ln[r * low + n] as f64 - lv[n]).abs());
        }
        for n in 0..h {
            let mut acc = 0f64;
            for c in 0..hc {
                let q = c * h + n;
                let a: f64 = (0..low).map(|k| lv[k] * wup[q * low + k] as f64).sum();
                let g = rbd(1.0 / (1.0 + (-rbd(a)).exp()));
                acc += rbd(g * nv[q]);
            }
            let o = rbd(acc / hc as f64);
            mm = mm.max(o.abs());
            em[0] = em[0].max((mo[r * h + n] as f64 - o).abs());
            em[1] = em[1].max((mn[r * h + n] as f64 - o).abs());
        }
        for j in 0..hc {
            let a: f64 = (0..hd).map(|k| nv[k] * winj[j * hd + k] as f64).sum();
            let sc = rbd(rbd(a) / hc as f64);
            let o = rbd(2.0 * rbd(1.0 / (1.0 + (-sc).exp())));
            ei[0] = ei[0].max((io[r * hc + j] as f64 - o).abs());
            ei[1] = ei[1].max((inn[r * hc + j] as f64 - o).abs());
        }
    }
    let (ul, um, ui) = (ml * 2f64.powi(-8), mm * 2f64.powi(-8), 2.0 * 2f64.powi(-8));
    println!("vs fp64 ref ({} rows): low old {:.3e} new {:.3e} (ulp {ul:.3e})  mixed old {:.3e} new {:.3e} (ulp {um:.3e})  inj old {:.3e} new {:.3e} (ulp {ui:.3e})",
        rows.len(), el[0], el[1], em[0], em[1], ei[0], ei[1]);
    let mut ok = el[1] <= 2.0 * ul.max(el[0]) && em[1] <= 2.0 * um.max(em[0]) && ei[1] <= 2.0 * ui.max(ei[0]);

    // hc_post_stats vs hc_post (+ hc_stats)
    ops::hc_post(&s, p(&xd), p(&blkd), p(&inj_o), post_o.as_ptr(), t, h, hc).unwrap();
    ops::hc_post_stats(&s, p(&xd), p(&blkd), p(&inj_o), post_n.as_ptr(), inv2.as_ptr() as *mut f32, t, h, hc, eps).unwrap();
    ops::hc_stats(&s, p(&post_o), inv.as_ptr() as *mut f32, t, h, hc, eps).unwrap();
    s.sync().unwrap();
    let (dp, np) = cmp(&down_bf(&post_o, t * hd), &down_bf(&post_n, t * hd));
    let mut i1 = vec![0f32; t * hc];
    let mut i2 = vec![0f32; t * hc];
    inv.copy_to_host(&mut i1).unwrap();
    inv2.copy_to_host(&mut i2).unwrap();
    let (dinv, _) = cmp(&i1, &i2);
    println!("hc_post_stats vs hc_post: max {dp:.3e} ({np} differ), inv vs hc_stats max {dinv:.3e}");
    ok &= np == 0 && dinv == 0.0;

    // negative controls: one norm weight in stream 2, and one row's x scaled
    let mut wbad = wn.clone();
    wbad[2 * h + 77] = rb(wbad[2 * h + 77] + 0.5);
    let wbd = up_bf(&wbad);
    fused(&xd, &wbd, true);
    s.sync().unwrap();
    let mb = down_bf(&mixed_n, t * h);
    let d1 = (0..t).map(|r| (mb[r * h + 77] - mn[r * h + 77]).abs()).fold(0f32, f32::max) as f64;
    let mut xbad = x.clone();
    for k in 0..64 {
        xbad[(t / 2) * hd + h + k] = rb(xbad[(t / 2) * hd + h + k] + 2.0);
    }
    let xbd = up_bf(&xbad);
    fused(&xbd, &wnd, true);
    s.sync().unwrap();
    let mb2 = down_bf(&mixed_n, t * h);
    let ib2 = down_bf(&inj_n, t * hc);
    let d2 = (0..h).map(|n| (mb2[(t / 2) * h + n] - mn[(t / 2) * h + n]).abs()).fold(0f32, f32::max) as f64;
    let d3 = (0..hc).map(|j| (ib2[(t / 2) * hc + j] - inn[(t / 2) * hc + j]).abs()).fold(0f32, f32::max) as f64;
    let n1 = d1 > 4.0 * um;
    let n2 = d2 > 4.0 * um && d3 > 0.0;
    println!(
        "negative controls: w_norm[2,77] perturbed -> col diff {d1:.3e} {}; row {} stream 1 cols 0..63 shifted -> row diff {d2:.3e}, inj diff {d3:.3e} {}",
        if n1 { "rejected" } else { "NOT DETECTED" },
        t / 2,
        if n2 { "rejected" } else { "NOT DETECTED" }
    );
    ok &= n1 && n2;
    println!("{}", if ok { "hccheck: PASS" } else { "hccheck: FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
