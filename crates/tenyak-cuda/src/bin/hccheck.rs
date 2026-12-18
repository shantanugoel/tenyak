//! A/B check of the fused hyper-connection kernels (`kernels/tenyak_hc.cu`)
//! against the unfused path (`crates/tenyak-engine/src/hc.rs`: grouped
//! rmsnorm, cuBLASLt down, silu, cuBLASLt up, mix+sigmoid, inject GEMM, scale,
//! sigmoid) at the real model's shapes, plus an fp64 reference with upstream's
//! bf16 roundings on sampled rows, `hc_post_stats` against `hc_post`, and two
//! negative controls.
//!
//! ```text
//! ./target/release/hccheck [--t 4096] [--bench 5]
//! tools/gpu ./target/release/hccheck --small-coded [--quick]                 # coded == raw, bit for bit; exit 1 on any diff
//! tools/gpu ./target/release/hccheck --small-coded --quick --zero-trailer    # negative control: MUST exit 1
//! tools/gpu --exclusive ./target/release/hccheck --small-coded --bench --down FILE --up FILE [--t 1,2,4,8,16] [--passes 9]
//! ```
//!
//! **`--small-coded`** (#71, model-free).  The decode-sized kernels (`T <= 16`, `ty_hc_fused_small`) read
//! `w_down` and `w_up` either raw or from their lossless coded copy; here synthetic weights (log-normal
//! magnitudes, escapes of both signs and tails, blocks with more than three escapes so they go raw,
//! `+-0` and subnormals) are packed with the device packer (`PackRule::Any`) and, for every `T` = 1..16,
//! `inv_ready` 0 and 1, with and without the inject weights (the final mixer), the four
//! (raw | coded down) x (raw | coded up) calls are compared with the raw one bit for bit.  Row i of a
//! 16-row call must also equal a one-row call on row i, raw and coded (what a speculative verify
//! needs), and `hc_post_stats` (the per-stream decode launch at `T <= 16`, the one-block-per-row launch
//! above) is compared with `hc_post` + `hc_stats` out of place, in place and without stats.
//! `--zero-trailer` packs with every escape count zeroed: the outputs must then differ (exit 1).
//! `--bench` times the real matrices (dumps of `input_mix_weight_down` `[256, 8192]` / `_up` `[8192, 256]`,
//! bf16) raw against coded over rotating copies.

use std::os::raw::c_void;
use std::time::Instant;

use tenyak_cuda::coded::{self, CodedMat, CodedPacker, PackItem, PackRule};
use tenyak_cuda::testutil::{diff, Diff};
use tenyak_cuda::{bf16_to_f32, f32_to_bf16, legacy_sync, memcpy_async, ops, DeviceBuf, Lt, Stream, MEMCPY_DEVICE_TO_DEVICE};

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
    let d = diff(a, b);
    (d.max_abs as f64, d.differ)
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--small-coded") {
        std::process::exit(small_coded::run(&args));
    }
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
                &s, p(xb), p(wnb), p(&wdd), p(&wud), p(&wid), None, None,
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
    let (mut d_low, mut d_mix, mut d_inj) = ([Diff::new(); 2], [Diff::new(); 2], [Diff::new(); 2]);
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
            d_low[0].push(lo[r * low + n] as f64, lv[n]);
            d_low[1].push(ln[r * low + n] as f64, lv[n]);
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
            d_mix[0].push(mo[r * h + n] as f64, o);
            d_mix[1].push(mn[r * h + n] as f64, o);
        }
        for j in 0..hc {
            let a: f64 = (0..hd).map(|k| nv[k] * winj[j * hd + k] as f64).sum();
            let sc = rbd(rbd(a) / hc as f64);
            let o = rbd(2.0 * rbd(1.0 / (1.0 + (-sc).exp())));
            d_inj[0].push(io[r * hc + j] as f64, o);
            d_inj[1].push(inn[r * hc + j] as f64, o);
        }
    }
    let (el, em, ei) = (d_low.map(|d| d.max_abs), d_mix.map(|d| d.max_abs), d_inj.map(|d| d.max_abs));
    let (ml, mm) = (d_low[0].scale, d_mix[0].scale);
    let (ul, um, ui) = (ml * 2f64.powi(-8), mm * 2f64.powi(-8), 2.0 * 2f64.powi(-8));
    println!("vs fp64 ref ({} rows): low old {:.3e} new {:.3e} (ulp {ul:.3e})  mixed old {:.3e} new {:.3e} (ulp {um:.3e})  inj old {:.3e} new {:.3e} (ulp {ui:.3e})",
        rows.len(), el[0], el[1], em[0], em[1], ei[0], ei[1]);
    // no bound over all rows, but a non-finite value fails; `u.max(e[0])` would drop a NaN `e[0]`
    let finite = [dl, dm, di, el[0], em[0], ei[0]].iter().all(|e| e.is_finite());
    let mut ok = finite && el[1] <= 2.0 * ul.max(el[0]) && em[1] <= 2.0 * um.max(em[0]) && ei[1] <= 2.0 * ui.max(ei[0]);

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
    let col = |m: &[f32]| m.iter().skip(77).step_by(h).copied().collect::<Vec<_>>();
    let (d1, _) = cmp(&col(&mb), &col(&mn));
    let mut xbad = x.clone();
    for k in 0..64 {
        xbad[(t / 2) * hd + h + k] = rb(xbad[(t / 2) * hd + h + k] + 2.0);
    }
    let xbd = up_bf(&xbad);
    fused(&xbd, &wnd, true);
    s.sync().unwrap();
    let mb2 = down_bf(&mixed_n, t * h);
    let ib2 = down_bf(&inj_n, t * hc);
    let row = |m: &[f32], w: usize| m[(t / 2) * w..(t / 2 + 1) * w].to_vec();
    let (d2, _) = cmp(&row(&mb2, h), &row(&mn, h));
    let (d3, _) = cmp(&row(&ib2, hc), &row(&inn, hc));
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

// ------------------------------------------------------------------ --small-coded

mod small_coded {
    use super::*;

    const H: usize = 2048;
    const HC: usize = 4;
    const LOWR: usize = 256;
    const K: usize = HC * H;
    const EPS: f32 = 1e-6;

    fn normal(r: &mut Rng) -> f32 {
        let (u, v) = ((r.unit() * 0.5 + 0.5).max(1e-9), r.unit() * 0.5 + 0.5);
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f32::consts::PI * v).cos()
    }

    /// Weights `~ scale * N(0, 1)` as bf16 bits, with `esc` of them moved out of any exponent window (tiny
    /// and huge, either sign), `raw_blocks` of the 1,024-weight blocks given five such escapes (so the
    /// packer stores them raw), and the exact zeros and subnormals the codec patches.
    fn gen_w(n: usize, scale: f32, esc: f64, raw_blocks: f64, seed: u64) -> Vec<u16> {
        let mut r = Rng(seed);
        let mut w: Vec<u16> = (0..n).map(|_| f32_to_bf16(normal(&mut r) * scale)).collect();
        let out_of_window = |r: &mut Rng, v: u16| -> u16 {
            let e7: u16 = if r.next_u64() & 1 == 0 { 20 + (r.next_u64() % 20) as u16 } else { 80 + (r.next_u64() % 10) as u16 };
            (v & 0x80ff) | (e7 << 8)
        };
        let unit01 = |r: &mut Rng| (r.unit() as f64 + 1.0) / 2.0;
        for v in w.iter_mut() {
            if unit01(&mut r) < esc {
                *v = out_of_window(&mut r, *v);
            }
        }
        for b in 0..n / 1024 {
            if unit01(&mut r) < raw_blocks {
                for _ in 0..5 {
                    let i = b * 1024 + (r.next_u64() % 1024) as usize;
                    w[i] = out_of_window(&mut r, w[i]);
                }
            }
        }
        for sp in [0x0000u16, 0x8000, 0x0001, 0x8003, 0x007f, 0x0080] {
            for _ in 0..3 {
                let i = (r.next_u64() as usize) % n;
                w[i] = sp;
            }
        }
        w
    }

    fn up_bits(v: &[u16]) -> DeviceBuf {
        let b = DeviceBuf::new((v.len() * 2).max(16)).unwrap();
        b.copy_from_host(v).unwrap();
        b
    }

    fn d2h(b: &DeviceBuf, n: usize) -> Vec<u16> {
        let mut v = vec![0u16; n];
        b.copy_to_host(&mut v).unwrap();
        v
    }

    /// Packs `down` `[256, 8192]` and `up` as the flat `[2048, 1024]` and returns the coded matrices (the slab
    /// lives as long as the set).
    fn pack(down: &DeviceBuf, up: &DeviceBuf, zero_trailer: bool) -> Result<(coded::CodedSet, CodedMat, CodedMat), String> {
        legacy_sync().map_err(|e| format!("legacy sync: cuda {e}"))?;
        let (dn, dk, dks) = coded::plan_hc_down(H, HC, LOWR).ok_or("plan_hc_down refused the HC shape")?;
        let (un, uk, uks) = coded::plan_hc_up(H, HC, LOWR).ok_or("plan_hc_up refused the HC shape")?;
        let items = vec![
            PackItem { key: 1, w: down.as_ptr(), n: dn, k: dk, ks: dks, raw_pct: coded::HC_RAW_BLOCK_PCT },
            PackItem { key: 2, w: up.as_ptr(), n: un, k: uk, ks: uks, raw_pct: coded::HC_RAW_BLOCK_PCT },
        ];
        let mut p = CodedPacker::start_with(items, zero_trailer, PackRule::Any)?;
        p.wait()?;
        let set = p.into_set();
        let cd = *set.get(1).ok_or("the packer rejected the down matrix")?;
        let cu = *set.get(2).ok_or("the packer rejected the up matrix")?;
        Ok((set, cd, cu))
    }

    struct Bufs {
        low: DeviceBuf,
        mixed: DeviceBuf,
        inj: DeviceBuf,
    }

    impl Bufs {
        fn new() -> Self {
            Self { low: DeviceBuf::new(16 * LOWR * 2).unwrap(), mixed: DeviceBuf::new(16 * H * 2).unwrap(), inj: DeviceBuf::new(16 * HC * 2).unwrap() }
        }
        fn poison(&self) {
            self.low.copy_from_host(&vec![0xa5a5u16; 16 * LOWR]).unwrap();
            self.mixed.copy_from_host(&vec![0xa5a5u16; 16 * H]).unwrap();
            self.inj.copy_from_host(&[0xa5a5u16; 16 * HC]).unwrap();
        }
        fn read(&self, t: usize) -> [Vec<u16>; 3] {
            [d2h(&self.low, t * LOWR), d2h(&self.mixed, t * H), d2h(&self.inj, t * HC)]
        }
    }

    struct Model {
        wn: DeviceBuf,
        down: DeviceBuf,
        up: DeviceBuf,
        inj_w: DeviceBuf,
        x: DeviceBuf,
        inv: DeviceBuf,
    }

    #[allow(clippy::too_many_arguments)]
    fn call(
        s: &Stream,
        m: &Model,
        cd: Option<&CodedMat>,
        cu: Option<&CodedMat>,
        with_inj: bool,
        b: &Bufs,
        row0: usize,
        t: usize,
        ready: bool,
    ) {
        let xp = unsafe { (m.x.as_ptr() as *const u8).add(row0 * K * 2) } as *const c_void;
        let ip = unsafe { (m.inv.as_ptr() as *mut f32).add(row0 * HC) };
        let inj_w = if with_inj { m.inj_w.as_ptr() as *const c_void } else { std::ptr::null() };
        ops::hc_fused_small(
            s, xp, m.wn.as_ptr() as *const c_void, m.down.as_ptr() as *const c_void, m.up.as_ptr() as *const c_void, inj_w, cd, cu,
            b.low.as_ptr(), b.mixed.as_ptr(), b.inj.as_ptr(), ip, ready, t, H, HC, LOWR, EPS,
        )
        .unwrap_or_else(|e| panic!("hc_fused_small T={t}: cuda {e}"));
    }

    /// (words compared, words that differ) between two outputs of one call.
    fn diff(a: &[Vec<u16>; 3], b: &[Vec<u16>; 3], with_inj: bool) -> (usize, usize) {
        let (mut total, mut bad) = (0, 0);
        for j in 0..if with_inj { 3 } else { 2 } {
            total += a[j].len();
            bad += a[j].iter().zip(&b[j]).filter(|(p, q)| p != q).count();
        }
        (total, bad)
    }

    pub fn run(args: &[String]) -> i32 {
        let flag = |n: &str| args.iter().any(|a| a == n);
        let (quick, zero_trailer) = (flag("--quick"), flag("--zero-trailer"));
        if flag("--bench") {
            return bench(args);
        }
        let s = Stream::new().expect("stream");
        let mut rng = Rng(77);
        // x: per-row, per-stream scales so the inverse RMS varies
        let mut x = vec![0u16; 16 * K];
        for r in 0..16 {
            for c in 0..HC {
                let sc = 0.2 + 3.0 * (rng.unit() + 1.0);
                for k in 0..H {
                    x[r * K + c * H + k] = f32_to_bf16(rng.unit() * sc);
                }
            }
        }
        let wn: Vec<u16> = (0..K).map(|_| f32_to_bf16(rng.unit() * 0.3)).collect();
        let winj: Vec<u16> = (0..HC * K).map(|_| f32_to_bf16(rng.unit() * 0.03)).collect();
        let wdn = gen_w(LOWR * K, 0.03, 0.0004, 0.02, 101);
        let wup = gen_w(K * LOWR, 0.3, 0.0004, 0.02, 202);
        let m = Model { wn: up_bits(&wn), down: up_bits(&wdn), up: up_bits(&wup), inj_w: up_bits(&winj), x: up_bits(&x), inv: DeviceBuf::new(16 * HC * 4).unwrap() };
        let (set, cd, cu) = match pack(&m.down, &m.up, zero_trailer) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("hccheck small-coded: pack failed: {e}");
                return 2;
            }
        };
        println!("hccheck small-coded{}{}", if quick { " (quick)" } else { "" }, if zero_trailer { " [negative control: every trailer count zeroed]" } else { "" });
        for (name, c, key) in [("down", &cd, 1usize), ("up", &cu, 2usize)] {
            let r = set.report_of(key).unwrap();
            println!("  {name}: {}x{} base={} escapes={} esc_blocks={} raw_blocks={} of {}", c.n, c.k, c.base, r.escapes, r.esc_blocks, r.raw_blocks, r.blocks);
            if !zero_trailer && (r.raw_blocks == 0 || r.escapes == 0) {
                eprintln!("  {name}: the synthetic weights have no raw blocks / escapes: the check would be vacuous");
                return 2;
            }
        }
        let (mut total, mut bad) = (0usize, 0usize);
        let ts: Vec<usize> = if quick { vec![1, 2, 5, 16] } else { (1..=16).collect() };
        let variants: [(Option<&CodedMat>, Option<&CodedMat>); 4] = [(None, None), (Some(&cd), None), (None, Some(&cu)), (Some(&cd), Some(&cu))];
        let bufs = Bufs::new();
        for &t in &ts {
            ops::hc_stats(&s, m.x.as_ptr(), m.inv.as_ptr() as *mut f32, t, H, HC, EPS).unwrap();
            for with_inj in [true, false] {
                for ready in [true, false] {
                    bufs.poison();
                    call(&s, &m, None, None, with_inj, &bufs, 0, t, ready);
                    s.sync().unwrap();
                    let want = bufs.read(t);
                    for (cdn, cup) in &variants[1..] {
                        bufs.poison();
                        call(&s, &m, *cdn, *cup, with_inj, &bufs, 0, t, ready);
                        s.sync().unwrap();
                        let (n, d) = diff(&want, &bufs.read(t), with_inj);
                        total += n;
                        bad += d;
                        if d > 0 && !zero_trailer {
                            eprintln!("  T={t} inj={with_inj} ready={ready} down={} up={}: {d} of {n} words differ", cdn.is_some(), cup.is_some());
                        }
                    }
                }
            }
        }
        // row i of a 16-row call is a one-row call on row i, raw and coded
        let mut rows_bad = 0usize;
        let b1 = Bufs::new();
        ops::hc_stats(&s, m.x.as_ptr(), m.inv.as_ptr() as *mut f32, 16, H, HC, EPS).unwrap();
        let mut full: Vec<[Vec<u16>; 3]> = Vec::new();
        for (cdn, cup) in [(None, None), (Some(&cd), Some(&cu))] {
            bufs.poison();
            call(&s, &m, cdn, cup, true, &bufs, 0, 16, true);
            s.sync().unwrap();
            full.push(bufs.read(16));
        }
        for i in 0..16 {
            b1.poison();
            call(&s, &m, None, None, true, &b1, i, 1, true);
            s.sync().unwrap();
            let one = b1.read(1);
            for f in &full {
                for (j, w) in [LOWR, H, HC].iter().enumerate() {
                    total += w;
                    rows_bad += one[j].iter().zip(&f[j][i * w..(i + 1) * w]).filter(|(p, q)| p != q).count();
                }
            }
        }
        bad += rows_bad;
        println!("  row invariance (row i of T=16, raw and coded, == a T=1 call on row i): {rows_bad} words differ");
        let _ = &set;

        if zero_trailer {
            println!("{total} words compared, {bad} differ");
            println!("{}", if bad > 0 { "negative control: differences found, as it must (exit 1)" } else { "NEGATIVE CONTROL DID NOT FAIL: the check is vacuous" });
            return if bad > 0 { 1 } else { 3 };
        }
        let post_bad = match post_stats(&s, quick) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("hccheck small-coded: {e}");
                return 2;
            }
        };
        bad += post_bad;
        println!("{total} words compared (coded == raw), {bad} differ");
        if total == 0 || bad > 0 {
            println!("hccheck small-coded: FAIL");
            return 1;
        }
        println!("hccheck small-coded: PASS (coded == raw, bit for bit)");
        0
    }

    /// `hc_post_stats` against `hc_post` + `hc_stats`, T = 1..16 (the per-stream launch) and 17 (the
    /// one-block-per-row launch): out of place with stats, in place with stats, and without stats.
    /// Returns the number of words that differ.
    fn post_stats(s: &Stream, quick: bool) -> Result<usize, String> {
        let mut rng = Rng(5);
        let t_max = 17usize;
        let mut hyper = vec![0u16; t_max * K];
        for r in 0..t_max {
            for c in 0..HC {
                let sc = 0.2 + 3.0 * (rng.unit() + 1.0);
                for k in 0..H {
                    hyper[r * K + c * H + k] = f32_to_bf16(rng.unit() * sc);
                }
            }
        }
        let blk: Vec<u16> = (0..t_max * H).map(|_| f32_to_bf16(rng.unit())).collect();
        let injv: Vec<u16> = (0..t_max * HC).map(|_| f32_to_bf16(rng.unit() + 1.0)).collect();
        let (dh, db, di) = (up_bits(&hyper), up_bits(&blk), up_bits(&injv));
        let (ref_out, out, in_place) = (DeviceBuf::new(t_max * K * 2).unwrap(), DeviceBuf::new(t_max * K * 2).unwrap(), DeviceBuf::new(t_max * K * 2).unwrap());
        let (inv_ref, inv_a, inv_c) = (DeviceBuf::new(t_max * HC * 4).unwrap(), DeviceBuf::new(t_max * HC * 4).unwrap(), DeviceBuf::new(t_max * HC * 4).unwrap());
        let p = |b: &DeviceBuf| b.as_ptr() as *const c_void;
        let ts: Vec<usize> = if quick { vec![1, 3, 16, 17] } else { (1..=17).collect() };
        let (mut total, mut bad) = (0usize, 0usize);
        let f32s = |b: &DeviceBuf, n: usize| -> Vec<u32> {
            let mut v = vec![0f32; n];
            b.copy_to_host(&mut v).unwrap();
            v.into_iter().map(|f| f.to_bits()).collect()
        };
        for &t in &ts {
            ops::hc_post(s, p(&dh), p(&db), p(&di), ref_out.as_ptr(), t, H, HC).map_err(|e| format!("hc_post: cuda {e}"))?;
            ops::hc_stats(s, p(&ref_out), inv_ref.as_ptr() as *mut f32, t, H, HC, EPS).map_err(|e| format!("hc_stats: cuda {e}"))?;
            out.copy_from_host(&vec![0xa5a5u16; t_max * K]).unwrap();
            ops::hc_post_stats(s, p(&dh), p(&db), p(&di), out.as_ptr(), inv_a.as_ptr() as *mut f32, t, H, HC, EPS).map_err(|e| format!("hc_post_stats: cuda {e}"))?;
            s.sync().map_err(|e| format!("sync: cuda {e}"))?;
            let want = d2h(&ref_out, t * K);
            let want_inv = f32s(&inv_ref, t * HC);
            let cnt = |a: &[u16], b: &[u16]| a.iter().zip(b).filter(|(x, y)| x != y).count();
            let d_out = cnt(&want, &d2h(&out, t * K));
            let d_inv = want_inv.iter().zip(&f32s(&inv_a, t * HC)).filter(|(x, y)| x != y).count();
            // without stats: just hc_post, vectorised
            out.copy_from_host(&vec![0xa5a5u16; t_max * K]).unwrap();
            ops::hc_post_stats(s, p(&dh), p(&db), p(&di), out.as_ptr(), std::ptr::null_mut(), t, H, HC, EPS).map_err(|e| format!("hc_post_stats (no stats): cuda {e}"))?;
            s.sync().map_err(|e| format!("sync: cuda {e}"))?;
            let d_nostats = cnt(&want, &d2h(&out, t * K));
            // in place: out == hyper
            memcpy_async(in_place.as_ptr(), dh.as_ptr(), t * K * 2, MEMCPY_DEVICE_TO_DEVICE, s).map_err(|e| format!("copy: cuda {e}"))?;
            ops::hc_post_stats(s, in_place.as_ptr(), p(&db), p(&di), in_place.as_ptr(), inv_c.as_ptr() as *mut f32, t, H, HC, EPS).map_err(|e| format!("hc_post_stats (in place): cuda {e}"))?;
            s.sync().map_err(|e| format!("sync: cuda {e}"))?;
            let d_inplace = cnt(&want, &d2h(&in_place, t * K));
            let d_inv_c = want_inv.iter().zip(&f32s(&inv_c, t * HC)).filter(|(x, y)| x != y).count();
            let d = d_out + d_inv + d_nostats + d_inplace + d_inv_c;
            total += 3 * t * K + 2 * t * HC;
            bad += d;
            if d > 0 {
                eprintln!("  hc_post_stats T={t}: out {d_out}, inv {d_inv}, no-stats out {d_nostats}, in-place out {d_inplace}, inv {d_inv_c} words differ");
            }
        }
        println!("  hc_post_stats vs hc_post + hc_stats (T = {}): {total} words compared, {bad} differ", if quick { "1, 3, 16, 17" } else { "1..17" });
        Ok(bad)
    }

    fn median(v: &mut [f64]) -> f64 {
        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let n = v.len();
        if n % 2 == 1 {
            v[n / 2]
        } else {
            0.5 * (v[n / 2 - 1] + v[n / 2])
        }
    }

    fn read_bf16(path: &str, n: usize) -> Vec<u16> {
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        assert_eq!(bytes.len(), n * 2, "{path}: size");
        bytes.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect()
    }

    /// Raw against coded on real matrices.  Copies of the weights rotate over >= 768 MiB so no call is
    /// served from L2; each variant is `reps` calls captured into a CUDA graph (PDL edges included) and
    /// replayed in alternating order; the reported time is per call (the down and up kernel together).
    fn bench(args: &[String]) -> i32 {
        let sarg = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
        let (Some(fd), Some(fu)) = (sarg("--down"), sarg("--up")) else {
            eprintln!("usage: hccheck --small-coded --bench --down FILE --up FILE [--t 1,2,4,8,16] [--passes 9]");
            return 2;
        };
        let ts: Vec<usize> = sarg("--t").unwrap_or_else(|| "1,2,4,8,16".into()).split(',').map(|v| v.parse().unwrap()).collect();
        let passes: usize = sarg("--passes").map(|v| v.parse().unwrap()).unwrap_or(9);
        let s = Stream::new_nonblocking().expect("stream");
        let mut rng = Rng(9);
        let wdn = read_bf16(&fd, LOWR * K);
        let wup = read_bf16(&fu, K * LOWR);
        let mut x = vec![0u16; 16 * K];
        for r in 0..16 {
            for c in 0..HC {
                let sc = 0.2 + 3.0 * (rng.unit() + 1.0);
                for k in 0..H {
                    x[r * K + c * H + k] = f32_to_bf16(rng.unit() * sc);
                }
            }
        }
        let wn: Vec<u16> = (0..K).map(|_| f32_to_bf16(rng.unit() * 0.3)).collect();
        let winj: Vec<u16> = (0..HC * K).map(|_| f32_to_bf16(rng.unit() * 0.03)).collect();
        let m = Model { wn: up_bits(&wn), down: up_bits(&wdn), up: up_bits(&wup), inj_w: up_bits(&winj), x: up_bits(&x), inv: DeviceBuf::new(16 * HC * 4).unwrap() };
        let (set, cd, cu) = pack(&m.down, &m.up, false).expect("pack");
        let (rd, ru) = (set.report_of(1).unwrap(), set.report_of(2).unwrap());
        let raw_bytes = (2 * (LOWR * K * 2)) as f64;
        let bytes_of = |r: &coded::ItemReport| r.blocks as usize * coded::BLK + r.raw_blocks as usize * coded::RAW_BLK_BYTES;
        let stored = (bytes_of(rd) + bytes_of(ru)) as f64;
        println!(
            "down: base={} escapes={} ({:.4}%) raw_blocks={}/{} | up: base={} escapes={} ({:.4}%) raw_blocks={}/{} | stored/raw bytes={:.4}",
            cd.base, rd.escapes, 100.0 * rd.escapes as f64 / (LOWR * K) as f64, rd.raw_blocks, rd.blocks,
            cu.base, ru.escapes, 100.0 * ru.escapes as f64 / (LOWR * K) as f64, ru.raw_blocks, ru.blocks, stored / raw_bytes
        );
        let ncopy = ((768.0 * 1048576.0 / raw_bytes).ceil() as usize).max(2);
        let copy = |src: *const c_void, n: usize| {
            let d = DeviceBuf::new(n.max(256)).unwrap();
            memcpy_async(d.as_ptr(), src, n, MEMCPY_DEVICE_TO_DEVICE, &s).unwrap();
            d
        };
        let raws: Vec<(DeviceBuf, DeviceBuf)> = (0..ncopy).map(|_| (copy(m.down.as_ptr(), LOWR * K * 2), copy(m.up.as_ptr(), K * LOWR * 2))).collect();
        let cws: Vec<[(DeviceBuf, DeviceBuf); 2]> = (0..ncopy)
            .map(|_| {
                [
                    (copy(cd.cw, rd.blocks as usize * coded::BLK), copy(cd.rawtab, rd.raw_blocks as usize * coded::RAW_BLK_BYTES)),
                    (copy(cu.cw, ru.blocks as usize * coded::BLK), copy(cu.rawtab, ru.raw_blocks as usize * coded::RAW_BLK_BYTES)),
                ]
            })
            .collect();
        s.sync().unwrap();
        let names = ["raw/raw", "coded down", "coded up", "coded/coded"];
        let mut status = 0;
        let b = Bufs::new();
        for &t in &ts {
            ops::hc_stats(&s, m.x.as_ptr(), m.inv.as_ptr() as *mut f32, t, H, HC, EPS).unwrap();
            let cm = |i: usize, which: usize| CodedMat { cw: cws[i % ncopy][which].0.as_ptr(), rawtab: cws[i % ncopy][which].1.as_ptr(), ..[cd, cu][which] };
            let launch = |i: usize, v: usize| {
                let (cdn, cup) = (if v & 1 == 1 { Some(cm(i, 0)) } else { None }, if v & 2 == 2 { Some(cm(i, 1)) } else { None });
                let xp = m.x.as_ptr() as *const c_void;
                ops::hc_fused_small(
                    &s, xp, m.wn.as_ptr() as *const c_void, raws[i % ncopy].0.as_ptr() as *const c_void, raws[i % ncopy].1.as_ptr() as *const c_void,
                    m.inj_w.as_ptr() as *const c_void, cdn.as_ref(), cup.as_ref(), b.low.as_ptr(), b.mixed.as_ptr(), b.inj.as_ptr(),
                    m.inv.as_ptr() as *mut f32, true, t, H, HC, LOWR, EPS,
                )
                .unwrap();
            };
            // bitwise check on copy 0
            let mut want = None;
            let mut bitdiff = 0usize;
            for v in 0..4 {
                b.poison();
                launch(0, v);
                s.sync().unwrap();
                let got = b.read(t);
                match &want {
                    None => want = Some(got),
                    Some(w) => bitdiff += diff(w, &got, true).1,
                }
            }
            if bitdiff > 0 {
                status = 1;
            }
            let reps = 200;
            let mut graphs = Vec::new();
            for v in 0..4 {
                s.begin_capture().unwrap();
                for i in 0..reps {
                    launch(i, v);
                }
                let g = s.end_capture().unwrap();
                g.launch(&s).unwrap();
                graphs.push(g);
            }
            s.sync().unwrap();
            let mut tm = vec![Vec::new(); 4];
            let mut rat = Vec::new();
            for pass in 0..passes {
                let mut us = [0f64; 4];
                for j in 0..4 {
                    let v = if pass & 1 == 1 { 3 - j } else { j };
                    let t0 = Instant::now();
                    graphs[v].launch(&s).unwrap();
                    s.sync().unwrap();
                    us[v] = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
                }
                for v in 0..4 {
                    tm[v].push(us[v]);
                }
                rat.push(us[3] / us[0]);
            }
            let med: Vec<f64> = tm.iter().map(|v| median(&mut v.clone())).collect();
            let (rmin, rmax) = (rat.iter().cloned().fold(f64::MAX, f64::min), rat.iter().cloned().fold(0.0, f64::max));
            println!(
                "  T={t:2}: {} {:7.2} us | {} {:7.2} | {} {:7.2} | {} {:7.2} us | coded/raw {:.3} [{rmin:.3}..{rmax:.3}], saved {:6.2} us | bitdiff {bitdiff}",
                names[0], med[0], names[1], med[1], names[2], med[2], names[3], med[3], median(&mut rat.clone()), med[0] - med[3]
            );
        }
        status
    }
}
