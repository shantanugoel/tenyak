//! Kernel-level check of the quantised KV cache (`--kv-cache-dtype fp8 |
//! nvfp4`, `kernels/tenyak_kvq.cuh`).
//!
//! For each format and two shapes (the real model's 2 kv heads x 256 and the
//! tiny model's 2 x 64):
//!
//! 1. **Quantise on write.**  Rows of K/V with magnitudes over 1e-36..1e3
//!    (zero rows, an outlier row, a zero block, f32-subnormal scales) are
//!    written by the cache-write kernel into slot 1 of a two-slot cache with
//!    an odd per-slot stride; every byte (values, block scales, row scales,
//!    padding) must equal a host transcription of the format.  Control: the
//!    same reference with round-toward-zero instead of round-to-nearest-even
//!    must disagree.
//! 2. **Dequantise in the attention.**  Attention over the quantised cache
//!    must be bit-identical to attention over a bf16 cache holding the host's
//!    dequantised values, on every path: decode (T = 1, split over chunks),
//!    a speculative verify's rows (T = 8, the row-invariant split), T = 40
//!    (rows sharing the split), and T = 128 on the FMA kernel and on the
//!    tensor-core kernel.  Each verify row must also equal its own one-row
//!    call.  Control: one selected row's K scale x64 in the quantised cache
//!    must change the output.
//! 3. **Numbers** (informational): SQNR of the dequantised K/V and the
//!    attention output's relative error against the original bf16 cache.
//!
//! ```text
//! ./target/release/kvqcheck [--ctx 4096]
//! ```

use std::os::raw::c_void;

use tenyak_cuda::kernels::{self, KvDtype};
use tenyak_cuda::nvfp4::{e2m1_code, e2m1_value, e4m3_to_f32, f32_to_e4m3};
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
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(|v| v.parse().unwrap()).unwrap_or(d)
}

fn rb(x: f32) -> f32 {
    bf16_to_f32(f32_to_bf16(x))
}

/// E4M3 with round-toward-zero (the control's wrong rounding).
fn f32_to_e4m3_rtz(x: f32) -> u8 {
    let c = f32_to_e4m3(x);
    // step back one code when RNE rounded away from zero
    if c & 0x7f != 0 && e4m3_to_f32(c).abs() > x.abs() { c - 1 } else { c }
}

/// The host transcription of one token row (`hkv` heads of `d` values) in
/// `fmt`, `row` bytes long.  `rtz`: the control's rounding.
fn quantise_row(fmt: KvDtype, x: &[f32], hkv: usize, d: usize, row: usize, rtz: bool) -> Vec<u8> {
    let mut out = vec![0u8; row];
    let e4 = |v: f32| if rtz { f32_to_e4m3_rtz(v) } else { f32_to_e4m3(v) };
    let hb = if fmt == KvDtype::Nvfp4 { d / 2 } else { d };
    let bs_off = hkv * hb;
    let rs_off = bs_off + if fmt == KvDtype::Nvfp4 { hkv * (d / 16) } else { 0 };
    for h in 0..hkv {
        let v = &x[h * d..(h + 1) * d];
        let amax = v.iter().fold(0f32, |a, x| a.max(x.abs()));
        match fmt {
            KvDtype::Fp8 => {
                let rs = amax / 448.0;
                for i in 0..d {
                    out[h * d + i] = if amax > 0.0 { e4(v[i] / rs) } else { 0 };
                }
                out[rs_off + h * 4..rs_off + h * 4 + 4].copy_from_slice(&rs.to_le_bytes());
            }
            KvDtype::Nvfp4 => {
                let rs = amax / 2688.0;
                for b in 0..d / 16 {
                    let blk = &v[b * 16..(b + 1) * 16];
                    let ab = blk.iter().fold(0f32, |a, x| a.max(x.abs()));
                    let (mut sb, mut se) = (0u8, 0f32);
                    if ab > 0.0 {
                        sb = e4(ab / (6.0 * rs));
                        if sb == 0 {
                            sb = 1;
                        }
                        se = e4m3_to_f32(sb) * rs;
                    }
                    for i in (0..16).step_by(2) {
                        let c = |x: f32| if ab > 0.0 { e2m1_code(x / se) } else { 0 };
                        out[h * hb + (b * 16 + i) / 2] = (c(blk[i]) | (c(blk[i + 1]) << 4)) as u8;
                    }
                    out[bs_off + h * (d / 16) + b] = sb;
                }
                out[rs_off + h * 4..rs_off + h * 4 + 4].copy_from_slice(&rs.to_le_bytes());
            }
            KvDtype::Bf16 => unreachable!(),
        }
    }
    out
}

/// The values every kernel reads out of a quantised row.
fn dequantise_row(fmt: KvDtype, q: &[u8], hkv: usize, d: usize) -> Vec<f32> {
    let hb = if fmt == KvDtype::Nvfp4 { d / 2 } else { d };
    let bs_off = hkv * hb;
    let rs_off = bs_off + if fmt == KvDtype::Nvfp4 { hkv * (d / 16) } else { 0 };
    let mut out = vec![0f32; hkv * d];
    for h in 0..hkv {
        let rs = f32::from_le_bytes(q[rs_off + h * 4..rs_off + h * 4 + 4].try_into().unwrap());
        for i in 0..d {
            let m = match fmt {
                KvDtype::Fp8 => e4m3_to_f32(q[h * d + i]),
                _ => {
                    let byte = q[h * hb + i / 2];
                    let code = if i % 2 == 0 { byte & 0xf } else { byte >> 4 };
                    e2m1_value(code as u32) * e4m3_to_f32(q[bs_off + h * (d / 16) + i / 16])
                }
            };
            out[h * d + i] = rb(m * rs);
        }
    }
    out
}

fn sqnr(a: &[f32], b: &[f32]) -> f64 {
    let (mut s, mut e) = (0f64, 0f64);
    for (x, y) in a.iter().zip(b) {
        s += (*x as f64).powi(2);
        e += (*x as f64 - *y as f64).powi(2);
    }
    10.0 * (s / e.max(1e-300)).log10()
}

struct Shape {
    hq: usize,
    hkv: usize,
    d: usize,
    budget: usize,
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let ctx = arg(&args, "--ctx", 4096);
    let s = Stream::new().unwrap();
    let mut fails = 0usize;
    let mut controls = 0usize;
    let mut fail = |what: String| {
        println!("FAIL {what}");
        fails += 1;
    };
    let up = |bytes: &[u8]| {
        let b = DeviceBuf::new(bytes.len().max(4)).unwrap();
        b.copy_from_host(bytes).unwrap();
        b
    };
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

    for shape in [Shape { hq: 16, hkv: 2, d: 256, budget: 2048 }, Shape { hq: 4, hkv: 2, d: 64, budget: 256 }] {
        let (hq, hkv, d, budget, ratio) = (shape.hq, shape.hkv, shape.d, shape.budget, 4usize);
        let w = budget + ratio - 1;
        let max_len = ctx + 8;
        let mut rng = Rng(7 + d as u64);
        // K/V [ctx][hkv][d]: a per-(token, head) magnitude over 1e-3..30, plus
        // special rows
        let gen = |rng: &mut Rng| -> Vec<f32> {
            let mut x = vec![0f32; ctx * hkv * d];
            for t in 0..ctx {
                for h in 0..hkv {
                    let mag = 10f32.powf(rng.unit() * 2.25 - 0.75);
                    for i in 0..d {
                        x[(t * hkv + h) * d + i] = rb(rng.unit() * mag);
                    }
                }
            }
            let row = |t: usize, h: usize| (t * hkv + h) * d;
            x[row(5, 0)..row(5, 0) + d].fill(0.0); // an all-zero head row
            for i in 0..d {
                x[row(6, 1) + i] = rb(0.01 * rng.unit()); // an outlier among small values
                x[row(7, 0) + i] = rb(1e-36 * rng.unit()); // f32-subnormal scales
            }
            x[row(6, 1) + 3] = 1000.0;
            x[row(8, 1)..row(8, 1) + 16].fill(0.0); // a zero block in a live row
            x
        };
        let kc = gen(&mut rng);
        let vc = gen(&mut rng);
        let t_max = 128usize;
        let p0 = ctx - t_max;
        let qv: Vec<f32> = (0..t_max * hq * d).map(|_| rb(rng.unit() * 0.6)).collect();
        // selections, as qsatccheck builds them (top groups + the tail group)
        let gsel = budget / ratio;
        let mut idx = vec![-1i32; t_max * w];
        for r in 0..t_max {
            let p = p0 + r;
            let qc = p + 1;
            let cg = qc / ratio;
            let mut gs: Vec<(u64, usize)> = (0..cg).map(|g| (Rng(g as u64 * 31 + (p as u64 / 16)).next_u64(), g)).collect();
            gs.sort();
            for (j, &(_, g)) in gs.iter().take(gsel.min(cg)).enumerate() {
                for e in 0..ratio {
                    idx[r * w + j * ratio + e] = (g * ratio + e) as i32;
                }
            }
            // always select the special rows' group (tokens 4..8)
            for e in 0..ratio {
                idx[r * w + e] = (4 + e) as i32;
                idx[r * w + ratio + e] = (8 + e) as i32;
            }
            for e in 0..ratio - 1 {
                let tp = cg * ratio + e;
                idx[r * w + budget + e] = if tp < qc { tp as i32 } else { -1 };
            }
        }
        let seld = up_i(&idx);
        let q = up_bf(&qv);

        for fmt in [KvDtype::Fp8, KvDtype::Nvfp4] {
            let tag = format!("{} hkv={hkv} d={d}", fmt.name());
            let row = fmt.row_bytes(hkv, d).expect("row bytes");
            // an odd per-slot stride (a multiple of 16): the kernels must take it, not max_len
            let slot_bytes = max_len * row + 16 * 37;
            let kq = DeviceBuf::new(2 * slot_bytes).unwrap();
            let vq = DeviceBuf::new(2 * slot_bytes).unwrap();
            kq.zero().unwrap();
            vq.zero().unwrap();
            let kvlen = up_i(&[0, 0]);
            // 1. write every row into slot 1 (in chunks, as prefill does)
            let kd = up_bf(&kc);
            let vd = up_bf(&vc);
            for c0 in (0..ctx).step_by(1000) {
                let n = 1000.min(ctx - c0);
                let slot = up_i(&vec![1i32; n]);
                let pos = up_i(&(c0..c0 + n).map(|p| p as i32).collect::<Vec<_>>());
                kernels::qsa_kv_write(
                    &s,
                    unsafe { kd.as_ptr().add(c0 * hkv * d * 2) } as *const c_void,
                    unsafe { vd.as_ptr().add(c0 * hkv * d * 2) } as *const c_void,
                    kq.as_ptr(), vq.as_ptr(), slot.as_ptr() as *const i32, pos.as_ptr() as *const i32,
                    kvlen.as_ptr() as *mut i32, n, hkv, d, max_len, fmt, slot_bytes,
                )
                .unwrap();
            }
            s.sync().unwrap();
            let mut kb = vec![0u8; 2 * slot_bytes];
            let mut vb = vec![0u8; 2 * slot_bytes];
            kq.copy_to_host(&mut kb).unwrap();
            vq.copy_to_host(&mut vb).unwrap();
            let (mut bad, mut bad_rtz, mut other) = (0usize, 0usize, 0usize);
            let mut kdq = vec![0f32; ctx * hkv * d];
            let mut vdq = vec![0f32; ctx * hkv * d];
            for (src, bytes, dq) in [(&kc, &kb, &mut kdq), (&vc, &vb, &mut vdq)] {
                other += bytes[..slot_bytes].iter().filter(|&&b| b != 0).count();
                for t in 0..ctx {
                    let x = &src[t * hkv * d..(t + 1) * hkv * d];
                    let got = &bytes[slot_bytes + t * row..slot_bytes + (t + 1) * row];
                    let want = quantise_row(fmt, x, hkv, d, row, false);
                    let rtz = quantise_row(fmt, x, hkv, d, row, true);
                    bad += got.iter().zip(&want).filter(|(a, b)| a != b).count();
                    bad_rtz += got.iter().zip(&rtz).filter(|(a, b)| a != b).count();
                    dq[t * hkv * d..(t + 1) * hkv * d].copy_from_slice(&dequantise_row(fmt, got, hkv, d));
                }
            }
            let total = 2 * ctx * row;
            if bad != 0 || other != 0 {
                fail(format!("{tag}: write: {bad} of {total} bytes differ from the host reference, {other} bytes of slot 0 touched"));
            } else {
                println!("ok   {tag}: write: all {total} bytes ({ctx} rows of K and V, {row} B each) equal the host reference");
            }
            if bad_rtz > 0 {
                controls += 1;
                println!("ok   CONTROL {tag}: a round-toward-zero reference differs in {bad_rtz} bytes (caught)");
            } else {
                fail(format!("{tag}: CONTROL: a round-toward-zero reference is not told apart"));
            }
            println!(
                "     {tag}: SQNR K {:.2} dB, V {:.2} dB",
                sqnr(&kc[..], &kdq[..]),
                sqnr(&vc[..], &vdq[..])
            );

            // 2. attention: quantised cache vs a bf16 cache of the dequantised values
            let kbf = DeviceBuf::new(2 * max_len * hkv * d * 2).unwrap();
            let vbf = DeviceBuf::new(2 * max_len * hkv * d * 2).unwrap();
            let put = |dst: &DeviceBuf, x: &[f32]| {
                let mut all = vec![0f32; 2 * max_len * hkv * d];
                all[max_len * hkv * d..max_len * hkv * d + x.len()].copy_from_slice(x);
                let bits: Vec<u16> = all.iter().map(|v| f32_to_bf16(*v)).collect();
                dst.copy_from_host(&bits).unwrap();
            };
            put(&kbf, &kdq);
            put(&vbf, &vdq);
            let korig = DeviceBuf::new(2 * max_len * hkv * d * 2).unwrap();
            let vorig = DeviceBuf::new(2 * max_len * hkv * d * 2).unwrap();
            put(&korig, &kc);
            put(&vorig, &vc);
            let kq_dq = up_bf(&kdq);
            let vq_dq = up_bf(&vdq);
            // run `t` query rows starting at row r0 of the 128; `quant`: which cache
            let run = |cache: u8, mode: &str, r0: usize, t: usize, kqb: &DeviceBuf, vqb: &DeviceBuf| -> Vec<u16> {
                std::env::set_var("TENYAK_QSA_ATTN", mode);
                let out = DeviceBuf::new(t * hq * d * 2).unwrap();
                let qrows = unsafe { q.as_ptr().add(r0 * hq * d * 2) } as *const c_void;
                // the call writes its own rows first: give each cache what it
                // holds (the quantised cache re-quantises the original rows
                // into the same bytes)
                let (ksrc, vsrc) = if cache == 1 { (&kq_dq, &vq_dq) } else { (&kd, &vd) };
                let at = (p0 + r0) * hkv * d * 2;
                let (kr, vr) = (unsafe { ksrc.as_ptr().add(at) }, unsafe { vsrc.as_ptr().add(at) });
                let slot = up_i(&vec![1i32; t]);
                let pos = up_i(&(0..t).map(|r| (p0 + r0 + r) as i32).collect::<Vec<_>>());
                let kl = up_i(&[0, (p0 + r0) as i32]);
                // every row is in the cache already; T rows' outputs (gate off)
                let sel = unsafe { (seld.as_ptr() as *const i32).add(r0 * w) };
                let (kcache, vcache, dt, sb) = match cache {
                    0 => (kqb.as_ptr(), vqb.as_ptr(), fmt, slot_bytes),
                    1 => (kbf.as_ptr(), vbf.as_ptr(), KvDtype::Bf16, 0),
                    _ => (korig.as_ptr(), vorig.as_ptr(), KvDtype::Bf16, 0),
                };
                let ws_bytes = kernels::qsa_attention_workspace_bytes(t, 2, hq, hkv, d, w);
                let ws = DeviceBuf::new(ws_bytes.max(256)).unwrap();
                kernels::qsa_attention_gated_kv(
                    &s, qrows, kr as *const c_void, vr as *const c_void, sel, kcache, vcache,
                    slot.as_ptr() as *const i32, pos.as_ptr() as *const i32, kl.as_ptr() as *mut i32,
                    out.as_ptr(), t, 2, max_len, hq, hkv, d, w, std::ptr::null(), 0, dt, sb,
                    ws.as_ptr(), ws_bytes,
                )
                .unwrap();
                s.sync().unwrap();
                std::env::remove_var("TENYAK_QSA_ATTN");
                let mut bits = vec![0u16; t * hq * d];
                out.copy_to_host(&mut bits).unwrap();
                bits
            };
            let mut outs = Vec::new();
            for (name, mode, t) in [("decode T=1", "fma", 1), ("verify T=8", "fma", 8), ("T=40", "fma", 40),
                                     ("FMA T=128", "fma", 128), ("tensor-core T=128", "tc", 128)] {
                let a = run(0, mode, 0, t, &kq, &vq);
                let b = run(1, mode, 0, t, &kq, &vq);
                let n = a.iter().zip(&b).filter(|(x, y)| x != y).count();
                if n == 0 {
                    println!("ok   {tag}: {name}: quantised cache == bf16 cache of its values, bit for bit ({} outputs)", a.len());
                } else {
                    fail(format!("{tag}: {name}: {n} of {} outputs differ from the bf16 cache of the dequantised values", a.len()));
                }
                outs.push((name, mode, t, a));
            }
            // a verify's rows == their own one-row calls
            let v8 = &outs[1].3;
            let mut n = 0;
            for r in 0..8 {
                let one = run(0, "fma", r, 1, &kq, &vq);
                n += one.iter().zip(&v8[r * hq * d..(r + 1) * hq * d]).filter(|(x, y)| x != y).count();
            }
            if n == 0 {
                println!("ok   {tag}: each of the 8 verify rows == its own one-row call");
            } else {
                fail(format!("{tag}: verify rows differ from one-row calls in {n} outputs"));
            }
            // quality against the original bf16 cache (informational)
            let orig = run(2, "tc", 0, 128, &kq, &vq);
            let (mut se, mut sa) = (0f64, 0f64);
            for (x, y) in outs[4].3.iter().zip(&orig) {
                let (x, y) = (bf16_to_f32(*x) as f64, bf16_to_f32(*y) as f64);
                se += (x - y) * (x - y);
                sa += y * y;
            }
            println!("     {tag}: attention output vs the original bf16 cache: rel rms {:.3e}", (se / sa.max(1e-300)).sqrt());

            // control: one selected row's K scale (row 9, head 0) x64, which
            // moves its score far enough to show in every query's output
            let rs_off = hkv * if fmt == KvDtype::Nvfp4 { d / 2 + d / 16 } else { d };
            let mut kb2 = kb.clone();
            let at = slot_bytes + 9 * row + rs_off;
            let rsv = f32::from_le_bytes(kb2[at..at + 4].try_into().unwrap()) * 64.0;
            kb2[at..at + 4].copy_from_slice(&rsv.to_le_bytes());
            let kbad = up(&kb2);
            for (name, mode, t, good) in [&outs[0], &outs[4]] {
                let a = run(0, mode, 0, *t, &kbad, &vq);
                let n = a.iter().zip(good).filter(|(x, y)| x != y).count();
                if n > 0 {
                    controls += 1;
                    println!("ok   CONTROL {tag}: {name}: a row scale x64 changes {n} outputs (caught)");
                } else {
                    fail(format!("{tag}: CONTROL {name}: a row scale x64 is not seen"));
                }
            }
        }
    }
    println!("{controls} negative controls caught");
    if fails == 0 {
        println!("kvqcheck: PASS");
    } else {
        println!("kvqcheck: FAIL ({fails})");
        std::process::exit(1);
    }
}
