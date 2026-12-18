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
//!    call.  The 16 x 2 x 256 shape at T = 128 proves the real TC arm (on the
//!    quantised cache and its dequantised bf16 twin) and the FMA arm through
//!    `QsaRan`; the 4 x 2 x 64 shape proves that a TC request falls back to FMA.
//!    Control: one selected row's K scale x64 in the quantised cache must
//!    change the output.
//! 3. **Numbers** (informational): SQNR of the dequantised K/V and the
//!    attention output's relative error against the original bf16 cache.
//!
//! 4. **Inkling-2-Mini's global-attention KV** (`--kv-cache-dtype fp8`,
//!    issue #62; `inkling_arm`): the same write / read contract through
//!    `ty_inkling_qkvr_prep`, `_attn_decode` and `_attn_prefill`, at four
//!    shapes that between them reach every kernel instantiation (the real
//!    model's 24 x 8 x 128 and the 5-rep 40 x 8 x 128 fallback, the tiny
//!    model's 4 x 2 x 64, and a 4 x 2 x 96 one for the SIMT prefill).  The
//!    fp8 cache is written by the fused prep kernel from the same inputs as a
//!    bf16 cache, and every byte must equal the host quantisation of the bf16
//!    cache's row; decode, verify rows and prefill over it must equal, bit for
//!    bit, the same call over a bf16 cache holding the dequantised rows.
//!    Controls: round-toward-zero, a scale x64 on one attended row (K and V),
//!    and the launchers' refusals.
//!
//! ```text
//! ./target/release/kvqcheck [--ctx 4096]
//! ```

use std::os::raw::c_void;

use tenyak_cuda::kernels::{self, KvDtype, QsaAttnMode, QsaAttnOpts, QsaCombine, QsaRan};
use tenyak_cuda::nvfp4::{e2m1_code, e2m1_value, e4m3_to_f32, f32_to_e4m3};
use tenyak_cuda::testutil::{diff, download};
use tenyak_cuda::{bf16_to_f32, dflash, f32_to_bf16, inkling2, DeviceBuf, Stream};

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

#[derive(Default)]
struct PathTally {
    tc: usize,
    fma_single: usize,
    fma_split: usize,
    unexpected: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ArmKind {
    Tc,
    FmaSingle,
    FmaSplit,
}

fn arm_kind(ran: QsaRan) -> Option<ArmKind> {
    if ran.legacy {
        return None;
    }
    if ran.tc && !ran.fma_single && !ran.fma_split && !ran.comb_online && !ran.comb_twopass {
        Some(ArmKind::Tc)
    } else if ran.fma_single && !ran.tc && !ran.fma_split && !ran.comb_online && !ran.comb_twopass {
        Some(ArmKind::FmaSingle)
    } else if ran.fma_split && ran.comb_twopass && !ran.comb_online && !ran.tc && !ran.fma_single {
        Some(ArmKind::FmaSplit)
    } else {
        None
    }
}

fn tally(t: &mut PathTally, ran: QsaRan) {
    match arm_kind(ran) {
        Some(ArmKind::Tc) => t.tc += 1,
        Some(ArmKind::FmaSingle) => t.fma_single += 1,
        Some(ArmKind::FmaSplit) => t.fma_split += 1,
        None => t.unexpected += 1,
    }
}

fn verify_expected(ran: QsaRan, want: ArmKind) -> bool {
    arm_kind(ran) == Some(want)
}

/// The two-arm verifier for the T=128 case: a TC request must take TC and an FMA request FMA.
fn verify_tc_and_fma(tc: QsaRan, fma: QsaRan) -> bool {
    verify_expected(tc, ArmKind::Tc) && verify_expected(fma, ArmKind::FmaSingle)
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

/// One Inkling shape of `inkling_arm`.
struct InkShape {
    name: &'static str,
    nq: usize,
    nkv: usize,
    hd: usize,
    /// cache length (the 5-rep and hd-96 shapes use fewer keys: the kernels they add are not
    /// length-sensitive)
    ctx: usize,
    /// run the prefill (T = 40 and 128 rows) over the cache
    prefill: bool,
}

/// Issue #62: Inkling-2-Mini's fp8 global KV cache against its own bf16 cache (see the
/// module doc).  Returns (failures, controls caught).
fn inkling_arm(s: &Stream, ctx_arg: usize) -> (usize, usize) {
    const REL: usize = 1024; // rel_extent
    const DREL: usize = 16;
    const MAX_SPLITS: usize = 48; // the engine's ATTN_DEC_MAX_SPLITS
    let (mut fails, mut controls) = (0usize, 0usize);
    let mut fail = |what: String| {
        println!("FAIL {what}");
        fails += 1;
    };
    let up_u8 = |bytes: &[u8]| {
        let b = DeviceBuf::new(bytes.len().max(4)).unwrap();
        b.copy_from_host(bytes).unwrap();
        b
    };
    let up_bf = |v: &[f32]| {
        let bits: Vec<u16> = v.iter().map(|x| f32_to_bf16(*x)).collect();
        let b = DeviceBuf::new((bits.len() * 2).max(4)).unwrap();
        b.copy_from_host(&bits).unwrap();
        b
    };
    let up_i = |v: &[i32]| {
        let b = DeviceBuf::new(v.len() * 4).unwrap();
        b.copy_from_host(v).unwrap();
        b
    };
    let up_f = |v: &[f32]| {
        let b = DeviceBuf::new(v.len() * 4).unwrap();
        b.copy_from_host(v).unwrap();
        b
    };
    let shapes = [
        InkShape { name: "A 24x8x128 (GQA<3>, MMA<128>)", nq: 24, nkv: 8, hd: 128, ctx: ctx_arg, prefill: true },
        InkShape { name: "B 40x8x128 (5 reps: per-head 128)", nq: 40, nkv: 8, hd: 128, ctx: ctx_arg.min(512), prefill: false },
        InkShape { name: "C 4x2x64 (tiny: generic decode, MMA<64>)", nq: 4, nkv: 2, hd: 64, ctx: ctx_arg, prefill: true },
        InkShape { name: "D 4x2x96 (SIMT prefill)", nq: 4, nkv: 2, hd: 96, ctx: ctx_arg.min(512), prefill: true },
    ];
    for sh in &shapes {
        let (nq, nkv, hd, ctx) = (sh.nq, sh.nkv, sh.hd, sh.ctx);
        let tag = format!("inkling {}", sh.name);
        let max_len = ctx + 8;
        let row = KvDtype::Fp8.row_bytes(nkv, hd).expect("fp8 row bytes");
        let row_bf = nkv * hd * 2;
        // odd per-slot strides (multiples of 16): the kernels must take them, not max_len
        let slot_fp8 = max_len * row + 16 * 37;
        let slot_bf = max_len * row_bf + 16 * 37;
        let mut rng = Rng(11 + (hd * 1000 + nq) as u64);

        // ---- 1. write: K/V [ctx][nkv][hd] through the fused prep kernel, into slot 1 of a
        // bf16 cache and of an fp8 cache
        let gen = |rng: &mut Rng, v: bool| -> Vec<f32> {
            let mut x = vec![0f32; ctx * nkv * hd];
            for t in 0..ctx {
                for h in 0..nkv {
                    let mag = 10f32.powf(rng.unit() * 2.25 - 0.75);
                    for i in 0..hd {
                        x[(t * nkv + h) * hd + i] = rb(rng.unit() * mag);
                    }
                }
            }
            let at = |t: usize, h: usize| (t * nkv + h) * hd;
            x[at(5, 0)..at(5, 0) + hd].fill(0.0); // an all-zero head row
            for i in 0..hd {
                x[at(6, 1) + i] = rb(0.01 * rng.unit()); // an outlier among small values
                if !v {
                    x[at(7, 0) + i] = rb(1e-36 * rng.unit()); // f32-subnormal scales (V is RMS-normed back up)
                }
            }
            x[at(6, 1) + 3] = 1000.0;
            x[at(8, 1)..at(8, 1) + 16].fill(0.0); // a zero block in a live row
            x
        };
        let kin = gen(&mut rng, false);
        let vin = gen(&mut rng, true);
        let kd = up_bf(&kin);
        let vd = up_bf(&vin);
        let q_scale = up_bf(&vec![1.0f32; nq * hd]);
        let rel_scale = up_bf(&vec![1.0f32; nq * DREL]);
        let kb_cache = DeviceBuf::new(2 * slot_bf).unwrap();
        let vb_cache = DeviceBuf::new(2 * slot_bf).unwrap();
        let kq_cache = DeviceBuf::new(2 * slot_fp8).unwrap();
        let vq_cache = DeviceBuf::new(2 * slot_fp8).unwrap();
        for b in [&kb_cache, &vb_cache, &kq_cache, &vq_cache] {
            b.zero().unwrap();
        }
        for (dt, kc, vc, sb) in [
            (KvDtype::Bf16, &kb_cache, &vb_cache, slot_bf),
            (KvDtype::Fp8, &kq_cache, &vq_cache, slot_fp8),
        ] {
            for c0 in (0..ctx).step_by(1000) {
                let n = 1000.min(ctx - c0);
                let slot = up_i(&vec![1i32; n]);
                let pos = up_i(&(c0..c0 + n).map(|p| p as i32).collect::<Vec<_>>());
                // q is clipped in place: a fresh one per call
                let qd = up_bf(&(0..n * nq * hd).map(|_| rb(rng.unit() * 0.6)).collect::<Vec<_>>());
                inkling2::qkvr_prep(
                    s,
                    qd.as_ptr(),
                    unsafe { kd.as_ptr().add(c0 * nkv * hd * 2) },
                    unsafe { vd.as_ptr().add(c0 * nkv * hd * 2) },
                    std::ptr::null_mut(),
                    q_scale.as_ptr() as *const c_void,
                    rel_scale.as_ptr() as *const c_void,
                    kc.as_ptr(),
                    vc.as_ptr(),
                    slot.as_ptr() as *const i32,
                    pos.as_ptr() as *const i32,
                    n,
                    nq,
                    nkv,
                    hd,
                    0,
                    0,
                    dt,
                    sb as i64,
                    22.6,
                    22.6,
                    true,
                    8192.0,
                    0.1,
                    1e-6,
                )
                .unwrap_or_else(|e| panic!("{tag}: qkvr_prep {} failed: {e}", dt.name()));
            }
        }
        s.sync().unwrap();
        let dl = |b: &DeviceBuf, n: usize| {
            let mut v = vec![0u8; n];
            b.copy_to_host(&mut v).unwrap();
            v
        };
        let (kbb, vbb) = (dl(&kb_cache, 2 * slot_bf), dl(&vb_cache, 2 * slot_bf));
        let (kqb, vqb) = (dl(&kq_cache, 2 * slot_fp8), dl(&vq_cache, 2 * slot_fp8));
        let bf_row = |bytes: &[u8], t: usize| -> Vec<f32> {
            let o = slot_bf + t * row_bf;
            (0..nkv * hd).map(|i| bf16_to_f32(u16::from_le_bytes([bytes[o + 2 * i], bytes[o + 2 * i + 1]]))).collect()
        };
        let (mut bad, mut bad_rtz, mut other) = (0usize, 0usize, 0usize);
        // the dequantised rows, placed in a bf16 cache of the same layout as the bf16 one
        let mut kdq_bytes = vec![0u8; 2 * slot_bf];
        let mut vdq_bytes = vec![0u8; 2 * slot_bf];
        let (mut kdq, mut vdq, mut korig, mut vorig) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (bf_bytes, fq_bytes, dq_bytes, dq, orig) in [
            (&kbb, &kqb, &mut kdq_bytes, &mut kdq, &mut korig),
            (&vbb, &vqb, &mut vdq_bytes, &mut vdq, &mut vorig),
        ] {
            other += fq_bytes[..slot_fp8].iter().filter(|&&b| b != 0).count();
            for t in 0..ctx {
                let x = bf_row(bf_bytes, t);
                let got = &fq_bytes[slot_fp8 + t * row..slot_fp8 + (t + 1) * row];
                let want = quantise_row(KvDtype::Fp8, &x, nkv, hd, row, false);
                let rtz = quantise_row(KvDtype::Fp8, &x, nkv, hd, row, true);
                bad += got.iter().zip(&want).filter(|(a, b)| a != b).count();
                bad_rtz += got.iter().zip(&rtz).filter(|(a, b)| a != b).count();
                let d = dequantise_row(KvDtype::Fp8, got, nkv, hd);
                for (i, v) in d.iter().enumerate() {
                    let o = slot_bf + t * row_bf + 2 * i;
                    dq_bytes[o..o + 2].copy_from_slice(&f32_to_bf16(*v).to_le_bytes());
                }
                dq.extend_from_slice(&d);
                orig.extend_from_slice(&x);
            }
        }
        let total = 2 * ctx * row;
        if bad != 0 || other != 0 {
            fail(format!("{tag}: write: {bad} of {total} bytes differ from the host quantisation of the bf16 cache, {other} bytes of slot 0 touched"));
        } else {
            println!("ok   {tag}: write: all {total} bytes ({ctx} rows of K and V, {row} B each, padding included) equal the host quantisation of the bf16 cache");
        }
        if bad_rtz > 0 {
            controls += 1;
            println!("ok   CONTROL {tag}: a round-toward-zero reference differs in {bad_rtz} bytes (caught)");
        } else {
            fail(format!("{tag}: CONTROL: a round-toward-zero reference is not told apart"));
        }
        let flat = |v: &Vec<f32>| v.clone();
        println!("     {tag}: SQNR K {:.2} dB, V {:.2} dB", sqnr(&flat(&korig), &flat(&kdq)), sqnr(&flat(&vorig), &flat(&vdq)));

        // ---- 2. attention over the fp8 cache == over the bf16 cache of its dequantised rows
        let kdq_cache = up_u8(&kdq_bytes);
        let vdq_cache = up_u8(&vdq_bytes);
        let tmax = 128usize;
        let qv: Vec<f32> = (0..tmax * nq * hd).map(|_| rb(rng.unit() * 0.6)).collect();
        let rel: Vec<f32> = (0..tmax * nq * REL).map(|_| rng.unit() * 3.0).collect();
        let sink: Vec<f32> = (0..tmax * nq).map(|_| rb(rng.unit() * 4.0)).collect();
        let gate: Vec<f32> = (0..tmax * nq * hd).map(|_| rb(rng.unit() * 2.0)).collect();
        let rr: Vec<f32> = (0..tmax * nq * DREL).map(|_| rb(rng.unit())).collect();
        let proj: Vec<f32> = (0..REL * DREL).map(|_| rb(rng.unit() * 0.5)).collect();
        let (qd, reld, sinkd, gated, rd, projd) = (up_bf(&qv), up_f(&rel), up_bf(&sink), up_bf(&gate), up_bf(&rr), up_bf(&proj));
        let p0 = ctx - tmax; // row r of the 128 sits at position p0 + r
        let ids = up_i(&vec![1i32; tmax]);
        let pos = up_i(&(0..tmax).map(|r| (p0 + r) as i32).collect::<Vec<_>>());
        let dws = inkling2::attn_decode_workspace_bytes(16, nq, hd, 128);
        let ws = DeviceBuf::new(dws.max(4)).unwrap();
        let off = |b: &DeviceBuf, bytes: usize| unsafe { (b.as_ptr() as *const u8).add(bytes) } as *const c_void;
        // decode rows [r0, r0 + t) (position p0 + r0 + i); `with_ws`: the split-K workspace
        let decode = |kc: &DeviceBuf, vc: &DeviceBuf, dt: KvDtype, sb: usize, r0: usize, t: usize, with_ws: bool| -> Result<Vec<u16>, i32> {
            let out = DeviceBuf::new(t * nq * hd * 2).unwrap();
            out.zero().unwrap();
            ws.copy_from_host(&vec![f32::NAN; dws.max(4) / 4]).unwrap();
            inkling2::attn_decode(
                s,
                off(&qd, r0 * nq * hd * 2),
                kc.as_ptr() as *const c_void,
                vc.as_ptr() as *const c_void,
                off(&reld, r0 * nq * REL * 4),
                off(&sinkd, r0 * nq * 2),
                off(&gated, r0 * nq * hd * 2),
                out.as_ptr(),
                off(&ids, r0 * 4) as *const i32,
                off(&pos, r0 * 4) as *const i32,
                if with_ws { ws.as_ptr() } else { std::ptr::null_mut() },
                if with_ws { dws } else { 0 },
                t,
                nq,
                nkv,
                hd,
                REL,
                0,
                0,
                dt,
                sb as i64,
                true,
                MAX_SPLITS,
            )?;
            s.sync().unwrap();
            let mut bits = vec![0u16; t * nq * hd];
            out.copy_to_host(&mut bits).unwrap();
            Ok(bits)
        };
        // prefill rows [tmax - t, tmax) (the last t positions of the cache)
        let prefill = |kc: &DeviceBuf, vc: &DeviceBuf, dt: KvDtype, sb: usize, t: usize| -> Result<Vec<u16>, i32> {
            let r0 = tmax - t;
            let out = DeviceBuf::new(t * nq * hd * 2).unwrap();
            out.zero().unwrap();
            inkling2::attn_prefill(
                s,
                off(&qd, r0 * nq * hd * 2),
                off(&rd, r0 * nq * DREL * 2),
                projd.as_ptr() as *const c_void,
                off(&sinkd, r0 * nq * 2),
                off(&gated, r0 * nq * hd * 2),
                kc.as_ptr() as *const c_void,
                vc.as_ptr() as *const c_void,
                std::ptr::null(),
                std::ptr::null(),
                out.as_ptr(),
                off(&ids, r0 * 4) as *const i32,
                off(&pos, r0 * 4) as *const i32,
                t,
                nq,
                nkv,
                hd,
                DREL,
                REL,
                0,
                0,
                dt,
                sb as i64,
                true,
            )?;
            s.sync().unwrap();
            let mut bits = vec![0u16; t * nq * hd];
            out.copy_to_host(&mut bits).unwrap();
            Ok(bits)
        };
        let ndiff = |a: &[u16], b: &[u16]| a.iter().zip(b).filter(|(x, y)| x != y).count();
        let mut good: Vec<(String, Vec<u16>)> = Vec::new();
        // [name, fp8 result, bf16-of-dequantised result]
        let mut paths: Vec<(String, Result<Vec<u16>, i32>, Result<Vec<u16>, i32>)> = Vec::new();
        for (name, r0, t, with_ws) in [("decode T=1", tmax - 1, 1usize, true), ("verify T=8", tmax - 8, 8, true)] {
            paths.push((
                name.to_string(),
                decode(&kq_cache, &vq_cache, KvDtype::Fp8, slot_fp8, r0, t, with_ws),
                decode(&kdq_cache, &vdq_cache, KvDtype::Bf16, slot_bf, r0, t, with_ws),
            ));
        }
        if nq / nkv > 4 {
            // the single-pass per-head kernel (no workspace)
            paths.push((
                "decode T=1, no workspace".to_string(),
                decode(&kq_cache, &vq_cache, KvDtype::Fp8, slot_fp8, tmax - 1, 1, false),
                decode(&kdq_cache, &vdq_cache, KvDtype::Bf16, slot_bf, tmax - 1, 1, false),
            ));
        }
        if sh.prefill {
            for t in [40usize, 128] {
                paths.push((
                    format!("prefill T={t}"),
                    prefill(&kq_cache, &vq_cache, KvDtype::Fp8, slot_fp8, t),
                    prefill(&kdq_cache, &vdq_cache, KvDtype::Bf16, slot_bf, t),
                ));
            }
        }
        for (name, a, b) in paths {
            match (a, b) {
                (Ok(a), Ok(b)) => {
                    let n = ndiff(&a, &b);
                    if n == 0 {
                        println!("ok   {tag}: {name}: fp8 cache == bf16 cache of its dequantised rows, bit for bit ({} outputs)", a.len());
                    } else {
                        fail(format!("{tag}: {name}: {n} of {} outputs differ from the bf16 cache of the dequantised rows", a.len()));
                    }
                    good.push((name, a));
                }
                (a, b) => fail(format!("{tag}: {name}: launcher refused (fp8 {:?}, bf16 {:?})", a.err(), b.err())),
            }
        }
        // a verify's rows == their own one-row calls
        if let Some((_, v8)) = good.iter().find(|(n, _)| n == "verify T=8") {
            let mut n = 0;
            for r in 0..8 {
                let one = decode(&kq_cache, &vq_cache, KvDtype::Fp8, slot_fp8, tmax - 8 + r, 1, true).unwrap();
                n += ndiff(&one, &v8[r * nq * hd..(r + 1) * nq * hd]);
            }
            if n == 0 {
                println!("ok   {tag}: each of the 8 verify rows == its own one-row call");
            } else {
                fail(format!("{tag}: verify rows differ from one-row calls in {n} outputs"));
            }
        }
        // quality against the original bf16 cache (informational)
        let bf_out = decode(&kb_cache, &vb_cache, KvDtype::Bf16, slot_bf, tmax - 1, 1, true).unwrap();
        if let Some((_, a)) = good.iter().find(|(n, _)| n == "decode T=1") {
            let (mut se, mut sa) = (0f64, 0f64);
            for (x, y) in a.iter().zip(&bf_out) {
                let (x, y) = (bf16_to_f32(*x) as f64, bf16_to_f32(*y) as f64);
                se += (x - y) * (x - y);
                sa += y * y;
            }
            println!("     {tag}: decode output vs the bf16 cache the prep kernel wrote: rel rms {:.3e}", (se / sa.max(1e-300)).sqrt());
        }

        // ---- controls
        // (a) one attended row (position ctx-3), head 0: its K and V row scales x64
        let rs_off = nkv * hd;
        let (mut kb2, mut vb2) = (kqb.clone(), vqb.clone());
        for b in [&mut kb2, &mut vb2] {
            let at = slot_fp8 + (ctx - 3) * row + rs_off;
            let v = f32::from_le_bytes(b[at..at + 4].try_into().unwrap()) * 64.0;
            b[at..at + 4].copy_from_slice(&v.to_le_bytes());
        }
        let (kbad, vbad) = (up_u8(&kb2), up_u8(&vb2));
        let mut ctl: Vec<(&str, Vec<u16>, Vec<u16>)> = Vec::new();
        if let Some((_, g)) = good.iter().find(|(n, _)| n == "decode T=1") {
            ctl.push(("decode T=1", decode(&kbad, &vbad, KvDtype::Fp8, slot_fp8, tmax - 1, 1, true).unwrap(), g.clone()));
        }
        if let Some((_, g)) = good.iter().find(|(n, _)| n == "prefill T=40") {
            ctl.push(("prefill T=40", prefill(&kbad, &vbad, KvDtype::Fp8, slot_fp8, 40).unwrap(), g.clone()));
        }
        for (name, bad_out, g) in &ctl {
            let n = ndiff(bad_out, g);
            if n > 0 {
                controls += 1;
                println!("ok   CONTROL {tag}: {name}: a K and V row scale x64 changes {n} outputs (caught)");
            } else {
                fail(format!("{tag}: CONTROL {name}: a row scale x64 is not seen"));
            }
        }
        // (b) the launchers refuse what the kernels cannot read.  The cache pointers are
        // valid; q, k, v, r, the id lists and outputs are the buffers above (nothing runs:
        // a refusal returns before any launch).
        let refused = |what: &str, r: Result<Vec<u16>, i32>, controls: &mut usize, fail: &mut dyn FnMut(String)| {
            if r.is_err() {
                *controls += 1;
                println!("ok   CONTROL {tag}: {what} is refused (caught)");
            } else {
                fail(format!("{tag}: CONTROL: {what} was not refused"));
            }
        };
        // fp8 over an SWA ring (ring_cap > 0)
        let ring = inkling2::attn_decode(
            s, qd.as_ptr() as *const c_void, kq_cache.as_ptr() as *const c_void, vq_cache.as_ptr() as *const c_void,
            std::ptr::null(), std::ptr::null(), std::ptr::null(), ws.as_ptr(), ids.as_ptr() as *const i32,
            pos.as_ptr() as *const i32, std::ptr::null_mut(), 0, 1, nq, nkv, hd, 0, 0, 64, KvDtype::Fp8, 0, true, 1,
        );
        refused("fp8 on an SWA ring (attn_decode)", ring.map(|_| Vec::new()), &mut controls, &mut fail);
        // fp8 with a stride that is not 4-byte aligned
        let odd = inkling2::attn_decode(
            s, qd.as_ptr() as *const c_void, kq_cache.as_ptr() as *const c_void, vq_cache.as_ptr() as *const c_void,
            std::ptr::null(), std::ptr::null(), std::ptr::null(), ws.as_ptr(), ids.as_ptr() as *const i32,
            pos.as_ptr() as *const i32, std::ptr::null_mut(), 0, 1, nq, nkv, hd, 0, 0, 0, KvDtype::Fp8, slot_fp8 as i64 + 2, true, 1,
        );
        refused("fp8 with a 2-byte-aligned slot stride (attn_decode)", odd.map(|_| Vec::new()), &mut controls, &mut fail);
        // fp8 without cache pointers, in the writer (bf16 may write back to the scratch K/V; fp8 cannot)
        let nokv = inkling2::qkvr_prep(
            s, qd.as_ptr(), kd.as_ptr(), vd.as_ptr(), std::ptr::null_mut(), q_scale.as_ptr() as *const c_void,
            rel_scale.as_ptr() as *const c_void, std::ptr::null_mut(), std::ptr::null_mut(), ids.as_ptr() as *const i32,
            pos.as_ptr() as *const i32, 1, nq, nkv, hd, 0, 0, KvDtype::Fp8, slot_fp8 as i64, 22.6, 22.6, true, 8192.0, 0.1, 1e-6,
        );
        refused("fp8 qkvr_prep without cache pointers", nokv.map(|_| Vec::new()), &mut controls, &mut fail);
        // NVFP4 is not an Inkling format
        let nv = inkling2::attn_decode(
            s, qd.as_ptr() as *const c_void, kq_cache.as_ptr() as *const c_void, vq_cache.as_ptr() as *const c_void,
            std::ptr::null(), std::ptr::null(), std::ptr::null(), ws.as_ptr(), ids.as_ptr() as *const i32,
            pos.as_ptr() as *const i32, std::ptr::null_mut(), 0, 1, nq, nkv, hd, 0, 0, 0, KvDtype::Nvfp4, slot_fp8 as i64, true, 1,
        );
        refused("an nvfp4 cache (attn_decode)", nv.map(|_| Vec::new()), &mut controls, &mut fail);
    }
    (fails, controls)
}

// The two deployed DSpark shapes exercise the specialised and generic
// readers. Slot 1 has a padded stride, as it can in a paged bank.
fn dspark_arm(s: &Stream) -> (usize, usize) {
    fn upload<T: Copy>(values: &[T]) -> DeviceBuf {
        let buf = DeviceBuf::new(std::mem::size_of_val(values)).unwrap();
        buf.copy_from_host(values).unwrap();
        buf
    }

    let mut failures = 0;
    let mut controls = 0;
    let (ctx, rows, splits) = (41, 5, 3);
    for (nq, nkv, hd) in [(24, 8, 128), (4, 2, 64)] {
        let kv_dim = nkv * hd;
        let ld = (nq + 2 * nkv) * hd;
        let row_bytes = KvDtype::Fp8.row_bytes(nkv, hd).unwrap();
        let slot_bytes = (ctx + 7) * row_bytes + 32;
        let mut rng = Rng(nq as u64);
        let context: Vec<_> = (0..2 * ctx * kv_dim).map(|_| f32_to_bf16(rng.unit())).collect();
        let qkv: Vec<_> = (0..rows * ld).map(|_| f32_to_bf16(rng.unit())).collect();
        let context_dev = upload(&context);
        let qkv_dev = upload(&qkv);
        let kw = upload(&vec![f32_to_bf16(1.0); hd]);
        let pos = upload(&(0..ctx as i32).collect::<Vec<_>>());
        let slot = upload(&vec![1i32; ctx]);
        let slot_zero = upload(&vec![0i32; ctx]);
        let kv_len = upload(&[0i32, 0]);
        let k_raw = DeviceBuf::new(ctx * kv_dim * 2).unwrap();
        let v_raw = DeviceBuf::new(ctx * kv_dim * 2).unwrap();
        let k_fp8 = upload(&vec![0u8; 2 * slot_bytes]);
        let v_fp8 = upload(&vec![0u8; 2 * slot_bytes]);
        let k_trunk = upload(&vec![0u8; 2 * slot_bytes]);
        let v_trunk = upload(&vec![0u8; 2 * slot_bytes]);
        dflash::ctx_write_ex(
            s, context_dev.as_ptr(), std::ptr::null(), ctx, kw.as_ptr(),
            pos.as_ptr().cast(), slot_zero.as_ptr().cast(), k_raw.as_ptr(), v_raw.as_ptr(),
            false, ctx * kv_dim, ctx * kv_dim, 0, nkv, hd, 2 * kv_dim, 10_000.0, 1e-6,
        ).unwrap();
        kernels::qsa_kv_write(
            s, k_raw.as_ptr(), v_raw.as_ptr(), k_trunk.as_ptr(), v_trunk.as_ptr(),
            slot.as_ptr().cast(), pos.as_ptr().cast(), kv_len.as_ptr().cast(), ctx, nkv, hd,
            ctx + 7, KvDtype::Fp8, slot_bytes,
        ).unwrap();
        dflash::ctx_write_kvq(
            s, context_dev.as_ptr(), ctx, kw.as_ptr(), pos.as_ptr().cast(), slot.as_ptr().cast(),
            k_fp8.as_ptr(), v_fp8.as_ptr(), slot_bytes, nkv, hd, 10_000.0, 1e-6,
        ).unwrap();
        s.sync().unwrap();
        let read_bytes = |buf: &DeviceBuf| {
            let mut bytes = vec![0u8; 2 * slot_bytes];
            buf.copy_to_host(&mut bytes).unwrap();
            bytes
        };
        let kb = read_bytes(&k_fp8);
        let mut vb = read_bytes(&v_fp8);
        let write_ok = kb == read_bytes(&k_trunk) && vb == read_bytes(&v_trunk);
        if !write_ok {
            failures += 1;
        }
        println!("dspark {nq}x{nkv}x{hd} writer: {}", if write_ok { "identical bytes" } else { "FAIL" });

        let dequantise = |cache: &[u8]| {
            cache[slot_bytes..slot_bytes + ctx * row_bytes]
                .chunks_exact(row_bytes)
                .flat_map(|row| dequantise_row(KvDtype::Fp8, row, nkv, hd))
                .collect::<Vec<_>>()
        };
        let key = dequantise(&kb);
        let value = dequantise(&vb);
        let mut reference = Vec::with_capacity(rows * nq * hd);
        for qrow in qkv.chunks_exact(ld) {
            for (h, q) in qrow[..nq * hd].chunks_exact(hd).enumerate() {
                let kv_h = h / (nq / nkv);
                let ctx_keys = key.chunks_exact(kv_dim).map(|r| &r[kv_h * hd..][..hd]);
                let ctx_values = value.chunks_exact(kv_dim).map(|r| &r[kv_h * hd..][..hd]);
                let block = |offset| {
                    qkv.chunks_exact(ld)
                        .map(move |r| r[offset..][..hd].iter().map(|&x| bf16_to_f32(x)).collect::<Vec<_>>())
                };
                let block_keys: Vec<_> = block(nq * hd + kv_h * hd).collect();
                let block_values: Vec<_> = block((nq + nkv) * hd + kv_h * hd).collect();
                let scores: Vec<_> = ctx_keys.chain(block_keys.iter().map(Vec::as_slice)).map(|k| {
                    q.iter().zip(k)
                        .map(|(&q, &k)| f64::from(bf16_to_f32(q)) * f64::from(k))
                        .sum::<f64>() / (hd as f64).sqrt()
                }).collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<_> = scores.iter().map(|x| (x - max).exp()).collect();
                let normalise = weights.iter().sum::<f64>();
                let mut out = vec![0.0; hd];
                for (w, v) in weights.iter().zip(ctx_values.chain(block_values.iter().map(Vec::as_slice))) {
                    for (o, &x) in out.iter_mut().zip(v) {
                        *o += w * f64::from(x);
                    }
                }
                reference.extend(out.into_iter().map(|x| rb((x / normalise) as f32)));
            }
        }
        let ml = DeviceBuf::new(rows * nq * splits * 2 * 4).unwrap();
        let acc = DeviceBuf::new(rows * nq * splits * hd * 4).unwrap();
        let out = DeviceBuf::new(rows * nq * hd * 2).unwrap();
        let attend = || {
            let ptr = |b: &DeviceBuf| unsafe { b.as_ptr().cast::<u8>().add(slot_bytes).cast() };
            dflash::attn_kvq(
                s, qkv_dev.as_ptr(), ld, ptr(&k_fp8), ptr(&v_fp8), row_bytes, ctx, rows, nq, nkv, hd,
                splits, ml.as_ptr(), acc.as_ptr(), out.as_ptr(),
            ).unwrap();
            s.sync().unwrap();
            diff(&download(&out, rows * nq * hd), &reference).max_abs
        };
        // The output rounds to BF16. This covers one BF16 rounding step for
        // the tested output range, plus the split softmax's FP32 rounding.
        let tolerance = 0.004;
        let max_diff = attend();
        if !max_diff.is_finite() || max_diff > tolerance {
            failures += 1;
        }
        println!("dspark {nq}x{nkv}x{hd} attention: max diff {max_diff:.6} (limit {tolerance})");

        let scale = slot_bytes + (ctx / 2) * row_bytes + kv_dim;
        let value_scale = f32::from_le_bytes(vb[scale..scale + 4].try_into().unwrap());
        vb[scale..scale + 4].copy_from_slice(&(value_scale * 64.0).to_le_bytes());
        v_fp8.copy_from_host(&vb).unwrap();
        let mutated_diff = attend();
        if mutated_diff > tolerance {
            controls += 1;
        } else {
            failures += 1;
        }
        println!("dspark {nq}x{nkv}x{hd} CONTROL: scale x64 max diff {mutated_diff:.6}");
    }
    (failures, controls)
}

fn main() {
    knobs::scan();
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

    let mut paths = PathTally::default();
    let mut arms_ok = true;
    let mut fallback_ok = true;
    for shape in [Shape { hq: 16, hkv: 2, d: 256, budget: 2048 }, Shape { hq: 4, hkv: 2, d: 64, budget: 256 }] {
        let (hq, hkv, d, budget, ratio) = (shape.hq, shape.hkv, shape.d, shape.budget, 4usize);
        let tc_shape = hq == 16 && hkv == 2 && d == 256;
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
            let run = |cache: u8, opts: QsaAttnOpts, r0: usize, t: usize, kqb: &DeviceBuf, vqb: &DeviceBuf| -> (Vec<u16>, QsaRan) {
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
                let ran = kernels::qsa_attention_gated_kv_with_opts(
                    &s, qrows, kr as *const c_void, vr as *const c_void, sel, kcache, vcache,
                    slot.as_ptr() as *const i32, pos.as_ptr() as *const i32, kl.as_ptr() as *mut i32,
                    out.as_ptr(), t, 2, max_len, hq, hkv, d, w, std::ptr::null(), 0, dt, sb,
                    ws.as_ptr(), ws_bytes, opts,
                )
                .unwrap();
                s.sync().unwrap();
                let mut bits = vec![0u16; t * hq * d];
                out.copy_to_host(&mut bits).unwrap();
                (bits, ran)
            };
            let fma_opts = QsaAttnOpts { mode: QsaAttnMode::Fma, combine: QsaCombine::TwoPass };
            let tc_opts = QsaAttnOpts { mode: QsaAttnMode::Tc, combine: QsaCombine::TwoPass };
            let mut outs = Vec::new();
            let mut tc_128 = QsaRan::default();
            let mut fma_128 = QsaRan::default();
            for (name, opts, t) in [
                ("decode T=1", fma_opts, 1usize),
                ("verify T=8", fma_opts, 8),
                ("T=40", fma_opts, 40),
                ("FMA T=128", fma_opts, 128),
                ("tensor-core T=128", tc_opts, 128),
            ] {
                let (a, ra) = run(0, opts, 0, t, &kq, &vq);
                let (b, rb) = run(1, opts, 0, t, &kq, &vq);
                tally(&mut paths, ra);
                tally(&mut paths, rb);
                let want = if opts.mode == QsaAttnMode::Tc && tc_shape {
                    ArmKind::Tc
                } else if t == 128 {
                    ArmKind::FmaSingle
                } else {
                    // other rows do not pin a single arm, but must be a modern arm
                    ArmKind::FmaSplit
                };
                let row_ok = if t == 128 || opts.mode == QsaAttnMode::Tc {
                    verify_expected(ra, want) && verify_expected(rb, want)
                } else {
                    arm_kind(ra).is_some() && arm_kind(rb).is_some()
                };
                if !row_ok {
                    arms_ok = false;
                    fail(format!(
                        "{tag}: {name}: path check failed: quant={ra:?} bf16={rb:?}, expected {want:?}"
                    ));
                }
                if name == "FMA T=128" {
                    fma_128 = ra;
                }
                if name == "tensor-core T=128" {
                    tc_128 = ra;
                    if !tc_shape {
                        fallback_ok &= verify_expected(ra, ArmKind::FmaSingle)
                            && verify_expected(rb, ArmKind::FmaSingle)
                            && !ra.tc
                            && !rb.tc;
                    }
                }
                let n = a.iter().zip(&b).filter(|(x, y)| x != y).count();
                if n == 0 {
                    println!("ok   {tag}: {name}: quantised cache == bf16 cache of its values, bit for bit ({} outputs) [quant={:?} bf16={:?}]", a.len(), arm_kind(ra), arm_kind(rb));
                } else {
                    fail(format!("{tag}: {name}: {n} of {} outputs differ from the bf16 cache of the dequantised values", a.len()));
                }
                outs.push((name, opts, t, a));
            }
            if tc_shape {
                let pair_ok = verify_tc_and_fma(tc_128, fma_128);
                arms_ok &= pair_ok;
                if !pair_ok {
                    fail(format!("{tag}: T=128 TC/FMA arms: tc={tc_128:?} fma={fma_128:?}"));
                }
            } else {
                println!("ok   {tag}: tensor-core request at T=128 falls back to FMA (no TC)");
            }
            // a verify's rows == their own one-row calls
            let v8 = &outs[1].3;
            let mut n = 0;
            for r in 0..8 {
                let (one, ran) = run(0, fma_opts, r, 1, &kq, &vq);
                tally(&mut paths, ran);
                if ran.tc || ran.legacy {
                    arms_ok = false;
                }
                n += one.iter().zip(&v8[r * hq * d..(r + 1) * hq * d]).filter(|(x, y)| x != y).count();
            }
            if n == 0 {
                println!("ok   {tag}: each of the 8 verify rows == its own one-row call");
            } else {
                fail(format!("{tag}: verify rows differ from one-row calls in {n} outputs"));
            }
            // quality against the original bf16 cache (informational)
            let (orig, ran_orig) = run(2, tc_opts, 0, 128, &kq, &vq);
            tally(&mut paths, ran_orig);
            let orig_ok = if tc_shape {
                verify_expected(ran_orig, ArmKind::Tc)
            } else {
                verify_expected(ran_orig, ArmKind::FmaSingle) && !ran_orig.tc
            };
            if !orig_ok {
                arms_ok = false;
                fail(format!("{tag}: original-cache T=128 path {ran_orig:?} (expected TC={tc_shape})"));
            }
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
            for (name, opts, t, good) in [&outs[0], &outs[4]] {
                let (a, ran) = run(0, *opts, 0, *t, &kbad, &vq);
                tally(&mut paths, ran);
                if ran.tc != (opts.mode == QsaAttnMode::Tc && tc_shape) || ran.legacy {
                    arms_ok = false;
                }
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
    for (f, c) in [inkling_arm(&s, ctx), dspark_arm(&s)] {
        fails += f;
        controls += c;
    }
    println!(
        "kvq path tally: tc={} fma_single={} fma_split={} unexpected={}; fallback(4/2/64 without TC)={}",
        paths.tc,
        paths.fma_single,
        paths.fma_split,
        paths.unexpected,
        if fallback_ok { "ok" } else { "FAILED" }
    );
    // the verifier must reject the same arm twice and a zero mask
    let tc_arm = QsaRan { tc: true, ..QsaRan::default() };
    let fma_arm = QsaRan { fma_single: true, ..QsaRan::default() };
    let zero_arm = QsaRan::default();
    let verifier_ok = verify_tc_and_fma(tc_arm, fma_arm)
        && !verify_tc_and_fma(tc_arm, tc_arm)
        && !verify_tc_and_fma(fma_arm, fma_arm)
        && !verify_tc_and_fma(zero_arm, zero_arm)
        && !verify_expected(zero_arm, ArmKind::Tc)
        && !verify_expected(zero_arm, ArmKind::FmaSingle);
    println!(
        "verifier controls: same arm twice rejected, zero mask rejected -> {}",
        if verifier_ok { "ok" } else { "FAILED" }
    );
    let path_ok = paths.unexpected == 0 && paths.tc > 0 && paths.fma_single > 0;
    println!("{controls} negative controls caught");
    if fails == 0 && arms_ok && fallback_ok && verifier_ok && path_ok {
        println!("kvqcheck: PASS");
    } else {
        println!(
            "kvqcheck: FAIL ({fails} checks; arms_ok={arms_ok} fallback_ok={fallback_ok} verifier_ok={verifier_ok} paths={})",
            path_ok
        );
        std::process::exit(1);
    }
}
