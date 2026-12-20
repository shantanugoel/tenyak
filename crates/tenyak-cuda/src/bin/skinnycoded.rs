//! #60: the lossless 12-bit coded BF16 skinny GEMM against the raw one.
//!
//! ```text
//! tools/gpu ./target/release/skinnycoded --selftest                  # synthetic, bitwise; exit 1 on any diff
//! tools/gpu ./target/release/skinnycoded --selftest --small          # reduced list (the sanitizer stage)
//! tools/gpu ./target/release/skinnycoded --selftest --zero-trailer   # negative control: MUST exit 1
//! tools/gpu ./target/release/skinnycoded --selftest --big-n 1024     # a K-split threshold variant
//! tools/gpu --exclusive ./target/release/skinnycoded --bench --w FILE:N:K[,FILE:N:K...] [--m 1,2,3,4,8,16] [--passes 9] [--big-n N]
//! ```
//!
//! **Selftest.**  For every shape and injection case it packs with the device packer, checks the bytes
//! against the host reference packer (`coded::reference_pack`) and the host round trip, then runs the coded
//! GEMM and `ty_skinny_gemm` at M = 1..16 and compares every output bit (so also `Inf` and `NaN` weights, `+-0`,
//! subnormals, escapes in a chunk, raw blocks, `k` tails that leave a block partly padding, a row prefix, and a row view
//! of the packed matrix (`CodedMat::rows`) against the raw kernel on the same rows).
//! A coded call the dispatcher declines (M above the limit for the K split) must return "raw", never a result.
//! The K split is taken from `ty_skinny_ks` at the `--big-n N` threshold (default 3072), so the same list
//! serves threshold variants; a coded kernel summing in a different order than the raw kernel would differ
//! in the last bit and fail here.  Every selftest call counts raw and served coded launches by their actual
//! KS and verifies declines; the paired N=1024, K=4096, M=1 probe repacks at thresholds 3072 (KS2) and 1024
//! (KS1), compares raw vs coded within each split, and checks that a mismatched KS1 pack declines (skipped
//! under `--zero-trailer`).
//!
//! **Bench.**  Real weights (the dumps `tmp/orch/g6-decode-bytes/proto/w/*.bin`, bf16 `[n][k]`).  Raw and
//! coded+rawtab copies rotate together over >= 768 MiB so no side is served from L2; the stored bytes include
//! the raw table; each side is `reps` launches captured into a CUDA graph (PDL edges included), replayed in
//! ABBA order, median and min..max of the per-pass ratio.

use std::os::raw::c_void;
use std::time::Instant;

use tenyak_cuda::coded::{self, CodedMat, CodedPacker, PackItem, PackRule};
use tenyak_cuda::kernels::{self, SkinnyKs, SkinnyOpts};
use tenyak_cuda::{f32_to_bf16, memcpy_async, DeviceBuf, Stream, MEMCPY_DEVICE_TO_DEVICE, MEMCPY_DEVICE_TO_HOST};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f32 {
        let (u, v) = (self.unit().max(1e-300), self.unit());
        ((-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()) as f32
    }
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn bf16(v: f32) -> u16 {
    f32_to_bf16(v)
}

const USAGE: &str = "usage: skinnycoded --selftest [--small] [--zero-trailer] [--big-n N] | --bench --w FILE:N:K[,...] [--m 1,2,..] [--passes N] [--big-n N]";

/// Parse `--big-n N` once (both modes): a positive i32, never a repeat.
fn parse_big_n(args: &[String]) -> Result<Option<u32>, String> {
    let mut found: Option<u32> = None;
    let mut i = 0;
    while i < args.len() {
        if args[i] == "--big-n" {
            if found.is_some() {
                return Err("--big-n given twice".into());
            }
            let Some(v) = args.get(i + 1) else {
                return Err("--big-n needs a positive integer".into());
            };
            let n: i32 = v.parse().map_err(|_| "--big-n must be a positive integer".to_string())?;
            if n <= 0 {
                return Err("--big-n must be a positive integer".into());
            }
            found = Some(n as u32);
            i += 2;
        } else {
            i += 1;
        }
    }
    Ok(found)
}

// Pin the dispatch limits from tenyak_skinny_coded_launch.h in the check.
fn expected_coded_max_m(k: usize, ks: i32) -> usize {
    match (k, ks) {
        (2304, 1) => 13,
        (2304 | 3072 | 1536 | 768, 2) => 8,
        _ => 16,
    }
}

#[derive(Default)]
struct KsCounts {
    raw_ks1: usize,
    raw_ks2: usize,
    raw_ks4: usize,
    coded_ks1: usize,
    coded_ks2: usize,
    declined: usize,
    mismatched: usize,
}

impl KsCounts {
    fn add_raw(&mut self, ks: SkinnyKs) {
        match ks {
            SkinnyKs::One => self.raw_ks1 += 1,
            SkinnyKs::Two => self.raw_ks2 += 1,
            SkinnyKs::Four => self.raw_ks4 += 1,
        }
    }

    fn add_coded(&mut self, ks: SkinnyKs) {
        match ks {
            SkinnyKs::One => self.coded_ks1 += 1,
            SkinnyKs::Two => self.coded_ks2 += 1,
            SkinnyKs::Four => self.mismatched += 1,
        }
    }
}

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    n: usize,
    k: usize,
    /// fraction of weights replaced by an out-of-window exponent (left tail / right tail)
    esc: f64,
    /// plant +-0, subnormals, +-Inf, NaN, max normal, min normal
    special: bool,
    /// n of a row-prefix call as well (0: none)
    prefix: usize,
    /// (first row, rows) of a row view `CodedMat::rows` as well, read against the raw kernel on the same rows
    /// of the weights (`(0, 0)`: none).  Compared only when the view's own row count splits K the way the
    /// matrix was packed: the dispatcher declines the others (`tenyak_skinny.cu` `ks != skinny_ks(n, k)`).
    view: (usize, usize),
}

impl Case {
    fn with_view(self, r0: usize, n: usize) -> Case {
        Case { view: (r0, n), ..self }
    }
}

fn gen_weights(c: &Case, seed: u64) -> Vec<u16> {
    let mut r = Rng(seed);
    let mut w: Vec<u16> = (0..c.n * c.k).map(|_| bf16(r.normal() * 0.02)).collect();
    if c.esc > 0.0 {
        for v in w.iter_mut() {
            if r.unit() < c.esc {
                // left tail (tiny) or right tail (huge) exponent, keeping sign and mantissa
                let e7: u16 = if r.next() & 1 == 0 { (r.next() % 20) as u16 } else { 100 + (r.next() % 27) as u16 };
                *v = (*v & 0x80ff) | (e7 << 8);
            }
        }
    }
    if c.special {
        let sp: [u16; 12] = [0x0000, 0x8000, 0x0001, 0x8003, 0x007f, 0x0080, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7fc0, 0xffc1];
        let len = w.len();
        for (i, &s) in sp.iter().enumerate() {
            for rep in 0..3 {
                w[(r.next() as usize) % len] = s;
                let _ = (i, rep);
            }
        }
    }
    w
}

fn upload(s: &Stream, v: &[u16]) -> DeviceBuf {
    let d = DeviceBuf::new(v.len() * 2).expect("alloc");
    d.copy_from_host(v).expect("h2d");
    // a pageable H2D copy may return before its DMA has landed, and the packer reads `d` on a
    // non-blocking stream: finish the legacy stream first
    tenyak_cuda::legacy_sync().expect("legacy sync");
    let _ = s;
    d
}

struct Packed {
    set: coded::CodedSet,
    key: usize,
}

fn pack(w: *const c_void, n: usize, k: usize, ks: i32, zero_trailer: bool) -> Result<Packed, String> {
    let item = PackItem { key: 7, w, n, k, ks, raw_pct: coded::MAX_RAW_BLOCK_PCT };
    let mut p = CodedPacker::start_with(vec![item], zero_trailer, PackRule::Any)?;
    p.wait()?;
    Ok(Packed { set: p.into_set(), key: 7 })
}

fn d2h<T: Copy + Default>(p: *const c_void, count: usize) -> Vec<T> {
    let mut v = vec![T::default(); count];
    let rc = unsafe { tenyak_cuda::device_to_host(v.as_mut_ptr() as *mut c_void, p, count * std::mem::size_of::<T>()) };
    assert_eq!(rc, 0, "d2h");
    v
}

/// Returns (output words compared, words that differ).
#[allow(clippy::too_many_arguments)]
fn selftest_case(
    s: &Stream,
    c: &Case,
    ms: &[usize],
    zero_trailer: bool,
    seed: u64,
    opts: SkinnyOpts,
    counts: &mut KsCounts,
) -> Result<(usize, usize), String> {
    let Some(ks) = coded::skinny_ks_with_opts(c.n, c.k, opts) else {
        return Ok((0, 0)); // not a coded shape at this threshold
    };
    let ks_code = ks.code();
    if ks_code != 1 && ks_code != 2 {
        return Ok((0, 0)); // not a coded shape at this threshold
    }
    let w = gen_weights(c, seed);
    let dw = upload(s, &w);
    let pk = pack(dw.as_ptr(), c.n, c.k, ks_code, zero_trailer)?;
    let mat: CodedMat = *pk.set.get(pk.key).ok_or_else(|| format!("{}: the packer rejected the matrix", c.name))?;
    let rep = *pk.set.report_of(pk.key).unwrap();
    let mut diffs = 0usize;
    let mut total = 0usize;

    // device packer == host reference packer, and the codec round-trips
    if !zero_trailer && c.n * c.k <= 6_000_000 {
        let (cw, raw, base, st) = coded::reference_pack(&w, c.n, c.k, ks_code as usize);
        let nblk = coded::nblk_for(c.k, ks_code as usize);
        if base != mat.base || mat.nblk as usize != nblk {
            return Err(format!("{}: base/nblk differ: device {} {}, host {} {}", c.name, mat.base, mat.nblk, base, nblk));
        }
        if st != [rep.escapes, rep.esc_blocks, rep.raw_blocks] {
            return Err(format!("{}: packer stats differ: device {:?}, host {:?}", c.name, [rep.escapes, rep.esc_blocks, rep.raw_blocks], st));
        }
        let dev_cw: Vec<u8> = d2h(mat.cw, cw.len());
        if dev_cw != cw {
            let at = dev_cw.iter().zip(&cw).position(|(a, b)| a != b).unwrap();
            return Err(format!("{}: device packed bytes differ from the host packer at byte {at} (block {}, offset {})", c.name, at / coded::block_bytes(c.k), at % coded::block_bytes(c.k)));
        }
        let dev_raw: Vec<u16> = d2h(mat.rawtab, raw.len());
        if dev_raw != raw {
            return Err(format!("{}: device raw table differs from the host packer", c.name));
        }
        if coded::reference_unpack(&cw, &raw, base, c.n, c.k, ks_code as usize) != w {
            return Err(format!("{}: host round trip is not exact", c.name));
        }
    }

    let mut r = Rng(seed ^ 0x55aa);
    let x: Vec<u16> = (0..16 * c.k).map(|_| bf16(r.normal())).collect();
    let dx = upload(s, &x);
    let max_m = *ms.iter().max().unwrap();
    let ycap = max_m * c.n * 2;
    let (y0, y1) = (DeviceBuf::new(ycap).unwrap(), DeviceBuf::new(ycap).unwrap());
    // the whole matrix, a row prefix and a row view; each call is the raw kernel on `raw` against the coded one on `cm`
    let (v0, vn) = c.view;
    let view = if vn > 0 && coded::skinny_ks_with_opts(vn, c.k, opts) == Some(ks) {
        Some(mat.rows(v0, vn).ok_or_else(|| format!("{}: no row view {v0}+{vn}", c.name))?)
    } else {
        None
    };
    let view_raw = (dw.as_ptr() as *const u8).wrapping_add(v0 * c.k * 2) as *const c_void;
    let mut calls: Vec<(usize, *const c_void, CodedMat)> = vec![(c.n, dw.as_ptr(), mat)];
    if c.prefix > 0 && coded::skinny_ks_with_opts(c.prefix, c.k, opts) == Some(ks) {
        calls.push((c.prefix, dw.as_ptr(), mat));
    }
    if let Some(v) = view {
        calls.push((vn, view_raw, v));
    }
    for &(n_call, raw, cm) in &calls {
        if coded::skinny_ks_with_opts(n_call, c.k, opts) != Some(ks) {
            return Err(format!("{}: n={n_call}: its split differs from the packed KS {}", c.name, ks_code));
        }
        for &m in ms {
            y0.zero().unwrap();
            y1.zero().unwrap();
            let raw_got = kernels::skinny_gemm_with_opts(s, dx.as_ptr(), raw, y0.as_ptr(), m, n_call, c.k, opts)
                .map_err(|e| format!("raw gemm: cuda {e}"))?;
            match raw_got {
                Some(rk) if rk == ks => counts.add_raw(rk),
                Some(rk) => return Err(format!("{}: M={m} n={n_call}: raw split {:?} != packed {:?}", c.name, rk, ks)),
                None => return Err(format!("{}: M={m} n={n_call}: the raw dispatcher declined", c.name)),
            }
            let served = coded::skinny_gemm_coded_with_opts(s, dx.as_ptr(), &cm, y1.as_ptr(), m, n_call, opts)
                .map_err(|e| format!("coded gemm: cuda {e}"))?;
            s.sync().map_err(|e| format!("sync: cuda {e}"))?;
            let want_served = m <= expected_coded_max_m(c.k, ks_code);
            if served.is_some() != want_served {
                return Err(format!("{}: M={m} n={n_call}: dispatcher served={served:?}, expected {want_served}", c.name));
            }
            match served {
                Some(got) if got == ks => counts.add_coded(got),
                Some(got) => {
                    return Err(format!("{}: M={m} n={n_call}: coded split {:?} != packed {:?}", c.name, got, ks));
                }
                None => {
                    counts.declined += 1;
                    continue;
                }
            }
            let a: Vec<u16> = d2h(y0.as_ptr(), m * n_call);
            let b: Vec<u16> = d2h(y1.as_ptr(), m * n_call);
            let d = a.iter().zip(&b).filter(|(p, q)| p != q).count();
            total += a.len();
            diffs += d;
            if d > 0 && !zero_trailer {
                let at = a.iter().zip(&b).position(|(p, q)| p != q).unwrap();
                eprintln!("  {} M={m} n={n_call}: {d} of {} outputs differ (first at {at}: raw {:#06x} coded {:#06x})", c.name, a.len(), a[at], b[at]);
            }
        }
    }
    let _ = (&dw, &dx);
    println!(
        "  {:<28} n={:<6} k={:<5} ks={} base={:<3} esc={:<8} esc_blocks={:<7} raw_blocks={:<6} | {} outputs, {} differ",
        c.name, c.n, c.k, ks_code, mat.base, rep.escapes, rep.esc_blocks, rep.raw_blocks, total, diffs
    );
    Ok((total, diffs))
}

/// The paired-probe verifier: raw and coded must serve KS2 at the default threshold (3072) and KS1 at
/// 1024, and the mismatched KS1 pack must be declined under the default threshold.
fn verify_paired_splits(
    raw2: Option<SkinnyKs>,
    coded2: Option<SkinnyKs>,
    raw1: Option<SkinnyKs>,
    coded1: Option<SkinnyKs>,
    declined: Option<SkinnyKs>,
) -> bool {
    raw2 == Some(SkinnyKs::Two)
        && coded2 == Some(SkinnyKs::Two)
        && raw1 == Some(SkinnyKs::One)
        && coded1 == Some(SkinnyKs::One)
        && declined.is_none()
}

/// The paired N=1024, K=4096, M=1 probe: repacks at thresholds 3072 (KS2) and 1024 (KS1), compares raw vs
/// coded within each split, and checks that the mismatched KS1 pack declines at the default threshold.
fn paired_probe(s: &Stream, counts: &mut KsCounts) -> Result<(), String> {
    let (n, k, m) = (1024usize, 4096usize, 1usize);
    let mut r = Rng(4242);
    let w: Vec<u16> = (0..n * k).map(|_| bf16(r.normal() * 0.02)).collect();
    let dw = upload(s, &w);
    let mut xr = Rng(99);
    let x: Vec<u16> = (0..m * k).map(|_| bf16(xr.normal())).collect();
    let dx = upload(s, &x);
    let y0 = DeviceBuf::new(m * n * 2).unwrap();
    let y1 = DeviceBuf::new(m * n * 2).unwrap();
    let read = |buf: &DeviceBuf| -> Vec<u16> {
        let mut v = vec![0u16; m * n];
        buf.copy_to_host(&mut v).unwrap();
        v
    };
    let opts_default = SkinnyOpts::default();
    let opts_1024 = SkinnyOpts { big_n: Some(1024) };

    // KS2 at the default threshold, repacking for this split
    let pk2 = pack(dw.as_ptr(), n, k, 2, false).map_err(|e| format!("probe KS2 pack: {e}"))?;
    let mat2 = *pk2.set.get(pk2.key).ok_or("probe KS2 pack rejected")?;
    y0.zero().unwrap();
    y1.zero().unwrap();
    let raw2 = kernels::skinny_gemm_with_opts(s, dx.as_ptr(), dw.as_ptr(), y0.as_ptr(), m, n, k, opts_default)
        .map_err(|e| format!("probe KS2 raw: cuda {e}"))?;
    match raw2 {
        Some(k) => counts.add_raw(k),
        None => counts.mismatched += 1,
    }
    let coded2 = coded::skinny_gemm_coded_with_opts(s, dx.as_ptr(), &mat2, y1.as_ptr(), m, n, opts_default)
        .map_err(|e| format!("probe KS2 coded: cuda {e}"))?;
    match coded2 {
        Some(k) => counts.add_coded(k),
        None => counts.declined += 1,
    }
    s.sync().unwrap();
    let (a2, b2) = (read(&y0), read(&y1));
    let d2 = a2.iter().zip(&b2).filter(|(a, b)| a != b).count();
    if d2 != 0 {
        return Err(format!("probe KS2 raw vs coded: {d2} of {} differ", a2.len()));
    }
    println!("  paired probe big_n=3072 (default, KS2): raw == coded bit for bit ({} outputs)", a2.len());

    // KS1 at threshold 1024, repacking
    let pk1 = pack(dw.as_ptr(), n, k, 1, false).map_err(|e| format!("probe KS1 pack: {e}"))?;
    let mat1 = *pk1.set.get(pk1.key).ok_or("probe KS1 pack rejected")?;
    y0.zero().unwrap();
    y1.zero().unwrap();
    let raw1 = kernels::skinny_gemm_with_opts(s, dx.as_ptr(), dw.as_ptr(), y0.as_ptr(), m, n, k, opts_1024)
        .map_err(|e| format!("probe KS1 raw: cuda {e}"))?;
    match raw1 {
        Some(k) => counts.add_raw(k),
        None => counts.mismatched += 1,
    }
    let coded1 = coded::skinny_gemm_coded_with_opts(s, dx.as_ptr(), &mat1, y1.as_ptr(), m, n, opts_1024)
        .map_err(|e| format!("probe KS1 coded: cuda {e}"))?;
    match coded1 {
        Some(k) => counts.add_coded(k),
        None => counts.declined += 1,
    }
    s.sync().unwrap();
    let (a1, b1) = (read(&y0), read(&y1));
    let d1 = a1.iter().zip(&b1).filter(|(a, b)| a != b).count();
    if d1 != 0 {
        return Err(format!("probe KS1 raw vs coded: {d1} of {} differ", a1.len()));
    }
    println!("  paired probe big_n=1024 (KS1): raw == coded bit for bit ({} outputs)", a1.len());

    // mismatched pack: the KS1 pack must decline at the default threshold, which expects KS2
    y1.zero().unwrap();
    let declined = coded::skinny_gemm_coded_with_opts(s, dx.as_ptr(), &mat1, y1.as_ptr(), m, n, opts_default)
        .map_err(|e| format!("probe mismatch coded: cuda {e}"))?;
    match declined {
        Some(k) => counts.add_coded(k),
        None => counts.declined += 1,
    }
    let raw_default = kernels::skinny_gemm_with_opts(s, dx.as_ptr(), dw.as_ptr(), y0.as_ptr(), m, n, k, opts_default)
        .map_err(|e| format!("probe default raw: cuda {e}"))?;
    match raw_default {
        Some(k) => counts.add_raw(k),
        None => counts.mismatched += 1,
    }
    let verifier_ok = verify_paired_splits(raw2, coded2, raw1, coded1, declined)
        && raw_default == Some(SkinnyKs::Two);
    if !verifier_ok {
        return Err(format!(
            "paired probe verifier failed: raw2={raw2:?} coded2={coded2:?} raw1={raw1:?} coded1={coded1:?} declined={declined:?} raw_default={raw_default:?}"
        ));
    }
    println!("  paired probe mismatched pack: KS1 pack declined under big_n=3072 (raw still KS2)");
    let _ = (&pk2, &pk1);
    Ok(())
}

fn selftest_coded_head(s: &Stream, small: bool, zero_trailer: bool) -> Result<(usize, usize), String> {
    let mut shapes = vec![(128, 128, 2)];
    if !small {
        shapes.push((200_058, 2304, 1));
        shapes.push((8192, 3072, 1));
    }
    let (mut total, mut diffs) = (0, 0);
    for (n, k, ks) in shapes {
        let c = Case { name: "Inkling head", n, k, esc: 0.0005, special: false, prefix: 0, view: (0, 0) };
        let mut w = gen_weights(&c, 121);
        // Force both an escape trailer and a raw block, without special NaNs
        // obscuring the signed FP32 softcap comparison.
        w[0] = 0x7180;
        w[k..k + 8].fill(0x7180);
        let dw = upload(s, &w);
        drop(w);
        let pk = pack(dw.as_ptr(), n, k, ks, zero_trailer)?;
        let head = pk.set.get(pk.key).ok_or("coded Inkling head refused")?;
        let report = pk.set.report_of(pk.key).ok_or("missing coded Inkling head report")?;
        if report.esc_blocks <= report.raw_blocks || report.raw_blocks == 0 {
            return Err("coded Inkling head did not exercise both escapes and raw blocks".into());
        }
        let mut rng = Rng(253);
        let x: Vec<u16> = (0..16 * k).map(|_| bf16(rng.normal())).collect();
        let dx = upload(s, &x);
        let raw = DeviceBuf::new(16 * n * 4).unwrap();
        let coded = DeviceBuf::new(16 * n * 4).unwrap();
        let mut shape_diffs = 0;
        for cap in [0.0, 30.0] {
            for m in 1..=16 {
                tenyak_cuda::inkling2::lm_head_f32_softcap(s, dx.as_ptr(), dw.as_ptr(), raw.as_ptr().cast(), m, n, k, cap)
                    .map_err(|e| format!("raw head: {e}"))?;
                let ran = tenyak_cuda::inkling2::lm_head_f32_coded(
                    s, dx.as_ptr(), head, coded.as_ptr().cast(), m, n, k, cap,
                ).map_err(|e| format!("coded head: {e}"))?;
                let expected = m <= expected_coded_max_m(k, ks);
                if ran != expected {
                    return Err(format!("coded head {m}x{n}x{k}: served={ran}, expected {expected}"));
                }
                s.sync().map_err(|e| format!("head sync: {e}"))?;
                if !ran {
                    continue;
                }
                let a: Vec<u32> = d2h(raw.as_ptr(), m * n);
                let b: Vec<u32> = d2h(coded.as_ptr(), m * n);
                shape_diffs += a.iter().zip(&b).filter(|(a, b)| a != b).count();
                total += m * n;
            }
        }
        println!("Inkling coded head {n}x{k}: {shape_diffs} differing FP32 logits");
        diffs += shape_diffs;
    }
    Ok((total, diffs))
}

/// The coded stacked router/latent kernel against `stacked_decode`: same bits for
/// router (fp32) and latent (bf16), rows 1..=16, for the three-chunk (K = 3072, KS 2)
/// and four-chunk (tiny) layouts, with escapes and raw blocks in the packed copy.
fn selftest_stacked(s: &Stream, zero_trailer: bool) -> Result<(usize, usize), String> {
    let mut total = 0usize;
    let mut diffs = 0usize;
    for (tag, experts, latent, hidden) in [("K=3072", 64usize, 768usize, 3072usize), ("K=128", 32, 128, 128)] {
        let n = experts + latent;
        let c = Case { name: "stacked", n, k: hidden, esc: 0.0005, special: true, prefix: 0, view: (0, 0) };
        let w = gen_weights(&c, 777 + hidden as u64);
        let dw = upload(s, &w);
        let ks = coded::skinny_ks(n, hidden);
        let pk = pack(dw.as_ptr(), n, hidden, ks, zero_trailer)?;
        let mat = *pk.set.get(pk.key).ok_or("stacked: packer rejected the matrix")?;
        let mut rng = Rng(99);
        let x: Vec<u16> = (0..16 * hidden).map(|_| bf16(rng.normal())).collect();
        let dx = upload(s, &x);
        let r0 = DeviceBuf::new(16 * experts * 4).unwrap();
        let r1 = DeviceBuf::new(16 * experts * 4).unwrap();
        let l0 = DeviceBuf::new(16 * latent * 2).unwrap();
        let l1 = DeviceBuf::new(16 * latent * 2).unwrap();
        for m in 1..=16 {
            tenyak_cuda::nemochonk::stacked_decode(
                s, dx.as_ptr(), dw.as_ptr(), r0.as_ptr().cast(), l0.as_ptr().cast(), m, experts, latent, hidden,
            )
            .map_err(|e| format!("stacked raw: cuda {e}"))?;
            tenyak_cuda::nemochonk::stacked_decode_coded(
                s, dx.as_ptr(), mat.cw, mat.rawtab, mat.base, mat.ks, mat.nblk,
                r1.as_ptr().cast(), l1.as_ptr().cast(), m, experts, latent, hidden,
            )
            .map_err(|e| format!("stacked coded: cuda {e}"))?;
            s.sync().map_err(|e| format!("stacked sync: cuda {e}"))?;
            let a: Vec<u32> = d2h(r0.as_ptr().cast(), m * experts);
            let b: Vec<u32> = d2h(r1.as_ptr().cast(), m * experts);
            let la: Vec<u16> = d2h(l0.as_ptr().cast(), m * latent);
            let lb: Vec<u16> = d2h(l1.as_ptr().cast(), m * latent);
            let d = a.iter().zip(&b).filter(|(x, y)| x != y).count()
                + la.iter().zip(&lb).filter(|(x, y)| x != y).count();
            total += a.len() + la.len();
            diffs += d;
            if d > 0 && !zero_trailer {
                return Err(format!("stacked {tag}: M={m}: {d} outputs differ"));
            }
        }
    }
    println!("stacked router/latent coded: {total} outputs, {diffs} differ");
    Ok((total, diffs))
}

fn selftest(small: bool, zero_trailer: bool, opts: SkinnyOpts) -> i32 {
    let s = Stream::new().expect("stream");
    let ms_all: Vec<usize> = (1..=16).collect();
    let ms_small = vec![1usize, 2, 3, 8, 9, 16];
    let case = |name, n, k, esc, special, prefix| Case { name, n, k, esc, special, prefix, view: (0, 0) };
    let cases: Vec<Case> = if small {
        vec![
            case("ks1 k=2048", 3080, 2048, 0.0, false, 3072),
            case("ks2 k=1032 tail", 800, 1032, 0.0005, true, 0),
            case("ks2 k=2056 tail", 1024, 2056, 0.002, false, 0).with_view(256, 768),
            case("ks2 forced raw blocks", 768, 2048, 0.02, true, 0),
            case("tiny ks2 k=128", 256, 128, 0.0, true, 0),
            case("Inkling qrg_sink_w", 6552, 2304, 0.001, true, 0),
        ]
    } else {
        vec![
            case("ks1 k=2048 clean", 3080, 2048, 0.0, false, 3072),
            case("ks1 k=2048 esc 0.05%", 4096, 2048, 0.0005, true, 3500),
            case("ks1 k=2048 esc 0.2%", 3200, 2048, 0.002, false, 0),
            case("ks1 k=4096", 4096, 4096, 0.0005, false, 0),
            case("ks1 k=1032 tail", 3100, 1032, 0.0005, true, 0),
            case("ks1 k=2056 tail", 3100, 2056, 0.001, true, 0),
            case("ks2 k=2048", 768, 2048, 0.0, false, 0),
            case("ks2 k=4096", 2048, 4096, 0.0005, true, 0).with_view(1024, 1024),
            case("ks2 k=4096 esc 0.2%", 1024, 4096, 0.002, false, 0),
            case("ks2 k=1032 tail", 800, 1032, 0.0005, true, 0),
            case("ks2 k=2056 tail", 1000, 2056, 0.001, true, 0),
            case("ks2 k=8 chunk", 700, 8, 0.0, true, 0),
            case("ks2 forced raw blocks", 768, 2048, 0.02, true, 0),
            case("ks2 raw blocks 10%", 1024, 4096, 0.2, false, 0).with_view(256, 768),
            case("tiny ks2 k=128", 256, 128, 0.0, true, 0),
            case("Inkling qrg_sink_w", 6552, 2304, 0.001, true, 0),
            case("Inkling wo_ud", 2304, 3072, 0.001, true, 0),
            case("Nemo wo k=1536", 3072, 1536, 0.0005, true, 0),
            case("Nemo up k=768", 3072, 768, 0.0005, true, 0),
            case("Nemo k=3072 ks1", 4096, 3072, 0.0005, true, 0),
            case("tiny ks2 k=64 n=128", 128, 64, 0.001, true, 0),
        ]
    };
    let ms = if small { &ms_small } else { &ms_all };
    let (mut total, mut diffs, mut errors) = (0usize, 0usize, 0usize);
    let mut counts = KsCounts::default();
    let t0 = Instant::now();
    println!(
        "skinnycoded selftest{}{}: big_n={}",
        if small { " (small)" } else { "" },
        if zero_trailer { " [negative control: every trailer count zeroed]" } else { "" },
        opts.big_n.map_or_else(|| "default(3072)".to_string(), |v| v.to_string())
    );
    for (i, c) in cases.iter().enumerate() {
        match selftest_case(&s, c, ms, zero_trailer, 1000 + i as u64, opts, &mut counts) {
            Ok((t, d)) => {
                total += t;
                diffs += d;
            }
            Err(e) => {
                eprintln!("  ERROR {e}");
                errors += 1;
            }
        }
    }
    match selftest_coded_head(&s, small, zero_trailer) {
        Ok((t, d)) => {
            total += t;
            diffs += d;
        }
        Err(e) => {
            eprintln!("  ERROR {e}");
            errors += 1;
        }
    }
    match selftest_stacked(&s, zero_trailer) {
        Ok((t, d)) => {
            total += t;
            diffs += d;
        }
        Err(e) => {
            eprintln!("  ERROR {e}");
            errors += 1;
        }
    }
    let mut verifier_ok = true;
    if !zero_trailer {
        if let Err(e) = paired_probe(&s, &mut counts) {
            eprintln!("  ERROR {e}");
            errors += 1;
        }
        let one = Some(SkinnyKs::One);
        let two = Some(SkinnyKs::Two);
        let zero = SkinnyKs::from_bits(0);
        verifier_ok = verify_paired_splits(two, two, one, one, None)
            && !verify_paired_splits(two, two, two, two, None)
            && !verify_paired_splits(one, one, one, one, None)
            && !verify_paired_splits(zero, zero, zero, zero, None)
            && !verify_paired_splits(two, two, one, one, Some(SkinnyKs::One));
        println!(
            "paired verifier controls: same split twice rejected, zero mask rejected, served mismatch rejected -> {}",
            if verifier_ok { "ok" } else { "FAILED" }
        );
    }
    println!(
        "ks tally: raw KS1={} KS2={} KS4={} | coded served KS1={} KS2={} | coded declines={} mismatched={}",
        counts.raw_ks1, counts.raw_ks2, counts.raw_ks4, counts.coded_ks1, counts.coded_ks2,
        counts.declined, counts.mismatched
    );
    println!("{total} outputs compared, {diffs} differ, {errors} errors, {:.1} s", t0.elapsed().as_secs_f64());
    if zero_trailer {
        println!("{}", if diffs > 0 { "negative control: differences found, as it must (exit 1)" } else { "NEGATIVE CONTROL DID NOT FAIL: the check is vacuous" });
        return if diffs > 0 && errors == 0 { 1 } else { 3 };
    }
    if total == 0 {
        println!("FAIL: nothing was compared");
        return 1;
    }
    let tally_ok = counts.mismatched == 0
        && counts.declined > 0
        && counts.raw_ks1 > 0
        && counts.raw_ks2 > 0
        && counts.coded_ks1 > 0
        && counts.coded_ks2 > 0
        && verifier_ok;
    if diffs == 0 && errors == 0 && tally_ok {
        println!("skinnycoded selftest: PASS (coded == raw, bit for bit)");
        0
    } else {
        println!("skinnycoded selftest: FAIL");
        1
    }
}

// ---------------------------------------------------------------------------------- bench

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn bench(args: &[String], opts: SkinnyOpts) -> i32 {
    let specs = arg(args, "--w").unwrap_or_default();
    if specs.is_empty() {
        eprintln!("{USAGE}");
        return 2;
    }
    let ms: Vec<usize> = arg(args, "--m").unwrap_or_else(|| "1,2,3,4,8,16".into()).split(',').map(|v| v.parse().unwrap()).collect();
    let passes: usize = arg(args, "--passes").map(|v| v.parse().unwrap()).unwrap_or(9);
    let s = Stream::new_nonblocking().expect("stream");
    let mut status = 0;
    for spec in specs.split(',') {
        let mut it = spec.rsplitn(3, ':');
        let k: usize = it.next().unwrap().parse().unwrap();
        let n: usize = it.next().unwrap().parse().unwrap();
        let file = it.next().unwrap();
        let bytes = std::fs::read(file).unwrap_or_else(|e| panic!("{file}: {e}"));
        assert_eq!(bytes.len(), n * k * 2, "{file}: size");
        let w: Vec<u16> = bytes.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)).collect();
        let Some(ks) = coded::skinny_ks_with_opts(n, k, opts) else {
            println!("{file}: n={n} k={k}: not a coded shape at this threshold");
            continue;
        };
        let ks_code = ks.code();
        if ks_code != 1 && ks_code != 2 {
            println!("{file}: n={n} k={k}: K split {ks_code}, not a coded shape");
            continue;
        }
        let raw_bytes = (n * k * 2) as f64;
        let ncopy = ((768.0 * 1048576.0 / raw_bytes).ceil() as usize).max(2);
        let dw0 = upload(&s, &w);
        let pk = pack(dw0.as_ptr(), n, k, ks_code, false).expect("pack");
        let mat = *pk.set.get(pk.key).expect("matrix accepted");
        let rep = *pk.set.report_of(pk.key).unwrap();
        let cw_bytes = n * ks_code as usize * mat.nblk as usize * coded::block_bytes(k);
        let raw_tab = (rep.raw_blocks as usize).max(1) * coded::raw_block_bytes(k);
        let stored = (cw_bytes + rep.raw_blocks as usize * coded::raw_block_bytes(k)) as f64;
        println!(
            "{file} n={n} k={k} KS={ks_code} base={} escapes={} ({:.4}%) raw_blocks={} stored/raw bytes={:.4} ncopy={ncopy} passes={passes}",
            mat.base,
            rep.escapes,
            100.0 * rep.escapes as f64 / (n * k) as f64,
            rep.raw_blocks,
            stored / raw_bytes
        );
        // rotating copies: raw weights, and (coded + raw table) together
        let mut raws = vec![dw0];
        for _ in 1..ncopy {
            let d = DeviceBuf::new(n * k * 2).unwrap();
            memcpy_async(d.as_ptr(), raws[0].as_ptr(), n * k * 2, MEMCPY_DEVICE_TO_DEVICE, &s).unwrap();
            raws.push(d);
        }
        let mut cws: Vec<(DeviceBuf, DeviceBuf)> = Vec::new();
        for _ in 0..ncopy {
            let c = DeviceBuf::new(cw_bytes).unwrap();
            let r = DeviceBuf::new(raw_tab).unwrap();
            memcpy_async(c.as_ptr(), mat.cw, cw_bytes, MEMCPY_DEVICE_TO_DEVICE, &s).unwrap();
            memcpy_async(r.as_ptr(), mat.rawtab, raw_tab, MEMCPY_DEVICE_TO_DEVICE, &s).unwrap();
            cws.push((c, r));
        }
        let mut rng = Rng(42);
        let x: Vec<u16> = (0..16 * k).map(|_| bf16(rng.normal())).collect();
        let dx = upload(&s, &x);
        let (y0, y1) = (DeviceBuf::new(16 * n * 2).unwrap(), DeviceBuf::new(16 * n * 2).unwrap());
        s.sync().unwrap();
        let reps = if n > 100_000 { 16 } else { 100 };
        for &m in &ms {
            let max_m = expected_coded_max_m(k, ks.code());
            if m > max_m {
                println!("  M={m:2}: above the coded limit ({max_m}), served raw");
                continue;
            }
            let cm = |i: usize| CodedMat { cw: cws[i % ncopy].0.as_ptr(), rawtab: cws[i % ncopy].1.as_ptr(), ..mat };
            // bitwise check on copy 0
            assert_eq!(
                kernels::skinny_gemm_with_opts(&s, dx.as_ptr(), raws[0].as_ptr(), y0.as_ptr(), m, n, k, opts).unwrap(),
                Some(ks)
            );
            assert_eq!(
                coded::skinny_gemm_coded_with_opts(&s, dx.as_ptr(), &cm(0), y1.as_ptr(), m, n, opts).unwrap(),
                Some(ks)
            );
            s.sync().unwrap();
            let a: Vec<u16> = d2h(y0.as_ptr(), m * n);
            let b: Vec<u16> = d2h(y1.as_ptr(), m * n);
            let bitdiff = a.iter().zip(&b).filter(|(p, q)| p != q).count();
            if bitdiff > 0 {
                status = 1;
            }
            let mut graphs = Vec::new();
            for which in 0..2 {
                s.begin_capture().unwrap();
                for i in 0..reps {
                    if which == 0 {
                        assert_eq!(
                            kernels::skinny_gemm_with_opts(&s, dx.as_ptr(), raws[i % ncopy].as_ptr(), y0.as_ptr(), m, n, k, opts).unwrap(),
                            Some(ks)
                        );
                    } else {
                        assert_eq!(
                            coded::skinny_gemm_coded_with_opts(&s, dx.as_ptr(), &cm(i), y1.as_ptr(), m, n, opts).unwrap(),
                            Some(ks)
                        );
                    }
                }
                let g = s.end_capture().unwrap();
                g.launch(&s).unwrap(); // warm
                graphs.push(g);
            }
            s.sync().unwrap();
            let (mut tr, mut tc, mut rat) = (Vec::new(), Vec::new(), Vec::new());
            for pass in 0..passes {
                let mut t = [0f64; 2];
                for j in 0..2 {
                    let which = if pass & 1 == 1 { 1 - j } else { j };
                    let t0 = Instant::now();
                    graphs[which].launch(&s).unwrap();
                    s.sync().unwrap();
                    t[which] = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
                }
                tr.push(t[0]);
                tc.push(t[1]);
                rat.push(t[1] / t[0]);
            }
            let (rmin, rmax) = (rat.iter().cloned().fold(f64::MAX, f64::min), rat.iter().cloned().fold(0.0, f64::max));
            let (trmin, trmax) = (tr.iter().cloned().fold(f64::MAX, f64::min), tr.iter().cloned().fold(0.0, f64::max));
            let (mr, mc, mrat) = (median(&mut tr.clone()), median(&mut tc.clone()), median(&mut rat.clone()));
            println!(
                "  M={m:2} raw {mr:8.2} us [{trmin:7.2}..{trmax:7.2}] {:6.1} GB/s | coded {mc:8.2} us {:6.1} GB/s phys | ratio med {mrat:.3} [{rmin:.3}..{rmax:.3}] | saved {:7.2} us | bitdiff {bitdiff}",
                raw_bytes / (mr * 1e-6) / 1e9,
                stored / (mc * 1e-6) / 1e9,
                mr - mc
            );
        }
        let _ = (MEMCPY_DEVICE_TO_HOST, &y0, &y1);
    }
    status
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    let big_n = match parse_big_n(&args) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("skinnycoded: {e}");
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
    };
    let opts = SkinnyOpts { big_n };
    let code = if args.iter().any(|a| a == "--selftest") {
        selftest(args.iter().any(|a| a == "--small"), args.iter().any(|a| a == "--zero-trailer"), opts)
    } else if args.iter().any(|a| a == "--bench") {
        bench(&args, opts)
    } else {
        eprintln!("{USAGE}");
        2
    };
    std::process::exit(code);
}
