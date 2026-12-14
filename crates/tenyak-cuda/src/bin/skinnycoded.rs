//! #60: the lossless 12-bit coded BF16 skinny GEMM against the raw one.
//!
//! ```text
//! tools/gpu ./target/release/skinnycoded --selftest                  # synthetic, bitwise; exit 1 on any diff
//! tools/gpu ./target/release/skinnycoded --selftest --small          # reduced list (the sanitizer stage)
//! tools/gpu ./target/release/skinnycoded --selftest --zero-trailer   # negative control: MUST exit 1
//! tools/gpu --exclusive ./target/release/skinnycoded --bench --w FILE:N:K[,FILE:N:K...] [--m 1,2,3,4,8,16] [--passes 9]
//! ```
//!
//! **Selftest.**  For every shape and injection case it packs with the device packer, checks the bytes
//! against the host reference packer (`coded::reference_pack`) and the host round trip, then runs the coded
//! GEMM and `ty_skinny_gemm` at M = 1..16 and compares every output bit (so also `Inf` and `NaN` weights, `+-0`,
//! subnormals, escapes in a chunk, raw blocks, `k` tails that leave a block partly padding, a row prefix, and a row view
//! of the packed matrix (`CodedMat::rows`, `kv_w`'s K / V halves) against the raw kernel on the same rows).
//! A coded call the dispatcher declines (M above the limit for the K split) must return "raw", never a result.
//! The K split is taken from `ty_skinny_ks`, so the same list serves `TENYAK_SKINNY_BIG_N` variants; a coded
//! kernel summing in a different order than the raw kernel would differ in the last bit and fail here.
//!
//! **Bench.**  Real weights (the dumps `tmp/orch/g6-decode-bytes/proto/w/*.bin`, bf16 `[n][k]`).  Raw and
//! coded+rawtab copies rotate together over >= 768 MiB so no side is served from L2; the stored bytes include
//! the raw table; each side is `reps` launches captured into a CUDA graph (PDL edges included), replayed in
//! ABBA order, median and min..max of the per-pass ratio.

use std::os::raw::c_void;
use std::time::Instant;

use tenyak_cuda::coded::{self, CodedMat, CodedPacker, PackItem, PackRule};
use tenyak_cuda::kernels;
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
fn selftest_case(s: &Stream, c: &Case, ms: &[usize], zero_trailer: bool, seed: u64) -> Result<(usize, usize), String> {
    let ks = coded::skinny_ks(c.n, c.k);
    if ks != 1 && ks != 2 {
        return Ok((0, 0)); // not a coded shape under this environment
    }
    let w = gen_weights(c, seed);
    let dw = upload(s, &w);
    let pk = pack(dw.as_ptr(), c.n, c.k, ks, zero_trailer)?;
    let mat: CodedMat = *pk.set.get(pk.key).ok_or_else(|| format!("{}: the packer rejected the matrix", c.name))?;
    let rep = *pk.set.report_of(pk.key).unwrap();
    let mut diffs = 0usize;
    let mut total = 0usize;

    // device packer == host reference packer, and the codec round-trips
    if !zero_trailer && c.n * c.k <= 6_000_000 {
        let (cw, raw, base, st) = coded::reference_pack(&w, c.n, c.k, ks as usize);
        let nblk = coded::nblk_for(c.k, ks as usize);
        if base != mat.base || mat.nblk as usize != nblk {
            return Err(format!("{}: base/nblk differ: device {} {}, host {} {}", c.name, mat.base, mat.nblk, base, nblk));
        }
        if st != [rep.escapes, rep.esc_blocks, rep.raw_blocks] {
            return Err(format!("{}: packer stats differ: device {:?}, host {:?}", c.name, [rep.escapes, rep.esc_blocks, rep.raw_blocks], st));
        }
        let dev_cw: Vec<u8> = d2h(mat.cw, cw.len());
        if dev_cw != cw {
            let at = dev_cw.iter().zip(&cw).position(|(a, b)| a != b).unwrap();
            return Err(format!("{}: device packed bytes differ from the host packer at byte {at} (block {}, offset {})", c.name, at / coded::BLK, at % coded::BLK));
        }
        let dev_raw: Vec<u16> = d2h(mat.rawtab, raw.len());
        if dev_raw != raw {
            return Err(format!("{}: device raw table differs from the host packer", c.name));
        }
        if coded::reference_unpack(&cw, &raw, base, c.n, c.k, ks as usize) != w {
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
    let view = if vn > 0 && coded::skinny_ks(vn, c.k) == ks { Some(mat.rows(v0, vn).ok_or_else(|| format!("{}: no row view {v0}+{vn}", c.name))?) } else { None };
    let view_raw = (dw.as_ptr() as *const u8).wrapping_add(v0 * c.k * 2) as *const c_void;
    let mut calls: Vec<(usize, *const c_void, CodedMat)> = vec![(c.n, dw.as_ptr(), mat)];
    if c.prefix > 0 && coded::skinny_ks(c.prefix, c.k) == ks {
        calls.push((c.prefix, dw.as_ptr(), mat));
    }
    if let Some(v) = view {
        calls.push((vn, view_raw, v));
    }
    for &(n_call, raw, cm) in &calls {
        for &m in ms {
            y0.zero().unwrap();
            y1.zero().unwrap();
            kernels::skinny_gemm(s, dx.as_ptr(), raw, y0.as_ptr(), m, n_call, c.k).map_err(|e| format!("raw gemm: cuda {e}"))?;
            let served = coded::skinny_gemm_coded(s, dx.as_ptr(), &cm, y1.as_ptr(), m, n_call).map_err(|e| format!("coded gemm: cuda {e}"))?;
            s.sync().map_err(|e| format!("sync: cuda {e}"))?;
            let want_served = m <= if ks == 1 { 16 } else { 8 } && std::env::var("TENYAK_SKINNY_BIG_W").map(|v| v == "4").unwrap_or(true);
            if served != want_served {
                return Err(format!("{}: M={m} n={n_call}: dispatcher served={served}, expected {want_served}", c.name));
            }
            if !served {
                continue;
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
        c.name, c.n, c.k, ks, mat.base, rep.escapes, rep.esc_blocks, rep.raw_blocks, total, diffs
    );
    Ok((total, diffs))
}

fn selftest(small: bool, zero_trailer: bool) -> i32 {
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
            case("tiny ks2 k=64 n=128", 128, 64, 0.001, true, 0),
        ]
    };
    let ms = if small { &ms_small } else { &ms_all };
    let (mut total, mut diffs, mut errors) = (0usize, 0usize, 0usize);
    let t0 = Instant::now();
    println!(
        "skinnycoded selftest{}{}: TENYAK_SKINNY_BIG_N={} TENYAK_SKINNY_BIG_W={}",
        if small { " (small)" } else { "" },
        if zero_trailer { " [negative control: every trailer count zeroed]" } else { "" },
        std::env::var("TENYAK_SKINNY_BIG_N").unwrap_or_else(|_| "default".into()),
        std::env::var("TENYAK_SKINNY_BIG_W").unwrap_or_else(|_| "default".into())
    );
    for (i, c) in cases.iter().enumerate() {
        match selftest_case(&s, c, ms, zero_trailer, 1000 + i as u64) {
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
    println!("{total} outputs compared, {diffs} differ, {errors} errors, {:.1} s", t0.elapsed().as_secs_f64());
    if zero_trailer {
        println!("{}", if diffs > 0 { "negative control: differences found, as it must (exit 1)" } else { "NEGATIVE CONTROL DID NOT FAIL: the check is vacuous" });
        return if diffs > 0 && errors == 0 { 1 } else { 3 };
    }
    if total == 0 {
        println!("FAIL: nothing was compared");
        return 1;
    }
    if diffs == 0 && errors == 0 {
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

fn bench(args: &[String]) -> i32 {
    let specs = arg(args, "--w").unwrap_or_default();
    if specs.is_empty() {
        eprintln!("usage: skinnycoded --bench --w FILE:N:K[,FILE:N:K...] [--m 1,2,3,4,8,16] [--passes 9] [--inject 0.0]");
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
        let ks = coded::skinny_ks(n, k);
        if ks != 1 && ks != 2 {
            println!("{file}: n={n} k={k}: K split {ks}, not a coded shape");
            continue;
        }
        let raw_bytes = (n * k * 2) as f64;
        let ncopy = ((768.0 * 1048576.0 / raw_bytes).ceil() as usize).max(2);
        let dw0 = upload(&s, &w);
        let pk = pack(dw0.as_ptr(), n, k, ks, false).expect("pack");
        let mat = *pk.set.get(pk.key).expect("matrix accepted");
        let rep = *pk.set.report_of(pk.key).unwrap();
        let cw_bytes = n * ks as usize * mat.nblk as usize * coded::BLK;
        let raw_tab = (rep.raw_blocks as usize).max(1) * coded::RAW_BLK_BYTES;
        let stored = (cw_bytes + rep.raw_blocks as usize * coded::RAW_BLK_BYTES) as f64;
        println!(
            "{file} n={n} k={k} KS={ks} base={} escapes={} ({:.4}%) raw_blocks={} stored/raw bytes={:.4} ncopy={ncopy} passes={passes}",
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
            let max_m = if ks == 1 { 16 } else { 8 };
            if m > max_m {
                println!("  M={m:2}: above the coded limit for KS={ks} ({max_m}), served raw");
                continue;
            }
            let cm = |i: usize| CodedMat { cw: cws[i % ncopy].0.as_ptr(), rawtab: cws[i % ncopy].1.as_ptr(), ..mat };
            // bitwise check on copy 0
            kernels::skinny_gemm(&s, dx.as_ptr(), raws[0].as_ptr(), y0.as_ptr(), m, n, k).unwrap();
            assert!(coded::skinny_gemm_coded(&s, dx.as_ptr(), &cm(0), y1.as_ptr(), m, n).unwrap());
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
                        kernels::skinny_gemm(&s, dx.as_ptr(), raws[i % ncopy].as_ptr(), y0.as_ptr(), m, n, k).unwrap();
                    } else {
                        assert!(coded::skinny_gemm_coded(&s, dx.as_ptr(), &cm(i), y1.as_ptr(), m, n).unwrap());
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
    let code = if args.iter().any(|a| a == "--selftest") {
        selftest(args.iter().any(|a| a == "--small"), args.iter().any(|a| a == "--zero-trailer"))
    } else if args.iter().any(|a| a == "--bench") {
        bench(&args)
    } else {
        eprintln!("usage: skinnycoded --selftest [--small] [--zero-trailer] | --bench --w FILE:N:K[,...] [--m 1,2,..] [--passes N]");
        2
    };
    std::process::exit(code);
}
