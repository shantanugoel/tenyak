//! #74: go/no-go microbench for a coded tensor-core GEMM at M > 16 (the coded copy of #60 read by a
//! `mma.sync` GEMM instead of only by the M <= 16 skinny GEMV), against cuBLASLt on the raw weights.
//! Nothing here touches the engine: the kernels are `kernels/tenyak_coded_tc.cu`.
//!
//! ```text
//! tools/gpu ./target/release/codedtc --selftest [--small]               # synthetic, bitwise; exit 1 on any diff
//! tools/gpu ./target/release/codedtc --selftest --small --zero-trailer  # negative control: MUST exit 1 (3 = it did not)
//! TENYAK_LT_CACHE=tmp/plan74/ltplans2.txt \
//! tools/gpu --exclusive --needs-gib 8 ./target/release/codedtc --bench --model models/qwen4-35b-a3b \
//!     [--shapes A,B,C,H[,D,K4]] [--m 32,64,128,256,1024,2048,4096,8192,16384] [--tch 4] [--passes 11] [--target-ms 20] \
//!     [--variants all] [--json tmp/plan74/run1.json]
//! tools/gpu --exclusive ./target/release/codedtc --bench --model models/inkling-2-mini \
//!     --tensor model.llm.layers.0.attn.wq_du.weight --tch 3,1                               # optional, #69
//! ./target/release/codedtc --report tmp/plan74/run1.json[,tmp/plan74/run2.json]            # tables from the JSON
//! ```
//!
//! Three ways to serve M > 16 from the coded copy are measured against cuBLASLt on raw weights:
//!
//! * **L**: the engine path (`Lt::gemm_bf16_raw`, the timed pick persisted in `TENYAK_LT_CACHE`), **L\***: the
//!   fastest of the same heuristic candidates, each timed properly.
//! * **TC-raw / TC-coded**: one hand-written `mma.sync` kernel, fp32 accumulate over k16 steps in ascending K, no
//!   split-K; the coded variant decodes into the *same* shared-memory slots, so it is bit-identical to TC-raw.
//! * **DS**: decode the coded matrix to a scratch (one bandwidth pass) and run L's exact cuBLASLt algorithm on it:
//!   bit-identical to L.
//!
//! L's algorithm is pinned, not guessed: the bench reads the exact index the engine path stored in the cache file
//! (`TENYAK_LT_CACHE` must name a *copy* of the live cache -- the engine path appends a pick for every key it has
//! not seen, and the live file is shared state) and proves it bitwise (`ty_tcg_lt_run(idx)` == `Lt::gemm_bf16_raw`).
//! Every other candidate that reproduces the same bits is logged too.
//!
//! **Numerics** (the per-GEMM stand-in for NLL, the `ltcheck` method): on 64 sampled rows, the fp64 product rounded
//! once to bf16; exact fraction, max ulp distance and mean relative error for L and TC-raw.
//!
//! **Timing**: each arm is a CUDA graph of `reps` launches over rotating weight copies (>= 768 MiB, so no side is
//! served from L2), replayed `passes` times in a rotated order (reversed on odd passes) with an A/A arm opposite L;
//! the per-pass ratios are reported as median [min..max]. A cell whose A/A is outside 1 +- 0.5% is measured again (at
//! most 3 more times, another rotation); a cell that never gets there is kept and flagged (`aa_ok` = false).
//! `--target-ms` sizes `reps` so one replay lasts about that long (the shorter, the noisier on a shared machine).

use std::collections::BTreeMap;
use std::os::raw::c_void;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{json, Value};
use tenyak_cuda::coded::{self, CodedPacker, PackItem, PackRule};
use tenyak_cuda::coded_tc::{self, CodedView};
use tenyak_cuda::{bf16_to_f32, f32_to_bf16, legacy_sync, memcpy_async, memset_async, DeviceBuf, GraphExec, Lt, Stream, MEMCPY_DEVICE_TO_DEVICE};
use tenyak_model::safetensors::{Dtype, ShardHeader};

// ------------------------------------------------------------------------------------------ helpers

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

fn flag(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

fn bf16(v: f32) -> u16 {
    f32_to_bf16(v)
}

fn median(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n == 0 {
        return f64::NAN;
    }
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn minmax(v: &[f64]) -> (f64, f64) {
    (v.iter().cloned().fold(f64::MAX, f64::min), v.iter().cloned().fold(f64::MIN, f64::max))
}

fn upload<T: Copy>(v: &[T]) -> DeviceBuf {
    let d = DeviceBuf::new(std::mem::size_of_val(v).max(16)).expect("alloc");
    d.copy_from_host(v).expect("h2d");
    // the synchronous copy goes through the legacy stream; everything below runs on a non-blocking one
    legacy_sync().expect("legacy sync");
    d
}

fn d2h<T: Copy + Default>(p: *const c_void, count: usize) -> Vec<T> {
    let mut v = vec![T::default(); count];
    let rc = unsafe { tenyak_cuda::device_to_host(v.as_mut_ptr() as *mut c_void, p, count * std::mem::size_of::<T>()) };
    assert_eq!(rc, 0, "d2h");
    v
}

fn fill_nan(s: &Stream, p: *mut c_void, bytes: usize) {
    memset_async(p, 0xff, bytes, s).expect("memset");
}

fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

// ------------------------------------------------------------------------------------------ numerics

fn bf16_f64(b: u16) -> f64 {
    bf16_to_f32(b) as f64
}

/// The bf16 nearest to `v` (ties to even), rounding the fp64 value once.
fn f64_to_bf16(v: f64) -> u16 {
    let neg = v < 0.0;
    let mag = v.abs();
    let m0 = bf16(mag as f32) & 0x7fff;
    let mut best = m0;
    let mut be = (bf16_f64(m0) - mag).abs();
    for c in [m0.wrapping_sub(1), m0.wrapping_add(1)] {
        if c > 0x7f7f {
            continue;
        }
        let e = (bf16_f64(c) - mag).abs();
        if e < be || (e == be && c & 1 == 0 && best & 1 == 1) {
            best = c;
            be = e;
        }
    }
    if neg {
        best | 0x8000
    } else {
        best
    }
}

/// bf16 bits as an integer that increases with the value (so a difference counts ulps across a binade or zero).
fn ord(b: u16) -> i32 {
    if b & 0x8000 != 0 {
        -((b & 0x7fff) as i32)
    } else {
        b as i32
    }
}

#[derive(Clone, Copy, Debug)]
struct Num {
    exact: f64,
    max_ulp: i32,
    mean_rel: f64,
}

/// fp64 dot products of the first `nr` rows of `a` with the rows `cols` of `w`: `[r][j]`.
fn ref_dots(a: &[u16], w: &[u16], nr: usize, k: usize, cols: &[usize]) -> Vec<f64> {
    let af: Vec<f64> = a[..nr * k].iter().map(|&v| bf16_f64(v)).collect();
    let nt = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(4).min(16);
    let chunk = ceil_div(cols.len(), nt).max(1);
    let parts: Vec<(usize, Vec<f64>)> = std::thread::scope(|sc| {
        let hs: Vec<_> = cols
            .chunks(chunk)
            .enumerate()
            .map(|(ci, cc)| {
                let af = &af;
                sc.spawn(move || {
                    let mut loc = vec![0f64; nr * cc.len()];
                    let mut wf = vec![0f64; k];
                    for (jj, &c) in cc.iter().enumerate() {
                        for q in 0..k {
                            wf[q] = bf16_f64(w[c * k + q]);
                        }
                        for r in 0..nr {
                            let ar = &af[r * k..(r + 1) * k];
                            let mut s = 0.0f64;
                            for q in 0..k {
                                s += ar[q] * wf[q];
                            }
                            loc[r * cc.len() + jj] = s;
                        }
                    }
                    (ci * chunk, loc)
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = vec![0f64; nr * cols.len()];
    for (j0, loc) in parts {
        let w_ = loc.len() / nr.max(1);
        for r in 0..nr {
            out[r * cols.len() + j0..r * cols.len() + j0 + w_].copy_from_slice(&loc[r * w_..(r + 1) * w_]);
        }
    }
    out
}

/// Compare `out` (row-major `[>= nr][n]`) with the fp64 reference rounded once to bf16.
fn eval_num(out: &[u16], rv: &[f64], nr: usize, n: usize, cols: &[usize]) -> Num {
    let (mut exact, mut max_ulp, mut dsum, mut rsum) = (0usize, 0i32, 0f64, 0f64);
    for r in 0..nr {
        for (j, &c) in cols.iter().enumerate() {
            let x = out[r * n + c];
            let v = rv[r * cols.len() + j];
            let want = f64_to_bf16(v);
            if x == want {
                exact += 1;
            }
            max_ulp = max_ulp.max((ord(x) - ord(want)).abs());
            dsum += (bf16_f64(x) - v).abs();
            rsum += v.abs();
        }
    }
    let total = (nr * cols.len()).max(1);
    Num { exact: exact as f64 / total as f64, max_ulp, mean_rel: dsum / rsum.max(1e-300) }
}

/// ltcheck's negative control, on this metric: two K halves each rounded to bf16 then added (a split-K that reduces
/// in the output type) must NOT look exact.  Returns the exact fraction of the emulated double rounding.
fn metric_control() -> f64 {
    let mut rng = Rng(11);
    let (n, k) = (512usize, 2048usize);
    let w: Vec<u16> = (0..n * k).map(|_| bf16(rng.normal() * 0.05)).collect();
    let a: Vec<u16> = (0..k).map(|_| bf16(rng.normal())).collect();
    let cols: Vec<usize> = (0..n).collect();
    let full = ref_dots(&a, &w, 1, k, &cols);
    let lo = ref_dots(&a[..k / 2], &w_halves(&w, n, k, 0), 1, k / 2, &cols);
    let hi = ref_dots(&a[k / 2..], &w_halves(&w, n, k, 1), 1, k / 2, &cols);
    let rb = |v: f64| bf16_f64(f64_to_bf16(v));
    let mut out = vec![0u16; n];
    for j in 0..n {
        out[j] = f64_to_bf16(rb(lo[j]) + rb(hi[j]));
    }
    eval_num(&out, &full, 1, n, &cols).exact
}

fn w_halves(w: &[u16], n: usize, k: usize, half: usize) -> Vec<u16> {
    let h = k / 2;
    let mut v = Vec::with_capacity(n * h);
    for j in 0..n {
        v.extend_from_slice(&w[j * k + half * h..j * k + (half + 1) * h]);
    }
    v
}

// ------------------------------------------------------------------------------------------ selftest

#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    n: usize,
    k: usize,
    ks: usize,
    esc: f64,
    special: bool,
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
        for &s in sp.iter() {
            for _ in 0..3 {
                w[(r.next() as usize) % len] = s;
            }
        }
    }
    w
}

fn as_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn zero_trailers(cw: &mut [u8], tch: usize, blocks: usize) {
    let blkb = coded_tc::blk_bytes(tch);
    for b in 0..blocks {
        cw[b * blkb + 384 * tch..(b + 1) * blkb].fill(0);
    }
}

/// (words compared, words that differ, structural errors)
#[derive(Default)]
struct Tally {
    total: usize,
    diffs: usize,
    errors: usize,
}

fn count_diff(a: &[u16], b: &[u16]) -> usize {
    if a == b {
        0
    } else {
        a.iter().zip(b).filter(|(p, q)| p != q).count()
    }
}

fn selftest_case(s: &Stream, c: &Case, ms: &[usize], zero_trailer: bool, seed: u64, t: &mut Tally) {
    let w = gen_weights(c, seed);
    let dw = upload(&w);
    let max_m = *ms.iter().max().unwrap();
    let mut r = Rng(seed ^ 0x55aa);
    let a_all: Vec<u16> = (0..max_m * c.k).map(|_| bf16(r.normal())).collect();
    let da = upload(&a_all);
    let ocap = max_m * c.n * 2;
    let (o_raw, o_cod) = (DeviceBuf::new(ocap).unwrap(), DeviceBuf::new(ocap).unwrap());
    let nv = coded_tc::variants();
    let numeric_ok = !c.special && !zero_trailer;
    let mut line = String::new();

    for tch in [4usize, 3, 1] {
        let (mut cw, raw, base, st) = coded_tc::reference_pack_t(&w, c.n, c.k, c.ks, tch, None);
        let nblk = coded_tc::nblk_t(c.k, c.ks, tch);
        let blocks = c.n * c.ks * nblk;
        // 1. host packer == #60's host packer at T = 4, and == the device packer where that one runs
        if tch == 4 {
            let (cw0, raw0, base0, st0) = coded::reference_pack(&w, c.n, c.k, c.ks);
            if cw0 != cw || raw0 != raw || base0 != base || st0 != st {
                eprintln!("  {}: reference_pack_t(4) differs from coded::reference_pack", c.name);
                t.errors += 1;
            }
            if c.ks <= 2 && c.n * c.k <= 6_000_000 && !zero_trailer {
                let item = PackItem { key: 7, w: dw.as_ptr(), n: c.n, k: c.k, ks: c.ks as i32 };
                let mut p = CodedPacker::start_with(vec![item], false, PackRule::Any).expect("packer start");
                p.wait().expect("packer wait");
                let set = p.into_set();
                match set.get(7) {
                    None => {
                        eprintln!("  {}: the device packer rejected the matrix", c.name);
                        t.errors += 1;
                    }
                    Some(mat) => {
                        let dev_cw: Vec<u8> = d2h(mat.cw, cw.len());
                        let dev_raw: Vec<u16> = d2h(mat.rawtab, raw.len());
                        if dev_cw != cw || dev_raw != raw || mat.base != base || mat.nblk as usize != nblk {
                            eprintln!("  {}: the device packer's bytes differ from reference_pack_t(4)", c.name);
                            t.errors += 1;
                        }
                    }
                }
            }
        }
        // host round trip, before the trailers are zeroed
        if coded_tc::reference_unpack_t(&cw, &raw, base, c.n, c.k, c.ks, tch) != w {
            eprintln!("  {}: T={tch}: the host round trip is not exact", c.name);
            t.errors += 1;
        }
        if zero_trailer {
            zero_trailers(&mut cw, tch, blocks);
        }
        let dcw = upload(&cw);
        let raw_bytes = as_bytes(&raw);
        let drt = upload(&raw_bytes);
        let view = CodedView { cw: dcw.as_ptr(), rawtab: drt.as_ptr(), base, ks: c.ks as i32, nblk: nblk as i32, tch: tch as i32, n: c.n, k: c.k };

        // 2. decode to scratch round-trips every weight bit
        let scratch = DeviceBuf::new(c.n * c.k * 2).unwrap();
        fill_nan(s, scratch.as_ptr(), c.n * c.k * 2);
        match coded_tc::unpack(s, &view, scratch.as_ptr()) {
            Ok(true) => {}
            other => {
                eprintln!("  {}: T={tch}: unpack returned {other:?}", c.name);
                t.errors += 1;
            }
        }
        s.sync().unwrap();
        let un: Vec<u16> = d2h(scratch.as_ptr(), c.n * c.k);
        let d = count_diff(&un, &w);
        t.total += w.len();
        t.diffs += d;
        if d > 0 && !zero_trailer {
            eprintln!("  {}: T={tch}: unpack differs from the original weights in {d} words", c.name);
        }

        // 3-5. TC-coded == TC-raw, raw across variants, rows across M
        let mut prev: Option<(usize, Vec<u16>)> = None;
        for &m in ms {
            let a_ptr = da.as_ptr() as *const c_void;
            let mut raw0: Vec<u16> = Vec::new();
            for v in 0..nv {
                fill_nan(s, o_raw.as_ptr(), m * c.n * 2);
                fill_nan(s, o_cod.as_ptr(), m * c.n * 2);
                let rr = coded_tc::gemm_raw(s, a_ptr, dw.as_ptr(), o_raw.as_ptr(), m, c.n, c.k, v);
                let rc = coded_tc::gemm_coded(s, a_ptr, &view, o_cod.as_ptr(), m, v);
                s.sync().unwrap();
                if rr != Ok(true) || rc != Ok(true) {
                    eprintln!("  {}: T={tch} M={m} variant {v}: raw {rr:?} coded {rc:?} (declined or failed)", c.name);
                    t.errors += 1;
                    continue;
                }
                let (x, y): (Vec<u16>, Vec<u16>) = (d2h(o_raw.as_ptr(), m * c.n), d2h(o_cod.as_ptr(), m * c.n));
                let d = count_diff(&x, &y);
                t.total += x.len();
                t.diffs += d;
                if d > 0 && !zero_trailer {
                    let at = x.iter().zip(&y).position(|(p, q)| p != q).unwrap();
                    eprintln!("  {}: T={tch} M={m} variant {v}: {d} of {} outputs differ coded vs raw (first at {at}: raw {:#06x} coded {:#06x})", c.name, x.len(), x[at], y[at]);
                }
                if v == 0 {
                    raw0 = x;
                } else {
                    let d = count_diff(&raw0, &x);
                    t.total += x.len();
                    t.diffs += d;
                    if d > 0 {
                        eprintln!("  {}: T={tch} M={m}: TC-raw variant {v} differs from variant 0 in {d} outputs", c.name);
                    }
                }
            }
            if raw0.is_empty() {
                continue;
            }
            if let Some((pm, pout)) = &prev {
                let d = count_diff(&raw0[..pm * c.n], pout);
                t.total += pout.len();
                t.diffs += d;
                if d > 0 {
                    eprintln!("  {}: T={tch}: rows of the M={pm} call differ from the same rows of the M={m} call in {d} outputs", c.name);
                }
            }
            // the kernel computes the right product (not only the same wrong one twice)
            if numeric_ok && tch == 4 && m == ms[0] {
                let nr = 2usize.min(m);
                let step = (c.n / 256).max(1);
                let cols: Vec<usize> = (0..c.n).step_by(step).collect();
                let rv = ref_dots(&a_all, &w, nr, c.k, &cols);
                let num = eval_num(&raw0, &rv, nr, c.n, &cols);
                // 2% of the weights are extreme exponents in the escape stress cases: a dot product that cancels
                // to near zero there is many ulps off in any fp32 order, so only the exact fraction is held
                let (floor, ulps) = if c.esc > 0.001 { (0.95, i32::MAX) } else { (0.99, 1) };
                if num.exact < floor || num.max_ulp > ulps {
                    eprintln!("  {}: TC-raw vs fp64: exact {:.2}% max {} ulp", c.name, 100.0 * num.exact, num.max_ulp);
                    t.errors += 1;
                }
                line = format!("exact vs fp64 {:.1}%", 100.0 * num.exact);
            }
            prev = Some((m, raw0));
        }
        // 6. m = 16 stays on the skinny kernel
        let (r16, c16) = (coded_tc::gemm_raw(s, da.as_ptr(), dw.as_ptr(), o_raw.as_ptr(), 16, c.n, c.k, 0), coded_tc::gemm_coded(s, da.as_ptr(), &view, o_cod.as_ptr(), 16, 0));
        if r16 != Ok(false) || c16 != Ok(false) {
            eprintln!("  {}: m = 16 must be declined, got raw {r16:?} coded {c16:?}", c.name);
            t.errors += 1;
        }
        s.sync().unwrap();
        if tch == 4 {
            println!("  {:<24} n={:<5} k={:<5} ks={} base={:<3} esc={:<6} esc_blocks={:<5} raw_blocks={:<5} | {}", c.name, c.n, c.k, c.ks, base, st[0], st[1], st[2], line);
        }
    }
}

/// The FFI's decline paths: each of these must return "declined" (Ok(false)), never run.
fn decline_checks(s: &Stream, t: &mut Tally) {
    let (n, k, ks, tch) = (256usize, 2048usize, 1usize, 4usize);
    let c = Case { name: "decline", n, k, ks, esc: 0.0, special: false };
    let w = gen_weights(&c, 5);
    let (cw, raw, base, _) = coded_tc::reference_pack_t(&w, n, k, ks, tch, None);
    let nblk = coded_tc::nblk_t(k, ks, tch);
    let (dw, dcw, drt) = (upload(&w), upload(&cw), upload(&as_bytes(&raw)));
    let a = upload(&vec![bf16(1.0); 64 * k]);
    let out = DeviceBuf::new(64 * n * 2).unwrap();
    let ok = CodedView { cw: dcw.as_ptr(), rawtab: drt.as_ptr(), base, ks: ks as i32, nblk: nblk as i32, tch: tch as i32, n, k };
    let nv = coded_tc::variants();
    let mut cases: Vec<(&str, Result<bool, i32>)> = Vec::new();
    let go = |v: &CodedView, m: usize, var: usize, a_off: usize| coded_tc::gemm_coded(s, (a.as_ptr() as usize + a_off) as *const c_void, v, out.as_ptr(), m, var);
    cases.push(("good call runs", go(&ok, 32, 0, 0)));
    cases.push(("tch = 2", go(&CodedView { tch: 2, ..ok }, 32, 0, 0)));
    cases.push(("tch = 0", go(&CodedView { tch: 0, ..ok }, 32, 0, 0)));
    cases.push(("base = 121", go(&CodedView { base: 121, ..ok }, 32, 0, 0)));
    cases.push(("base = -1", go(&CodedView { base: -1, ..ok }, 32, 0, 0)));
    cases.push(("ks = 5", go(&CodedView { ks: 5, nblk: 1, ..ok }, 32, 0, 0)));
    cases.push(("ks = 0", go(&CodedView { ks: 0, ..ok }, 32, 0, 0)));
    cases.push(("nblk off by one", go(&CodedView { nblk: nblk as i32 + 1, ..ok }, 32, 0, 0)));
    cases.push(("k % 8 != 0", go(&CodedView { k: 2052, ..ok }, 32, 0, 0)));
    cases.push(("k < 8", go(&CodedView { k: 4, ..ok }, 32, 0, 0)));
    cases.push(("n = 0", go(&CodedView { n: 0, ..ok }, 32, 0, 0)));
    cases.push(("variant out of range", go(&ok, 32, nv, 0)));
    cases.push(("m = 16", go(&ok, 16, 0, 0)));
    cases.push(("m = 0", go(&ok, 0, 0, 0)));
    cases.push(("misaligned A", go(&ok, 32, 0, 8)));
    cases.push(("misaligned cw", go(&CodedView { cw: (dcw.as_ptr() as usize + 8) as *const c_void, ..ok }, 32, 0, 0)));
    cases.push(("misaligned rawtab", go(&CodedView { rawtab: (drt.as_ptr() as usize + 8) as *const c_void, ..ok }, 32, 0, 0)));
    cases.push(("raw: m = 16", coded_tc::gemm_raw(s, a.as_ptr(), dw.as_ptr(), out.as_ptr(), 16, n, k, 0)));
    cases.push(("raw: variant out of range", coded_tc::gemm_raw(s, a.as_ptr(), dw.as_ptr(), out.as_ptr(), 32, n, k, nv)));
    cases.push(("raw: misaligned W", coded_tc::gemm_raw(s, a.as_ptr(), (dw.as_ptr() as usize + 8) as *const c_void, out.as_ptr(), 32, n, k, 0)));
    cases.push(("unpack: tch = 2", coded_tc::unpack(s, &CodedView { tch: 2, ..ok }, out.as_ptr())));
    cases.push(("unpack: ks = 5", coded_tc::unpack(s, &CodedView { ks: 5, nblk: 1, ..ok }, out.as_ptr())));
    cases.push(("unpack: nblk off by one", coded_tc::unpack(s, &CodedView { nblk: nblk as i32 + 1, ..ok }, out.as_ptr())));
    s.sync().unwrap();
    let mut bad = 0;
    for (i, (what, r)) in cases.iter().enumerate() {
        let want = if i == 0 { Ok(true) } else { Ok(false) };
        if *r != want {
            eprintln!("  decline check '{what}': got {r:?}, want {want:?}");
            bad += 1;
        }
    }
    println!("  decline checks: {} cases, {} wrong", cases.len(), bad);
    t.errors += bad;
}

fn selftest(small: bool, zero_trailer: bool) -> i32 {
    let s = Stream::new_nonblocking().expect("stream");
    let ms: &[usize] = if small { &[17, 33] } else { &[17, 33, 100, 257] };
    let shapes: &[(&'static str, usize, usize, usize)] = if small {
        &[("256x2048 ks1", 256, 2048, 1), ("256x2048 ks2", 256, 2048, 2), ("140x2304 ks1 N-tail", 140, 2304, 1), ("160x1032 ks2 K-tail", 160, 1032, 2), ("128x512 ks4", 128, 512, 4)]
    } else {
        &[("8192x2048 ks1", 8192, 2048, 1), ("2048x4096 ks2", 2048, 4096, 2), ("1000x2304 ks1 N-tail", 1000, 2304, 1), ("640x2048 ks4", 640, 2048, 4), ("300x1032 ks2 K-tail", 300, 1032, 2)]
    };
    // plain, escapes + specials, and enough escapes to force raw blocks
    let injections: &[(f64, bool)] = if small { &[(0.0005, true), (0.02, false)] } else { &[(0.0, false), (0.0005, true), (0.02, false)] };
    let mut t = Tally::default();
    let t0 = Instant::now();
    println!("codedtc selftest{}{}: {} variants", if small { " (small)" } else { "" }, if zero_trailer { " [zero-trailer control]" } else { "" }, coded_tc::variants());
    if !zero_trailer {
        decline_checks(&s, &mut t);
        let neg = metric_control();
        let ok = neg < 0.9;
        println!("  metric negative control (emulated bf16 split-K): {:.1}% exact -> {}", 100.0 * neg, if ok { "rejected" } else { "NOT DETECTED" });
        if !ok {
            t.errors += 1;
        }
    }
    let mut seed = 1u64;
    for &(name, n, k, ks) in shapes {
        for &(esc, special) in injections {
            seed += 1;
            let c = Case { name, n, k, ks, esc, special };
            selftest_case(&s, &c, ms, zero_trailer, seed, &mut t);
        }
    }
    println!("  {} words compared, {} differ, {} structural errors, {:.1} s", t.total, t.diffs, t.errors, t0.elapsed().as_secs_f64());
    if zero_trailer {
        return if t.diffs > 0 && t.errors == 0 { 1 } else { 3 };
    }
    if t.total == 0 {
        println!("codedtc selftest: FAIL (nothing was compared)");
        return 1;
    }
    if t.diffs == 0 && t.errors == 0 {
        println!("codedtc selftest: PASS (coded == raw, TC-raw order-invariant, bit for bit)");
        0
    } else {
        println!("codedtc selftest: FAIL");
        1
    }
}

// ------------------------------------------------------------------------------------------ bench

fn git(args: &[&str]) -> String {
    std::process::Command::new("git").args(args).output().ok().map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string()).unwrap_or_default()
}

/// Entries `m n k ws_mb idx` of the cuBLASLt pick cache; the first matching entry wins, as in the engine.
struct LtCache {
    path: PathBuf,
}

impl LtCache {
    fn lookup(&self, m: usize, n: usize, k: usize, ws_mb: usize) -> Option<usize> {
        let txt = std::fs::read_to_string(&self.path).ok()?;
        for l in txt.lines() {
            let v: Vec<usize> = l.split_whitespace().filter_map(|x| x.parse().ok()).collect();
            if v.len() == 5 && v[0] == m && v[1] == n && v[2] == k && v[3] == ws_mb {
                return Some(v[4]);
            }
        }
        None
    }
}

struct ShapeData {
    name: String,
    n: usize,
    k: usize,
    ks: usize,
    tch: usize,
    w: Vec<u16>,
    raws: Vec<DeviceBuf>,
    cws: Vec<(DeviceBuf, DeviceBuf)>,
    base: i32,
    nblk: usize,
    stored: f64,
    escapes: u64,
    raw_blocks: u64,
    a_dev: DeviceBuf,
    cols: Vec<usize>,
    refv: Vec<f64>,
    nr_ref: usize,
    scratch: Option<DeviceBuf>,
}

impl ShapeData {
    fn ncopy(&self) -> usize {
        self.raws.len()
    }
    fn raw_bytes(&self) -> f64 {
        (self.n * self.k * 2) as f64
    }
    fn view(&self, i: usize) -> CodedView {
        let (c, r) = &self.cws[i % self.cws.len()];
        CodedView { cw: c.as_ptr(), rawtab: r.as_ptr(), base: self.base, ks: self.ks as i32, nblk: self.nblk as i32, tch: self.tch as i32, n: self.n, k: self.k }
    }
}

fn load_tensors(model: &Path, names: &[String]) -> Result<(Vec<u16>, usize, usize), String> {
    let idx: Value = serde_json::from_slice(&std::fs::read(model.join("model.safetensors.index.json")).map_err(|e| format!("index: {e}"))?).map_err(|e| format!("index json: {e}"))?;
    let wm = idx.get("weight_map").and_then(|v| v.as_object()).ok_or("no weight_map")?;
    let (mut out, mut rows, mut cols) = (Vec::new(), 0usize, 0usize);
    for name in names {
        let shard = wm.get(name).and_then(|v| v.as_str()).ok_or_else(|| format!("tensor not in the index: {name}"))?;
        let file = std::fs::File::open(model.join(shard)).map_err(|e| format!("{shard}: {e}"))?;
        let mm = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| format!("mmap {shard}: {e}"))?;
        let hdr = ShardHeader::parse(&mm)?;
        let m = hdr.tensors.get(name).ok_or_else(|| format!("{name}: not in {shard}"))?;
        if m.dtype != Dtype::BF16 || m.shape.len() != 2 {
            return Err(format!("{name}: want a 2-D BF16 tensor, got {:?} {:?}", m.dtype, m.shape));
        }
        if cols != 0 && cols != m.shape[1] {
            return Err(format!("{name}: k = {} differs from {cols}", m.shape[1]));
        }
        let bytes = &mm[hdr.data_start + m.start..hdr.data_start + m.end];
        out.extend(bytes.as_chunks::<2>().0.iter().map(|c| u16::from_le_bytes(*c)));
        rows += m.shape[0];
        cols = m.shape[1];
    }
    Ok((out, rows, cols))
}

fn class_tensors(class: &str) -> Vec<(String, Vec<String>)> {
    let l = |s: &str| format!("model.language_model.layers.{s}");
    match class {
        "A" => vec![("A in_proj_qkv 8192x2048".into(), vec![l("0.linear_attn.in_proj_qkv.weight")])],
        "B" => vec![("B in_proj_z 4096x2048".into(), vec![l("0.linear_attn.in_proj_z.weight")])],
        "C" => vec![("C out_proj 2048x4096".into(), vec![l("0.linear_attn.out_proj.weight")])],
        "H" => vec![("H lm_head 248320x2048".into(), vec!["lm_head.weight".into()])],
        "D" => vec![("D ple value_proj 2048x2048".into(), vec![l("1.ple.value_proj.weight")])],
        "K4" => vec![("K4 k_proj 512x2048".into(), vec![l("3.self_attn.k_proj.weight")]), ("K4 index_qk_proj 640x2048".into(), vec![l("3.self_attn.indexer.index_qk_proj.weight")])],
        _ => Vec::new(),
    }
}

fn build_shape(s: &Stream, name: &str, w: Vec<u16>, n: usize, k: usize, tch: usize, max_m: usize, cap_cols: usize) -> Result<ShapeData, String> {
    let ks = coded::skinny_ks(n, k) as usize;
    if !k.is_multiple_of(8) {
        return Err(format!("{name}: k = {k} is not a multiple of 8"));
    }
    let raw_bytes = (n * k * 2) as f64;
    let ncopy = ((768.0 * 1048576.0 / raw_bytes).ceil() as usize).max(2).min(if n > 100_000 { 1 } else { usize::MAX });
    let dw0 = upload(&w);
    let nblk = coded_tc::nblk_t(k, ks, tch);
    let cw_bytes = n * ks * nblk * coded_tc::blk_bytes(tch);
    let (base, escapes, raw_blocks, mut cws, keep): (i32, u64, u64, Vec<(DeviceBuf, DeviceBuf)>, Option<coded::CodedSet>);
    let rt_bytes_of = |rb: u64| (rb as usize).max(1) * 512 * tch;
    if tch == 4 && ks <= 2 {
        // the device packer (#60)
        let item = PackItem { key: 7, w: dw0.as_ptr(), n, k, ks: ks as i32 };
        let mut p = CodedPacker::start_with(vec![item], false, PackRule::Any)?;
        p.wait()?;
        let set = p.into_set();
        let mat = *set.get(7).ok_or("the device packer rejected the matrix")?;
        let rep = *set.report_of(7).unwrap();
        base = mat.base;
        escapes = rep.escapes;
        raw_blocks = rep.raw_blocks;
        cws = Vec::new();
        for _ in 0..ncopy {
            let c = DeviceBuf::new(cw_bytes).map_err(|e| format!("alloc coded copy: cuda {e}"))?;
            let r = DeviceBuf::new(rt_bytes_of(raw_blocks)).map_err(|e| format!("alloc raw table: cuda {e}"))?;
            memcpy_async(c.as_ptr(), mat.cw, cw_bytes, MEMCPY_DEVICE_TO_DEVICE, s).map_err(|e| format!("copy: cuda {e}"))?;
            memcpy_async(r.as_ptr(), mat.rawtab, rt_bytes_of(raw_blocks), MEMCPY_DEVICE_TO_DEVICE, s).map_err(|e| format!("copy: cuda {e}"))?;
            cws.push((c, r));
        }
        keep = Some(set);
    } else {
        let (cw, raw, b, st) = coded_tc::reference_pack_t(&w, n, k, ks, tch, None);
        base = b;
        escapes = st[0];
        raw_blocks = st[2];
        cws = Vec::new();
        let rb = as_bytes(&raw);
        let (c0, r0) = (upload(&cw), upload(&rb));
        for i in 0..ncopy {
            cws.push((DeviceBuf::new(cw.len()).map_err(|e| format!("alloc: cuda {e}"))?, DeviceBuf::new(rt_bytes_of(raw_blocks)).map_err(|e| format!("alloc: cuda {e}"))?));
            memcpy_async(cws[i].0.as_ptr(), c0.as_ptr(), cw.len(), MEMCPY_DEVICE_TO_DEVICE, s).map_err(|e| format!("copy: cuda {e}"))?;
            if !rb.is_empty() {
                memcpy_async(cws[i].1.as_ptr(), r0.as_ptr(), rb.len(), MEMCPY_DEVICE_TO_DEVICE, s).map_err(|e| format!("copy: cuda {e}"))?;
            }
        }
        s.sync().map_err(|e| format!("sync: cuda {e}"))?;
        keep = None;
    }
    let _ = keep.as_ref();
    let mut raws = vec![dw0];
    for _ in 1..ncopy {
        let d = DeviceBuf::new(n * k * 2).map_err(|e| format!("alloc raw copy: cuda {e}"))?;
        memcpy_async(d.as_ptr(), raws[0].as_ptr(), n * k * 2, MEMCPY_DEVICE_TO_DEVICE, s).map_err(|e| format!("copy: cuda {e}"))?;
        raws.push(d);
    }
    s.sync().map_err(|e| format!("sync: cuda {e}"))?;
    drop(keep); // the copies are independent of the packer's slab
    let stored = (cw_bytes + raw_blocks as usize * 512 * tch) as f64;
    let mut rng = Rng(42);
    let a_host: Vec<u16> = (0..max_m * k).map(|_| bf16(rng.normal())).collect();
    let a_dev = upload(&a_host);
    let step = ceil_div(n, cap_cols).max(1);
    let cols: Vec<usize> = (0..n).step_by(step).collect();
    let nr_ref = 64usize.min(max_m);
    let refv = ref_dots(&a_host, &w, nr_ref, k, &cols);
    let scratch = if n * k * 2 <= 64 << 20 { Some(DeviceBuf::new(n * k * 2).map_err(|e| format!("alloc scratch: cuda {e}"))?) } else { None };
    Ok(ShapeData { name: name.to_string(), n, k, ks, tch, w, raws, cws, base, nblk, stored, escapes, raw_blocks, a_dev, cols, refv, nr_ref, scratch })
}

const AA_TOL: f64 = 0.005;
const AA_RETRIES: usize = 3;

struct Ctx {
    s: Stream,
    lt: Lt,
    ws: DeviceBuf,
    cache: LtCache,
    passes: usize,
    target_ms: f64,
    vlist: Vec<usize>,
}

fn cap(s: &Stream, reps: usize, mut f: impl FnMut(usize) -> Result<(), String>) -> Result<GraphExec, String> {
    s.begin_capture().map_err(|e| format!("begin_capture: cuda {e}"))?;
    let mut err = None;
    for i in 0..reps {
        if let Err(e) = f(i) {
            err = Some(e);
            break;
        }
    }
    let g = s.end_capture().map_err(|e| format!("end_capture: cuda {e}"));
    match err {
        Some(e) => Err(e),
        None => g,
    }
}

fn replay_us(s: &Stream, g: &GraphExec, reps: usize) -> f64 {
    let t0 = Instant::now();
    g.launch(s).expect("graph launch");
    s.sync().expect("sync");
    t0.elapsed().as_secs_f64() * 1e6 / reps as f64
}


struct ArmGraph {
    name: String,
    g: GraphExec,
    w_bytes: f64,
}

fn cell(ctx: &Ctx, sh: &ShapeData, m: usize) -> Result<Value, String> {
    let s = &ctx.s;
    let (n, k, nc) = (sh.n, sh.k, sh.ncopy());
    let a = sh.a_dev.as_ptr() as *const c_void;
    let (ws, wsb) = (ctx.ws.as_ptr(), ctx.ws.bytes());
    let cbytes = m * n * 2;
    let alloc = || DeviceBuf::new(cbytes).map_err(|e| format!("alloc C: cuda {e}"));
    let (c_l, c_x, c_raw, c_raw2, c_cod, c_ds, c_aa) = (alloc()?, alloc()?, alloc()?, alloc()?, alloc()?, alloc()?, alloc()?);
    let mut fail = false;
    let mut notes: Vec<String> = Vec::new();
    let raw_i = |i: usize| sh.raws[i % nc].as_ptr() as *const c_void;

    // ---- 1. L: the engine path, and the exact candidate it picked
    let ws_mb = wsb >> 20;
    let before = ctx.cache.lookup(m, n, k, ws_mb);
    fill_nan(s, c_l.as_ptr(), cbytes);
    ctx.lt.gemm_bf16_raw(s, a, raw_i(0), c_l.as_ptr(), m, n, k).map_err(|e| format!("engine path: cuda {e}"))?;
    s.sync().map_err(|e| format!("sync: cuda {e}"))?;
    let after = ctx.cache.lookup(m, n, k, ws_mb);
    let returned = coded_tc::lt_candidates(m, n, k, wsb).map_err(|e| format!("lt_candidates: {e}"))?;
    let idx_l = after.unwrap_or(0);
    let l_hit = before.is_some();
    if after.is_none() {
        notes.push(format!("no cache entry after the engine call (returned={returned}): idx 0"));
    }
    if idx_l >= returned {
        return Err(format!("cache idx {idx_l} >= {returned} candidates: the engine would have re-timed (stale cache?)"));
    }
    let l_bits: Vec<u16> = d2h(c_l.as_ptr(), m * n);
    let mut matches: Vec<usize> = Vec::new();
    for idx in 0..returned {
        fill_nan(s, c_x.as_ptr(), cbytes);
        coded_tc::lt_run(s, a, raw_i(0), c_x.as_ptr(), m, n, k, ws, wsb, idx).map_err(|e| format!("lt_run {idx}: {e}"))?;
        s.sync().map_err(|e| format!("sync: cuda {e}"))?;
        let x: Vec<u16> = d2h(c_x.as_ptr(), m * n);
        if x == l_bits {
            matches.push(idx);
        }
    }
    let pinned_ok = matches.contains(&idx_l);
    if !pinned_ok {
        fail = true;
        notes.push(format!("FAIL: candidate {idx_l} (the cache's pick) does not reproduce the engine path's bits; matches {matches:?}"));
    }
    let l_desc = coded_tc::lt_describe(m, n, k, wsb, idx_l);

    // ---- reps
    let mut one = Vec::new();
    for _ in 0..5 {
        let t0 = Instant::now();
        ctx.lt.gemm_bf16_raw(s, a, raw_i(0), c_l.as_ptr(), m, n, k).map_err(|e| format!("engine path: cuda {e}"))?;
        s.sync().map_err(|e| format!("sync: cuda {e}"))?;
        one.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let reps = ((ctx.target_ms * 1000.0 / median(&one)).ceil() as usize).clamp(3, 400);

    // ---- 2. every candidate, timed properly (interleaved rounds, median)
    let cgraphs: Vec<Option<GraphExec>> = (0..returned).map(|idx| cap(s, reps, |i| coded_tc::lt_run(s, a, raw_i(i), c_x.as_ptr(), m, n, k, ws, wsb, idx).map_err(|e| format!("lt_run {idx}: {e}"))).ok()).collect();
    for g in cgraphs.iter().flatten() {
        let _ = replay_us(s, g, reps);
    }
    let mut ct: Vec<Vec<f64>> = vec![Vec::new(); returned];
    for round in 0..5 {
        for off in 0..returned {
            let idx = (off + round) % returned;
            if let Some(g) = &cgraphs[idx] {
                ct[idx].push(replay_us(s, g, reps));
            }
        }
    }
    let cand_us: Vec<f64> = ct.iter().map(|v| if v.is_empty() { f64::NAN } else { median(v) }).collect();
    drop(cgraphs);
    let l_star = (0..returned).filter(|&i| cand_us[i].is_finite()).min_by(|&x, &y| cand_us[x].partial_cmp(&cand_us[y]).unwrap()).ok_or("no candidate could be timed")?;

    // ---- 3. the TC variants: bitwise (coded vs raw, raw vs variant 0), then time, pick the best
    let nvar = coded_tc::variants();
    let all_check = m * n <= 8 << 20; // every variant is compared where the output is small; else the picks only
    let mut var_rows: Vec<Value> = Vec::new();
    let (mut raw_us, mut cod_us) = (vec![f64::NAN; nvar], vec![f64::NAN; nvar]);
    let mut ref_bits: Option<Vec<u16>> = None;
    let (mut bit_coded_raw, mut bit_raw_var) = (0usize, 0usize);
    let check_variant = |v: usize, ref_bits: &mut Option<Vec<u16>>, bcr: &mut usize, brv: &mut usize| -> Result<bool, String> {
        fill_nan(s, c_raw.as_ptr(), cbytes);
        fill_nan(s, c_cod.as_ptr(), cbytes);
        let rr = coded_tc::gemm_raw(s, a, raw_i(0), c_raw.as_ptr(), m, n, k, v).map_err(|e| format!("tc raw v{v}: cuda {e}"))?;
        let rc = coded_tc::gemm_coded(s, a, &sh.view(0), c_cod.as_ptr(), m, v).map_err(|e| format!("tc coded v{v}: cuda {e}"))?;
        s.sync().map_err(|e| format!("sync: cuda {e}"))?;
        if !rr || !rc {
            return Ok(false);
        }
        let (x, y): (Vec<u16>, Vec<u16>) = (d2h(c_raw.as_ptr(), m * n), d2h(c_cod.as_ptr(), m * n));
        *bcr += count_diff(&x, &y);
        match ref_bits {
            None => *ref_bits = Some(x),
            Some(r) => *brv += count_diff(r, &x),
        }
        Ok(true)
    };
    for &v in &ctx.vlist {
        if !all_check {
            break;
        }
        if !check_variant(v, &mut ref_bits, &mut bit_coded_raw, &mut bit_raw_var)? {
            continue;
        }
    }
    let mut usable: Vec<usize> = Vec::new();
    let mut vgraphs: Vec<(usize, GraphExec, GraphExec)> = Vec::new();
    for &v in &ctx.vlist {
        let gr = cap(s, reps, |i| coded_tc::gemm_raw(s, a, raw_i(i), c_raw2.as_ptr(), m, n, k, v).map_err(|e| format!("cuda {e}")).and_then(|ok| if ok { Ok(()) } else { Err("declined".into()) }));
        let gc = cap(s, reps, |i| coded_tc::gemm_coded(s, a, &sh.view(i), c_cod.as_ptr(), m, v).map_err(|e| format!("cuda {e}")).and_then(|ok| if ok { Ok(()) } else { Err("declined".into()) }));
        if let (Ok(gr), Ok(gc)) = (gr, gc) {
            let _ = (replay_us(s, &gr, reps), replay_us(s, &gc, reps));
            vgraphs.push((v, gr, gc));
        }
    }
    let (mut rt, mut cdt): (Vec<Vec<f64>>, Vec<Vec<f64>>) = (vec![Vec::new(); nvar], vec![Vec::new(); nvar]);
    for round in 0..3 {
        for off in 0..vgraphs.len() {
            let (v, gr, gc) = &vgraphs[(off + round) % vgraphs.len()];
            rt[*v].push(replay_us(s, gr, reps));
            cdt[*v].push(replay_us(s, gc, reps));
        }
    }
    for (v, _, _) in &vgraphs {
        raw_us[*v] = median(&rt[*v]);
        cod_us[*v] = median(&cdt[*v]);
        usable.push(*v);
    }
    drop(vgraphs);
    for &v in &ctx.vlist {
        var_rows.push(json!({"v": v, "raw_us": raw_us[v], "coded_us": cod_us[v]}));
    }
    if usable.is_empty() {
        return Err("no TC variant ran".into());
    }
    let vr = *usable.iter().min_by(|&&x, &&y| raw_us[x].partial_cmp(&raw_us[y]).unwrap()).unwrap();
    let vc = *usable.iter().min_by(|&&x, &&y| cod_us[x].partial_cmp(&cod_us[y]).unwrap()).unwrap();
    if !all_check {
        // the picks (and variant 0 for the cross-variant comparison)
        let mut seen = Vec::new();
        for v in [vr, vc, usable[0]] {
            if !seen.contains(&v) {
                seen.push(v);
                check_variant(v, &mut ref_bits, &mut bit_coded_raw, &mut bit_raw_var)?;
            }
        }
    }
    if bit_coded_raw > 0 || bit_raw_var > 0 {
        fail = true;
        notes.push(format!("FAIL: TC-coded vs TC-raw {bit_coded_raw} diffs, TC-raw across variants {bit_raw_var} diffs"));
    }

    // ---- 4. DS == L bit for bit
    let mut bit_ds = 0usize;
    let ds_on = sh.scratch.is_some();
    if let Some(scr) = &sh.scratch {
        fill_nan(s, c_ds.as_ptr(), cbytes);
        fill_nan(s, scr.as_ptr(), n * k * 2);
        coded_tc::unpack(s, &sh.view(0), scr.as_ptr()).map_err(|e| format!("unpack: cuda {e}"))?;
        coded_tc::lt_run(s, a, scr.as_ptr(), c_ds.as_ptr(), m, n, k, ws, wsb, idx_l).map_err(|e| format!("lt_run (DS): {e}"))?;
        s.sync().map_err(|e| format!("sync: cuda {e}"))?;
        let x: Vec<u16> = d2h(c_ds.as_ptr(), m * n);
        bit_ds = count_diff(&x, &l_bits);
        let un: Vec<u16> = d2h(scr.as_ptr(), n * k);
        let un_diff = count_diff(&un, &sh.w);
        if bit_ds > 0 || un_diff > 0 {
            fail = true;
            notes.push(format!("FAIL: DS vs L {bit_ds} diffs, unpacked weights vs original {un_diff} diffs"));
        }
    }

    // ---- 5. numerics (fp64 rounded once), L and TC-raw
    fill_nan(s, c_raw.as_ptr(), cbytes);
    coded_tc::gemm_raw(s, a, raw_i(0), c_raw.as_ptr(), m, n, k, vr).map_err(|e| format!("tc raw: cuda {e}"))?;
    s.sync().map_err(|e| format!("sync: cuda {e}"))?;
    let nr = sh.nr_ref.min(m);
    let tc_bits: Vec<u16> = d2h(c_raw.as_ptr(), m * n);
    let tc_vs_l = count_diff(&tc_bits, &l_bits);
    let (out_l, out_t) = (l_bits[..nr * n].to_vec(), tc_bits[..nr * n].to_vec());
    let (num_l, num_t) = (eval_num(&out_l, &sh.refv, nr, n, &sh.cols), eval_num(&out_t, &sh.refv, nr, n, &sh.cols));

    // ---- 6. timing: graphs per arm, passes in a rotated order
    let mut arms: Vec<ArmGraph> = Vec::new();
    let raw_w = sh.raw_bytes();
    let mk = |name: &str, w_bytes: f64, g: Result<GraphExec, String>| -> Result<ArmGraph, String> { Ok(ArmGraph { name: name.to_string(), g: g.map_err(|e| format!("{name}: {e}"))?, w_bytes }) };
    arms.push(mk("L", raw_w, cap(s, reps, |i| ctx.lt.gemm_bf16_raw(s, a, raw_i(i), c_l.as_ptr(), m, n, k).map_err(|e| format!("cuda {e}"))))?);
    arms.push(mk("L*", raw_w, cap(s, reps, |i| coded_tc::lt_run(s, a, raw_i(i), c_x.as_ptr(), m, n, k, ws, wsb, l_star).map_err(|e| format!("{e}"))))?);
    arms.push(mk("TCraw*", raw_w, cap(s, reps, |i| coded_tc::gemm_raw(s, a, raw_i(i), c_raw.as_ptr(), m, n, k, vr).map(|_| ()).map_err(|e| format!("cuda {e}"))))?);
    if vc != vr {
        arms.push(mk("TCraw@vc", raw_w, cap(s, reps, |i| coded_tc::gemm_raw(s, a, raw_i(i), c_raw2.as_ptr(), m, n, k, vc).map(|_| ()).map_err(|e| format!("cuda {e}"))))?);
    }
    arms.push(mk("TCcoded", sh.stored, cap(s, reps, |i| coded_tc::gemm_coded(s, a, &sh.view(i), c_cod.as_ptr(), m, vc).map(|_| ()).map_err(|e| format!("cuda {e}"))))?);
    if let Some(scr) = &sh.scratch {
        arms.push(mk(
            "DS",
            sh.stored,
            cap(s, reps, |i| {
                coded_tc::unpack(s, &sh.view(i), scr.as_ptr()).map_err(|e| format!("unpack: cuda {e}"))?;
                coded_tc::lt_run(s, a, scr.as_ptr(), c_ds.as_ptr(), m, n, k, ws, wsb, idx_l).map_err(|e| format!("{e}"))
            }),
        )?);
    }
    let aa_at = arms.len().div_ceil(2);
    arms.insert(aa_at, mk("A/A", raw_w, cap(s, reps, |i| ctx.lt.gemm_bf16_raw(s, a, raw_i(i), c_aa.as_ptr(), m, n, k).map_err(|e| format!("cuda {e}"))))?);
    for arm in &arms {
        let _ = replay_us(s, &arm.g, reps); // warm
    }
    let na = arms.len();
    let idx_of = |name: &str| arms.iter().position(|a| a.name == name);
    // advisor.md: the A/A arm (L's own kernel, a second output buffer) must read 1 +- 0.5%, else the cell is measured again
    // (at most 3 more times, a different rotation each time); a cell that never gets there is kept and flagged
    let (i_l, i_aa) = (idx_of("L").unwrap(), idx_of("A/A").unwrap());
    let mut times: Vec<Vec<f64>> = Vec::new();
    let mut aa_history: Vec<f64> = Vec::new();
    for attempt in 0..=AA_RETRIES {
        times = vec![Vec::new(); na];
        for p in 0..ctx.passes {
            let mut order: Vec<usize> = (0..na).map(|j| (j + p + attempt) % na).collect();
            if p % 2 == 1 {
                order.reverse();
            }
            for &i in &order {
                times[i].push(replay_us(s, &arms[i].g, reps));
            }
        }
        let r: Vec<f64> = (0..ctx.passes).map(|p| times[i_aa][p] / times[i_l][p]).collect();
        let aa = median(&r);
        aa_history.push(aa);
        if (aa - 1.0).abs() <= AA_TOL {
            break;
        }
    }
    let aa_ok = (aa_history.last().copied().unwrap_or(f64::NAN) - 1.0).abs() <= AA_TOL;
    let flops = 2.0 * m as f64 * n as f64 * k as f64;
    let mut arm_json = serde_json::Map::new();
    for (i, arm) in arms.iter().enumerate() {
        let (lo, hi) = minmax(&times[i]);
        let med = median(&times[i]);
        arm_json.insert(arm.name.clone(), json!({"median_us": med, "min_us": lo, "max_us": hi, "tflops": flops / (med * 1e-6) / 1e12, "w_gbps": arm.w_bytes / (med * 1e-6) / 1e9}));
    }
    let ratio = |num: &str, den: &str| -> Option<(f64, f64, f64)> {
        let (a_, b_) = (idx_of(num)?, idx_of(den)?);
        let r: Vec<f64> = (0..ctx.passes).map(|p| times[a_][p] / times[b_][p]).collect();
        let (lo, hi) = minmax(&r);
        Some((median(&r), lo, hi))
    };
    // per-pass differences in us per launch (the projected prefill delta sums DS - L over the matrices)
    let diff = |num: &str, den: &str| -> Option<Value> {
        let (a_, b_) = (idx_of(num)?, idx_of(den)?);
        let r: Vec<f64> = (0..ctx.passes).map(|p| times[a_][p] - times[b_][p]).collect();
        let (lo, hi) = minmax(&r);
        Some(json!({"median_us": median(&r), "min_us": lo, "max_us": hi}))
    };
    let mut diff_json = serde_json::Map::new();
    for (label, num, den) in [("DS-L", "DS", "L"), ("TCcoded-L", "TCcoded", "L")] {
        if let Some(v) = diff(num, den) {
            diff_json.insert(label.to_string(), v);
        }
    }
    let mut ratio_json = serde_json::Map::new();
    let tc_same = if idx_of("TCraw@vc").is_some() { "TCraw@vc" } else { "TCraw*" };
    for (label, num, den) in [
        ("TCcoded/L*", "TCcoded", "L*"),
        ("TCcoded/L", "TCcoded", "L"),
        ("TCcoded/TCraw", "TCcoded", tc_same),
        ("TCraw*/L*", "TCraw*", "L*"),
        ("DS/L*", "DS", "L*"),
        ("DS/L", "DS", "L"),
        ("L/L*", "L", "L*"),
        ("A/A", "A/A", "L"),
    ] {
        if let Some((md, lo, hi)) = ratio(num, den) {
            ratio_json.insert(label.to_string(), json!({"median": md, "min": lo, "max": hi}));
        }
    }
    let rmed = |l: &str| ratio_json.get(l).and_then(|v| v["median"].as_f64()).unwrap_or(f64::NAN);
    let amed = |l: &str| arm_json.get(l).and_then(|v| v["median_us"].as_f64()).unwrap_or(f64::NAN);
    println!(
        "  {} T={} M={m:<5} L {:8.1} us (idx {idx_l}{}) L* {:8.1} | TCraw*(v{vr}) {:8.1} TCcoded(v{vc}) {:8.1} DS {:8.1} | coded/L* {:.3} coded/L {:.3} coded/raw {:.3} raw*/L* {:.3} DS/L* {:.3} DS/L {:.3} L/L* {:.3} A/A {:.4} | exact L {:.1}% TC {:.1}% maxulp {}/{} | TC=L {} | {}",
        sh.name.split(' ').next().unwrap_or(""),
        sh.tch,
        amed("L"),
        if l_hit { " hit" } else { " miss" },
        amed("L*"),
        amed("TCraw*"),
        amed("TCcoded"),
        amed("DS"),
        rmed("TCcoded/L*"),
        rmed("TCcoded/L"),
        rmed("TCcoded/TCraw"),
        rmed("TCraw*/L*"),
        rmed("DS/L*"),
        rmed("DS/L"),
        rmed("L/L*"),
        rmed("A/A"),
        100.0 * num_l.exact,
        100.0 * num_t.exact,
        num_l.max_ulp,
        num_t.max_ulp,
        if tc_vs_l == 0 { "bits".to_string() } else { format!("{tc_vs_l}diff") },
        if fail { "BIT FAIL" } else { "bit ok" }
    );
    for nline in &notes {
        println!("    {nline}");
    }
    let cand_json: Vec<Value> = (0..returned).map(|i| json!({"idx": i, "us": cand_us[i], "describe": coded_tc::lt_describe(m, n, k, wsb, i), "matches_L_bits": matches.contains(&i)})).collect();
    Ok(json!({
        "shape": sh.name, "n": n, "k": k, "ks": sh.ks, "tch": sh.tch, "m": m, "reps": reps, "ncopy": nc,
        "L": {"idx": idx_l, "cache_hit": l_hit, "describe": l_desc, "candidates": returned, "matching_candidates": matches, "pinned_ok": pinned_ok},
        "L_star_idx": l_star, "candidates": cand_json,
        "variants": var_rows, "variant_raw": vr, "variant_coded": vc, "ds": ds_on,
        "arms": Value::Object(arm_json), "ratios": Value::Object(ratio_json), "diffs": Value::Object(diff_json),
        "numerics": {"L": {"exact": num_l.exact, "max_ulp": num_l.max_ulp, "mean_rel": num_l.mean_rel}, "TCraw": {"exact": num_t.exact, "max_ulp": num_t.max_ulp, "mean_rel": num_t.mean_rel}, "rows": nr, "cols": sh.cols.len()},
        "bit": {"tc_raw_vs_L": tc_vs_l, "coded_vs_raw": bit_coded_raw, "raw_across_variants": bit_raw_var, "ds_vs_L": bit_ds, "pinned_ok": pinned_ok},
        "packer": {"base": sh.base, "escapes": sh.escapes, "raw_blocks": sh.raw_blocks, "stored_over_raw": sh.stored / sh.raw_bytes()},
        "aa_history": aa_history, "aa_ok": aa_ok, "target_ms": ctx.target_ms,
        "fail": fail, "notes": notes,
    }))
}

fn bench(args: &[String]) -> i32 {
    // the engine path appends a pick for every key it has not seen: never let it write the live cache
    let cache_path = match std::env::var("TENYAK_LT_CACHE") {
        Ok(p) if p != "off" && !p.is_empty() => PathBuf::from(p),
        _ => {
            eprintln!("codedtc --bench: set TENYAK_LT_CACHE to a COPY of ~/.cache/tenyak/ltplans2-*.txt (the engine path appends misses to it; 'off' is not allowed)");
            return 2;
        }
    };
    if std::env::var("TENYAK_LT_TUNE").map(|v| v.starts_with('0')).unwrap_or(false) {
        eprintln!("codedtc --bench: TENYAK_LT_TUNE=0 changes L's pick; unset it");
        return 2;
    }
    let ms: Vec<usize> = arg(args, "--m").unwrap_or_else(|| "32,64,128,256,1024,2048,4096,8192,16384".into()).split(',').map(|v| v.parse().expect("--m")).collect();
    if ms.iter().any(|&m| m <= 16) {
        eprintln!("codedtc --bench: M must be > 16 (the skinny kernel serves M <= 16)");
        return 2;
    }
    let tchs: Vec<usize> = arg(args, "--tch").unwrap_or_else(|| "4".into()).split(',').map(|v| v.parse().expect("--tch")).collect();
    let passes: usize = arg(args, "--passes").map(|v| v.parse().expect("--passes")).unwrap_or(11);
    let model = PathBuf::from(arg(args, "--model").unwrap_or_else(|| "models/qwen4-35b-a3b".into()));
    let shapes_arg = arg(args, "--shapes").unwrap_or_else(|| "A,B,C,H".into());
    let nvar = coded_tc::variants();
    let vlist: Vec<usize> = match arg(args, "--variants").as_deref() {
        None | Some("all") => (0..nvar).collect(),
        Some(l) => l.split(',').map(|v| v.parse().expect("--variants")).collect(),
    };
    let s = Stream::new_nonblocking().expect("stream");
    let lt = Lt::new(64).expect("cuBLASLt handle");
    let ws = DeviceBuf::new(64 << 20).expect("workspace");
    let target_ms: f64 = arg(args, "--target-ms").map(|v| v.parse().expect("--target-ms")).unwrap_or(20.0);
    let ctx = Ctx { s, lt, ws, cache: LtCache { path: cache_path.clone() }, passes, target_ms, vlist };

    // the metric rejects a double rounding (ltcheck's negative control)
    let neg = metric_control();
    println!("metric negative control (emulated bf16 split-K): {:.1}% exact -> {}", 100.0 * neg, if neg < 0.9 { "rejected" } else { "NOT DETECTED" });
    if neg >= 0.9 {
        return 1;
    }

    // what to bench: (display name, tensors, H-like cap)
    let mut todo: Vec<(String, Vec<String>)> = Vec::new();
    if let Some(t) = arg(args, "--tensor") {
        let names: Vec<String> = t.split(',').map(|x| x.to_string()).collect();
        todo.push((format!("T:{}", names[0]), names));
    } else {
        for class in shapes_arg.split(',') {
            let v = class_tensors(class);
            if v.is_empty() {
                eprintln!("codedtc --bench: unknown shape class '{class}' (A,B,C,H,D,K4, or --tensor NAME[,NAME...])");
                return 2;
            }
            todo.extend(v);
        }
    }
    let di = tenyak_cuda::device_info().expect("device info");
    let info0 = coded_tc::variant_info(0).unwrap_or([0; 7]);
    let sha = git(&["rev-parse", "HEAD"]);
    let dirty = !git(&["status", "--porcelain", "--untracked-files=no"]).is_empty();
    let envs: BTreeMap<String, String> = ["TENYAK_LT_CACHE", "TENYAK_LT_TUNE", "TENYAK_SKINNY_MAX_M", "TENYAK_SKINNY_BIG_N", "TENYAK_SKINNY_BIG_W"].iter().filter_map(|k| std::env::var(k).ok().map(|v| (k.to_string(), v))).collect();
    let driver = std::fs::read_to_string("/proc/driver/nvidia/version").ok().and_then(|t| t.lines().next().map(|l| l.to_string())).unwrap_or_default();
    println!("device {} sm_{}{} {} SMs, opt-in smem {} B | git {} dirty={} | cache {}", di.name, di.cc_major, di.cc_minor, di.sm_count, info0[6], &sha[..sha.len().min(10)], dirty, cache_path.display());
    println!("env {envs:?} | passes {passes} | variants {:?}", ctx.vlist);
    let var_info: Vec<Value> = (0..nvar).filter_map(|v| coded_tc::variant_info(v).map(|i| json!({"v": v, "bm": i[0], "bn": i[1], "bk": i[2], "threads": i[3], "stages": i[4], "smem": i[5]}))).collect();
    let mut cells: Vec<Value> = Vec::new();
    let mut status = 0;
    for (name, tensors) in &todo {
        let (w, n, k) = match load_tensors(&model, tensors) {
            Ok(x) => x,
            Err(e) => {
                eprintln!("{name}: {e}");
                return 2;
            }
        };
        let is_h = n > 100_000;
        let ms_here: Vec<usize> = if is_h { ms.iter().cloned().filter(|&m| m <= 256).collect() } else { ms.clone() };
        if ms_here.is_empty() {
            continue;
        }
        let max_m = *ms_here.iter().max().unwrap();
        let mut wopt = Some(w);
        for (ti, &tch) in tchs.iter().enumerate() {
            let w = if ti + 1 == tchs.len() { wopt.take().unwrap() } else { wopt.as_ref().unwrap().clone() };
            let t0 = Instant::now();
            let sh = match build_shape(&ctx.s, name, w, n, k, tch, max_m, if is_h { 8192 } else { usize::MAX }) {
                Ok(x) => x,
                Err(e) => {
                    eprintln!("{name} T={tch}: {e}");
                    status = status.max(1);
                    continue;
                }
            };
            println!(
                "{name}: n={n} k={k} KS={} T={tch} base={} escapes={} ({:.4}%) raw_blocks={} stored/raw={:.4} ncopy={} ({:.1} s to prepare)",
                sh.ks,
                sh.base,
                sh.escapes,
                100.0 * sh.escapes as f64 / (n * k) as f64,
                sh.raw_blocks,
                sh.stored / sh.raw_bytes(),
                sh.ncopy(),
                t0.elapsed().as_secs_f64()
            );
            for &m in &ms_here {
                match cell(&ctx, &sh, m) {
                    Ok(v) => {
                        if v["fail"].as_bool().unwrap_or(false) {
                            status = status.max(1);
                        }
                        cells.push(v);
                    }
                    Err(e) => {
                        eprintln!("  {name} T={tch} M={m}: {e}");
                        status = status.max(1);
                        cells.push(json!({"shape": sh.name, "n": n, "k": k, "tch": tch, "m": m, "error": e, "fail": true}));
                    }
                }
            }
        }
    }
    if let Some(path) = arg(args, "--json") {
        let doc = json!({
            "tool": "codedtc", "issue": 74, "git_sha": sha, "git_dirty": dirty, "device": di.name, "sm_count": di.sm_count,
            "smem_optin": info0[6], "driver": driver, "lt_cache": cache_path.display().to_string(),
            "env": envs, "cmdline": args.join(" "), "passes": passes, "target_ms": target_ms, "variants": var_info, "cells": cells,
        });
        if let Some(dir) = Path::new(&path).parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap()).expect("write json");
        println!("wrote {path}");
    }
    println!("codedtc bench: {}", if status == 0 { "bitwise checks PASS" } else { "FAIL" });
    status
}

// ------------------------------------------------------------------------------------------ report

/// Gate chunk times (s) for the projected prefill delta: `bench/baseline.json` `fp8_prefill_8k_tps` at 8192 and
/// `prefill_64k_tps` over 4 chunks of 16384 (the advisor's numbers).
const T_CHUNK_8192: f64 = 1.484;
const T_CHUNK_16384: f64 = 3.092;
/// Matrices per chunk: A 41 (30 GDN qkv + 10 QSA q + 1 PLE key), B 30, C 40 (trunk, no MTP).
const CLASS_COUNT: [(&str, f64); 3] = [("A", 41.0), ("B", 30.0), ("C", 40.0)];

fn report(files: &str) -> i32 {
    let docs: Vec<Value> = files.split(',').map(|f| serde_json::from_slice(&std::fs::read(f).unwrap_or_else(|e| panic!("{f}: {e}"))).unwrap_or_else(|e| panic!("{f}: {e}"))).collect();
    let mut keys: Vec<(String, u64, u64)> = Vec::new();
    for d in &docs {
        for c in d["cells"].as_array().unwrap() {
            let key = (c["shape"].as_str().unwrap_or("?").to_string(), c["tch"].as_u64().unwrap_or(0), c["m"].as_u64().unwrap_or(0));
            if !keys.contains(&key) {
                keys.push(key);
            }
        }
    }
    let find = |d: &Value, shape: &str, t: u64, m: u64| -> Option<Value> { d["cells"].as_array().unwrap().iter().find(|c| c["shape"].as_str() == Some(shape) && c["tch"].as_u64() == Some(t) && c["m"].as_u64() == Some(m) && c.get("error").is_none()).cloned() };
    println!("{:<30} {:>2} {:>6} | {:>9} {:>9} {:>9} {:>9} | {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}", "shape", "T", "M", "L us", "TCcod us", "TCraw us", "DS us", "cod/L", "cod/L*", "cod/raw", "raw/L*", "DS/L", "A/A");
    for (shape, t, m) in &keys {
        for (ri, d) in docs.iter().enumerate() {
            let Some(c) = find(d, shape, *t, *m) else {
                println!("{shape:<30} {t:>2} {m:>6} | run {} missing or ERROR", ri + 1);
                continue;
            };
            let a = |n: &str| c["arms"][n]["median_us"].as_f64().unwrap_or(f64::NAN);
            let r = |n: &str| c["ratios"][n]["median"].as_f64().unwrap_or(f64::NAN);
            println!(
                "{:<30} {:>2} {:>6} | {:>9.1} {:>9.1} {:>9.1} {:>9.1} | {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>7.4}  run{} idx{} v{}/v{} TC=L:{}",
                shape, t, m, a("L"), a("TCcoded"), a("TCraw*"), a("DS"), r("TCcoded/L"), r("TCcoded/L*"), r("TCcoded/TCraw"), r("TCraw*/L*"), r("DS/L"), r("A/A"), ri + 1,
                c["L"]["idx"], c["variant_raw"], c["variant_coded"], c["bit"]["tc_raw_vs_L"]
            );
        }
    }

    // ---- the decision rule of tmp/plan75/74/advisor.md, T = 4 cells; the worse of the processes counts
    let class_of = |shape: &str| shape.split(' ').next().unwrap_or("").to_string();
    let worst = |class: &str, m: u64, f: &dyn Fn(&Value) -> f64| -> Option<f64> {
        let mut w: Option<f64> = None;
        for d in &docs {
            let shapes: Vec<String> = d["cells"].as_array().unwrap().iter().filter_map(|c| c["shape"].as_str().map(String::from)).filter(|s| class_of(s) == class).collect();
            let sh = shapes.first()?;
            let c = find(d, sh, 4, m)?;
            let v = f(&c);
            w = Some(w.map_or(v, |x: f64| x.max(v)));
        }
        w
    };
    let cod_l = |c: &Value| c["ratios"]["TCcoded/L"]["median"].as_f64().unwrap_or(f64::NAN);
    let min_l = |c: &Value| {
        let (l, t, d) = (c["arms"]["L"]["median_us"].as_f64().unwrap_or(f64::NAN), c["arms"]["TCcoded"]["median_us"].as_f64().unwrap_or(f64::NAN), c["arms"]["DS"]["median_us"].as_f64().unwrap_or(f64::NAN));
        t.min(d) / l
    };
    let ds_delta = |c: &Value| c["diffs"]["DS-L"]["median_us"].as_f64().unwrap_or(f64::NAN);
    println!("\n== decision rule (advisor.md): ratios vs L, worse of {} process(es)", docs.len());
    let mut bad_aa = 0;
    let mut bad_bits = 0;
    let mut bad_num = 0;
    for d in &docs {
        for c in d["cells"].as_array().unwrap() {
            if c.get("error").is_some() || c["fail"].as_bool().unwrap_or(true) {
                bad_bits += 1;
                continue;
            }
            let aa = c["ratios"]["A/A"]["median"].as_f64().unwrap_or(f64::NAN);
            if !((aa - 1.0).abs() <= 0.005) {
                bad_aa += 1;
                println!("  A/A out of +-0.5% after {} attempt(s): {} M={} A/A={:.4}", c["aa_history"].as_array().map_or(1, |h| h.len()), c["shape"], c["m"], aa);
            }
            let (el, et) = (c["numerics"]["L"]["exact"].as_f64().unwrap_or(0.0), c["numerics"]["TCraw"]["exact"].as_f64().unwrap_or(0.0));
            let (ul, ut) = (c["numerics"]["L"]["max_ulp"].as_i64().unwrap_or(0), c["numerics"]["TCraw"]["max_ulp"].as_i64().unwrap_or(0));
            if et < 0.99 || (el - et).abs() > 0.01 || ut > ul.max(1) {
                bad_num += 1;
                println!("  numerics: {} M={} exact L {:.2}% TC {:.2}% max ulp L {ul} TC {ut}", c["shape"], c["m"], 100.0 * el, 100.0 * et);
            }
        }
    }
    println!("  validity: {} cell(s) with a bit diff or error, {} with A/A outside +-0.5%, {} failing the numerics bar", bad_bits, bad_aa, bad_num);
    // a bit diff or error is a defect (nothing can be concluded); A/A and numerics are what a GO needs on top of the ratios
    let go_valid = bad_aa == 0 && bad_num == 0;
    let show = |label: &str, v: Option<f64>, bar: f64| -> bool {
        match v {
            Some(x) => {
                println!("    {label:<28} {x:.3} {}", if x <= bar { "ok" } else { "over" });
                x <= bar
            }
            None => {
                println!("    {label:<28} (not measured)");
                false
            }
        }
    };
    println!("  GO-TC (TC-coded/L <= 1.02):");
    let mut go_tc = true;
    for class in ["A", "B", "C"] {
        for m in [32u64, 128, 1024, 4096, 8192, 16384] {
            go_tc &= show(&format!("{class} M={m}"), worst(class, m, &cod_l), 1.02);
        }
    }
    for m in [32u64, 128, 256] {
        go_tc &= show(&format!("H M={m}"), worst("H", m, &cod_l), 1.02);
    }
    println!("  GO-hybrid:");
    println!("   small M (TC-coded/L <= 1.02):");
    let mut small = true;
    for class in ["A", "B", "C", "H"] {
        for m in [32u64, 128, 256] {
            small &= show(&format!("{class} M={m}"), worst(class, m, &cod_l), 1.02);
        }
    }
    println!("   projected prefill delta (41 dA + 30 dB + 40 dC) / T <= 1.5%:");
    let mut gate = true;
    let mut marginal = false;
    for (m, tt) in [(8192u64, T_CHUNK_8192), (16384, T_CHUNK_16384)] {
        let mut sum = 0.0;
        let mut ok = true;
        for (class, count) in CLASS_COUNT {
            match worst(class, m, &ds_delta) {
                Some(dl) => sum += count * dl * 1e-6,
                None => ok = false,
            }
        }
        if ok {
            let pct = 100.0 * sum / tt;
            println!("    M={m:<6} delta {:.1} ms / {tt} s = {pct:.2}% {}", sum * 1e3, if pct <= 1.5 { "ok" } else if pct <= 2.0 { "over (marginal)" } else { "over" });
            gate &= pct <= 1.5;
            marginal |= pct > 1.5 && pct <= 2.0;
        } else {
            println!("    M={m:<6} (not measured)");
            gate = false;
        }
    }
    println!("   between, min(TC-coded, DS)/L <= 1.10:");
    let mut between = true;
    for class in ["A", "B", "C"] {
        for m in [1024u64, 2048, 4096] {
            between &= show(&format!("{class} M={m}"), worst(class, m, &min_l), 1.10);
        }
    }
    println!("  crossover M_x (smallest M where DS <= TC-coded in every process):");
    let mut switch: Vec<Option<u64>> = Vec::new();
    for class in ["A", "B", "C"] {
        let mut mx: Option<u64> = None;
        for m in [1024u64, 2048, 4096, 8192, 16384] {
            let wins = docs.iter().all(|d| {
                let shapes: Vec<String> = d["cells"].as_array().unwrap().iter().filter_map(|c| c["shape"].as_str().map(String::from)).filter(|s| class_of(s) == class).collect();
                shapes.first().and_then(|sh| find(d, sh, 4, m)).map(|c| c["arms"]["DS"]["median_us"].as_f64().unwrap_or(f64::MAX) <= c["arms"]["TCcoded"]["median_us"].as_f64().unwrap_or(0.0)).unwrap_or(false)
            });
            if wins {
                mx = Some(m);
                break;
            }
        }
        println!("    {class}: {}", mx.map_or("none".to_string(), |m| m.to_string()));
        switch.push(mx);
    }
    if switch.iter().all(|m| m.is_some()) {
        let top = switch.iter().flatten().max().copied().unwrap_or(0);
        println!("  #131 switch point (max over classes, capped at 8192): M = {}", top.min(8192));
    } else {
        println!("  #131 switch point: none (a class where DS never overtakes TC-coded)");
    }
    let go_rule = if go_tc {
        Some("GO-TC")
    } else if small && gate && between {
        Some("GO-hybrid")
    } else {
        None
    };
    let verdict = match go_rule {
        _ if bad_bits > 0 => "INVALID (a bit diff or an error: the numbers cannot be used)".to_string(),
        Some(g) if !go_valid => format!("INVALID for {g}: A/A or numerics outside the bar, rerun"),
        Some(g) => g.to_string(),
        None => format!(
            "NO-GO{}{}",
            if marginal { " (marginal gate-chunk delta)" } else { "" },
            if go_valid { "" } else { " (the A/A and numerics flags above only bar a GO; check that no flagged cell is the one that misses a bar)" }
        ),
    };
    println!("  => {verdict}");
    0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let code = if flag(&args, "--selftest") {
        selftest(flag(&args, "--small"), flag(&args, "--zero-trailer"))
    } else if flag(&args, "--bench") {
        bench(&args)
    } else if let Some(f) = arg(&args, "--report") {
        report(&f)
    } else {
        eprintln!("usage: codedtc --selftest [--small] [--zero-trailer] | --bench --model DIR [--shapes A,B,C,H] [--m ...] [--tch 4] [--passes N] [--variants all] [--json FILE] | --report a.json[,b.json]");
        2
    };
    std::process::exit(code);
}
