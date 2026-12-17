//! cuBLASLt exactness at the model's small-m shapes: `C = A W^T` in bf16 with
//! fp32 accumulation should equal the fp64 product rounded once to bf16 for
//! nearly every element (only values within an fp32 summation error of a bf16
//! rounding boundary may differ).  A kernel that reduces split-K partials in
//! the output type rounds twice and shows up here as a low exact fraction.
//!
//! `--pins` also validates the checked-in pick table (#141) against this
//! host's cuBLASLt: every row's index must be in the heuristic's candidate list
//! and reduce in fp32 (or not split K), one M per shape is run with its pinned
//! candidate against the fp64 reference, and the engine's effective picks must
//! start with the table.  A planted index past the list must be rejected.
//!
//! `--tune` times every candidate of one shape against its pinned pick (CUDA
//! graphs over rotating weight copies, a second copy of the pinned arm as the
//! A/A, per-pass ratio medians) and says whether each reproduces the pinned
//! pick's bits: the same split-K count (a different one sums K in another
//! order) and the same output over at least [`BIT_OUTPUTS`] elements and
//! [`BIT_DRAWS`] operand draws.  It needs an exclusive lease.
//!
//! ```text
//! ./target/release/ltcheck [--m 1,2,4,8] [--pins]
//! tools/gpu --exclusive ./target/release/ltcheck --tune --shape N,K,WS --m LIST --out JSON [--passes 9]
//! ```

use std::collections::{BTreeMap, HashMap};
use std::os::raw::c_void;
use std::time::Instant;

use tenyak_cuda::{bf16_to_f32, f32_to_bf16, lt, memcpy_async, DeviceBuf, Lt, Stream, MEMCPY_HOST_TO_DEVICE};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
    }
}

const REDUCE_NONE: i32 = 0;
const REDUCE_FP32: i32 = 2;

fn arg<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).map(String::as_str)
}

/// The pool every probe's operands are cut from: element `i` of an operand is
/// `pool[i % len]`, so the host reference needs no copy of it.  An odd length
/// keeps the rows of a wide matrix from repeating each other.
struct Pool(Vec<u16>);
impl Pool {
    const LEN: usize = (1 << 24) + 1;
    fn new(rng: &mut Rng, scale: f32) -> Self {
        Self((0..Self::LEN).map(|_| f32_to_bf16(rng.unit() * scale)).collect())
    }
    fn get(&self, i: usize) -> f64 {
        bf16_to_f32(self.0[i % Self::LEN]) as f64
    }
    fn upload(&self, s: &Stream, elements: usize) -> DeviceBuf {
        let d = DeviceBuf::new(elements * 2).expect("operand");
        self.fill(s, &d, elements, 0);
        d
    }
    /// `d[i] = pool[(at + i) % len]`.
    fn fill(&self, s: &Stream, d: &DeviceBuf, elements: usize, at: usize) {
        let mut done = 0;
        while done < elements {
            let from = (at + done) % Self::LEN;
            let n = (elements - done).min(Self::LEN - from);
            let dst = (d.as_ptr() as *mut u8).wrapping_add(done * 2) as *mut c_void;
            memcpy_async(dst, self.0[from..].as_ptr().cast(), n * 2, MEMCPY_HOST_TO_DEVICE, s).expect("upload");
            done += n;
        }
        s.sync().expect("upload");
    }
}

/// `--tune`'s bit comparison covers at least this many output elements...
const BIT_OUTPUTS: usize = 1_000_000;
/// ...over at least this many operand draws.
const BIT_DRAWS: usize = 8;

/// `Lt` per workspace size, as the engine's `Lt::new(mib)`.
fn lt_for(lts: &mut HashMap<usize, Lt>, ws_mib: usize) -> &Lt {
    lts.entry(ws_mib).or_insert_with(|| Lt::new(ws_mib).expect("Lt"))
}

/// Why a pinned row is not usable on this host, or `None`.
fn pin_fault(lt: &Lt, r: [i32; 5]) -> Option<String> {
    let [m, n, k, ws, idx] = r;
    let Some(c) = lt.candidate(m as usize, n as usize, k as usize, idx) else {
        return Some(format!("m={m} n={n} k={k} ws={ws}: no candidate list"));
    };
    if idx >= c.returned {
        return Some(format!("m={m} n={n} k={k} ws={ws}: index {idx} of {} candidates", c.returned));
    }
    if c.reduction != REDUCE_NONE && c.reduction != REDUCE_FP32 {
        return Some(format!("m={m} n={n} k={k} ws={ws}: index {idx} has reduction scheme {}", c.reduction));
    }
    None
}

/// `--pins`: the checked-in table against this host.
fn check_pins() -> bool {
    let t0 = Instant::now();
    let Some(key) = lt::host_key() else {
        println!("ltcheck pins: no device -> FAIL");
        return false;
    };
    let Some(table) = lt::host_table() else {
        println!("ltcheck pins: no checked-in table for {key} (tools/ltpins.py writes one) -> FAIL");
        return false;
    };
    let rows = match lt::parse_table(table) {
        Ok(r) if !r.is_empty() => r,
        Ok(_) => {
            println!("ltcheck pins: the table for {key} has no rows -> FAIL");
            return false;
        }
        Err(e) => {
            println!("ltcheck pins: {e} -> FAIL");
            return false;
        }
    };
    let mut ok = true;
    let mut held = Vec::new();
    tenyak_cuda::lt_picks(0, &mut held);
    if held.len() < rows.len() || held[..rows.len()] != rows[..] {
        println!("ltcheck pins: the engine's picks do not start with the table ({} picks, {} rows; is TENYAK_LT_TUNE=0?)", held.len(), rows.len());
        ok = false;
    }

    // every row: the heuristic list, host only
    let mut lts: HashMap<usize, Lt> = HashMap::new();
    let mut faults = 0;
    for &r in &rows {
        if let Some(why) = pin_fault(lt_for(&mut lts, r[3] as usize), r) {
            faults += 1;
            if faults <= 5 {
                println!("ltcheck pins: {why}");
            }
        }
    }
    ok &= faults == 0;
    let mut planted = rows[0];
    planted[4] = lt_for(&mut lts, planted[3] as usize)
        .candidate(planted[0] as usize, planted[1] as usize, planted[2] as usize, 0)
        .map_or(0, |c| c.returned);
    let caught = pin_fault(lt_for(&mut lts, planted[3] as usize), planted).is_some();
    println!("ltcheck pins: negative control (index {} = candidates) -> {}", planted[4], if caught { "rejected" } else { "NOT DETECTED" });
    ok &= caught;
    println!("ltcheck pins: {} rows, {faults} outside the candidate list or reducing below fp32 ({:.1} s)", rows.len(), t0.elapsed().as_secs_f64());

    // one M per (n, k, ws): the largest pinned M <= 2048, else the smallest
    let mut shapes: BTreeMap<(i32, i32, i32), Vec<(i32, i32)>> = BTreeMap::new();
    for r in &rows {
        shapes.entry((r[1], r[2], r[3])).or_default().push((r[0], r[4]));
    }
    let s = Stream::new().expect("stream");
    let mut rng = Rng(11);
    let a_pool = Pool::new(&mut rng, 1.0);
    let w_pool = Pool::new(&mut rng, 0.05);
    let (mut worst, mut worst_at) = (1.0f64, String::new());
    const SAMPLES: usize = 512;
    for (&(n, k, ws), picks) in &shapes {
        let (m, idx) = picks
            .iter()
            .copied()
            .filter(|&(m, _)| m <= 2048)
            .max()
            .or_else(|| picks.iter().copied().min())
            .expect("a shape has a pick");
        let (m, n, k) = (m as usize, n as usize, k as usize);
        let engine = lt_for(&mut lts, ws as usize);
        if engine.candidate(m, n, k, idx).is_none_or(|c| idx >= c.returned) {
            continue; // already reported by the row check
        }
        let a = a_pool.upload(&s, m * k);
        let w = w_pool.upload(&s, n * k);
        let c = DeviceBuf::new(m * n * 2).expect("output");
        engine.run_candidate(&s, a.as_ptr(), w.as_ptr(), c.as_ptr(), m, n, k, idx).expect("pinned candidate");
        s.sync().expect("sync");
        let mut exact = 0;
        for _ in 0..SAMPLES {
            let r = (rng.next() % m as u64) as usize;
            let j = (rng.next() % n as u64) as usize;
            let d: f64 = (0..k).map(|q| a_pool.get(r * k + q) * w_pool.get(j * k + q)).sum();
            let mut got = 0u16;
            let src = (c.as_ptr() as *const u8).wrapping_add((r * n + j) * 2);
            // SAFETY: two bytes inside the output, into one u16.
            let rc = unsafe { tenyak_cuda::device_to_host((&mut got as *mut u16).cast(), src.cast(), 2) };
            assert_eq!(rc, 0, "read back");
            exact += usize::from(got == f32_to_bf16(d as f32));
        }
        let fr = exact as f64 / SAMPLES as f64;
        if fr < worst || worst_at.is_empty() {
            worst = fr;
            worst_at = format!("m={m} n={n} k={k} ws={ws} idx={idx}");
        }
    }
    let good = worst >= 0.99;
    ok &= good;
    println!(
        "ltcheck pins: {} shapes, {SAMPLES} sampled outputs each, worst exact fraction {:.1}% ({worst_at}), {:.1} s -> {}",
        shapes.len(),
        100.0 * worst,
        t0.elapsed().as_secs_f64(),
        if ok { "PASS" } else { "FAIL" }
    );
    ok
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) }
}

/// `--tune --shape n,k,ws --m LIST --out JSON`.
fn tune(args: &[String]) -> i32 {
    let usage = "usage: ltcheck --tune --shape N,K,WS --m LIST --out JSON [--passes N]";
    let nums = |t: &str| -> Option<Vec<usize>> { t.split(',').map(|v| v.parse().ok()).collect() };
    let (Some(shape), Some(ms), Some(out)) = (arg(args, "--shape").and_then(nums), arg(args, "--m").and_then(nums), arg(args, "--out")) else {
        eprintln!("{usage}");
        return 2;
    };
    let [n, k, ws] = shape[..] else {
        eprintln!("{usage}");
        return 2;
    };
    let passes: usize = arg(args, "--passes").and_then(|v| v.parse().ok()).unwrap_or(9);
    let Some(rows) = lt::host_table().and_then(|t| lt::parse_table(t).ok()) else {
        eprintln!("ltcheck: no checked-in table for this host");
        return 1;
    };
    let engine = Lt::new(ws).expect("Lt");
    let s = Stream::new_nonblocking().expect("stream");
    let mut rng = Rng(11);
    let a_pool = Pool::new(&mut rng, 1.0);
    let w_pool = Pool::new(&mut rng, 0.05);
    let ncopy = (256usize << 20).div_ceil(n * k * 2).clamp(2, 16);
    let ws_copies: Vec<DeviceBuf> = (0..ncopy).map(|_| w_pool.upload(&s, n * k)).collect();
    let mut json = Vec::new();
    for &m in &ms {
        let Some(pin) = rows.iter().find(|r| r[0] == m as i32 && r[1] == n as i32 && r[2] == k as i32 && r[3] == ws as i32).map(|r| r[4]) else {
            println!("m={m} n={n} k={k} ws={ws}: not pinned, skipped");
            continue;
        };
        let pinned = engine.candidate(m, n, k, pin).expect("candidate list");
        let count = pinned.returned;
        let a = a_pool.upload(&s, m * k);
        let c = DeviceBuf::new(m * n * 2).expect("output");
        let run = |idx: i32, copy: usize| {
            engine.run_candidate(&s, a.as_ptr(), ws_copies[copy % ncopy].as_ptr(), c.as_ptr(), m, n, k, idx).expect("candidate run")
        };
        let mut bits: Vec<bool> = (0..count)
            .map(|i| engine.candidate(m, n, k, i).expect("candidate list").split_k == pinned.split_k)
            .collect();
        let draws = BIT_OUTPUTS.div_ceil(m * n).max(BIT_DRAWS);
        let (a_bit, w_bit) = (DeviceBuf::new(m * k * 2).expect("operand"), DeviceBuf::new(n * k * 2).expect("operand"));
        let (mut base, mut got) = (vec![0u16; m * n], vec![0u16; m * n]);
        for draw in 0..draws {
            a_pool.fill(&s, &a_bit, m * k, draw * 1_000_003);
            w_pool.fill(&s, &w_bit, n * k, draw * 7_000_003);
            let read = |idx: i32, v: &mut [u16]| {
                engine.run_candidate(&s, a_bit.as_ptr(), w_bit.as_ptr(), c.as_ptr(), m, n, k, idx).expect("candidate run");
                s.sync().expect("sync");
                c.copy_to_host(v).expect("read");
            };
            read(pin, &mut base);
            for i in (0..count).filter(|&i| i != pin) {
                if bits[i as usize] {
                    read(i, &mut got);
                    bits[i as usize] = got == base;
                }
            }
        }
        // one run sets the repeat count: about 20 ms a graph
        s.sync().expect("sync");
        let t = Instant::now();
        for i in 0..4 {
            run(pin, i);
        }
        s.sync().expect("sync");
        let reps = ((0.020 / (t.elapsed().as_secs_f64() / 4.0)) as usize).clamp(ncopy, 400);
        // arms: the pinned pick, its A/A copy, then every candidate
        let arms: Vec<i32> = [pin, pin].into_iter().chain((0..count).filter(|&i| i != pin)).collect();
        let graphs: Vec<_> = arms
            .iter()
            .map(|&idx| {
                s.begin_capture().expect("capture");
                for r in 0..reps {
                    run(idx, r);
                }
                let g = s.end_capture().expect("graph");
                g.launch(&s).expect("warm");
                g
            })
            .collect();
        s.sync().expect("sync");
        let mut ratios = vec![Vec::new(); arms.len()];
        let mut times = vec![Vec::new(); arms.len()];
        for pass in 0..passes {
            let mut t = vec![0f64; arms.len()];
            for j in 0..arms.len() {
                // rotate and reverse, so no arm always follows the same one
                let i = if pass & 1 == 1 { arms.len() - 1 - (j + pass) % arms.len() } else { (j + pass) % arms.len() };
                let t0 = Instant::now();
                graphs[i].launch(&s).expect("launch");
                s.sync().expect("sync");
                t[i] = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
            }
            for i in 0..arms.len() {
                ratios[i].push(t[i] / t[0]);
                times[i].push(t[i]);
            }
        }
        let aa = median(&mut ratios[1]);
        let base_us = median(&mut times[0]);
        println!(
            "m={m} n={n} k={k} ws={ws}: pinned {pin}/{count} (tile {} stages {} split-K {} reduction {}) {base_us:.1} us, A/A {aa:.3}, reps {reps}, {ncopy} weight copies, {draws} bit draws",
            pinned.tile, pinned.stages, pinned.split_k, pinned.reduction
        );
        let mut cands = Vec::new();
        for (i, &idx) in arms.iter().enumerate().skip(2) {
            let ratio = median(&mut ratios[i]);
            let us = median(&mut times[i]);
            let info = engine.candidate(m, n, k, idx).expect("candidate list");
            println!(
                "    idx {idx}: {us:9.1} us, pinned/this {:.3}, {}  tile {} stages {} split-K {} reduction {}",
                1.0 / ratio,
                if bits[idx as usize] { "same bits" } else { "DIFFERENT bits" },
                info.tile,
                info.stages,
                info.split_k,
                info.reduction
            );
            cands.push(format!(
                "{{\"idx\":{idx},\"ratio\":{ratio:.5},\"us\":{us:.2},\"same_bits\":{},\"tile\":{},\"stages\":{},\"split_k\":{},\"reduction\":{}}}",
                bits[idx as usize], info.tile, info.stages, info.split_k, info.reduction
            ));
        }
        json.push(format!(
            "{{\"m\":{m},\"n\":{n},\"k\":{k},\"ws\":{ws},\"pinned\":{pin},\"pinned_tile\":{},\"pinned_stages\":{},\"pinned_split_k\":{},\"pinned_reduction\":{},\"pinned_us\":{base_us:.2},\"aa\":{aa:.5},\"bit_draws\":{draws},\"candidates\":[{}]}}",
            pinned.tile,
            pinned.stages,
            pinned.split_k,
            pinned.reduction,
            cands.join(",")
        ));
    }
    if let Err(e) = std::fs::write(out, format!("[{}]\n", json.join(",\n"))) {
        eprintln!("ltcheck: {out}: {e}");
        return 1;
    }
    0
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--tune") {
        std::process::exit(tune(&args));
    }
    let pins_ok = !args.iter().any(|a| a == "--pins") || check_pins();
    let ms: Vec<usize> = args
        .iter()
        .position(|a| a == "--m")
        .map(|i| args[i + 1].split(',').map(|v| v.parse().unwrap()).collect())
        .unwrap_or(vec![1, 2, 3, 4, 8, 16, 64]);
    // (n, k, what)
    let shapes = [
        (8192usize, 2048usize, "gdn qkv / qsa q"),
        (4096, 2048, "gdn z"),
        (32, 2048, "gdn a/b"),
        (2048, 4096, "gdn out / qsa o"),
        (512, 2048, "shared gate/up, qsa k/v"),
        (2048, 512, "shared down"),
        (256, 2048, "router"),
        (1, 2048, "shared expert gate"),
    ];
    let s = Stream::new().unwrap();
    let lt = Lt::new(64).unwrap();
    let mut rng = Rng(3);
    let mut worst = 1.0f64;
    for &(n, k, what) in &shapes {
        let w: Vec<u16> = (0..n * k).map(|_| f32_to_bf16(rng.unit() * 0.05)).collect();
        let dw = DeviceBuf::new(w.len() * 2).unwrap();
        dw.copy_from_host(&w).unwrap();
        let wf: Vec<f64> = w.iter().map(|v| bf16_to_f32(*v) as f64).collect();
        let mut line = format!("{n:>6} x {k:>5}  {what:<26}");
        for &m in &ms {
            let a: Vec<u16> = (0..m * k).map(|_| f32_to_bf16(rng.unit())).collect();
            let da = DeviceBuf::new(a.len() * 2).unwrap();
            da.copy_from_host(&a).unwrap();
            let dc = DeviceBuf::new(m * n * 2).unwrap();
            lt.gemm_bf16_raw(&s, da.as_ptr() as *const c_void, dw.as_ptr() as *const c_void, dc.as_ptr(), m, n, k).unwrap();
            s.sync().unwrap();
            let mut c = vec![0u16; m * n];
            dc.copy_to_host(&mut c).unwrap();
            let af: Vec<f64> = a.iter().map(|v| bf16_to_f32(*v) as f64).collect();
            let mut exact = 0usize;
            for r in 0..m {
                for j in 0..n {
                    let d: f64 = (0..k).map(|q| af[r * k + q] * wf[j * k + q]).sum();
                    if f32_to_bf16(d as f32) == c[r * n + j] {
                        exact += 1;
                    }
                }
            }
            let fr = exact as f64 / (m * n) as f64;
            worst = worst.min(fr);
            line += &format!("  m={m}: {:5.1}%", 100.0 * fr);
        }
        println!("{line}");
    }
    // negative control: the metric must reject a double rounding (two K
    // halves each rounded to bf16, then summed and rounded again -- what a
    // split-K kernel reducing in the output type does)
    let (n, k) = (512usize, 2048usize);
    let w: Vec<f64> = (0..n * k).map(|_| bf16_to_f32(f32_to_bf16(rng.unit() * 0.05)) as f64).collect();
    let a: Vec<f64> = (0..k).map(|_| bf16_to_f32(f32_to_bf16(rng.unit())) as f64).collect();
    let rb = |v: f64| bf16_to_f32(f32_to_bf16(v as f32)) as f64;
    let mut same = 0usize;
    for j in 0..n {
        let lo: f64 = (0..k / 2).map(|q| a[q] * w[j * k + q]).sum();
        let hi: f64 = (k / 2..k).map(|q| a[q] * w[j * k + q]).sum();
        if rb(rb(lo) + rb(hi)) == rb(lo + hi) {
            same += 1;
        }
    }
    let neg = same as f64 / n as f64;
    println!("negative control (emulated bf16 split-K reduction): {:.1}% exact -> {}", 100.0 * neg, if neg < 0.9 { "rejected" } else { "NOT DETECTED" });
    let ok = worst >= 0.99 && neg < 0.9 && pins_ok;
    println!("ltcheck: worst exact fraction {:.1}% -> {}", 100.0 * worst, if ok { "PASS" } else { "FAIL" });
    if !ok {
        std::process::exit(1);
    }
}
