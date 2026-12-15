//! Kernel-level check of the QSA indexer's top-k selects, bit for bit.
//!
//! The legacy `k_qsa_select` (one block per row), the multi-block select
//! (decode) and the tile-max select (prefill) must all produce the same
//! `out_idx` as a host transcription of the legacy kernel's rule
//! (`tenyak_cuda::qsa_ref`), tie choice included: the selected set is every key
//! above the k-th largest plus the first `need` ties of the kernel's
//! (warp, lane, iteration) traversal, not the lowest indices.
//!
//! Data: ReLU'd uniform, a 7-value alphabet (heavy ties), all zeros (every row
//! ties at v = 0), a crafted row whose two ties at the boundary are group 1 and
//! group 32 (the kernel takes 32), mostly-zero rows, ReLU'd bf16-rounded
//! gaussians (a realistic tie source), NaN / inf / -0.0 / negative values (the
//! key is the bits without the sign), and a plateau of tied tiles above a
//! sprinkle of small values (the tile-max select's tie and fallback branches).
//! Rows have `cg` from 0 up (0, 1, 7, 8, 9, 31, 32, 33, 511, 512, 513, ...),
//! budgets 32 / 1200 / 2048 / 16384, ratios 2 / 4 / 8, and poisoned scores past
//! `cg` (1e30), which must never be read.
//!
//! Negative controls (each must be caught):
//!   1. a lowest-index host reference differs from the legacy kernel on a
//!      tie-heavy row (the check can see a tie-rule change);
//!   2. one selected group flipped in a GPU output is reported;
//!   3. the multi-block select with its tie choice reversed fails;
//!   4. the decode scorer with its head sum reversed differs from the legacy scorer;
//!   5. a score written past a row's visible groups is reported.
//!
//! Scorer section: the decode scorer `k_qsa_score_dec` (what a T < 32 launch runs) against the
//! legacy `k_qsa_score`, bit for bit, through `ty_qsa_score_rows` (the production grid and chunking
//! of each, selected by an argument, no environment).  Inputs are synthetic: Gaussian queries and a
//! Gaussian pool, with D = 32 and 128, T = 1 .. 31 rows of different slots, positions and rotary rows
//! in one launch, visible group counts around every unrolling and tile edge (0, 1, 7, 31, 32, 33, 63 ..
//! 65, 255 .. 257, 2047 .. 2049) and up to 262,144, a short live context in a big pool, a row past
//! `max_groups` (clamped), `rotary_dim < D`, a null rotary row pointer, and pools whose last group is
//! the last byte of the allocation (so memcheck's guard catches a read past it).  Keys are Gaussian,
//! random +-0, mostly zero, or full of NaN / inf / denormals.  The score buffers start as a sentinel:
//! the visible groups must be identical in both modes and every other float must still be the
//! sentinel (a store past `cg` would show).  Mode 1 must also refuse (not fall back) on a shape with
//! no decode instance.
//!
//! `--bench-score` (not in the gate) times the indexer's scorer on synthetic pools at decode shapes
//! (T = 1 at 128k / 512k / 1M context, T = 4 at 512k, and a short live context in a 1M pool): one
//! graph of launches that walk sets of slots in turn, so no call finds the keys of the last one in
//! the L2 (as between two layers of a decode step).  It prints us per call, GB/s of keys read, and
//! whether the mode's scores are bit-identical to the legacy scorer's.
//! `--bench-cg N`, `--bench-t T`, `--bench-mode M` and `--bench-iters N` narrow it to one shape (what
//! `ncu` wants: it then profiles only that launch).
//!
//! ```text
//! ./target/release/qsaselcheck [--quick]
//! ./target/release/qsaselcheck --bench-score [--bench-cg N] [--bench-t T] [--bench-mode M] [--bench-iters N]
//! ```
use std::time::Instant;

use tenyak_cuda::kernels::{self, QsaScoreMode, QsaSelectMode};
use tenyak_cuda::qsa_ref::{qsa_row_stats, qsa_select_ref, TieRule};
use tenyak_cuda::testutil::Rng;
use tenyak_cuda::{bf16_to_f32, f32_to_bf16, DeviceBuf, Stream};

const KINDS: usize = 8;
const KIND_NAMES: [&str; KINDS] =
    ["relu-uniform", "alphabet-7", "all-zero", "crafted-lo+32", "mostly-zero", "bf16-gauss", "special-floats", "tie-plateau"];

fn fill(kind: usize, row: &mut [f32], cg: usize, k_sel: usize, rng: &mut Rng) {
    let u01 = |r: &mut Rng| (r.next_u64() >> 40) as f32 / (1u32 << 24) as f32;
    for g in 0..cg {
        row[g] = match kind {
            0 => {
                let x = rng.unit();
                x.max(0.0)
            }
            1 => (rng.next_u64() % 7) as f32 * 0.25,
            2 | 3 => 0.0,
            4 => {
                if rng.next_u64() % 1000 < 2 {
                    u01(rng) + 0.5
                } else {
                    0.0
                }
            }
            5 => {
                let x = (rng.unit() + rng.unit() + rng.unit() + rng.unit()) * 0.5;
                bf16_to_f32(f32_to_bf16(x.max(0.0)))
            }
            6 => match rng.next_u64() % 12 {
                0 => f32::from_bits(0x7fc0_0000 | (rng.next_u64() as u32 & 0x003f_ffff)),
                1 => f32::INFINITY,
                2 => f32::NEG_INFINITY,
                3 => -0.0,
                4 | 5 => -u01(rng),
                6 => 0.5,
                _ => u01(rng),
            },
            _ => 0.0,
        };
    }
    if kind == 3 {
        // k_sel - 1 clear winners from g = 64 on, then exactly two ties at the boundary: g = 1 and
        // g = 32 (both in warp 0: lane 1 holds g = 1, lane 0 holds g = 32, so the kernel takes 32)
        let nw = k_sel.saturating_sub(1);
        if nw > 0 && cg >= 64 + nw {
            let stride = ((cg - 64) / nw).max(1);
            for j in 0..nw {
                let g = 64 + j * stride;
                if g < cg {
                    row[g] = 2.0 + j as f32 * 1e-3;
                }
            }
        }
        if cg > 1 {
            row[1] = 1.0;
        }
        if cg > 32 {
            row[32] = 1.0;
        }
    }
    if kind == 7 && cg >= 64 {
        // winners above a plateau of equal keys (more ties than any tie buffer holds) over a
        // sprinkle of small values that makes enough tiles non-zero for the tile-max threshold
        let nwin = (k_sel * 3 / 5).max(1);
        for _ in 0..nwin {
            let g = (rng.next_u64() % cg as u64) as usize;
            row[g] = 3.0 + u01(rng) * 0.1;
        }
        let plat = (k_sel * 5 / 2).max(1200).min(cg / 2);
        let start = ((rng.next_u64() % (cg - plat + 1) as u64) as usize) & !7;
        for g in start..(start + plat).min(cg) {
            if row[g] < 3.0 {
                row[g] = 1.0;
            }
        }
        for _ in 0..(k_sel * 3 / 2).max(8) {
            let g = (rng.next_u64() % cg as u64) as usize;
            if row[g] == 0.0 {
                row[g] = 0.25;
            }
        }
    }
    for x in &mut row[cg..] {
        *x = 1e30; // poison: must never be read
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Pos {
    Full,
    Mixed,
}

struct Case {
    t: usize,
    mg: usize,
    budget: usize,
    ratio: usize,
    pos: Pos,
    kinds: u32, // bit mask of the data kinds to run
}

fn pick_cg(i: usize, mg: usize, mode: Pos, rng: &mut Rng) -> usize {
    match mode {
        Pos::Full => mg,
        Pos::Mixed => {
            let list = [0usize, 1, 7, 8, 9, 31, 32, 33, 511, 512, 513, 600, 1000, mg / 3, mg.saturating_sub(1), mg, mg / 2 + 3];
            if i < list.len() * 2 && i.is_multiple_of(2) {
                list[(i / 2) % list.len()].min(mg)
            } else {
                (rng.next_u64() % (mg as u64 + 1)) as usize
            }
        }
    }
}

struct Stats {
    cases: usize,
    binding: u64,
    n_eq_gt_need: u64,
    v_zero: u64,
    big_ties: u64,
    tm_pruned: u64,
    tm_overflow: u64,
    tm_tie_scan: u64,
    ctl_lowest_differs: u64,
    ctl_reversed_differs: u64,
    failures: usize,
}

fn par_rows<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let nt = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(4).min(16);
    let per = n.div_ceil(nt).max(1);
    let mut out: Vec<Option<T>> = (0..n).map(|_| None).collect();
    std::thread::scope(|s| {
        for (ci, ch) in out.chunks_mut(per).enumerate() {
            let f = &f;
            s.spawn(move || {
                for (j, slot) in ch.iter_mut().enumerate() {
                    *slot = Some(f(ci * per + j));
                }
            });
        }
    });
    out.into_iter().map(|x| x.unwrap()).collect()
}

fn run_case(c: &Case, stream: &Stream, rng: &mut Rng, st: &mut Stats, ctl: &mut Ctl) -> Result<(), String> {
    let width = c.budget + c.ratio - 1;
    let gb = c.budget / c.ratio;
    let mut host = vec![0f32; c.t * c.mg];
    let mut cgs = vec![0usize; c.t];
    let mut pos = vec![0i32; c.t];
    for t in 0..c.t {
        cgs[t] = pick_cg(t, c.mg, c.pos, rng);
        let r = (rng.next_u64() % c.ratio as u64) as usize;
        let r = if cgs[t] == 0 { r.max(1) } else { r };
        pos[t] = (cgs[t] * c.ratio + r - 1) as i32;
    }
    let sc = DeviceBuf::new(host.len() * 4).map_err(|e| format!("{e:?}"))?;
    let dpos = DeviceBuf::new(c.t * 4).map_err(|e| format!("{e:?}"))?;
    let dout = DeviceBuf::new(c.t * width * 4).map_err(|e| format!("{e:?}"))?;
    let wsb = kernels::qsa_select_rows_workspace_bytes(c.t, c.mg, c.budget, c.ratio);
    let ws = DeviceBuf::new(wsb.max(256)).map_err(|e| format!("{e:?}"))?;
    dpos.copy_from_host(&pos).map_err(|e| format!("{e:?}"))?;
    for kind in 0..KINDS {
        if c.kinds >> kind & 1 == 0 {
            continue;
        }
        for t in 0..c.t {
            let k_sel = gb.min(cgs[t]);
            fill(kind, &mut host[t * c.mg..(t + 1) * c.mg], cgs[t], k_sel, rng);
        }
        sc.copy_from_host(&host).map_err(|e| format!("{e:?}"))?;
        let want: Vec<Vec<i32>> =
            par_rows(c.t, |t| qsa_select_ref(&host[t * c.mg..(t + 1) * c.mg], pos[t], c.ratio, c.budget, c.mg, TieRule::Canonical));
        let stats: Vec<_> = par_rows(c.t, |t| qsa_row_stats(&host[t * c.mg..(t + 1) * c.mg], pos[t], c.ratio, c.budget, c.mg));
        // the tile-max select's branches, from the same host statistics (8-group maxima, U, survivors)
        for t in 0..c.t {
            let s = &stats[t];
            if s.k_sel == 0 || s.cg.div_ceil(8) <= s.k_sel {
                continue;
            }
            let row = &host[t * c.mg..t * c.mg + s.cg];
            let tm: Vec<u32> = row.chunks(8).map(|ch| ch.iter().map(|&f| tenyak_cuda::qsa_ref::key(f)).max().unwrap()).collect();
            let mut sorted = tm.clone();
            sorted.sort_unstable_by(|a, b| b.cmp(a));
            let u = sorted[s.k_sel - 1];
            let nsurv = tm.iter().filter(|&&m| m >= u).count();
            if nsurv > 2048 {
                st.tm_overflow += 1;
            } else {
                st.tm_pruned += 1;
                st.tm_tie_scan += (s.n_eq > gb.max(512) && s.n_eq != s.need) as u64;
            }
        }
        for s in &stats {
            st.binding += (s.cg > gb) as u64;
            st.n_eq_gt_need += (s.k_sel > 0 && s.n_eq > s.need) as u64;
            st.v_zero += (s.k_sel > 0 && s.v == 0) as u64;
            st.big_ties += (s.k_sel > 0 && s.n_eq > gb.max(512)) as u64;
        }
        let modes = [
            ("legacy", QsaSelectMode::Legacy),
            ("multi-block", QsaSelectMode::MultiBlock),
            ("tile-max", QsaSelectMode::TileMax),
        ];
        let mut legacy_out: Vec<i32> = vec![];
        for (name, mode) in modes {
            dout.copy_from_host(&vec![0x5a5a_5a5ai32; c.t * width]).map_err(|e| format!("{e:?}"))?;
            kernels::qsa_select_rows(
                stream, sc.as_ptr() as *const f32, dpos.as_ptr() as *const i32, dout.as_ptr() as *mut i32,
                ws.as_ptr(), ws.bytes(), c.t, c.mg, c.budget, c.ratio, mode,
            )
            .map_err(|e| format!("{name}: launch failed: {e:?}"))?;
            stream.sync().map_err(|e| format!("{name}: {e:?}"))?;
            let mut got = vec![0i32; c.t * width];
            dout.copy_to_host(&mut got).map_err(|e| format!("{e:?}"))?;
            for t in 0..c.t {
                if got[t * width..(t + 1) * width] != want[t][..] {
                    let e = (0..width).find(|&e| got[t * width + e] != want[t][e]).unwrap();
                    return Err(format!(
                        "{name} != reference: T={} max_groups={} budget={} ratio={} kind={} row {t} (cg {}) entry {e}: want {} got {}",
                        c.t, c.mg, c.budget, c.ratio, KIND_NAMES[kind], cgs[t], want[t][e], got[t * width + e]
                    ));
                }
            }
            if mode == QsaSelectMode::Legacy {
                legacy_out = got;
            }
        }
        // negative controls, accumulated over the tie-heavy data
        if kind == 1 || kind == 2 || kind == 3 || kind == 5 || kind == 7 {
            for t in 0..c.t {
                let low = qsa_select_ref(&host[t * c.mg..(t + 1) * c.mg], pos[t], c.ratio, c.budget, c.mg, TieRule::LowestIndex);
                if low[..] != legacy_out[t * width..(t + 1) * width] {
                    st.ctl_lowest_differs += 1;
                    if !ctl.flip_checked && cgs[t] > 0 {
                        // control 2: flip one selected group in the GPU output; the comparison must see it
                        let mut bad = legacy_out[t * width..(t + 1) * width].to_vec();
                        bad[0] ^= 4;
                        ctl.flip_caught = bad[..] != want[t][..];
                        ctl.flip_checked = true;
                    }
                }
            }
            if c.t <= 32 || kind == 1 {
                dout.copy_from_host(&vec![0x5a5a_5a5ai32; c.t * width]).map_err(|e| format!("{e:?}"))?;
                kernels::qsa_select_rows(
                    stream, sc.as_ptr() as *const f32, dpos.as_ptr() as *const i32, dout.as_ptr() as *mut i32,
                    ws.as_ptr(), ws.bytes(), c.t, c.mg, c.budget, c.ratio, QsaSelectMode::MultiBlockReversedTies,
                )
                .map_err(|e| format!("reversed: {e:?}"))?;
                stream.sync().map_err(|e| format!("reversed: {e:?}"))?;
                let mut got = vec![0i32; c.t * width];
                dout.copy_to_host(&mut got).map_err(|e| format!("{e:?}"))?;
                for t in 0..c.t {
                    if got[t * width..(t + 1) * width] != want[t][..] {
                        st.ctl_reversed_differs += 1;
                    }
                }
            }
        }
        st.cases += 1;
    }
    Ok(())
}

#[derive(Default)]
struct Ctl {
    flip_checked: bool,
    flip_caught: bool,
}

// ---- the indexer's scorer: synthetic pools ---------------------------------------------------

/// Deterministic, parallel bf16 Gaussians (Box-Muller), `scale` standard deviations.
fn gauss_bf16(n: usize, seed: u64, scale: f32) -> Vec<u16> {
    let mut v = vec![0u16; n];
    let nt = std::thread::available_parallelism().map(|x| x.get()).unwrap_or(4).min(16);
    let per = n.div_ceil(nt * 4).max(1 << 16);
    std::thread::scope(|s| {
        for (ci, ch) in v.chunks_mut(per).enumerate() {
            s.spawn(move || {
                let mut rng = Rng(seed ^ (ci as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let u = |r: &mut Rng| ((r.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
                for x in ch {
                    let (a, b) = (u(&mut rng), u(&mut rng));
                    let z = (-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos();
                    *x = f32_to_bf16(z as f32 * scale);
                }
            });
        }
    });
    v
}

/// cos / sin of `p * theta^(-2j / rd)` for `p < n_pos`, rotated-half layout `[n_pos][rd]`.
fn rope_tables(n_pos: usize, rd: usize) -> (Vec<f32>, Vec<f32>) {
    let half = rd / 2;
    let mut cos = vec![0f32; n_pos * rd];
    let mut sin = vec![0f32; n_pos * rd];
    for p in 0..n_pos {
        for i in 0..rd {
            let inv = 10_000_000f64.powf(-2.0 * (i % half) as f64 / rd as f64);
            let a = p as f64 * inv;
            cos[p * rd + i] = a.cos() as f32;
            sin[p * rd + i] = a.sin() as f32;
        }
    }
    (cos, sin)
}

/// Rows of one scorer launch: slot, position (so `cg = (pos + 1) / ratio`) and rotary row.
struct ScoreRows {
    slot: Vec<i32>,
    pos: Vec<i32>,
    rpos: Vec<i32>,
}

/// One synthetic launch: `t` rows over a pool `[slots][max_groups][d]`.
struct ScoreInputs {
    rpos_null: bool,
    qk: DeviceBuf,
    qnorm: DeviceBuf,
    keys: DeviceBuf,
    cos: DeviceBuf,
    sin: DeviceBuf,
    slot: DeviceBuf,
    pos: DeviceBuf,
    rpos: DeviceBuf,
}

const SCORE_HQ: usize = 4;
const SCORE_RATIO: usize = 4;
const SCORE_ROPE_ROWS: usize = 8192;
const SCORE_EPS: f32 = 1e-6;

fn derr<E: std::fmt::Debug>(e: E) -> String {
    format!("{e:?}")
}

impl ScoreInputs {
    fn new(rows: &ScoreRows, slots: usize, max_groups: usize, d: usize, rd: usize, keys: &[u16], seed: u64, poison_q: bool, rpos_null: bool) -> Result<Self, String> {
        let t = rows.slot.len();
        assert_eq!(keys.len(), slots * max_groups * d);
        let qk = DeviceBuf::new(t * (SCORE_HQ + 1) * d * 2).map_err(derr)?;
        let mut qkh = gauss_bf16(t * (SCORE_HQ + 1) * d, seed ^ 0x51, 1.0);
        if poison_q {
            // an infinite query element: the normalised query holds NaNs, so every dot is NaN
            qkh[d + 5] = f32_to_bf16(f32::INFINITY);
        }
        qk.copy_from_host(&qkh).map_err(derr)?;
        let qnorm = DeviceBuf::new(d * 2).map_err(derr)?;
        qnorm.copy_from_host(&gauss_bf16(d, seed ^ 0x52, 0.1)).map_err(derr)?;
        let kb = DeviceBuf::new(keys.len() * 2).map_err(derr)?;
        kb.copy_from_host(keys).map_err(derr)?;
        let (c, s) = rope_tables(SCORE_ROPE_ROWS, rd);
        let cos = DeviceBuf::new(c.len() * 4).map_err(derr)?;
        cos.copy_from_host(&c).map_err(derr)?;
        let sin = DeviceBuf::new(s.len() * 4).map_err(derr)?;
        sin.copy_from_host(&s).map_err(derr)?;
        let up = |v: &[i32]| -> Result<DeviceBuf, String> {
            let b = DeviceBuf::new(t * 4).map_err(derr)?;
            b.copy_from_host(v).map_err(derr)?;
            Ok(b)
        };
        Ok(Self { rpos_null, qk, qnorm, keys: kb, cos, sin, slot: up(&rows.slot)?, pos: up(&rows.pos)?, rpos: up(&rows.rpos)? })
    }

    #[allow(clippy::too_many_arguments)]
    fn launch(&self, s: &Stream, scores: *mut f32, t: usize, d: usize, rd: usize, max_groups: usize, mode: QsaScoreMode) -> Result<(), String> {
        self.launch_hq(s, scores, t, SCORE_HQ, d, rd, max_groups, mode)
    }

    /// Launch over rows `row0 .. row0 + t` of the row arrays (a set of the pool's slots).
    #[allow(clippy::too_many_arguments)]
    fn launch_set(&self, s: &Stream, scores: *mut f32, row0: usize, t: usize, d: usize, rd: usize, max_groups: usize, mode: QsaScoreMode) -> Result<(), String> {
        let at = |b: &DeviceBuf| unsafe { (b.as_ptr() as *const i32).add(row0) };
        kernels::qsa_score_rows(
            s, unsafe { (self.qk.as_ptr() as *const u16).add(row0 * (SCORE_HQ + 1) * d) } as *const std::ffi::c_void, self.qnorm.as_ptr(),
            self.keys.as_ptr(), self.cos.as_ptr() as *const f32, self.sin.as_ptr() as *const f32, at(&self.slot), at(&self.pos),
            at(&self.rpos), scores, t, SCORE_HQ, d, rd, SCORE_RATIO, max_groups, SCORE_EPS, mode,
        )
        .map_err(derr)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_hq(&self, s: &Stream, scores: *mut f32, t: usize, hq: usize, d: usize, rd: usize, max_groups: usize, mode: QsaScoreMode) -> Result<(), String> {
        let rpos = if self.rpos_null { std::ptr::null() } else { self.rpos.as_ptr() as *const i32 };
        kernels::qsa_score_rows(
            s, self.qk.as_ptr(), self.qnorm.as_ptr(), self.keys.as_ptr(), self.cos.as_ptr() as *const f32,
            self.sin.as_ptr() as *const f32, self.slot.as_ptr() as *const i32, self.pos.as_ptr() as *const i32,
            rpos, scores, t, hq, d, rd, SCORE_RATIO, max_groups, SCORE_EPS, mode,
        )
        .map_err(derr)
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// `--bench-score`: us per scorer call on cold keys.  The pool holds `n` sets of `T` slots (at least
/// 192 MB of keys in all, far over the L2), and a CUDA graph of `REPS` launches walks the sets in
/// turn, so no launch finds the keys of the last call in the L2, as between two layers of a real
/// decode step.  The graph is replayed `passes` times (host-timed around launch + sync, 30 us over
/// `REPS` calls); the median is reported with the spread.  Run with `TENYAK_DEBUG=nopdl` for the kernel
/// alone, without the early launch of the next call.
fn bench_score(args: &[String]) -> Result<(), String> {
    let arg = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).and_then(|v| v.parse::<i64>().ok());
    let only_cg = arg("--bench-cg");
    let only_t = arg("--bench-t");
    let only_mode = arg("--bench-mode");
    let iters = arg("--bench-iters").unwrap_or(200).max(1) as usize;
    const REPS: usize = 20;
    let passes = iters.div_ceil(REPS).max(3);
    let stream = Stream::new().map_err(derr)?;
    let d = 128usize;
    let rd = 64usize;
    // (label, T, groups scanned per row, pool max_groups)
    let mut shapes: Vec<(String, usize, usize, usize)> = vec![];
    if let Some(cg) = only_cg {
        let t = only_t.unwrap_or(1) as usize;
        shapes.push((format!("T={t} cg={cg}"), t, cg as usize, cg as usize + 64));
    } else {
        for cg in [32768usize, 131072, 262144] {
            shapes.push((format!("T=1 cg={cg}"), 1, cg, cg + 64));
        }
        shapes.push(("T=4 cg=131072 (4 slots)".into(), 4, 131072, 131072 + 64));
        shapes.push(("T=1 cg=2048 live in 262144 pool".into(), 1, 2048, 262144));
    }
    let modes: Vec<(i32, QsaScoreMode)> = [(0, QsaScoreMode::Legacy), (1, QsaScoreMode::Decode)].into_iter().filter(|(m, _)| only_mode.is_none_or(|o| o == *m as i64)).collect();
    println!("qsaselcheck --bench-score: us per scorer call, keys cold (rotating pools), {REPS} calls per graph, {passes} replays (median [min .. max])");
    for (label, t, cg, mg) in &shapes {
        let (t, cg, mg) = (*t, *cg, *mg);
        // sets of T slots each, rotated per launch
        let nsets = ((192usize << 20) / (t * mg * d * 2)).clamp(2, REPS);
        let slots = nsets * t;
        let keys = gauss_bf16(slots * mg * d, 0x4b45, 1.0);
        // one position per row, so that (pos + 1) / SCORE_RATIO is exactly the row's groups: the
        // kernel scans `cgs[r]` groups per row, and that is what is checked and what GB/s is from
        let pos: Vec<i32> = (0..slots).map(|i| (((cg - i % t).max(1)) * SCORE_RATIO - 1) as i32).collect();
        let cgs: Vec<usize> = pos.iter().map(|&p| ((p as usize + 1) / SCORE_RATIO).min(mg)).collect();
        let scanned: usize = (0..t).map(|r| cgs[r]).sum();
        let rows = ScoreRows {
            slot: (0..slots).map(|i| i as i32).collect(),
            pos: pos.clone(),
            rpos: (0..slots).map(|i| ((cg + i) % SCORE_ROPE_ROWS) as i32).collect(),
        };
        let inp = ScoreInputs::new(&rows, slots, mg, d, rd, &keys, 7, false, false)?;
        drop(keys);
        let scores = DeviceBuf::new(t * mg * 4).map_err(derr)?;
        let sentinel = vec![SENTINEL; t * mg];
        // the legacy scorer's scores over the first set: what every mode must reproduce bit for bit
        scores.copy_from_host(&sentinel).map_err(derr)?;
        inp.launch_set(&stream, scores.as_ptr() as *mut f32, 0, t, d, rd, mg, QsaScoreMode::Legacy)?;
        stream.sync().map_err(derr)?;
        let mut reference = vec![0u32; t * mg];
        scores.copy_to_host(&mut reference).map_err(derr)?;
        for &(mid, mode) in &modes {
            // one launch per set (the arrays are laid out set by set), the scores always into the same buffer
            let one = |k: usize| inp.launch_set(&stream, scores.as_ptr() as *mut f32, k * t, t, d, rd, mg, mode);
            scores.copy_from_host(&sentinel).map_err(derr)?;
            one(0)?;
            stream.sync().map_err(derr)?;
            let mut got = vec![0u32; t * mg];
            scores.copy_to_host(&mut got).map_err(derr)?;
            // every row's visible groups bit for bit, and nothing written past them
            let mut n_bad = 0usize;
            let mut n_past = 0usize;
            for r in 0..t {
                n_bad += (0..cgs[r]).filter(|&g| got[r * mg + g] != reference[r * mg + g]).count();
                n_past += (cgs[r]..mg).filter(|&g| got[r * mg + g] != SENTINEL).count();
            }
            let same = if n_bad == 0 && n_past == 0 {
                "bit-identical to the legacy scorer".to_string()
            } else {
                format!("{n_bad} SCORES DIFFER from the legacy scorer, {n_past} floats past the visible groups written")
            };
            stream.begin_capture().map_err(derr)?;
            for k in 0..REPS {
                one(k % nsets)?;
            }
            let g = stream.end_capture().map_err(derr)?;
            for _ in 0..2 {
                g.launch(&stream).map_err(derr)?; // warm
            }
            stream.sync().map_err(derr)?;
            let mut v = vec![];
            for _ in 0..passes {
                let t0 = Instant::now();
                g.launch(&stream).map_err(derr)?;
                stream.sync().map_err(derr)?;
                v.push(t0.elapsed().as_secs_f64() * 1e6 / REPS as f64);
            }
            let (mn, mx) = (v.iter().cloned().fold(f64::MAX, f64::min), v.iter().cloned().fold(0f64, f64::max));
            let us = median(&mut v);
            let gbs = (scanned * d * 2) as f64 / (us * 1e-6) / 1e9;
            println!("  {label:34} mode {mid:2}: {us:8.2} us/call [{mn:7.2} .. {mx:7.2}]  {gbs:6.1} GB/s of keys  {same}");
        }
    }
    Ok(())
}

// ---- the indexer's scorer: decode scorer against the legacy one ------------------------------

const SENTINEL: u32 = 0x7fc0_dead;

#[derive(Clone, Copy, PartialEq, Debug)]
enum KeyKind {
    Gauss,
    Zeros,
    Sparse,
    Special,
}

const KEY_KINDS: [KeyKind; 4] = [KeyKind::Gauss, KeyKind::Zeros, KeyKind::Sparse, KeyKind::Special];

/// One launch of both scorers over `cgs.len()` rows (row t wants `cgs[t % len]` visible groups; a
/// value above `max_groups` is clamped by the kernels).
struct ScoreCase {
    d: usize,
    rd: usize,
    slots: usize,
    max_groups: usize,
    cgs: Vec<usize>,
    rows: usize,
    kind: KeyKind,
    rpos_null: bool,
}

#[derive(Default)]
struct ScoreStats {
    launches: usize,
    rows: usize,
    scores: u64,
    nonzero: u64,
    sentinel: u64,
    ctl_reversed_differs: u64,
    ctl_sentinel_caught: bool,
    fallback_refused: u32,
}

fn make_keys(kind: KeyKind, n: usize, seed: u64) -> Vec<u16> {
    let mut v = gauss_bf16(n, seed, 1.0);
    let mut rng = Rng(seed ^ 0xabcd_ef01);
    match kind {
        KeyKind::Gauss => {}
        KeyKind::Zeros => {
            for x in &mut v {
                *x = if rng.next_u64() & 1 == 0 { 0x0000 } else { 0x8000 };
            }
        }
        KeyKind::Sparse => {
            for x in &mut v {
                if !rng.next_u64().is_multiple_of(20) {
                    *x = 0;
                } else {
                    *x = f32_to_bf16(bf16_to_f32(*x) * 100.0);
                }
            }
        }
        KeyKind::Special => {
            for x in &mut v {
                match rng.next_u64() % 40 {
                    0 => *x = 0x7fc0 | (rng.next_u64() as u16 & 0x003f), // NaN
                    1 => *x = 0x7f80,                                   // +inf
                    2 => *x = 0xff80,                                   // -inf
                    3 => *x = 0x7f7f,                                   // max finite
                    4 => *x = 0xff7f,
                    5 => *x = (rng.next_u64() as u16) & 0x007f,         // denormal
                    6 => *x = 0x8000 | ((rng.next_u64() as u16) & 0x007f),
                    7 => *x = 0x8000,                                   // -0
                    _ => {}
                }
            }
        }
    }
    v
}

/// Visible groups of a row and the first position of a row that sees `cg_want` groups.  The kernels
/// compute `cg = (pos + 1) / ratio`, so the positions `cg_want * ratio - 1 .. cg_want * ratio + ratio - 2`
/// (four values at ratio 4) all see exactly `cg_want` groups.
fn row_pos(cg_want: usize, rng: &mut Rng) -> i32 {
    if cg_want == 0 {
        (rng.next_u64() % (SCORE_RATIO as u64 - 1)) as i32 // pos + 1 < ratio
    } else {
        (cg_want * SCORE_RATIO - 1 + (rng.next_u64() % SCORE_RATIO as u64) as usize) as i32
    }
}

/// Compare the visible groups of every row bit for bit, and require every other float of both
/// buffers to still be the sentinel.  `Err` names the first difference.
fn compare_scores(a: &[u32], b: &[u32], cgs: &[usize], mg: usize) -> Result<(), String> {
    for (t, &cg) in cgs.iter().enumerate() {
        let cg = cg.min(mg);
        for g in 0..mg {
            let (x, y) = (a[t * mg + g], b[t * mg + g]);
            if g < cg {
                if x != y {
                    return Err(format!("row {t} group {g} of {cg}: legacy {x:#010x} ({}) decode {y:#010x} ({})", f32::from_bits(x), f32::from_bits(y)));
                }
            } else if x != SENTINEL || y != SENTINEL {
                return Err(format!("row {t} group {g} (past the visible {cg}): legacy {x:#010x} decode {y:#010x}, want the sentinel"));
            }
        }
    }
    Ok(())
}

fn run_scores(inp: &ScoreInputs, stream: &Stream, t: usize, d: usize, rd: usize, mg: usize, mode: QsaScoreMode) -> Result<Vec<u32>, String> {
    let sc = DeviceBuf::new(t * mg * 4).map_err(derr)?;
    sc.copy_from_host(&vec![SENTINEL; t * mg]).map_err(derr)?;
    inp.launch(stream, sc.as_ptr() as *mut f32, t, d, rd, mg, mode)?;
    stream.sync().map_err(derr)?;
    let mut out = vec![0u32; t * mg];
    sc.copy_to_host(&mut out).map_err(derr)?;
    Ok(out)
}

fn run_score_case(c: &ScoreCase, stream: &Stream, rng: &mut Rng, st: &mut ScoreStats, with_control: bool) -> Result<(), String> {
    let t = c.rows;
    let mg = c.max_groups;
    let rows = ScoreRows {
        slot: (0..t).map(|i| ((i * 3 + 1) % c.slots) as i32).collect(),
        pos: (0..t).map(|i| row_pos(c.cgs[i % c.cgs.len()], rng)).collect(),
        rpos: vec![],
    };
    let rows = ScoreRows {
        rpos: if c.rpos_null {
            rows.pos.clone()
        } else {
            // a rotary row that is not the position (M-RoPE), or the position where the table has it
            rows.pos.iter().enumerate().map(|(i, &p)| if i % 3 == 2 && (p as usize) < SCORE_ROPE_ROWS { p } else { ((p as usize * 7 + 3 * i) % SCORE_ROPE_ROWS) as i32 }).collect()
        },
        ..rows
    };
    if c.rpos_null {
        assert!(rows.pos.iter().all(|&p| (p as usize) < SCORE_ROPE_ROWS), "rpos == null needs positions inside the rotary table");
    }
    let cgs: Vec<usize> = rows.pos.iter().map(|&p| ((p as usize + 1) / SCORE_RATIO).min(mg)).collect();
    let keys = make_keys(c.kind, c.slots * mg * c.d, rng.next_u64());
    let inp = ScoreInputs::new(&rows, c.slots, mg, c.d, c.rd, &keys, rng.next_u64(), c.kind == KeyKind::Special, c.rpos_null)?;
    drop(keys);
    let tag = || format!("D={} rd={} T={t} S={} max_groups={mg} cgs={:?} kind={:?}", c.d, c.rd, c.slots, &cgs[..cgs.len().min(8)], c.kind);
    let a = run_scores(&inp, stream, t, c.d, c.rd, mg, QsaScoreMode::Legacy).map_err(|e| format!("legacy launch failed: {e}: {}", tag()))?;
    let b = run_scores(&inp, stream, t, c.d, c.rd, mg, QsaScoreMode::Decode).map_err(|e| format!("decode launch failed: {e}: {}", tag()))?;
    compare_scores(&a, &b, &cgs, mg).map_err(|e| format!("decode scorer != legacy: {e}: {}", tag()))?;
    st.launches += 1;
    st.rows += t;
    for (r, &cg) in cgs.iter().enumerate() {
        st.scores += cg as u64;
        st.nonzero += a[r * mg..r * mg + cg].iter().filter(|&&x| x != 0 && x != 0x8000_0000).count() as u64;
        st.sentinel += (mg - cg) as u64;
    }
    if with_control {
        // control 4: the descending head order is a different sum, so some score must move
        let r = run_scores(&inp, stream, t, c.d, c.rd, mg, QsaScoreMode::DecodeReversedHeads)?;
        st.ctl_reversed_differs += cgs.iter().enumerate().map(|(i, &cg)| (0..cg).filter(|&g| r[i * mg + g] != a[i * mg + g]).count() as u64).sum::<u64>();
        // control 5: one float written past a row's visible groups must be reported
        if let Some(i) = (0..t).find(|&i| cgs[i] < mg) {
            let mut bad = b.clone();
            bad[i * mg + cgs[i]] = 0;
            st.ctl_sentinel_caught = compare_scores(&a, &bad, &cgs, mg).is_err() && compare_scores(&a, &b, &cgs, mg).is_ok();
        }
    }
    Ok(())
}

/// Mode 1 must refuse a shape with no decode instance instead of running the legacy kernel.
fn check_no_silent_fallback(stream: &Stream, st: &mut ScoreStats) -> Result<(), String> {
    let (d, rd, mg) = (64usize, 16usize, 128usize);
    let cg = 100usize;
    let rows = ScoreRows { slot: vec![0], pos: vec![(cg * SCORE_RATIO + 1) as i32], rpos: vec![5] };
    let keys = make_keys(KeyKind::Gauss, mg * d, 11);
    let inp = ScoreInputs::new(&rows, 1, mg, d, rd, &keys, 12, false, false)?;
    let sc = DeviceBuf::new(mg * 4).map_err(derr)?;
    for (hq, label) in [(SCORE_HQ, "D = 64"), (2, "Hq = 2")] {
        let (dd, rr) = if hq == 2 { (128usize, 64usize) } else { (d, rd) };
        let inp2;
        let inp_ref = if hq == 2 {
            let k2 = make_keys(KeyKind::Gauss, mg * dd, 13);
            inp2 = ScoreInputs::new(&rows, 1, mg, dd, rr, &k2, 14, false, false)?;
            &inp2
        } else {
            &inp
        };
        inp_ref.launch_hq(stream, sc.as_ptr() as *mut f32, 1, hq, dd, rr, mg, QsaScoreMode::Legacy).map_err(|e| format!("legacy {label} must run: {e}"))?;
        stream.sync().map_err(derr)?;
        if inp_ref.launch_hq(stream, sc.as_ptr() as *mut f32, 1, hq, dd, rr, mg, QsaScoreMode::Decode).is_ok() {
            return Err(format!("decode scorer accepted a shape with no instance ({label}): it would fall back silently"));
        }
        st.fallback_refused += 1;
    }
    Ok(())
}

fn scorer_cases(quick: bool) -> Vec<ScoreCase> {
    let small: Vec<usize> = vec![0, 1, 7, 31, 32, 33, 63, 64, 65, 255, 256, 257, 2047, 2048, 2049];
    let mk = |d: usize, rows: usize, slots: usize, mg: usize, cgs: Vec<usize>, kind: KeyKind| ScoreCase {
        d,
        rd: if d == 128 { 64 } else { 8 },
        slots,
        max_groups: mg,
        cgs,
        rows,
        kind,
        rpos_null: false,
    };
    let mut v = vec![];
    // exact allocations: the last visible group is the last group of the pool, so an unrolled load
    // past it reads the memcheck guard
    for d in [128usize, 32] {
        for cg in [1usize, 7, 33, 65, 257] {
            v.push(mk(d, 1, 1, cg, vec![cg], KeyKind::Gauss));
        }
    }
    let ts: &[usize] = if quick { &[1, 4, 31] } else { &[1, 2, 4, 8, 16, 31] };
    let kinds: &[KeyKind] = if quick { &[KeyKind::Gauss, KeyKind::Special] } else { &KEY_KINDS };
    for d in [128usize, 32] {
        for &kind in kinds {
            for &t in ts {
                // every row a different group count; rotate the list so each count meets each position
                let mut cgs = small.clone();
                cgs.rotate_left(t % small.len());
                v.push(mk(d, t, t.min(4), 2049 + 7, cgs.clone(), kind));
                if t >= 4 {
                    // one row past the pool's capacity: the visible count is clamped to it
                    let mut clamped = cgs;
                    clamped[0] = 2049 + 9;
                    v.push(mk(d, t, t.min(4), 2049, clamped, kind));
                }
            }
        }
    }
    // rpos == null (the rotary row is pos), rotary_dim == D
    v.push(ScoreCase { rpos_null: true, ..mk(128, 4, 2, 2049, vec![255, 2047, 7, 64], KeyKind::Gauss) });
    v.push(ScoreCase { rd: 128, ..mk(128, 4, 2, 2049, vec![255, 2047, 7, 64], KeyKind::Gauss) });
    v.push(ScoreCase { rd: 32, ..mk(32, 3, 1, 2049, vec![33, 2048, 1], KeyKind::Gauss) });
    if !quick {
        for d in [128usize, 32] {
            v.push(mk(d, 1, 1, 32768 + 7, vec![32768], KeyKind::Gauss));
            v.push(mk(d, 4, 4, 131072 + 3, vec![131072 + 3, 2048, 33, 131072], KeyKind::Gauss));
            v.push(mk(d, 1, 1, 262144, vec![262144], KeyKind::Gauss));
            // a short live context in a big pool, next to a long one
            v.push(mk(d, 2, 2, 262144, vec![2048, 262144], KeyKind::Gauss));
            v.push(mk(d, 3, 3, 100000, vec![100001, 77, 100000], KeyKind::Gauss));
        }
        v.push(mk(128, 1, 1, 32768 + 7, vec![32768], KeyKind::Sparse));
        v.push(mk(128, 2, 2, 8200, vec![8191, 4097], KeyKind::Special));
    }
    v
}

fn scorer_section(quick: bool, stream: &Stream, rng: &mut Rng, st: &mut ScoreStats) -> Result<(), String> {
    let cases = scorer_cases(quick);
    for c in &cases {
        run_score_case(c, stream, rng, st, false)?;
    }
    // the negative controls run on a Gaussian launch whose rows have 512 groups: the head sum has
    // four terms, so reversing it moves some of the 1024 scores
    let ctl = ScoreCase { d: 128, rd: 64, slots: 2, max_groups: 700, cgs: vec![512, 512], rows: 2, kind: KeyKind::Gauss, rpos_null: false };
    run_score_case(&ctl, stream, rng, st, true)?;
    check_no_silent_fallback(stream, st)
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--bench-score") {
        if let Err(e) = bench_score(&args) {
            eprintln!("qsaselcheck: {e}");
            std::process::exit(1);
        }
        return;
    }
    let quick = args.iter().any(|a| a == "--quick");
    let t0 = Instant::now();
    let stream = Stream::new().expect("stream");
    let mut rng = Rng(0x51a5_e1ec_7000_0001);
    let mut cases: Vec<Case> = vec![];
    let mk = |t, mg, budget, ratio, pos| Case { t, mg, budget, ratio, pos, kinds: (1 << KINDS) - 1 };
    if quick {
        // racecheck instruments every shared-memory op (~3 s per heavy row), so each kernel path is
        // reached by as few rows as possible; the full matrix is the fast stage's
        cases.push(mk(1, 8193, 2048, 4, Pos::Full)); // multi-block nb = 3; tile-max prunes (1025 tiles > 512)
        // T = 34: multi-block (nb = 2) chunks of 32 + 2 rows; every cg of the list (0 .. 4609); tile-max
        // prunes (577 tiles > 512 on the rows past 4096 groups) and hits its tie / overflow branches
        cases.push(mk(34, 4609, 2048, 4, Pos::Mixed));
        // npow2 = 4096: > 48 KB dynamic smem.  Its 4096-element sorts are the costliest rows, so
        // only the uniform, alphabet-7 and tie-plateau data
        cases.push(Case { kinds: 0b1000_0011, ..mk(2, 2049, 16384, 4, Pos::Mixed) });
        cases.push(mk(4, 2049, 32, 2, Pos::Mixed));
        cases.push(mk(4, 2049, 1200, 8, Pos::Mixed));
    } else {
        for &t in &[1usize, 4, 8, 16] {
            for &mg in &[2049usize, 4161, 32769, 131073, 262145] {
                cases.push(mk(t, mg, 2048, 4, Pos::Full));
                cases.push(mk(t, mg, 2048, 4, Pos::Mixed));
            }
        }
        for &t in &[64usize, 200, 1024] {
            for &mg in &[4161usize, 32769] {
                cases.push(mk(t, mg, 2048, 4, Pos::Mixed));
            }
        }
        cases.push(mk(64, 262145, 2048, 4, Pos::Full));
        cases.push(mk(64, 4609, 2048, 4, Pos::Full)); // ntiles = 577 > 512: tile-max prunes
        for &b in &[32usize, 1200, 16384] {
            for &t in &[1usize, 16, 64, 200] {
                for &mg in &[4161usize, 8193] {
                    cases.push(mk(t, mg, b, 4, Pos::Mixed));
                }
            }
        }
        for &r in &[2usize, 8] {
            cases.push(mk(8, 8193, 2048, r, Pos::Mixed));
            cases.push(mk(70, 8193, 2048, r, Pos::Mixed));
        }
    }
    let mut st = Stats { cases: 0, binding: 0, n_eq_gt_need: 0, v_zero: 0, big_ties: 0, tm_pruned: 0, tm_overflow: 0, tm_tie_scan: 0, ctl_lowest_differs: 0, ctl_reversed_differs: 0, failures: 0 };
    let mut ctl = Ctl::default();
    let verbose = std::env::var_os("QSASELCHECK_TIMES").is_some();
    for c in &cases {
        let tc = Instant::now();
        if let Err(e) = run_case(c, &stream, &mut rng, &mut st, &mut ctl) {
            eprintln!("qsaselcheck: FAIL {e}");
            st.failures += 1;
            break;
        }
        if verbose {
            eprintln!(
                "qsaselcheck: case T={} max_groups={} budget={} ratio={} {}: {:.2} s",
                c.t, c.mg, c.budget, c.ratio, if c.pos == Pos::Full { "full" } else { "mixed" }, tc.elapsed().as_secs_f64()
            );
        }
    }
    let mut sst = ScoreStats::default();
    if let Err(e) = scorer_section(quick, &stream, &mut rng, &mut sst) {
        eprintln!("qsaselcheck: FAIL scorer: {e}");
        st.failures += 1;
    }
    println!(
        "qsaselcheck: {} cases (3 selects each), {} binding rows, {} rows with n_eq > need ({} with n_eq > tie buffer), {} rows with v == 0, {:.1} s",
        st.cases, st.binding, st.n_eq_gt_need, st.big_ties, st.v_zero, t0.elapsed().as_secs_f64()
    );
    println!(
        "qsaselcheck: tile-max branches: {} rows pruned to survivors ({} of them through the full-row tie scan), {} rows past the survivor cap (legacy body)",
        st.tm_pruned, st.tm_tie_scan, st.tm_overflow
    );
    let mut caught = 0;
    let mut ok = st.failures == 0;
    if sst.fallback_refused != 2 {
        eprintln!("qsaselcheck: the no-silent-fallback probe did not run");
        ok = false;
    }
    if st.ctl_lowest_differs > 0 {
        caught += 1;
    } else {
        eprintln!("qsaselcheck: control 1 NOT caught: a lowest-index reference never differed from the kernel");
        ok = false;
    }
    if ctl.flip_checked && ctl.flip_caught {
        caught += 1;
    } else {
        eprintln!("qsaselcheck: control 2 NOT caught: a flipped group was not reported");
        ok = false;
    }
    if st.ctl_reversed_differs > 0 {
        caught += 1;
    } else {
        eprintln!("qsaselcheck: control 3 NOT caught: the reversed tie choice never differed");
        ok = false;
    }
    if sst.ctl_reversed_differs > 0 {
        caught += 1;
    } else {
        eprintln!("qsaselcheck: control 4 NOT caught: the reversed head order never changed a score");
        ok = false;
    }
    if sst.ctl_sentinel_caught {
        caught += 1;
    } else {
        eprintln!("qsaselcheck: control 5 NOT caught: a score past the visible groups was not reported");
        ok = false;
    }
    println!(
        "qsaselcheck: scorer: {} launches, {} rows, {} scores bit-identical to the legacy scorer ({} nonzero), {} floats past the visible groups still the sentinel, shapes without an instance refused: {}",
        sst.launches, sst.rows, sst.scores, sst.nonzero, sst.sentinel, sst.fallback_refused
    );
    println!(
        "{caught} negative controls caught (lowest-index rows differing: {}, reversed-tie rows differing: {}, reversed-head scores differing: {})",
        st.ctl_lowest_differs, st.ctl_reversed_differs, sst.ctl_reversed_differs
    );
    println!("{}", if ok { "qsaselcheck: PASS" } else { "qsaselcheck: FAIL" });
    std::process::exit(if ok { 0 } else { 1 });
}
