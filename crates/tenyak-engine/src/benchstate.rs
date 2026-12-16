//! The engine state a benchmark pass runs in, and the barrier that makes a pass a steady one
//! (#89).  Shared by `multibench` and `ctxbench`.
//!
//! A throughput number is only comparable if the engine was in the same state every time.  A
//! pass that straddles the background weight warmer (experts promoted on demand, no CUDA graphs)
//! or the coded-weight packer switching from raw to coded weights times a mix.  So:
//!
//! * a pass is **steady** iff [`steady_barrier`] ran right before it (all weights resident, no
//!   warmer, the coded copy packed or off) and **cold** otherwise: pass 1 is deliberately cold
//!   (it is what boot, `coldboot` and `longruns` measure, unless `ctxbench --warm-first` is
//!   passed), every later pass is steady;
//! * the bins read a [`BenchState`] right before and right after each timed region, print it
//!   (`state ...` lines, [`BenchState::kv`]) and fail the run ([`fail`], exit 2) when a steady
//!   pass's regime changed while it was timed ([`check_steady`]).
//!
//! Plain fields, no serde: `--json` provenance (#93) serializes these types.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::coded::CodedPhase;
use crate::Engine;

/// A residency wait gives up when nothing is making progress for this long (a promoter that is
/// finishing right now gets a moment to publish)...
pub const STALL: Duration = Duration::from_secs(2);
/// ...or after this long in total.
pub const CAP: Duration = Duration::from_secs(300);

/// How the engine looked at one instant.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct BenchState {
    /// every weight the engine reads is on the device (`ModelStore::all_resident`)
    pub resident: bool,
    /// a background promoter thread is alive (`ModelStore::warming`)
    pub warming: bool,
    /// bytes the warmer has made resident, in GiB (not part of the regime)
    pub resident_gib: f64,
    pub coded: CodedPhase,
    /// matrices with a coded copy (0 until `Ready`, and on a model without one)
    pub coded_matrices: usize,
    /// seconds after the first forward until the coded copy was ready
    pub coded_ready_s: Option<f64>,
    /// device passes currently held as CUDA graphs (not part of the regime: captures during a
    /// pass are normal)
    pub graphs: usize,
}

fn yn(b: bool) -> &'static str {
    if b {
        "yes"
    } else {
        "no"
    }
}

/// The phase as the `state` lines print it.
pub fn phase_name(p: CodedPhase) -> &'static str {
    match p {
        CodedPhase::Absent => "none",
        CodedPhase::Off => "off",
        CodedPhase::Pending => "pending",
        CodedPhase::Packing => "packing",
        CodedPhase::Ready => "ready",
    }
}

impl BenchState {
    pub fn read(e: &Engine) -> Self {
        let store = e.store();
        let info = e.coded_info();
        BenchState {
            resident: store.all_resident(),
            // the engine's own gates (`forward.rs`, `inkling2.rs`, `coded.rs`) read
            // `store.warming()` alone, so this must too: a halted warmer whose urgent-only
            // promoters stay alive still blocks CUDA graph capture and the coded pack
            warming: store.warming(),
            resident_gib: store.resident_bytes() as f64 / (1u64 << 30) as f64,
            coded: e.coded_phase(),
            coded_matrices: info.map_or(0, |c| c.0),
            coded_ready_s: info.map(|c| c.1),
            graphs: e.graph_count(),
        }
    }

    /// Why a pass starting now would not be steady: `None` when resident, no warmer running and
    /// the coded copy `Ready`, `Off` or `Absent`.
    pub fn unsettled(&self) -> Option<String> {
        if !self.resident {
            Some("not all weights resident".into())
        } else if self.warming {
            Some("a warmer is still running".into())
        } else if matches!(self.coded, CodedPhase::Pending | CodedPhase::Packing) {
            Some(format!("coded copy {}", phase_name(self.coded)))
        } else {
            None
        }
    }

    pub fn settled(&self) -> bool {
        self.unsettled().is_none()
    }

    /// What differs in the regime (resident, warming, coded phase, coded matrices) between this
    /// state and a later one; `None` when it is the same.  The graph count and the resident
    /// bytes are ignored.
    pub fn changed(&self, after: &BenchState) -> Option<String> {
        let mut d = Vec::new();
        if self.resident != after.resident {
            d.push(format!("resident {} -> {}", yn(self.resident), yn(after.resident)));
        }
        if self.warming != after.warming {
            d.push(format!("warming {} -> {}", yn(self.warming), yn(after.warming)));
        }
        if self.coded != after.coded {
            d.push(format!("coded {} -> {}", phase_name(self.coded), phase_name(after.coded)));
        }
        if self.coded_matrices != after.coded_matrices {
            d.push(format!("matrices {} -> {}", self.coded_matrices, after.coded_matrices));
        }
        (!d.is_empty()).then(|| d.join(", "))
    }

    /// One `key=value` token each, in a fixed order: the part of a `state` line a tool can parse.
    pub fn kv(&self) -> String {
        let ready = self.coded_ready_s.map_or("-".to_string(), |s| format!("{s:.3}"));
        format!(
            "resident={} warming={} coded={} matrices={} coded_ready_s={} graphs={}",
            yn(self.resident),
            yn(self.warming),
            phase_name(self.coded),
            self.coded_matrices,
            ready,
            self.graphs
        )
    }
}

/// What a residency wait reads each poll.
#[derive(Clone, Copy, Debug)]
struct Residency {
    resident: bool,
    /// `ModelStore::warming`: a promoter thread is alive
    warming: bool,
    /// `ModelStore::warm_halted`: the warm budget stopped the warmer
    halted: bool,
}

/// Wait until every weight is resident and no promoter thread is alive.  Gives up after
/// `stall` of no progress (a halted warmer is no progress even though its urgent-only threads
/// keep `warming` true: nothing will make the remaining weights resident, and nothing will make
/// those threads leave) or `cap` in total.  So a warm budget that cannot hold the weights fails
/// in `stall`, not `cap`, and a halted warmer that is still `warming` is never reported settled:
/// the engine's own graph-capture and coded-pack gates read `warming()` alone.
fn wait_resident_with(
    mut probe: impl FnMut() -> Residency,
    stall: Duration,
    cap: Duration,
    poll: Duration,
) -> Result<(), String> {
    let t = Instant::now();
    let mut stalled: Option<Instant> = None;
    loop {
        let r = probe();
        if r.resident && !r.warming {
            return Ok(());
        }
        let active = r.warming && !r.halted;
        stalled = if active { None } else { stalled.or(Some(Instant::now())) };
        if t.elapsed() > cap {
            return Err(format!(
                "not resident after {} s (TENYAK_WARM=0, or the warm budget halted?)",
                cap.as_secs()
            ));
        }
        if stalled.is_some_and(|s| s.elapsed() >= stall) {
            return Err(if r.halted && r.resident {
                "warm budget halted the warmer; urgent promoter threads are still running".to_string()
            } else if r.halted {
                "warm budget halted the warmer before all weights became resident".to_string()
            } else {
                "not resident and no warmer running (TENYAK_WARM=0, or the warm budget halted?)".to_string()
            });
        }
        std::thread::sleep(poll);
    }
}

/// Release the expert warmer (idempotent; it matters only before the first forward) and wait
/// until every weight is resident and the warmer is gone.  The first half of
/// [`steady_barrier`]; it never packs the coded copy.
pub fn wait_resident(e: &Engine) -> Result<(), String> {
    let store = Arc::clone(e.store());
    store.release_expert_warmer();
    wait_resident_with(
        || Residency { resident: store.all_resident(), warming: store.warming(), halted: store.warm_halted() },
        STALL,
        CAP,
        Duration::from_millis(20),
    )
}

/// The steady-state barrier, run right before a pass that is to be timed: [`wait_resident`],
/// `Engine::wait_coded`, then require the state to be settled (guards against a `wait_coded`
/// that returns early).  `Ok(seconds waited)`, or the reason this process cannot reach a
/// steady state; the caller prefixes its name and pass.
pub fn steady_barrier(e: &mut Engine) -> Result<f64, String> {
    let t = Instant::now();
    wait_resident(e)?;
    e.wait_coded()?;
    if let Some(why) = BenchState::read(e).unsettled() {
        return Err(format!("not settled after wait_coded: {why}"));
    }
    Ok(t.elapsed().as_secs_f64())
}

/// The guard on a steady pass: it started settled, and the regime did not change across any
/// timed region.  `regions` are `(name, before, after)` in time order; the error is the whole
/// message for stderr.
pub fn check_steady(tool: &str, pass: usize, regions: &[(&str, &BenchState, &BenchState)]) -> Result<(), String> {
    if let Some((_, first, _)) = regions.first() {
        if let Some(why) = first.unsettled() {
            return Err(format!(
                "{tool}: pass {pass}: the engine state was not settled when timing started ({why}): not a steady-state number"
            ));
        }
    }
    for (name, before, after) in regions {
        if let Some(what) = before.changed(after) {
            return Err(format!(
                "{tool}: pass {pass}: the engine state changed during {name} ({what}): not a steady-state number"
            ));
        }
    }
    Ok(())
}

/// Report a failure and exit 2.  Stdout is flushed first so the pass and `state` lines that
/// led here are in the log before the message, which is then the last line of both streams.
pub fn fail(msg: &str) -> ! {
    let _ = std::io::Write::flush(&mut std::io::stdout());
    eprintln!("{msg}");
    std::process::exit(2);
}

/// What `multibench`'s closing line reports, and what its `--json` writes (#93).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecodeStats {
    /// pass 1's tok/s: never averaged in
    pub cold: f64,
    /// passes 2..N as `(mean, min, max)`; `None` when there is no steady pass
    pub steady: Option<(f64, f64, f64)>,
    /// how many passes the list holds
    pub passes: usize,
}

/// The cold pass apart from the steady ones; `None` for an empty list.
pub fn decode_stats(tps: &[f64]) -> Option<DecodeStats> {
    let (cold, steady) = tps.split_first()?;
    let steady = (!steady.is_empty()).then(|| {
        let mean = steady.iter().sum::<f64>() / steady.len() as f64;
        let lo = steady.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = steady.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        (mean, lo, hi)
    });
    Some(DecodeStats { cold: *cold, steady, passes: tps.len() })
}

/// `multibench`'s closing line: the cold pass 1 apart from the steady passes 2..N, which are
/// the ones a comparison reads.  The cold pass is never averaged in.
pub fn decode_summary(tps: &[f64]) -> String {
    let Some(DecodeStats { cold, steady, passes }) = decode_stats(tps) else {
        return "decode tok/s: no pass".to_string();
    };
    match steady {
        None => format!("decode tok/s: cold pass 1 {cold:.2}; no steady pass (--repeat 1)"),
        Some((mean, lo, hi)) => format!(
            "decode tok/s: cold pass 1 {cold:.2}; steady passes 2-{passes}: mean {mean:.2}, min {lo:.2}, max {hi:.2}"
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st() -> BenchState {
        BenchState {
            resident: true,
            warming: false,
            resident_gib: 67.7,
            coded: CodedPhase::Ready,
            coded_matrices: 157,
            coded_ready_s: Some(4.5123),
            graphs: 12,
        }
    }

    #[test]
    fn changed_ignores_graphs_and_bytes() {
        let a = st();
        let b = BenchState { graphs: 40, resident_gib: 70.0, coded_ready_s: Some(9.0), ..a };
        assert_eq!(a.changed(&b), None);
        assert_eq!(a.changed(&a), None);
    }

    #[test]
    fn changed_names_every_regime_flip() {
        let a = st();
        let w = |f: fn(&mut BenchState)| {
            let mut b = a;
            f(&mut b);
            a.changed(&b)
        };
        assert_eq!(w(|b| b.resident = false).unwrap(), "resident yes -> no");
        assert_eq!(w(|b| b.warming = true).unwrap(), "warming no -> yes");
        assert_eq!(w(|b| b.coded = CodedPhase::Packing).unwrap(), "coded ready -> packing");
        assert_eq!(w(|b| b.coded_matrices = 160).unwrap(), "matrices 157 -> 160");
        let p = BenchState { coded: CodedPhase::Pending, coded_matrices: 0, ..a };
        let o = BenchState { coded: CodedPhase::Off, ..p };
        assert_eq!(p.changed(&o).unwrap(), "coded pending -> off");
        // several at once, in a fixed order
        let c = BenchState { resident: false, coded: CodedPhase::Packing, ..a };
        assert_eq!(a.changed(&c).unwrap(), "resident yes -> no, coded ready -> packing");
    }

    #[test]
    fn settled_truth_table() {
        for coded in [CodedPhase::Ready, CodedPhase::Off, CodedPhase::Absent] {
            let s = BenchState { coded, ..st() };
            assert!(s.settled(), "{coded:?}");
            assert!(!BenchState { resident: false, ..s }.settled(), "{coded:?} not resident");
            assert!(!BenchState { warming: true, ..s }.settled(), "{coded:?} warming");
        }
        for coded in [CodedPhase::Pending, CodedPhase::Packing] {
            assert!(!BenchState { coded, ..st() }.settled(), "{coded:?}");
        }
        assert_eq!(BenchState { resident: false, ..st() }.unsettled().unwrap(), "not all weights resident");
        assert_eq!(BenchState { warming: true, ..st() }.unsettled().unwrap(), "a warmer is still running");
        assert_eq!(BenchState { coded: CodedPhase::Packing, ..st() }.unsettled().unwrap(), "coded copy packing");
    }

    #[test]
    fn kv_format_is_exact() {
        assert_eq!(
            st().kv(),
            "resident=yes warming=no coded=ready matrices=157 coded_ready_s=4.512 graphs=12"
        );
        let inkling = BenchState {
            coded: CodedPhase::Absent,
            coded_matrices: 0,
            coded_ready_s: None,
            ..st()
        };
        assert_eq!(inkling.kv(), "resident=yes warming=no coded=none matrices=0 coded_ready_s=- graphs=12");
        let cold = BenchState {
            resident: false,
            warming: true,
            coded: CodedPhase::Pending,
            coded_matrices: 0,
            coded_ready_s: None,
            graphs: 0,
            ..st()
        };
        assert_eq!(cold.kv(), "resident=no warming=yes coded=pending matrices=0 coded_ready_s=- graphs=0");
    }

    #[test]
    fn check_steady_covers_every_region() {
        let a = st();
        // identical and settled: fine, and graphs may grow (a capture during the pass is normal)
        let g = BenchState { graphs: 30, ..a };
        assert_eq!(check_steady("ctxbench", 2, &[("prefill", &a, &a), ("decode", &a, &g)]), Ok(()));
        // a change in the second region is named, with the tool and pass
        let packing = BenchState { coded: CodedPhase::Packing, ..a };
        assert_eq!(
            check_steady("ctxbench", 2, &[("prefill", &a, &a), ("decode", &a, &packing)]).unwrap_err(),
            "ctxbench: pass 2: the engine state changed during decode (coded ready -> packing): not a steady-state number"
        );
        // ... and one in the first (s0 -> s1 is checked on its own, not folded into s0 -> s2)
        let e = check_steady("ctxbench", 3, &[("prefill", &a, &packing), ("decode", &packing, &a)]).unwrap_err();
        assert!(e.contains("changed during prefill (coded ready -> packing)"), "{e}");
        // a pass that starts unsettled is not steady even if nothing changes
        let cold = BenchState { resident: false, ..a };
        assert_eq!(
            check_steady("multibench", 2, &[("timing", &cold, &cold)]).unwrap_err(),
            "multibench: pass 2: the engine state was not settled when timing started (not all weights resident): not a steady-state number"
        );
        assert_eq!(check_steady("multibench", 2, &[]), Ok(()));
    }

    #[test]
    fn decode_summary_keeps_cold_apart() {
        assert_eq!(
            decode_summary(&[100.0, 150.0, 170.0, 160.0]),
            "decode tok/s: cold pass 1 100.00; steady passes 2-4: mean 160.00, min 150.00, max 170.00"
        );
        assert_eq!(decode_summary(&[100.0, 150.0]), "decode tok/s: cold pass 1 100.00; steady passes 2-2: mean 150.00, min 150.00, max 150.00");
        assert_eq!(decode_summary(&[99.5]), "decode tok/s: cold pass 1 99.50; no steady pass (--repeat 1)");
        assert_eq!(decode_summary(&[]), "decode tok/s: no pass");
    }

    #[test]
    fn decode_stats_split_cold_from_steady() {
        assert_eq!(decode_stats(&[]), None);
        assert_eq!(decode_stats(&[99.5]), Some(DecodeStats { cold: 99.5, steady: None, passes: 1 }));
        assert_eq!(
            decode_stats(&[100.0, 150.0, 170.0]),
            Some(DecodeStats { cold: 100.0, steady: Some((160.0, 150.0, 170.0)), passes: 3 })
        );
        // the cold pass is never part of the steady mean, min or max
        let s = decode_stats(&[1.0, 2.0, 3.0]).unwrap();
        assert_eq!(s.steady, Some((2.5, 2.0, 3.0)));
        assert_eq!(s.passes, 3);
    }

    fn run(
        script: impl FnMut() -> Residency,
        stall_ms: u64,
        cap_ms: u64,
    ) -> (Result<(), String>, Duration) {
        let t = Instant::now();
        let r = wait_resident_with(
            script,
            Duration::from_millis(stall_ms),
            Duration::from_millis(cap_ms),
            Duration::from_millis(1),
        );
        (r, t.elapsed())
    }

    #[test]
    fn residency_wait_returns_when_resident_and_the_warmer_is_gone() {
        let (r, _) = run(|| Residency { resident: true, warming: false, halted: false }, 50, 5000);
        assert_eq!(r, Ok(()));
        // warming for a while: progress resets the stall clock, then it finishes
        let mut n = 0;
        let (r, _) = run(
            || {
                n += 1;
                Residency { resident: n > 105, warming: n <= 100, halted: false }
            },
            200,
            5000,
        );
        assert_eq!(r, Ok(()));
        // resident but a promoter is still alive (not halted): wait for it
        let mut n = 0;
        let (r, _) = run(
            || {
                n += 1;
                Residency { resident: true, warming: n < 30, halted: false }
            },
            5,
            5000,
        );
        assert_eq!(r, Ok(()));
    }

    #[test]
    fn residency_wait_fails_fast_without_a_warmer() {
        // TENYAK_WARM=0: not resident, nothing running
        let (r, took) = run(|| Residency { resident: false, warming: false, halted: false }, 40, 5000);
        assert_eq!(
            r.unwrap_err(),
            "not resident and no warmer running (TENYAK_WARM=0, or the warm budget halted?)"
        );
        assert!(took < Duration::from_secs(2), "{took:?}");
    }

    #[test]
    fn residency_wait_fails_fast_when_the_warm_budget_halted_the_warmer() {
        // the urgent-only promoters keep `warming` true for good: that is not progress
        let (r, took) = run(|| Residency { resident: false, warming: true, halted: true }, 40, 5000);
        assert_eq!(r.unwrap_err(), "warm budget halted the warmer before all weights became resident");
        assert!(took < Duration::from_secs(2), "{took:?}");
    }

    #[test]
    fn residency_wait_never_settles_while_a_halted_warmer_still_warms() {
        // on-demand promotion made every weight resident after the budget halted the warmer, but
        // its urgent-only promoters never leave: the engine's graph-capture and coded-pack gates
        // read `warming()` alone, so this must fail rather than report a steady state
        let (r, took) = run(|| Residency { resident: true, warming: true, halted: true }, 40, 5000);
        assert_eq!(r.unwrap_err(), "warm budget halted the warmer; urgent promoter threads are still running");
        assert!(took < Duration::from_secs(2), "{took:?}");
        // ... and the same state read as a BenchState is not settled either
        let s = BenchState { warming: true, ..st() };
        assert_eq!(s.unsettled().unwrap(), "a warmer is still running");
        assert!(!s.settled());
    }

    #[test]
    fn residency_wait_gives_up_at_the_cap_while_a_warmer_keeps_running() {
        let (r, took) = run(|| Residency { resident: false, warming: true, halted: false }, 40, 120);
        assert!(r.unwrap_err().starts_with("not resident after "));
        assert!(took >= Duration::from_millis(120), "{took:?}");
    }
}
