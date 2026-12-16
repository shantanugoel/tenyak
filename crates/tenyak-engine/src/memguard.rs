//! Refuse a configuration that cannot fit before allocating it.
//!
//! The box has one 121.7 GiB pool shared by the GPU and the host, and no swap.
//! A dense state pool is zeroed as it is allocated, so a configuration that
//! does not fit is not refused by CUDA: the kernel OOM-kills the process (and
//! possibly whatever else is running) part-way through.  Callers compute what
//! they are about to allocate arithmetically and check it here first
//! (issue #55).

/// The calibrated startup allowance above the itemised required peak (3.5625
/// GiB = 3648 MiB = 3,825,205,248 B; issue #114, decisions.md D2 and "U stop").
///
/// Rule (fixed before the data): `U = max(3.25 GiB, ceil_64MiB(max R_boot over
/// the counted runs) + 256 MiB)`, one constant for both models.  A run counts
/// when it starts at >= 115.5 GiB `MemAvailable`, is from #113 fix round 1 or
/// later, completed (or only lost dense coding), and its pack was not empty.
/// The largest counted `R_boot` is 3,540,713,800 B (3.2975 GiB; Qwen BF16/fp8
/// 576k long, start 115.81 GiB, build `67ac5db`): ceil to 64 MiB gives
/// 3.3125 GiB, plus 256 MiB gives **3.5625 GiB**.  Evidence:
/// `tools/maxctx calibrate` over the counted run directories (table in
/// `tmp/plan75/pack-P3/impl-notes.md`, method in `docs/bench/README.md`); a
/// reserve above 3.75 GiB would be a stop rule, and U is never lowered.
///
/// Under this reserve the Qwen BF16/fp8 768k MTP rows and the bare Qwen
/// FP8/bf16 768k MTP rows need more than 115 GiB free and refuse there; the
/// Inkling fp8 1M variants with the disk tier and with vision pass the startup
/// check from about 114.66 / 114.75 GiB free after #133, while vision + disk
/// needs 115.01 GiB and is refused at 115.00 (never completed a run; expect
/// under 3 GiB free; not recommended; use 896k).  The README's recommended
/// contexts still boot at 110 GiB.  Known limit: it is calibrated for startup
/// and does not guarantee unlimited request-time growth; a later live check
/// still drops optional coding on the 8/9 GiB floors.  Every production
/// comparison and display uses this one constant.
pub const STARTUP_UNMODELED: u64 = 3648u64 << 20;

/// The optional-feature floor: MemAvailable kept free with a selected optional
/// feature (dense coding, the prefix RAM store) resident.
pub const OPTIONAL_FLOOR: u64 = 8u64 << 30;

/// The pooled-KV growth guard's hard floor (issue #185): growth that would
/// leave less than 1 GiB free is refused before the step maps anything.
pub const KV_HARD_FLOOR: u64 = 1u64 << 30;

/// Live drift kept beyond the optional floor while the hyper-connection (HC)
/// coded part is resident: HC is held to 9 GiB, not 8.
pub const HC_DRIFT: u64 = 1u64 << 30;

/// The median of `total - start MemAvailable` over the #113 calibration run
/// data (issue #114 decisions.md D3; 5.6836 GiB = 6,101,463,040 B): the host's
/// own baseline memory use when no live MemAvailable sample is available.
/// That is the starting free memory a static forecast uses:
/// `S = total - HOST_BASELINE`.
pub const HOST_BASELINE: u64 = 6_101_463_040;

/// The margin for an allocation made after the engine is up.
pub const LATE_MARGIN: u64 = 512 << 20;

/// The pure margin policy shared by the memory plan, the engine guards, the
/// coded copy and the prefix store (issue #113).  No environment, procfs or
/// CUDA reads here: snapshots and flags are passed in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MarginPolicy {
    /// Calibrated startup allowance above the required peak (#114).
    pub startup_unmodeled: u64,
    /// Immediate-allocation allowance once the engine is up.
    pub late_margin: u64,
    /// Optional-feature floor (dense coding, RAM store).
    pub optional_floor: u64,
    /// Extra live drift kept for the HC coded part.
    pub hc_drift: u64,
}

impl MarginPolicy {
    /// The one production policy.
    pub const DEFAULT: Self = Self {
        startup_unmodeled: STARTUP_UNMODELED,
        late_margin: LATE_MARGIN,
        optional_floor: OPTIONAL_FLOOR,
        hc_drift: HC_DRIFT,
    };

    pub const fn hc_floor(&self) -> u64 {
        self.optional_floor + self.hc_drift
    }

    /// The minimum initial `MemAvailable` to boot a configuration whose
    /// required peak is `required_peak`: peak + the fixed startup allowance.
    pub fn required_min(&self, required_peak: u64) -> u64 {
        required_peak.saturating_add(self.startup_unmodeled)
    }

    /// Required boot test: pass at equality, refuse one byte below, or when
    /// skipped/unknown (existing guard semantics).
    pub fn required_fits(&self, required_peak: u64, available: Option<u64>, skip: bool) -> bool {
        if skip {
            return true;
        }
        available.is_none_or(|a| {
            (required_peak as u128) + (self.startup_unmodeled as u128) <= a as u128
        })
    }

    /// Minimum initial `MemAvailable` to keep a candidate whose whole-machine
    /// peak is `peak` under `floor`, never below the required boundary.
    /// Decisions.md D3: the printed keep-dense / keep-HC minima are
    /// `T + U + floor` (the required allowance sits above the optional floor).
    pub fn optional_min(&self, peak: u64, floor: u64, required_min: u64) -> u64 {
        peak.saturating_add(self.startup_unmodeled)
            .saturating_add(floor)
            .max(required_min)
    }

    /// Live optional test at `available`: the candidate's whole-machine peak
    /// plus its floor must fit; pass at equality.  `skip`/unknown pass.
    pub fn optional_fits(&self, peak: u64, floor: u64, available: Option<u64>, skip: bool) -> bool {
        if skip {
            return true;
        }
        available.is_none_or(|a| (peak as u128) + (floor as u128) <= a as u128)
    }

    /// The static forecast (bytes) for an optional candidate (issue #114 D3):
    /// `S - (peak + U)`, where `S` is the snapshot's starting MemAvailable or,
    /// without a live sample, `total - HOST_BASELINE`.  `None` when neither is
    /// known.  Signed: negative means over capacity.
    pub fn optional_forecast(&self, available: Option<u64>, total: Option<u64>, peak: u64) -> Option<i128> {
        let start = available.or_else(|| total.map(|t| t.saturating_sub(HOST_BASELINE)))?;
        Some(start as i128 - (peak as i128 + self.startup_unmodeled as i128))
    }
}

fn meminfo(key: &str) -> Option<u64> {
    let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
    txt.lines()
        .find_map(|l| l.strip_prefix(key))
        .and_then(|r| r.split_whitespace().next()?.parse::<u64>().ok())
        .map(|kb| kb * 1024)
}

/// The one warm-completion state a caller reports once: `resident` (all
/// weights resident and no warmer running), `halted` (the warm budget stopped
/// the warmer; urgent promoters keep `warming()` true), `no_warmer` (`!warming`
/// and not all resident, i.e. `TENYAK_WARM=0`), or `None` while still making
/// progress.  Pure, shared by the server's `[memory] warm_done` line and
/// `steady_barrier`'s condition.
pub fn warm_state(all_resident: bool, warming: bool, halted: bool) -> Option<&'static str> {
    if all_resident && !warming {
        Some("resident")
    } else if halted {
        Some("halted")
    } else if !warming && !all_resident {
        Some("no_warmer")
    } else {
        None
    }
}

/// `MemAvailable` from `/proc/meminfo`, in bytes.  `None` where it is absent.
pub fn mem_available() -> Option<u64> {
    meminfo("MemAvailable:")
}

/// `MemTotal` from `/proc/meminfo`, in bytes.  `None` where it is absent.  On
/// this box the GPU and the host share one pool, so it is what the device
/// reports as its total memory, up to rounding to a whole MiB.
pub fn mem_total() -> Option<u64> {
    meminfo("MemTotal:")
}

pub fn gib(b: u64) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

pub fn gib128(b: u128) -> f64 {
    b as f64 / (1u64 << 30) as f64
}

/// `TENYAK_SKIP_MEMGUARD=1`.
pub fn skip_requested() -> bool {
    std::env::var("TENYAK_SKIP_MEMGUARD").is_ok_and(|v| v == "1")
}

/// The minimum `MemAvailable` seen while a measurement runs (#105): a host
/// thread samples it every [`MinAvail::INTERVAL`] from [`MinAvail::start`]
/// until [`MinAvail::stop`], which joins it.  It never touches the engine, so a
/// benchmark can hold one across its timed passes.
pub struct MinAvail {
    tx: Option<std::sync::mpsc::Sender<()>>,
    handle: Option<std::thread::JoinHandle<Option<(u64, usize)>>>,
}

impl MinAvail {
    pub const INTERVAL: std::time::Duration = std::time::Duration::from_millis(100);

    /// Start sampling.  The first sample is taken at once.
    pub fn start() -> Self {
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let handle = std::thread::spawn(move || {
            let mut min: Option<u64> = None;
            let mut n = 0usize;
            loop {
                if let Some(b) = mem_available() {
                    min = Some(min.map_or(b, |m| m.min(b)));
                    n += 1;
                }
                // a stop (or a dropped `MinAvail`) ends the loop between samples
                match rx.recv_timeout(Self::INTERVAL) {
                    Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                }
            }
            min.map(|m| (m, n))
        });
        Self { tx: Some(tx), handle: Some(handle) }
    }

    /// Stop sampling and join the thread: `Some((minimum bytes, samples))`, or
    /// `None` where `/proc/meminfo` was never readable (never 0).
    pub fn stop(mut self) -> Option<(u64, usize)> {
        drop(self.tx.take());
        self.handle.take().and_then(|h| h.join().ok().flatten())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn warm_state_three_states_and_progress() {
        assert_eq!(warm_state(true, false, false), Some("resident"));
        assert_eq!(warm_state(true, false, true), Some("resident"));
        assert_eq!(warm_state(false, true, false), None);
        assert_eq!(warm_state(false, true, true), Some("halted"));
        assert_eq!(warm_state(false, false, true), Some("halted"));
        assert_eq!(warm_state(false, false, false), Some("no_warmer"));
        assert_eq!(warm_state(true, true, false), None);
    }

    #[test]
    fn min_avail_samples_and_joins() {
        let t = std::time::Instant::now();
        let m = MinAvail::start();
        std::thread::sleep(std::time::Duration::from_millis(250));
        let (min, n) = m.stop().expect("a sample");
        assert!(n >= 1, "{n} samples in 250 ms");
        assert!(min > 0 && min < mem_total().unwrap_or(u64::MAX), "{min} bytes");
        assert!(t.elapsed() < std::time::Duration::from_secs(2), "stop joins promptly");
    }

    #[test]
    fn startup_policy_boundary() {
        let p = MarginPolicy::DEFAULT;
        assert_eq!(p.startup_unmodeled, 3648u64 << 20);
        assert_eq!(p.startup_unmodeled, 3_825_205_248);
        assert_eq!(p.late_margin, 512 << 20);
        assert_eq!(p.optional_floor, 8u64 << 30);
        assert_eq!(p.hc_floor(), 9u64 << 30);
        // pass at equality, refuse one byte below
        let peak = 50u64 << 30;
        assert_eq!(p.required_min(peak), peak + STARTUP_UNMODELED);
        assert!(p.required_fits(peak, Some(peak + STARTUP_UNMODELED), false));
        assert!(!p.required_fits(peak, Some(peak + STARTUP_UNMODELED - 1), false));
        // missing / skipped pass
        assert!(p.required_fits(peak, None, false));
        assert!(p.required_fits(u64::MAX, Some(0), true));
        // optional candidate at equality and one byte below
        let floor = p.optional_floor;
        assert!(p.optional_fits(peak, floor, Some(peak + floor), false));
        assert!(!p.optional_fits(peak, floor, Some(peak + floor - 1), false));
        // required boundary wins over a lower optional threshold
        assert_eq!(p.optional_min(peak, floor, peak + (100u64 << 30)), peak + (100u64 << 30));
        // static forecast from the starting MemAvailable: S - (T + U)
        let peak = 110u64 << 30;
        let start = 120u64 << 30;
        assert_eq!(
            p.optional_forecast(Some(start), Some(start), peak),
            Some(start as i128 - (peak as i128 + STARTUP_UNMODELED as i128))
        );
        // without a live sample: S = total - HOST_BASELINE
        let total = 124u64 << 30;
        assert_eq!(
            p.optional_forecast(None, Some(total), peak),
            Some((total - HOST_BASELINE) as i128 - (peak as i128 + STARTUP_UNMODELED as i128))
        );
        assert_eq!(p.optional_forecast(None, None, peak), None);
    }

}
