//! Refuse a configuration that cannot fit before allocating it.
//!
//! The box has one 121.7 GiB pool shared by the GPU and the host, and no swap.
//! A dense state pool is zeroed as it is allocated, so a configuration that
//! does not fit is not refused by CUDA: the kernel OOM-kills the process (and
//! possibly whatever else is running) part-way through.  Callers compute what
//! they are about to allocate arithmetically and check it here first
//! (issue #55).

/// Bytes kept free beyond the plan: the CUDA context, cuBLASLt workspaces,
/// allocator rounding and the buffers no plan itemises.  Measured on
/// Inkling-2-Mini at 4 x 512k (`tenyak-serve` up, vision and DSpark on):
/// MemAvailable ended 2.2 GiB below what the plan predicts (the vision
/// tower, the drafter's workspace and repacked weight copies), so 4 GiB.
pub const MARGIN: u64 = 4 << 30;

/// The margin for an allocation made after the engine is up.
pub const LATE_MARGIN: u64 = 512 << 20;

fn meminfo(key: &str) -> Option<u64> {
    let txt = std::fs::read_to_string("/proc/meminfo").ok()?;
    txt.lines()
        .find_map(|l| l.strip_prefix(key))
        .and_then(|r| r.split_whitespace().next()?.parse::<u64>().ok())
        .map(|kb| kb * 1024)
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

/// `Err` with a readable message when `need` bytes (plus [`MARGIN`]) exceed
/// `MemAvailable`.  `TENYAK_SKIP_MEMGUARD=1` turns the check off (the kernel
/// then decides); where `/proc/meminfo` is missing it passes.
pub fn check_fits(need: u64, what: &str) -> Result<(), String> {
    check_fits_margin(need, MARGIN, what)
}

/// [`check_fits`] with an explicit margin: an allocation made once the engine
/// is up (the prefix cache) has the CUDA context and the engine's own
/// buffers behind it already, so it needs far less than [`MARGIN`].
pub fn check_fits_margin(need: u64, margin: u64, what: &str) -> Result<(), String> {
    check_fits_avail(need, margin, mem_available(), skip_requested(), what)
}

/// `TENYAK_SKIP_MEMGUARD=1`.
pub fn skip_requested() -> bool {
    std::env::var("TENYAK_SKIP_MEMGUARD").is_ok_and(|v| v == "1")
}

/// The comparison [`check_fits_margin`] makes, with `MemAvailable` (`None`:
/// unknown, passes) and whether the check is skipped passed in.
pub fn check_fits_avail(need: u64, margin: u64, avail: Option<u64>, skip: bool, what: &str) -> Result<(), String> {
    if skip {
        return Ok(());
    }
    let Some(avail) = avail else { return Ok(()) };
    if need.saturating_add(margin) > avail {
        return Err(format!(
            "{what} does not fit: it needs {:.1} GiB (+{:.1} GiB margin) and MemAvailable is {:.1} GiB; \
             lower --slots / --max-len or use --kv-cache-gb (TENYAK_SKIP_MEMGUARD=1 skips this check)",
            gib(need),
            gib(margin),
            gib(avail)
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn boundary() {
        let (need, margin) = (50u64 << 30, MARGIN);
        // exactly the need plus the margin fits; one byte less does not
        assert!(check_fits_avail(need, margin, Some(need + margin), false, "x").is_ok());
        let e = check_fits_avail(need, margin, Some(need + margin - 1), false, "x").unwrap_err();
        assert!(e.contains("x does not fit: it needs 50.0 GiB (+4.0 GiB margin)"), "{e}");
        // no `/proc/meminfo`: nothing to compare against
        assert!(check_fits_avail(need, margin, None, false, "x").is_ok());
        // `TENYAK_SKIP_MEMGUARD=1` (`skip`): the refusal passes, whatever is available
        assert!(check_fits_avail(need, margin, Some(0), true, "x").is_ok());
        // no overflow
        assert!(check_fits_avail(u64::MAX, margin, Some(u64::MAX - 1), false, "x").is_err());
    }
}
