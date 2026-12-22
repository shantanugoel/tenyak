//! Runtime memory ledger (`TENYAK_DEBUG=mem-ledger`, issue #114).
//!
//! When off, every hook is one relaxed load (or a once-initialised bool); no
//! mutex, procfs read or CUDA query runs.  When on, a global mutex brackets
//! each device/pinned/VMM/Lt allocation and free with `cudaMemGetInfo`, records
//! `{ptr, requested, driver_delta, backing, owner, seq}`, and owner scopes are
//! thread-local RAII guards.  `check_drift` binds owners to the pointers they
//! validated; builders that do not call `check_drift` wrap their allocations
//! in a scope.  Marks snapshot `/proc/meminfo`, `/proc/self/status` and
//! `cudaMemGetInfo` at named stages.  The table printed at steady and at
//! shutdown reconciles the plan against what the driver and host actually
//! hold.
//!
//! Host-only: nothing here is compiled into a kernel.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::os::raw::c_int;
use std::sync::{Mutex, MutexGuard, OnceLock};

use knobs::Ns;

/// Scope names used by builders that do not call `check_drift`.  A unit test
/// in `tenyak-engine` checks each against the memory plan's owner strings.
pub const SCOPE_NAMES: &[&str] = &[
    "coded packer",
    "dflash drafter",
    "dspark state",
    "dspark step logits",
    "dspark weights",
    "dspark workspace",
    "inkling2 derived weights",
    "inkling2 kv pool",
    "inkling2 vision_out",
    "lt workspace",
    "logits staging",
    "model weights",
    "mtp head",
    "prefix cache",
    "prefix store arena",
    "qwen4 kv pool",
    "rollback snapshot",
    "rope grow",
    "rope table",
    "store thread staging",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Backing {
    Device,
    Pinned,
    Map,
    Lt,
    External,
}

#[derive(Clone, Debug)]
struct Record {
    ptr: usize,
    requested: usize,
    /// `free_after - free_before` for the allocation and, added on free, the
    /// release: net negative while live, near zero once freed.
    driver_delta: i64,
    backing: Backing,
    owner: &'static str,
    seq: u64,
    live: bool,
}

#[derive(Clone, Copy, Debug, Default)]
struct Snap {
    mem_available: u64,
    mem_free: u64,
    cached: u64,
    shmem: u64,
    anon_pages: u64,
    slab: u64,
    page_tables: u64,
    active_file: Option<u64>,
    inactive_file: Option<u64>,
    k_reclaimable: Option<u64>,
    s_reclaimable: Option<u64>,
    unevictable: u64,
    mlocked: u64,
    rss_anon: u64,
    rss_file: u64,
    rss_shmem: u64,
}

#[derive(Clone, Debug)]
struct Mark {
    name: &'static str,
    seq: u64,
    snap: Snap,
    driver_free: Option<usize>,
}

struct LedgerState {
    records: Vec<Record>,
    marks: Vec<Mark>,
    seq: u64,
}

const fn new_state() -> LedgerState {
    LedgerState { records: Vec::new(), marks: Vec::new(), seq: 0 }
}

static LEDGER: Mutex<LedgerState> = Mutex::new(new_state());

fn lock() -> MutexGuard<'static, LedgerState> {
    LEDGER.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether `TENYAK_DEBUG=mem-ledger` is set.  Uses the raw namespace snapshot
/// without the `scan()` assertion so `process_start` can call `mark()` before
/// argument parsing; an invalid namespace leaves the ledger off and `scan()`
/// still reports the usage error.
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !knobs::observe().ns_errors().is_empty() {
            return false;
        }
        knobs::ns::flag(Ns::Debug, "mem-ledger")
    })
}

thread_local! {
    static SCOPE: RefCell<Option<&'static str>> = const { RefCell::new(None) };
}

/// RAII owner scope for allocations made on this thread.
pub struct Scope {
    prev: Option<&'static str>,
    active: bool,
}

impl Scope {
    /// Change the active owner for the rest of this guard's lifetime.
    pub fn set(&mut self, name: &'static str) {
        if self.active {
            SCOPE.with(|s| *s.borrow_mut() = Some(name));
        }
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        if self.active {
            SCOPE.with(|s| *s.borrow_mut() = self.prev);
        }
    }
}

pub fn scope(name: &'static str) -> Scope {
    if !enabled() {
        return Scope { prev: None, active: false };
    }
    let prev = SCOPE.with(|s| *s.borrow());
    SCOPE.with(|s| *s.borrow_mut() = Some(name));
    Scope { prev, active: true }
}

fn current_owner(default: &'static str) -> &'static str {
    SCOPE.with(|s| *s.borrow()).unwrap_or(default)
}

fn delta(before: Option<(usize, usize)>, after: Option<(usize, usize)>) -> i64 {
    match (before, after) {
        (Some((fb, _)), Some((fa, _))) => fa as i64 - fb as i64,
        _ => 0,
    }
}

fn push_record(l: &mut LedgerState, ptr: usize, requested: usize, backing: Backing, owner: &'static str, delta: i64) {
    let seq = l.seq;
    l.seq += 1;
    l.records.push(Record { ptr, requested, driver_delta: delta, backing, owner, seq, live: true });
}

fn finish_record(l: &mut LedgerState, ptr: usize, backing: Backing, requested: Option<usize>, delta: i64) {
    if let Some(r) = l
        .records
        .iter_mut()
        .rev()
        .find(|r| r.live && r.backing == backing && r.ptr == ptr && requested.is_none_or(|n| r.requested == n))
    {
        r.live = false;
        r.driver_delta += delta;
    }
}

/// Bracket a device `cudaMalloc` and record it under the active scope.
pub fn device_malloc(ptr: &mut *mut c_void, bytes: usize) -> c_int {
    if !enabled() {
        return unsafe { crate::ty_malloc(ptr, bytes) };
    }
    let mut l = lock();
    let before = crate::mem_info().ok();
    let rc = unsafe { crate::ty_malloc(ptr, bytes) };
    let after = crate::mem_info().ok();
    if rc == 0 {
        let owner = current_owner("unowned");
        push_record(&mut l, *ptr as usize, bytes, Backing::Device, owner, delta(before, after));
    }
    rc
}

pub fn device_free(ptr: *mut c_void) {
    if !enabled() {
        unsafe { crate::ty_free(ptr) };
        return;
    }
    let mut l = lock();
    let before = crate::mem_info().ok();
    unsafe { crate::ty_free(ptr) };
    let after = crate::mem_info().ok();
    finish_record(&mut l, ptr as usize, Backing::Device, None, delta(before, after));
}

pub fn pinned_malloc(ptr: &mut *mut c_void, bytes: usize) -> c_int {
    if !enabled() {
        return unsafe { crate::ty_malloc_host(ptr, bytes) };
    }
    let mut l = lock();
    let before = crate::mem_info().ok();
    let rc = unsafe { crate::ty_malloc_host(ptr, bytes) };
    let after = crate::mem_info().ok();
    if rc == 0 {
        let owner = current_owner("unowned");
        push_record(&mut l, *ptr as usize, bytes, Backing::Pinned, owner, delta(before, after));
    }
    rc
}

pub fn pinned_free(ptr: *mut c_void) {
    if !enabled() {
        unsafe { crate::ty_free_host(ptr) };
        return;
    }
    let mut l = lock();
    let before = crate::mem_info().ok();
    unsafe { crate::ty_free_host(ptr) };
    let after = crate::mem_info().ok();
    finish_record(&mut l, ptr as usize, Backing::Pinned, None, delta(before, after));
}

pub fn vmm_map(va: *mut c_void, bytes: usize, handle: *mut u64) -> c_int {
    if !enabled() {
        return unsafe { crate::ty_vmm_map(va, bytes, handle) };
    }
    let mut l = lock();
    let before = crate::mem_info().ok();
    let rc = unsafe { crate::ty_vmm_map(va, bytes, handle) };
    let after = crate::mem_info().ok();
    if rc == 0 {
        let owner = current_owner("unowned");
        push_record(&mut l, va as usize, bytes, Backing::Map, owner, delta(before, after));
    }
    rc
}

pub fn vmm_unmap(va: *mut c_void, bytes: usize, handle: u64) -> c_int {
    if !enabled() {
        return unsafe { crate::ty_vmm_unmap(va, bytes, handle) };
    }
    let mut l = lock();
    let before = crate::mem_info().ok();
    let rc = unsafe { crate::ty_vmm_unmap(va, bytes, handle) };
    let after = crate::mem_info().ok();
    if rc == 0 {
        finish_record(&mut l, va as usize, Backing::Map, Some(bytes), delta(before, after));
    }
    rc
}

pub fn lt_create(workspace_mb: usize) -> *mut crate::LtHandle {
    if !enabled() {
        return unsafe { crate::ty_lt_create(workspace_mb) };
    }
    let mut l = lock();
    let before = crate::mem_info().ok();
    let handle = unsafe { crate::ty_lt_create(workspace_mb) };
    let after = crate::mem_info().ok();
    if !handle.is_null() {
        let owner = current_owner("lt workspace");
        let requested = workspace_mb.saturating_mul(1 << 20);
        push_record(&mut l, handle as usize, requested, Backing::Lt, owner, delta(before, after));
    }
    handle
}

pub fn lt_destroy(handle: *mut crate::LtHandle) {
    if !enabled() {
        unsafe { crate::ty_lt_destroy(handle) };
        return;
    }
    let mut l = lock();
    let before = crate::mem_info().ok();
    unsafe { crate::ty_lt_destroy(handle) };
    let after = crate::mem_info().ok();
    finish_record(&mut l, handle as usize, Backing::Lt, None, delta(before, after));
}

/// The holder arena is already resident in another process: record it as an
/// external row under the active scope (no driver delta).
pub fn record_external(bytes: usize) {
    if !enabled() {
        return;
    }
    let mut l = lock();
    let owner = current_owner("model weights");
    push_record(&mut l, 0, bytes, Backing::External, owner, 0);
}

/// Retag live allocations at `ptrs` to `owner` (wired into `check_drift`).
pub fn bind(owner: &'static str, ptrs: impl IntoIterator<Item = *mut c_void>) {
    if !enabled() {
        return;
    }
    let mut l = lock();
    for p in ptrs {
        let key = p as usize;
        for r in l.records.iter_mut().rev() {
            if r.live && r.ptr == key && r.backing != Backing::External {
                r.owner = owner;
            }
        }
    }
}

fn snap_now() -> Snap {
    let mut s = Snap::default();
    if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
        for line in txt.lines() {
            let mut it = line.split_whitespace();
            let Some(key) = it.next() else { continue };
            let Some(v) = it.next().and_then(|v| v.parse::<u64>().ok()) else { continue };
            let b = v * 1024;
            match key {
                "MemAvailable:" => s.mem_available = b,
                "MemFree:" => s.mem_free = b,
                "Cached:" => s.cached = b,
                "Shmem:" => s.shmem = b,
                "AnonPages:" => s.anon_pages = b,
                "SUnreclaim:" => s.slab = b,
                "PageTables:" => s.page_tables = b,
                "Active(file):" => s.active_file = Some(b),
                "Inactive(file):" => s.inactive_file = Some(b),
                "KReclaimable:" => s.k_reclaimable = Some(b),
                "SReclaimable:" => s.s_reclaimable = Some(b),
                "Unevictable:" => s.unevictable = b,
                "Mlocked:" => s.mlocked = b,
                _ => {}
            }
        }
    }
    if let Ok(txt) = std::fs::read_to_string("/proc/self/status") {
        for line in txt.lines() {
            let mut it = line.split_whitespace();
            let Some(key) = it.next() else { continue };
            let Some(v) = it.next().and_then(|v| v.parse::<u64>().ok()) else { continue };
            let b = v * 1024;
            match key {
                "RssAnon:" => s.rss_anon = b,
                "RssFile:" => s.rss_file = b,
                "RssShmem:" => s.rss_shmem = b,
                _ => {}
            }
        }
    }
    s
}

/// Host-only snapshot at a named stage: `/proc` only, no CUDA call, so it is
/// safe before `signals::block_termination()` and before `MemoryPlan` checks.
/// First call for a name wins.
pub fn mark_host(name: &'static str) {
    if !enabled() {
        return;
    }
    let mut l = lock();
    if l.marks.iter().any(|m| m.name == name) {
        return;
    }
    let snap = snap_now();
    let seq = l.seq;
    l.marks.push(Mark { name, seq, snap, driver_free: None });
}

/// Snapshot memory state at a named stage (first call for a name wins).  The
/// CUDA query runs before the `/proc` snapshot so both describe the same
/// post-context state; the first CUDA mark (`cuda_init`) is the driver-free
/// baseline, and `process_start -> cuda_init` is reported as the CUDA context
/// init host delta.
pub fn mark(name: &'static str) {
    if !enabled() {
        return;
    }
    let mut l = lock();
    if l.marks.iter().any(|m| m.name == name) {
        return;
    }
    let info = crate::mem_info().ok();
    let snap = snap_now();
    let seq = l.seq;
    l.marks.push(Mark {
        name,
        seq,
        snap,
        driver_free: info.map(|(f, _)| f),
    });
}

fn mark_of<'a>(marks: &'a [Mark], name: &str) -> Option<&'a Mark> {
    marks.iter().find(|m| m.name == name)
}

/// Signed delta of reclaimable file cache over `base -> now`.  Linux counts
/// `Active(file) + Inactive(file)` in `MemAvailable`; older/partial snapshots
/// fall back to `Cached - Shmem` for both endpoints so a missing counter at
/// one endpoint cannot manufacture a mixed-source delta.
fn file_reclaimable_delta(base: &Snap, now: &Snap) -> i64 {
    if let (Some(ba), Some(bi), Some(na), Some(ni)) =
        (base.active_file, base.inactive_file, now.active_file, now.inactive_file)
    {
        return (na as i64 + ni as i64) - (ba as i64 + bi as i64);
    }
    (now.cached as i64 - now.shmem as i64) - (base.cached as i64 - base.shmem as i64)
}

/// Signed delta of kernel-reclaimable memory.  `KReclaimable` is preferred
/// when both endpoints have it; otherwise both use `SReclaimable`.  If only
/// one endpoint has a counter the delta is zero rather than mixed.
fn kernel_reclaimable_delta(base: &Snap, now: &Snap) -> i64 {
    if let (Some(b), Some(n)) = (base.k_reclaimable, now.k_reclaimable) {
        return n as i64 - b as i64;
    }
    if let (Some(b), Some(n)) = (base.s_reclaimable, now.s_reclaimable) {
        return n as i64 - b as i64;
    }
    0
}

/// Build the runtime ledger table rows `(component, bytes, source)` for
/// `stage`.  Pure over the ledger state and a supplied "now" snapshot, so the
/// attribution arithmetic is unit-tested without procfs or CUDA.
fn build_rows(
    records: &[Record],
    marks: &[Mark],
    plan_rows: &[(&'static str, u64)],
    now: Snap,
    driver_free_now: Option<usize>,
) -> Vec<(String, i64, &'static str)> {
    let Some(start) = mark_of(marks, "process_start").or_else(|| marks.first()) else {
        return Vec::new();
    };
    let driver_base = mark_of(marks, "cuda_init")
        .filter(|m| m.driver_free.is_some())
        .or_else(|| marks.iter().find(|m| m.driver_free.is_some()))
        .unwrap_or(start);

    let mut plan_by: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut plan_total = 0u64;
    for &(owner, bytes) in plan_rows {
        *plan_by.entry(owner).or_default() += bytes;
        plan_total += bytes;
    }
    let mut req_by: BTreeMap<&'static str, u64> = BTreeMap::new();
    let mut driver_by: BTreeMap<&'static str, i64> = BTreeMap::new();
    let mut tracked_since_base = 0i64;
    for r in records {
        if r.live && r.backing != Backing::External {
            *req_by.entry(r.owner).or_default() += r.requested as u64;
        }
        if r.seq >= driver_base.seq {
            *driver_by.entry(r.owner).or_default() += r.driver_delta;
            tracked_since_base += r.driver_delta;
        }
    }
    let requested_total: u64 = req_by.values().sum();
    let context_init = if !std::ptr::eq(driver_base, start) {
        start.snap.mem_available as i64 - driver_base.snap.mem_available as i64
    } else {
        0
    };
    let driver_used = match (driver_base.driver_free, driver_free_now) {
        (Some(f0), Some(f1)) => f0 as i64 - f1 as i64,
        _ => 0,
    };
    let tracked_used = -tracked_since_base;
    let untracked_driver = driver_used - tracked_used;
    // On GB10 `cudaMemGetInfo` free equals `/proc/meminfo` MemFree
    // byte-for-byte, so `driver_used` is the whole-machine MemFree drop after
    // `driver_base`.  Post-context MemAvailable is approximately MemFree plus
    // reclaimable file LRU plus `KReclaimable` (minus the low watermarks), so
    // the post-context draw is `driver_used - reclaimable deltas`.  The
    // reclaimable deltas start at `driver_base` because `context_init`
    // already carries the full MemAvailable draw from `process_start` to
    // `driver_base`; using `process_start` here would count pre-context cache
    // changes twice.
    //
    // `untracked_driver = driver_used - tracked_used` already contains host
    // anon growth, unreclaimable kernel/page-table growth and any other
    // concurrent system-wide MemFree change.  `host_anon` and `kernel_mem`
    // are diagnostic rows, not additive terms; adding them would double-count
    // the draw (issue #208).  Pinned pages are likewise already in their
    // requested/driver rows, so they are not subtracted from RssAnon again.
    let host_anon = now.rss_anon as i64 - driver_base.snap.rss_anon as i64;
    let page_cache = file_reclaimable_delta(&driver_base.snap, &now);
    let kernel_reclaimable = kernel_reclaimable_delta(&driver_base.snap, &now);
    let kernel_mem = (now.slab as i64 - driver_base.snap.slab as i64)
        + (now.page_tables as i64 - driver_base.snap.page_tables as i64);
    let draw = start.snap.mem_available as i64 - now.mem_available as i64;
    let mut slack_by: BTreeMap<&'static str, i64> = BTreeMap::new();
    for owner in plan_by.keys().chain(req_by.keys()).chain(driver_by.keys()) {
        let used = -driver_by.get(owner).copied().unwrap_or(0);
        let req = req_by.get(owner).copied().unwrap_or(0) as i64;
        slack_by.insert(owner, used - req);
    }
    let slack_total: i64 = slack_by.values().sum();
    let gap = draw - plan_total as i64;
    // MemAvailable gains what reclaimable file/kernel pages gain, so their
    // deltas enter with a minus sign when explaining the draw.
    let draw_est = context_init
        + requested_total as i64
        + slack_total
        + untracked_driver
        - page_cache
        - kernel_reclaimable;
    let unattributed = draw - draw_est;

    let mut out: Vec<(String, i64, &'static str)> = Vec::new();
    out.push(("plan_total".into(), plan_total as i64, "plan"));
    for (owner, bytes) in &plan_by {
        out.push((format!("plan/{owner}"), *bytes as i64, "plan"));
    }
    for (owner, bytes) in &req_by {
        out.push((format!("requested/{owner}"), *bytes as i64, "ledger"));
    }
    let mut owners: Vec<&'static str> = plan_by.keys().chain(req_by.keys()).copied().collect();
    owners.sort_unstable();
    owners.dedup();
    for owner in owners {
        let p = plan_by.get(owner).copied().unwrap_or(0) as i64;
        let r = req_by.get(owner).copied().unwrap_or(0) as i64;
        out.push((format!("plan_minus_requested/{owner}"), p - r, "derived"));
    }
    for (owner, bytes) in &slack_by {
        out.push((format!("slack/{owner}"), *bytes, "driver"));
    }
    out.push(("cuda_context_init".into(), context_init, "marks"));
    out.push(("untracked_driver".into(), untracked_driver, "marks"));
    out.push(("host_anon".into(), host_anon, "host"));
    out.push(("page_cache".into(), page_cache, "host"));
    out.push(("kernel_reclaimable".into(), kernel_reclaimable, "kernel"));
    out.push(("kernel_mem".into(), kernel_mem, "kernel"));
    out.push(("gap".into(), gap, "derived"));
    out.push(("unattributed".into(), unattributed, "derived"));
    out
}

/// Format one table row as the harness-parsed `[memledger]` line.
fn format_row(stage: &str, component: &str, bytes: i64, source: &str) -> String {
    format!("[memledger] stage={stage} component={component} bytes={bytes} source={source}")
}

/// The component table at `stage`.  `plan_rows` is the plan's Steady rows by
/// owner under the effective choices.
pub fn print_table(stage: &str, plan_rows: &[(&'static str, u64)]) {
    if !enabled() {
        return;
    }
    let l = lock();
    let now = snap_now();
    let now_info = crate::mem_info().ok();
    let rows = build_rows(&l.records, &l.marks, plan_rows, now, now_info.map(|(f, _)| f));
    for (component, bytes, source) in rows {
        eprintln!("{}", format_row(stage, &component, bytes, source));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(avail: u64, rss_anon: u64, cached: u64, shmem: u64, slab: u64, pt: u64) -> Snap {
        Snap {
            mem_available: avail,
            rss_anon,
            cached,
            shmem,
            slab,
            page_tables: pt,
            ..Default::default()
        }
    }

    #[test]
    fn table_attribution_does_not_double_count_host_or_kernel() {
        let marks = vec![
            Mark { name: "process_start", seq: 0, snap: snap(1000, 100, 200, 10, 20, 5), driver_free: None },
            Mark { name: "cuda_init", seq: 0, snap: snap(900, 100, 200, 10, 20, 5), driver_free: Some(800) },
        ];
        let records = vec![
            Record {
                ptr: 1,
                requested: 200,
                driver_delta: -200,
                backing: Backing::Device,
                owner: "qwen4 state",
                seq: 1,
                live: true,
            },
            Record {
                ptr: 2,
                requested: 50,
                driver_delta: -50,
                backing: Backing::Map,
                owner: "prefix cache",
                seq: 2,
                live: true,
            },
        ];
        // Free drop 287 = tracked 250 + host anon 30 + kernel/page-table 7.
        // MemAvailable drop from 900 to 623 also includes +10 file cache.
        let now = snap(623, 130, 210, 10, 25, 7);
        let rows = build_rows(&records, &marks, &[("qwen4 state", 200)], now, Some(513));
        let get = |name: &str| rows.iter().find(|r| r.0 == name).map(|r| r.1);
        assert_eq!(get("cuda_context_init"), Some(100));
        assert_eq!(get("untracked_driver"), Some(37));
        assert_eq!(get("host_anon"), Some(30));
        assert_eq!(get("page_cache"), Some(10));
        assert_eq!(get("kernel_reclaimable"), Some(0));
        assert_eq!(get("kernel_mem"), Some(7));
        assert_eq!(get("gap"), Some(177));
        // draw = 377; est = 100 + 250 + 37 - 10 = 377.  host_anon and
        // kernel_mem are already inside untracked_driver, so they are not
        // added a second time.
        assert_eq!(get("unattributed"), Some(0));
        // stage is on every formatted line and negative bytes survive
        let line = format_row("steady", "unattributed", -7, "derived");
        assert_eq!(line, "[memledger] stage=steady component=unattributed bytes=-7 source=derived");
    }

    #[test]
    fn pre_context_reclaimable_uses_driver_base_and_fallback_mark() {
        let start = snap(1000, 100, 200, 10, 20, 5);
        // `cuda_init` has no driver free value: driver_base must fall through to
        // the first later mark that has one, and context_init covers start to it.
        let cuda_init = snap(900, 100, 150, 10, 20, 5);
        let mut base = snap(800, 100, 150, 10, 20, 5);
        base.active_file = Some(100);
        base.inactive_file = Some(50);
        base.k_reclaimable = Some(30);
        base.s_reclaimable = Some(10);
        let marks = vec![
            Mark { name: "process_start", seq: 0, snap: start, driver_free: None },
            Mark { name: "cuda_init", seq: 0, snap: cuda_init, driver_free: None },
            Mark { name: "engine_built", seq: 2, snap: base, driver_free: Some(700) },
        ];
        // A live allocation predating the fallback baseline stays in
        // requested_total while its driver delta is outside the baseline; its
        // negative owner slack must cancel the request rather than double-count.
        let records = vec![Record {
            ptr: 5,
            requested: 30,
            driver_delta: -30,
            backing: Backing::Device,
            owner: "model weights",
            seq: 1,
            live: true,
        }];
        let mut now = snap(660, 100, 160, 10, 25, 7);
        now.active_file = Some(80);
        now.inactive_file = Some(40);
        now.k_reclaimable = Some(20);
        now.s_reclaimable = Some(10);
        let rows = build_rows(&records, &marks, &[("model weights", 30)], now, Some(600));
        let get = |name: &str| rows.iter().find(|r| r.0 == name).map(|r| r.1);
        assert_eq!(get("cuda_context_init"), Some(200));
        assert_eq!(get("untracked_driver"), Some(100));
        assert_eq!(get("requested/model weights"), Some(30));
        assert_eq!(get("slack/model weights"), Some(-30));
        // Deltas are from engine_built, not process_start; negative means the
        // reclaimable pools shrank and therefore add to the draw.
        assert_eq!(get("page_cache"), Some(-30));
        assert_eq!(get("kernel_reclaimable"), Some(-10));
        assert_eq!(get("unattributed"), Some(0));
    }

    #[test]
    fn reclaimable_counter_choice_and_missing_endpoints() {
        let mut base = Snap::default();
        let mut now = Snap::default();

        // Active(file)+Inactive(file) takes precedence over Cached-Shmem.
        base.active_file = Some(100);
        base.inactive_file = Some(50);
        base.cached = 200;
        base.shmem = 10;
        now.active_file = Some(80);
        now.inactive_file = Some(40);
        now.cached = 190;
        now.shmem = 10;
        assert_eq!(file_reclaimable_delta(&base, &now), -30);
        // Missing at one endpoint falls back for both endpoints, not mixed.
        now.active_file = None;
        assert_eq!(file_reclaimable_delta(&base, &now), -10);

        // KReclaimable takes precedence when both endpoints have it.
        base.k_reclaimable = Some(100);
        base.s_reclaimable = Some(40);
        now.k_reclaimable = Some(80);
        now.s_reclaimable = Some(35);
        assert_eq!(kernel_reclaimable_delta(&base, &now), -20);
        // Missing K at one endpoint falls back to S on both.
        now.k_reclaimable = None;
        assert_eq!(kernel_reclaimable_delta(&base, &now), -5);
        // Missing both sources at one endpoint produces no delta.
        now.s_reclaimable = None;
        assert_eq!(kernel_reclaimable_delta(&base, &now), 0);
        // Positive deltas preserve signs too.
        base.k_reclaimable = Some(80);
        now.k_reclaimable = Some(100);
        base.s_reclaimable = None;
        now.s_reclaimable = None;
        assert_eq!(kernel_reclaimable_delta(&base, &now), 20);
        base.active_file = Some(20);
        base.inactive_file = Some(30);
        now.active_file = Some(50);
        now.inactive_file = Some(40);
        assert_eq!(file_reclaimable_delta(&base, &now), 40);
    }

    #[test]
    fn negative_owner_slack_is_offset_by_reclaimable_eviction() {
        let marks = vec![
            Mark { name: "process_start", seq: 0, snap: snap(1000, 100, 100, 0, 0, 0), driver_free: None },
            Mark { name: "cuda_init", seq: 0, snap: snap(1000, 100, 100, 0, 0, 0), driver_free: Some(1000) },
        ];
        let records = vec![Record {
            ptr: 4,
            requested: 100,
            driver_delta: -60,
            backing: Backing::Map,
            owner: "qwen4 state",
            seq: 1,
            live: true,
        }];
        // Free drop 60 because 40 came from file cache; MemAvailable drops 100.
        let now = snap(900, 100, 60, 0, 0, 0);
        let rows = build_rows(&records, &marks, &[("qwen4 state", 100)], now, Some(940));
        let get = |name: &str| rows.iter().find(|r| r.0 == name).map(|r| r.1);
        assert_eq!(get("slack/qwen4 state"), Some(-40));
        assert_eq!(get("page_cache"), Some(-40));
        assert_eq!(get("untracked_driver"), Some(0));
        assert_eq!(get("unattributed"), Some(0));
    }

    #[test]
    fn pinned_pages_are_not_counted_as_host_anon_twice() {
        let marks = vec![
            Mark { name: "process_start", seq: 0, snap: snap(1000, 100, 0, 0, 0, 0), driver_free: None },
            Mark { name: "cuda_init", seq: 0, snap: snap(1000, 100, 0, 0, 0, 0), driver_free: Some(1000) },
        ];
        let records = vec![Record {
            ptr: 3,
            requested: 64,
            driver_delta: -64,
            backing: Backing::Pinned,
            owner: "logits staging",
            seq: 1,
            live: true,
        }];
        let now = snap(936, 100, 0, 0, 0, 0);
        let rows = build_rows(&records, &marks, &[("logits staging", 64)], now, Some(936));
        let get = |name: &str| rows.iter().find(|r| r.0 == name).map(|r| r.1);
        assert_eq!(get("host_anon"), Some(0));
        assert_eq!(get("requested/logits staging"), Some(64));
        assert_eq!(get("slack/logits staging"), Some(0));
        assert_eq!(get("unattributed"), Some(0));
    }
}
