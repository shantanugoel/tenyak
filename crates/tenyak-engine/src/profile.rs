//! Where a forward call's wall time goes, by stage.
//!
//! Enabled by `TENYAK_DEBUG=profile`.  Unlike the `TENYAK_DEBUG=trace` path this never
//! synchronises the CUDA stream, so it can be left on inside a benchmark: the
//! boundaries it measures are host-side (a gather, a blocking copy, a launch
//! sequence) and the stages still sum to the wall time of the call.
//!
//! The reason it exists: long-context prefill has two candidate bottlenecks
//! that look identical from the outside — random n-gram row reads out of the
//! 38 GiB page cache, and the QSA indexer's O(chunk x context) group scoring.
//! Both grow with context and both are invisible in a single end-to-end number.
//! This splits them.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use knobs::Ns;

/// The stages a forward call is split into.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Stage {
    /// Hashing token ids to n-gram row ids.
    NgramHash,
    /// Reading the n-gram rows out of the page cache.
    NgramGather,
    /// Copying the gathered rows to the device.
    NgramUpload,
    /// First-touch promotion of a weight tensor into device memory.
    WeightPromote,
    /// The QSA indexer: pooling, group scoring and top-k selection.
    Indexer,
    /// Sparse attention over the selected positions.
    QsaAttention,
    /// Gated DeltaNet (recurrent or chunked).
    DeltaNet,
    /// The MoE router plus grouped expert GEMMs.
    Moe,
    /// The hyper-connection mix: grouped RMSNorm, the down/up low-rank
    /// projections, and the stream reduction.  Two per layer.
    HyperConn,
    /// The per-stream injection that writes a block's output back.
    HcPost,
    /// The final `lm_head` projection to the 248320-token vocabulary.
    LmHead,
    /// Everything else: the attention/DeltaNet projections and norms that sit
    /// before the first named stage of a block.
    Other,
}

impl Stage {
    pub const ALL: [Stage; 12] = [
        Stage::NgramHash,
        Stage::NgramGather,
        Stage::NgramUpload,
        Stage::WeightPromote,
        Stage::Indexer,
        Stage::QsaAttention,
        Stage::DeltaNet,
        Stage::Moe,
        Stage::HyperConn,
        Stage::HcPost,
        Stage::LmHead,
        Stage::Other,
    ];

    fn idx(self) -> usize {
        match self {
            Stage::NgramHash => 0,
            Stage::NgramGather => 1,
            Stage::NgramUpload => 2,
            Stage::WeightPromote => 3,
            Stage::Indexer => 4,
            Stage::QsaAttention => 5,
            Stage::DeltaNet => 6,
            Stage::Moe => 7,
            Stage::HyperConn => 8,
            Stage::HcPost => 9,
            Stage::LmHead => 10,
            Stage::Other => 11,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Stage::NgramHash => "ngram hash",
            Stage::NgramGather => "ngram gather",
            Stage::NgramUpload => "ngram upload",
            Stage::WeightPromote => "weight promote",
            Stage::Indexer => "qsa indexer",
            Stage::QsaAttention => "qsa attention",
            Stage::DeltaNet => "deltanet",
            Stage::Moe => "moe",
            Stage::HyperConn => "hyper-conn",
            Stage::HcPost => "hc-post",
            Stage::LmHead => "lm_head",
            Stage::Other => "other",
        }
    }
}

/// Nanoseconds accumulated per stage, plus the call count.
#[derive(Debug, Default)]
pub struct Profile {
    ns: [AtomicU64; 12],
    calls: AtomicU64,
    /// Wall time of every profiled call, so the report can show how much of a
    /// call was *not* attributed to a named stage.
    total_ns: AtomicU64,
}

impl Profile {
    #[inline]
    pub fn add(&self, stage: Stage, dt: Duration) {
        self.ns[stage.idx()].fetch_add(dt.as_nanos() as u64, Ordering::Relaxed);
    }

    #[inline]
    pub fn add_total(&self, dt: Duration) {
        self.total_ns.fetch_add(dt.as_nanos() as u64, Ordering::Relaxed);
    }

    #[inline]
    pub fn count(&self) {
        self.calls.fetch_add(1, Ordering::Relaxed);
    }

    pub fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }

    pub fn seconds(&self, stage: Stage) -> f64 {
        self.ns[stage.idx()].load(Ordering::Relaxed) as f64 / 1e9
    }

    pub fn total(&self) -> f64 {
        (0..12).map(|i| self.ns[i].load(Ordering::Relaxed) as f64).sum::<f64>() / 1e9
    }

    /// Wall time of every profiled call, in seconds.
    pub fn wall(&self) -> f64 {
        self.total_ns.load(Ordering::Relaxed) as f64 / 1e9
    }

    /// Zero every counter, so a benchmark can profile one pass in isolation.
    pub fn reset(&self) {
        for a in &self.ns {
            a.store(0, Ordering::Relaxed);
        }
        self.calls.store(0, Ordering::Relaxed);
        self.total_ns.store(0, Ordering::Relaxed);
    }

    /// A table of stage, seconds, share of call wall time, and ms per call.
    ///
    /// `unattributed` is the part of the call wall time that no named stage
    /// claimed: norms, hyper-connections, projections, lm_head, and the host
    /// overhead of launching them.  In GPU-profiling mode it is the honest
    /// remainder; without a stream sync it is meaningless, because the host
    /// returns long before the GPU has finished.
    pub fn report(&self) -> String {
        let wall = self.wall();
        let denom = if wall > 0.0 { wall } else { self.total().max(1e-12) };
        let calls = self.calls().max(1) as f64;
        let mut rows: Vec<(f64, &'static str)> = (0..12)
            .map(|i| {
                let s = self.ns[i].load(Ordering::Relaxed) as f64 / 1e9;
                (s, Stage::ALL[i].name())
            })
            .collect();
        rows.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let mut out = format!(
            "{:>18}  {:>10}  {:>7}  {:>10}\n",
            "stage", "seconds", "share", "ms/call"
        );
        for (s, name) in rows {
            if s <= 0.0 {
                continue;
            }
            out.push_str(&format!(
                "{:>18}  {:>10.3}  {:>6.1}%  {:>10.3}\n",
                name,
                s,
                100.0 * s / denom,
                s * 1e3 / calls
            ));
        }
        let attributed = self.total();
        if wall > 0.0 {
            let un = (wall - attributed).max(0.0);
            out.push_str(&format!(
                "{:>18}  {:>10.3}  {:>6.1}%  {:>10.3}\n",
                "unattributed",
                un,
                100.0 * un / denom,
                un * 1e3 / calls
            ));
            out.push_str(&format!(
                "{:>18}  {:>10.3}  {:>6.1}%  {:>10.3}   ({} calls)\n",
                "WALL",
                wall,
                100.0,
                wall * 1e3 / calls,
                self.calls()
            ));
        } else {
            out.push_str(&format!(
                "{:>18}  {:>10.3}  {:>6.1}%  {:>10.3}   ({} calls, host-side only)\n",
                "TOTAL",
                attributed,
                100.0,
                attributed * 1e3 / calls,
                self.calls()
            ));
        }
        out
    }
}

/// Engine-load trace: with `TENYAK_DEBUG=load-trace`, print the time since the
/// first mark and since the previous one at each stage of `Engine` startup
/// (store open / holder import, weight resolution and repacks, workspace,
/// state, drafter, ...).  Off, it costs one atomic load.
pub fn load_mark(what: &str) {
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;
    static ON: OnceLock<bool> = OnceLock::new();
    static T: Mutex<Option<(Instant, Instant)>> = Mutex::new(None);
    if !*ON.get_or_init(|| knobs::ns::flag(Ns::Debug, "load-trace")) {
        return;
    }
    let now = Instant::now();
    let mut t = T.lock().unwrap_or_else(|e| e.into_inner());
    let (t0, prev) = t.get_or_insert((now, now));
    eprintln!(
        "[load] {:>8.1} ms  (+{:>7.1} ms)  {what}",
        now.duration_since(*t0).as_secs_f64() * 1e3,
        now.duration_since(*prev).as_secs_f64() * 1e3
    );
    *prev = now;
}
