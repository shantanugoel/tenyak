//! Server-wide metrics for `GET /metrics`, in the Prometheus text format.
//!
//! The names are vLLM's (`vllm:` prefix, a `model_name` label on every
//! sample), so dashboards and inference gateways built for vLLM read tenyak
//! unchanged.  The few metrics vLLM has no name for carry a `tenyak:` prefix.
//!
//! Everything is an atomic: the engine thread writes (the worker after each
//! step, a request's hooks when it finishes), HTTP threads read.  Histograms
//! have fixed buckets (vLLM's) and keep one counter per bucket; a scrape adds
//! them up, so `_count` always equals the `+Inf` bucket.

use std::fmt::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};

/// A histogram with fixed upper bounds.
pub struct Histogram {
    bounds: Vec<f64>,
    /// `bounds.len() + 1` counters: one per bound, then the overflow.
    counts: Vec<AtomicU64>,
    /// Sum of the observations, as `f64` bits.
    sum: AtomicU64,
}

impl Histogram {
    pub fn new(bounds: Vec<f64>) -> Self {
        debug_assert!(bounds.windows(2).all(|w| w[0] < w[1]));
        let counts = (0..=bounds.len()).map(|_| AtomicU64::new(0)).collect();
        Histogram { bounds, counts, sum: AtomicU64::new(0f64.to_bits()) }
    }

    pub fn observe(&self, v: f64) {
        if !v.is_finite() {
            return;
        }
        // first bound >= v: the `le` bucket v falls in
        let i = self.bounds.partition_point(|&b| b < v);
        self.counts[i].fetch_add(1, Ordering::Relaxed);
        let mut cur = self.sum.load(Ordering::Relaxed);
        loop {
            let next = (f64::from_bits(cur) + v).to_bits();
            match self.sum.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => break,
                Err(x) => cur = x,
            }
        }
    }

    /// `(cumulative count per bound, total count, sum)`.
    pub fn snapshot(&self) -> (Vec<u64>, u64, f64) {
        let mut cum = Vec::with_capacity(self.bounds.len());
        let mut n = 0u64;
        for (i, c) in self.counts.iter().enumerate() {
            n += c.load(Ordering::Relaxed);
            if i < self.bounds.len() {
                cum.push(n);
            }
        }
        (cum, n, f64::from_bits(self.sum.load(Ordering::Relaxed)))
    }
}

/// vLLM's buckets for time to first token.
const TTFT_BUCKETS: &[f64] = &[
    0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0, 160.0,
    640.0, 2560.0,
];
/// vLLM's buckets for inter-token latency.
const ITL_BUCKETS: &[f64] = &[
    0.01, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0,
];
/// vLLM's buckets for whole-request phases (end to end, queue, prefill, decode).
const REQUEST_BUCKETS: &[f64] = &[
    0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0, 240.0, 480.0, 960.0,
    1920.0, 7680.0,
];

/// 1, 2, 5, 10, 20, 50, ... up to `max` (vLLM's token-count buckets).
pub fn buckets_1_2_5(max: usize) -> Vec<f64> {
    let mut v = Vec::new();
    let mut scale = 1usize;
    'outer: loop {
        for m in [1, 2, 5] {
            let b = m * scale;
            if b > max {
                break 'outer;
            }
            v.push(b as f64);
        }
        scale *= 10;
    }
    v
}

/// How a request ended, as vLLM's `finished_reason` label says it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Stop = 0,
    Length = 1,
    /// Cancelled: the client went away, or a graceful shutdown's grace ran out.
    Abort = 2,
    /// A step failed under it.
    Error = 3,
    /// `--request-timeout` ran out (tenyak's label; vLLM has no timeout).
    Timeout = 4,
}

const OUTCOMES: [(&str, Outcome); 5] = [
    ("stop", Outcome::Stop),
    ("length", Outcome::Length),
    ("abort", Outcome::Abort),
    ("error", Outcome::Error),
    ("timeout", Outcome::Timeout),
];

/// Why a request was turned away before the engine took it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rejection {
    /// `--max-queue` requests were already waiting for a slot (429).
    QueueFull = 0,
    /// The server is shutting down (503).
    Draining = 1,
}

const REJECTIONS: [(&str, Rejection); 2] = [("queue_full", Rejection::QueueFull), ("draining", Rejection::Draining)];

/// A gauge holding an `f64`.
#[derive(Default)]
pub struct Gauge(AtomicU64);

impl Gauge {
    pub fn set(&self, v: f64) {
        self.0.store(v.to_bits(), Ordering::Relaxed);
    }
    pub fn get(&self) -> f64 {
        f64::from_bits(self.0.load(Ordering::Relaxed))
    }
}

/// Every metric `/metrics` exports.
pub struct Metrics {
    // ---- gauges (set by the worker after every step and command) ----------
    pub running: Gauge,
    pub waiting: Gauge,
    /// Sequence positions in use over `slots * max_len`; with a pooled KV
    /// cache, the pool's bytes held by running requests over its budget.
    pub kv_usage: Gauge,
    /// Pooled KV cache: bytes held by idle slots' cached state (released
    /// when room is needed) over the budget.
    pub kv_cached: Gauge,
    /// Pooled KV cache: running requests preempted, idle slots evicted.
    pub preemptions: AtomicU64,
    pub kv_evictions: AtomicU64,
    /// Prefix-cache snapshots held over the pool's capacity.
    pub snapshot_usage: Gauge,
    // ---- counters ---------------------------------------------------------
    /// Prompt tokens of every request (cached ones included), counted once
    /// its prefill is done (or it ended without one).
    pub prompt_tokens: AtomicU64,
    pub generation_tokens: AtomicU64,
    finished: [AtomicU64; 5],
    rejected: [AtomicU64; 2],
    /// Copied from the scheduler after every step.
    pub spec_drafts: AtomicU64,
    pub spec_draft_tokens: AtomicU64,
    pub spec_accepted: AtomicU64,
    /// Prompt tokens looked up in the prefix cache, and found (vLLM counts
    /// tokens, not requests).
    pub prefix_queries: AtomicU64,
    pub prefix_hits: AtomicU64,
    /// Prefix-cache hits whose state was copied from another slot.
    pub prefix_copies: AtomicU64,
    /// Admissions that discarded cached state a slot held (a shallower
    /// resume, a miss, an eviction) without the prefix store keeping it,
    /// and the tokens that went with them.
    pub prefix_discards: AtomicU64,
    pub prefix_lost_tokens: AtomicU64,
    /// Snapshots evicted from a full pool, reply snapshots taken, and hits
    /// that resumed from one.
    pub prefix_evictions: AtomicU64,
    pub prefix_reply_snapshots: AtomicU64,
    pub prefix_reply_hits: AtomicU64,
    /// The prefix store (`--prefix-cache-gb`): hits (requests) and the
    /// tokens they reused, slots stored, entries evicted; bytes held over
    /// its size, entries held.
    pub store_hits: AtomicU64,
    pub store_tokens: AtomicU64,
    pub store_saves: AtomicU64,
    pub store_evictions: AtomicU64,
    pub store_usage: Gauge,
    pub store_entries: Gauge,
    /// The O_DIRECT disk spill tier (`--prefix-store-dir`, issue #41).
    pub store_disk_hits: AtomicU64,
    pub store_disk_tokens: AtomicU64,
    pub store_disk_writes: AtomicU64,
    pub store_disk_evictions: AtomicU64,
    pub store_disk_corrupt: AtomicU64,
    pub store_disk_usage: Gauge,
    pub store_disk_entries: Gauge,
    // ---- CUDA graph cache (copied from the engine after every step) ----
    /// Target-model device passes by how they ran: `hit`, `capture`,
    /// `capture_failed`, `eager_miss`, `ungraphable`.
    pub graph_hits: AtomicU64,
    pub graph_captures: AtomicU64,
    pub graph_capture_failures: AtomicU64,
    pub graph_eager_misses: AtomicU64,
    pub graph_ungraphable: AtomicU64,
    /// Whole-cache flushes at the 64-graph limit, and the graphs they dropped.
    pub graph_flushes: AtomicU64,
    pub graph_evicted: AtomicU64,
    /// Graphs dropped because a buffer they address was reallocated.
    pub graph_invalidated: AtomicU64,
    /// Graphs held.
    pub graph_entries: Gauge,
    // ---- histograms -------------------------------------------------------
    pub ttft: Histogram,
    pub itl: Histogram,
    pub e2e: Histogram,
    pub queue: Histogram,
    pub prefill: Histogram,
    pub decode: Histogram,
    pub prompt_len: Histogram,
    pub gen_len: Histogram,
}

impl Metrics {
    /// `max_len`: the longest sequence, for the token-count buckets.
    pub fn new(max_len: usize) -> Self {
        Metrics {
            running: Gauge::default(),
            waiting: Gauge::default(),
            kv_usage: Gauge::default(),
            kv_cached: Gauge::default(),
            preemptions: AtomicU64::new(0),
            kv_evictions: AtomicU64::new(0),
            snapshot_usage: Gauge::default(),
            prompt_tokens: AtomicU64::new(0),
            generation_tokens: AtomicU64::new(0),
            finished: Default::default(),
            rejected: Default::default(),
            spec_drafts: AtomicU64::new(0),
            spec_draft_tokens: AtomicU64::new(0),
            spec_accepted: AtomicU64::new(0),
            prefix_queries: AtomicU64::new(0),
            prefix_hits: AtomicU64::new(0),
            prefix_copies: AtomicU64::new(0),
            prefix_discards: AtomicU64::new(0),
            prefix_evictions: AtomicU64::new(0),
            prefix_reply_snapshots: AtomicU64::new(0),
            prefix_reply_hits: AtomicU64::new(0),
            prefix_lost_tokens: AtomicU64::new(0),
            store_hits: AtomicU64::new(0),
            store_tokens: AtomicU64::new(0),
            store_saves: AtomicU64::new(0),
            store_evictions: AtomicU64::new(0),
            store_usage: Gauge::default(),
            store_entries: Gauge::default(),
            store_disk_hits: AtomicU64::new(0),
            store_disk_tokens: AtomicU64::new(0),
            store_disk_writes: AtomicU64::new(0),
            store_disk_evictions: AtomicU64::new(0),
            store_disk_corrupt: AtomicU64::new(0),
            store_disk_usage: Gauge::default(),
            store_disk_entries: Gauge::default(),
            graph_hits: AtomicU64::new(0),
            graph_captures: AtomicU64::new(0),
            graph_capture_failures: AtomicU64::new(0),
            graph_eager_misses: AtomicU64::new(0),
            graph_ungraphable: AtomicU64::new(0),
            graph_flushes: AtomicU64::new(0),
            graph_evicted: AtomicU64::new(0),
            graph_invalidated: AtomicU64::new(0),
            graph_entries: Gauge::default(),
            ttft: Histogram::new(TTFT_BUCKETS.to_vec()),
            itl: Histogram::new(ITL_BUCKETS.to_vec()),
            e2e: Histogram::new(REQUEST_BUCKETS.to_vec()),
            queue: Histogram::new(REQUEST_BUCKETS.to_vec()),
            prefill: Histogram::new(REQUEST_BUCKETS.to_vec()),
            decode: Histogram::new(REQUEST_BUCKETS.to_vec()),
            prompt_len: Histogram::new(buckets_1_2_5(max_len.max(1))),
            gen_len: Histogram::new(buckets_1_2_5(max_len.max(1))),
        }
    }

    pub fn finished(&self, o: Outcome) {
        self.finished[o as usize].fetch_add(1, Ordering::Relaxed);
    }

    pub fn finished_count(&self, o: Outcome) -> u64 {
        self.finished[o as usize].load(Ordering::Relaxed)
    }

    pub fn rejected(&self, r: Rejection) {
        self.rejected[r as usize].fetch_add(1, Ordering::Relaxed);
    }

    /// The whole exposition, every sample labelled with `model_name`.
    pub fn render(&self, model_name: &str) -> String {
        let label = format!("model_name=\"{}\"", escape_label(model_name));
        let mut out = String::with_capacity(16 * 1024);
        let ld = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64;

        gauge(&mut out, "vllm:num_requests_running", "Requests holding a slot (prefilling or decoding).", &label, self.running.get());
        gauge(&mut out, "vllm:num_requests_waiting", "Requests queued for a slot.", &label, self.waiting.get());
        gauge(
            &mut out,
            "vllm:kv_cache_usage_perc",
            "KV-cache usage: with --kv-cache-gb, the pool's bytes held by running requests over its budget; otherwise sequence positions held by running requests over slots x max_len. 1 means 100 percent.",
            &label,
            self.kv_usage.get(),
        );
        gauge(
            &mut out,
            "tenyak:kv_cache_cached_perc",
            "With --kv-cache-gb: the pool's bytes held by idle slots' prefix-cache state (released when room is needed) over its budget. 1 means 100 percent.",
            &label,
            self.kv_cached.get(),
        );
        counter(
            &mut out,
            "vllm:num_preemptions_total",
            "Running requests preempted to let others grow within the --kv-cache-gb budget (queued again, their KV recomputed).",
            &label,
            ld(&self.preemptions),
        );
        counter(
            &mut out,
            "tenyak:kv_cache_evictions_total",
            "Idle slots whose KV pages (and prefix-cache state) were released to make room in the --kv-cache-gb budget.",
            &label,
            ld(&self.kv_evictions),
        );
        gauge(
            &mut out,
            "tenyak:prefix_cache_snapshot_usage_perc",
            "Prefix-cache recurrent-state snapshots held over the pool's capacity. 1 means 100 percent.",
            &label,
            self.snapshot_usage.get(),
        );

        counter(&mut out, "vllm:prompt_tokens_total", "Prompt tokens processed, prefix-cache hits included.", &label, ld(&self.prompt_tokens));
        counter(&mut out, "vllm:generation_tokens_total", "Generated tokens.", &label, ld(&self.generation_tokens));
        header(&mut out, "vllm:request_success_total", "Finished requests, by finish reason.", "counter");
        for (name, o) in OUTCOMES {
            let _ = writeln!(out, "vllm:request_success_total{{{label},finished_reason=\"{name}\"}} {}", self.finished_count(o));
        }
        header(
            &mut out,
            "tenyak:request_rejected_total",
            "Requests turned away before reaching the engine: queue_full (429, --max-queue), draining (503, shutting down).",
            "counter",
        );
        for (name, r) in REJECTIONS {
            let _ = writeln!(out, "tenyak:request_rejected_total{{{label},reason=\"{name}\"}} {}", self.rejected[r as usize].load(Ordering::Relaxed));
        }
        counter(
            &mut out,
            "vllm:spec_decode_num_drafts_total",
            "Speculative draft proposals (one per request per step that verified a draft).",
            &label,
            ld(&self.spec_drafts),
        );
        counter(&mut out, "vllm:spec_decode_num_draft_tokens_total", "Draft tokens verified.", &label, ld(&self.spec_draft_tokens));
        counter(&mut out, "vllm:spec_decode_num_accepted_tokens_total", "Draft tokens accepted.", &label, ld(&self.spec_accepted));
        header(
            &mut out,
            "tenyak:graph_steps_total",
            "Target-model device passes by how they ran: hit (a cached CUDA graph replayed), capture (captured, then replayed), capture_failed (capture failed, ran eagerly), eager_miss (graphable but not cached: first sighting, capture deferred while weights warm or the coded copy packs, or a key whose capture failed), ungraphable (more rows than TENYAK_CHECK=graph-max-t, images, trace/profile modes).",
            "counter",
        );
        for (name, a) in [
            ("hit", &self.graph_hits),
            ("capture", &self.graph_captures),
            ("capture_failed", &self.graph_capture_failures),
            ("eager_miss", &self.graph_eager_misses),
            ("ungraphable", &self.graph_ungraphable),
        ] {
            let _ = writeln!(out, "tenyak:graph_steps_total{{{label},outcome=\"{name}\"}} {}", a.load(Ordering::Relaxed));
        }
        counter(
            &mut out,
            "tenyak:graph_cache_flushes_total",
            "Whole-cache flushes at the 64-graph limit.",
            &label,
            ld(&self.graph_flushes),
        );
        counter(
            &mut out,
            "tenyak:graph_cache_evicted_total",
            "CUDA graphs dropped by those flushes.",
            &label,
            ld(&self.graph_evicted),
        );
        counter(
            &mut out,
            "tenyak:graph_cache_invalidated_total",
            "CUDA graphs dropped because a buffer they address was reallocated (vision, image rotary pool, speculative record or snapshot buffers, a drafter change).",
            &label,
            ld(&self.graph_invalidated),
        );
        gauge(&mut out, "tenyak:graph_cache_entries", "CUDA graphs held.", &label, self.graph_entries.get());
        counter(
            &mut out,
            "vllm:prefix_cache_queries_total",
            "Prompt tokens looked up in the prefix cache.",
            &label,
            ld(&self.prefix_queries),
        );
        counter(&mut out, "vllm:prefix_cache_hits_total", "Prompt tokens reused from the prefix cache.", &label, ld(&self.prefix_hits));
        counter(
            &mut out,
            "tenyak:prefix_cache_copies_total",
            "Prefix-cache hits whose state was copied from another slot (requests).",
            &label,
            ld(&self.prefix_copies),
        );
        counter(
            &mut out,
            "tenyak:prefix_cache_discards_total",
            "Admissions that discarded cached state a slot held (a shallower resume, a miss, an eviction) that no prefix store kept.",
            &label,
            ld(&self.prefix_discards),
        );
        counter(
            &mut out,
            "tenyak:prefix_cache_lost_tokens_total",
            "Cached prompt tokens discarded with those states.",
            &label,
            ld(&self.prefix_lost_tokens),
        );
        counter(
            &mut out,
            "tenyak:prefix_cache_evictions_total",
            "Snapshots evicted from a full pool to make room for another.",
            &label,
            ld(&self.prefix_evictions),
        );
        counter(
            &mut out,
            "tenyak:prefix_cache_reply_snapshots_total",
            "Reply snapshots taken (--prefix-reply-every): a decoding request's live end.",
            &label,
            ld(&self.prefix_reply_snapshots),
        );
        counter(
            &mut out,
            "tenyak:prefix_cache_reply_hits_total",
            "Prefix-cache hits that resumed from a reply snapshot (requests).",
            &label,
            ld(&self.prefix_reply_hits),
        );
        counter(
            &mut out,
            "tenyak:prefix_store_hits_total",
            "Prefix-cache hits resumed from the prefix store (--prefix-cache-gb), requests.",
            &label,
            ld(&self.store_hits),
        );
        counter(
            &mut out,
            "tenyak:prefix_store_hit_tokens_total",
            "Prompt tokens reused from the prefix store (included in vllm:prefix_cache_hits_total).",
            &label,
            ld(&self.store_tokens),
        );
        counter(
            &mut out,
            "tenyak:prefix_store_saves_total",
            "Idle slots copied into the prefix store before losing their cached state.",
            &label,
            ld(&self.store_saves),
        );
        counter(
            &mut out,
            "tenyak:prefix_store_evictions_total",
            "Prefix-store entries evicted to make room.",
            &label,
            ld(&self.store_evictions),
        );
        gauge(
            &mut out,
            "tenyak:prefix_store_usage_perc",
            "Prefix-store bytes held over its size (--prefix-cache-gb). 1 means 100 percent.",
            &label,
            self.store_usage.get(),
        );
        gauge(&mut out, "tenyak:prefix_store_entries", "Prefixes held in the prefix store.", &label, self.store_entries.get());
        counter(
            &mut out,
            "tenyak:prefix_store_disk_hits_total",
            "Prefix-cache hits restored from the O_DIRECT disk spill tier (--prefix-store-dir).",
            &label,
            ld(&self.store_disk_hits),
        );
        counter(
            &mut out,
            "tenyak:prefix_store_disk_hit_tokens_total",
            "Prompt tokens restored from the O_DIRECT disk spill tier.",
            &label,
            ld(&self.store_disk_tokens),
        );
        counter(
            &mut out,
            "tenyak:prefix_store_disk_writes_total",
            "Prefix entries written to the O_DIRECT disk spill tier.",
            &label,
            ld(&self.store_disk_writes),
        );
        counter(
            &mut out,
            "tenyak:prefix_store_disk_evictions_total",
            "Disk spill tier entries evicted to stay within --prefix-store-gb.",
            &label,
            ld(&self.store_disk_evictions),
        );
        counter(
            &mut out,
            "tenyak:prefix_store_disk_corrupt_total",
            "Torn or checksum-failed disk spill tier entries dropped.",
            &label,
            ld(&self.store_disk_corrupt),
        );
        gauge(
            &mut out,
            "tenyak:prefix_store_disk_usage_perc",
            "Disk spill tier bytes held over --prefix-store-gb. 1 means 100 percent.",
            &label,
            self.store_disk_usage.get(),
        );
        gauge(
            &mut out,
            "tenyak:prefix_store_disk_entries",
            "Prefixes held in the O_DIRECT disk spill tier.",
            &label,
            self.store_disk_entries.get(),
        );

        histogram(&mut out, "vllm:time_to_first_token_seconds", "Time from arrival to the first token.", &label, &self.ttft);
        histogram(&mut out, "vllm:inter_token_latency_seconds", "Time between a request's successive steps that emitted tokens.", &label, &self.itl);
        histogram(
            &mut out,
            "vllm:time_per_output_token_seconds",
            "The same as vllm:inter_token_latency_seconds (vLLM's older name).",
            &label,
            &self.itl,
        );
        histogram(&mut out, "vllm:e2e_request_latency_seconds", "Time from arrival to the last token.", &label, &self.e2e);
        histogram(&mut out, "vllm:request_queue_time_seconds", "Time a request waited for a slot.", &label, &self.queue);
        histogram(&mut out, "vllm:request_prefill_time_seconds", "Time from getting a slot to the first token.", &label, &self.prefill);
        histogram(&mut out, "vllm:request_decode_time_seconds", "Time from the first token to the last.", &label, &self.decode);
        histogram(&mut out, "vllm:request_prompt_tokens", "Prompt length of finished requests, in tokens.", &label, &self.prompt_len);
        histogram(&mut out, "vllm:request_generation_tokens", "Generated tokens of finished requests.", &label, &self.gen_len);
        out
    }
}

fn header(out: &mut String, name: &str, help: &str, kind: &str) {
    let _ = writeln!(out, "# HELP {name} {}", escape_help(help));
    let _ = writeln!(out, "# TYPE {name} {kind}");
}

fn gauge(out: &mut String, name: &str, help: &str, label: &str, v: f64) {
    header(out, name, help, "gauge");
    let _ = writeln!(out, "{name}{{{label}}} {}", num(v));
}

fn counter(out: &mut String, name: &str, help: &str, label: &str, v: f64) {
    header(out, name, help, "counter");
    let _ = writeln!(out, "{name}{{{label}}} {}", num(v));
}

fn histogram(out: &mut String, name: &str, help: &str, label: &str, h: &Histogram) {
    header(out, name, help, "histogram");
    let (cum, n, sum) = h.snapshot();
    for (b, c) in h.bounds.iter().zip(cum) {
        let _ = writeln!(out, "{name}_bucket{{{label},le=\"{}\"}} {c}", num(*b));
    }
    let _ = writeln!(out, "{name}_bucket{{{label},le=\"+Inf\"}} {n}");
    let _ = writeln!(out, "{name}_sum{{{label}}} {}", num(sum));
    let _ = writeln!(out, "{name}_count{{{label}}} {n}");
}

/// A sample value: Rust's shortest round-trip decimal (`1`, `0.025`), which
/// never uses an exponent and is a valid Go float.
fn num(v: f64) -> String {
    if v.is_finite() {
        format!("{v}")
    } else if v.is_nan() {
        "NaN".into()
    } else if v > 0.0 {
        "+Inf".into()
    } else {
        "-Inf".into()
    }
}

fn escape_label(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

fn escape_help(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\n', "\\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// A strict reader of the text format as this module writes it: every
    /// family has HELP then TYPE before its samples, names and labels are
    /// well formed, every sample belongs to the family just declared, values
    /// parse, and histograms are cumulative with `+Inf == _count`.
    fn parse(text: &str) -> Result<HashMap<String, f64>, String> {
        let name_ok = |n: &str| {
            let mut c = n.chars();
            c.next().is_some_and(|f| f.is_ascii_alphabetic() || f == '_' || f == ':')
                && c.all(|x| x.is_ascii_alphanumeric() || x == '_' || x == ':')
        };
        let mut samples = HashMap::new();
        let mut family: Option<(String, String)> = None;
        let mut help: Option<String> = None;
        let mut seen = std::collections::HashSet::new();
        let mut last_bucket: Option<(String, f64, f64)> = None;
        if !text.ends_with('\n') {
            return Err("no trailing newline".into());
        }
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("# HELP ") {
                let name = rest.split(' ').next().unwrap_or("");
                if !name_ok(name) || !seen.insert(name.to_string()) {
                    return Err(format!("bad or repeated HELP: {line}"));
                }
                help = Some(name.to_string());
                continue;
            }
            if let Some(rest) = line.strip_prefix("# TYPE ") {
                let mut it = rest.split(' ');
                let (name, kind) = (it.next().unwrap_or(""), it.next().unwrap_or(""));
                if help.as_deref() != Some(name) || !["counter", "gauge", "histogram"].contains(&kind) || it.next().is_some() {
                    return Err(format!("TYPE without its HELP, or unknown type: {line}"));
                }
                family = Some((name.to_string(), kind.to_string()));
                last_bucket = None;
                continue;
            }
            if line.starts_with('#') || line.is_empty() {
                return Err(format!("unexpected line: {line:?}"));
            }
            let (fam, kind) = family.clone().ok_or("sample before any TYPE")?;
            let open = line.find('{').ok_or(format!("no labels: {line}"))?;
            let close = line.rfind('}').ok_or(format!("unclosed labels: {line}"))?;
            let name = &line[..open];
            let value: f64 = match line[close + 1..].strip_prefix(' ').ok_or(format!("no value: {line}"))? {
                "+Inf" => f64::INFINITY,
                v => v.parse().map_err(|_| format!("bad value: {line}"))?,
            };
            let ok_name = match kind.as_str() {
                "histogram" => [format!("{fam}_bucket"), format!("{fam}_sum"), format!("{fam}_count")].contains(&name.to_string()),
                _ => name == fam,
            };
            if !ok_name || !name_ok(name) {
                return Err(format!("sample {name} outside its family {fam}"));
            }
            let labels = &line[open + 1..close];
            let mut le = None;
            let mut has_model = false;
            let mut rest = labels;
            while !rest.is_empty() {
                let eq = rest.find("=\"").ok_or(format!("bad label: {line}"))?;
                let key = &rest[..eq];
                if !name_ok(key) || key.contains(':') {
                    return Err(format!("bad label name {key}"));
                }
                let mut end = eq + 2;
                let b = rest.as_bytes();
                while end < b.len() && b[end] != b'"' {
                    end += if b[end] == b'\\' { 2 } else { 1 };
                }
                let val = &rest[eq + 2..end];
                if key == "le" {
                    le = Some(if val == "+Inf" { f64::INFINITY } else { val.parse::<f64>().map_err(|_| format!("bad le {val}"))? });
                }
                has_model |= key == "model_name";
                rest = &rest[(end + 1).min(rest.len())..];
                rest = rest.strip_prefix(',').unwrap_or(rest);
            }
            if !has_model {
                return Err(format!("no model_name label: {line}"));
            }
            if name.ends_with("_bucket") {
                let le = le.ok_or("bucket without le")?;
                if let Some((f, l0, c0)) = &last_bucket {
                    if *f == fam && (le <= *l0 || value < *c0) {
                        return Err(format!("buckets not increasing: {line}"));
                    }
                }
                last_bucket = Some((fam.clone(), le, value));
            }
            if name.ends_with("_count") && kind == "histogram" {
                let inf = last_bucket.as_ref().filter(|b| b.1.is_infinite()).map(|b| b.2);
                if inf != Some(value) {
                    return Err(format!("{name} {value} != +Inf bucket {inf:?}"));
                }
            }
            if samples.insert(line[..close + 1].to_string(), value).is_some() {
                return Err(format!("duplicate sample: {line}"));
            }
        }
        Ok(samples)
    }

    #[test]
    fn buckets_are_vllms() {
        assert_eq!(buckets_1_2_5(100), vec![1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]);
        assert_eq!(buckets_1_2_5(4096).last(), Some(&2000.0));
    }

    #[test]
    fn histogram_buckets_are_le_and_cumulative() {
        let h = Histogram::new(vec![1.0, 2.0, 5.0]);
        for v in [0.5, 1.0, 1.5, 5.0, 7.0, f64::NAN] {
            h.observe(v);
        }
        let (cum, n, sum) = h.snapshot();
        assert_eq!(cum, vec![2, 3, 4]);
        assert_eq!(n, 5);
        assert_eq!(sum, 15.0);
    }

    #[test]
    fn exposition_is_well_formed() {
        let m = Metrics::new(4096);
        m.running.set(2.0);
        m.kv_usage.set(0.125);
        m.prompt_tokens.store(1234, Ordering::Relaxed);
        m.finished(Outcome::Stop);
        m.finished(Outcome::Abort);
        m.finished(Outcome::Timeout);
        m.rejected(Rejection::QueueFull);
        m.ttft.observe(0.03);
        m.itl.observe(100.0);
        m.prompt_len.observe(70.0);
        m.graph_hits.store(11, Ordering::Relaxed);
        m.graph_captures.store(12, Ordering::Relaxed);
        m.graph_capture_failures.store(13, Ordering::Relaxed);
        m.graph_eager_misses.store(14, Ordering::Relaxed);
        m.graph_ungraphable.store(15, Ordering::Relaxed);
        m.graph_flushes.store(16, Ordering::Relaxed);
        m.graph_evicted.store(17, Ordering::Relaxed);
        m.graph_invalidated.store(18, Ordering::Relaxed);
        m.graph_entries.set(19.0);
        let text = m.render("odd \"model\"\\name\n");
        let s = parse(&text).unwrap_or_else(|e| panic!("{e}\n{text}"));
        let key = |k: &str| s.iter().find(|(n, _)| n.starts_with(k)).map(|(_, v)| *v);
        assert_eq!(key("vllm:num_requests_running{"), Some(2.0));
        assert_eq!(key("vllm:kv_cache_usage_perc{"), Some(0.125));
        assert_eq!(key("vllm:prompt_tokens_total{"), Some(1234.0));
        assert!(s.iter().any(|(n, v)| n.contains("finished_reason=\"abort\"") && *v == 1.0));
        assert!(s.iter().any(|(n, v)| n.contains("finished_reason=\"timeout\"") && *v == 1.0));
        assert!(s.iter().any(|(n, v)| n.starts_with("tenyak:request_rejected_total") && n.contains("reason=\"queue_full\"") && *v == 1.0));
        assert!(s.iter().any(|(n, v)| n.starts_with("tenyak:request_rejected_total") && n.contains("reason=\"draining\"") && *v == 0.0));
        assert!(s.iter().any(|(n, v)| n.starts_with("vllm:time_to_first_token_seconds_bucket") && n.contains("le=\"0.04\"") && *v == 1.0));
        assert!(s.iter().any(|(n, v)| n.starts_with("vllm:time_to_first_token_seconds_bucket") && n.contains("le=\"0.02\"") && *v == 0.0));
        assert!(s.iter().any(|(n, v)| n.starts_with("vllm:inter_token_latency_seconds_bucket") && n.contains("+Inf") && *v == 1.0));
        assert!(text.contains("model_name=\"odd \\\"model\\\"\\\\name\\n\""));
        // the graph cache: one family, five outcome labels, three counters and a gauge
        for (outcome, v) in [("hit", 11.0), ("capture", 12.0), ("capture_failed", 13.0), ("eager_miss", 14.0), ("ungraphable", 15.0)] {
            let sample = format!("tenyak:graph_steps_total{{model_name=\"odd \\\"model\\\"\\\\name\\n\",outcome=\"{outcome}\"}}");
            assert_eq!(s.get(&sample), Some(&v), "{sample}\n{text}");
        }
        assert_eq!(key("tenyak:graph_cache_flushes_total{"), Some(16.0));
        assert_eq!(key("tenyak:graph_cache_evicted_total{"), Some(17.0));
        assert_eq!(key("tenyak:graph_cache_invalidated_total{"), Some(18.0));
        assert_eq!(key("tenyak:graph_cache_entries{"), Some(19.0));
    }

    #[test]
    fn the_format_check_rejects_broken_expositions() {
        // negative controls for `parse`: each mutation must be caught
        let good = Metrics::new(64).render("m");
        assert!(parse(&good).is_ok());
        let bad = [
            good.replacen("# TYPE vllm:num_requests_running gauge\n", "", 1),
            good.replacen("{model_name=\"m\"} ", "{} ", 1),
            good.replacen("le=\"0.01\"} 0", "le=\"0.01\"} 7", 1),
            good.replacen("vllm:generation_tokens_total{", "vllm:generation_tokens{", 1),
            good.replacen(" 0\n", " zero\n", 1),
            good.trim_end().to_string(),
        ];
        for (i, b) in bad.iter().enumerate() {
            assert_ne!(&good, b, "mutation {i} changed nothing");
            assert!(parse(b).is_err(), "mutation {i} was accepted");
        }
    }
}
