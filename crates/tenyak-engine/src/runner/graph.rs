//! The one CUDA-graph capture/replay driver (#115): the cache key and counters, the
//! cache's housekeeping and [`Runtime::graph_pass`], which every runner's forward goes
//! through.  A runner supplies its key, its own exclusions, `capture_ready` and the pass.

use super::Runtime;

/// What a captured device pass depends on besides device memory: every kernel
/// argument and launch shape is a function of these (token ids, positions,
/// slots, row indices and group starts are uploaded to fixed device buffers
/// before the launch). The audit of both `device_pass` bodies and their helpers
/// found only the group count and Qwen4's recurrent-vs-chunked DeltaNet branch
/// derived from the individual group lengths; per-group lengths themselves are
/// device inputs.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) struct GraphKey {
    pub t: usize,
    /// NemoChonk indexer launch extent, bucketed by visible context.
    pub context_bucket: usize,
    /// Number of sequence groups in the batch (Qwen4 `groups.len()`; Inkling2
    /// does not pass groups to `device_pass` and keys 0).
    pub ngroups: usize,
    /// Whether any group needs Qwen4's chunked DeltaNet kernel (a segment longer
    /// than [`crate::ROW_INVARIANT_MAX_T`]); always false on Inkling2.
    pub gdn_chunked: bool,
    pub nrows: usize,
    /// Whether the pass records its stateful inputs (a speculative verify).
    pub rec: bool,
    /// Whether the rotary rows come from `rope_pos` (M-RoPE after an image)
    /// rather than the positions: the kernels are given a different pointer.
    pub mrope: bool,
}

/// What the CUDA-graph cache has done since the engine was built.  Host-side
/// integer counters, bumped at the cache's existing branch points; never reset.
/// Every target-model device pass counts in exactly one of the first five
/// (drafter passes are never graphed and are not counted).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GraphStats {
    /// A cached graph was replayed.
    pub hits: u64,
    /// The pass was captured into a new graph, then replayed.
    pub captures: u64,
    /// Capture was attempted and failed: the pass ran eagerly and its key is not tried again.
    pub capture_failures: u64,
    /// Graphable but not cached: a first sighting, capture deferred (weights warming / not
    /// resident / coded copy not settled), or a key whose capture failed.  Ran eagerly.
    pub misses_eager: u64,
    /// Not graphable (more rows than `TENYAK_CHECK=graph-max-t`, images, trace / capture / GPU-profile
    /// modes, truncated layers, injection).  Ran eagerly.
    pub eager_steps_ungraphable: u64,
    /// Whole-cache flushes at the 64-graph limit, and the graphs they dropped.
    pub flushes: u64,
    pub evicted_entries: u64,
    /// Graphs dropped because a buffer they address was reallocated or the config changed.
    pub invalidated_entries: u64,
}

impl GraphStats {
    /// Device passes counted (the first five fields).
    pub fn steps(&self) -> u64 {
        self.hits
            + self.captures
            + self.capture_failures
            + self.misses_eager
            + self.eager_steps_ungraphable
    }

    /// Field-wise `self - base` (saturating), for one pass of a benchmark.
    pub fn since(&self, base: &GraphStats) -> GraphStats {
        let sub = |a: u64, b: u64| a.saturating_sub(b);
        GraphStats {
            hits: sub(self.hits, base.hits),
            captures: sub(self.captures, base.captures),
            capture_failures: sub(self.capture_failures, base.capture_failures),
            misses_eager: sub(self.misses_eager, base.misses_eager),
            eager_steps_ungraphable: sub(self.eager_steps_ungraphable, base.eager_steps_ungraphable),
            flushes: sub(self.flushes, base.flushes),
            evicted_entries: sub(self.evicted_entries, base.evicted_entries),
            invalidated_entries: sub(self.invalidated_entries, base.invalidated_entries),
        }
    }

    /// Whether graphs held went from `before` to `after` as these counts say:
    /// `after == before + captures - evicted_entries - invalidated_entries`.
    pub fn explains(&self, before: usize, after: usize) -> bool {
        let held = before as i128 + self.captures as i128
            - self.evicted_entries as i128
            - self.invalidated_entries as i128;
        held == after as i128
    }
}

impl std::fmt::Display for GraphStats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "hit {}, capture {}, capture_failed {}, eager_miss {}, ungraphable {} ({} passes); \
             flushes {} (evicted {}), invalidated {}",
            self.hits,
            self.captures,
            self.capture_failures,
            self.misses_eager,
            self.eager_steps_ungraphable,
            self.steps(),
            self.flushes,
            self.evicted_entries,
            self.invalidated_entries
        )
    }
}

/// What [`Runtime::graph_pass`] does with one device pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GraphStep {
    /// A cached graph is replayed.
    Replay,
    /// The pass is captured into a new graph, then replayed.
    Capture,
    /// Graphable, but neither cached nor captured: it runs eagerly.
    Miss,
    /// Not graphable: it runs eagerly.
    Ungraphable,
}

/// The cache decision.  `ready` (residency, warming, the runner's own `capture_ready`) is
/// asked only when a capture would follow.
pub(crate) fn graph_step(
    graphable: bool,
    cached: bool,
    failed: bool,
    seen: u32,
    ready: impl FnOnce() -> bool,
) -> GraphStep {
    if !graphable {
        GraphStep::Ungraphable
    } else if cached {
        GraphStep::Replay
    } else if !failed && seen >= 1 && ready() {
        GraphStep::Capture
    } else {
        GraphStep::Miss
    }
}

/// How [`Runtime::graph_pass`] ran the pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PassRun {
    /// A graph did the launches (replayed, or captured and then replayed).
    Replayed,
    /// The launches ran eagerly; `stopped` is the pass's own early stop.
    Eager { stopped: bool },
}

impl Runtime {
    /// Make room for one more graph: at the 64-graph limit the whole cache is flushed
    /// (the policy #111 / #115 own changing).
    pub(crate) fn graph_make_room(&mut self) {
        if self.graphs.len() >= 64 {
            self.graph_stats.flushes += 1;
            self.graph_stats.evicted_entries += self.graphs.len() as u64;
            self.graphs.clear();
        }
    }

    /// Drop every graph: the config changed, or a buffer they address was reallocated.
    pub(crate) fn drop_graphs(&mut self) {
        self.graph_stats.invalidated_entries += self.graphs.len() as u64;
        self.graphs.clear();
    }

    /// Drop the graphs that record their stateful inputs: the buffer they write into is gone.
    pub(crate) fn drop_recording_graphs(&mut self) {
        let n = self.graphs.len();
        self.graphs.retain(|k, _| !k.rec);
        self.graph_stats.invalidated_entries += (n - self.graphs.len()) as u64;
    }

    /// The exclusions every model shares: graphs cover this row count, and the capture,
    /// trace and GPU-profile modes are off.
    pub(crate) fn graph_allowed(&self, t: usize) -> bool {
        self.graph_max_t > 0 && t <= self.graph_max_t && !self.capture && !self.trace && !self.gpuprof
    }

    /// Run one target-model device pass through the graph cache.  `pass` queues everything
    /// the call puts on the stream and returns `true` when it stopped early; it is captured
    /// on its key's second sighting and replayed from then on.  The runner supplies `key`,
    /// its own exclusions (`model_graphable`) and `capture_ready`: false while a capture
    /// would keep launches that are about to change (residency and warming are checked
    /// here).  `arch` only names the runner in the capture-failure message.
    pub(crate) fn graph_pass(
        &mut self,
        arch: &'static str,
        key: GraphKey,
        model_graphable: bool,
        capture_ready: bool,
        mut pass: impl FnMut(&mut Runtime) -> Result<bool, String>,
    ) -> Result<PassRun, String> {
        let t = key.t;
        let graphable = self.graph_allowed(t) && model_graphable;
        // A replay costs one lookup; the other two maps are asked only where they decide.
        let cached = if graphable { self.graphs.get(&key) } else { None };
        let miss = graphable && cached.is_none();
        let step = graph_step(
            graphable,
            cached.is_some(),
            miss && self.graph_failed.contains(&key),
            if miss { self.graph_seen.get(&key).copied().unwrap_or(0) } else { 0 },
            || !self.store.warming() && self.store.all_resident() && capture_ready,
        );
        let mut done = false;
        match step {
            GraphStep::Replay => {
                let g = cached.expect("a replay has its graph");
                g.launch(&self.stream).map_err(|e| format!("graph launch: {e}"))?;
                done = true;
                self.graph_stats.hits += 1;
            }
            GraphStep::Capture => {
                self.stream.begin_capture().map_err(|e| format!("graph begin: {e}"))?;
                let r = pass(self);
                match (r, self.stream.end_capture()) {
                    (Ok(_), Ok(g)) => {
                        self.graph_make_room();
                        g.launch(&self.stream).map_err(|e| format!("graph launch: {e}"))?;
                        self.graphs.insert(key.clone(), g);
                        done = true;
                        self.graph_stats.captures += 1;
                    }
                    (r, g) => {
                        eprintln!(
                            "[tenyak] {arch} graph capture for T={t} failed ({}), running it eagerly",
                            match (&r, &g) {
                                (Err(e), _) => e.clone(),
                                (_, Err(e)) => format!("cuda {e}"),
                                _ => String::new(),
                            }
                        );
                        self.graph_failed.insert(key.clone());
                        self.graph_stats.capture_failures += 1;
                    }
                }
            }
            GraphStep::Miss => {
                *self.graph_seen.entry(key.clone()).or_insert(0) += 1;
                self.graph_stats.misses_eager += 1;
            }
            GraphStep::Ungraphable => {
                self.graph_stats.eager_steps_ungraphable += 1;
            }
        }
        if done {
            return Ok(PassRun::Replayed);
        }
        Ok(PassRun::Eager { stopped: pass(self)? })
    }
}

#[cfg(test)]
mod graph_stats_tests {
    use super::{GraphKey, GraphStats};
    use std::collections::HashSet;

    fn st(hits: u64, captures: u64, failures: u64, misses: u64, ungraphable: u64) -> GraphStats {
        GraphStats {
            hits,
            captures,
            capture_failures: failures,
            misses_eager: misses,
            eager_steps_ungraphable: ungraphable,
            flushes: 0,
            evicted_entries: 0,
            invalidated_entries: 0,
        }
    }

    fn gkey(
        t: usize,
        ngroups: usize,
        gdn_chunked: bool,
        nrows: usize,
        rec: bool,
        mrope: bool,
    ) -> GraphKey {
        GraphKey { t, ngroups, gdn_chunked, nrows, rec, mrope, context_bucket: 0 }
    }

    #[test]
    fn graph_key_keeps_only_the_audited_group_fields() {
        let base = gkey(20, 4, false, 20, false, false);
        // groups of 16,2,1,1 and 5,5,5,5 (or any redistribution) share one class
        assert_eq!(base, gkey(20, 4, false, 20, false, false));
        // changing the group count at a fixed total and row count is a different key
        assert_ne!(base, gkey(20, 2, false, 20, false, false));
        assert_ne!(gkey(16, 4, false, 16, false, false), gkey(16, 2, false, 16, false, false));
        // 16 vs 17 rows in a group at fixed total: only the GDN branch bit moves
        assert_ne!(base, gkey(20, 4, true, 20, false, false));
        assert_eq!(gkey(32, 4, true, 32, false, false), gkey(32, 4, true, 32, false, false));
        // every retained dimension participates in equality
        for other in [
            gkey(21, 4, false, 20, false, false),
            gkey(20, 5, false, 20, false, false),
            gkey(20, 4, true, 20, false, false),
            gkey(20, 4, false, 19, false, false),
            gkey(20, 4, false, 20, true, false),
            gkey(20, 4, false, 20, false, true),
        ] {
            assert_ne!(base, other);
        }
        // equal keys collide in the cache map, unequal ones do not
        let keys: HashSet<GraphKey> = [
            base.clone(),
            gkey(20, 4, false, 20, false, false),
            gkey(20, 4, true, 20, false, false),
            gkey(20, 2, false, 20, false, false),
        ]
        .into_iter()
        .collect();
        assert_eq!(keys.len(), 3);
    }

    #[test]
    fn steps_sums_exactly_the_five_pass_fields() {
        let s = st(1, 2, 3, 4, 5);
        assert_eq!(s.steps(), 15);
        // the three cache-event fields are not passes
        let cache = GraphStats { flushes: 7, evicted_entries: 8, invalidated_entries: 9, ..s };
        assert_eq!(cache.steps(), 15);
        assert_eq!(GraphStats::default().steps(), 0);
    }

    #[test]
    fn since_is_field_wise_and_saturating() {
        let base = st(10, 5, 1, 2, 3);
        let now = GraphStats {
            hits: 110,
            captures: 12,
            capture_failures: 1,
            misses_eager: 40,
            eager_steps_ungraphable: 82,
            flushes: 2,
            evicted_entries: 64,
            invalidated_entries: 3,
        };
        assert_eq!(
            now.since(&base),
            GraphStats {
                hits: 100,
                captures: 7,
                capture_failures: 0,
                misses_eager: 38,
                eager_steps_ungraphable: 79,
                flushes: 2,
                evicted_entries: 64,
                invalidated_entries: 3,
            }
        );
        // a base ahead of `self` (a counter that went backwards) clamps at 0, never wraps
        let back = base.since(&now);
        assert_eq!(back, GraphStats::default());
        assert_eq!(now.since(&now), GraphStats::default());
    }

    #[test]
    fn explains_is_the_conservation_law() {
        // steady: nothing captured, nothing dropped
        assert!(st(10, 0, 0, 0, 0).explains(12, 12));
        // two captures on a cache that held three
        assert!(st(0, 2, 0, 0, 0).explains(3, 5));
        // a whole-cache flush at the 64 limit: 64 evicted on one flush
        let flushed = GraphStats { captures: 3, flushes: 1, evicted_entries: 64, ..GraphStats::default() };
        assert!(flushed.explains(64, 3));
        // an invalidation (a buffer they address was reallocated)
        let invalidated = GraphStats { captures: 1, invalidated_entries: 4, ..GraphStats::default() };
        assert!(invalidated.explains(4, 1));
        // off by one either way is not explained
        assert!(!flushed.explains(64, 4));
        assert!(!flushed.explains(64, 2));
        assert!(!invalidated.explains(4, 0));
        // an emptied cache is explained by the drops alone
        assert!(GraphStats { invalidated_entries: 7, ..GraphStats::default() }.explains(7, 0));
        assert!(!GraphStats::default().explains(7, 0));
        // no overflow at the extremes
        let huge = GraphStats {
            captures: u64::MAX,
            evicted_entries: u64::MAX,
            ..GraphStats::default()
        };
        assert!(huge.explains(usize::MAX, usize::MAX));
        // ... and a drop past the top does not wrap into a plausible-looking answer
        let over = GraphStats { captures: u64::MAX, evicted_entries: 1, ..GraphStats::default() };
        assert!(!over.explains(0, usize::MAX));
    }

    #[test]
    fn display_is_exact() {
        let s = GraphStats {
            hits: 1,
            captures: 2,
            capture_failures: 3,
            misses_eager: 4,
            eager_steps_ungraphable: 5,
            flushes: 6,
            evicted_entries: 7,
            invalidated_entries: 8,
        };
        assert_eq!(
            s.to_string(),
            "hit 1, capture 2, capture_failed 3, eager_miss 4, ungraphable 5 (15 passes); flushes 6 (evicted 7), invalidated 8"
        );
    }
}

#[cfg(test)]
mod graph_step_tests {
    use super::{graph_step, GraphStep};
    use std::cell::Cell;

    /// (graphable, cached, failed, seen, ready) -> (step, times `ready` was asked)
    #[test]
    fn graph_step_table() {
        use GraphStep::{Capture, Miss, Replay, Ungraphable};
        let rows = [
            (false, true, false, 1, true, Ungraphable, 0),
            (false, false, false, 1, true, Ungraphable, 0),
            (true, true, false, 0, true, Replay, 0),
            (true, true, true, 1, true, Replay, 0),
            (true, false, true, 1, true, Miss, 0),
            (true, false, false, 0, true, Miss, 0),
            (true, false, false, 1, true, Capture, 1),
            (true, false, false, 1, false, Miss, 1),
        ];
        for (i, (graphable, cached, failed, seen, ready, want, asked)) in rows.into_iter().enumerate() {
            let calls = Cell::new(0);
            let got = graph_step(graphable, cached, failed, seen, || {
                calls.set(calls.get() + 1);
                ready
            });
            assert_eq!((got, calls.get()), (want, asked), "row {i}");
        }
    }

    #[test]
    fn graph_step_never_captures_unready() {
        let asked = Cell::new(0);
        for graphable in [false, true] {
            for cached in [false, true] {
                for failed in [false, true] {
                    for seen in [0, 1, 2, u32::MAX] {
                        let got = graph_step(graphable, cached, failed, seen, || {
                            asked.set(asked.get() + 1);
                            false
                        });
                        assert_ne!(got, GraphStep::Capture, "{graphable} {cached} {failed} {seen}");
                    }
                }
            }
        }
        // asked only for a graphable, uncached, unfailed key seen before (seen 1, 2, MAX)
        assert_eq!(asked.get(), 3);
    }
}
