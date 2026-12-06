//! The thread that owns the scheduler.
//!
//! Threading model: **one** thread owns the `Scheduler`, the `Engine` and the
//! GPU — it builds them, so the CUDA context is created and used on one thread
//! and the engine never crosses a thread boundary (it holds raw pointers and is
//! not `Send`).  That thread loops: drain commands from an mpsc channel, step
//! the scheduler, let each request's hooks push events into that request's own
//! channel, and block on the command channel when there is nothing to generate.
//! HTTP threads only tokenise, hand a request over and read events back.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use tenyak_engine::prefix::PrefixConfig;
use tenyak_engine::{Engine, Scheduler};
use tenyak_tokenizer::Tokenizer;

use crate::generate::{GenEvent, GenerateRequest, ServeHooks};
use crate::metrics::{Metrics, Outcome};

enum Command {
    Submit {
        req: Box<GenerateRequest>,
        reply: Sender<Result<u64, String>>,
    },
    Cancel(u64),
    Shutdown,
}

/// How to build the engine.  The engine thread does the building.
#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub model_dir: PathBuf,
    /// Rows one step may feed (the engine's `max_tokens`).
    pub row_budget: usize,
    pub slots: usize,
    pub max_len: usize,
    pub prefill_chunk: usize,
    /// Build the vision tower, for this many patches at most.
    pub vision_max_patches: Option<usize>,
    /// The prefix cache with this many snapshots per slot; `None`: off.
    pub prefix_checkpoints: Option<usize>,
    /// Message boundaries become cache points this far past the previous
    /// one, and (between the first and the last) this far apart; see
    /// `tenyak_engine::prefix::PrefixConfig`.
    pub prefix_min_split: usize,
    pub prefix_min_spacing: usize,
}

/// What the engine thread reports back once it is up.
#[derive(Clone, Debug)]
pub struct EngineInfo {
    pub vocab: usize,
    pub eos: u32,
    pub max_len: usize,
    pub slots: usize,
    pub has_vision: bool,
    /// Snapshots per slot of the prefix cache, when it is on.
    pub prefix_checkpoints: Option<usize>,
    /// Device bytes of one prefix-cache snapshot and of the whole pool.
    pub prefix_snapshot_bytes: usize,
    pub prefix_pool_bytes: usize,
}

/// Counters the HTTP layer reads without locking anything.
pub struct WorkerStats {
    pub steps: AtomicU64,
    pub rows: AtomicU64,
    pub active: AtomicUsize,
    /// Of `active`: holding a slot, and queued for one.
    pub running: AtomicUsize,
    pub waiting: AtomicUsize,
    pub failed: AtomicU64,
    /// Prefix cache: admissions that reused state, that did not, prompt
    /// tokens reused and prompt tokens admitted.
    pub prefix_hits: AtomicU64,
    pub prefix_misses: AtomicU64,
    pub prefix_cached_tokens: AtomicU64,
    pub prefix_prompt_tokens: AtomicU64,
    /// Hits copied from another slot, the tokens they reused, and requests
    /// that waited for a running prefill's cache point.
    pub prefix_copies: AtomicU64,
    pub prefix_copied_tokens: AtomicU64,
    pub prefix_waits: AtomicU64,
    /// What `/metrics` exports.
    pub metrics: Metrics,
}

impl WorkerStats {
    pub fn new(max_len: usize) -> Self {
        WorkerStats {
            steps: AtomicU64::new(0),
            rows: AtomicU64::new(0),
            active: AtomicUsize::new(0),
            running: AtomicUsize::new(0),
            waiting: AtomicUsize::new(0),
            failed: AtomicU64::new(0),
            prefix_hits: AtomicU64::new(0),
            prefix_misses: AtomicU64::new(0),
            prefix_cached_tokens: AtomicU64::new(0),
            prefix_prompt_tokens: AtomicU64::new(0),
            prefix_copies: AtomicU64::new(0),
            prefix_copied_tokens: AtomicU64::new(0),
            prefix_waits: AtomicU64::new(0),
            metrics: Metrics::new(max_len),
        }
    }
}

/// What the engine thread keeps for each request it was handed.
struct Active {
    events: Sender<GenEvent>,
    /// Tells the request's hooks that a step failed under it.
    failed: Arc<AtomicBool>,
    /// When its last token-emitting step ended (inter-token latency).
    last_emit: Option<Instant>,
}

/// A handle to the engine thread.  Dropping it stops the thread.
pub struct WorkerHandle {
    cmd: Sender<Command>,
    stats: Arc<WorkerStats>,
    info: EngineInfo,
    thread: Option<JoinHandle<()>>,
}

impl WorkerHandle {
    /// Hand a request to the engine thread and wait for its id.
    ///
    /// The request's `events` sender is where tokens come back.
    pub fn submit(&self, req: GenerateRequest) -> Result<u64, String> {
        let (reply_tx, reply_rx) = channel();
        self.cmd
            .send(Command::Submit {
                req: Box::new(req),
                reply: reply_tx,
            })
            .map_err(|_| "the engine thread has stopped".to_string())?;
        reply_rx
            .recv_timeout(Duration::from_secs(60))
            .map_err(|_| "the engine thread did not answer".to_string())?
    }

    /// Ask the engine to drop a request.  Returns immediately; the request's
    /// hooks still send a terminal event.
    pub fn cancel(&self, id: u64) {
        let _ = self.cmd.send(Command::Cancel(id));
    }

    pub fn stats(&self) -> &Arc<WorkerStats> {
        &self.stats
    }

    pub fn info(&self) -> &EngineInfo {
        &self.info
    }

    pub fn shutdown(&mut self) {
        let _ = self.cmd.send(Command::Shutdown);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

impl Drop for WorkerHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Build the engine on a new thread and start serving.
///
/// Blocks until the engine is up (or failed to build), so a caller can report a
/// load failure instead of finding out on the first request.
pub fn spawn(cfg: EngineConfig, tok: Arc<Tokenizer>) -> Result<WorkerHandle, String> {
    let (cmd_tx, cmd_rx) = channel::<Command>();
    let (ready_tx, ready_rx) = channel::<Result<EngineInfo, String>>();
    let stats = Arc::new(WorkerStats::new(cfg.max_len));
    let stats_bg = stats.clone();
    let thread = std::thread::Builder::new()
        .name("tenyak-engine".into())
        .spawn(move || {
            let built = build(&cfg);
            let (mut sched, info) = match built {
                Ok(v) => v,
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
            if ready_tx.send(Ok(info)).is_err() {
                return;
            }
            run(&mut sched, &cmd_rx, &tok, &stats_bg);
        })
        .map_err(|e| format!("could not spawn the engine thread: {e}"))?;
    let info = ready_rx
        .recv()
        .map_err(|_| "the engine thread died while loading".to_string())??;
    Ok(WorkerHandle {
        cmd: cmd_tx,
        stats,
        info,
        thread: Some(thread),
    })
}

fn build(cfg: &EngineConfig) -> Result<(Scheduler, EngineInfo), String> {
    let mut engine = Engine::new(
        &cfg.model_dir,
        cfg.row_budget,
        cfg.slots,
        cfg.max_len,
        // a speculative step verifies up to SPEC_MAX_K + 1 rows of one slot,
        // or SPEC_MAX_ROWS over several
        cfg.slots.max(tenyak_engine::scheduler::SPEC_MAX_K + 1).max(tenyak_engine::scheduler::SPEC_MAX_ROWS),
    )?;
    if let Some(patches) = cfg.vision_max_patches {
        engine.enable_vision(patches)?;
    }
    if engine.enable_dflash_from_env()? {
        eprintln!("[tenyak] DFlash2 drafter on (block {})", engine.dflash.as_ref().map_or(0, |d| d.block));
    }
    let mut info = EngineInfo {
        vocab: engine.cfg.vocab_size,
        eos: engine.eos() as u32,
        max_len: engine.state.max_len,
        slots: engine.state.slots,
        has_vision: engine.vision().is_some(),
        prefix_checkpoints: cfg.prefix_checkpoints,
        prefix_snapshot_bytes: 0,
        prefix_pool_bytes: 0,
    };
    let mut sched = Scheduler::new(engine, cfg.row_budget, cfg.prefill_chunk)?;
    if let Some(n) = cfg.prefix_checkpoints {
        sched.enable_prefix_cache(PrefixConfig {
            checkpoints: n,
            min_split: cfg.prefix_min_split,
            min_spacing: cfg.prefix_min_spacing,
            ..PrefixConfig::default()
        })?;
        let pc = sched.prefix_cache_mut().expect("just enabled");
        pc.set_log(true);
        info.prefix_snapshot_bytes = pc.snapshot_bytes();
        info.prefix_pool_bytes = pc.device_bytes();
    }
    Ok((sched, info))
}

fn run(
    sched: &mut Scheduler,
    cmd_rx: &Receiver<Command>,
    tok: &Arc<Tokenizer>,
    stats: &Arc<WorkerStats>,
) {
    let mut active: HashMap<u64, Active> = HashMap::new();
    loop {
        // ---- commands ---------------------------------------------------
        loop {
            let cmd = match cmd_rx.try_recv() {
                Ok(c) => c,
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => return,
            };
            if !handle(cmd, sched, &mut active, tok, stats) {
                return;
            }
        }
        stats.active.store(active.len(), Ordering::Relaxed);
        publish(sched, stats);

        // ---- generate ---------------------------------------------------
        if sched.is_idle() {
            match cmd_rx.recv_timeout(Duration::from_millis(100)) {
                Ok(cmd) => {
                    if !handle(cmd, sched, &mut active, tok, stats) {
                        return;
                    }
                }
                Err(RecvTimeoutError::Timeout) => {}
                Err(RecvTimeoutError::Disconnected) => return,
            }
            continue;
        }

        match sched.step() {
            Ok(report) => {
                stats.steps.fetch_add(1, Ordering::Relaxed);
                stats.rows.fetch_add(report.rows as u64, Ordering::Relaxed);
                // Inter-token latency: per request, from one step that gave
                // it tokens to the next (a speculative step's tokens arrive
                // together, as in vLLM).  The step has already waited for the
                // GPU to sample, so this clock read is the only cost.
                if !report.emitted.is_empty() {
                    let now = Instant::now();
                    let m = &stats.metrics;
                    m.generation_tokens.fetch_add(report.emitted.len() as u64, Ordering::Relaxed);
                    let mut prev = None;
                    for &(id, _) in &report.emitted {
                        if prev == Some(id) {
                            continue;
                        }
                        prev = Some(id);
                        if let Some(a) = active.get_mut(&id) {
                            if let Some(t) = a.last_emit.replace(now) {
                                if t != now {
                                    m.itl.observe(now.duration_since(t).as_secs_f64());
                                }
                            }
                        }
                    }
                }
                for id in report.finished {
                    active.remove(&id);
                }
                publish(sched, stats);
            }
            Err(e) => {
                // A step failed.  Everything live is failed and dropped: a
                // scheduler whose state we cannot reason about must not keep
                // producing tokens.
                stats.failed.fetch_add(1, Ordering::Relaxed);
                let ids: Vec<u64> = active.keys().copied().collect();
                for id in ids {
                    if let Some(a) = active.remove(&id) {
                        a.failed.store(true, Ordering::Relaxed);
                        let _ = a.events.send(GenEvent::Failed {
                            message: e.clone(),
                        });
                    }
                    sched.cancel(id);
                    // a request that held a slot is accounted by its hooks
                    // when it is reaped; one that did not never will be
                    if !sched.is_active(id) {
                        stats.metrics.finished(Outcome::Error);
                    }
                }
                // Reap the cancelled sequences so their slots come back.
                let _ = sched.step();
            }
        }
    }
}

/// Returns `false` when the thread should stop.
fn handle(
    cmd: Command,
    sched: &mut Scheduler,
    active: &mut HashMap<u64, Active>,
    tok: &Arc<Tokenizer>,
    stats: &Arc<WorkerStats>,
) -> bool {
    match cmd {
        Command::Submit { mut req, reply } => {
            let events = req.events.clone();
            let failed = Arc::new(AtomicBool::new(false));
            let grammar = req.grammar.take();
            let hooks = ServeHooks::new(tok.clone(), &req, stats.clone(), failed.clone()).with_grammar(grammar);
            let outcome = sched.submit_with(
                req.tokens,
                req.max_new_tokens,
                req.images,
                req.image_token_id,
                req.cache_points.clone(),
                Some(Box::new(hooks)),
            );
            match outcome {
                Ok(id) => {
                    active.insert(id, Active { events, failed, last_emit: None });
                    let _ = reply.send(Ok(id));
                }
                Err(e) => {
                    stats.failed.fetch_add(1, Ordering::Relaxed);
                    let _ = events.send(GenEvent::Failed {
                        message: e.clone(),
                    });
                    let _ = reply.send(Err(e));
                }
            }
            true
        }
        Command::Cancel(id) => {
            let was_active = sched.cancel(id);
            // A request cancelled while it was still queued never reached a
            // slot, so its hooks were dropped with the queue entry and nothing
            // will send a terminal event.  Say so here, or the HTTP thread
            // waits for a token that will never come.
            if was_active && !sched.is_active(id) {
                if let Some(a) = active.remove(&id) {
                    stats.metrics.finished(Outcome::Abort);
                    let _ = a.events.send(GenEvent::Failed {
                        message: "the request was cancelled before it reached the engine".into(),
                    });
                }
            }
            true
        }
        Command::Shutdown => false,
    }
}

/// Copy the scheduler's gauges and totals into the shared stats.
fn publish(sched: &Scheduler, stats: &WorkerStats) {
    let m = &stats.metrics;
    let (running, waiting) = (sched.running(), sched.waiting());
    stats.running.store(running, Ordering::Relaxed);
    stats.waiting.store(waiting, Ordering::Relaxed);
    m.running.set(running as f64);
    m.waiting.set(waiting as f64);
    let st = &sched.engine().state;
    m.kv_usage.set(sched.kv_tokens() as f64 / (st.slots * st.max_len).max(1) as f64);
    let spec = sched.spec_counts();
    m.spec_drafts.store(spec.drafts, Ordering::Relaxed);
    m.spec_draft_tokens.store(spec.draft_tokens, Ordering::Relaxed);
    m.spec_accepted.store(spec.accepted, Ordering::Relaxed);
    if let Some(pc) = sched.prefix_cache() {
        let p = pc.stats();
        stats.prefix_hits.store(p.hits, Ordering::Relaxed);
        stats.prefix_misses.store(p.misses, Ordering::Relaxed);
        stats.prefix_cached_tokens.store(p.cached_tokens, Ordering::Relaxed);
        stats.prefix_prompt_tokens.store(p.prompt_tokens, Ordering::Relaxed);
        stats.prefix_copies.store(p.copies, Ordering::Relaxed);
        stats.prefix_copied_tokens.store(p.copied_tokens, Ordering::Relaxed);
        stats.prefix_waits.store(p.waits, Ordering::Relaxed);
        m.prefix_copies.store(p.copies, Ordering::Relaxed);
        m.prefix_queries.store(p.prompt_tokens, Ordering::Relaxed);
        m.prefix_hits.store(p.cached_tokens, Ordering::Relaxed);
        let (held, cap) = pc.snapshots_held();
        m.snapshot_usage.set(if cap > 0 { held as f64 / cap as f64 } else { 0.0 });
    }
}
