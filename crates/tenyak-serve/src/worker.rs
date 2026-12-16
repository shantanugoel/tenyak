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
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender, TryRecvError};
use std::sync::{Arc, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use tenyak_engine::prefix::PrefixConfig;
use tenyak_engine::{Engine, Scheduler};
use tenyak_tokenizer::Tokenizer;

use crate::generate::{EndedBy, Finish, GenEvent, GenerateRequest, ServeHooks, ServerEnd};
use crate::metrics::{Metrics, Outcome, Rejection};

enum Command {
    Submit {
        req: Box<GenerateRequest>,
        reply: Sender<Result<u64, SubmitError>>,
    },
    Cancel(u64),
    /// Graceful shutdown, once its grace has run out: cancel every request
    /// and refuse new ones.
    AbortAll,
    Shutdown,
}

/// Why the engine thread did not take a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubmitError {
    /// `--max-queue` requests are already waiting for a slot (HTTP 429).
    QueueFull { waiting: usize, limit: usize },
    /// The server is shutting down (HTTP 503).
    ShuttingDown,
    /// The scheduler refused it (a bad request: HTTP 400), or the engine
    /// thread is gone.
    Refused(String),
}

impl std::fmt::Display for SubmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SubmitError::QueueFull { waiting, limit } => write!(
                f,
                "the server is busy: the queue for a slot is full ({waiting} waiting, --max-queue {limit}); retry later"
            ),
            SubmitError::ShuttingDown => write!(f, "the server is shutting down"),
            SubmitError::Refused(e) => write!(f, "{e}"),
        }
    }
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
    /// `--kv-cache-gb`: one KV budget of this many bytes shared by the slots,
    /// backed on demand; `None`: `slots x max_len` allocated up front.
    pub kv_cache: Option<usize>,
    /// `--kv-cache-dtype`: the format of the KV rows (trunk and MTP head).
    pub kv_dtype: tenyak_engine::KvDtype,
    /// `--kv-slot-floor`: per-slot KV floor rows on a pooled cache.
    pub kv_slot_floor: Option<usize>,
    /// Build the vision tower, for this many patches at most.
    pub vision_max_patches: Option<usize>,
    /// The prefix cache with this many snapshots per slot; `None`: off.
    pub prefix_checkpoints: Option<usize>,
    /// Message boundaries become cache points this far past the previous
    /// one, and (between the first and the last) this far apart; see
    /// `tenyak_engine::prefix::PrefixConfig`.
    pub prefix_min_split: usize,
    pub prefix_min_spacing: usize,
    /// `--prefix-reply-every`: a decoding request's live end is snapshotted
    /// every this many committed tokens (0: never); see
    /// `tenyak_engine::prefix::PrefixConfig::reply_every`.
    pub prefix_reply_every: usize,
    /// `--prefix-cache-gb`: the prefix store's RAM arena bytes (cached
    /// prefixes kept beyond the slots); `None`: no RAM arena.
    pub prefix_store: Option<usize>,
    /// `--prefix-store-dir`: directory for the O_DIRECT disk spill tier.
    pub prefix_store_dir: Option<PathBuf>,
    /// `--prefix-store-gb`: byte budget for the disk spill tier.
    pub prefix_store_disk_bytes: u64,
    /// `--prefix-store-ttl`: entry TTL in seconds (0 disables expiry).
    pub prefix_store_ttl_secs: u64,
    /// `--prefix-store-trust-build` (development only): restore disk entries
    /// from another kernel build or numerics epoch; see
    /// `tenyak_engine::prefix::PrefixConfig::trust_build`.
    pub prefix_store_trust_build: bool,
    /// `--prefix-store-prune`: delete this model's stale disk entries.
    pub prefix_store_prune: bool,
    /// At most this many requests wait for a slot; more are refused
    /// (`SubmitError::QueueFull`).  `None`: no bound.
    pub max_queue: Option<usize>,
    /// A request still unfinished this long after it is admitted to a slot
    /// (prefill plus decode, excluding queue wait) is cancelled and ends with
    /// `Finish::Timeout`.
    pub request_timeout: Option<Duration>,
    /// The speculative drafter ([`tenyak_engine::drafter::resolve`]).
    pub drafter: tenyak_engine::drafter::Resolved,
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
    /// The prefix store's RAM arena, in bytes (0: none).
    pub prefix_store_bytes: usize,
    /// The prefix store's O_DIRECT disk spill tier budget (0: off) and
    /// entries recovered from disk on startup.
    pub prefix_store_disk_bytes: u64,
    pub prefix_store_disk_recovered: u64,
    /// Bytes of one token's KV rows and pooled keys (trunk and MTP head).
    pub kv_token_bytes: usize,
    /// The pooled KV cache's budget (`None`: dense), and the device bytes
    /// of the per-slot state allocated up front (all of it when dense; the
    /// recurrent state and indexer tails when pooled).
    pub kv_budget: Option<usize>,
    pub state_bytes: usize,
    /// The KV rows' format.
    pub kv_dtype: tenyak_engine::KvDtype,
    /// Bytes one slot's KV and pooled keys (trunk and MTP head) take at
    /// `max_len`.
    pub kv_slot_max_bytes: usize,
}

/// Counters the HTTP layer reads without locking anything.
/// Counters already exported on [`Metrics`] live there alone so `publish()`
/// writes each counter once; fields here are `/health`-only counters and
/// exact integer gauges.
pub struct WorkerStats {
    pub steps: AtomicU64,
    pub rows: AtomicU64,
    pub active: AtomicUsize,
    /// Of `active`: holding a slot, and queued for one.
    pub running: AtomicUsize,
    pub waiting: AtomicUsize,
    /// Choices of `n > 1` requests not started yet (not in `waiting`: a
    /// request counts once there).
    pub waiting_choices: AtomicUsize,
    pub failed: AtomicU64,
    /// Prefix cache `/health`-only counters (admissions, copied tokens, waits).
    pub prefix_hits: AtomicU64,
    pub prefix_misses: AtomicU64,
    pub prefix_copied_tokens: AtomicU64,
    pub prefix_waits: AtomicU64,
    /// The longest any request waited for a slot, in microseconds.
    pub max_queue_us: AtomicU64,
    /// Prefix store `/health`-only counters and exact integer occupancy.
    pub store_superseded: AtomicU64,
    pub store_skipped: AtomicU64,
    pub store_used: AtomicU64,
    pub store_entries: AtomicU64,
    pub store_points: AtomicU64,
    /// O_DIRECT disk spill `/health`-only counters and exact integer occupancy.
    pub store_disk_used: AtomicU64,
    pub store_disk_entries: AtomicU64,
    pub store_disk_points: AtomicU64,
    pub store_disk_expired: AtomicU64,
    pub store_disk_skipped: AtomicU64,
    /// Pooled KV cache `/health`-only gauges and unfit count.
    pub kv_used: AtomicUsize,
    pub kv_running: AtomicUsize,
    pub kv_unfit: AtomicU64,
    /// What `/metrics` exports (and what `/health` reads for shared counters).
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
            waiting_choices: AtomicUsize::new(0),
            failed: AtomicU64::new(0),
            prefix_hits: AtomicU64::new(0),
            prefix_misses: AtomicU64::new(0),
            prefix_copied_tokens: AtomicU64::new(0),
            prefix_waits: AtomicU64::new(0),
            max_queue_us: AtomicU64::new(0),
            store_superseded: AtomicU64::new(0),
            store_skipped: AtomicU64::new(0),
            store_used: AtomicU64::new(0),
            store_entries: AtomicU64::new(0),
            store_points: AtomicU64::new(0),
            store_disk_used: AtomicU64::new(0),
            store_disk_entries: AtomicU64::new(0),
            store_disk_points: AtomicU64::new(0),
            store_disk_expired: AtomicU64::new(0),
            store_disk_skipped: AtomicU64::new(0),
            kv_used: AtomicUsize::new(0),
            kv_running: AtomicUsize::new(0),
            kv_unfit: AtomicU64::new(0),
            metrics: Metrics::new(max_len),
        }
    }
}

/// What the engine thread keeps for each request it was handed: one per
/// choice (an `n > 1` request has `n`, sharing their events channel).
struct Active {
    /// The request it is a choice of: its first choice's id, which the
    /// HTTP layer knows the request by.
    request: u64,
    /// Which choice (`0..n`).
    index: usize,
    events: Sender<GenEvent>,
    /// Tells the request's hooks why the server ended it.
    ended: Arc<EndedBy>,
    /// When its last token-emitting step ended (inter-token latency).
    last_emit: Option<Instant>,
    /// When it reached the engine thread, when it first took a slot (shared
    /// across all choices of `n > 1` so `--request-timeout` starts at
    /// admission and applies to every choice together), and whether the server
    /// has already triggered an end for it.
    submitted: Instant,
    admitted: Arc<OnceLock<Instant>>,
    ended_by_server: bool,
}

/// A handle to the engine thread.  Dropping it stops the thread.
pub struct WorkerHandle {
    cmd: Sender<Command>,
    stats: Arc<WorkerStats>,
    info: EngineInfo,
    thread: Option<JoinHandle<()>>,
}

impl WorkerHandle {
    #[cfg(test)]
    pub(crate) fn dummy() -> Self {
        let (cmd, _rx) = channel();
        WorkerHandle {
            cmd,
            stats: Arc::new(WorkerStats::new(1024)),
            info: EngineInfo {
                vocab: 0,
                eos: 0,
                max_len: 1024,
                slots: 1,
                has_vision: false,
                prefix_checkpoints: None,
                prefix_snapshot_bytes: 0,
                prefix_pool_bytes: 0,
                prefix_store_bytes: 0,
                prefix_store_disk_bytes: 0,
                prefix_store_disk_recovered: 0,
                kv_token_bytes: 0,
                kv_budget: None,
                state_bytes: 0,
                kv_dtype: tenyak_engine::KvDtype::Bf16,
                kv_slot_max_bytes: 0,
            },
            thread: None,
        }
    }

    /// A handle whose stand-in engine thread passes every submitted request to
    /// the returned receiver and answers with an id: a test sees what
    /// `Api::submit_chat` built (its grammar, its prompt) without an engine.
    #[cfg(test)]
    pub(crate) fn capturing() -> (Self, Receiver<GenerateRequest>) {
        let (cmd, rx) = channel::<Command>();
        let (seen_tx, seen) = channel();
        // ends when the handle (the only sender of commands) is dropped
        std::thread::spawn(move || {
            let mut id = 0;
            while let Ok(c) = rx.recv() {
                if let Command::Submit { req, reply } = c {
                    id += 1;
                    let _ = seen_tx.send(*req);
                    let _ = reply.send(Ok(id));
                }
            }
        });
        let mut handle = Self::dummy();
        handle.cmd = cmd;
        (handle, seen)
    }

    /// Hand a request to the engine thread and wait for its id (with
    /// `n > 1` choices, its first choice's: [`WorkerHandle::cancel`] with
    /// it cancels them all).
    ///
    /// The request's `events` sender is where tokens come back, every
    /// choice's (each event says which).
    pub fn submit(&self, req: GenerateRequest) -> Result<u64, SubmitError> {
        let (reply_tx, reply_rx) = channel();
        self.cmd
            .send(Command::Submit {
                req: Box::new(req),
                reply: reply_tx,
            })
            .map_err(|_| SubmitError::Refused("the engine thread has stopped".into()))?;
        reply_rx
            .recv_timeout(Duration::from_secs(60))
            .map_err(|_| SubmitError::Refused("the engine thread did not answer".into()))?
    }

    /// Cancel every request, each ending with `Finish::Shutdown`, and refuse
    /// any submitted later (graceful shutdown, after its grace).
    pub fn abort_all(&self) {
        let _ = self.cmd.send(Command::AbortAll);
    }

    /// Ask the engine to drop a request, every choice of it.  Returns
    /// immediately; each choice still sends a terminal event.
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
            let mut w = Worker {
                active: HashMap::new(),
                tok,
                stats: stats_bg,
                max_queue: cfg.max_queue,
                timeout: cfg.request_timeout,
                closing: false,
            };
            w.run(&mut sched, &cmd_rx);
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
    use tenyak_engine::drafter::Kind;
    // Before any weights open (#85): a row-crossover knob that breaks `speculative == plain` is
    // refused when a drafter is chosen.  The engine's own check cannot see a DFlash2 drafter here
    // (it is built with `include_mtp: Some(false)` and enabled below).
    tenyak_engine::row_window::start_check(cfg.drafter.kind != Kind::Off, tenyak_engine::scheduler::default_spec_k())?;
    let logits_rows = cfg.slots.max(tenyak_engine::scheduler::SPEC_MAX_K + 1).max(tenyak_engine::scheduler::SPEC_MAX_ROWS);
    // Resolve the prefix config and vision patches up front so the one
    // memory plan (issue #113) includes every startup attachment.
    let prefix_cfg = cfg.prefix_checkpoints.map(|n| PrefixConfig {
        checkpoints: n,
        min_split: cfg.prefix_min_split,
        min_spacing: cfg.prefix_min_spacing,
        reply_every: cfg.prefix_reply_every,
        store_bytes: cfg.prefix_store.unwrap_or(0),
        store_dir: cfg.prefix_store_dir.clone(),
        store_disk_bytes: cfg.prefix_store_disk_bytes,
        store_ttl_secs: cfg.prefix_store_ttl_secs,
        trust_build: cfg.prefix_store_trust_build,
        prune: cfg.prefix_store_prune,
        ..PrefixConfig::default()
    });
    let mut engine = Engine::with_planned_attachments(
        &cfg.model_dir,
        cfg.row_budget,
        cfg.slots,
        cfg.max_len,
        logits_rows,
        cfg.kv_cache,
        cfg.kv_dtype,
        cfg.drafter.include_mtp,
        match &cfg.drafter.kind {
            Kind::Dflash2(dir) => Some(dir.as_path()),
            _ => None,
        },
        tenyak_engine::forward::PlannedStartup {
            vision_max_patches: cfg.vision_max_patches,
            prefix: prefix_cfg.clone(),
        },
    )?;
    if let Some(patches) = cfg.vision_max_patches {
        engine.enable_vision(patches)?;
    }
    let mut block = None;
    if let Kind::Dflash2(dir) = &cfg.drafter.kind {
        let b = tenyak_engine::dflash::dflash_block_from_env(engine.logits_rows())?;
        engine.enable_dflash(dir, b)?;
        block = Some(b);
    }
    eprintln!("[tenyak] {}", cfg.drafter.describe(engine.drafter_caps().name, block));
    let mut info = EngineInfo {
        vocab: engine.unpadded_vocab_size(),
        eos: engine.eos(),
        max_len: engine.max_len(),
        slots: engine.slots(),
        has_vision: engine.has_vision(),
        prefix_checkpoints: cfg.prefix_checkpoints,
        prefix_snapshot_bytes: 0,
        prefix_pool_bytes: 0,
        prefix_store_bytes: 0,
        prefix_store_disk_bytes: 0,
        prefix_store_disk_recovered: 0,
        kv_token_bytes: engine.kv_token_bytes(),
        kv_budget: engine.kv_budget(),
        kv_dtype: engine.kv_dtype(),
        state_bytes: engine.state_device_bytes(),
        kv_slot_max_bytes: engine.kv_fresh(engine.max_len()),
    };
    let mut sched = Scheduler::new(engine, cfg.row_budget, cfg.prefill_chunk)?;
    if let Some(rows) = cfg.kv_slot_floor {
        sched.set_kv_floor(rows)?;
        let plan = sched.engine().memory_plan();
        match plan.kv_floor_report(rows) {
            Ok(r) => eprintln!("{}", tenyak_engine::memplan::report::format_kv_floor(plan, &r)),
            Err(e) => return Err(format!("--kv-slot-floor: {e}")),
        }
    }
    if cfg.drafter.kind == Kind::Off {
        sched.set_speculative(0);
    }
    if let Some(mut pc_cfg) = prefix_cfg {
        // the plan's effective RAM choice (auto-off to 0 keeps snapshots and disk)
        pc_cfg.store_bytes = sched.engine().memory_plan().effective().ram_store_bytes as usize;
        sched.enable_prefix_cache(pc_cfg)?;
        let pc = sched.prefix_cache_mut().expect("just enabled");
        pc.set_log(true);
        info.prefix_snapshot_bytes = pc.snapshot_bytes();
        info.prefix_pool_bytes = pc.device_bytes();
        info.prefix_store_bytes = pc.store_stats().map_or(0, |s| s.budget_bytes as usize);
        info.prefix_store_disk_bytes = pc.store_stats().map_or(0, |s| s.disk_budget_bytes);
        info.prefix_store_disk_recovered = pc.store_stats().map_or(0, |s| s.disk_entries);
    }
    // One compact startup report from the retained plan, after prefix
    // resolution: the machine-parsed [memory] lines once (minima, required
    // peak, phase names, effective peak), plus per-phase owner subtotals and
    // planned headroom.  Auto-offs were already logged once as they happened.
    let plan = sched.engine().memory_plan();
    for line in plan.report_lines() {
        eprintln!("{line}");
    }
    eprint!("{}", tenyak_engine::memplan::report::format_startup_summary(plan));
    tenyak_engine::memledger::mark("engine_built");
    Ok((sched, info))
}

/// The engine thread's bookkeeping.
struct Worker {
    active: HashMap<u64, Active>,
    tok: Arc<Tokenizer>,
    stats: Arc<WorkerStats>,
    max_queue: Option<usize>,
    timeout: Option<Duration>,
    /// Set by `AbortAll`: new requests are refused.
    closing: bool,
}

impl Worker {
    fn run(&mut self, sched: &mut Scheduler, cmd_rx: &Receiver<Command>) {
        self.run_inner(sched, cmd_rx);
        if tenyak_engine::memledger::enabled() {
            tenyak_engine::memledger::mark("shutdown");
            tenyak_engine::memplan::report::print_memledger("shutdown", sched.engine().memory_plan());
        }
    }

    fn run_inner(&mut self, sched: &mut Scheduler, cmd_rx: &Receiver<Command>) {
        let stats = self.stats.clone();
        let mut warm_done = false;
        let mut warm_state: Option<&'static str> = None;
        let mut steady_done = false;
        loop {
            // ---- commands ---------------------------------------------------
            loop {
                let cmd = match cmd_rx.try_recv() {
                    Ok(c) => c,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => return,
                };
                if !self.handle(cmd, sched) {
                    return;
                }
            }
            if self.timeout.is_some() {
                self.expire(sched);
            }
            sched.poll_prefix_disk();
            stats.active.store(self.active.len(), Ordering::Relaxed);
            publish(sched, &stats);
            if !warm_done {
                let store = sched.engine().store();
                if let Some(state) =
                    tenyak_engine::memguard::warm_state(store.all_resident(), store.warming(), store.warm_halted())
                {
                    warm_done = true;
                    warm_state = Some(state);
                    eprintln!(
                        "[memory] warm_done resident_bytes={} state={state}",
                        store.resident_bytes()
                    );
                    tenyak_engine::memledger::mark("warm_done");
                }
            }
            if warm_done && !steady_done {
                let coded_settled = matches!(
                    sched.engine().coded_phase(),
                    tenyak_engine::coded::CodedPhase::Absent
                        | tenyak_engine::coded::CodedPhase::Off
                        | tenyak_engine::coded::CodedPhase::Ready
                );
                if warm_state != Some("resident") || coded_settled {
                    steady_done = true;
                    tenyak_engine::memledger::mark("steady");
                    tenyak_engine::memplan::report::print_memledger("steady", sched.engine().memory_plan());
                }
            }

            // ---- generate ---------------------------------------------------
            if sched.is_idle() {
                match cmd_rx.recv_timeout(Duration::from_millis(100)) {
                    Ok(cmd) => {
                        if !self.handle(cmd, sched) {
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
                            if let Some(a) = self.active.get_mut(&id) {
                                if let Some(t) = a.last_emit.replace(now) {
                                    if t != now {
                                        m.itl.observe(now.duration_since(t).as_secs_f64());
                                    }
                                }
                            }
                        }
                    }
                    for id in report.finished {
                        self.active.remove(&id);
                    }
                    publish(sched, &stats);
                    if report.kv_waiting {
                        match cmd_rx.recv_timeout(Duration::from_millis(50)) {
                            Ok(cmd) => {
                                if !self.handle(cmd, sched) {
                                    return;
                                }
                            }
                            Err(RecvTimeoutError::Timeout) => {}
                            Err(RecvTimeoutError::Disconnected) => return,
                        }
                    }
                }
                Err(e) => {
                    // A step failed.  Everything live is failed and dropped: a
                    // scheduler whose state we cannot reason about must not keep
                    // producing tokens.
                    stats.failed.fetch_add(1, Ordering::Relaxed);
                    let ids: Vec<u64> = self.active.keys().copied().collect();
                    for id in ids {
                        if let Some(a) = self.active.remove(&id) {
                            a.ended.set(ServerEnd::Failed);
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
    fn handle(&mut self, cmd: Command, sched: &mut Scheduler) -> bool {
        let stats = self.stats.clone();
        match cmd {
            Command::Submit { mut req, reply } => {
                if self.closing {
                    stats.metrics.rejected(Rejection::Draining);
                    let _ = reply.send(Err(SubmitError::ShuttingDown));
                    return true;
                }
                if let Some(limit) = self.max_queue {
                    // Requests that will have to wait for a slot, this one
                    // included: the queued ones beyond the free slots.
                    let slots = sched.engine().slots();
                    if let Some(waiting) = queue_full(sched.waiting(), sched.running(), slots, limit) {
                        stats.metrics.rejected(Rejection::QueueFull);
                        let _ = reply.send(Err(SubmitError::QueueFull { waiting, limit }));
                        return true;
                    }
                }
                let events = req.events.clone();
                // one for every choice: the worker ends them together and
                // shares one admission timestamp for `--request-timeout`
                let ended = Arc::new(EndedBy::default());
                let admitted = Arc::new(OnceLock::new());
                let mut grammar = req.grammar.take();
                let n = req.n.max(1);
                let mut hooks: Vec<Option<Box<dyn tenyak_engine::scheduler::RequestHooks>>> = Vec::with_capacity(n);
                for i in 0..n {
                    // each choice walks the grammar on its own
                    let g = if i + 1 < n { grammar.as_ref().map(|m| m.deep_clone()) } else { grammar.take() };
                    let h = ServeHooks::choice(self.tok.clone(), &req, stats.clone(), ended.clone(), i)
                        .with_grammar(g)
                        .with_admitted(admitted.clone());
                    hooks.push(Some(Box::new(h)));
                }
                let outcome =
                    sched.submit_n(req.tokens, req.max_new_tokens, req.images, req.image_token_id, req.cache_points.clone(), hooks);
                match outcome {
                    Ok(ids) => {
                        let request = ids[0];
                        let now = Instant::now();
                        for (index, id) in ids.into_iter().enumerate() {
                            let a = Active {
                                request,
                                index,
                                events: events.clone(),
                                ended: ended.clone(),
                                last_emit: None,
                                submitted: now,
                                admitted: admitted.clone(),
                                ended_by_server: false,
                            };
                            self.active.insert(id, a);
                        }
                        let _ = reply.send(Ok(request));
                    }
                    Err(e) => {
                        stats.failed.fetch_add(1, Ordering::Relaxed);
                        let _ = events.send(GenEvent::Failed {
                            message: e.clone(),
                        });
                        let _ = reply.send(Err(SubmitError::Refused(e)));
                    }
                }
                true
            }
            Command::Cancel(request) => {
                for id in self.choices(request) {
                    let was_active = sched.cancel(id);
                    // A request cancelled while it was still queued never reached a
                    // slot, so its hooks were dropped with the queue entry and nothing
                    // will send a terminal event.  Say so here, or the HTTP thread
                    // waits for a token that will never come.
                    if was_active && !sched.is_active(id) {
                        if let Some(a) = self.active.remove(&id) {
                            stats.metrics.finished(Outcome::Abort);
                            let _ = a.events.send(GenEvent::Failed {
                                message: "the request was cancelled before it reached the engine".into(),
                            });
                        }
                    }
                }
                true
            }
            Command::AbortAll => {
                self.closing = true;
                let ids: Vec<u64> = self.active.keys().copied().collect();
                for id in ids {
                    self.end(id, ServerEnd::Shutdown, sched);
                }
                true
            }
            Command::Shutdown => false,
        }
    }

    /// The scheduler ids of every choice of `request` still active.
    fn choices(&self, request: u64) -> Vec<u64> {
        let mut ids: Vec<u64> = self.active.iter().filter(|(_, a)| a.request == request).map(|(&id, _)| id).collect();
        ids.sort_unstable();
        ids
    }

    /// End the requests whose `--request-timeout` has run out since admission.
    fn expire(&mut self, sched: &mut Scheduler) {
        let Some(timeout) = self.timeout else {
            return;
        };
        let now = Instant::now();
        let due: Vec<u64> = self
            .active
            .iter()
            .filter(|(_, a)| is_timed_out(a.admitted.get().copied(), now, timeout, a.ended_by_server))
            .map(|(&id, _)| id)
            .collect();
        for id in due {
            self.end(id, ServerEnd::Timeout, sched);
        }
    }

    /// Cancel `id` on the server's behalf.  One holding a slot is reaped at
    /// the next step and its hooks send `Done` with the matching finish; one
    /// still queued is answered here.
    fn end(&mut self, id: u64, why: ServerEnd, sched: &mut Scheduler) {
        let Some(a) = self.active.get_mut(&id) else {
            return;
        };
        if a.ended_by_server {
            return;
        }
        // once is enough: the scheduler reaps it at the next step
        a.ended_by_server = true;
        a.ended.set(why);
        let (finish, outcome) = match why {
            ServerEnd::Timeout => (Finish::Timeout, Outcome::Timeout),
            ServerEnd::Shutdown => (Finish::Shutdown, Outcome::Abort),
            ServerEnd::Failed => (Finish::Cancelled, Outcome::Error),
        };
        if sched.cancel(id) && !sched.is_active(id) {
            let a = self.active.remove(&id).expect("present");
            self.stats.metrics.finished(outcome);
            let queue_ms = a.submitted.elapsed().as_secs_f64() * 1e3;
            if a.index == 0 {
                self.stats.max_queue_us.fetch_max((queue_ms * 1e3) as u64, Ordering::Relaxed);
            }
            let _ = a.events.send(GenEvent::ended_in_queue(a.index, finish, queue_ms));
        }
    }
}

/// Whether an active request has exceeded `--request-timeout`.
///
/// The clock starts at slot admission (`admitted = Some(t)`), so time spent
/// waiting in the queue never consumes the generation budget.
pub(crate) fn is_timed_out(admitted: Option<Instant>, now: Instant, timeout: Duration, already_ended: bool) -> bool {
    !already_ended && admitted.is_some_and(|t| now.saturating_duration_since(t) >= timeout)
}

/// Whether a new request must be refused with `QueueFull`, and the number of
/// requests that will have to wait for a slot (the queued ones beyond the
/// free slots) — the `waiting` field of `SubmitError::QueueFull`.
/// `/health`'s `waiting_requests` is `Scheduler::waiting()` (every queued
/// request); this is that minus the requests the free slots will take.
pub(crate) fn queue_full(waiting: usize, running: usize, slots: usize, limit: usize) -> Option<usize> {
    let free = slots.saturating_sub(running);
    (waiting + 1 > limit + free).then(|| waiting.saturating_sub(free))
}

/// Copy the scheduler's gauges and totals into the shared stats.
fn publish(sched: &Scheduler, stats: &WorkerStats) {
    let m = &stats.metrics;
    let (running, waiting) = (sched.running(), sched.waiting());
    stats.running.store(running, Ordering::Relaxed);
    stats.waiting.store(waiting, Ordering::Relaxed);
    stats.waiting_choices.store(sched.waiting_choices(), Ordering::Relaxed);
    m.running.set(running as f64);
    m.waiting.set(waiting as f64);
    let (slots, max_len) = (sched.engine().slots(), sched.engine().max_len());
    match sched.engine().kv_budget() {
        Some(budget) => {
            let (used, running) = (sched.engine().kv_used(), sched.kv_running_bytes());
            let b = budget.max(1) as f64;
            m.kv_usage.set(running as f64 / b);
            m.kv_cached.set(used.saturating_sub(running) as f64 / b);
            stats.kv_used.store(used, Ordering::Relaxed);
            stats.kv_running.store(running, Ordering::Relaxed);
            let k = sched.kv_counts();
            stats.kv_unfit.store(k.unfit, Ordering::Relaxed);
            m.preemptions.store(k.preemptions, Ordering::Relaxed);
            m.kv_evictions.store(k.evictions, Ordering::Relaxed);
        }
        None => m.kv_usage.set(sched.kv_tokens() as f64 / (slots * max_len).max(1) as f64),
    }
    let spec = sched.spec_counts();
    m.spec_drafts.store(spec.drafts, Ordering::Relaxed);
    m.spec_draft_tokens.store(spec.draft_tokens, Ordering::Relaxed);
    m.spec_accepted.store(spec.accepted, Ordering::Relaxed);
    // the CUDA-graph cache's counters, host-side integers copied from the engine
    let g = sched.engine().graph_stats();
    m.graph_hits.store(g.hits, Ordering::Relaxed);
    m.graph_captures.store(g.captures, Ordering::Relaxed);
    m.graph_capture_failures.store(g.capture_failures, Ordering::Relaxed);
    m.graph_eager_misses.store(g.misses_eager, Ordering::Relaxed);
    m.graph_ungraphable.store(g.eager_steps_ungraphable, Ordering::Relaxed);
    m.graph_flushes.store(g.flushes, Ordering::Relaxed);
    m.graph_evicted.store(g.evicted_entries, Ordering::Relaxed);
    m.graph_invalidated.store(g.invalidated_entries, Ordering::Relaxed);
    m.graph_entries.set(sched.engine().graph_count() as f64);
    if let Some(pc) = sched.prefix_cache() {
        let p = pc.stats();
        stats.prefix_hits.store(p.hits, Ordering::Relaxed);
        stats.prefix_misses.store(p.misses, Ordering::Relaxed);
        stats.prefix_copied_tokens.store(p.copied_tokens, Ordering::Relaxed);
        stats.prefix_waits.store(p.waits, Ordering::Relaxed);
        m.prefix_evictions.store(p.evictions, Ordering::Relaxed);
        m.prefix_reply_snapshots.store(p.reply_snapshots, Ordering::Relaxed);
        m.prefix_reply_hits.store(p.reply_hits, Ordering::Relaxed);
        m.prefix_copies.store(p.copies, Ordering::Relaxed);
        m.prefix_discards.store(p.discards, Ordering::Relaxed);
        m.prefix_lost_tokens.store(p.lost_tokens, Ordering::Relaxed);
        m.prefix_queries.store(p.prompt_tokens, Ordering::Relaxed);
        m.prefix_hits.store(p.cached_tokens, Ordering::Relaxed);
        let (held, cap) = pc.snapshots_held();
        m.snapshot_usage.set(if cap > 0 { held as f64 / cap as f64 } else { 0.0 });
        m.store_hits.store(p.store_hits, Ordering::Relaxed);
        m.store_tokens.store(p.store_tokens, Ordering::Relaxed);
        if let Some(s) = pc.store_stats() {
            stats.store_superseded.store(s.superseded, Ordering::Relaxed);
            stats.store_skipped.store(s.skipped, Ordering::Relaxed);
            stats.store_used.store(s.used_bytes, Ordering::Relaxed);
            stats.store_entries.store(s.entries, Ordering::Relaxed);
            stats.store_points.store(s.points, Ordering::Relaxed);
            m.store_saves.store(s.saves, Ordering::Relaxed);
            m.store_evictions.store(s.evictions, Ordering::Relaxed);
            m.store_usage.set(if s.budget_bytes > 0 { s.used_bytes as f64 / s.budget_bytes as f64 } else { 0.0 });
            m.store_entries.set(s.entries as f64);
            stats.store_disk_used.store(s.disk_used_bytes, Ordering::Relaxed);
            stats.store_disk_entries.store(s.disk_entries, Ordering::Relaxed);
            stats.store_disk_points.store(s.disk_points, Ordering::Relaxed);
            stats.store_disk_expired.store(s.disk_expired, Ordering::Relaxed);
            stats.store_disk_skipped.store(s.disk_skipped, Ordering::Relaxed);
            m.store_disk_hits.store(s.disk_hits, Ordering::Relaxed);
            m.store_disk_tokens.store(s.disk_hit_tokens, Ordering::Relaxed);
            m.store_disk_writes.store(s.disk_writes, Ordering::Relaxed);
            m.store_disk_evictions.store(s.disk_evictions, Ordering::Relaxed);
            m.store_disk_corrupt.store(s.disk_corrupt, Ordering::Relaxed);
            m.store_disk_usage.set(if s.disk_budget_bytes > 0 {
                s.disk_used_bytes as f64 / s.disk_budget_bytes as f64
            } else {
                0.0
            });
            m.store_disk_entries.set(s.disk_entries as f64);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queue_full_reports_the_requests_beyond_the_free_slots() {
        // (waiting, running, slots, limit) -> refused with `waiting` reported
        let table: [(usize, usize, usize, usize, Option<usize>); 7] = [
            (0, 4, 4, 0, Some(0)),
            (2, 4, 4, 2, Some(2)),
            (3, 2, 4, 1, Some(1)),
            (5, 1, 4, 2, Some(2)),
            (1, 4, 4, 2, None),
            (3, 1, 4, 1, None),
            (4, 1, 4, 1, Some(1)),
        ];
        for (waiting, running, slots, limit, want) in table {
            let got = queue_full(waiting, running, slots, limit);
            assert_eq!(got, want, "queue_full({waiting}, {running}, {slots}, {limit})");
            // what is reported is always the queue minus what the free slots take
            if let Some(reported) = got {
                assert_eq!(reported, waiting.saturating_sub(slots.saturating_sub(running)));
            }
        }
    }

    #[test]
    fn queue_full_never_underflows() {
        let table: [(usize, usize, usize, usize, Option<usize>); 7] = [
            (0, 0, 4, 0, None),
            (2, 1, 4, 0, None),
            (1, 0, 4, 1, None),
            (4, 0, 4, 0, Some(0)),
            (2, 2, 4, 0, Some(0)),
            // defensive: more running than slots (never reachable through the
            // scheduler, but the arithmetic must still not wrap)
            (0, 6, 4, 0, Some(0)),
            (3, 6, 4, 2, Some(3)),
        ];
        for (waiting, running, slots, limit, want) in table {
            assert_eq!(queue_full(waiting, running, slots, limit), want, "queue_full({waiting}, {running}, {slots}, {limit})");
        }
    }

    #[test]
    fn queue_full_boundary() {
        for slots in [1usize, 4, 8] {
            for running in 0..=slots {
                let free = slots - running;
                for limit in [0usize, 1, 3] {
                    // one fewer queued than the limit plus the free slots: taken
                    if limit + free >= 1 {
                        assert_eq!(
                            queue_full(limit + free - 1, running, slots, limit),
                            None,
                            "slots {slots} running {running} limit {limit}"
                        );
                    }
                    // exactly the limit plus the free slots: refused, and all
                    // `limit` of the queued requests are beyond the free slots
                    assert_eq!(
                        queue_full(limit + free, running, slots, limit),
                        Some(limit),
                        "slots {slots} running {running} limit {limit}"
                    );
                }
            }
        }
    }

    #[test]
    fn health_waiting_is_the_scheduler_queue_length() {
        // `publish()` copies `sched.waiting()` (every queued request) to
        // `stats.waiting` -- `/health`'s `waiting_requests` -- and
        // `sched.waiting_choices()` to `stats.waiting_choices`; with
        // `sched.running()` in `stats.running` they obey
        // waiting + waiting_choices + running == active.  (`stats.active` is
        // not written by `publish()`: the worker maintains it from its own
        // `active.len()`, so storing it here only pins the identity, it does
        // not exercise the publish path.)
        let (slots, running, health_waiting, waiting_choices, limit) = (4usize, 2usize, 4usize, 3usize, 2usize);
        let stats = WorkerStats::new(256);
        stats.running.store(running, Ordering::Relaxed);
        stats.waiting.store(health_waiting, Ordering::Relaxed);
        stats.waiting_choices.store(waiting_choices, Ordering::Relaxed);
        stats.active.store(health_waiting + waiting_choices + running, Ordering::Relaxed);
        let (w, c, r, a) = (
            stats.waiting.load(Ordering::Relaxed),
            stats.waiting_choices.load(Ordering::Relaxed),
            stats.running.load(Ordering::Relaxed),
            stats.active.load(Ordering::Relaxed),
        );
        assert_eq!(a, 9);
        assert_eq!(w + c + r, a, "waiting {w} + waiting_choices {c} + running {r} != active {a}");

        // The refusal's `waiting` is the queue minus what the free slots take,
        // so it is strictly less than `waiting_requests` here and does not
        // depend on the waiting `n > 1` choices at all.
        let reported = queue_full(health_waiting, running, slots, limit);
        assert_eq!(reported, Some(2));
        assert!(reported.unwrap() < health_waiting);

        let msg = SubmitError::QueueFull { waiting: 2, limit }.to_string();
        assert!(msg.contains("(2 waiting, --max-queue 2)"), "{msg}");
    }

    #[test]
    fn request_timeout_starts_at_admission() {
        let t0 = Instant::now();
        let timeout = Duration::from_secs(2);
        // Queued (not yet admitted): never expires regardless of wait duration.
        assert!(!is_timed_out(None, t0 + Duration::from_secs(100), timeout, false));
        // Admitted after waiting W = 5 s: gets the full 2 s budget from t0 + 5 s.
        let admitted = Some(t0 + Duration::from_secs(5));
        assert!(!is_timed_out(admitted, t0 + Duration::from_secs(5), timeout, false));
        assert!(!is_timed_out(admitted, t0 + Duration::from_secs(6) + Duration::from_millis(999), timeout, false));
        assert!(is_timed_out(admitted, t0 + Duration::from_secs(7), timeout, false));
        // Already ended by server: does not re-trigger while awaiting reap.
        assert!(!is_timed_out(admitted, t0 + Duration::from_secs(10), timeout, true));
    }
}
