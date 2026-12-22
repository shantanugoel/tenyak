//! The HTTP API: OpenAI's chat completions and completions, and (in
//! [`anthropic`] and [`responses`]) Anthropic's Messages and OpenAI's
//! Responses, which are translated into chat requests and share the chat
//! path (`Api::submit_chat`).  Request parsing, validation, and the
//! streaming and non-streaming response shapes.
//!
//! Deliberately permissive about fields it does not know (OpenAI clients send
//! plenty) and strict about the ones it cannot honour (`best_of` above `n`,
//! `ignore_eos`, `suffix`): they change the *output*, so they are refused
//! with a 400 rather than silently ignored.  Their no-op values are fine.
//!
//! `n` (1..=[`MAX_N`]) on chat completions and completions: the prompt is
//! prefilled once and forked into `n` sequences (see
//! `tenyak_engine::scheduler`, "Forking"), choice `i` sampling with seed
//! `seed + i`.  Each choice has its own `index`, `finish_reason`, logprobs,
//! tool-call parsing, grammar and stop matching; a stream interleaves the
//! choices' chunks.  `usage.prompt_tokens` counts the prompt once,
//! `completion_tokens` sums the choices.
//!
//! Logprobs (see [`crate::logprobs`]): chat `logprobs` / `top_logprobs`,
//! completions `logprobs` (0..20) and `echo` (the prompt's logprobs, with
//! `max_tokens: 0` allowed), vLLM's `prompt_logprobs` on both, and
//! `logit_bias` (`-100` bans a token).  A completions `prompt` may be a list
//! of prompts (strings or token-id lists), answered as one choice each.
//!
//! Structured outputs (chat only, see [`crate::grammar`]): `response_format`
//! `json_object` / `json_schema`, `tool_choice` `required` or a named
//! function, and tools with `strict: true` are enforced with a token mask; a
//! schema the grammar compiler cannot handle is a 400 at submit time.
//!
//! Sampling: `temperature`, `top_p`, `top_k` (`-1` = off, vLLM's convention),
//! `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`
//! (`repeat_penalty` too), `seed`, `min_tokens`.  An omitted one takes the
//! server's default: the checkpoint's `generation_config.json`, overridden by
//! the server's flags.
//!
//! Thinking: `reasoning_effort` (`xhigh`, `high`, `low`, `off`; OpenAI's
//! `none` / `minimal` / `medium` map to `off` / `low` / `high`),
//! `enable_thinking`, `preserve_thinking` — top level, inside
//! `chat_template_kwargs` (vLLM's and the model card's way, which wins), or
//! as `reasoning: {"effort": ...}`.
//!
//! Robustness: `--max-queue` (429 + `Retry-After` when that many requests
//! already wait for a slot), `--request-timeout` (a stream ends with an error
//! event, a non-streamed request with a 504), a graceful shutdown ([`Api::drain`]:
//! `/health` answers 503 `draining`, new generation requests 503, running ones
//! finish or end with `finish_reason: "abort"` after the grace), and vLLM's
//! `/tokenize` / `/detokenize`.
//!
//! Media: `image_url` / `image` and `video_url` / `video` content parts, by
//! data URL, `http(s)` URL or allowed local file (see [`crate::media`]).
//! Video sampling can be steered with `mm_processor_kwargs: {"fps": ...}` or
//! `{"num_frames": ...}`, or the same keys on the content part.

pub mod anthropic;
mod chat;
mod completions;
pub mod responses;
mod sse;

pub use chat::{ChatRequest, Thinking};
pub(crate) use chat::{Call, Ending, Piece};
pub use completions::CompletionRequest;

use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::{json, Map, Value};
use tenyak_tokenizer::{ReasoningEffort, Tokenizer};

use crate::generate::{Finish, GenEvent, Timings};
use crate::grammar::Grammars;
use crate::http::{Conn, Handler, Request, Response};
use crate::images::ImageProcessor;
use crate::logprobs::{json_logprob, token_text, LogprobsMode, TokenLogprob, MAX_TOP};
use crate::media::MediaPolicy;
use crate::metrics::Rejection;
use crate::sampler::SamplingParams;
use crate::stop::StopSpec;
use crate::video::{NoVideoProcessor, VideoProcessor};
use crate::worker::{SubmitError, WorkerHandle};

use sse::Next;

/// `--responses-store`'s default.
pub const DEFAULT_RESPONSES_KEPT: usize = responses::DEFAULT_KEPT;

/// The most choices (`n`) one request may ask for.  More than the slot
/// count is fine: the choices that find no free slot start as slots free up.
pub const MAX_N: usize = 16;

/// Everything the HTTP layer needs that is not the engine.
pub struct Api {
    pub worker: WorkerHandle,
    pub tok: Arc<Tokenizer>,
    pub model_id: String,
    pub processor: Arc<dyn ImageProcessor>,
    pub video: Arc<dyn VideoProcessor>,
    /// Where media may be fetched from.
    pub media: MediaPolicy,
    /// The checkpoint's `image_token_id`, when it has one.
    pub image_token_id: Option<u32>,
    /// The checkpoint's `video_token_id`, when it has one.
    pub video_token_id: Option<u32>,
    /// `vision_config.spatial_merge_size`, for the placeholder expansion.
    pub spatial_merge: usize,
    /// The engine's `max_len`: a prompt plus its completion must fit.
    pub max_len: usize,
    /// The engine's vocabulary size, for validating token-id prompts.
    pub vocab: usize,
    /// The engine's own end-of-sequence token.
    pub engine_eos: u32,
    /// Additional EOS token ids from `generation_config.json`.
    pub config_eos: Vec<u32>,
    /// Sampling defaults: the checkpoint's `generation_config.json`, then the
    /// server's flags.
    ///
    /// The model ships `temperature 1.0, top_k 20, top_p 0.95`.  The OpenAI
    /// defaults are `temperature 1, top_p 1, top_k 0`, which is pure ancestral
    /// sampling over a 248k vocabulary and measurably worse.  A request that
    /// omits a parameter should get the checkpoint's own choice, not OpenAI's
    /// placeholder, so these are the defaults.
    pub defaults: ModelDefaults,
    /// Thinking defaults for chat requests that do not say.
    pub chat_defaults: ChatDefaults,
    /// `max_tokens` when a request does not say; `None` fills the context.
    pub default_max_tokens: Option<usize>,
    /// The largest `max_tokens` accepted; `None` means only the context bounds it.
    pub max_max_tokens: Option<usize>,
    /// When set, requests must carry `Authorization: Bearer <key>`.
    pub api_key: Option<String>,
    /// Which distribution `logprobs` describe (`--logprobs-mode`).
    pub logprobs_mode: LogprobsMode,
    /// `--max-queue` and `--request-timeout`, as the engine thread enforces
    /// them (here for `/health` and the error messages).
    pub max_queue: Option<usize>,
    pub request_timeout: Option<Duration>,
    /// Set once a graceful shutdown has begun.
    draining: AtomicBool,
    /// Generation requests between arriving and their last byte written.
    inflight: AtomicUsize,
    /// `/v1/responses`: how many finished responses are kept in memory for
    /// `previous_response_id` (`--responses-store`; 0 keeps none).
    pub responses_kept: usize,
    responses: responses::Store,
    /// The grammar compiler, built on the first constrained request.
    grammars: std::sync::OnceLock<Grammars>,
    counter: AtomicU64,
    created: u64,
}

/// The sampling defaults: what `generation_config.json` declares, then the
/// server's flags on top.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelDefaults {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub repetition_penalty: f32,
}

impl Default for ModelDefaults {
    fn default() -> Self {
        // OpenAI's defaults, used only when the checkpoint declares none.
        ModelDefaults {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            repetition_penalty: 1.0,
        }
    }
}

impl ModelDefaults {
    /// The checkpoint's own defaults before `generation_config.json` or the
    /// server's flags: the architecture's `ModelCaps::sampling_defaults`.
    fn checkpoint_defaults(model_dir: &std::path::Path) -> Self {
        match tenyak_model::ModelConfig::from_dir(model_dir) {
            Ok(model) => match model.caps().sampling_defaults {
                Some(d) => ModelDefaults {
                    temperature: d.temperature,
                    top_p: d.top_p,
                    min_p: d.min_p,
                    ..Self::default()
                },
                None => Self::default(),
            },
            Err(_) => Self::default(),
        }
    }

    /// Read `<model-dir>/generation_config.json`, over the checkpoint's own defaults.
    ///
    /// A missing or malformed file is not an error: the checkpoint's defaults
    /// (or OpenAI's when it declares none) are a reasonable fallback, and
    /// refusing to serve because of an optional metadata file would be worse
    /// than serving with them.
    pub fn load(model_dir: &std::path::Path) -> Self {
        let d = Self::checkpoint_defaults(model_dir);
        let path = model_dir.join("generation_config.json");
        let Ok(text) = std::fs::read_to_string(&path) else {
            return d;
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
            return d;
        };
        let f = |k: &str, dflt: f32| v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(dflt);
        ModelDefaults {
            temperature: f("temperature", d.temperature),
            top_p: f("top_p", d.top_p),
            top_k: v.get("top_k").and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(d.top_k),
            min_p: f("min_p", d.min_p),
            presence_penalty: f("presence_penalty", d.presence_penalty),
            frequency_penalty: f("frequency_penalty", d.frequency_penalty),
            repetition_penalty: f("repetition_penalty", d.repetition_penalty),
        }
    }

    /// `generation_config.eos_token_id`, which is a list for this checkpoint:
    /// `[248046 (<|im_end|>), 248044 (<|endoftext|>)]`.  `text_config.eos_token_id`
    /// alone is only 248044, so stopping on it would run past the chat
    /// terminator.
    pub fn eos_ids(model_dir: &std::path::Path) -> Vec<u32> {
        let path = model_dir.join("generation_config.json");
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Vec::new();
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
            return Vec::new();
        };
        match v.get("eos_token_id") {
            Some(serde_json::Value::Number(n)) => {
                n.as_u64().map(|x| vec![x as u32]).unwrap_or_default()
            }
            Some(serde_json::Value::Array(a)) => {
                a.iter().filter_map(|x| x.as_u64()).map(|x| x as u32).collect()
            }
            _ => Vec::new(),
        }
    }

    /// A request's sampling parameters: what it set, the defaults for the rest.
    pub fn sampling(&self, f: &SamplingFields) -> Result<SamplingParams, String> {
        let top_k = match f.top_k {
            None => self.top_k,
            Some(-1) | Some(0) => 0,
            Some(k) if k > 0 => k as usize,
            Some(k) => return Err(format!("top_k must be -1 (off), 0 (off) or positive, got {k}")),
        };
        let p = SamplingParams {
            temperature: f.temperature.unwrap_or(self.temperature),
            top_p: f.top_p.unwrap_or(self.top_p),
            top_k,
            min_p: f.min_p.unwrap_or(self.min_p),
            repetition_penalty: f.repetition_penalty.unwrap_or(self.repetition_penalty),
            presence_penalty: f.presence_penalty.unwrap_or(self.presence_penalty),
            frequency_penalty: f.frequency_penalty.unwrap_or(self.frequency_penalty),
        };
        p.validate()?;
        Ok(p)
    }
}

/// Thinking defaults the server applies when a chat request does not say.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ChatDefaults {
    /// `None` leaves it to the model (`high`).
    pub reasoning_effort: Option<ReasoningEffort>,
    /// `None` leaves it to the model (on).
    pub preserve_thinking: Option<bool>,
}

/// `reasoning_effort` as clients send it: supports all levels across Qwen4
/// (`xhigh`, `high`, `low`, `off`) and Inkling2 (`xhigh`, `high`, `medium`,
/// `low`, `minimal`, `off`), plus OpenAI aliases (`max`, `none`).
pub fn parse_effort(s: &str) -> Result<ReasoningEffort, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "xhigh" | "max" => Ok(ReasoningEffort::XHigh),
        "high" => Ok(ReasoningEffort::High),
        "medium" => Ok(ReasoningEffort::Medium),
        "low" => Ok(ReasoningEffort::Low),
        "minimal" => Ok(ReasoningEffort::Minimal),
        "off" | "none" => Ok(ReasoningEffort::Off),
        other => Err(format!(
            "unsupported reasoning_effort {other:?}: expected one of xhigh, max, high, medium, low, minimal, off, none"
        )),
    }
}

impl Api {
    pub fn new(
        worker: WorkerHandle,
        tok: Arc<Tokenizer>,
        model_id: String,
        processor: Arc<dyn ImageProcessor>,
    ) -> Self {
        Api {
            worker,
            tok,
            model_id,
            processor,
            video: Arc::new(NoVideoProcessor),
            media: MediaPolicy::default(),
            image_token_id: None,
            video_token_id: None,
            spatial_merge: 2,
            max_len: 4096,
            vocab: 0,
            engine_eos: 0,
            config_eos: Vec::new(),
            defaults: ModelDefaults::default(),
            chat_defaults: ChatDefaults::default(),
            default_max_tokens: None,
            max_max_tokens: None,
            api_key: None,
            logprobs_mode: LogprobsMode::Raw,
            max_queue: None,
            request_timeout: None,
            draining: AtomicBool::new(false),
            inflight: AtomicUsize::new(0),
            responses_kept: responses::DEFAULT_KEPT,
            responses: responses::Store::default(),
            grammars: std::sync::OnceLock::new(),
            counter: AtomicU64::new(0),
            created: now(),
        }
    }

    pub(super) fn next_id(&self, prefix: &str) -> String {
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}-{}-{:x}", self.created, n)
    }

    // ------------------------------------------------------------ routes

    fn health(&self, conn: &mut Conn) -> io::Result<()> {
        let s = self.worker.stats();
        let m = &s.metrics;
        let draining = self.draining.load(Ordering::SeqCst);
        let disk = json!({
            "enabled": self.worker.info().prefix_store_disk_bytes > 0,
            "budget_bytes": self.worker.info().prefix_store_disk_bytes,
            "used_bytes": s.store_disk_used.load(Ordering::Relaxed),
            "entries": s.store_disk_entries.load(Ordering::Relaxed),
            "points": s.store_disk_points.load(Ordering::Relaxed),
            "writes": m.store_disk_writes.load(Ordering::Relaxed),
            "hits": m.store_disk_hits.load(Ordering::Relaxed),
            "hit_tokens": m.store_disk_tokens.load(Ordering::Relaxed),
            "evictions": m.store_disk_evictions.load(Ordering::Relaxed),
            "expired": s.store_disk_expired.load(Ordering::Relaxed),
            "corrupt": m.store_disk_corrupt.load(Ordering::Relaxed),
            "skipped": s.store_disk_skipped.load(Ordering::Relaxed),
        });
        let store = json!({
            "enabled": self.worker.info().prefix_store_bytes > 0 || self.worker.info().prefix_store_disk_bytes > 0,
            "budget_bytes": self.worker.info().prefix_store_bytes,
            "used_bytes": s.store_used.load(Ordering::Relaxed),
            "entries": s.store_entries.load(Ordering::Relaxed),
            "points": s.store_points.load(Ordering::Relaxed),
            "hits": m.store_hits.load(Ordering::Relaxed),
            "hit_tokens": m.store_tokens.load(Ordering::Relaxed),
            "saves": m.store_saves.load(Ordering::Relaxed),
            "evictions": m.store_evictions.load(Ordering::Relaxed),
            "superseded": s.store_superseded.load(Ordering::Relaxed),
            "skipped": s.store_skipped.load(Ordering::Relaxed),
            "disk": disk,
        });
        let body = json!({
            "status": if draining { "draining" } else { "ok" },
            "model": self.model_id,
            "max_queue": self.max_queue,
            "active_requests": s.active.load(Ordering::Relaxed),
            "running_requests": s.running.load(Ordering::Relaxed),
            "waiting_requests": s.waiting.load(Ordering::Relaxed),
            "waiting_choices": s.waiting_choices.load(Ordering::Relaxed),
            // the longest any request has waited for a slot since start, in
            // milliseconds (0: none has had to wait); it never decays, so a
            // rising value says the queue, not the model, is the slow part
            "max_queue_ms": s.max_queue_us.load(Ordering::Relaxed) as f64 / 1000.0,
            "steps": s.steps.load(Ordering::Relaxed),
            "rows": s.rows.load(Ordering::Relaxed),
            "failed_requests": s.failed.load(Ordering::Relaxed),
            "kv_cache": {
                "pooled": self.worker.info().kv_budget.is_some(),
                "dtype": self.worker.info().kv_dtype.name(),
                "budget_bytes": self.worker.info().kv_budget,
                "used_bytes": s.kv_used.load(Ordering::Relaxed),
                "running_bytes": s.kv_running.load(Ordering::Relaxed),
                "preemptions": m.preemptions.load(Ordering::Relaxed),
                "evictions": m.kv_evictions.load(Ordering::Relaxed),
                "unfit": s.kv_unfit.load(Ordering::Relaxed),
            },
            "prefix_cache": {
                "enabled": self.worker.info().prefix_checkpoints.is_some(),
                "hits": s.prefix_hits.load(Ordering::Relaxed),
                "misses": s.prefix_misses.load(Ordering::Relaxed),
                "cached_tokens": m.prefix_hits.load(Ordering::Relaxed),
                "prompt_tokens": m.prefix_queries.load(Ordering::Relaxed),
                "copies": m.prefix_copies.load(Ordering::Relaxed),
                "copied_tokens": s.prefix_copied_tokens.load(Ordering::Relaxed),
                "waits": s.prefix_waits.load(Ordering::Relaxed),
                "evictions": m.prefix_evictions.load(Ordering::Relaxed),
                "reply_snapshots": m.prefix_reply_snapshots.load(Ordering::Relaxed),
                "reply_hits": m.prefix_reply_hits.load(Ordering::Relaxed),
                // cached tokens a slot held that were discarded for a
                // shallower resume (or a miss) and not kept by the store
                "discards": m.prefix_discards.load(Ordering::Relaxed),
                "lost_tokens": m.prefix_lost_tokens.load(Ordering::Relaxed),
                "store": store,
            },
        });
        // 503 while draining, so a load balancer stops sending work here
        conn.send(&Response::json(if draining { 503 } else { 200 }, &body))
    }

    // ------------------------------------------------------------ lifecycle

    /// A graceful shutdown: stop taking generation requests (503), let the
    /// ones in flight finish for up to `grace`, then cancel the rest (each
    /// ends with `finish_reason: "abort"`, or a 503 if not streamed) and
    /// wait for their last bytes to be written.  Returns once no generation
    /// request is left, or 10 s after the cancel at most.
    pub fn drain(&self, grace: Duration) {
        self.draining.store(true, Ordering::SeqCst);
        let inflight = || self.inflight.load(Ordering::SeqCst);
        let t0 = Instant::now();
        eprintln!("[tenyak] draining: {} requests in flight, up to {:.1} s to finish", inflight(), grace.as_secs_f64());
        while inflight() > 0 && t0.elapsed() < grace {
            std::thread::sleep(Duration::from_millis(20));
        }
        if inflight() > 0 {
            eprintln!("[tenyak] grace over: cancelling {} requests", inflight());
            self.worker.abort_all();
            let t1 = Instant::now();
            while inflight() > 0 && t1.elapsed() < Duration::from_secs(10) {
                std::thread::sleep(Duration::from_millis(20));
            }
        }
        eprintln!("[tenyak] drained in {:.2} s", t0.elapsed().as_secs_f64());
    }

    /// The answer to a request the engine thread did not take.
    pub(super) fn submit_error(&self, e: SubmitError) -> Response {
        match e {
            SubmitError::QueueFull { .. } => {
                error(429, "rate_limit_exceeded", &e.to_string()).with_header("Retry-After", "1")
            }
            SubmitError::ShuttingDown => self.shutting_down(),
            SubmitError::Refused(m) => error(400, "invalid_request_error", &m),
        }
    }

    pub(super) fn shutting_down(&self) -> Response {
        error(503, "service_unavailable", "the server is shutting down").with_header("Retry-After", "5")
    }

    pub(super) fn timeout_message(&self, generated: usize) -> String {
        let t = self.request_timeout.map_or(0.0, |t| t.as_secs_f64());
        format!("the request did not finish within the server's --request-timeout of {t} s ({generated} tokens generated)")
    }

    pub(super) fn timeout_error(&self, generated: usize) -> Value {
        json!({
            "error": {
                "message": self.timeout_message(generated),
                "type": "timeout_error",
                "param": Value::Null,
                "code": "request_timeout",
            }
        })
    }

    fn metrics(&self, conn: &mut Conn) -> io::Result<()> {
        let body = self.worker.stats().metrics.render(&self.model_id);
        conn.send(&Response {
            status: 200,
            headers: vec![("Content-Type".into(), "text/plain; version=0.0.4; charset=utf-8".into())],
            body: body.into_bytes(),
        })
    }

    /// One log line per finished request.
    pub(super) fn log_done(&self, id: u64, finish: &str, prompt_tokens: usize, t: &Timings) {
        let rate = |n: usize, ms: f64| if ms > 0.0 { n as f64 * 1e3 / ms } else { 0.0 };
        eprintln!(
            "[tenyak] request {id}: prompt {prompt_tokens} (cached {}), generated {}, queue {:.1} ms, ttft {:.1} ms, \
             prefill {:.0} tok/s, decode {:.1} tok/s, drafts {}/{} accepted, {finish}",
            t.cache_n,
            t.predicted_n,
            t.queue_ms,
            t.ttft_ms,
            rate(t.prompt_n, t.prompt_ms),
            rate(t.predicted_n, t.predicted_ms),
            t.draft_n_accepted,
            t.draft_n,
        );
    }

    fn models(&self, conn: &mut Conn) -> io::Result<()> {
        let body = json!({
            "object": "list",
            "data": [{
                "id": self.model_id,
                "object": "model",
                "created": self.created,
                "owned_by": "tenyak",
                "max_model_len": self.max_len,
            }],
        });
        conn.send(&Response::json(200, &body))
    }

    // ------------------------------------------------------------ tokenize

    /// vLLM's `/tokenize`: `{"prompt": text}` counts what `/v1/completions`
    /// feeds the engine for that text; `{"messages": [...]}` with the chat
    /// endpoint's template options (`tools`, `tool_choice`, the thinking
    /// switches, `chat_template_kwargs`, media and `mm_processor_kwargs`)
    /// plus `add_generation_prompt` counts what `/v1/chat/completions` feeds
    /// it, media placeholders expanded.
    fn tokenize(&self, req: &Request, conn: &mut Conn) -> io::Result<()> {
        let bad = |m: &str| error(400, "invalid_request_error", m);
        let body = match req.json() {
            Ok(v) => v,
            Err(e) => return conn.send(&bad(&e)),
        };
        let f: TokenizeFields = match serde_json::from_value(body.clone()) {
            Ok(v) => v,
            Err(e) => return conn.send(&bad(&format!("could not parse the request: {e}"))),
        };
        let has_messages = !matches!(body.get("messages"), None | Some(Value::Null));
        let tokens = match (&f.prompt, has_messages) {
            (Some(Value::String(text)), false) => {
                if f.add_generation_prompt.is_some() || f.continue_final_message.is_some() {
                    return conn.send(&bad("add_generation_prompt and continue_final_message go with messages, not prompt"));
                }
                self.tok
                    .encode_prompt(text, f.add_special_tokens.unwrap_or(true))
            }
            (Some(_), false) => return conn.send(&bad("prompt must be a string")),
            (None, true) => {
                if f.continue_final_message == Some(true) {
                    return conn.send(&bad("continue_final_message is not supported (nor by /v1/chat/completions)"));
                }
                if !matches!(f.chat_template, None | Some(Value::Null)) {
                    return conn.send(&bad("a custom chat_template is not supported; the checkpoint's own template is used"));
                }
                let parsed: ChatRequest = match serde_json::from_value(body) {
                    Ok(v) => v,
                    Err(e) => return conn.send(&bad(&format!("could not parse the request: {e}"))),
                };
                if parsed.messages.is_empty() {
                    return conn.send(&bad("`messages` must not be empty"));
                }
                let thinking = match parsed.thinking(&self.chat_defaults) {
                    Ok(t) => t,
                    Err(e) => return conn.send(&bad(&e)),
                };
                match self.chat_prompt(&parsed, &thinking, f.add_generation_prompt.unwrap_or(true)) {
                    Ok(p) => p.tokens,
                    Err(resp) => return conn.send(&resp),
                }
            }
            _ => return conn.send(&bad("give exactly one of prompt or messages")),
        };
        let strs = f.return_token_strs.unwrap_or(false).then(|| {
            tokens.iter().map(|&t| token_text(&self.token_bytes(t))).collect::<Vec<_>>()
        });
        conn.send(&Response::json(
            200,
            &json!({
                "count": tokens.len(),
                "max_model_len": self.max_len,
                "tokens": tokens,
                "token_strs": strs,
            }),
        ))
    }

    /// vLLM's `/detokenize`: `{"tokens": [ids]}` -> `{"prompt": text}`,
    /// control tokens written out.
    fn detokenize(&self, req: &Request, conn: &mut Conn) -> io::Result<()> {
        let bad = |m: &str| error(400, "invalid_request_error", m);
        let body = match req.json() {
            Ok(v) => v,
            Err(e) => return conn.send(&bad(&e)),
        };
        let Some(Value::Array(items)) = body.get("tokens") else {
            return conn.send(&bad("tokens must be an array of token ids"));
        };
        let mut ids = Vec::with_capacity(items.len());
        for v in items {
            match v.as_u64() {
                Some(t) if (t as usize) < self.vocab => ids.push(t as u32),
                _ => return conn.send(&bad(&format!("token {v} is not an id in this model's vocabulary of {}", self.vocab))),
            }
        }
        conn.send(&Response::json(200, &json!({"prompt": self.tok.decode(&ids)})))
    }

    // ------------------------------------------------------------ logprobs

    pub(super) fn token_bytes(&self, id: u32) -> Vec<u8> {
        self.tok.decode_bytes(&[id])
    }

    /// vLLM's `prompt_logprobs`: `null` for the first token, then per token
    /// `{"<id>": {"logprob", "rank", "decoded_token"}}` for the token itself
    /// and its `k` most likely alternatives.
    pub(super) fn vllm_prompt_logprobs(&self, lps: &[Option<TokenLogprob>], k: usize) -> Value {
        let entry = |id: u32, x: f32, rank: usize| {
            json!({"logprob": json_logprob(x), "rank": rank, "decoded_token": token_text(&self.token_bytes(id))})
        };
        Value::Array(
            lps.iter()
                .map(|lp| match lp {
                    None => Value::Null,
                    Some(lp) => {
                        let mut m = Map::new();
                        m.insert(lp.token.to_string(), entry(lp.token, lp.logprob, lp.rank));
                        for (r, &(t, x)) in lp.top.iter().take(k).enumerate() {
                            m.entry(t.to_string()).or_insert(entry(t, x, r + 1));
                        }
                        Value::Object(m)
                    }
                })
                .collect(),
        )
    }

    // ------------------------------------------------- other APIs' plumbing

    /// An id with `prefix`, unique within this server's life.
    pub(crate) fn uid(&self, prefix: &str) -> String {
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}_{:x}{n:06x}", self.created)
    }

    // ------------------------------------------------------------ plumbing

    /// Drain a non-streaming request of `n` choices, cancelling it if the
    /// client leaves.  Returns each choice's `Done`, in index order, and,
    /// when it asked for them, the prompt's logprobs.  A choice that timed
    /// out or was shut down answers for the request (every choice shares its
    /// deadline and its shutdown).
    #[allow(clippy::type_complexity)]
    pub(super) fn collect(
        &self,
        conn: &mut Conn,
        id: u64,
        rx: Receiver<GenEvent>,
        n: usize,
    ) -> Result<(Vec<GenEvent>, Option<Vec<Option<TokenLogprob>>>), Response> {
        let mut prompt = None;
        let mut done: Vec<Option<GenEvent>> = (0..n).map(|_| None).collect();
        let mut left = n;
        // every choice shares the deadline: a 504 once they have all ended,
        // counting all their tokens
        let mut timed_out = false;
        loop {
            match self.next_event(conn, id, &rx) {
                Next::Event(ev) => match *ev {
                    GenEvent::Prompt { logprobs } => prompt = Some(logprobs),
                    GenEvent::Token { .. } => {}
                    GenEvent::Done { finish: Finish::Shutdown, .. } => return Err(self.shutting_down()),
                    ev @ GenEvent::Done { .. } => {
                        let GenEvent::Done { index, finish, .. } = ev else { unreachable!() };
                        if let Some(slot @ None) = done.get_mut(index) {
                            timed_out |= finish == Finish::Timeout;
                            *slot = Some(ev);
                            left -= 1;
                        }
                        if left == 0 {
                            let done: Vec<GenEvent> = done.into_iter().flatten().collect();
                            if timed_out {
                                let generated = done
                                    .iter()
                                    .map(|d| match d {
                                        GenEvent::Done { completion_tokens, .. } => *completion_tokens,
                                        _ => 0,
                                    })
                                    .sum();
                                eprintln!("[tenyak] request {id}: {}", self.timeout_message(generated));
                                return Err(Response::json(504, &self.timeout_error(generated)));
                            }
                            return Ok((done, prompt));
                        }
                    }
                    GenEvent::Failed { message } => return Err(error(500, "server_error", &message)),
                },
                Next::Idle => continue,
                Next::Gone => {
                    return Err(error(499, "client_closed_request", "the client went away"))
                }
                Next::Closed => {
                    return Err(error(
                        500,
                        "server_error",
                        "the engine stopped before finishing this request",
                    ))
                }
            }
        }
    }

    pub(super) fn stop_tokens(&self, extra: &[u32]) -> Vec<u32> {
        let mut v: Vec<u32> = vec![self.engine_eos];
        v.extend_from_slice(&self.config_eos);
        for &name in self.tok.chat_format().stop_token_names() {
            if let Some(id) = self.tok.special_token_id(name) {
                v.push(id);
            }
        }
        if let Some(id) = self.tok.eos_id() {
            v.push(id);
        }
        v.extend_from_slice(extra);
        v.sort_unstable();
        v.dedup();
        v
    }

    /// The completion budget for a request of `prompt` tokens.
    ///
    /// Without `max_tokens` a request may fill the context (or the server's
    /// `--default-max-tokens`, if set).  When `prompt + max_tokens` exceeds
    /// `--max-len`, `max_tokens` is treated as an output upper bound and
    /// clamped to the remaining context room (finishing with
    /// `finish_reason: "length"`), as long as at least `MIN_CLAMP_ROOM`
    /// tokens remain.  When the prompt fills the context or leaves fewer than
    /// `MIN_CLAMP_ROOM` tokens for an over-budget request, it is refused with
    /// `context_length_exceeded`.  `--max-max-tokens`, when set, still refuses
    /// any larger `max_tokens` before clamping.
    ///
    /// `max_tokens: 0` is allowed only for a request that wants the prompt's
    /// logprobs (`allow_zero`): lm-eval-harness's loglikelihood pattern.
    pub(super) fn max_new_tokens(&self, asked: Option<usize>, prompt: usize, allow_zero: bool) -> Result<usize, Response> {
        resolve_max_new_tokens(self.max_len, self.default_max_tokens, self.max_max_tokens, asked, prompt, allow_zero)
    }

    /// `Authorization: Bearer <key>` (or `x-api-key`), when the server has one.
    fn authorised(&self, req: &Request) -> bool {
        let Some(key) = &self.api_key else {
            return true;
        };
        let bearer = req
            .header("authorization")
            .and_then(|h| h.strip_prefix("Bearer ").or_else(|| h.strip_prefix("bearer ")))
            .map(str::trim);
        let given = bearer.or_else(|| req.header("x-api-key").map(str::trim));
        given.is_some_and(|g| constant_time_eq(g.as_bytes(), key.as_bytes()))
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

/// Counts a generation request in flight for as long as it lives.
struct InFlight<'a>(&'a AtomicUsize);

impl<'a> InFlight<'a> {
    fn enter(n: &'a AtomicUsize) -> Self {
        n.fetch_add(1, Ordering::SeqCst);
        InFlight(n)
    }
}

impl Drop for InFlight<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

impl Handler for Api {
    fn handle(&self, req: &Request, conn: &mut Conn) -> io::Result<()> {
        let path = req.path.trim_end_matches('/');
        // `/metrics` carries no request content, so it is open like `/health`
        let public = matches!(path, "/health" | "/healthz" | "" | "/metrics");
        if self.draining.load(Ordering::SeqCst) {
            // keep-alive clients reconnect, and find another server
            conn.close_after();
        }
        // Anthropic's clients get Anthropic's error shape
        let shape = |r: Response| if path.starts_with("/v1/messages") { anthropic::error_shape(r) } else { r };
        if !public && !self.authorised(req) {
            return conn.send(&shape(error(401, "authentication_error", "missing or wrong API key")));
        }
        let generate = req.method == "POST"
            && matches!(path, "/v1/chat/completions" | "/v1/completions" | "/v1/messages" | "/v1/responses");
        // counted before the draining check, so a drain that finds none in
        // flight cannot miss one that is about to start
        let _inflight = generate.then(|| InFlight::enter(&self.inflight));
        if generate && self.draining.load(Ordering::SeqCst) {
            self.worker.stats().metrics.rejected(Rejection::Draining);
            return conn.send(&shape(self.shutting_down()));
        }
        match (req.method.as_str(), path) {
            ("GET", "/health") | ("GET", "/healthz") | ("GET", "") => self.health(conn),
            ("GET", "/metrics") => self.metrics(conn),
            ("GET", "/v1/models") => self.models(conn),
            ("POST", "/v1/chat/completions") => self.chat(req, conn),
            ("POST", "/v1/completions") => self.completions(req, conn),
            ("POST", "/v1/messages") => self.messages(req, conn),
            ("POST", "/v1/messages/count_tokens") => self.count_tokens(req, conn),
            ("POST", "/v1/responses") => self.responses(req, conn),
            ("POST", "/tokenize") | ("POST", "/v1/tokenize") => self.tokenize(req, conn),
            ("POST", "/detokenize") | ("POST", "/v1/detokenize") => self.detokenize(req, conn),
            ("GET", _) => conn.send(&shape(error(
                404,
                "invalid_request_error",
                &format!("no such endpoint: {} {}", req.method, req.path),
            ))),
            _ => conn.send(&shape(error(
                405,
                "invalid_request_error",
                &format!("{} is not allowed on {}", req.method, req.path),
            ))),
        }
    }
}

// ---------------------------------------------------------------- requests

/// The sampling fields both endpoints take.
#[derive(Debug, Default, Deserialize)]
pub struct SamplingFields {
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    /// vLLM's extension; `0`, `-1` or absent-with-no-default means "off".
    #[serde(default)]
    pub top_k: Option<i64>,
    /// vLLM's extension.
    #[serde(default)]
    pub min_p: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    /// vLLM's extension (`repeat_penalty` is llama.cpp's name for it).
    #[serde(default, alias = "repeat_penalty")]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub seed: Option<i64>,
    /// vLLM's extension: end-of-sequence tokens are suppressed until this many
    /// tokens have been generated.
    #[serde(default)]
    pub min_tokens: Option<usize>,
    /// vLLM's extension; only `false` is accepted.
    #[serde(default)]
    pub ignore_eos: Option<bool>,
}

impl SamplingFields {
    pub(super) fn validate(&self) -> Result<(), String> {
        if self.ignore_eos == Some(true) {
            return Err("ignore_eos is not implemented".into());
        }
        Ok(())
    }

    pub(super) fn min_tokens(&self, max_new: usize) -> Result<usize, String> {
        let m = self.min_tokens.unwrap_or(0);
        if m > max_new {
            return Err(format!("min_tokens {m} is larger than max_tokens {max_new}"));
        }
        Ok(m)
    }
}

/// `/tokenize`'s own fields; the chat ones are read as a [`ChatRequest`].
#[derive(Debug, Default, Deserialize)]
struct TokenizeFields {
    #[serde(default)]
    prompt: Option<Value>,
    /// Whether a text prompt gets the tokenizer family's leading BOS (default
    /// true; Qwen4 and Inkling-2 add none, Mistral adds `<s>`).
    #[serde(default)]
    add_special_tokens: Option<bool>,
    #[serde(default)]
    add_generation_prompt: Option<bool>,
    #[serde(default)]
    continue_final_message: Option<bool>,
    #[serde(default)]
    return_token_strs: Option<bool>,
    #[serde(default)]
    chat_template: Option<Value>,
}

#[derive(Debug, Default, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

/// A value that asks for nothing: absent, `null`, `false`, `0`, `{}` or `[]`.
pub(super) fn is_noop(v: &Option<Value>) -> bool {
    match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => true,
        Some(Value::Number(n)) => n.as_f64() == Some(0.0),
        Some(Value::Object(o)) => o.is_empty(),
        Some(Value::Array(a)) => a.is_empty(),
        _ => false,
    }
}

/// The number of choices `n` asks for (`1..=MAX_N`), with `best_of`.
pub(super) fn choice_count(n: Option<u32>, best_of: Option<u32>) -> Result<usize, String> {
    let n = n.unwrap_or(1) as usize;
    if n == 0 || n > MAX_N {
        return Err(format!("n must be in 1..={MAX_N}, got {n}"));
    }
    if let Some(b) = best_of {
        if b as usize != n {
            return Err(format!(
                "best_of = {b} is not supported: only best_of = n ({n}), which returns every candidate; \
                 ranking more candidates than are returned is not implemented"
            ));
        }
    }
    Ok(n)
}

/// A count of alternatives (`top_logprobs`, completions' `logprobs`,
/// `prompt_logprobs`): absent or `null` is `None`, else an integer in
/// `0..=MAX_TOP`.
pub(super) fn logprob_count(v: &Option<Value>, name: &str) -> Result<Option<usize>, String> {
    match v {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => match n.as_u64() {
            Some(k) if k as usize <= MAX_TOP => Ok(Some(k as usize)),
            _ => Err(format!("{name} must be an integer in 0..={MAX_TOP}, got {n}")),
        },
        Some(other) => Err(format!("{name} must be an integer in 0..={MAX_TOP}, got {other}")),
    }
}

/// What a request asks for in logprobs.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LogprobAsk {
    /// Alternatives per emitted token, when the emitted tokens' logprobs are
    /// asked for.
    pub sampled: Option<usize>,
    /// Completions' `echo`: the prompt is part of the returned text, and of
    /// its `logprobs` when `sampled` is set.
    pub echo: bool,
    /// vLLM's `prompt_logprobs`.
    pub prompt: Option<usize>,
}

impl LogprobAsk {
    /// Alternatives per prompt position to compute, when any are needed.
    pub(super) fn prompt_top(&self) -> Option<usize> {
        let echo = if self.echo { self.sampled } else { None };
        match (echo, self.prompt) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        }
    }
}

/// `logit_bias`: `{"<token id>": bias}` with every id in the vocabulary and
/// every bias in `[-100, 100]`.
pub(super) fn parse_logit_bias(v: &Option<Value>, vocab: usize) -> Result<Vec<(u32, f32)>, String> {
    let obj = match v {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Object(o)) => o,
        Some(other) => return Err(format!("logit_bias must be an object of token id -> bias, got {other}")),
    };
    let mut out = Vec::with_capacity(obj.len());
    for (k, b) in obj {
        let id: u32 = k.trim().parse().map_err(|_| format!("logit_bias: {k:?} is not a token id"))?;
        if id as usize >= vocab {
            return Err(format!("logit_bias: token {id} is outside this model's vocabulary of {vocab}"));
        }
        let b = b.as_f64().filter(|b| b.is_finite() && (-100.0..=100.0).contains(b));
        let Some(b) = b else {
            return Err(format!("logit_bias: the bias for token {id} must be a number in [-100, 100]"));
        };
        out.push((id, b as f32));
    }
    Ok(out)
}

pub(super) fn parse_stops(
    stop: &Option<Value>,
    token_ids: &Option<Vec<u32>>,
    include_stop: bool,
) -> Result<StopSpec, String> {
    let mut texts = Vec::new();
    match stop {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => texts.push(s.clone()),
        Some(Value::Array(items)) => {
            for it in items {
                match it.as_str() {
                    Some(s) => texts.push(s.to_string()),
                    None => return Err("every entry of `stop` must be a string".into()),
                }
            }
        }
        Some(other) => return Err(format!("`stop` must be a string or an array, got {other}")),
    }
    if texts.iter().any(|t| t.is_empty()) {
        return Err("`stop` entries must not be empty".into());
    }
    if texts.len() > 16 {
        return Err("at most 16 stop strings are supported".into());
    }
    Ok(StopSpec {
        token_seqs: token_ids.clone().map(|v| v.into_iter().map(|t| vec![t]).collect()).unwrap_or_default(),
        texts,
        include_stop,
    })
}

// ---------------------------------------------------------------- helpers

/// The `usage` object: OpenAI's, with the prompt tokens the prefix cache
/// reused in `prompt_tokens_details.cached_tokens` and the response's
/// reasoning tokens in `completion_tokens_details.reasoning_tokens` (what
/// llama-swap and other proxies read; `0` when the response had none).
pub(super) fn usage(prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize, reasoning_tokens: usize) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": { "cached_tokens": cached_tokens },
        "completion_tokens_details": { "reasoning_tokens": reasoning_tokens },
    })
}

/// Minimum remaining context room required to clamp an over-budget
/// `max_tokens`.  Below this floor, clamping would silently produce a tiny
/// stub completion, so the request is refused with `context_length_exceeded`.
const MIN_CLAMP_ROOM: usize = 64;

fn resolve_max_new_tokens(
    max_len: usize,
    default_max_tokens: Option<usize>,
    max_max_tokens: Option<usize>,
    asked: Option<usize>,
    prompt: usize,
    allow_zero: bool,
) -> Result<usize, Response> {
    let room = max_len.saturating_sub(prompt);
    if room == 0 {
        return Err(error_with_code(
            400,
            "invalid_request_error",
            "context_length_exceeded",
            &format!(
                "the prompt is {prompt} tokens, which fills this server's context of {max_len} \
                 (exceeds the context window; raise --max-len)"
            ),
        ));
    }
    let n = match asked {
        Some(n) => n,
        None => default_max_tokens.map_or(room, |d| d.min(room)),
    };
    if n == 0 && !allow_zero {
        return Err(error(
            400,
            "invalid_request_error",
            "max_tokens must be at least 1 (0 only with echo or prompt_logprobs)",
        ));
    }
    if let Some(limit) = max_max_tokens {
        if n > limit {
            return Err(error(
                400,
                "invalid_request_error",
                &format!("max_tokens {n} is above this server's limit of {limit}"),
            ));
        }
    }
    if n > room {
        if room < MIN_CLAMP_ROOM {
            return Err(error_with_code(
                400,
                "invalid_request_error",
                "context_length_exceeded",
                &format!(
                    "the prompt is {prompt} tokens and {n} more were asked for, which exceeds \
                     the context window of {max_len} (only {room} tokens of room left, below the \
                     {MIN_CLAMP_ROOM}-token floor; ask for at most {room}, or raise --max-len)"
                ),
            ));
        }
        return Ok(room);
    }
    Ok(n)
}

pub fn error(status: u16, kind: &str, message: &str) -> Response {
    error_json(status, kind, Value::Null, message)
}

pub fn error_with_code(status: u16, kind: &str, code: &str, message: &str) -> Response {
    error_json(status, kind, Value::String(code.into()), message)
}

fn error_json(status: u16, kind: &str, code: Value, message: &str) -> Response {
    Response::json(
        status,
        &json!({
            "error": {
                "message": message,
                "type": kind,
                "param": Value::Null,
                "code": code,
            }
        }),
    )
}

pub(super) fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chat(v: Value) -> ChatRequest {
        serde_json::from_value(v).unwrap()
    }

    #[test]
    fn sampling_fields_parse_with_defaults_and_aliases() {
        let d = ModelDefaults { temperature: 1.0, top_p: 0.95, top_k: 20, ..Default::default() };
        let r = chat(json!({"messages": [], "temperature": 0.7, "min_p": 0.05, "repeat_penalty": 1.1, "top_k": -1}));
        let p = d.sampling(&r.sampling).unwrap();
        assert_eq!(p.temperature, 0.7);
        assert_eq!(p.top_p, 0.95);
        assert_eq!(p.top_k, 0);
        assert_eq!(p.min_p, 0.05);
        assert_eq!(p.repetition_penalty, 1.1);
        let r = chat(json!({"messages": [], "presence_penalty": 1.5}));
        let p = d.sampling(&r.sampling).unwrap();
        assert_eq!((p.top_k, p.presence_penalty), (20, 1.5));
        let r = chat(json!({"messages": [], "top_k": -2}));
        assert!(d.sampling(&r.sampling).is_err());
        let r = chat(json!({"messages": [], "min_p": 1.5}));
        assert!(d.sampling(&r.sampling).is_err());
    }

    #[test]
    fn nemo_chonk_sampling_defaults_follow_the_model_card() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../refdata/nemochonk/hf");
        assert!(
            dir.join("params.json").is_file(),
            "missing fixture {}: see docs/DEVELOPING.md (\"Where data lives\")",
            dir.join("params.json").display()
        );
        let caps = tenyak_model::ModelConfig::from_dir(&dir).expect("NemoChonk config").caps();
        let sd = caps.sampling_defaults.expect("a ModelCaps sampling_defaults row");
        let d = ModelDefaults::load(&dir);
        assert_eq!(
            d,
            ModelDefaults {
                temperature: sd.temperature,
                top_p: sd.top_p,
                top_k: 0,
                min_p: sd.min_p,
                ..Default::default()
            }
        );
        let r = chat(json!({"messages": []}));
        let p = d.sampling(&r.sampling).unwrap();
        assert_eq!(
            (p.temperature, p.top_p, p.top_k, p.min_p),
            (1.0, 1.0, 0, 0.005)
        );
        // A request's own values win over the checkpoint's defaults.
        let r = chat(json!({"messages": [], "temperature": 0.0, "min_p": 0.0}));
        let p = d.sampling(&r.sampling).unwrap();
        assert_eq!((p.temperature, p.min_p), (0.0, 0.0));
    }

    #[test]
    fn logit_bias_ids_and_ranges() {
        let p = |v: Value| parse_logit_bias(&Some(v), 1000);
        assert_eq!(p(json!({"5": -100, "999": 100, " 7": 0.5})).map(|mut v| {
            v.sort_by_key(|x| x.0);
            v
        }), Ok(vec![(5, -100.0), (7, 0.5), (999, 100.0)]));
        assert_eq!(parse_logit_bias(&None, 1000), Ok(vec![]));
        assert!(p(json!({"1000": 1})).is_err());
        assert!(p(json!({"-1": 1})).is_err());
        assert!(p(json!({"abc": 1})).is_err());
        assert!(p(json!({"5": 100.5})).is_err());
        assert!(p(json!({"5": "1"})).is_err());
        assert!(p(json!([1, 2])).is_err());
    }

    #[test]
    fn effort_names() {
        assert_eq!(parse_effort("XHIGH").unwrap(), ReasoningEffort::XHigh);
        assert_eq!(parse_effort("max").unwrap(), ReasoningEffort::XHigh);
        assert_eq!(parse_effort("high").unwrap(), ReasoningEffort::High);
        assert_eq!(parse_effort("medium").unwrap(), ReasoningEffort::Medium);
        assert_eq!(parse_effort("low").unwrap(), ReasoningEffort::Low);
        assert_eq!(parse_effort("minimal").unwrap(), ReasoningEffort::Minimal);
        assert_eq!(parse_effort("off").unwrap(), ReasoningEffort::Off);
        assert_eq!(parse_effort("none").unwrap(), ReasoningEffort::Off);
        assert!(parse_effort("").is_err());
    }

    #[test]
    fn max_new_tokens_clamp_and_refusals() {
        let err_json = |r: Response| -> (u16, Value) {
            (r.status, serde_json::from_slice(&r.body).unwrap())
        };

        // Clamps when prompt + asked > max_len and room >= MIN_CLAMP_ROOM.
        assert_eq!(resolve_max_new_tokens(1024, None, None, Some(512), 900, false).unwrap(), 124);
        assert_eq!(resolve_max_new_tokens(1024, None, None, Some(512), 1024 - MIN_CLAMP_ROOM, false).unwrap(), MIN_CLAMP_ROOM);
        // Even asked > max_len clamps when --max-max-tokens is unset and room >= floor.
        assert_eq!(resolve_max_new_tokens(1024, None, None, Some(4096), 200, false).unwrap(), 824);

        // Refuses when prompt + asked > max_len and room < MIN_CLAMP_ROOM.
        let (st, v) = err_json(resolve_max_new_tokens(1024, None, None, Some(512), 1024 - MIN_CLAMP_ROOM + 1, false).unwrap_err());
        assert_eq!(st, 400);
        assert_eq!(v["error"]["code"], "context_length_exceeded");
        assert!(v["error"]["message"].as_str().unwrap().contains("exceeds the context window"));

        // Fits without clamping even when room < MIN_CLAMP_ROOM.
        assert_eq!(resolve_max_new_tokens(1024, None, None, Some(16), 992, false).unwrap(), 16);

        // Prompt alone fills or exceeds context: 400 with context_length_exceeded.
        for prompt in [1024, 1500] {
            let (st, v) = err_json(resolve_max_new_tokens(1024, None, None, Some(1), prompt, false).unwrap_err());
            assert_eq!(st, 400);
            assert_eq!(v["error"]["code"], "context_length_exceeded");
            let msg = v["error"]["message"].as_str().unwrap();
            assert!(msg.contains("fills this server's context"));
            assert!(msg.contains("exceeds the context window"));
        }

        // --max-max-tokens still overrides clamping.
        let (st, v) = err_json(resolve_max_new_tokens(1024, None, Some(256), Some(512), 100, false).unwrap_err());
        assert_eq!(st, 400);
        assert_eq!(v["error"]["code"], Value::Null);
        assert!(v["error"]["message"].as_str().unwrap().contains("above this server's limit"));

        // Under --max-max-tokens, clamping still works when asked <= limit and room >= floor.
        assert_eq!(resolve_max_new_tokens(1024, None, Some(256), Some(200), 900, false).unwrap(), 124);

        // max_tokens: 0 requires allow_zero, and room == 0 is still refused even with allow_zero.
        assert_eq!(resolve_max_new_tokens(1024, None, None, Some(0), 100, false).unwrap_err().status, 400);
        assert_eq!(resolve_max_new_tokens(1024, None, None, Some(0), 100, true).unwrap(), 0);
        assert_eq!(resolve_max_new_tokens(1024, None, None, Some(0), 1024, true).unwrap_err().status, 400);

        // Omitted max_tokens uses room or default_max_tokens.min(room) (including room < floor).
        assert_eq!(resolve_max_new_tokens(1024, None, None, None, 900, false).unwrap(), 124);
        assert_eq!(resolve_max_new_tokens(1024, None, None, None, 992, false).unwrap(), 32);
        assert_eq!(resolve_max_new_tokens(1024, Some(200), None, None, 900, false).unwrap(), 124);
        assert_eq!(resolve_max_new_tokens(1024, Some(50), None, None, 900, false).unwrap(), 50);

        // Small max_len (< MIN_CLAMP_ROOM): fitting requests succeed, over-budget refuses cleanly.
        assert_eq!(resolve_max_new_tokens(32, None, None, Some(10), 20, false).unwrap(), 10);
        assert_eq!(resolve_max_new_tokens(32, None, None, Some(20), 20, false).unwrap_err().status, 400);
    }
}
