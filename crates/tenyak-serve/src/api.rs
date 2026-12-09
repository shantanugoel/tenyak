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
pub mod responses;

use std::io;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::{json, Map, Value};
use tenyak_engine::forward::ImageInput;
use tenyak_engine::videoproc::ProcessedVideo;
use tenyak_tokenizer::{ChatEncoder, ChatOptions, Message, ReasoningEffort, Tokenizer};

use crate::generate::{Finish, GenEvent, GenerateRequest, Timings};
use crate::metrics::Rejection;
use crate::logprobs::{json_logprob, token_text, LogprobsMode, Offsets, TokenLogprob, MAX_TOP};
use crate::grammar::{build_lark, is_string_schema, Grammars, Spec, ToolChoice, ToolDef, ToolTokens};
use crate::http::{Conn, Handler, Request, Response};
use crate::images::{placeholders_for, ImageError, ImageProcessor, ImageRequest};
use crate::media::MediaPolicy;
use crate::sampler::SamplingParams;
use crate::stop::StopSpec;
use crate::video::{placeholder_ids, NoVideoProcessor, VideoOptions, VideoProcessor};
use crate::worker::{SubmitError, WorkerHandle};

/// `--responses-store`'s default.
pub const DEFAULT_RESPONSES_KEPT: usize = responses::DEFAULT_KEPT;

/// How often a streaming response checks whether the client is still there.
const POLL: Duration = Duration::from_millis(50);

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
    /// Read `<model-dir>/generation_config.json`.
    ///
    /// A missing or malformed file is not an error: the OpenAI defaults are a
    /// reasonable fallback, and refusing to serve because of an optional
    /// metadata file would be worse than serving with them.
    pub fn load(model_dir: &std::path::Path) -> Self {
        let path = model_dir.join("generation_config.json");
        let Ok(text) = std::fs::read_to_string(&path) else {
            return Self::default();
        };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else {
            return Self::default();
        };
        let d = Self::default();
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

/// `reasoning_effort` as clients send it: the model's four levels, plus
/// OpenAI's names for the nearest ones.
pub fn parse_effort(s: &str) -> Result<ReasoningEffort, String> {
    match s.trim().to_ascii_lowercase().as_str() {
        "xhigh" | "max" => Ok(ReasoningEffort::XHigh),
        "high" | "medium" => Ok(ReasoningEffort::High),
        "low" | "minimal" => Ok(ReasoningEffort::Low),
        "off" | "none" => Ok(ReasoningEffort::Off),
        other => Err(format!(
            "unsupported reasoning_effort {other:?}: this model takes xhigh, high, low or off \
             (medium is high, minimal is low, none is off)"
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

    /// The grammar compiler, for this tokenizer and the engine's
    /// vocabulary.  A constrained response ends with `<|im_end|>` (the
    /// engine's EOS when the tokenizer has no such token).
    fn grammars(&self) -> &Grammars {
        self.grammars.get_or_init(|| {
            let eos = self.tok.special_token_id("<|im_end|>").unwrap_or(self.engine_eos);
            Grammars::new(self.tok.clone(), self.vocab.max(self.tok.vocab_size()), eos)
        })
    }

    /// The grammar a chat request asks for (`response_format`, `tool_choice`,
    /// strict tools), compiled, or `None` when it asks for none.  Also
    /// records in `req.constrained_tools` the tools whose calls it
    /// constrains, for reading their arguments back.
    fn chat_grammar(&self, req: &mut ChatRequest) -> Result<Option<llguidance::Matcher>, String> {
        let json = response_schema(&req.response_format)?;
        let choice = parse_tool_choice(&req.tool_choice)?;
        let tools = match (&choice, req.tools.as_deref()) {
            (None, _) => &[][..],
            (_, Some(t)) => t,
            (_, None) => &[][..],
        };
        let choice = choice.unwrap_or(ToolChoice::Auto);
        let strict = tools.iter().any(|t| t.get("function").unwrap_or(t).get("strict") == Some(&Value::Bool(true)));
        if json.is_none() && choice == ToolChoice::Auto && !strict {
            return Ok(None);
        }
        let tools = tools.iter().map(ToolDef::from_value).collect::<Result<Vec<_>, _>>()?;
        let spec = Spec { json, tools, choice, parallel: req.parallel_tool_calls.unwrap_or(true) };
        let toks = match (self.tok.special_token_id("<tool_call>"), self.tok.special_token_id("</tool_call>")) {
            (Some(open), Some(close)) => Some(ToolTokens { open, close }),
            _ => None,
        };
        let Some(lark) = build_lark(&spec, toks)? else {
            return Ok(None);
        };
        let m = self.grammars().compile(&lark).map_err(|e| format!("cannot constrain the output to this schema: {e}"))?;
        req.constrained_tools = spec
            .tools
            .into_iter()
            .filter(|t| match &spec.choice {
                ToolChoice::Auto => t.strict,
                ToolChoice::Required => true,
                ToolChoice::Named(n) => &t.name == n,
            })
            .map(|t| (t.name, t.parameters.unwrap_or(Value::Null)))
            .collect();
        Ok(Some(m))
    }

    fn next_id(&self, prefix: &str) -> String {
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
    fn submit_error(&self, e: SubmitError) -> Response {
        match e {
            SubmitError::QueueFull { .. } => {
                error(429, "rate_limit_exceeded", &e.to_string()).with_header("Retry-After", "1")
            }
            SubmitError::ShuttingDown => self.shutting_down(),
            SubmitError::Refused(m) => error(400, "invalid_request_error", &m),
        }
    }

    fn shutting_down(&self) -> Response {
        error(503, "service_unavailable", "the server is shutting down").with_header("Retry-After", "5")
    }

    fn timeout_message(&self, generated: usize) -> String {
        let t = self.request_timeout.map_or(0.0, |t| t.as_secs_f64());
        format!("the request did not finish within the server's --request-timeout of {t} s ({generated} tokens generated)")
    }

    fn timeout_error(&self, generated: usize) -> Value {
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
    fn log_done(&self, id: u64, finish: &str, prompt_tokens: usize, t: &Timings) {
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

    fn chat(&self, req: &Request, conn: &mut Conn) -> io::Result<()> {
        let arrived = Instant::now();
        let body = match req.json() {
            Ok(v) => v,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        let mut parsed: ChatRequest = match serde_json::from_value(body) {
            Ok(v) => v,
            Err(e) => {
                return conn.send(&error(
                    400,
                    "invalid_request_error",
                    &format!("could not parse the request: {e}"),
                ))
            }
        };
        let (id, rx) = match self.submit_chat(&mut parsed, arrived) {
            Ok(v) => v,
            Err(resp) => return conn.send(&resp),
        };
        if parsed.stream.unwrap_or(false) {
            // a write that fails means the client is gone: stop generating
            // for it (cancelling a finished request does nothing)
            self.stream_chat(conn, id, rx, &parsed).inspect_err(|_| self.worker.cancel(id))
        } else {
            self.complete_chat(conn, id, rx, &parsed)
        }
    }

    /// Validate a chat request, build its prompt and hand it to the engine
    /// thread.  `/v1/messages` and `/v1/responses` translate their requests
    /// into a [`ChatRequest`] and come through here too, so every API shares
    /// the chat template, the sampler, the grammar and the tool-call parser.
    /// The error is an OpenAI-shaped response.
    pub(crate) fn submit_chat(&self, parsed: &mut ChatRequest, arrived: Instant) -> Result<(u64, Receiver<GenEvent>), Response> {
        let bad = |e: String| error(400, "invalid_request_error", &e);
        parsed.validate().map_err(bad)?;
        let sampling = self.defaults.sampling(&parsed.sampling).map_err(bad)?;
        let stops = parsed.stops().map_err(bad)?;
        let thinking = parsed.thinking(&self.chat_defaults).map_err(bad)?;
        // a schema or tool_choice the grammar cannot express is refused
        // before the prompt is built
        let grammar = self.chat_grammar(parsed).map_err(bad)?;

        // ---- messages, media, prompt ----------------------------------
        let thinking_opened = thinking.opened();
        let ChatPrompt { tokens, cache_points, media } = self.chat_prompt(parsed, &thinking, true)?;

        let lp = parsed.logprob_ask().map_err(bad)?;
        let logit_bias = parse_logit_bias(&parsed.logit_bias, self.vocab).map_err(bad)?;
        let asked = parsed.max_completion_tokens.or(parsed.max_tokens);
        let max_new = self.max_new_tokens(asked, tokens.len(), lp.prompt.is_some())?;
        let min_tokens = parsed.sampling.min_tokens(max_new).map_err(bad)?;
        parsed.prompt_tokens = tokens.len();
        parsed.thinking_opened = thinking_opened;
        parsed.lp = lp;
        parsed.choices = choice_count(parsed.n, parsed.best_of).map_err(bad)?;

        let stop_tokens = self.stop_tokens(&parsed.stop_token_ids());
        let (tx, rx) = channel();
        let gen = GenerateRequest {
            prompt_tokens: tokens.len(),
            tokens,
            cache_points,
            image_token_id: if media.is_empty() { None } else { self.image_token_id.map(|t| t as u64) },
            images: media,
            max_new_tokens: max_new,
            n: parsed.choices,
            min_tokens,
            sampling,
            seed: parsed.sampling.seed.map(|s| s as u64),
            stops,
            stop_tokens,
            think_open: self.tok.special_token_id("<think>"),
            think_close: self.tok.special_token_id("</think>"),
            starts_in_reasoning: thinking_opened,
            tool_call_open: if parsed.tools.is_some() { self.tok.special_token_id("<tool_call>") } else { None },
            grammar,
            events: tx,
            arrived,
            logprobs: lp.sampled,
            prompt_logprobs: lp.prompt_top(),
            logprobs_mode: self.logprobs_mode,
            logit_bias,
        };
        let id = self.worker.submit(gen).map_err(|e| self.submit_error(e))?;
        Ok((id, rx))
    }

    /// The prompt of a chat request, as the engine is fed it: the chat
    /// template over its messages, tools and thinking switches, with every
    /// image and video fetched, processed and expanded into its placeholder
    /// run.  `/tokenize` counts with this too.
    fn chat_prompt(&self, parsed: &ChatRequest, thinking: &Thinking, add_generation_prompt: bool) -> Result<ChatPrompt, Response> {
        let mut messages = Vec::with_capacity(parsed.messages.len());
        for m in &parsed.messages {
            let m = Message::from_value(m).map_err(|e| error(400, "invalid_request_error", &format!("bad message: {e}")))?;
            messages.push(m);
        }
        let (images, videos) = self.load_media(parsed)?;

        let mut opts = ChatOptions::new();
        opts.tools = if parsed.tool_choice_is_none() { None } else { parsed.tools.clone() };
        opts.add_generation_prompt = add_generation_prompt;
        opts.enable_thinking = thinking.enable_thinking;
        opts.reasoning_effort = thinking.reasoning_effort;
        opts.preserve_thinking = thinking.preserve_thinking;
        let (tokens, mut cache_points) = self.tok.apply_chat_template_with_boundaries(&messages, &opts).map_err(|e| {
            error(400, "invalid_request_error", &format!("the chat template rejected this conversation: {e}"))
        })?;
        // expanding media moves every position past the first placeholder;
        // the cache never resumes past one anyway
        let first_media = tokens
            .iter()
            .position(|&t| Some(t) == self.image_token_id || Some(t) == self.video_token_id)
            .unwrap_or(tokens.len());
        cache_points.retain(|&p| p <= first_media);
        let (tokens, media) = if images.is_empty() && videos.is_empty() {
            (tokens, Vec::new())
        } else {
            self.expand_media(&tokens, images, videos)?
        };
        Ok(ChatPrompt { tokens, cache_points, media })
    }

    /// Fetch and process every image and video of the conversation, in the
    /// order they appear (each kind separately: the chat template emits one
    /// placeholder per part, in that order).
    fn load_media(&self, parsed: &ChatRequest) -> Result<(Vec<ImageInput>, Vec<ProcessedVideo>), Response> {
        let mut images = Vec::new();
        let mut videos = Vec::new();
        let req_opts = parsed.video_options().map_err(|e| error(400, "invalid_request_error", &e))?;
        for m in &parsed.messages {
            let Some(Value::Array(parts)) = m.get("content") else {
                continue;
            };
            for part in parts {
                let Some(obj) = part.as_object() else {
                    continue;
                };
                let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
                match kind {
                    "image_url" | "image" => {
                        let url = media_url(obj, kind, "image")
                            .ok_or_else(|| error(400, "invalid_request_error", "an image part without a URL"))?;
                        if !self.processor.enabled() {
                            return Err(media_error(ImageError::NotConfigured, "image"));
                        }
                        let (bytes, mime) = self.media.fetch_bytes(url).map_err(|e| error(400, "invalid_request_error", &e))?;
                        match self.processor.process(&ImageRequest { bytes, mime }) {
                            Ok(input) => images.push(input),
                            Err(e) => return Err(media_error(e, "image")),
                        }
                    }
                    "video_url" | "video" => {
                        let url = media_url(obj, kind, "video")
                            .ok_or_else(|| error(400, "invalid_request_error", "a video part without a URL"))?;
                        let opts = part_video_options(obj, req_opts).map_err(|e| error(400, "invalid_request_error", &e))?;
                        // refuse before fetching anything when there is no tower
                        if !self.video.enabled() {
                            return Err(media_error(ImageError::NotConfigured, "video"));
                        }
                        let file = self.media.materialise(url).map_err(|e| error(400, "invalid_request_error", &e))?;
                        match self.video.process(&file.path, &opts) {
                            Ok(v) => videos.push(v),
                            Err(e) => return Err(media_error(e, "video")),
                        }
                    }
                    _ => {}
                }
            }
        }
        Ok((images, videos))
    }

    /// Expand the template's single `<|image_pad|>` / `<|video_pad|>` per part
    /// into the real placeholder runs, and list the vision inputs in prompt
    /// order (a video contributes one input per frame pair).
    fn expand_media(
        &self,
        tokens: &[u32],
        images: Vec<ImageInput>,
        videos: Vec<ProcessedVideo>,
    ) -> Result<(Vec<u32>, Vec<ImageInput>), Response> {
        let not_impl = |what: &str| error(501, "not_implemented", &format!("this checkpoint has no {what}, so it cannot be served"));
        let image_token = self.image_token_id;
        let video_token = self.video_token_id;
        if !images.is_empty() && image_token.is_none() {
            return Err(not_impl("image_token_id"));
        }
        if !videos.is_empty() && video_token.is_none() {
            return Err(not_impl("video_token_id"));
        }
        let mut out = Vec::with_capacity(tokens.len());
        let mut media = Vec::new();
        let mut images = images.into_iter();
        let mut videos = videos.into_iter();
        let (mut n_img, mut n_vid) = (0usize, 0usize);
        let mut i = 0;
        while i < tokens.len() {
            let t = tokens[i];
            if Some(t) == image_token {
                // one run (the template emits one pad) is one image
                while i < tokens.len() && tokens[i] == t {
                    i += 1;
                }
                let img = images.next().ok_or_else(|| {
                    error(400, "invalid_request_error", "the prompt has more image placeholders than images")
                })?;
                n_img += 1;
                out.extend(std::iter::repeat_n(t, placeholders_for(img.grid, self.spatial_merge)));
                media.push(img);
                continue;
            }
            if Some(t) == video_token {
                i += 1;
                let v = videos.next().ok_or_else(|| {
                    error(400, "invalid_request_error", "the prompt has more video placeholders than videos")
                })?;
                n_vid += 1;
                let vend = self.tok.special_token_id("<|vision_end|>").ok_or_else(|| not_impl("<|vision_end|> token"))?;
                out.extend(placeholder_ids(&self.tok, &v, t, vend, self.spatial_merge));
                for (pv, grid) in v.pairs {
                    media.push(ImageInput { pixel_values: pv, grid });
                }
                continue;
            }
            out.push(t);
            i += 1;
        }
        if images.next().is_some() || videos.next().is_some() {
            return Err(error(
                400,
                "invalid_request_error",
                &format!("the prompt has {n_img} image and {n_vid} video placeholders, fewer than the media attached"),
            ));
        }
        Ok((out, media))
    }

    fn completions(&self, req: &Request, conn: &mut Conn) -> io::Result<()> {
        let arrived = Instant::now();
        let body = match req.json() {
            Ok(v) => v,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        let mut parsed: CompletionRequest = match serde_json::from_value(body) {
            Ok(v) => v,
            Err(e) => {
                return conn.send(&error(
                    400,
                    "invalid_request_error",
                    &format!("could not parse the request: {e}"),
                ))
            }
        };
        if let Err(e) = parsed.validate() {
            return conn.send(&error(400, "invalid_request_error", &e));
        }
        let sampling = match self.defaults.sampling(&parsed.sampling) {
            Ok(s) => s,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        let stops = match parsed.stops() {
            Ok(s) => s,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        let lp = match parsed.logprob_ask() {
            Ok(v) => v,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        let logit_bias = match parse_logit_bias(&parsed.logit_bias, self.vocab) {
            Ok(v) => v,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        let prompts = match self.prompt_list(&parsed.prompt) {
            Ok(v) => v,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        let stream = parsed.stream.unwrap_or(false);
        if stream && prompts.len() > 1 {
            return conn.send(&error(400, "invalid_request_error", "a streamed completion takes one prompt"));
        }
        let allow_zero = lp.echo || lp.prompt.is_some();
        let mut budgets = Vec::with_capacity(prompts.len());
        for tokens in &prompts {
            let max_new = match self.max_new_tokens(parsed.max_tokens, tokens.len(), allow_zero) {
                Ok(v) => v,
                Err(r) => return conn.send(&r),
            };
            let min_tokens = match parsed.sampling.min_tokens(max_new) {
                Ok(v) => v,
                Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
            };
            budgets.push((max_new, min_tokens));
        }
        parsed.prompt_tokens = prompts.iter().map(Vec::len).sum();
        parsed.lp = lp;
        parsed.choices = match choice_count(parsed.n, parsed.best_of) {
            Ok(n) => n,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        let stop_tokens = self.stop_tokens(&parsed.stop_token_ids());
        let mut submitted: Vec<(u64, Receiver<GenEvent>)> = Vec::with_capacity(prompts.len());
        for (tokens, &(max_new, min_tokens)) in prompts.iter().zip(&budgets) {
            let (tx, rx) = channel();
            let gen = GenerateRequest {
                prompt_tokens: tokens.len(),
                tokens: tokens.clone(),
                cache_points: Vec::new(),
                images: Vec::new(),
                image_token_id: None,
                max_new_tokens: max_new,
                n: parsed.choices,
                min_tokens,
                sampling,
                seed: parsed.sampling.seed.map(|s| s as u64),
                stops: stops.clone(),
                stop_tokens: stop_tokens.clone(),
                think_open: None,
                think_close: None,
                starts_in_reasoning: false,
                tool_call_open: None,
                grammar: None,
                events: tx,
                arrived,
                logprobs: lp.sampled,
                prompt_logprobs: lp.prompt_top(),
                logprobs_mode: self.logprobs_mode,
                logit_bias: logit_bias.clone(),
            };
            match self.worker.submit(gen) {
                Ok(id) => submitted.push((id, rx)),
                Err(e) => {
                    for (id, _) in &submitted {
                        self.worker.cancel(*id);
                    }
                    return conn.send(&self.submit_error(e));
                }
            }
        }
        if stream {
            let (id, rx) = submitted.pop().expect("one prompt");
            self.stream_completion(conn, id, rx, &parsed, &prompts[0]).inspect_err(|_| self.worker.cancel(id))
        } else {
            self.complete_completion(conn, submitted, &parsed, &prompts)
        }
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
                // this tokenizer adds no BOS/EOS, so add_special_tokens changes nothing
                self.tok.encode_ordinary(text)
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

    fn token_bytes(&self, id: u32) -> Vec<u8> {
        self.tok.decode_bytes(&[id])
    }

    /// Chat's `logprobs.content` entries, with `k` alternatives each.
    fn chat_logprobs(&self, lps: &[TokenLogprob], k: usize) -> Vec<Value> {
        let entry = |id: u32, x: f32| {
            let b = self.token_bytes(id);
            json!({"token": token_text(&b), "logprob": json_logprob(x), "bytes": b})
        };
        lps.iter()
            .map(|lp| {
                let mut e = entry(lp.token, lp.logprob);
                e["top_logprobs"] = Value::Array(lp.top.iter().take(k).map(|&(t, x)| entry(t, x)).collect());
                e
            })
            .collect()
    }

    /// Completions' `logprobs` object for `items` (`(token, logprobs)`, the
    /// first prompt token without any): `tokens`, `token_logprobs`,
    /// `top_logprobs` (the `k` most likely and the token itself, so up to
    /// `k + 1` entries, as OpenAI documents) and `text_offset`.
    fn legacy_logprobs(&self, items: &[(u32, Option<&TokenLogprob>)], k: usize, offsets: &mut Offsets) -> Value {
        let mut tokens = Vec::with_capacity(items.len());
        let mut token_logprobs = Vec::with_capacity(items.len());
        let mut top_logprobs = Vec::with_capacity(items.len());
        let mut text_offset = Vec::with_capacity(items.len());
        for &(id, lp) in items {
            let b = self.token_bytes(id);
            let text = token_text(&b);
            text_offset.push(json!(offsets.push(&b)));
            match lp {
                None => {
                    token_logprobs.push(Value::Null);
                    top_logprobs.push(Value::Null);
                }
                Some(lp) => {
                    token_logprobs.push(json!(json_logprob(lp.logprob)));
                    let mut top = Map::new();
                    for &(t, x) in lp.top.iter().take(k) {
                        top.entry(token_text(&self.token_bytes(t))).or_insert(json!(json_logprob(x)));
                    }
                    top.entry(text.clone()).or_insert(json!(json_logprob(lp.logprob)));
                    top_logprobs.push(Value::Object(top));
                }
            }
            tokens.push(json!(text));
        }
        json!({
            "tokens": tokens,
            "token_logprobs": token_logprobs,
            "top_logprobs": top_logprobs,
            "text_offset": text_offset,
        })
    }

    /// vLLM's `prompt_logprobs`: `null` for the first token, then per token
    /// `{"<id>": {"logprob", "rank", "decoded_token"}}` for the token itself
    /// and its `k` most likely alternatives.
    fn vllm_prompt_logprobs(&self, lps: &[Option<TokenLogprob>], k: usize) -> Value {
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

    /// The text and `logprobs` of an echoed prompt (completions).
    fn echo_prompt(&self, prompt: &[u32], plp: Option<&[Option<TokenLogprob>]>, req: &CompletionRequest, offsets: &mut Offsets) -> (String, Option<Value>) {
        let text = self.tok.decode(prompt);
        let lp = req.lp.sampled.map(|k| {
            let items: Vec<(u32, Option<&TokenLogprob>)> = prompt
                .iter()
                .enumerate()
                .map(|(i, &t)| (t, plp.and_then(|p| p.get(i)).and_then(Option::as_ref)))
                .collect();
            self.legacy_logprobs(&items, k, offsets)
        });
        (text, lp)
    }

    // ------------------------------------------------------------ responses

    /// Split a finished chat response into content, reasoning and tool calls
    /// with the tokenizer's own protocol parser.  It wants the reasoning
    /// block closed, and the template opened it, so the opening control token
    /// is put back in front.
    ///
    /// `stop`: the stop string that ended it.  The parse reads whole tokens,
    /// so a stop string that fired inside one is still in its text; it is cut
    /// there, as the stream and the decoder's own text cut it.
    pub(crate) fn parse_chat(
        &self,
        token_ids: Vec<u32>,
        content: String,
        reasoning: String,
        stop: Option<&str>,
        req: &ChatRequest,
    ) -> (String, String, Vec<Call>) {
        let mut ids = token_ids;
        if req.thinking_opened {
            if let Some(t) = self.tok.special_token_id("<think>") {
                ids.insert(0, t);
            }
        }
        match self.tok.parse_assistant_response_ids(&ids) {
            Ok(p) => {
                let calls = p
                    .tool_calls
                    .iter()
                    .map(|tc| {
                        let mut arguments = tc.arguments.clone();
                        // A constrained call's string parameters were written as
                        // raw text: `42` is the string "42" there, not a number.
                        if let Some((_, params)) = req.constrained_tools.iter().find(|(n, _)| n == &tc.name) {
                            for (k, raw) in &tc.raw_arguments {
                                let schema = params.get("properties").and_then(|p| p.get(k));
                                if is_string_schema(schema) && !arguments.get(k).is_some_and(Value::is_string) {
                                    arguments.insert(k.clone(), Value::String(raw.clone()));
                                }
                            }
                        }
                        Call { name: tc.name.clone(), arguments }
                    })
                    .collect();
                let mut content = p.content.unwrap_or_default();
                let mut reasoning = p.reasoning_content.unwrap_or(reasoning);
                // the first occurrence is where it fired: the matcher saw every byte
                if let Some(s) = stop.filter(|s| !s.is_empty()) {
                    let keep = if req.include_stop_str_in_output == Some(true) { s.len() } else { 0 };
                    if let Some(i) = reasoning.find(s) {
                        reasoning.truncate(i + keep);
                        content.clear();
                    } else if let Some(i) = content.find(s) {
                        content.truncate(i + keep);
                    }
                }
                (content, reasoning, calls)
            }
            Err(_) => (content, reasoning, Vec::new()),
        }
    }

    /// Chat completions' `tool_calls`.
    fn openai_calls(&self, calls: &[Call]) -> Vec<Value> {
        calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                json!({
                    "index": i,
                    "id": format!("call_{}_{}", self.counter.fetch_add(1, Ordering::Relaxed), i),
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments_json()},
                })
            })
            .collect()
    }

    // ------------------------------------------------- other APIs' plumbing

    /// How many of `ids` (a response's tokens) are reasoning: from the start
    /// when the template opened the block, or from a `<think>`, through the
    /// `</think>` that closes it.
    pub(crate) fn reasoning_tokens(&self, ids: &[u32], opened: bool) -> usize {
        let (open, close) = (self.tok.special_token_id("<think>"), self.tok.special_token_id("</think>"));
        if close.is_none() {
            return 0;
        }
        let (mut n, mut inside) = (0usize, opened);
        for &t in ids {
            if inside {
                n += 1;
                inside = Some(t) != close;
            } else if Some(t) == open {
                n += 1;
                inside = true;
            }
        }
        n
    }

    /// How a chat request ended, for the APIs that report it their own way.
    fn ending(&self, req: &ChatRequest, finish: Finish, stop: Option<String>, calls: bool, ids: &[u32], n: usize, cached: usize, timings: Timings) -> Ending {
        Ending {
            finish,
            stop,
            calls,
            prompt_tokens: req.prompt_tokens,
            completion_tokens: n,
            cached_tokens: cached,
            reasoning_tokens: self.reasoning_tokens(ids, req.thinking_opened),
            timings,
        }
    }

    /// Wait for a submitted chat request to finish and split its response
    /// up (`/v1/messages` and `/v1/responses`, not streamed).  The error is
    /// an OpenAI-shaped response: 504 for a timeout, 503 for a shutdown.
    pub(crate) fn finish_chat(&self, conn: &mut Conn, id: u64, rx: Receiver<GenEvent>, req: &ChatRequest) -> Result<ChatOutput, Response> {
        let (mut done, _) = self.collect(conn, id, rx, 1)?;
        let GenEvent::Done { finish, content, reasoning, completion_tokens, token_ids, cached_tokens, timings, stop, .. } = done.remove(0) else {
            return Err(error(500, "server_error", "the engine ended without a result"));
        };
        let ids = token_ids.clone();
        let (content, reasoning, calls) = self.parse_chat(token_ids, content, reasoning, stop.as_deref(), req);
        let e = self.ending(req, finish, stop, !calls.is_empty(), &ids, completion_tokens, cached_tokens, *timings);
        self.log_done(id, if e.calls { "tool_calls" } else { finish.as_openai() }, req.prompt_tokens, &e.timings);
        Ok(ChatOutput { content, reasoning, calls, ending: e })
    }

    /// Feed a submitted chat request's output to `emit` as it comes
    /// (`/v1/messages` and `/v1/responses`, streamed): reasoning and text
    /// deltas, what the stop matcher held back at the end, the tool calls
    /// (parsed from the text held back after `<tool_call>`), then how it
    /// ended.  `Piece::Idle` comes after `idle` without output, for a
    /// keep-alive.  Returns when the request is over or the client is gone
    /// (and the request cancelled); an error is a write that failed.
    pub(crate) fn drive_chat(
        &self,
        conn: &mut Conn,
        id: u64,
        rx: Receiver<GenEvent>,
        req: &ChatRequest,
        idle: Duration,
        mut emit: impl FnMut(&mut Conn, Piece) -> io::Result<()>,
    ) -> io::Result<()> {
        let mut last = Instant::now();
        loop {
            let ev = match rx.recv_timeout(POLL) {
                Ok(ev) => ev,
                Err(RecvTimeoutError::Timeout) => {
                    if conn.peer_gone() {
                        self.worker.cancel(id);
                        return Ok(());
                    }
                    if last.elapsed() >= idle {
                        emit(conn, Piece::Idle)?;
                        last = Instant::now();
                    }
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return emit(conn, Piece::Failed("the engine stopped before finishing this request".into()));
                }
            };
            last = Instant::now();
            match ev {
                GenEvent::Prompt { .. } => {}
                GenEvent::Token { content, reasoning, .. } => {
                    if !reasoning.is_empty() {
                        emit(conn, Piece::Reasoning(reasoning))?;
                    }
                    if !content.is_empty() {
                        emit(conn, Piece::Text(content))?;
                    }
                }
                GenEvent::Done {
                    finish,
                    content,
                    reasoning,
                    completion_tokens,
                    token_ids,
                    tool_text,
                    held_content,
                    held_reasoning,
                    stop,
                    cached_tokens,
                    timings,
                    ..
                } => {
                    if finish == Finish::Timeout {
                        self.log_done(id, "timeout", req.prompt_tokens, &timings);
                        return emit(conn, Piece::Timeout(completion_tokens));
                    }
                    if !held_reasoning.is_empty() {
                        emit(conn, Piece::Reasoning(held_reasoning))?;
                    }
                    if !held_content.is_empty() {
                        emit(conn, Piece::Text(held_content))?;
                    }
                    let ids = token_ids.clone();
                    let mut calls = false;
                    if !tool_text.is_empty() {
                        let (_, _, parsed) = self.parse_chat(token_ids, content, reasoning, None, req);
                        if parsed.is_empty() {
                            emit(conn, Piece::Text(tool_text))?;
                        } else {
                            calls = true;
                            emit(conn, Piece::Calls(parsed))?;
                        }
                    }
                    let e = self.ending(req, finish, stop, calls, &ids, completion_tokens, cached_tokens, *timings);
                    self.log_done(id, if calls { "tool_calls" } else { finish.as_openai() }, req.prompt_tokens, &e.timings);
                    return emit(conn, Piece::End(e));
                }
                GenEvent::Failed { message } => return emit(conn, Piece::Failed(message)),
            }
        }
    }

    /// Start an SSE response.
    pub(crate) fn start_sse(&self, conn: &mut Conn) -> io::Result<()> {
        conn.start_chunked(
            200,
            vec![
                ("Content-Type".into(), "text/event-stream".into()),
                ("Cache-Control".into(), "no-cache".into()),
                ("X-Accel-Buffering".into(), "no".into()),
            ],
        )
    }

    /// An id with `prefix`, unique within this server's life.
    pub(crate) fn uid(&self, prefix: &str) -> String {
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}_{:x}{n:06x}", self.created)
    }

    fn complete_chat(
        &self,
        conn: &mut Conn,
        id: u64,
        rx: Receiver<GenEvent>,
        req: &ChatRequest,
    ) -> io::Result<()> {
        let prompt_tokens = req.prompt_tokens;
        let (events, plp) = match self.collect(conn, id, rx, req.choices.max(1)) {
            Ok(v) => v,
            Err(resp) => return conn.send(&resp),
        };
        let mut choices = Vec::with_capacity(events.len());
        let mut timings = Vec::with_capacity(events.len());
        let mut finishes = Vec::with_capacity(events.len());
        let (mut completion_total, mut cached, mut reasoning_total) = (0usize, 0usize, 0usize);
        for ev in events {
            let GenEvent::Done {
                index,
                finish,
                content,
                reasoning,
                completion_tokens,
                token_ids,
                cached_tokens,
                timings: t,
                logprobs,
                stop,
                ..
            } = ev
            else {
                return conn.send(&error(500, "server_error", "the engine ended without a result"));
            };
            let reasoning_n = self.reasoning_tokens(&token_ids, req.thinking_opened);
            let (content, reasoning, tool_calls) = self.parse_chat(token_ids, content, reasoning, stop.as_deref(), req);
            let mut message = json!({
                "role": "assistant",
                "content": if tool_calls.is_empty() || !content.is_empty() { json!(content) } else { Value::Null },
            });
            if !reasoning.is_empty() {
                message["reasoning_content"] = json!(reasoning);
            }
            let finish_reason = if !tool_calls.is_empty() {
                "tool_calls"
            } else {
                finish.as_openai()
            };
            if !tool_calls.is_empty() {
                message["tool_calls"] = Value::Array(self.openai_calls(&tool_calls));
            }
            let lp = req.lp.sampled.map_or(Value::Null, |k| json!({"content": self.chat_logprobs(&logprobs, k), "refusal": Value::Null}));
            choices.push(json!({
                "index": index,
                "message": message,
                "logprobs": lp,
                "finish_reason": finish_reason,
            }));
            if index == 0 {
                cached = cached_tokens;
            }
            completion_total += completion_tokens;
            reasoning_total += reasoning_n;
            timings.push(*t);
            finishes.push(finish_reason);
        }
        let timings = Timings::merged(&timings);
        let mut body = json!({
            "id": self.next_id("chatcmpl"),
            "object": "chat.completion",
            "created": self.created,
            "model": self.model_id,
            "choices": choices,
            "usage": usage(prompt_tokens, completion_total, cached, reasoning_total),
            "timings": timings.to_json(),
        });
        if let (Some(k), Some(p)) = (req.lp.prompt, plp.as_deref()) {
            body["prompt_logprobs"] = self.vllm_prompt_logprobs(p, k);
        }
        self.log_done(id, &finishes.join(","), prompt_tokens, &timings);
        conn.send(&Response::json(200, &body))
    }

    fn stream_chat(
        &self,
        conn: &mut Conn,
        id: u64,
        rx: Receiver<GenEvent>,
        req: &ChatRequest,
    ) -> io::Result<()> {
        let id_str = self.next_id("chatcmpl");
        let n = req.choices.max(1);
        conn.start_chunked(
            200,
            vec![
                ("Content-Type".into(), "text/event-stream".into()),
                ("Cache-Control".into(), "no-cache".into()),
                ("X-Accel-Buffering".into(), "no".into()),
            ],
        )?;
        let chunk = |conn: &mut Conn, index: usize, delta: Value, finish: Option<&str>, lp: Option<Value>| -> io::Result<()> {
            let mut choice = json!({
                "index": index,
                "delta": delta,
                "finish_reason": finish,
            });
            if let Some(lp) = lp {
                choice["logprobs"] = lp;
            }
            let body = json!({
                "id": id_str,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model_id,
                "choices": [choice],
            });
            conn.write_chunk(format!("data: {body}\n\n").as_bytes())
        };
        for index in 0..n {
            chunk(conn, index, json!({"role": "assistant"}), None, None)?;
        }
        // per choice: logprobs received with `Token` events, and those not
        // sent yet
        let mut received = vec![0usize; n];
        let mut pending: Vec<Vec<TokenLogprob>> = vec![Vec::new(); n];
        let lp_json = |pending: &mut Vec<TokenLogprob>| {
            req.lp.sampled.filter(|_| !pending.is_empty()).map(|k| {
                let v = json!({"content": self.chat_logprobs(pending, k), "refusal": Value::Null});
                pending.clear();
                v
            })
        };
        let prompt_tokens = req.prompt_tokens;

        let include_usage = req
            .stream_options
            .as_ref()
            .and_then(|o| o.include_usage)
            .unwrap_or(false);
        let mut completion_tokens = 0usize;
        let mut cached = 0usize;
        let mut reasoning_tokens = 0usize;
        let mut timings: Vec<Option<Timings>> = vec![None; n];
        let mut finishes: Vec<&str> = vec![""; n];
        let mut left = n;
        let mut timed_out = false;
        // set when the stream ended in an error event: no usage chunk then
        let mut failed = false;
        loop {
            let ev = match self.next_event(conn, id, &rx) {
                Next::Event(ev) => *ev,
                Next::Gone => {
                    self.worker.cancel(id);
                    let _ = conn.finish_chunked();
                    return Ok(());
                }
                Next::Closed => {
                    let _ = conn.finish_chunked();
                    return Ok(());
                }
            };
            match ev {
                GenEvent::Prompt { logprobs } => {
                    if let Some(k) = req.lp.prompt {
                        // vLLM's shape: top level, in the first chunk after the role
                        let body = json!({
                            "id": id_str,
                            "object": "chat.completion.chunk",
                            "created": self.created,
                            "model": self.model_id,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": Value::Null}],
                            "prompt_logprobs": self.vllm_prompt_logprobs(&logprobs, k),
                        });
                        conn.write_chunk(format!("data: {body}\n\n").as_bytes())?;
                    }
                }
                GenEvent::Token {
                    index, content, reasoning, logprobs, ..
                } => {
                    let Some(pending) = pending.get_mut(index).filter(|_| !timed_out) else { continue };
                    received[index] += logprobs.len();
                    pending.extend(logprobs);
                    let mut delta = serde_json::Map::new();
                    if !content.is_empty() {
                        delta.insert("content".into(), json!(content));
                    }
                    if !reasoning.is_empty() {
                        delta.insert("reasoning_content".into(), json!(reasoning));
                    }
                    if !delta.is_empty() {
                        chunk(conn, index, Value::Object(delta), None, lp_json(pending))?;
                    }
                }
                GenEvent::Done {
                    index,
                    finish,
                    completion_tokens: c,
                    token_ids,
                    tool_text,
                    held_content,
                    held_reasoning,
                    content,
                    reasoning,
                    cached_tokens,
                    timings: t,
                    logprobs,
                    ..
                } => {
                    if index >= n || timings[index].is_some() {
                        continue;
                    }
                    let pending = &mut pending[index];
                    pending.extend(logprobs.into_iter().skip(received[index]));
                    completion_tokens += c;
                    reasoning_tokens += self.reasoning_tokens(&token_ids, req.thinking_opened);
                    if index == 0 {
                        cached = cached_tokens;
                    }
                    if finish == Finish::Timeout || timed_out {
                        // every choice shares the deadline: one error event
                        // once they have all ended, counting all their tokens
                        timed_out = true;
                        failed = true;
                        timings[index] = Some(*t);
                        left -= 1;
                        if left == 0 {
                            conn.write_chunk(format!("data: {}\n\n", self.timeout_error(completion_tokens)).as_bytes())?;
                            let all: Vec<Timings> = timings.iter().flatten().cloned().collect();
                            self.log_done(id, "timeout", prompt_tokens, &Timings::merged(&all));
                            break;
                        }
                        continue;
                    }
                    // what the stop matcher still held back when it ended
                    let mut delta = serde_json::Map::new();
                    if !held_reasoning.is_empty() {
                        delta.insert("reasoning_content".into(), json!(held_reasoning));
                    }
                    if !held_content.is_empty() {
                        delta.insert("content".into(), json!(held_content));
                    }
                    if !delta.is_empty() {
                        chunk(conn, index, Value::Object(delta), None, lp_json(pending))?;
                    }
                    let mut finish_reason = finish.as_openai();
                    // Content after a `<tool_call>` was held back: it is either
                    // tool calls, sent now as one delta, or (if it does not
                    // parse) plain text after all.
                    if !tool_text.is_empty() {
                        let (_, _, calls) = self.parse_chat(token_ids, content, reasoning, None, req);
                        if calls.is_empty() {
                            chunk(conn, index, json!({"content": tool_text}), None, lp_json(pending))?;
                        } else {
                            chunk(conn, index, json!({"tool_calls": self.openai_calls(&calls)}), None, lp_json(pending))?;
                            finish_reason = "tool_calls";
                        }
                    }
                    timings[index] = Some(*t);
                    finishes[index] = finish_reason;
                    left -= 1;
                    let mut body = json!({
                        "id": id_str,
                        "object": "chat.completion.chunk",
                        "created": self.created,
                        "model": self.model_id,
                        "choices": [{
                            "index": index,
                            "delta": {},
                            "finish_reason": finish_reason,
                        }],
                    });
                    if let Some(lp) = lp_json(pending) {
                        body["choices"][0]["logprobs"] = lp;
                    }
                    if left == 0 {
                        // llama.cpp's shape: the chunk with the (last) finish
                        // reason carries `usage` and `timings`, asked for or not
                        let all: Vec<Timings> = timings.iter().flatten().cloned().collect();
                        let merged = Timings::merged(&all);
                        body["usage"] = usage(prompt_tokens, completion_tokens, cached, reasoning_tokens);
                        body["timings"] = merged.to_json();
                        conn.write_chunk(format!("data: {body}\n\n").as_bytes())?;
                        self.log_done(id, &finishes.join(","), prompt_tokens, &merged);
                        break;
                    }
                    conn.write_chunk(format!("data: {body}\n\n").as_bytes())?;
                }
                GenEvent::Failed { message } => {
                    let body = json!({
                        "error": {
                            "message": message,
                            "type": "server_error",
                            "param": Value::Null,
                            "code": Value::Null,
                        }
                    });
                    conn.write_chunk(format!("data: {body}\n\n").as_bytes())?;
                    failed = true;
                    break;
                }
            }
        }
        if include_usage && !failed {
            // the same `usage` and `timings` the finish chunk carried
            let all: Vec<Timings> = timings.iter().flatten().cloned().collect();
            let body = json!({
                "id": id_str,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model_id,
                "choices": [],
                "usage": usage(prompt_tokens, completion_tokens, cached, reasoning_tokens),
                "timings": Timings::merged(&all).to_json(),
            });
            conn.write_chunk(format!("data: {body}\n\n").as_bytes())?;
        }
        conn.write_chunk(b"data: [DONE]\n\n")?;
        conn.finish_chunked()
    }

    fn complete_completion(
        &self,
        conn: &mut Conn,
        submitted: Vec<(u64, Receiver<GenEvent>)>,
        req: &CompletionRequest,
        prompts: &[Vec<u32>],
    ) -> io::Result<()> {
        let n = req.choices.max(1);
        let mut choices = Vec::with_capacity(submitted.len() * n);
        let (mut completion_total, mut cached_total) = (0usize, 0usize);
        let mut last_timings = None;
        let mut reasoning_total = 0usize;
        let ids: Vec<u64> = submitted.iter().map(|s| s.0).collect();
        for (p, ((id, rx), prompt)) in submitted.into_iter().zip(prompts).enumerate() {
            let (dones, plp) = match self.collect(conn, id, rx, n) {
                Ok(v) => v,
                Err(resp) => {
                    for &other in &ids[p..] {
                        self.worker.cancel(other);
                    }
                    return conn.send(&resp);
                }
            };
            let mut timings = Vec::with_capacity(n);
            let mut finishes = Vec::with_capacity(n);
            for done in dones {
                let GenEvent::Done { index, finish, content, completion_tokens, cached_tokens, timings: t, token_ids, logprobs, .. } = done
                else {
                    return conn.send(&error(500, "server_error", "the engine ended without a result"));
                };
                completion_total += completion_tokens;
                reasoning_total += self.reasoning_tokens(&token_ids, false);
                if index == 0 {
                    cached_total += cached_tokens;
                }
                let mut offsets = Offsets::default();
                let (mut text, mut lp) = if req.lp.echo {
                    self.echo_prompt(prompt, plp.as_deref(), req, &mut offsets)
                } else {
                    (String::new(), None)
                };
                text.push_str(&content);
                if let Some(k) = req.lp.sampled {
                    let items: Vec<(u32, Option<&TokenLogprob>)> = token_ids.iter().zip(&logprobs).map(|(&t, l)| (t, Some(l))).collect();
                    let gen = self.legacy_logprobs(&items, k, &mut offsets);
                    lp = Some(match lp {
                        Some(mut p) => {
                            for key in ["tokens", "token_logprobs", "top_logprobs", "text_offset"] {
                                if let (Some(a), Some(b)) = (p[key].as_array_mut(), gen[key].as_array()) {
                                    a.extend(b.iter().cloned());
                                }
                            }
                            p
                        }
                        None => gen,
                    });
                }
                let mut choice = json!({
                    "index": p * n + index,
                    "text": text,
                    "logprobs": lp.unwrap_or(Value::Null),
                    "finish_reason": finish.as_openai(),
                });
                if let (Some(k), Some(pl)) = (req.lp.prompt, plp.as_deref()) {
                    choice["prompt_logprobs"] = self.vllm_prompt_logprobs(pl, k);
                }
                choices.push(choice);
                timings.push(*t);
                finishes.push(finish.as_openai());
            }
            let merged = Timings::merged(&timings);
            self.log_done(id, &finishes.join(","), prompt.len(), &merged);
            last_timings = Some(merged);
        }
        let body = json!({
            "id": self.next_id("cmpl"),
            "object": "text_completion",
            "created": self.created,
            "model": self.model_id,
            "choices": choices,
            "usage": usage(req.prompt_tokens, completion_total, cached_total, reasoning_total),
            "timings": last_timings.unwrap_or_default().to_json(),
        });
        conn.send(&Response::json(200, &body))
    }

    fn stream_completion(
        &self,
        conn: &mut Conn,
        id: u64,
        rx: Receiver<GenEvent>,
        req: &CompletionRequest,
        prompt: &[u32],
    ) -> io::Result<()> {
        let id_str = self.next_id("cmpl");
        let n = req.choices.max(1);
        conn.start_chunked(
            200,
            vec![
                ("Content-Type".into(), "text/event-stream".into()),
                ("Cache-Control".into(), "no-cache".into()),
            ],
        )?;
        let include_usage = req
            .stream_options
            .as_ref()
            .and_then(|o| o.include_usage)
            .unwrap_or(false);
        let chunk = |conn: &mut Conn, index: usize, text: &str, lp: Option<Value>, finish: Option<&str>, extra: Option<(&str, Value)>| -> io::Result<()> {
            let mut choice = json!({
                "index": index,
                "text": text,
                "logprobs": lp.unwrap_or(Value::Null),
                "finish_reason": finish,
            });
            if let Some((k, v)) = extra {
                choice[k] = v;
            }
            let body = json!({
                "id": id_str,
                "object": "text_completion",
                "created": self.created,
                "model": self.model_id,
                "choices": [choice],
            });
            conn.write_chunk(format!("data: {body}\n\n").as_bytes())
        };
        let mut offsets: Vec<Offsets> = (0..n).map(|_| Offsets::default()).collect();
        // an echo with nothing to wait for goes out at once; one with
        // logprobs waits for the prompt's
        if req.lp.echo && req.lp.prompt_top().is_none() {
            for (index, off) in offsets.iter_mut().enumerate() {
                let (text, lp) = self.echo_prompt(prompt, None, req, off);
                chunk(conn, index, &text, lp, None, None)?;
            }
        }
        // per choice: logprobs received with `Token` events, and those not
        // sent yet
        let mut received = vec![0usize; n];
        let mut pending: Vec<Vec<TokenLogprob>> = vec![Vec::new(); n];
        let mut completion_tokens = 0usize;
        let mut cached = 0usize;
        let mut reasoning_tokens = 0usize;
        let mut timings: Vec<Option<Timings>> = vec![None; n];
        let mut finishes: Vec<&str> = vec![""; n];
        let mut left = n;
        let mut timed_out = false;
        // set when the stream ended in an error event: no usage chunk then
        let mut failed = false;
        loop {
            let ev = match self.next_event(conn, id, &rx) {
                Next::Event(ev) => *ev,
                Next::Gone => {
                    self.worker.cancel(id);
                    let _ = conn.finish_chunked();
                    return Ok(());
                }
                Next::Closed => {
                    let _ = conn.finish_chunked();
                    return Ok(());
                }
            };
            match ev {
                GenEvent::Prompt { logprobs } => {
                    // the prompt is every choice's
                    for (index, off) in offsets.iter_mut().enumerate() {
                        let extra = req.lp.prompt.map(|k| ("prompt_logprobs", self.vllm_prompt_logprobs(&logprobs, k)));
                        let (text, lp) = if req.lp.echo {
                            self.echo_prompt(prompt, Some(&logprobs), req, off)
                        } else {
                            (String::new(), None)
                        };
                        chunk(conn, index, &text, lp, None, extra)?;
                    }
                }
                GenEvent::Token { index, content, logprobs, token, .. } => {
                    if index >= n {
                        continue;
                    }
                    received[index] += logprobs.len();
                    pending[index].extend(logprobs);
                    if content.is_empty() {
                        continue;
                    }
                    let off = &mut offsets[index];
                    let lp = req.lp.sampled.map(|k| {
                        let items: Vec<(u32, Option<&TokenLogprob>)> = pending[index].iter().map(|l| (l.token, Some(l))).collect();
                        self.legacy_logprobs(&items, k, off)
                    });
                    if lp.is_none() {
                        off.push(&self.token_bytes(token));
                    }
                    pending[index].clear();
                    chunk(conn, index, &content, lp, None, None)?;
                }
                GenEvent::Done { index, finish, completion_tokens: c, cached_tokens, timings: t, token_ids, logprobs, held_content, .. } => {
                    if index >= n || timings[index].is_some() {
                        continue;
                    }
                    completion_tokens += c;
                    reasoning_tokens += self.reasoning_tokens(&token_ids, false);
                    if index == 0 {
                        cached = cached_tokens;
                    }
                    if finish == Finish::Timeout || timed_out {
                        // as in `stream_chat`
                        timed_out = true;
                        failed = true;
                        timings[index] = Some(*t);
                        left -= 1;
                        if left == 0 {
                            conn.write_chunk(format!("data: {}\n\n", self.timeout_error(completion_tokens)).as_bytes())?;
                            let all: Vec<Timings> = timings.iter().flatten().cloned().collect();
                            self.log_done(id, "timeout", req.prompt_tokens, &Timings::merged(&all));
                            break;
                        }
                        continue;
                    }
                    let (off, pending) = (&mut offsets[index], &mut pending[index]);
                    pending.extend(logprobs.into_iter().skip(received[index]));
                    // what the stop matcher still held back when it ended
                    if !held_content.is_empty() {
                        let lp = req.lp.sampled.filter(|_| !pending.is_empty()).map(|k| {
                            let items: Vec<(u32, Option<&TokenLogprob>)> = pending.iter().map(|l| (l.token, Some(l))).collect();
                            self.legacy_logprobs(&items, k, off)
                        });
                        pending.clear();
                        chunk(conn, index, &held_content, lp, None, None)?;
                    }
                    let lp = req.lp.sampled.filter(|_| !pending.is_empty()).map(|k| {
                        let items: Vec<(u32, Option<&TokenLogprob>)> = pending.iter().map(|l| (l.token, Some(l))).collect();
                        self.legacy_logprobs(&items, k, off)
                    });
                    timings[index] = Some(*t);
                    finishes[index] = finish.as_openai();
                    left -= 1;
                    let mut body = json!({
                        "id": id_str,
                        "object": "text_completion",
                        "created": self.created,
                        "model": self.model_id,
                        "choices": [{
                            "index": index,
                            "text": "",
                            "logprobs": lp.unwrap_or(Value::Null),
                            "finish_reason": finish.as_openai(),
                        }],
                    });
                    if left == 0 {
                        let all: Vec<Timings> = timings.iter().flatten().cloned().collect();
                        let merged = Timings::merged(&all);
                        body["usage"] = usage(req.prompt_tokens, completion_tokens, cached, reasoning_tokens);
                        body["timings"] = merged.to_json();
                        conn.write_chunk(format!("data: {body}\n\n").as_bytes())?;
                        self.log_done(id, &finishes.join(","), req.prompt_tokens, &merged);
                        break;
                    }
                    conn.write_chunk(format!("data: {body}\n\n").as_bytes())?;
                }
                GenEvent::Failed { message } => {
                    let body = json!({
                        "error": {
                            "message": message,
                            "type": "server_error",
                            "param": Value::Null,
                            "code": Value::Null,
                        }
                    });
                    conn.write_chunk(format!("data: {body}\n\n").as_bytes())?;
                    failed = true;
                    break;
                }
            }
        }
        if include_usage && !failed {
            // the same `usage` and `timings` the finish chunk carried
            let all: Vec<Timings> = timings.iter().flatten().cloned().collect();
            let body = json!({
                "id": id_str,
                "object": "text_completion",
                "created": self.created,
                "model": self.model_id,
                "choices": [],
                "usage": usage(req.prompt_tokens, completion_tokens, cached, reasoning_tokens),
                "timings": Timings::merged(&all).to_json(),
            });
            conn.write_chunk(format!("data: {body}\n\n").as_bytes())?;
        }
        conn.write_chunk(b"data: [DONE]\n\n")?;
        conn.finish_chunked()
    }
    // ------------------------------------------------------------ plumbing

    /// Wait for the next event, noticing a client that went away meanwhile.
    fn next_event(&self, conn: &mut Conn, id: u64, rx: &Receiver<GenEvent>) -> Next {
        loop {
            match rx.recv_timeout(POLL) {
                Ok(ev) => return Next::Event(Box::new(ev)),
                Err(RecvTimeoutError::Timeout) => {
                    if conn.peer_gone() {
                        self.worker.cancel(id);
                        return Next::Gone;
                    }
                }
                Err(RecvTimeoutError::Disconnected) => return Next::Closed,
            }
        }
    }

    /// Drain a non-streaming request of `n` choices, cancelling it if the
    /// client leaves.  Returns each choice's `Done`, in index order, and,
    /// when it asked for them, the prompt's logprobs.  A choice that timed
    /// out or was shut down answers for the request (every choice shares its
    /// deadline and its shutdown).
    #[allow(clippy::type_complexity)]
    fn collect(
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

    fn stop_tokens(&self, extra: &[u32]) -> Vec<u32> {
        let mut v: Vec<u32> = vec![self.engine_eos];
        v.extend_from_slice(&self.config_eos);
        for name in ["<|im_end|>", "<|endoftext|>"] {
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
    fn max_new_tokens(&self, asked: Option<usize>, prompt: usize, allow_zero: bool) -> Result<usize, Response> {
        resolve_max_new_tokens(self.max_len, self.default_max_tokens, self.max_max_tokens, asked, prompt, allow_zero)
    }

    /// A completions `prompt`: one prompt, or a list of them (strings or
    /// token-id lists), each answered as its own choice.
    fn prompt_list(&self, prompt: &Value) -> Result<Vec<Vec<u32>>, String> {
        match prompt {
            Value::Array(items) if items.len() > 1 && items.iter().all(|v| v.is_string() || v.is_array()) => {
                if items.len() > 256 {
                    return Err(format!("{} prompts in one request; at most 256", items.len()));
                }
                items.iter().map(|v| self.prompt_tokens(v)).collect()
            }
            Value::Array(items) if items.len() == 1 && items[0].is_array() => Ok(vec![self.prompt_tokens(&items[0])?]),
            other => Ok(vec![self.prompt_tokens(other)?]),
        }
    }

    fn prompt_tokens(&self, prompt: &Value) -> Result<Vec<u32>, String> {
        match prompt {
            Value::String(s) => Ok(self.tok.encode_ordinary(s)),
            Value::Array(items) if items.len() == 1 && items[0].is_string() => {
                Ok(self.tok.encode_ordinary(items[0].as_str().unwrap_or_default()))
            }
            Value::Array(items) => {
                if items.iter().all(|v| v.is_u64()) {
                    let mut out = Vec::with_capacity(items.len());
                    for v in items {
                        let t = v.as_u64().unwrap_or(0) as usize;
                        if t >= self.vocab {
                            return Err(format!(
                                "prompt token {t} is outside this model's vocabulary of {}",
                                self.vocab
                            ));
                        }
                        out.push(t as u32);
                    }
                    Ok(out)
                } else {
                    Err("a prompt is a string, an array of token ids, or a list of either".into())
                }
            }
            Value::Null => Err("prompt is required".into()),
            other => Err(format!("unsupported prompt: {other}")),
        }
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

/// The response for a media processing failure.
fn media_error(e: ImageError, what: &str) -> Response {
    match e {
        ImageError::NotConfigured => error(
            501,
            "not_implemented",
            &format!(
                "this server has no vision tower, so {what} parts cannot be served \
                 (it was started with --no-vision, or the checkpoint has none).  \
                 Text-only requests work."
            ),
        ),
        ImageError::Unsupported(m) => error(400, "invalid_request_error", &format!("unsupported {what}: {m}")),
        ImageError::Failed(m) => error(400, "invalid_request_error", &format!("{what} processing failed: {m}")),
    }
}

/// The URL of an image or video part, in any of the shapes clients send:
/// OpenAI's `{"type": "image_url", "image_url": {"url": ...}}` (or a bare
/// string there), HF's `{"type": "image", "image": ...}` / `"url"` / `"path"`.
fn media_url<'a>(obj: &'a Map<String, Value>, kind: &str, base: &str) -> Option<&'a str> {
    let nested = obj.get(kind).or_else(|| obj.get(&format!("{base}_url"))).or_else(|| obj.get(base));
    let from_nested = nested.and_then(|v| match v {
        Value::String(s) => Some(s.as_str()),
        Value::Object(o) => o.get("url").and_then(Value::as_str),
        _ => None,
    });
    from_nested
        .or_else(|| obj.get("url").and_then(Value::as_str))
        .or_else(|| obj.get("path").and_then(Value::as_str))
}

/// A video part's sampling: keys on the part (or on its `video_url` object)
/// override the request's `mm_processor_kwargs`.
fn part_video_options(obj: &Map<String, Value>, base: VideoOptions) -> Result<VideoOptions, String> {
    let inner = obj.get("video_url").and_then(Value::as_object);
    let get = |k: &str| obj.get(k).or_else(|| inner.and_then(|o| o.get(k)));
    let fps = get("fps").map(|v| v.as_f64().ok_or("fps must be a number")).transpose()?;
    let nf = get("num_frames")
        .or_else(|| get("nframes"))
        .map(|v| v.as_u64().map(|x| x as usize).ok_or("num_frames must be a positive integer"))
        .transpose()?;
    Ok(match (fps, nf) {
        (None, None) => base,
        (Some(f), None) => VideoOptions { fps: Some(f), num_frames: None },
        (None, Some(n)) => VideoOptions { fps: None, num_frames: Some(n) },
        (Some(_), Some(_)) => return Err("a video part may set fps or num_frames, not both".into()),
    })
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

/// A tool call parsed out of a chat response.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Call {
    pub name: String,
    pub arguments: Map<String, Value>,
}

impl Call {
    /// The arguments as a JSON string, as OpenAI's APIs carry them.
    pub fn arguments_json(&self) -> String {
        serde_json::to_string(&self.arguments).unwrap_or_default()
    }
}

/// A finished chat response, split up; see [`Api::finish_chat`].
pub(crate) struct ChatOutput {
    pub content: String,
    pub reasoning: String,
    pub calls: Vec<Call>,
    pub ending: Ending,
}

/// How a chat request ended.
pub(crate) struct Ending {
    /// `Stop`, `Length`, `Cancelled` or `Shutdown` (a timeout is reported
    /// on its own).
    pub finish: Finish,
    /// The stop string that ended it, if one did.
    pub stop: Option<String>,
    /// It ended in tool calls.
    pub calls: bool,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub cached_tokens: usize,
    pub reasoning_tokens: usize,
    pub timings: Timings,
}

/// One step of a streamed chat response; see [`Api::drive_chat`].
pub(crate) enum Piece {
    /// Nothing for a while: a keep-alive is due.
    Idle,
    Reasoning(String),
    Text(String),
    Calls(Vec<Call>),
    End(Ending),
    /// `--request-timeout` ran out after this many tokens.
    Timeout(usize),
    Failed(String),
}

/// A chat request's prompt; see [`Api::chat_prompt`].
struct ChatPrompt {
    tokens: Vec<u32>,
    cache_points: Vec<usize>,
    media: Vec<ImageInput>,
}

enum Next {
    Event(Box<GenEvent>),
    /// The client went away; the request has been cancelled.
    Gone,
    /// The event channel closed without a terminal event.
    Closed,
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
    fn validate(&self) -> Result<(), String> {
        if self.ignore_eos == Some(true) {
            return Err("ignore_eos is not implemented".into());
        }
        Ok(())
    }

    fn min_tokens(&self, max_new: usize) -> Result<usize, String> {
        let m = self.min_tokens.unwrap_or(0);
        if m > max_new {
            return Err(format!("min_tokens {m} is larger than max_tokens {max_new}"));
        }
        Ok(m)
    }
}

#[derive(Debug, Default, Deserialize)]
pub struct ChatRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub messages: Vec<Value>,
    /// Filled in by the server, not by the client.
    #[serde(skip)]
    pub prompt_tokens: usize,
    /// Filled in by the server: whether the template opened a reasoning block.
    #[serde(skip)]
    pub thinking_opened: bool,
    /// Filled in by the server: the tools whose calls the grammar constrains,
    /// with their `parameters` schemas.
    #[serde(skip)]
    pub constrained_tools: Vec<(String, Value)>,
    /// Filled in by the server: the parsed logprobs fields.
    #[serde(skip)]
    pub lp: LogprobAsk,
    #[serde(flatten)]
    pub sampling: SamplingFields,
    #[serde(default)]
    pub n: Option<u32>,
    /// vLLM's (deprecated) extension; only `best_of == n` is accepted.
    #[serde(default)]
    pub best_of: Option<u32>,
    /// Filled in by the server: the number of choices.
    #[serde(skip)]
    pub choices: usize,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop: Option<Value>,
    /// vLLM's extension: token ids that end the response.
    #[serde(default)]
    pub stop_token_ids: Option<Vec<u32>>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub tool_choice: Option<Value>,
    /// `false`: at most one tool call (only enforced with a grammar).
    #[serde(default)]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// `{"effort": ...}`, as some clients send it.
    #[serde(default)]
    pub reasoning: Option<Value>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
    #[serde(default)]
    pub preserve_thinking: Option<bool>,
    /// vLLM's way to pass template switches (`enable_thinking`,
    /// `reasoning_effort`, `preserve_thinking`); it wins over the top level.
    #[serde(default)]
    pub chat_template_kwargs: Option<Map<String, Value>>,
    /// vLLM's way to pass processor options (`fps`, `num_frames` for video).
    #[serde(default)]
    pub mm_processor_kwargs: Option<Map<String, Value>>,
    #[serde(default)]
    pub include_stop_str_in_output: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub logprobs: Option<Value>,
    #[serde(default)]
    pub top_logprobs: Option<Value>,
    /// vLLM's extension: logprobs of the prompt's tokens.
    #[serde(default)]
    pub prompt_logprobs: Option<Value>,
    #[serde(default)]
    pub logit_bias: Option<Value>,
    #[serde(default)]
    pub response_format: Option<Value>,
}

/// `/tokenize`'s own fields; the chat ones are read as a [`ChatRequest`].
#[derive(Debug, Default, Deserialize)]
struct TokenizeFields {
    #[serde(default)]
    prompt: Option<Value>,
    /// Accepted for vLLM compatibility: this tokenizer adds no BOS or EOS.
    #[serde(default)]
    #[allow(dead_code)]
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

#[derive(Debug, Default, Deserialize)]
pub struct CompletionRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub prompt: Value,
    /// Filled in by the server, not by the client.
    #[serde(skip)]
    pub prompt_tokens: usize,
    /// Filled in by the server: the parsed logprobs fields.
    #[serde(skip)]
    pub lp: LogprobAsk,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(flatten)]
    pub sampling: SamplingFields,
    #[serde(default)]
    pub n: Option<u32>,
    /// Only `best_of == n` is accepted (OpenAI's server-side ranking of
    /// more candidates than are returned is not implemented).
    #[serde(default)]
    pub best_of: Option<u32>,
    /// Filled in by the server: the number of choices per prompt.
    #[serde(skip)]
    pub choices: usize,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop: Option<Value>,
    #[serde(default)]
    pub stop_token_ids: Option<Vec<u32>>,
    #[serde(default)]
    pub include_stop_str_in_output: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    #[serde(default)]
    pub logprobs: Option<Value>,
    /// vLLM's extension: logprobs of the prompt's tokens.
    #[serde(default)]
    pub prompt_logprobs: Option<Value>,
    #[serde(default)]
    pub logit_bias: Option<Value>,
    #[serde(default)]
    pub echo: Option<bool>,
    #[serde(default)]
    pub suffix: Option<Value>,
}

/// A value that asks for nothing: absent, `null`, `false`, `0`, `{}` or `[]`.
fn is_noop(v: &Option<Value>) -> bool {
    match v {
        None | Some(Value::Null) | Some(Value::Bool(false)) => true,
        Some(Value::Number(n)) => n.as_f64() == Some(0.0),
        Some(Value::Object(o)) => o.is_empty(),
        Some(Value::Array(a)) => a.is_empty(),
        _ => false,
    }
}

/// The number of choices `n` asks for (`1..=MAX_N`), with `best_of`.
fn choice_count(n: Option<u32>, best_of: Option<u32>) -> Result<usize, String> {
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
fn logprob_count(v: &Option<Value>, name: &str) -> Result<Option<usize>, String> {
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
    fn prompt_top(&self) -> Option<usize> {
        let echo = if self.echo { self.sampled } else { None };
        match (echo, self.prompt) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        }
    }
}

/// `logit_bias`: `{"<token id>": bias}` with every id in the vocabulary and
/// every bias in `[-100, 100]`.
fn parse_logit_bias(v: &Option<Value>, vocab: usize) -> Result<Vec<(u32, f32)>, String> {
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

/// The JSON schema `response_format` asks for: `None` for text, any object
/// for `json_object`, the given schema for `json_schema`.
fn response_schema(rf: &Option<Value>) -> Result<Option<Value>, String> {
    let Some(rf) = rf.as_ref().filter(|v| !v.is_null()) else {
        return Ok(None);
    };
    match rf.get("type").and_then(Value::as_str) {
        Some("text") => Ok(None),
        Some("json_object") => Ok(Some(json!({"type": "object"}))),
        Some("json_schema") => {
            let js = rf
                .get("json_schema")
                .and_then(Value::as_object)
                .ok_or("response_format json_schema needs a \"json_schema\" object")?;
            match js.get("schema") {
                None | Some(Value::Null) => Ok(Some(json!({"type": "object"}))),
                Some(s @ Value::Object(_)) => Ok(Some(s.clone())),
                Some(Value::Bool(true)) => Ok(Some(json!({}))),
                Some(other) => Err(format!("response_format json_schema.schema must be a JSON schema object, got {other}")),
            }
        }
        other => Err(format!(
            "response_format type {} is not supported; use text, json_object or json_schema",
            other.map(|t| format!("{t:?}")).unwrap_or_else(|| "(missing)".into())
        )),
    }
}

/// `tool_choice`: `None` for `"none"` (the tools are not shown), else what
/// the grammar enforces.  An absent value is `auto`.
fn parse_tool_choice(tc: &Option<Value>) -> Result<Option<ToolChoice>, String> {
    match tc {
        None | Some(Value::Null) => Ok(Some(ToolChoice::Auto)),
        Some(Value::String(s)) => match s.as_str() {
            "auto" => Ok(Some(ToolChoice::Auto)),
            "none" => Ok(None),
            "required" => Ok(Some(ToolChoice::Required)),
            other => Err(format!("tool_choice {other:?} is not one of none, auto, required")),
        },
        Some(Value::Object(o)) => {
            // `{"type": "function", "function": {"name": ..}}`, or the
            // Responses API's `{"type": "function", "name": ..}`
            let name = o
                .get("function")
                .and_then(|f| f.get("name"))
                .or_else(|| o.get("name"))
                .and_then(Value::as_str)
                .ok_or("tool_choice as an object must name a function")?;
            Ok(Some(ToolChoice::Named(name.to_string())))
        }
        Some(other) => Err(format!("tool_choice must be a string or an object, got {other}")),
    }
}

fn parse_stops(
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

/// The thinking switches a chat request resolved to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Thinking {
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub preserve_thinking: Option<bool>,
}

impl Thinking {
    /// Whether the generation prompt leaves a `<think>` block open, i.e. the
    /// response starts in its reasoning.
    pub fn opened(&self) -> bool {
        ChatEncoder::normalize_thinking_controls(self.enable_thinking, self.reasoning_effort)
            .map(|e| e != ReasoningEffort::Off)
            .unwrap_or(true)
    }
}

impl ChatRequest {
    fn validate(&self) -> Result<(), String> {
        if self.messages.is_empty() {
            return Err("`messages` must not be empty".into());
        }
        choice_count(self.n, self.best_of)?;
        response_schema(&self.response_format)?;
        parse_tool_choice(&self.tool_choice)?;
        self.logprob_ask()?;
        if self.model.as_deref().is_some_and(|m| m.is_empty()) {
            return Err("`model` must not be empty".into());
        }
        self.sampling.validate()?;
        Ok(())
    }

    /// `logprobs` (a boolean), `top_logprobs` (only with `logprobs: true`,
    /// as OpenAI requires), `prompt_logprobs`.
    pub fn logprob_ask(&self) -> Result<LogprobAsk, String> {
        let on = match &self.logprobs {
            None | Some(Value::Null) => false,
            Some(Value::Bool(b)) => *b,
            Some(other) => return Err(format!("logprobs must be a boolean on chat completions, got {other}")),
        };
        let top = logprob_count(&self.top_logprobs, "top_logprobs")?;
        if top.is_some_and(|k| k > 0) && !on {
            return Err("top_logprobs requires logprobs: true".into());
        }
        Ok(LogprobAsk {
            sampled: on.then(|| top.unwrap_or(0)),
            echo: false,
            prompt: logprob_count(&self.prompt_logprobs, "prompt_logprobs")?,
        })
    }

    /// `tool_choice: "none"` means the model must not see the tools.
    /// `required` and a named function are enforced by a grammar.
    fn tool_choice_is_none(&self) -> bool {
        matches!(&self.tool_choice, Some(Value::String(s)) if s == "none")
    }

    /// Resolve the thinking switches: `chat_template_kwargs` first, then the
    /// top-level fields, then `reasoning.effort`, then the server's defaults.
    pub fn thinking(&self, d: &ChatDefaults) -> Result<Thinking, String> {
        let kw = self.chat_template_kwargs.as_ref();
        let kw_bool = |k: &str| -> Result<Option<bool>, String> {
            match kw.and_then(|m| m.get(k)) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::Bool(b)) => Ok(Some(*b)),
                Some(other) => Err(format!("chat_template_kwargs.{k} must be true or false, got {other}")),
            }
        };
        let enable = kw_bool("enable_thinking")?.or(self.enable_thinking);
        let preserve = kw_bool("preserve_thinking")?.or(self.preserve_thinking).or(d.preserve_thinking);
        let effort_kw = match kw.and_then(|m| m.get("reasoning_effort")) {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.clone()),
            Some(other) => return Err(format!("chat_template_kwargs.reasoning_effort must be a string, got {other}")),
        };
        let effort_obj = self
            .reasoning
            .as_ref()
            .and_then(|r| r.get("effort"))
            .and_then(Value::as_str)
            .map(str::to_string);
        let effort = effort_kw
            .or_else(|| self.reasoning_effort.clone())
            .or(effort_obj)
            .map(|s| parse_effort(&s))
            .transpose()?;
        let (enable, effort) = match (enable, effort) {
            // nothing asked: the server's default (the model's when unset)
            (None, None) => (None, d.reasoning_effort),
            // thinking on, level unsaid: the server's level unless that is off
            (Some(true), None) => (Some(true), d.reasoning_effort.filter(|e| *e != ReasoningEffort::Off)),
            other => other,
        };
        ChatEncoder::normalize_thinking_controls(enable, effort).map_err(|e| e.to_string())?;
        Ok(Thinking { enable_thinking: enable, reasoning_effort: effort, preserve_thinking: preserve })
    }

    /// Video sampling from `mm_processor_kwargs`.
    fn video_options(&self) -> Result<VideoOptions, String> {
        let Some(kw) = &self.mm_processor_kwargs else {
            return Ok(VideoOptions::default());
        };
        let fps = match kw.get("fps") {
            None | Some(Value::Null) => None,
            Some(v) => Some(v.as_f64().ok_or("mm_processor_kwargs.fps must be a number")?),
        };
        let num_frames = match kw.get("num_frames").or_else(|| kw.get("nframes")) {
            None | Some(Value::Null) => None,
            Some(v) => Some(v.as_u64().ok_or("mm_processor_kwargs.num_frames must be a positive integer")? as usize),
        };
        if kw.get("do_sample_frames") == Some(&Value::Bool(false)) {
            return Err("do_sample_frames = false (every frame of the video) is not supported; \
                        set fps or num_frames instead"
                .into());
        }
        if fps.is_some() && num_frames.is_some() {
            return Err("mm_processor_kwargs may set fps or num_frames, not both".into());
        }
        Ok(VideoOptions { fps, num_frames })
    }

    fn stops(&self) -> Result<StopSpec, String> {
        parse_stops(
            &self.stop,
            &self.stop_token_ids,
            self.include_stop_str_in_output.unwrap_or(false),
        )
    }

    fn stop_token_ids(&self) -> Vec<u32> {
        self.stop_token_ids.clone().unwrap_or_default()
    }
}

impl CompletionRequest {
    fn validate(&self) -> Result<(), String> {
        choice_count(self.n, self.best_of)?;
        self.logprob_ask()?;
        if !is_noop(&self.suffix) && self.suffix != Some(Value::String(String::new())) {
            return Err("suffix is not implemented".into());
        }
        self.sampling.validate()?;
        Ok(())
    }

    fn stops(&self) -> Result<StopSpec, String> {
        parse_stops(
            &self.stop,
            &self.stop_token_ids,
            self.include_stop_str_in_output.unwrap_or(false),
        )
    }

    fn stop_token_ids(&self) -> Vec<u32> {
        self.stop_token_ids.clone().unwrap_or_default()
    }

    /// `logprobs` (an integer; `true` is read as 0, as some clients send
    /// it), `echo`, `prompt_logprobs`.
    pub fn logprob_ask(&self) -> Result<LogprobAsk, String> {
        let sampled = match &self.logprobs {
            Some(Value::Bool(b)) => b.then_some(0),
            v => logprob_count(v, "logprobs")?,
        };
        Ok(LogprobAsk {
            sampled,
            echo: self.echo.unwrap_or(false),
            prompt: logprob_count(&self.prompt_logprobs, "prompt_logprobs")?,
        })
    }
}

// ---------------------------------------------------------------- helpers

/// The `usage` object: OpenAI's, with the prompt tokens the prefix cache
/// reused in `prompt_tokens_details.cached_tokens` and the response's
/// reasoning tokens in `completion_tokens_details.reasoning_tokens` (what
/// llama-swap and other proxies read; `0` when the response had none).
fn usage(prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize, reasoning_tokens: usize) -> Value {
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

fn now() -> u64 {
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
    fn thinking_switches_resolve_like_the_model_card() {
        let none = ChatDefaults::default();
        // nothing said: the model's default (thinking, high)
        let t = chat(json!({"messages": []})).thinking(&none).unwrap();
        assert!(t.opened());
        assert_eq!(t.reasoning_effort, None);
        // chat_template_kwargs wins over the top level
        let t = chat(json!({"messages": [], "reasoning_effort": "high",
                             "chat_template_kwargs": {"reasoning_effort": "off", "preserve_thinking": false}}))
            .thinking(&none)
            .unwrap();
        assert_eq!(t.reasoning_effort, Some(ReasoningEffort::Off));
        assert_eq!(t.preserve_thinking, Some(false));
        assert!(!t.opened());
        // enable_thinking false is effort off
        let t = chat(json!({"messages": [], "chat_template_kwargs": {"enable_thinking": false}})).thinking(&none).unwrap();
        assert!(!t.opened());
        // OpenAI's names map to the nearest level; reasoning.effort works too
        let t = chat(json!({"messages": [], "reasoning_effort": "medium"})).thinking(&none).unwrap();
        assert_eq!(t.reasoning_effort, Some(ReasoningEffort::High));
        let t = chat(json!({"messages": [], "reasoning": {"effort": "minimal"}})).thinking(&none).unwrap();
        assert_eq!(t.reasoning_effort, Some(ReasoningEffort::Low));
        // a conflict is an error, as in the reference encoder
        assert!(chat(json!({"messages": [], "enable_thinking": false, "reasoning_effort": "high"})).thinking(&none).is_err());
        assert!(chat(json!({"messages": [], "reasoning_effort": "extreme"})).thinking(&none).is_err());
        // the server's default applies only when the request is silent
        let low = ChatDefaults { reasoning_effort: Some(ReasoningEffort::Low), preserve_thinking: None };
        assert_eq!(chat(json!({"messages": []})).thinking(&low).unwrap().reasoning_effort, Some(ReasoningEffort::Low));
        let off = ChatDefaults { reasoning_effort: Some(ReasoningEffort::Off), preserve_thinking: None };
        let t = chat(json!({"messages": [], "enable_thinking": true})).thinking(&off).unwrap();
        assert!(t.opened(), "enable_thinking=true overrides a server default of off");
    }

    #[test]
    fn noop_values_of_unsupported_fields_are_accepted() {
        assert!(chat(json!({"messages": [1], "logprobs": false, "top_logprobs": 0, "n": 1,
                            "response_format": {"type": "text"}, "logit_bias": {}}))
            .validate()
            .is_ok());
        assert!(chat(json!({"messages": [1], "logprobs": true, "top_logprobs": 20})).validate().is_ok());
        assert!(chat(json!({"messages": [1], "top_logprobs": 2})).validate().is_err());
        assert!(chat(json!({"messages": [1], "logprobs": true, "top_logprobs": 21})).validate().is_err());
        assert!(chat(json!({"messages": [1], "logprobs": 3})).validate().is_err());
        assert!(chat(json!({"messages": [1], "response_format": {"type": "json_object"}})).validate().is_ok());
        assert!(chat(json!({"messages": [1], "response_format": {"type": "regex"}})).validate().is_err());
        assert!(chat(json!({"messages": [1], "response_format": {"type": "json_schema"}})).validate().is_err());
        assert!(chat(json!({"messages": [1], "tool_choice": "always"})).validate().is_err());
        assert!(chat(json!({"messages": [1], "tool_choice": {"type": "function", "function": {"name": "f"}}}))
            .validate()
            .is_ok());
        assert!(chat(json!({"messages": [1], "n": 2})).validate().is_ok());
        assert!(chat(json!({"messages": [1], "n": MAX_N})).validate().is_ok());
        assert!(chat(json!({"messages": [1], "n": MAX_N + 1})).validate().is_err());
        assert!(chat(json!({"messages": [1], "n": 0})).validate().is_err());
        assert!(chat(json!({"messages": [1], "n": 3, "best_of": 3})).validate().is_ok());
        assert!(chat(json!({"messages": [1], "n": 2, "best_of": 4})).validate().is_err());
        assert!(chat(json!({"messages": [1], "best_of": 2})).validate().is_err());
        assert!(chat(json!({"messages": [1], "ignore_eos": true})).validate().is_err());
        assert!(chat(json!({"messages": [1], "ignore_eos": false})).validate().is_ok());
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
    fn media_urls_in_every_shape() {
        let o = |v: Value| v.as_object().unwrap().clone();
        let a = o(json!({"type": "image_url", "image_url": {"url": "data:x"}}));
        assert_eq!(media_url(&a, "image_url", "image"), Some("data:x"));
        let b = o(json!({"type": "image_url", "image_url": "data:y"}));
        assert_eq!(media_url(&b, "image_url", "image"), Some("data:y"));
        let c = o(json!({"type": "video", "video": "https://v"}));
        assert_eq!(media_url(&c, "video", "video"), Some("https://v"));
        let d = o(json!({"type": "video", "url": "file:///v.mp4"}));
        assert_eq!(media_url(&d, "video", "video"), Some("file:///v.mp4"));
        let e = o(json!({"type": "video_url", "video_url": {"url": "u"}, "fps": 1}));
        assert_eq!(part_video_options(&e, VideoOptions::default()).unwrap().fps, Some(1.0));
        let f = o(json!({"type": "video_url", "video_url": {"url": "u", "num_frames": 8}}));
        assert_eq!(part_video_options(&f, VideoOptions { fps: Some(3.0), num_frames: None }).unwrap(),
                   VideoOptions { fps: None, num_frames: Some(8) });
    }

    #[test]
    fn effort_names() {
        assert_eq!(parse_effort("XHIGH").unwrap(), ReasoningEffort::XHigh);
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
