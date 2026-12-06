//! The OpenAI-compatible surface: request parsing, validation, and the
//! streaming and non-streaming response shapes.
//!
//! Deliberately permissive about fields it does not know (OpenAI clients send
//! plenty) and strict about the ones it cannot honour: `n > 1`, `logprobs` and
//! `logit_bias` change the *output*, so they are refused with a 400 rather than
//! silently ignored.  Their no-op values (`n: 1`, `logprobs: false`) are fine.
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
//! Media: `image_url` / `image` and `video_url` / `video` content parts, by
//! data URL, `http(s)` URL or allowed local file (see [`crate::media`]).
//! Video sampling can be steered with `mm_processor_kwargs: {"fps": ...}` or
//! `{"num_frames": ...}`, or the same keys on the content part.

use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::{json, Map, Value};
use tenyak_engine::forward::ImageInput;
use tenyak_engine::videoproc::ProcessedVideo;
use tenyak_tokenizer::{ChatEncoder, ChatOptions, Message, ReasoningEffort, Tokenizer};

use crate::generate::{GenEvent, GenerateRequest, Timings};
use crate::grammar::{build_lark, is_string_schema, Grammars, Spec, ToolChoice, ToolDef, ToolTokens};
use crate::http::{Conn, Handler, Request, Response};
use crate::images::{placeholders_for, ImageError, ImageProcessor, ImageRequest};
use crate::media::MediaPolicy;
use crate::sampler::SamplingParams;
use crate::stop::StopSpec;
use crate::video::{placeholder_ids, NoVideoProcessor, VideoOptions, VideoProcessor};
use crate::worker::WorkerHandle;

/// How often a streaming response checks whether the client is still there.
const POLL: Duration = Duration::from_millis(50);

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
            defaults: ModelDefaults::default(),
            chat_defaults: ChatDefaults::default(),
            default_max_tokens: None,
            max_max_tokens: None,
            api_key: None,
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
        let body = json!({
            "status": "ok",
            "model": self.model_id,
            "active_requests": s.active.load(Ordering::Relaxed),
            "running_requests": s.running.load(Ordering::Relaxed),
            "waiting_requests": s.waiting.load(Ordering::Relaxed),
            "steps": s.steps.load(Ordering::Relaxed),
            "rows": s.rows.load(Ordering::Relaxed),
            "failed_requests": s.failed.load(Ordering::Relaxed),
            "prefix_cache": {
                "enabled": self.worker.info().prefix_checkpoints.is_some(),
                "hits": s.prefix_hits.load(Ordering::Relaxed),
                "misses": s.prefix_misses.load(Ordering::Relaxed),
                "cached_tokens": s.prefix_cached_tokens.load(Ordering::Relaxed),
                "prompt_tokens": s.prefix_prompt_tokens.load(Ordering::Relaxed),
                "copies": s.prefix_copies.load(Ordering::Relaxed),
                "copied_tokens": s.prefix_copied_tokens.load(Ordering::Relaxed),
                "waits": s.prefix_waits.load(Ordering::Relaxed),
            },
        });
        conn.send(&Response::json(200, &body))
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
        let thinking = match parsed.thinking(&self.chat_defaults) {
            Ok(t) => t,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        // a schema or tool_choice the grammar cannot express is refused
        // before the prompt is built
        let grammar = match self.chat_grammar(&mut parsed) {
            Ok(g) => g,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };

        // ---- messages, media, prompt ----------------------------------
        let mut messages = Vec::with_capacity(parsed.messages.len());
        for m in &parsed.messages {
            match Message::from_value(m) {
                Ok(v) => messages.push(v),
                Err(e) => {
                    return conn.send(&error(
                        400,
                        "invalid_request_error",
                        &format!("bad message: {e}"),
                    ))
                }
            }
        }
        let (images, videos) = match self.load_media(&parsed) {
            Ok(v) => v,
            Err(resp) => return conn.send(&resp),
        };

        let mut opts = ChatOptions::new();
        opts.tools = if parsed.tool_choice_is_none() { None } else { parsed.tools.clone() };
        opts.add_generation_prompt = true;
        opts.enable_thinking = thinking.enable_thinking;
        opts.reasoning_effort = thinking.reasoning_effort;
        opts.preserve_thinking = thinking.preserve_thinking;
        let thinking_opened = thinking.opened();
        let (tokens, mut cache_points) = match self.tok.apply_chat_template_with_boundaries(&messages, &opts) {
            Ok(v) => v,
            Err(e) => {
                return conn.send(&error(
                    400,
                    "invalid_request_error",
                    &format!("the chat template rejected this conversation: {e}"),
                ))
            }
        };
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
            match self.expand_media(&tokens, images, videos) {
                Ok(v) => v,
                Err(resp) => return conn.send(&resp),
            }
        };

        let max_new = match self.max_new_tokens(parsed.max_completion_tokens.or(parsed.max_tokens), tokens.len()) {
            Ok(v) => v,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        let min_tokens = match parsed.sampling.min_tokens(max_new) {
            Ok(v) => v,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        parsed.prompt_tokens = tokens.len();
        parsed.thinking_opened = thinking_opened;

        let stop_tokens = self.stop_tokens(&parsed.stop_token_ids());
        let (tx, rx) = channel();
        let gen = GenerateRequest {
            prompt_tokens: tokens.len(),
            tokens,
            cache_points,
            image_token_id: if media.is_empty() { None } else { self.image_token_id.map(|t| t as u64) },
            images: media,
            max_new_tokens: max_new,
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
        };
        let id = match self.worker.submit(gen) {
            Ok(id) => id,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };

        if parsed.stream.unwrap_or(false) {
            self.stream_chat(conn, id, rx, &parsed)
        } else {
            self.complete_chat(conn, id, rx, &parsed)
        }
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
        let parsed: CompletionRequest = match serde_json::from_value(body) {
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
        let tokens = match self.prompt_tokens(&parsed.prompt) {
            Ok(v) => v,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        let max_new = match self.max_new_tokens(parsed.max_tokens, tokens.len()) {
            Ok(v) => v,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        let min_tokens = match parsed.sampling.min_tokens(max_new) {
            Ok(v) => v,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        let mut parsed = parsed;
        parsed.prompt_tokens = tokens.len();
        let stop_tokens = self.stop_tokens(&parsed.stop_token_ids());
        let (tx, rx) = channel();
        let gen = GenerateRequest {
            prompt_tokens: tokens.len(),
            tokens,
            cache_points: Vec::new(),
            images: Vec::new(),
            image_token_id: None,
            max_new_tokens: max_new,
            min_tokens,
            sampling,
            seed: parsed.sampling.seed.map(|s| s as u64),
            stops,
            stop_tokens,
            think_open: None,
            think_close: None,
            starts_in_reasoning: false,
            tool_call_open: None,
            grammar: None,
            events: tx,
            arrived,
        };
        let id = match self.worker.submit(gen) {
            Ok(id) => id,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        if parsed.stream.unwrap_or(false) {
            self.stream_completion(conn, id, rx, &parsed)
        } else {
            self.complete_completion(conn, id, rx, &parsed)
        }
    }

    // ------------------------------------------------------------ responses

    /// Split a finished chat response into content, reasoning and tool calls
    /// with the tokenizer's own protocol parser.  It wants the reasoning
    /// block closed, and the template opened it, so the opening control token
    /// is put back in front.
    fn parse_chat(&self, token_ids: Vec<u32>, content: String, reasoning: String, req: &ChatRequest) -> (String, String, Vec<Value>) {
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
                    .enumerate()
                    .map(|(i, tc)| {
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
                        json!({
                            "index": i,
                            "id": format!("call_{}_{}", self.counter.fetch_add(1, Ordering::Relaxed), i),
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": serde_json::to_string(&arguments).unwrap_or_default(),
                            },
                        })
                    })
                    .collect();
                (p.content.unwrap_or_default(), p.reasoning_content.unwrap_or(reasoning), calls)
            }
            Err(_) => (content, reasoning, Vec::new()),
        }
    }

    fn complete_chat(
        &self,
        conn: &mut Conn,
        id: u64,
        rx: Receiver<GenEvent>,
        req: &ChatRequest,
    ) -> io::Result<()> {
        let prompt_tokens = req.prompt_tokens;
        let events = match self.collect(conn, id, rx) {
            Ok(v) => v,
            Err(resp) => return conn.send(&resp),
        };
        let GenEvent::Done {
            finish,
            content,
            reasoning,
            completion_tokens,
            token_ids,
            cached_tokens,
            timings,
            ..
        } = events
        else {
            return conn.send(&error(500, "server_error", "the engine ended without a result"));
        };
        let (content, reasoning, tool_calls) = self.parse_chat(token_ids, content, reasoning, req);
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
            message["tool_calls"] = Value::Array(tool_calls);
        }
        let body = json!({
            "id": self.next_id("chatcmpl"),
            "object": "chat.completion",
            "created": self.created,
            "model": self.model_id,
            "choices": [{
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }],
            "usage": usage(prompt_tokens, completion_tokens, cached_tokens),
            "timings": timings.to_json(),
        });
        self.log_done(id, finish_reason, prompt_tokens, &timings);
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
        conn.start_chunked(
            200,
            vec![
                ("Content-Type".into(), "text/event-stream".into()),
                ("Cache-Control".into(), "no-cache".into()),
                ("X-Accel-Buffering".into(), "no".into()),
            ],
        )?;
        let chunk = |conn: &mut Conn, delta: Value, finish: Option<&str>| -> io::Result<()> {
            let body = json!({
                "id": id_str,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model_id,
                "choices": [{
                    "index": 0,
                    "delta": delta,
                    "finish_reason": finish,
                }],
            });
            conn.write_chunk(format!("data: {body}\n\n").as_bytes())
        };
        chunk(conn, json!({"role": "assistant"}), None)?;
        let prompt_tokens = req.prompt_tokens;

        let include_usage = req
            .stream_options
            .as_ref()
            .and_then(|o| o.include_usage)
            .unwrap_or(false);
        let mut completion_tokens = 0usize;
        let mut cached = 0usize;
        loop {
            let ev = match self.next_event(conn, id, &rx) {
                Next::Event(ev) => ev,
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
                GenEvent::Token {
                    content, reasoning, ..
                } => {
                    let mut delta = serde_json::Map::new();
                    if !content.is_empty() {
                        delta.insert("content".into(), json!(content));
                    }
                    if !reasoning.is_empty() {
                        delta.insert("reasoning_content".into(), json!(reasoning));
                    }
                    if !delta.is_empty() {
                        chunk(conn, Value::Object(delta), None)?;
                    }
                }
                GenEvent::Done {
                    finish,
                    completion_tokens: n,
                    token_ids,
                    tool_text,
                    content,
                    reasoning,
                    cached_tokens,
                    timings,
                } => {
                    completion_tokens = n;
                    cached = cached_tokens;
                    let mut finish_reason = finish.as_openai();
                    // Content after a `<tool_call>` was held back: it is either
                    // tool calls, sent now as one delta, or (if it does not
                    // parse) plain text after all.
                    if !tool_text.is_empty() {
                        let (_, _, calls) = self.parse_chat(token_ids, content, reasoning, req);
                        if calls.is_empty() {
                            chunk(conn, json!({"content": tool_text}), None)?;
                        } else {
                            chunk(conn, json!({"tool_calls": calls}), None)?;
                            finish_reason = "tool_calls";
                        }
                    }
                    // llama.cpp's shape: the chunk with the finish reason
                    // carries `usage` and `timings`, asked for or not
                    let body = json!({
                        "id": id_str,
                        "object": "chat.completion.chunk",
                        "created": self.created,
                        "model": self.model_id,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason,
                        }],
                        "usage": usage(prompt_tokens, n, cached_tokens),
                        "timings": timings.to_json(),
                    });
                    conn.write_chunk(format!("data: {body}\n\n").as_bytes())?;
                    self.log_done(id, finish_reason, prompt_tokens, &timings);
                    break;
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
                    break;
                }
            }
        }
        if include_usage {
            let body = json!({
                "id": id_str,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model_id,
                "choices": [],
                "usage": usage(prompt_tokens, completion_tokens, cached),
            });
            conn.write_chunk(format!("data: {body}\n\n").as_bytes())?;
        }
        conn.write_chunk(b"data: [DONE]\n\n")?;
        conn.finish_chunked()
    }

    fn complete_completion(
        &self,
        conn: &mut Conn,
        id: u64,
        rx: Receiver<GenEvent>,
        req: &CompletionRequest,
    ) -> io::Result<()> {
        let prompt_tokens = req.prompt_tokens;
        let events = match self.collect(conn, id, rx) {
            Ok(v) => v,
            Err(resp) => return conn.send(&resp),
        };
        let GenEvent::Done {
            finish,
            content,
            completion_tokens,
            cached_tokens,
            timings,
            ..
        } = events
        else {
            return conn.send(&error(500, "server_error", "the engine ended without a result"));
        };
        self.log_done(id, finish.as_openai(), prompt_tokens, &timings);
        let body = json!({
            "id": self.next_id("cmpl"),
            "object": "text_completion",
            "created": self.created,
            "model": self.model_id,
            "choices": [{
                "index": 0,
                "text": content,
                "logprobs": Value::Null,
                "finish_reason": finish.as_openai(),
            }],
            "usage": usage(prompt_tokens, completion_tokens, cached_tokens),
            "timings": timings.to_json(),
        });
        conn.send(&Response::json(200, &body))
    }

    fn stream_completion(
        &self,
        conn: &mut Conn,
        id: u64,
        rx: Receiver<GenEvent>,
        req: &CompletionRequest,
    ) -> io::Result<()> {
        let id_str = self.next_id("cmpl");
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
        let mut completion_tokens = 0usize;
        let mut cached = 0usize;
        loop {
            let ev = match self.next_event(conn, id, &rx) {
                Next::Event(ev) => ev,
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
                GenEvent::Token { content, .. } if !content.is_empty() => {
                    let body = json!({
                        "id": id_str,
                        "object": "text_completion",
                        "created": self.created,
                        "model": self.model_id,
                        "choices": [{
                            "index": 0,
                            "text": content,
                            "logprobs": Value::Null,
                            "finish_reason": Value::Null,
                        }],
                    });
                    conn.write_chunk(format!("data: {body}\n\n").as_bytes())?;
                }
                GenEvent::Token { .. } => {}
                GenEvent::Done { finish, completion_tokens: n, cached_tokens, timings, .. } => {
                    completion_tokens = n;
                    cached = cached_tokens;
                    let body = json!({
                        "id": id_str,
                        "object": "text_completion",
                        "created": self.created,
                        "model": self.model_id,
                        "choices": [{
                            "index": 0,
                            "text": "",
                            "logprobs": Value::Null,
                            "finish_reason": finish.as_openai(),
                        }],
                        "usage": usage(req.prompt_tokens, n, cached_tokens),
                        "timings": timings.to_json(),
                    });
                    conn.write_chunk(format!("data: {body}\n\n").as_bytes())?;
                    self.log_done(id, finish.as_openai(), req.prompt_tokens, &timings);
                    break;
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
                    break;
                }
            }
        }
        if include_usage {
            let body = json!({
                "id": id_str,
                "object": "text_completion",
                "created": self.created,
                "model": self.model_id,
                "choices": [],
                "usage": usage(req.prompt_tokens, completion_tokens, cached),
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
                Ok(ev) => return Next::Event(ev),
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

    /// Drain a non-streaming request, cancelling it if the client leaves.
    fn collect(
        &self,
        conn: &mut Conn,
        id: u64,
        rx: Receiver<GenEvent>,
    ) -> Result<GenEvent, Response> {
        loop {
            match self.next_event(conn, id, &rx) {
                Next::Event(ev) if ev.is_terminal() => {
                    return match ev {
                        GenEvent::Done { .. } => Ok(ev),
                        GenEvent::Failed { message } => {
                            Err(error(500, "server_error", &message))
                        }
                        _ => unreachable!("only terminal events reach here"),
                    };
                }
                Next::Event(_) => continue,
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
    /// `--default-max-tokens`, if set).  A request that asks for more than the
    /// context or the server's limit is refused rather than silently clamped:
    /// a client that asked for 4096 and got 64 without being told has a bug it
    /// cannot see.
    fn max_new_tokens(&self, asked: Option<usize>, prompt: usize) -> Result<usize, String> {
        let room = self.max_len.saturating_sub(prompt);
        if room == 0 {
            return Err(format!(
                "the prompt is {prompt} tokens, which fills this server's context of {} \
                 (raise --max-len)",
                self.max_len
            ));
        }
        let n = match asked {
            Some(n) => n,
            None => self.default_max_tokens.map_or(room, |d| d.min(room)),
        };
        if n == 0 {
            return Err("max_tokens must be at least 1".into());
        }
        if let Some(limit) = self.max_max_tokens {
            if n > limit {
                return Err(format!("max_tokens {n} is above this server's limit of {limit}"));
            }
        }
        if n > room {
            return Err(format!(
                "the prompt is {prompt} tokens and {n} more were asked for, which does not fit \
                 in this server's context of {} (ask for at most {room}, or raise --max-len)",
                self.max_len
            ));
        }
        Ok(n)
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
                    Err(
                        "only a string prompt or an array of token ids is supported here; \
                         several prompts need n > 1, which this server does not implement"
                            .into(),
                    )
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

enum Next {
    Event(GenEvent),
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
        if !public && !self.authorised(req) {
            return conn.send(&error(401, "authentication_error", "missing or wrong API key"));
        }
        match (req.method.as_str(), path) {
            ("GET", "/health") | ("GET", "/healthz") | ("GET", "") => self.health(conn),
            ("GET", "/metrics") => self.metrics(conn),
            ("GET", "/v1/models") => self.models(conn),
            ("POST", "/v1/chat/completions") => self.chat(req, conn),
            ("POST", "/v1/completions") => self.completions(req, conn),
            ("GET", _) => conn.send(&error(
                404,
                "invalid_request_error",
                &format!("no such endpoint: {} {}", req.method, req.path),
            )),
            _ => conn.send(&error(
                405,
                "invalid_request_error",
                &format!("{} is not allowed on {}", req.method, req.path),
            )),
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
    #[serde(flatten)]
    pub sampling: SamplingFields,
    #[serde(default)]
    pub n: Option<u32>,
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
    #[serde(default)]
    pub logit_bias: Option<Value>,
    #[serde(default)]
    pub response_format: Option<Value>,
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
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(flatten)]
    pub sampling: SamplingFields,
    #[serde(default)]
    pub n: Option<u32>,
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

fn refuse_unsupported(
    n: Option<u32>,
    logprobs: &Option<Value>,
    logit_bias: &Option<Value>,
    echo: Option<bool>,
) -> Result<(), String> {
    if let Some(n) = n {
        if n != 1 {
            return Err(format!(
                "n = {n} is not supported: this server generates one sequence per request"
            ));
        }
    }
    if !is_noop(logprobs) {
        return Err("logprobs is not implemented".into());
    }
    if !is_noop(logit_bias) {
        return Err("logit_bias is not implemented".into());
    }
    if echo == Some(true) {
        return Err("echo is not implemented".into());
    }
    Ok(())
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
        refuse_unsupported(self.n, &self.logprobs, &self.logit_bias, None)?;
        response_schema(&self.response_format)?;
        parse_tool_choice(&self.tool_choice)?;
        if !is_noop(&self.top_logprobs) {
            return Err("top_logprobs is not implemented".into());
        }
        if self.model.as_deref().is_some_and(|m| m.is_empty()) {
            return Err("`model` must not be empty".into());
        }
        self.sampling.validate()?;
        Ok(())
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
        refuse_unsupported(self.n, &self.logprobs, &self.logit_bias, self.echo)?;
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
}

// ---------------------------------------------------------------- helpers

/// The `usage` object: OpenAI's, with the prompt tokens the prefix cache
/// reused in `prompt_tokens_details.cached_tokens`.
fn usage(prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": { "cached_tokens": cached_tokens },
    })
}

pub fn error(status: u16, kind: &str, message: &str) -> Response {
    Response::json(
        status,
        &json!({
            "error": {
                "message": message,
                "type": kind,
                "param": Value::Null,
                "code": Value::Null,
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
        assert!(chat(json!({"messages": [1], "logprobs": true})).validate().is_err());
        assert!(chat(json!({"messages": [1], "response_format": {"type": "json_object"}})).validate().is_ok());
        assert!(chat(json!({"messages": [1], "response_format": {"type": "regex"}})).validate().is_err());
        assert!(chat(json!({"messages": [1], "response_format": {"type": "json_schema"}})).validate().is_err());
        assert!(chat(json!({"messages": [1], "tool_choice": "always"})).validate().is_err());
        assert!(chat(json!({"messages": [1], "tool_choice": {"type": "function", "function": {"name": "f"}}}))
            .validate()
            .is_ok());
        assert!(chat(json!({"messages": [1], "n": 2})).validate().is_err());
        assert!(chat(json!({"messages": [1], "ignore_eos": true})).validate().is_err());
        assert!(chat(json!({"messages": [1], "ignore_eos": false})).validate().is_ok());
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
}
