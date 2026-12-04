//! The OpenAI-compatible surface: request parsing, validation, and the
//! streaming and non-streaming response shapes.
//!
//! Deliberately permissive about fields it does not know (OpenAI clients send
//! plenty) and strict about the ones it cannot honour: `n > 1`, `logprobs`,
//! `logit_bias` and `response_format` change the *output*, so they are refused
//! with a 400 rather than silently ignored.

use std::io;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Deserialize;
use serde_json::{json, Value};
use tenyak_engine::forward::ImageInput;
use tenyak_tokenizer::{ChatOptions, Message, ReasoningEffort, Tokenizer};

use crate::generate::{GenEvent, GenerateRequest};
use crate::http::{Conn, Handler, Request, Response};
use crate::images::{
    decode_data_url, expand_image_placeholders, placeholders_for, ImageError, ImageProcessor,
};
use crate::sampler::SamplingParams;
use crate::stop::StopSpec;
use crate::worker::WorkerHandle;

/// How often a streaming response checks whether the client is still there.
const POLL: Duration = Duration::from_millis(50);

/// Everything the HTTP layer needs that is not the engine.
pub struct Api {
    pub worker: WorkerHandle,
    pub tok: Arc<Tokenizer>,
    pub model_id: String,
    pub processor: Arc<dyn ImageProcessor>,
    /// The checkpoint's `image_token_id`, when it has one.
    pub image_token_id: Option<u32>,
    /// `vision_config.spatial_merge_size`, for the placeholder expansion.
    pub spatial_merge: usize,
    /// The engine's `max_len`: a prompt plus its completion must fit.
    pub max_len: usize,
    /// The engine's vocabulary size, for validating token-id prompts.
    pub vocab: usize,
    /// The engine's own end-of-sequence token.
    pub engine_eos: u32,
    /// Sampling defaults from the checkpoint's `generation_config.json`.
    ///
    /// The model ships `temperature 1.0, top_k 20, top_p 0.95`.  The OpenAI
    /// defaults are `temperature 1, top_p 1, top_k 0`, which is pure ancestral
    /// sampling over a 248k vocabulary and measurably worse.  A request that
    /// omits a parameter should get the checkpoint's own choice, not OpenAI's
    /// placeholder, so these are the defaults.
    pub defaults: ModelDefaults,
    pub default_max_tokens: usize,
    pub max_max_tokens: usize,
    counter: AtomicU64,
    created: u64,
}

/// The sampling defaults a checkpoint declares in `generation_config.json`.
#[derive(Debug, Clone, Copy)]
pub struct ModelDefaults {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
}

impl Default for ModelDefaults {
    fn default() -> Self {
        // OpenAI's defaults, used only when the checkpoint declares none.
        ModelDefaults { temperature: 1.0, top_p: 1.0, top_k: 0 }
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
        ModelDefaults {
            temperature: v.get("temperature").and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(d.temperature),
            top_p: v.get("top_p").and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(d.top_p),
            top_k: v.get("top_k").and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(d.top_k),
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
            image_token_id: None,
            spatial_merge: 2,
            max_len: 4096,
            vocab: 0,
            engine_eos: 0,
            defaults: ModelDefaults::default(),
            default_max_tokens: 512,
            max_max_tokens: 4096,
            counter: AtomicU64::new(0),
            created: now(),
        }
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
            "steps": s.steps.load(Ordering::Relaxed),
            "rows": s.rows.load(Ordering::Relaxed),
            "failed_requests": s.failed.load(Ordering::Relaxed),
        });
        conn.send(&Response::json(200, &body))
    }

    fn models(&self, conn: &mut Conn) -> io::Result<()> {
        let body = json!({
            "object": "list",
            "data": [{
                "id": self.model_id,
                "object": "model",
                "created": self.created,
                "owned_by": "tenyak",
            }],
        });
        conn.send(&Response::json(200, &body))
    }

    fn chat(&self, req: &Request, conn: &mut Conn) -> io::Result<()> {
        let body = match req.json() {
            Ok(v) => v,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        let parsed: ChatRequest = match serde_json::from_value(body) {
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
        let sampling = match parsed.sampling(&self.defaults) {
            Ok(s) => s,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        let stops = match parsed.stops() {
            Ok(s) => s,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };

        // ---- messages, images, prompt ---------------------------------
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
        let mut images: Vec<ImageInput> = Vec::new();
        let mut counts: Vec<usize> = Vec::new();
        for m in &parsed.messages {
            let Some(Value::Array(parts)) = m.get("content") else {
                continue;
            };
            for part in parts {
                let Some(obj) = part.as_object() else {
                    continue;
                };
                let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
                if kind != "image_url" && kind != "image" {
                    continue;
                }
                let url = obj
                    .get("image_url")
                    .and_then(|v| v.get("url"))
                    .or_else(|| obj.get("image").and_then(|v| v.get("url")))
                    .or_else(|| obj.get("url"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                let image = match decode_data_url(url) {
                    Ok(v) => v,
                    Err(e) => {
                        return conn.send(&error(400, "invalid_request_error", &e));
                    }
                };
                match self.processor.process(&image) {
                    Ok(input) => {
                        counts.push(placeholders_for(input.grid, self.spatial_merge));
                        images.push(input);
                    }
                    Err(ImageError::NotConfigured) => {
                        return conn.send(&error(501, "not_implemented", &ImageError::NotConfigured.to_string()));
                    }
                    Err(e) => {
                        return conn.send(&error(400, "invalid_request_error", &e.to_string()));
                    }
                }
            }
        }

        let mut opts = ChatOptions::new();
        opts.tools = parsed.tools.clone();
        opts.add_generation_prompt = true;
        opts.enable_thinking = parsed.enable_thinking;
        if let Some(effort) = &parsed.reasoning_effort {
            match effort.parse::<ReasoningEffort>() {
                Ok(v) => opts.reasoning_effort = Some(v),
                Err(e) => {
                    return conn.send(&error(400, "invalid_request_error", &e.to_string()));
                }
            }
        }
        let mut tokens = match self.tok.apply_chat_template(&messages, &opts) {
            Ok(v) => v,
            Err(e) => {
                return conn.send(&error(
                    400,
                    "invalid_request_error",
                    &format!("the chat template rejected this conversation: {e}"),
                ))
            }
        };
        if !images.is_empty() {
            let Some(image_token) = self.image_token_id else {
                return conn.send(&error(
                    501,
                    "not_implemented",
                    "this checkpoint has no image_token_id, so images cannot be served",
                ));
            };
            tokens = match expand_image_placeholders(&tokens, image_token, &counts) {
                Ok(v) => v,
                Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
            };
        }

        let max_new = match self.max_new_tokens(parsed.max_completion_tokens.or(parsed.max_tokens)) {
            Ok(v) => v,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        let mut parsed = parsed;
        parsed.prompt_tokens = tokens.len();
        if tokens.len() + max_new > self.max_len {
            return conn.send(&error(
                400,
                "invalid_request_error",
                &format!(
                    "the prompt is {} tokens and {} more were asked for, which does not fit \
                     in this server's context of {}",
                    tokens.len(),
                    max_new,
                    self.max_len
                ),
            ));
        }

        let stop_tokens = self.stop_tokens(&parsed.stop_token_ids());
        let (tx, rx) = channel();
        let gen = GenerateRequest {
            prompt_tokens: tokens.len(),
            tokens,
            images,
            image_token_id: self.image_token_id.map(|t| t as u64),
            max_new_tokens: max_new,
            sampling,
            seed: parsed.seed.map(|s| s as u64),
            stops,
            stop_tokens,
            think_open: self.tok.special_token_id("<think>"),
            think_close: self.tok.special_token_id("</think>"),
            events: tx,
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

    fn completions(&self, req: &Request, conn: &mut Conn) -> io::Result<()> {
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
        let sampling = match parsed.sampling(&self.defaults) {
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
        let max_new = match self.max_new_tokens(parsed.max_tokens) {
            Ok(v) => v,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        let mut parsed = parsed;
        parsed.prompt_tokens = tokens.len();
        if tokens.len() + max_new > self.max_len {
            return conn.send(&error(
                400,
                "invalid_request_error",
                &format!(
                    "the prompt is {} tokens and {} more were asked for, which does not fit \
                     in this server's context of {}",
                    tokens.len(),
                    max_new,
                    self.max_len
                ),
            ));
        }
        let stop_tokens = self.stop_tokens(&parsed.stop_token_ids());
        let (tx, rx) = channel();
        let gen = GenerateRequest {
            prompt_tokens: tokens.len(),
            tokens,
            images: Vec::new(),
            image_token_id: None,
            max_new_tokens: max_new,
            sampling,
            seed: parsed.seed.map(|s| s as u64),
            stops,
            stop_tokens,
            think_open: None,
            think_close: None,
            events: tx,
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
        } = events
        else {
            return conn.send(&error(500, "server_error", "the engine ended without a result"));
        };
        // Let the tokenizer's own protocol parser split tool calls; it wants the
        // reasoning block to be closed, and the template opened it, so put the
        // opening control token back in front.
        let mut ids = token_ids;
        if req.thinking_opened() && self.tok.special_token_id("<think>").is_some() {
            ids.insert(0, self.tok.special_token_id("<think>").expect("think_o"));
        }
        let (content, reasoning, tool_calls) = match self.tok.parse_assistant_response_ids(&ids) {
            Ok(p) => (
                p.content.unwrap_or_default(),
                p.reasoning_content.unwrap_or(reasoning),
                p.tool_calls,
            ),
            Err(_) => (content, reasoning, Vec::new()),
        };
        let mut message = json!({
            "role": "assistant",
            "content": if tool_calls.is_empty() { json!(content) } else { Value::Null },
        });
        if !reasoning.is_empty() {
            message["reasoning_content"] = json!(reasoning);
        }
        if !tool_calls.is_empty() {
            message["tool_calls"] = json!(tool_calls
                .iter()
                .enumerate()
                .map(|(i, tc)| json!({
                    "index": i,
                    "id": format!("call_{}_{}", self.created, i),
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": serde_json::to_string(&tc.arguments).unwrap_or_default(),
                    },
                }))
                .collect::<Vec<_>>());
        }
        let finish_reason = if !tool_calls.is_empty() {
            "tool_calls"
        } else {
            finish.as_openai()
        };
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
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        });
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

        let include_usage = req
            .stream_options
            .as_ref()
            .and_then(|o| o.include_usage)
            .unwrap_or(false);
        let prompt_tokens = req.prompt_tokens;
        let mut completion_tokens = 0usize;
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
                    ..
                } => {
                    completion_tokens = n;
                    chunk(conn, json!({}), Some(finish.as_openai()))?;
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
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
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
            ..
        } = events
        else {
            return conn.send(&error(500, "server_error", "the engine ended without a result"));
        };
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
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        });
        conn.send(&Response::json(200, &body))
    }

    fn stream_completion(
        &self,
        conn: &mut Conn,
        id: u64,
        rx: Receiver<GenEvent>,
        _req: &CompletionRequest,
    ) -> io::Result<()> {
        let id_str = self.next_id("cmpl");
        conn.start_chunked(
            200,
            vec![
                ("Content-Type".into(), "text/event-stream".into()),
                ("Cache-Control".into(), "no-cache".into()),
            ],
        )?;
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
                GenEvent::Done { finish, .. } => {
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
                    });
                    conn.write_chunk(format!("data: {body}\n\n").as_bytes())?;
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

    /// The completion budget for a request.
    ///
    /// A request that asks for more than this server was configured to give is
    /// refused rather than silently clamped: a client that asked for 4096 and
    /// got 64 without being told has a bug it cannot see.
    fn max_new_tokens(&self, asked: Option<usize>) -> Result<usize, String> {
        let n = asked.unwrap_or(self.default_max_tokens);
        if n == 0 {
            return Err("max_tokens must be at least 1".into());
        }
        if n > self.max_max_tokens {
            return Err(format!(
                "max_tokens {n} is above this server's limit of {}",
                self.max_max_tokens
            ));
        }
        Ok(n)
    }

    fn prompt_tokens(&self, prompt: &Value) -> Result<Vec<u32>, String> {
        match prompt {
            Value::String(s) => Ok(self.tok.encode_ordinary(s)),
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
                         arrays of strings need n > 1, which this server does not implement"
                            .into(),
                    )
                }
            }
            Value::Null => Err("prompt is required".into()),
            other => Err(format!("unsupported prompt: {other}")),
        }
    }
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
        match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/health") | ("GET", "/healthz") | ("GET", "/") => self.health(conn),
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

#[derive(Debug, Default, Deserialize)]
pub struct ChatRequest {
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub messages: Vec<Value>,
    /// Filled in by the server, not by the client.
    #[serde(skip)]
    pub prompt_tokens: usize,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    /// vLLM's extension; `0` or absent means "off".
    #[serde(default)]
    pub top_k: Option<usize>,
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
    pub seed: Option<i64>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    /// vLLM's extension.
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
    #[serde(default)]
    pub tools: Option<Vec<Value>>,
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    #[serde(default)]
    pub enable_thinking: Option<bool>,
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
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<usize>,
    #[serde(default)]
    pub n: Option<u32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stop: Option<Value>,
    #[serde(default)]
    pub stop_token_ids: Option<Vec<u32>>,
    #[serde(default)]
    pub seed: Option<i64>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub repetition_penalty: Option<f32>,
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

fn refuse_unsupported(
    n: Option<u32>,
    logprobs: &Option<Value>,
    logit_bias: &Option<Value>,
    response_format: &Option<Value>,
    echo: Option<bool>,
) -> Result<(), String> {
    if let Some(n) = n {
        if n != 1 {
            return Err(format!(
                "n = {n} is not supported: this server generates one sequence per request"
            ));
        }
    }
    if logprobs.is_some() {
        return Err("logprobs is not implemented".into());
    }
    if logit_bias.is_some() {
        return Err("logit_bias is not implemented".into());
    }
    if response_format.is_some() {
        return Err("response_format is not implemented".into());
    }
    if echo == Some(true) {
        return Err("echo is not implemented".into());
    }
    Ok(())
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
    if texts.len() > 8 {
        return Err("at most 8 stop strings are supported".into());
    }
    Ok(StopSpec {
        token_seqs: token_ids.clone().map(|v| v.into_iter().map(|t| vec![t]).collect()).unwrap_or_default(),
        texts,
        include_stop,
    })
}

impl ChatRequest {
    fn validate(&self) -> Result<(), String> {
        if self.messages.is_empty() {
            return Err("`messages` must not be empty".into());
        }
        refuse_unsupported(
            self.n,
            &self.logprobs,
            &self.logit_bias,
            &self.response_format,
            None,
        )?;
        if self.top_logprobs.is_some() {
            return Err("top_logprobs is not implemented".into());
        }
        if self.model.as_deref().is_some_and(|m| m.is_empty()) {
            return Err("`model` must not be empty".into());
        }
        Ok(())
    }

    fn sampling(&self, d: &ModelDefaults) -> Result<SamplingParams, String> {
        let p = SamplingParams {
            temperature: self.temperature.unwrap_or(d.temperature),
            top_p: self.top_p.unwrap_or(d.top_p),
            top_k: self.top_k.unwrap_or(d.top_k),
            repetition_penalty: self.repetition_penalty.unwrap_or(1.0),
            presence_penalty: self.presence_penalty.unwrap_or(0.0),
            frequency_penalty: self.frequency_penalty.unwrap_or(0.0),
        };
        p.validate()?;
        Ok(p)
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

    /// Whether the template opened a reasoning block for this request.
    fn thinking_opened(&self) -> bool {
        match (self.enable_thinking, &self.reasoning_effort) {
            (Some(false), _) => false,
            (_, Some(e)) => e != "off",
            _ => true,
        }
    }
}

impl CompletionRequest {
    fn validate(&self) -> Result<(), String> {
        refuse_unsupported(
            self.n,
            &self.logprobs,
            &self.logit_bias,
            &None,
            self.echo,
        )?;
        if self.suffix.is_some() {
            return Err("suffix is not implemented".into());
        }
        Ok(())
    }

    fn sampling(&self, d: &ModelDefaults) -> Result<SamplingParams, String> {
        let p = SamplingParams {
            temperature: self.temperature.unwrap_or(d.temperature),
            top_p: self.top_p.unwrap_or(d.top_p),
            top_k: self.top_k.unwrap_or(d.top_k),
            repetition_penalty: self.repetition_penalty.unwrap_or(1.0),
            presence_penalty: self.presence_penalty.unwrap_or(0.0),
            frequency_penalty: self.frequency_penalty.unwrap_or(0.0),
        };
        p.validate()?;
        Ok(p)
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
