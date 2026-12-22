//! OpenAI's Chat Completions API: `POST /v1/chat/completions` (streaming and
//! non-streaming, chat prompt rendering, parsing, tool calls, structured
//! outputs), plus the shared chat execution path (`Api::submit_chat`,
//! `Api::finish_chat`, `Api::drive_chat`) used by `/v1/messages` and
//! `/v1/responses`.

use std::io;
use std::sync::atomic::Ordering;
use std::sync::mpsc::{channel, Receiver};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{json, Map, Value};
use tenyak_engine::runner::ImageInput;
use tenyak_engine::videoproc::ProcessedVideo;
use tenyak_tokenizer::{ChatEncoder, ChatOptions, ImagePlaceholders, Message, ReasoningEffort};

use crate::generate::{Finish, GenEvent, GenerateRequest, Timings};
use crate::grammar::{build_lark, is_string_schema, Grammars, Spec, ToolChoice, ToolDef, ToolTokens};
use crate::http::{Conn, Request, Response};
use crate::images::{ImageError, ImageRequest};
use crate::logprobs::TokenLogprob;
use crate::stop::StopSpec;
use crate::video::{placeholder_ids, VideoOptions};

use super::sse;
use super::{
    choice_count, error, logprob_count, parse_effort, parse_logit_bias, parse_stops, usage, Api,
    ChatDefaults, LogprobAsk, SamplingFields, StreamOptions,
};

impl Api {
    /// The grammar compiler, for this tokenizer and the engine's
    /// vocabulary.  A constrained response ends with the format's
    /// end-of-turn token (the engine's EOS when the tokenizer has no such token).
    fn grammars(&self) -> &Grammars {
        self.grammars.get_or_init(|| {
            let eot = self.tok.chat_format().end_of_turn_token();
            let eos = self.tok.special_token_id(eot).unwrap_or(self.engine_eos);
            Grammars::new(self.tok.clone(), self.vocab.max(self.tok.vocab_size()), eos)
        })
    }

    /// The image placeholder token id for this checkpoint/format.
    fn effective_image_token_id(&self) -> Option<u32> {
        self.image_token_id.or_else(|| {
            self.tok
                .chat_format()
                .image_token_name()
                .and_then(|name| self.tok.special_token_id(name))
        })
    }

    /// The grammar a chat request asks for (`response_format`, `tool_choice`,
    /// strict tools), compiled, or `None` when it asks for none.  Also
    /// records in `req.constrained_tools` the tools whose calls it
    /// constrains, for reading their arguments back.  `thinking`: the request
    /// has thinking on ([`Thinking::opened`]); see [`build_lark`].
    fn chat_grammar(&self, req: &mut ChatRequest, thinking: bool) -> Result<Option<llguidance::Matcher>, String> {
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
        let fmt = self.tok.chat_format();
        let toks = ToolTokens::for_tokenizer(&self.tok);
        let Some(lark) = build_lark(fmt, &spec, toks, thinking)? else {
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

    pub(super) fn chat(&self, req: &Request, conn: &mut Conn) -> io::Result<()> {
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
            self.stream_chat(conn, id, rx, &parsed, sse::KEEPALIVE).inspect_err(|_| self.worker.cancel(id))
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
        let grammar = self.chat_grammar(parsed, thinking.opened()).map_err(bad)?;

        // ---- messages, media, prompt ----------------------------------
        let thinking_opened =
            thinking.opened() && self.tok.chat_format().opens_thinking_in_prompt();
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
            image_token_id: if media.is_empty() {
                None
            } else {
                self.effective_image_token_id().map(|t| t as u64)
            },
            images: media,
            max_new_tokens: max_new,
            n: parsed.choices,
            min_tokens,
            sampling,
            seed: parsed.sampling.seed.map(|s| s as u64),
            stops,
            stop_tokens,
            chat_stream: true,
            starts_in_reasoning: thinking_opened,
            parse_tools: parsed.tools.is_some(),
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
    pub(super) fn chat_prompt(&self, parsed: &ChatRequest, thinking: &Thinking, add_generation_prompt: bool) -> Result<ChatPrompt, Response> {
        let mut messages = Vec::with_capacity(parsed.messages.len());
        for m in &parsed.messages {
            let m = Message::from_value(m).map_err(|e| error(400, "invalid_request_error", &format!("bad message: {e}")))?;
            messages.push(m);
        }
        let order = self
            .tok
            .chat_format()
            .message_order(&messages)
            .map_err(|e| error(400, "invalid_request_error", &format!("bad message: {e}")))?;
        let (images, videos) = self.load_media(parsed, &order)?;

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
        let image_tok = self.effective_image_token_id();
        let first_media = tokens
            .iter()
            .position(|&t| Some(t) == image_tok || Some(t) == self.video_token_id)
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
    /// order the chat template writes their messages (each kind separately: it
    /// emits one placeholder per part, in that order).
    fn load_media(&self, parsed: &ChatRequest, order: &[usize]) -> Result<(Vec<ImageInput>, Vec<ProcessedVideo>), Response> {
        let mut images = Vec::new();
        let mut videos = Vec::new();
        let req_opts = parsed.video_options().map_err(|e| error(400, "invalid_request_error", &e))?;
        for m in order.iter().map(|&i| &parsed.messages[i]) {
            let Some(Value::Array(parts)) = m.get("content") else {
                continue;
            };
            for part in parts {
                let Some(obj) = part.as_object() else {
                    continue;
                };
                let kind = obj.get("type").and_then(Value::as_str).unwrap_or("");
                match kind {
                    "image_url" | "image" | "input_image" => {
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

    /// Expand each image/video placeholder run in the template into the real
    /// placeholder count, and list the vision inputs in prompt order (a video
    /// contributes one input per frame pair).
    fn expand_media(
        &self,
        tokens: &[u32],
        images: Vec<ImageInput>,
        videos: Vec<ProcessedVideo>,
    ) -> Result<(Vec<u32>, Vec<ImageInput>), Response> {
        let not_impl = |what: &str| error(501, "not_implemented", &format!("this checkpoint has no {what}, so it cannot be served"));
        let image_token = self.effective_image_token_id();
        let video_token = self.video_token_id;
        if !images.is_empty() && image_token.is_none() {
            return Err(not_impl("image_token_id"));
        }
        if !videos.is_empty() && video_token.is_none() {
            return Err(not_impl("video_token_id"));
        }
        let caps = self.tok.chat_format().caps();
        let layout = caps.image_placeholders;
        let image_break = caps.image_break_token_name.and_then(|n| self.tok.special_token_id(n));
        let image_end = caps.vision_end_token.and_then(|n| self.tok.special_token_id(n));
        let mut out = Vec::with_capacity(tokens.len());
        let mut media = Vec::new();
        let mut images = images.into_iter();
        let mut videos = videos.into_iter();
        let (mut n_img, mut n_vid) = (0usize, 0usize);
        let mut i = 0;
        while i < tokens.len() {
            let t = tokens[i];
            if Some(t) == image_token {
                let img = images.next().ok_or_else(|| {
                    error(400, "invalid_request_error", "the prompt has more image placeholders than images")
                })?;
                n_img += 1;
                let expansion = layout
                    .expand(img.grid, self.spatial_merge, t, image_break, image_end)
                    .map_err(|e| error(400, "invalid_request_error", &e))?;
                out.extend(expansion);
                media.push(img);
                if layout == ImagePlaceholders::MistralRows {
                    // One placeholder token per image: adjacent images stay
                    // separate even without text between them.
                    i += 1;
                } else {
                    // one run (the template emits one pad) is one image
                    while i < tokens.len() && tokens[i] == t {
                        i += 1;
                    }
                }
                continue;
            }
            if Some(t) == video_token {
                i += 1;
                let v = videos.next().ok_or_else(|| {
                    error(400, "invalid_request_error", "the prompt has more video placeholders than videos")
                })?;
                n_vid += 1;
                let vend = self
                    .tok
                    .chat_format()
                    .vision_end_token()
                    .and_then(|name| self.tok.special_token_id(name))
                    .ok_or_else(|| not_impl("vision_end token"))?;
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

    /// Chat's `logprobs.content` entries, with `k` alternatives each.
    fn chat_logprobs(&self, lps: &[TokenLogprob], k: usize) -> Vec<Value> {
        let entry = |id: u32, x: f32| {
            let b = self.token_bytes(id);
            json!({"token": crate::logprobs::token_text(&b), "logprob": crate::logprobs::json_logprob(x), "bytes": b})
        };
        lps.iter()
            .map(|lp| {
                let mut e = entry(lp.token, lp.logprob);
                e["top_logprobs"] = Value::Array(lp.top.iter().take(k).map(|&(t, x)| entry(t, x)).collect());
                e
            })
            .collect()
    }

    /// Split a finished chat response into content, reasoning and tool calls
    /// with the tokenizer's own protocol parser.  For Qwen4, when the template
    /// opened the reasoning block, its opening control token is put back in
    /// front; for Inkling2, the tokens are parsed directly.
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
        let fmt = self.tok.chat_format();
        if req.thinking_opened && fmt.opens_thinking_in_prompt() {
            let (open, _) = fmt.reasoning_delimiters();
            if let Some(t) = self.tok.special_token_id(open) {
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
                        Call { id: tc.id.clone(), name: tc.name.clone(), arguments }
                    })
                    .collect();
                let mut content = p.content.unwrap_or_default();
                let reasoning = p.reasoning_content.unwrap_or(reasoning);
                // The parse reads whole tokens, so the token that carried the
                // fired stop is still in `content`.  The decoder only matches a
                // stop at the end of the visible segment, so remove that suffix
                // (never touch reasoning).
                if let Some(s) = stop.filter(|s| !s.is_empty()) {
                    if req.include_stop_str_in_output != Some(true) {
                        if let Some(stripped) = content.strip_suffix(s) {
                            content = stripped.to_string();
                        }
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
                let id = match &c.id {
                    Some(id) => id.clone(),
                    None => format!("call_{}_{}", self.counter.fetch_add(1, Ordering::Relaxed), i),
                };
                json!({
                    "index": i,
                    "id": id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments_json()},
                })
            })
            .collect()
    }

    /// How many of `ids` (a response's tokens) are inside reasoning blocks:
    /// from the start (when the template opened the block) or from `open`
    /// through `close` (`<think>...</think>` for Qwen4,
    /// `<|content_thinking|>...<|end_message|>` for Inkling2).
    pub(crate) fn reasoning_tokens(&self, ids: &[u32], opened: bool) -> usize {
        let fmt = self.tok.chat_format();
        let (open_name, close_name) = fmt.reasoning_delimiters();
        let (open, close) = (
            self.tok.special_token_id(open_name),
            self.tok.special_token_id(close_name),
        );
        if close.is_none() {
            return 0;
        }
        let tool_open = if fmt.caps().tool_ends_reasoning {
            self.tok.special_token_id(fmt.tool_delimiters().0)
        } else {
            None
        };
        let (mut n, mut inside) = (0usize, opened && fmt.opens_thinking_in_prompt());
        for &t in ids {
            if inside {
                if Some(t) == tool_open {
                    inside = false;
                    continue;
                }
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
            let ev = match self.next_event_idle(conn, id, &rx, idle, last) {
                sse::Next::Event(ev) => *ev,
                sse::Next::Idle => {
                    emit(conn, Piece::Idle)?;
                    last = Instant::now();
                    continue;
                }
                sse::Next::Gone => return Ok(()),
                sse::Next::Closed => {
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
        idle: Duration,
    ) -> io::Result<()> {
        let id_str = self.next_id("chatcmpl");
        let n = req.choices.max(1);
        self.start_sse(conn)?;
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
            sse::send_data(conn, &body)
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
        let mut last = Instant::now();
        loop {
            let Some(ev) = self.stream_next_event(conn, id, &rx, idle, &mut last)? else {
                return Ok(());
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
                        sse::send_data(conn, &body)?;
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
                            sse::send_data(conn, &self.timeout_error(completion_tokens))?;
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
                        sse::send_data(conn, &body)?;
                        self.log_done(id, &finishes.join(","), prompt_tokens, &merged);
                        break;
                    }
                    sse::send_data(conn, &body)?;
                }
                GenEvent::Failed { message } => {
                    sse::send_data(conn, &sse::stream_error_body(&message))?;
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
            sse::send_data(conn, &body)?;
        }
        sse::send_done(conn)?;
        conn.finish_chunked()
    }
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

/// A tool call parsed out of a chat response.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Call {
    /// The model's own call id when it supplied one (Mistral `[CALL_ID]`).
    pub id: Option<String>,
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
pub(super) struct ChatPrompt {
    pub(super) tokens: Vec<u32>,
    cache_points: Vec<usize>,
    media: Vec<ImageInput>,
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

/// The thinking switches a chat request resolved to.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Thinking {
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<ReasoningEffort>,
    pub preserve_thinking: Option<bool>,
}

impl Thinking {
    /// Whether thinking is on (effort not off).  On Qwen4 the generation
    /// prompt then leaves a `<think>` block open, i.e. the response starts in
    /// its reasoning.
    pub fn opened(&self) -> bool {
        ChatEncoder::normalize_thinking_controls(self.enable_thinking, self.reasoning_effort)
            .map(|e| e != ReasoningEffort::Off)
            .unwrap_or(true)
    }
}

impl ChatRequest {
    pub(super) fn validate(&self) -> Result<(), String> {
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

#[cfg(test)]
mod tests {
    use super::super::MAX_N;
    use super::*;

    fn chat(v: Value) -> ChatRequest {
        serde_json::from_value(v).unwrap()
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
        // medium and minimal map to their own ReasoningEffort variants (mapped in qwen4::encode)
        let t = chat(json!({"messages": [], "reasoning_effort": "medium"})).thinking(&none).unwrap();
        assert_eq!(t.reasoning_effort, Some(ReasoningEffort::Medium));
        let t = chat(json!({"messages": [], "reasoning": {"effort": "minimal"}})).thinking(&none).unwrap();
        assert_eq!(t.reasoning_effort, Some(ReasoningEffort::Minimal));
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

    fn test_api(tok: std::sync::Arc<tenyak_tokenizer::Tokenizer>) -> Api {
        use std::sync::Arc;
        use crate::images::NoImageProcessor;
        use crate::worker::WorkerHandle;
        Api::new(WorkerHandle::dummy(), tok, "test-model".into(), Arc::new(NoImageProcessor))
    }

    #[test]
    fn inkling2_parse_chat_reasoning_tokens_stops_and_expand_media() {
        let tok = crate::test_tok::inkling2();
        let api = test_api(tok.clone());

        // stop_tokens uses <|content_model_end_sampling|> and <|endoftext|> (not <|im_end|>).
        let stops = api.stop_tokens(&[]);
        assert!(stops.contains(&tok.special_token_id("<|content_model_end_sampling|>").unwrap()));
        assert!(stops.contains(&tok.special_token_id("<|endoftext|>").unwrap()));

        // parse_chat and reasoning_tokens on multiple thinking blocks + tool call.
        let ids = tok.encode(
            "<|message_model|><|content_thinking|>alpha<|end_message|>\
             <|message_model|><|content_thinking|>beta<|end_message|>\
             <|message_model|><|content_text|>ok<|end_message|>\
             <|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>\
             <|content_model_end_sampling|>",
        );
        let req = ChatRequest { thinking_opened: false, ..Default::default() };
        let (content, reasoning, calls) = api.parse_chat(ids.clone(), String::new(), String::new(), None, &req);
        assert_eq!(reasoning, "alphabeta");
        assert_eq!(content, "ok");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "Paris");

        let expected_rt = tok.encode("<|content_thinking|>alpha<|end_message|>").len()
            + tok.encode("<|content_thinking|>beta<|end_message|>").len();
        assert_eq!(api.reasoning_tokens(&ids, false), expected_rt);
        assert_eq!(api.reasoning_tokens(&ids, true), expected_rt);

        // expand_media expands <|unused_200054|> to rows * cols copies without <|vision_end|>.
        let img_tok = tok.special_token_id("<|unused_200054|>").unwrap();
        let prompt = tok.encode("<|message_user|><|content_image|><|unused_200054|><|end_message|>");
        let img = ImageInput { pixel_values: vec![0.0; 12], grid: [1, 3, 4] };
        let (expanded, media) = api.expand_media(&prompt, vec![img], Vec::new()).unwrap();
        assert_eq!(media.len(), 1);
        assert_eq!(expanded.iter().filter(|&&t| t == img_tok).count(), 12);
    }

    /// `submit_chat` compiles an Inkling request's grammar for the request's thinking
    /// switches (#97): with thinking off it admits no thinking message, because the
    /// effort-0 prompt alone does not stop the model reasoning.  A missing tokenizer
    /// fails the test (#87): a `--lib` test that cannot find its fixture must not
    /// return early.
    #[test]
    fn inkling2_grammar_follows_the_requests_thinking_switches() {
        use std::sync::Arc;
        use crate::images::NoImageProcessor;
        use crate::worker::WorkerHandle;

        let tok = crate::test_tok::inkling2();
        let (worker, seen) = WorkerHandle::capturing();
        let api = Api::new(worker, tok.clone(), "test-model".into(), Arc::new(NoImageProcessor));
        let thought = tok.encode("<|message_model|><|content_thinking|>hmm<|end_message|>");
        let answer = tok.encode("<|message_model|><|content_text|>{\"a\": 1}<|end_message|>");
        // the grammar `submit_chat` hands the engine for a schema request with these switches
        let grammar = |switches: Value| {
            let mut body = json!({
                "messages": [{"role": "user", "content": "hi"}],
                "max_tokens": 64,
                "response_format": {"type": "json_schema", "json_schema": {"name": "a", "schema": {
                    "type": "object", "properties": {"a": {"type": "integer"}},
                    "required": ["a"], "additionalProperties": false}}}
            });
            body.as_object_mut().unwrap().extend(switches.as_object().unwrap().clone());
            let mut req = chat(body);
            api.submit_chat(&mut req, Instant::now()).unwrap_or_else(|_| panic!("submit_chat refused {switches}"));
            seen.recv().unwrap().grammar.expect("a grammar")
        };
        let consumes = |mut m: llguidance::Matcher, ids: &[u32]| m.try_consume_tokens(ids).unwrap() == ids.len();
        for (switches, thinking) in [
            (json!({}), true),
            (json!({"enable_thinking": true}), true),
            (json!({"reasoning_effort": "low"}), true),
            (json!({"reasoning_effort": "minimal"}), true),
            (json!({"reasoning": {"effort": "high"}}), true),
            (json!({"enable_thinking": false}), false),
            (json!({"reasoning_effort": "none"}), false),
            (json!({"chat_template_kwargs": {"reasoning_effort": "off"}}), false),
        ] {
            assert!(consumes(grammar(switches.clone()), &answer), "the JSON message alone: {switches}");
            assert_eq!(consumes(grammar(switches.clone()), &thought), thinking, "a thinking message first: {switches}");
        }
    }

    #[test]
    fn parse_chat_trims_only_content_suffix_and_never_reasoning() {
        let tok = crate::test_tok::inkling2();
        let api = test_api(tok.clone());
        let ids = tok.encode(
            "<|message_model|><|content_text|>AB<|end_message|>\
             <|message_model|><|content_thinking|>hmm<|end_message|>\
             <|message_model|><|content_text|> answer AB<|end_message|>\
             <|content_model_end_sampling|>",
        );
        let req = ChatRequest { thinking_opened: false, ..Default::default() };
        let (content, reasoning, calls) =
            api.parse_chat(ids.clone(), "AB answer AB".into(), "hmm".into(), Some("AB"), &req);
        assert_eq!(content, "AB answer ", "the first earlier AB must not be truncated");
        assert_eq!(reasoning, "hmm");
        assert!(calls.is_empty());

        let req_keep = ChatRequest {
            include_stop_str_in_output: Some(true),
            thinking_opened: false,
            ..Default::default()
        };
        let (content, reasoning, _) =
            api.parse_chat(ids.clone(), "AB answer AB".into(), "hmm".into(), Some("AB"), &req_keep);
        assert_eq!(content, "AB answer AB");
        assert_eq!(reasoning, "hmm");

        // A stop that only occurred in reasoning must not touch either field.
        let (content, reasoning, _) =
            api.parse_chat(ids, "AB answer AB".into(), "hmm".into(), Some("hmm"), &req);
        assert_eq!(content, "AB answer AB");
        assert_eq!(reasoning, "hmm");
    }

    #[test]
    fn mistral_image_placeholders_expand_row_wise_and_keep_adjacent_images_apart() {
        let tok = crate::test_tok::mistral();
        let api = test_api(tok.clone());
        let img = tok.special_token_id("[IMG]").unwrap();
        let brk = tok.special_token_id("[IMG_BREAK]").unwrap();
        let end = tok.special_token_id("[IMG_END]").unwrap();
        let prompt = vec![3, img, img, 4];
        let images = vec![
            // [1, 4, 2] patch grid -> 2 token rows x 1 token col
            ImageInput { pixel_values: vec![0.0; 12], grid: [1, 4, 2] },
            // [1, 2, 4] patch grid -> 1 token row x 2 token cols
            ImageInput { pixel_values: vec![0.0; 12], grid: [1, 2, 4] },
        ];
        let (expanded, media) = api.expand_media(&prompt, images, Vec::new()).unwrap();
        assert_eq!(media.len(), 2);
        assert_eq!(
            expanded,
            vec![3, img, brk, img, end, img, img, end, 4],
            "row-wise [IMG]/[IMG_BREAK]/[IMG_END] layout"
        );
        // More placeholders than images is refused.
        assert!(api
            .expand_media(&[img, img, img], vec![ImageInput { pixel_values: vec![0.0; 12], grid: [1, 2, 2] }], Vec::new())
            .is_err());
    }

    #[test]
    fn mistral_parse_chat_reasoning_tokens_stops_and_tool_ids() {
        let tok = crate::test_tok::mistral();
        let api = test_api(tok.clone());

        let stops = api.stop_tokens(&[]);
        assert!(stops.contains(&tok.special_token_id("</s>").unwrap()));

        let ids = tok.encode(
            "[THINK]plan[/THINK]Hi [TOOL_CALLS]get_weather[CALL_ID]abc123XYZ[ARGS]{\"city\":\"Paris\"}\
             [TOOL_CALLS]add[ARGS]{\"a\":1}</s>",
        );
        let req = ChatRequest { thinking_opened: false, ..Default::default() };
        let (content, reasoning, calls) =
            api.parse_chat(ids.clone(), String::new(), String::new(), None, &req);
        assert_eq!(reasoning, "plan");
        assert_eq!(content, "Hi ");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].id.as_deref(), Some("abc123XYZ"));
        assert_eq!(calls[0].name, "get_weather");
        assert_eq!(calls[0].arguments["city"], "Paris");
        assert_eq!(calls[1].id, None);
        assert_eq!(calls[1].name, "add");
        assert_eq!(calls[1].arguments["a"], 1);

        let expected_rt = tok.encode("[THINK]plan[/THINK]").len();
        assert_eq!(api.reasoning_tokens(&ids, false), expected_rt);

        // [TOOL_CALLS] implicitly ends an unclosed reasoning block.
        let ids2 = tok.encode("[THINK]plan[TOOL_CALLS]add[ARGS]{\"a\":1}</s>");
        assert_eq!(api.reasoning_tokens(&ids2, false), tok.encode("[THINK]plan").len());
        let (content2, reasoning2, calls2) =
            api.parse_chat(ids2, String::new(), String::new(), None, &req);
        assert_eq!(reasoning2, "plan");
        assert_eq!(content2, "");
        assert_eq!(calls2.len(), 1);

        // A cut-off or malformed call is not dropped: the reply keeps its raw text.
        for tail in ["[ARGS]{\"city\":\"Par", "[ARGS][1]", ""] {
            let raw = format!("[TOOL_CALLS]get_weather{tail}");
            let ids = tok.encode(&format!("[TOOL_CALLS]add[ARGS]{{\"a\":1}}{raw}"));
            let (content, _, calls) = api.parse_chat(ids, raw.clone(), String::new(), None, &req);
            assert_eq!((content, calls.len()), (raw, 0));
        }
    }

    #[test]
    fn mistral_request_fields_map_onto_reasoning_effort() {
        let tok = crate::test_tok::mistral();
        let api = test_api(tok.clone());
        let rendered = |body: Value, defaults: ChatDefaults| -> String {
            let parsed: ChatRequest = serde_json::from_value(body).unwrap();
            let thinking = parsed.thinking(&defaults).unwrap();
            let prompt = api.chat_prompt(&parsed, &thinking, true).unwrap();
            tok.decode(&prompt.tokens)
        };
        let base = |extra: Value| {
            let mut v = json!({"messages": [{"role": "user", "content": "hi"}]});
            v.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            v
        };
        let none = ChatDefaults::default();
        assert!(rendered(base(json!({})), none).contains(r#"{"reasoning_effort": "high"}"#));
        for (asked, want) in [
            ("low", "low"),
            ("high", "high"),
            ("max", "max"),
            ("medium", "high"),
            ("minimal", "low"),
            ("off", "low"),
            ("none", "low"),
        ] {
            let text = rendered(base(json!({"reasoning_effort": asked})), none);
            assert!(
                text.contains(&format!(r#"{{"reasoning_effort": "{want}"}}"#)),
                "{asked}: {text}"
            );
        }
        assert!(rendered(base(json!({"enable_thinking": false})), none)
            .contains(r#"{"reasoning_effort": "low"}"#));
        assert!(rendered(
            base(json!({"reasoning": {"effort": "max"}})),
            none
        )
        .contains(r#"{"reasoning_effort": "max"}"#));
        assert!(rendered(
            base(json!({"chat_template_kwargs": {"reasoning_effort": "low"}})),
            none
        )
        .contains(r#"{"reasoning_effort": "low"}"#));
        let low = ChatDefaults { reasoning_effort: Some(ReasoningEffort::Low), preserve_thinking: None };
        assert!(rendered(base(json!({})), low).contains(r#"{"reasoning_effort": "low"}"#));
        let off = ChatDefaults { reasoning_effort: Some(ReasoningEffort::Off), preserve_thinking: None };
        assert!(rendered(base(json!({})), off).contains(r#"{"reasoning_effort": "low"}"#));
        assert!(rendered(base(json!({"reasoning_effort": "max"})), off)
            .contains(r#"{"reasoning_effort": "max"}"#));
        assert!(chat(json!({"messages": [], "enable_thinking": false, "reasoning_effort": "high"}))
            .thinking(&none)
            .is_err());
    }

    #[test]
    fn stream_chat_keeps_alive_while_a_tool_call_is_held_back() {
        use std::io::Read;
        use std::net::{TcpListener, TcpStream};
        use std::thread;

        let tok = crate::test_tok::qwen4();
        let api = test_api(tok.clone());
        let mut req = chat(json!({
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true
        }));
        req.choices = 1;
        req.prompt_tokens = 2;

        let (tx, rx) = channel();
        let (seen_tx, seen_rx) = channel();
        let listener = TcpListener::bind("127.0.0.1:0").expect("listener");
        let addr = listener.local_addr().expect("addr");
        let keepalive = b": keep-alive\n\n";
        let client = thread::spawn(move || {
            let mut stream = TcpStream::connect(addr).expect("connect");
            stream.set_read_timeout(Some(Duration::from_secs(5))).expect("read timeout");
            let mut raw = Vec::new();
            let mut buf = [0u8; 1024];
            let mut signalled = false;
            loop {
                let n = stream.read(&mut buf).expect("read");
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
                if !signalled && raw.windows(keepalive.len()).any(|w| w == keepalive) {
                    seen_tx.send(()).expect("signal keep-alive");
                    signalled = true;
                }
                if raw.ends_with(b"0\r\n\r\n") {
                    break;
                }
            }
            String::from_utf8_lossy(&raw).into_owned()
        });
        let (server, _) = listener.accept().expect("accept");
        let mut conn = Conn::new(server);

        let tool_text = "<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>".to_string();
        let content = tool_text.clone();
        let ids = tok.encode(&format!("{tool_text}<|im_end|>"));
        let feeder = thread::spawn(move || {
            tx.send(GenEvent::Token {
                index: 0,
                token: 0,
                content: "ok".into(),
                reasoning: String::new(),
                logprobs: Vec::new(),
            }).expect("token");
            // No Token events while the tool call is buffered.
            let saw_keepalive = seen_rx.recv_timeout(Duration::from_secs(2)).is_ok();
            tx.send(GenEvent::Done {
                index: 0,
                finish: Finish::Stop,
                content,
                reasoning: String::new(),
                completion_tokens: 2,
                token_ids: ids,
                tool_text,
                held_content: String::new(),
                held_reasoning: String::new(),
                stop: None,
                cached_tokens: 0,
                timings: Box::new(Timings::default()),
                logprobs: Vec::new(),
            }).expect("done");
            saw_keepalive
        });
        api.stream_chat(&mut conn, 1, rx, &req, Duration::from_millis(40)).expect("stream");
        drop(conn);
        let saw_keepalive = feeder.join().expect("feeder");
        let raw = client.join().expect("client");
        assert!(saw_keepalive, "no keep-alive during the buffered tool call: {raw}");
        assert!(raw.contains(": keep-alive\n\n"), "no keep-alive during the buffered tool call: {raw}");
        assert!(raw.contains("\"tool_calls\""), "no tool call delta: {raw}");
        assert!(raw.contains("\"name\":\"f\""), "wrong tool call: {raw}");
        assert!(raw.contains("\"finish_reason\":\"tool_calls\""), "not finished as tool_calls: {raw}");
        assert!(raw.contains("data: [DONE]"), "no [DONE]: {raw}");
    }

    #[test]
    fn qwen4_parse_chat_and_reasoning_tokens() {
        let tok = crate::test_tok::qwen4();
        let api = test_api(tok.clone());

        let stops = api.stop_tokens(&[]);
        assert!(stops.contains(&tok.special_token_id("<|im_end|>").unwrap()));
        assert!(stops.contains(&tok.special_token_id("<|endoftext|>").unwrap()));

        let ids = tok.encode("hmm</think>hello<|im_end|>");
        let req = ChatRequest { thinking_opened: true, ..Default::default() };
        let (content, reasoning, calls) = api.parse_chat(ids.clone(), String::new(), String::new(), None, &req);
        assert_eq!(reasoning, "hmm");
        assert_eq!(content, "hello");
        assert!(calls.is_empty());

        let expected_rt = tok.encode("hmm</think>").len();
        assert_eq!(api.reasoning_tokens(&ids, true), expected_rt);
    }
}
