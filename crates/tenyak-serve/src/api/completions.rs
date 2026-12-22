//! OpenAI's legacy Completions API: `POST /v1/completions` (streaming and
//! non-streaming, `echo`, `logprobs`, batched prompts).

use std::io;
use std::sync::mpsc::{channel, Receiver};
use std::time::{Duration, Instant};

use serde::Deserialize;
use serde_json::{json, Map, Value};

use crate::generate::{Finish, GenEvent, GenerateRequest, Timings};
use crate::http::{Conn, Request, Response};
use crate::logprobs::{json_logprob, token_text, Offsets, TokenLogprob};
use crate::stop::StopSpec;

use super::sse;
use super::{
    choice_count, error, is_noop, logprob_count, parse_logit_bias, parse_stops, usage, Api,
    LogprobAsk, SamplingFields, StreamOptions,
};

impl Api {
    pub(super) fn completions(&self, req: &Request, conn: &mut Conn) -> io::Result<()> {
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
        let add_special_tokens = parsed.add_special_tokens.unwrap_or(true);
        let prompt_pairs = match self.prompt_list(&parsed.prompt, add_special_tokens) {
            Ok(v) => v,
            Err(e) => return conn.send(&error(400, "invalid_request_error", &e)),
        };
        let (prompts, strip_bos): (Vec<Vec<u32>>, Vec<bool>) = prompt_pairs
            .into_iter()
            .map(|(t, text)| {
                let strip = text
                    && add_special_tokens
                    && self.tok.chat_format().caps().text_prompt_bos
                    && self.tok.bos_id().is_some_and(|bos| t.first() == Some(&bos));
                (t, strip)
            })
            .unzip();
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
                chat_stream: false,
                starts_in_reasoning: false,
                parse_tools: false,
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
            self.stream_completion(conn, id, rx, &parsed, &prompts[0], strip_bos[0], sse::KEEPALIVE)
                .inspect_err(|_| self.worker.cancel(id))
        } else {
            self.complete_completion(conn, submitted, &parsed, &prompts, &strip_bos)
        }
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

    /// The text and `logprobs` of an echoed prompt (completions).  `strip_bos`
    /// omits a BOS the server prepended to a text prompt (Mistral's `<s>`):
    /// echo repeats the client's prompt text, while the prompt's own token
    /// logprobs still cover the token the model was fed.
    fn echo_prompt(&self, prompt: &[u32], strip_bos: bool, plp: Option<&[Option<TokenLogprob>]>, req: &CompletionRequest, offsets: &mut Offsets) -> (String, Option<Value>) {
        let text = self.tok.decode(if strip_bos { &prompt[1..] } else { prompt });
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

    fn complete_completion(
        &self,
        conn: &mut Conn,
        submitted: Vec<(u64, Receiver<GenEvent>)>,
        req: &CompletionRequest,
        prompts: &[Vec<u32>],
        strip_bos: &[bool],
    ) -> io::Result<()> {
        let n = req.choices.max(1);
        let mut choices = Vec::with_capacity(submitted.len() * n);
        let (mut completion_total, mut cached_total) = (0usize, 0usize);
        let mut last_timings = None;
        let mut reasoning_total = 0usize;
        let ids: Vec<u64> = submitted.iter().map(|s| s.0).collect();
        for (p, ((id, rx), (prompt, &strip))) in submitted.into_iter().zip(prompts.iter().zip(strip_bos)).enumerate() {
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
                    self.echo_prompt(prompt, strip, plp.as_deref(), req, &mut offsets)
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
        strip_bos: bool,
        idle: Duration,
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
            sse::send_data(conn, &body)
        };
        let mut offsets: Vec<Offsets> = (0..n).map(|_| Offsets::default()).collect();
        // an echo with nothing to wait for goes out at once; one with
        // logprobs waits for the prompt's
        if req.lp.echo && req.lp.prompt_top().is_none() {
            for (index, off) in offsets.iter_mut().enumerate() {
                let (text, lp) = self.echo_prompt(prompt, strip_bos, None, req, off);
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
        let mut last = Instant::now();
        loop {
            let Some(ev) = self.stream_next_event(conn, id, &rx, idle, &mut last)? else {
                return Ok(());
            };
            match ev {
                GenEvent::Prompt { logprobs } => {
                    // the prompt is every choice's
                    for (index, off) in offsets.iter_mut().enumerate() {
                        let extra = req.lp.prompt.map(|k| ("prompt_logprobs", self.vllm_prompt_logprobs(&logprobs, k)));
                        let (text, lp) = if req.lp.echo {
                            self.echo_prompt(prompt, strip_bos, Some(&logprobs), req, off)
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
                            sse::send_data(conn, &self.timeout_error(completion_tokens))?;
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
                        sse::send_data(conn, &body)?;
                        self.log_done(id, &finishes.join(","), req.prompt_tokens, &merged);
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
                "object": "text_completion",
                "created": self.created,
                "model": self.model_id,
                "choices": [],
                "usage": usage(req.prompt_tokens, completion_tokens, cached, reasoning_tokens),
                "timings": Timings::merged(&all).to_json(),
            });
            sse::send_data(conn, &body)?;
        }
        sse::send_done(conn)?;
        conn.finish_chunked()
    }

    /// A completions `prompt`: one prompt, or a list of them (strings or
    /// token-id lists), each answered as its own choice.  The flag is true
    /// for a text prompt, so a BOS the server prepended is not echoed.
    fn prompt_list(&self, prompt: &Value, add_special_tokens: bool) -> Result<Vec<(Vec<u32>, bool)>, String> {
        match prompt {
            Value::Array(items) if items.len() > 1 && items.iter().all(|v| v.is_string() || v.is_array()) => {
                if items.len() > 256 {
                    return Err(format!("{} prompts in one request; at most 256", items.len()));
                }
                items.iter().map(|v| self.prompt_tokens(v, add_special_tokens)).collect()
            }
            Value::Array(items) if items.len() == 1 && items[0].is_array() => {
                Ok(vec![self.prompt_tokens(&items[0], add_special_tokens)?])
            }
            other => Ok(vec![self.prompt_tokens(other, add_special_tokens)?]),
        }
    }

    fn prompt_tokens(&self, prompt: &Value, add_special_tokens: bool) -> Result<(Vec<u32>, bool), String> {
        match prompt {
            Value::String(s) => Ok((self.tok.encode_prompt(s, add_special_tokens), true)),
            Value::Array(items) if items.len() == 1 && items[0].is_string() => {
                Ok((
                    self.tok.encode_prompt(
                        items[0].as_str().unwrap_or_default(),
                        add_special_tokens,
                    ),
                    true,
                ))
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
                    Ok((out, false))
                } else {
                    Err("a prompt is a string, an array of token ids, or a list of either".into())
                }
            }
            Value::Null => Err("prompt is required".into()),
            other => Err(format!("unsupported prompt: {other}")),
        }
    }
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
    pub add_special_tokens: Option<bool>,
    #[serde(default)]
    pub logit_bias: Option<Value>,
    #[serde(default)]
    pub echo: Option<bool>,
    #[serde(default)]
    pub suffix: Option<Value>,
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

#[cfg(test)]
mod tests {
    use std::io::Read;
    use std::net::{TcpListener, TcpStream};
    use std::sync::mpsc::channel;
    use std::sync::Arc;
    use std::thread;

    use super::*;
    use crate::images::NoImageProcessor;
    use crate::worker::WorkerHandle;

    #[test]
    fn stream_completion_sends_keepalive_during_silence_and_finishes() {
        let api = Api::new(
            WorkerHandle::dummy(),
            crate::test_tok::qwen4(),
            "test-model".into(),
            Arc::new(NoImageProcessor),
        );
        let mut req: CompletionRequest = serde_json::from_value(json!({
            "prompt": "hi",
            "stream": true
        })).unwrap();
        req.choices = 1;
        req.prompt_tokens = 1;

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

        let feeder = thread::spawn(move || {
            tx.send(GenEvent::Token {
                index: 0,
                token: 0,
                content: "hello".into(),
                reasoning: String::new(),
                logprobs: Vec::new(),
            }).expect("token");
            let saw_keepalive = seen_rx.recv_timeout(Duration::from_secs(2)).is_ok();
            tx.send(GenEvent::Done {
                index: 0,
                finish: Finish::Stop,
                content: String::new(),
                reasoning: String::new(),
                completion_tokens: 1,
                token_ids: vec![1],
                tool_text: String::new(),
                held_content: String::new(),
                held_reasoning: String::new(),
                stop: None,
                cached_tokens: 0,
                timings: Box::new(Timings::default()),
                logprobs: Vec::new(),
            }).expect("done");
            saw_keepalive
        });
        api.stream_completion(&mut conn, 1, rx, &req, &[1], false, Duration::from_millis(40)).expect("stream");
        drop(conn);
        let saw_keepalive = feeder.join().expect("feeder");
        let raw = client.join().expect("client");
        assert!(saw_keepalive, "no keep-alive during silence: {raw}");
        assert!(raw.contains(": keep-alive\n\n"), "no keep-alive during silence: {raw}");
        assert!(raw.contains("\"text\":\"hello\""), "no text delta: {raw}");
        assert!(raw.contains("\"finish_reason\":\"stop\""), "no finish chunk: {raw}");
        assert!(raw.contains("data: [DONE]"), "no [DONE]: {raw}");
    }
}
