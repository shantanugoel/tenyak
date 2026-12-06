//! OpenAI's Responses API: `POST /v1/responses`.
//!
//! Like `/v1/messages`, a request is translated into a chat completions
//! request ([`ChatRequest`]) and shares that path; only the shapes are new.
//!
//! * `input`: a string, or items: messages (`input_text`, `output_text`,
//!   `input_image` by URL or data URL), `function_call`,
//!   `function_call_output` and `reasoning` (to the assistant turn's
//!   reasoning); `instructions` (a system message, not carried over by
//!   `previous_response_id`, as OpenAI documents);
//! * function tools, and `namespace` groups of them (shown to the model as
//!   `namespace.name`; a call comes back with `name` and `namespace` split,
//!   and an input `function_call` with a `namespace` is joined back),
//!   `tool_choice` (`auto`, `none`, `required`, a named function; the last
//!   two enforced by the grammar), `parallel_tool_calls`;
//! * `reasoning.effort` (`none`, `minimal`, `low`, `medium`, `high`,
//!   `xhigh`); `reasoning.summary` set: the reasoning also comes as the
//!   item's summary (and streams as `response.reasoning_summary_*`), else
//!   only as its `reasoning_text` content (`response.reasoning_text.*`);
//! * `text.format` (`text`, `json_object`, `json_schema`), enforced;
//! * `max_output_tokens`, `temperature`, `top_p` (and the chat endpoint's
//!   extensions: `top_k`, `min_p`, `seed`, `min_tokens`, the penalties,
//!   `logit_bias`, `stop`);
//! * `previous_response_id`: the last `--responses-store` responses (64 by
//!   default; `store: false` keeps one out) are held in memory, as the
//!   conversation that led to them.  An unknown id is a 400.
//!
//! Left out: hosted tools (`web_search*`, `file_search`, `code_interpreter`,
//! `image_generation`, `computer_use*`, `mcp`, `local_shell`,
//! `tool_search`): this server runs none, so the model is not shown them.
//! Refused (400): `custom` and unknown tool types, `input_file` and file ids,
//! `item_reference`, `background`, `conversation`, `prompt` templates.
//! Ignored: `include`, `metadata` (echoed), `truncation`, `user`,
//! `service_tier`, `prompt_cache_key`, `top_logprobs`.

use std::collections::VecDeque;
use std::sync::Mutex;

use super::*;

/// How long a stream may stay silent before an SSE comment.
const KEEPALIVE: Duration = Duration::from_secs(10);

/// `--responses-store`'s default.
pub(crate) const DEFAULT_KEPT: usize = 64;

/// Finished responses, as the conversations that led to them (chat
/// messages, with the response's own turn), newest last.
#[derive(Default)]
pub(crate) struct Store(Mutex<VecDeque<(String, Vec<Value>)>>);

impl Store {
    fn get(&self, id: &str) -> Option<Vec<Value>> {
        let q = self.0.lock().unwrap_or_else(|e| e.into_inner());
        q.iter().rev().find(|(k, _)| k == id).map(|(_, v)| v.clone())
    }

    fn put(&self, id: String, conversation: Vec<Value>, keep: usize) {
        if keep == 0 {
            return;
        }
        let mut q = self.0.lock().unwrap_or_else(|e| e.into_inner());
        q.push_back((id, conversation));
        while q.len() > keep {
            q.pop_front();
        }
    }
}

/// What a response echoes and stores besides its output.
struct Ctx {
    /// The conversation so far as chat messages (an earlier response's,
    /// then this input), without `instructions`.
    conversation: Vec<Value>,
    /// `reasoning.summary` was asked for.
    summary: bool,
    store: bool,
    /// Request fields the response object repeats.
    echo: Map<String, Value>,
    /// The namespace tools' names.
    namespaces: Vec<String>,
}

fn bad(m: impl AsRef<str>) -> Response {
    error(400, "invalid_request_error", m.as_ref())
}

impl Api {
    pub(super) fn responses(&self, req: &Request, conn: &mut Conn) -> io::Result<()> {
        let arrived = Instant::now();
        let body = match req.json() {
            Ok(v) => v,
            Err(e) => return conn.send(&bad(e)),
        };
        let prev = match body.get("previous_response_id").filter(|v| !v.is_null()) {
            None => None,
            Some(Value::String(id)) => match self.responses.get(id) {
                Some(c) => Some(c),
                None => {
                    return conn.send(&bad(format!(
                        "previous_response_id {id:?} is not known: this server keeps the last {} responses in memory \
                         (--responses-store), and not across restarts; send the conversation as input items instead",
                        self.responses_kept
                    )))
                }
            },
            Some(other) => return conn.send(&bad(format!("previous_response_id must be a string, got {other}"))),
        };
        let (mut chat, ctx) = match to_chat(&body, prev) {
            Ok(v) => v,
            Err(e) => return conn.send(&bad(e)),
        };
        let (id, rx) = match self.submit_chat(&mut chat, arrived) {
            Ok(v) => v,
            Err(r) => return conn.send(&r),
        };
        if chat.stream.unwrap_or(false) {
            self.stream_response(conn, id, rx, &chat, ctx).inspect_err(|_| self.worker.cancel(id))
        } else {
            self.complete_response(conn, id, rx, &chat, ctx)
        }
    }

    /// The response object.
    fn response_object(&self, id: &str, created: u64, ctx: &Ctx, status: &str, output: Vec<Value>, end: Option<&Ending>, error: Value) -> Value {
        let mut v = json!({
            "id": id,
            "object": "response",
            "created_at": created,
            "status": status,
            "model": self.model_id,
            "output": output,
            "error": error,
            "incomplete_details": if status == "incomplete" { json!({"reason": "max_output_tokens"}) } else { Value::Null },
            "usage": end.map_or(Value::Null, usage),
        });
        if let Some(e) = end {
            v["timings"] = e.timings.to_json();
        }
        for (k, x) in &ctx.echo {
            v[k] = x.clone();
        }
        v
    }

    /// Keep a finished response for `previous_response_id`.
    fn keep(&self, id: &str, ctx: &Ctx, reasoning: &str, content: &str, calls: &[(String, Call)]) {
        if !ctx.store {
            return;
        }
        let mut turn = json!({"role": "assistant", "content": content});
        if !reasoning.is_empty() {
            turn["reasoning_content"] = json!(reasoning);
        }
        if !calls.is_empty() {
            turn["tool_calls"] = calls
                .iter()
                .map(|(cid, c)| json!({"id": cid, "type": "function", "function": {"name": c.name, "arguments": c.arguments_json()}}))
                .collect();
        }
        let mut conversation = ctx.conversation.clone();
        conversation.push(turn);
        self.responses.put(id.to_string(), conversation, self.responses_kept);
    }

    fn complete_response(&self, conn: &mut Conn, id: u64, rx: Receiver<GenEvent>, chat: &ChatRequest, ctx: Ctx) -> io::Result<()> {
        let created = now();
        let out = match self.finish_chat(conn, id, rx, chat) {
            Ok(o) => o,
            Err(r) => return conn.send(&r),
        };
        let mut output = Vec::new();
        if !out.reasoning.is_empty() {
            output.push(reasoning_item(&self.uid("rs"), &out.reasoning, ctx.summary, "completed"));
        }
        if !out.content.is_empty() || out.calls.is_empty() {
            output.push(message_item(&self.uid("msg"), &out.content, "completed"));
        }
        let calls: Vec<(String, Call)> = out.calls.into_iter().map(|c| (self.uid("call"), c)).collect();
        for (cid, c) in &calls {
            output.push(call_item(&self.uid("fc"), cid, c, "completed", &ctx.namespaces));
        }
        let rid = self.uid("resp");
        let status = if out.ending.finish == Finish::Length { "incomplete" } else { "completed" };
        self.keep(&rid, &ctx, &out.reasoning, &out.content, &calls);
        let body = self.response_object(&rid, created, &ctx, status, output, Some(&out.ending), Value::Null);
        conn.send(&Response::json(200, &body))
    }

    /// The Responses event sequence: `response.created`,
    /// `response.in_progress`, per output item `response.output_item.added`,
    /// its parts and deltas, `response.output_item.done`, then
    /// `response.completed` (or `response.incomplete` at
    /// `max_output_tokens`, `response.failed` on a timeout, a failure or a
    /// shutdown).
    fn stream_response(&self, conn: &mut Conn, id: u64, rx: Receiver<GenEvent>, chat: &ChatRequest, ctx: Ctx) -> io::Result<()> {
        self.start_sse(conn)?;
        let rid = self.uid("resp");
        let created = now();
        let mut s = Events { api: self, seq: 0, items: Vec::new(), open: None, summary: ctx.summary, calls: Vec::new(),
                              namespaces: ctx.namespaces.clone() };
        let skeleton = self.response_object(&rid, created, &ctx, "in_progress", Vec::new(), None, Value::Null);
        s.send(conn, "response.created", json!({"response": skeleton}))?;
        s.send(conn, "response.in_progress", json!({"response": skeleton}))?;
        let (mut reasoning, mut content) = (String::new(), String::new());
        self.drive_chat(conn, id, rx, chat, KEEPALIVE, |conn, piece| match piece {
            Piece::Idle => conn.write_chunk(b": keep-alive\n\n"),
            Piece::Reasoning(t) => {
                reasoning.push_str(&t);
                s.delta(conn, Kind::Reasoning, t)
            }
            Piece::Text(t) => {
                content.push_str(&t);
                s.delta(conn, Kind::Message, t)
            }
            Piece::Calls(calls) => {
                s.close(conn)?;
                for c in calls {
                    s.call(conn, c)?;
                }
                Ok(())
            }
            Piece::End(e) => {
                s.close(conn)?;
                let output = std::mem::take(&mut s.items);
                if e.finish == Finish::Shutdown {
                    let err = json!({"code": "server_error", "message": "the server is shutting down; the response is incomplete"});
                    let r = self.response_object(&rid, created, &ctx, "failed", output, Some(&e), err);
                    return s.send(conn, "response.failed", json!({"response": r}));
                }
                let status = if e.finish == Finish::Length { "incomplete" } else { "completed" };
                self.keep(&rid, &ctx, &reasoning, &content, &s.calls);
                let r = self.response_object(&rid, created, &ctx, status, output, Some(&e), Value::Null);
                s.send(conn, &format!("response.{status}"), json!({"response": r}))
            }
            Piece::Timeout(n) => {
                s.close(conn)?;
                let err = json!({"code": "server_error", "message": self.timeout_message(n)});
                let r = self.response_object(&rid, created, &ctx, "failed", std::mem::take(&mut s.items), None, err);
                s.send(conn, "response.failed", json!({"response": r}))
            }
            Piece::Failed(m) => {
                s.close(conn)?;
                let err = json!({"code": "server_error", "message": m});
                let r = self.response_object(&rid, created, &ctx, "failed", std::mem::take(&mut s.items), None, err);
                s.send(conn, "response.failed", json!({"response": r}))
            }
        })?;
        conn.finish_chunked()
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Reasoning,
    Message,
}

/// A streamed response's output items.
struct Events<'a> {
    api: &'a Api,
    seq: u64,
    /// Finished items; the next one's `output_index` is its length.
    items: Vec<Value>,
    /// The open item: its kind, id and text so far.
    open: Option<(Kind, String, String)>,
    summary: bool,
    /// The tool calls, with their call ids, for the store.
    calls: Vec<(String, Call)>,
    namespaces: Vec<String>,
}

impl Events<'_> {
    fn send(&mut self, conn: &mut Conn, kind: &str, mut v: Value) -> io::Result<()> {
        v["type"] = json!(kind);
        v["sequence_number"] = json!(self.seq);
        self.seq += 1;
        conn.write_chunk(format!("event: {kind}\ndata: {v}\n\n").as_bytes())
    }

    fn delta(&mut self, conn: &mut Conn, kind: Kind, text: String) -> io::Result<()> {
        if self.open.as_ref().is_some_and(|(k, _, _)| *k != kind) {
            self.close(conn)?;
        }
        let at = self.items.len();
        if self.open.is_none() {
            let (id, item) = match kind {
                Kind::Reasoning => {
                    let id = self.api.uid("rs");
                    let mut item = reasoning_item(&id, "", false, "in_progress");
                    item["content"] = json!([]);
                    (id, item)
                }
                Kind::Message => {
                    let id = self.api.uid("msg");
                    let mut item = message_item(&id, "", "in_progress");
                    item["content"] = json!([]);
                    (id, item)
                }
            };
            self.send(conn, "response.output_item.added", json!({"output_index": at, "item": item}))?;
            match kind {
                Kind::Reasoning if self.summary => self.send(
                    conn,
                    "response.reasoning_summary_part.added",
                    json!({"item_id": id, "output_index": at, "summary_index": 0, "part": {"type": "summary_text", "text": ""}}),
                )?,
                Kind::Reasoning => self.send(
                    conn,
                    "response.content_part.added",
                    json!({"item_id": id, "output_index": at, "content_index": 0, "part": {"type": "reasoning_text", "text": ""}}),
                )?,
                Kind::Message => self.send(
                    conn,
                    "response.content_part.added",
                    json!({"item_id": id, "output_index": at, "content_index": 0, "part": output_text("")}),
                )?,
            }
            self.open = Some((kind, id, String::new()));
        }
        let Some((_, id, acc)) = self.open.as_mut() else {
            unreachable!("opened above")
        };
        acc.push_str(&text);
        let id = id.clone();
        match kind {
            Kind::Reasoning if self.summary => self.send(
                conn,
                "response.reasoning_summary_text.delta",
                json!({"item_id": id, "output_index": at, "summary_index": 0, "delta": text}),
            ),
            Kind::Reasoning => self.send(
                conn,
                "response.reasoning_text.delta",
                json!({"item_id": id, "output_index": at, "content_index": 0, "delta": text}),
            ),
            Kind::Message => self.send(
                conn,
                "response.output_text.delta",
                json!({"item_id": id, "output_index": at, "content_index": 0, "delta": text, "logprobs": []}),
            ),
        }
    }

    fn close(&mut self, conn: &mut Conn) -> io::Result<()> {
        let Some((kind, id, text)) = self.open.take() else {
            return Ok(());
        };
        let at = self.items.len();
        let item = match kind {
            Kind::Reasoning => {
                if self.summary {
                    self.send(
                        conn,
                        "response.reasoning_summary_text.done",
                        json!({"item_id": id, "output_index": at, "summary_index": 0, "text": text}),
                    )?;
                    self.send(
                        conn,
                        "response.reasoning_summary_part.done",
                        json!({"item_id": id, "output_index": at, "summary_index": 0, "part": {"type": "summary_text", "text": text}}),
                    )?;
                } else {
                    self.send(
                        conn,
                        "response.reasoning_text.done",
                        json!({"item_id": id, "output_index": at, "content_index": 0, "text": text}),
                    )?;
                    self.send(
                        conn,
                        "response.content_part.done",
                        json!({"item_id": id, "output_index": at, "content_index": 0, "part": {"type": "reasoning_text", "text": text}}),
                    )?;
                }
                reasoning_item(&id, &text, self.summary, "completed")
            }
            Kind::Message => {
                self.send(
                    conn,
                    "response.output_text.done",
                    json!({"item_id": id, "output_index": at, "content_index": 0, "text": text, "logprobs": []}),
                )?;
                self.send(
                    conn,
                    "response.content_part.done",
                    json!({"item_id": id, "output_index": at, "content_index": 0, "part": output_text(&text)}),
                )?;
                message_item(&id, &text, "completed")
            }
        };
        self.send(conn, "response.output_item.done", json!({"output_index": at, "item": item}))?;
        self.items.push(item);
        Ok(())
    }

    fn call(&mut self, conn: &mut Conn, c: Call) -> io::Result<()> {
        let at = self.items.len();
        let (fid, cid) = (self.api.uid("fc"), self.api.uid("call"));
        let mut item = call_item(&fid, &cid, &c, "in_progress", &self.namespaces);
        item["arguments"] = json!("");
        self.send(conn, "response.output_item.added", json!({"output_index": at, "item": item}))?;
        let args = c.arguments_json();
        self.send(conn, "response.function_call_arguments.delta", json!({"item_id": fid, "output_index": at, "delta": args}))?;
        self.send(
            conn,
            "response.function_call_arguments.done",
            json!({"item_id": fid, "output_index": at, "arguments": args, "name": c.name}),
        )?;
        let item = call_item(&fid, &cid, &c, "completed", &self.namespaces);
        self.send(conn, "response.output_item.done", json!({"output_index": at, "item": item}))?;
        self.items.push(item);
        self.calls.push((cid, c));
        Ok(())
    }
}

fn output_text(text: &str) -> Value {
    json!({"type": "output_text", "text": text, "annotations": [], "logprobs": []})
}

fn message_item(id: &str, text: &str, status: &str) -> Value {
    json!({"type": "message", "id": id, "status": status, "role": "assistant", "content": [output_text(text)]})
}

/// A reasoning item: the reasoning as its `reasoning_text` content, and as
/// its summary too when one was asked for (this model writes no separate
/// summary).
fn reasoning_item(id: &str, text: &str, summary: bool, status: &str) -> Value {
    json!({
        "type": "reasoning",
        "id": id,
        "status": status,
        "summary": if summary { json!([{"type": "summary_text", "text": text}]) } else { json!([]) },
        "content": [{"type": "reasoning_text", "text": text}],
        "encrypted_content": Value::Null,
    })
}

fn call_item(id: &str, call_id: &str, c: &Call, status: &str, namespaces: &[String]) -> Value {
    let mut item = json!({"type": "function_call", "id": id, "call_id": call_id, "name": c.name, "arguments": c.arguments_json(), "status": status});
    // a call to `namespace.name` comes back as OpenAI writes it
    if let Some((ns, name)) = c.name.split_once('.').filter(|(ns, _)| namespaces.iter().any(|n| n == ns)) {
        item["namespace"] = json!(ns);
        item["name"] = json!(name);
    }
    item
}

/// The Responses `usage`: `input_tokens` includes the cached ones.
fn usage(e: &Ending) -> Value {
    json!({
        "input_tokens": e.prompt_tokens,
        "input_tokens_details": {"cached_tokens": e.cached_tokens, "cache_write_tokens": 0},
        "output_tokens": e.completion_tokens,
        "output_tokens_details": {"reasoning_tokens": e.reasoning_tokens},
        "total_tokens": e.prompt_tokens + e.completion_tokens,
    })
}

// ---------------------------------------------------------------- requests

/// A Responses request as a chat completions request, with what the
/// response object needs.  `prev`: the conversation `previous_response_id`
/// names.
fn to_chat(body: &Value, prev: Option<Vec<Value>>) -> Result<(ChatRequest, Ctx), String> {
    let b = body.as_object().ok_or("the request body must be a JSON object")?;
    for (k, what) in [("background", "background responses"), ("conversation", "conversations"), ("prompt", "prompt templates")] {
        if !is_noop(&b.get(k).cloned()) {
            return Err(format!("{k} is not supported ({what} need server-side state this server does not keep)"));
        }
    }
    let mut out = Map::new();
    let mut conversation = prev.unwrap_or_default();
    match b.get("input") {
        Some(Value::String(s)) => conversation.push(json!({"role": "user", "content": s})),
        Some(Value::Array(items)) => input_items(items, &mut conversation)?,
        None | Some(Value::Null) => return Err("input is required".into()),
        Some(other) => return Err(format!("input must be a string or an array of items, got {other}")),
    }
    let mut messages = Vec::with_capacity(conversation.len() + 1);
    match b.get("instructions") {
        None | Some(Value::Null) => {}
        Some(Value::String(s)) => messages.push(json!({"role": "system", "content": s})),
        Some(other) => return Err(format!("instructions must be a string, got {other}")),
    }
    messages.extend(conversation.iter().cloned());
    out.insert("messages".into(), Value::Array(messages));

    for k in ["model", "temperature", "top_p", "top_k", "min_p", "presence_penalty", "frequency_penalty",
              "repetition_penalty", "seed", "min_tokens", "logit_bias", "stop", "stream", "parallel_tool_calls"] {
        if let Some(v) = b.get(k).filter(|v| !v.is_null()) {
            out.insert(k.into(), v.clone());
        }
    }
    if let Some(v) = b.get("max_output_tokens").filter(|v| !v.is_null()) {
        out.insert("max_tokens".into(), v.clone());
    }

    // ---- tools ------------------------------------------------------------
    if let Some(tools) = b.get("tools").filter(|v| !v.is_null()) {
        let tools = tools.as_array().ok_or("tools must be an array")?;
        let mut mapped = Vec::with_capacity(tools.len());
        for t in tools {
            match t.get("type").and_then(Value::as_str) {
                Some("function") => mapped.push(function_tool(t, None)?),
                // a namespace's functions are shown as `namespace.name`, and
                // a call to one comes back with its `namespace`
                Some("namespace") => {
                    let ns = t.get("name").and_then(Value::as_str).ok_or("a namespace tool needs a name")?;
                    for f in t.get("tools").and_then(Value::as_array).into_iter().flatten() {
                        if f.get("type").and_then(Value::as_str) != Some("function") {
                            return Err(format!("namespace {ns:?}: only function tools are supported inside a namespace"));
                        }
                        mapped.push(function_tool(f, Some(ns))?);
                    }
                }
                // hosted tools: this server runs none, so the model is not shown them
                Some(h) if HOSTED.contains(&h) || h.starts_with("web_search") || h.starts_with("computer_use") => {}
                other => {
                    return Err(format!(
                        "tool type {other:?} is not supported: give it as a function tool (hosted tools are left out)"
                    ))
                }
            }
        }
        if !mapped.is_empty() {
            out.insert("tools".into(), Value::Array(mapped));
        }
    }
    if let Some(tc) = b.get("tool_choice").filter(|v| !v.is_null()) {
        if let Some(t) = tc.get("type").and_then(Value::as_str) {
            if t != "function" {
                return Err(format!("tool_choice type {t:?} is not supported: give auto, none, required or a function"));
            }
        }
        out.insert("tool_choice".into(), tc.clone());
    }

    // ---- reasoning and text format ---------------------------------------
    let reasoning = b.get("reasoning").filter(|v| !v.is_null());
    if let Some(e) = reasoning.and_then(|r| r.get("effort")).filter(|v| !v.is_null()) {
        out.insert("reasoning_effort".into(), e.clone());
    }
    let summary = reasoning
        .and_then(|r| r.get("summary").or_else(|| r.get("generate_summary")))
        .and_then(Value::as_str)
        .is_some_and(|s| s != "none");
    let text = b.get("text").filter(|v| !v.is_null());
    if let Some(f) = text.and_then(|t| t.get("format")).filter(|v| !v.is_null()) {
        let rf = match f.get("type").and_then(Value::as_str) {
            Some("text") => json!({"type": "text"}),
            Some("json_object") => json!({"type": "json_object"}),
            Some("json_schema") => json!({"type": "json_schema", "json_schema": {
                "name": f.get("name").cloned().unwrap_or(json!("output")),
                "schema": f.get("schema").cloned().unwrap_or(Value::Null),
                "strict": f.get("strict").cloned().unwrap_or(Value::Null),
            }}),
            other => return Err(format!("text.format type must be text, json_object or json_schema, got {other:?}")),
        };
        out.insert("response_format".into(), rf);
    }

    // ---- what the response repeats ---------------------------------------
    let get = |k: &str| b.get(k).cloned().filter(|v| !v.is_null());
    let mut echo = Map::new();
    echo.insert("instructions".into(), get("instructions").unwrap_or(Value::Null));
    echo.insert("max_output_tokens".into(), get("max_output_tokens").unwrap_or(Value::Null));
    echo.insert("parallel_tool_calls".into(), get("parallel_tool_calls").unwrap_or(json!(true)));
    echo.insert("previous_response_id".into(), get("previous_response_id").unwrap_or(Value::Null));
    echo.insert(
        "reasoning".into(),
        json!({"effort": reasoning.and_then(|r| r.get("effort")).cloned().unwrap_or(Value::Null),
               "summary": reasoning.and_then(|r| r.get("summary")).cloned().unwrap_or(Value::Null)}),
    );
    echo.insert("temperature".into(), get("temperature").unwrap_or(Value::Null));
    echo.insert("top_p".into(), get("top_p").unwrap_or(Value::Null));
    echo.insert("text".into(), get("text").unwrap_or(json!({"format": {"type": "text"}})));
    echo.insert("tool_choice".into(), get("tool_choice").unwrap_or(json!("auto")));
    echo.insert("tools".into(), get("tools").unwrap_or(json!([])));
    echo.insert("metadata".into(), get("metadata").unwrap_or(json!({})));
    let store = b.get("store").and_then(Value::as_bool).unwrap_or(true);
    echo.insert("store".into(), json!(store));
    echo.insert("truncation".into(), json!("disabled"));

    let chat = serde_json::from_value(Value::Object(out)).map_err(|e| format!("could not parse the request: {e}"))?;
    let namespaces = b
        .get("tools")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter(|t| t.get("type").and_then(Value::as_str) == Some("namespace"))
        .filter_map(|t| t.get("name").and_then(Value::as_str).map(str::to_string))
        .collect();
    Ok((chat, Ctx { conversation, summary, store, echo, namespaces }))
}

/// Hosted tool types, which are left out (the model is not shown them).
const HOSTED: [&str; 6] = ["file_search", "code_interpreter", "image_generation", "mcp", "local_shell", "tool_search"];

/// A function tool as a chat one; `ns`: the namespace it is in.
fn function_tool(t: &Value, ns: Option<&str>) -> Result<Value, String> {
    let name = t.get("name").and_then(Value::as_str).ok_or("every function tool needs a name")?;
    let name = match ns {
        Some(ns) => format!("{ns}.{name}"),
        None => name.to_string(),
    };
    let mut f = json!({"name": name, "parameters": t.get("parameters").cloned().filter(|p| !p.is_null()).unwrap_or(json!({"type": "object"}))});
    for k in ["description", "strict"] {
        if let Some(v) = t.get(k).filter(|v| !v.is_null()) {
            f[k] = v.clone();
        }
    }
    Ok(json!({"type": "function", "function": f}))
}

/// A content part of an input message as a chat content part.
fn input_part(p: &Value) -> Result<Value, String> {
    if let Value::String(s) = p {
        return Ok(json!({"type": "text", "text": s}));
    }
    match p.get("type").and_then(Value::as_str) {
        Some("input_text" | "output_text" | "text" | "summary_text" | "reasoning_text") => {
            Ok(json!({"type": "text", "text": p.get("text").and_then(Value::as_str).unwrap_or_default()}))
        }
        Some("refusal") => Ok(json!({"type": "text", "text": p.get("refusal").and_then(Value::as_str).unwrap_or_default()})),
        Some("input_image") => {
            let url = match p.get("image_url") {
                Some(Value::String(u)) => u.clone(),
                Some(Value::Object(o)) => o.get("url").and_then(Value::as_str).unwrap_or_default().to_string(),
                _ if p.get("file_id").is_some_and(|v| !v.is_null()) => {
                    return Err("input_image by file_id is not supported (this server has no file store); use image_url".into())
                }
                _ => return Err("an input_image needs an image_url".into()),
            };
            Ok(json!({"type": "image_url", "image_url": {"url": url}}))
        }
        Some("input_file") => Err("input_file is not supported; send the file's text as input_text".into()),
        other => Err(format!("content part type {other:?} is not supported")),
    }
}

fn content_of(c: Option<&Value>) -> Result<Value, String> {
    match c {
        None | Some(Value::Null) => Ok(json!("")),
        Some(Value::String(s)) => Ok(json!(s)),
        Some(Value::Array(parts)) => Ok(Value::Array(parts.iter().map(input_part).collect::<Result<_, _>>()?)),
        Some(other) => Err(format!("content must be a string or an array of parts, got {other}")),
    }
}

/// The text of a content that should be plain text (an assistant turn).
fn text_of(c: &Value) -> String {
    match c {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect(),
        _ => String::new(),
    }
}

/// Input items as chat messages.  A run of `reasoning`, assistant
/// `message` and `function_call` items is one assistant turn, in the order
/// the model writes one: reasoning, text, tool calls.
fn input_items(items: &[Value], out: &mut Vec<Value>) -> Result<(), String> {
    // whether the last message is an assistant turn still open to more
    let mut open = false;
    for (i, it) in items.iter().enumerate() {
        let kind = it.get("type").and_then(Value::as_str).unwrap_or(if it.get("role").is_some() { "message" } else { "" });
        match kind {
            "message" => {
                let role = it.get("role").and_then(Value::as_str).ok_or(format!("input[{i}]: a message needs a role"))?;
                match role {
                    "assistant" => {
                        let text = text_of(&content_of(it.get("content"))?);
                        let last = out.last_mut().filter(|_| open);
                        match last {
                            Some(m) if m.get("tool_calls").is_none() && m["content"].as_str().is_some_and(str::is_empty) => {
                                m["content"] = json!(text);
                            }
                            _ => out.push(json!({"role": "assistant", "content": text})),
                        }
                        open = true;
                    }
                    "user" | "system" | "developer" => {
                        out.push(json!({"role": role, "content": content_of(it.get("content"))?}));
                        open = false;
                    }
                    other => return Err(format!("input[{i}]: message role {other:?} is not supported")),
                }
            }
            "reasoning" => {
                let pick = |k: &str| -> String {
                    it.get(k).and_then(Value::as_array).map(|a| a.iter().map(text_of_part).collect::<Vec<_>>().join("\n\n")).unwrap_or_default()
                };
                let text = Some(pick("content")).filter(|t| !t.is_empty()).unwrap_or_else(|| pick("summary"));
                out.push(json!({"role": "assistant", "content": "", "reasoning_content": text}));
                open = true;
            }
            "function_call" => {
                let name = it.get("name").and_then(Value::as_str).ok_or(format!("input[{i}]: a function_call needs a name"))?;
                let name = match it.get("namespace").and_then(Value::as_str) {
                    Some(ns) => format!("{ns}.{name}"),
                    None => name.to_string(),
                };
                let cid = it.get("call_id").and_then(Value::as_str).ok_or(format!("input[{i}]: a function_call needs a call_id"))?;
                let args = it.get("arguments").cloned().unwrap_or(json!("{}"));
                let call = json!({"id": cid, "type": "function", "function": {"name": name, "arguments": args}});
                match out.last_mut().filter(|_| open) {
                    Some(m) => match m.get_mut("tool_calls").and_then(Value::as_array_mut) {
                        Some(calls) => calls.push(call),
                        None => m["tool_calls"] = json!([call]),
                    },
                    None => out.push(json!({"role": "assistant", "content": "", "tool_calls": [call]})),
                }
                open = true;
            }
            "function_call_output" => {
                let cid = it.get("call_id").and_then(Value::as_str).ok_or(format!("input[{i}]: a function_call_output needs a call_id"))?;
                out.push(json!({"role": "tool", "tool_call_id": cid, "content": content_of(it.get("output"))?}));
                open = false;
            }
            "item_reference" => {
                return Err(format!("input[{i}]: item_reference is not supported; send the item itself (or use previous_response_id)"))
            }
            other => return Err(format!("input[{i}]: item type {other:?} is not supported")),
        }
    }
    Ok(())
}

fn text_of_part(p: &Value) -> String {
    match p {
        Value::String(s) => s.clone(),
        _ => p.get("text").and_then(Value::as_str).unwrap_or_default().to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn items_map_to_chat_turns() {
        let body = json!({
            "model": "m",
            "instructions": "be brief",
            "input": [
                {"role": "user", "content": [{"type": "input_text", "text": "look"},
                                             {"type": "input_image", "image_url": "data:image/png;base64,AAAA"}]},
                {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "s"}],
                 "content": [{"type": "reasoning_text", "text": "think"}]},
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "calling"}]},
                {"type": "function_call", "call_id": "c1", "name": "get", "arguments": "{\"x\": 1}"},
                {"type": "function_call", "call_id": "c2", "name": "get", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "c1", "output": "1"},
                {"type": "function_call_output", "call_id": "c2", "output": "2"},
                {"type": "reasoning", "id": "rs_2", "summary": [{"type": "summary_text", "text": "only a summary"}]},
                {"type": "message", "role": "assistant", "content": "done"},
                {"role": "user", "content": "again"},
            ],
            "max_output_tokens": 50,
            "reasoning": {"effort": "low", "summary": "auto"},
            "tools": [{"type": "function", "name": "get", "parameters": {"type": "object"}}],
            "tool_choice": {"type": "function", "name": "get"},
            "text": {"format": {"type": "json_schema", "name": "x", "schema": {"type": "object"}}},
        });
        let (c, ctx) = to_chat(&body, None).unwrap();
        let m = &c.messages;
        assert_eq!(m[0], json!({"role": "system", "content": "be brief"}));
        assert_eq!(m[1]["content"][1]["image_url"]["url"], "data:image/png;base64,AAAA");
        assert_eq!(m[2]["reasoning_content"], "think");
        assert_eq!(m[2]["content"], "calling");
        assert_eq!(m[2]["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(m[3], json!({"role": "tool", "tool_call_id": "c1", "content": "1"}));
        assert_eq!(m[5]["reasoning_content"], "only a summary");
        assert_eq!(m[5]["content"], "done");
        assert_eq!(m[6]["role"], "user");
        assert_eq!(m.len(), 7);
        assert_eq!(c.max_tokens, Some(50));
        assert_eq!(c.reasoning_effort.as_deref(), Some("low"));
        assert!(ctx.summary);
        assert_eq!(ctx.conversation.len(), 6, "instructions are not part of the stored conversation");
        assert_eq!(c.response_format.as_ref().unwrap()["json_schema"]["schema"], json!({"type": "object"}));
        assert_eq!(c.tools.as_ref().unwrap()[0]["function"]["name"], "get");
    }

    #[test]
    fn refusals_and_previous_conversations() {
        let r = |b: Value| to_chat(&b, None).map(|_| ());
        assert!(r(json!({"input": "hi"})).is_ok());
        assert!(r(json!({})).is_err(), "input is required");
        assert!(r(json!({"input": "hi", "tools": [{"type": "custom", "name": "apply_patch"}]})).is_err());
        let (c, ctx) = to_chat(&json!({"input": "hi", "tools": [{"type": "web_search", "external_web_access": false},
            {"type": "namespace", "name": "ns", "tools": [{"type": "function", "name": "f", "parameters": {"type": "object"}}]}]}), None).unwrap();
        assert_eq!(c.tools.as_ref().unwrap().len(), 1, "a hosted tool is left out");
        assert_eq!(c.tools.as_ref().unwrap()[0]["function"]["name"], "ns.f");
        let item = call_item("fc", "c", &Call { name: "ns.f".into(), arguments: Map::new() }, "completed", &ctx.namespaces);
        assert_eq!((item["namespace"].as_str(), item["name"].as_str()), (Some("ns"), Some("f")));
        assert!(r(json!({"input": "hi", "background": true})).is_err());
        assert!(r(json!({"input": "hi", "background": false})).is_ok());
        assert!(r(json!({"input": [{"type": "item_reference", "id": "x"}]})).is_err());
        assert!(r(json!({"input": [{"role": "user", "content": [{"type": "input_file", "file_id": "f"}]}]})).is_err());
        assert!(r(json!({"input": "hi", "text": {"format": {"type": "regex"}}})).is_err());
        let prev = vec![json!({"role": "user", "content": "a"}), json!({"role": "assistant", "content": "b"})];
        let (c, ctx) = to_chat(&json!({"input": "c", "instructions": "i"}), Some(prev)).unwrap();
        assert_eq!(c.messages.len(), 4);
        assert_eq!(c.messages[0]["role"], "system");
        assert_eq!(ctx.conversation.len(), 3);
    }

    #[test]
    fn the_store_keeps_the_newest() {
        let s = Store::default();
        for i in 0..5 {
            s.put(format!("r{i}"), vec![json!(i)], 3);
        }
        assert!(s.get("r1").is_none());
        assert_eq!(s.get("r4"), Some(vec![json!(4)]));
        s.put("x".into(), vec![], 0);
        assert!(s.get("x").is_none());
    }
}
