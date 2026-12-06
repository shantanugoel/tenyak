//! Anthropic's Messages API: `POST /v1/messages` and
//! `POST /v1/messages/count_tokens`.
//!
//! A request is translated into a chat completions request ([`ChatRequest`])
//! and goes through the same path: the chat template, the sampler, the
//! grammar and the tool-call parser.  Only the request and response shapes
//! are new.
//!
//! * `system` (a string or text blocks), `messages` (`user`, `assistant`, and
//!   `system` turns mid-conversation, as Claude Code sends) with `text`, `image`
//!   (`base64` or `url` source), `thinking` (to the assistant turn's
//!   reasoning), `tool_use` (to its tool calls) and `tool_result` (to a tool
//!   message, text and images) blocks;
//! * `max_tokens` (required), `stop_sequences`, `temperature`, `top_p`,
//!   `top_k`, and the chat endpoint's extensions (`min_p`, `seed`,
//!   `min_tokens`, the penalties, `logit_bias`);
//! * `thinking`: `{"type": "disabled"}` is effort `off`; `enabled` maps
//!   `budget_tokens` to an effort (under 4096 `low`, under 16384 `high`, else
//!   `xhigh`); `adaptive` turns thinking on at the server's level;
//!   `output_config.effort` (`low`, `medium`, `high`, `max`) wins over the
//!   budget.  Absent, the server's default applies (the model thinks).
//! * custom tools (`name`, `description`, `input_schema`, `strict`); one with
//!   `defer_loading: true` is not shown up front, and a `tool_reference`
//!   block (tool search's result) becomes its definition as text;
//!   `tool_choice` `auto` / `any` / `tool` / `none` and
//!   `disable_parallel_tool_use` (`any` and `tool` are enforced by the
//!   grammar);
//! * `output_config.format` / `output_format` `json_schema`.
//!
//! Refused (400): server and Anthropic-defined tools, `document` and other
//! block types, a final assistant message (prefill), `mcp_servers`.
//! Ignored: `metadata`, `cache_control`, `service_tier`, `container`,
//! `context_management`, `thinking.display`, thinking signatures (they come
//! back empty).

use super::*;

/// How long a stream may stay silent before a `ping`.
const PING: Duration = Duration::from_secs(10);

/// An error response in Anthropic's shape, from one in OpenAI's:
/// `{"type": "error", "error": {"type", "message"}}`, the type from the
/// status.  Headers (`Retry-After`) are kept.
pub(super) fn error_shape(r: Response) -> Response {
    let message = serde_json::from_slice::<Value>(&r.body)
        .ok()
        .and_then(|v| v.get("error").and_then(|e| e.get("message")).and_then(Value::as_str).map(str::to_string))
        .unwrap_or_else(|| String::from_utf8_lossy(&r.body).into_owned());
    let mut out = Response::json(r.status, &error_body(error_type(r.status), &message));
    out.headers.extend(r.headers.into_iter().filter(|(k, _)| !k.eq_ignore_ascii_case("content-type")));
    out
}

fn error_body(kind: &str, message: &str) -> Value {
    json!({"type": "error", "error": {"type": kind, "message": message}})
}

/// Anthropic's error type for an HTTP status.
fn error_type(status: u16) -> &'static str {
    match status {
        400 | 405 | 411 | 422 => "invalid_request_error",
        401 => "authentication_error",
        403 => "permission_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        503 | 529 => "overloaded_error",
        504 => "timeout_error",
        _ => "api_error",
    }
}

fn bad(m: impl AsRef<str>) -> Response {
    error_shape(error(400, "invalid_request_error", m.as_ref()))
}

impl Api {
    pub(super) fn messages(&self, req: &Request, conn: &mut Conn) -> io::Result<()> {
        let arrived = Instant::now();
        let body = match req.json() {
            Ok(v) => v,
            Err(e) => return conn.send(&bad(e)),
        };
        let mut chat = match to_chat(&body, true) {
            Ok(c) => c,
            Err(e) => return conn.send(&bad(e)),
        };
        let (id, rx) = match self.submit_chat(&mut chat, arrived) {
            Ok(v) => v,
            Err(r) => return conn.send(&error_shape(r)),
        };
        if chat.stream.unwrap_or(false) {
            self.stream_message(conn, id, rx, &chat).inspect_err(|_| self.worker.cancel(id))
        } else {
            self.complete_message(conn, id, rx, &chat)
        }
    }

    /// `/v1/messages/count_tokens`: the prompt a `/v1/messages` request with
    /// these fields would feed the engine, media placeholders expanded.
    pub(super) fn count_tokens(&self, req: &Request, conn: &mut Conn) -> io::Result<()> {
        let body = match req.json() {
            Ok(v) => v,
            Err(e) => return conn.send(&bad(e)),
        };
        let chat = match to_chat(&body, false) {
            Ok(c) => c,
            Err(e) => return conn.send(&bad(e)),
        };
        if let Err(e) = chat.validate() {
            return conn.send(&bad(e));
        }
        let thinking = match chat.thinking(&self.chat_defaults) {
            Ok(t) => t,
            Err(e) => return conn.send(&bad(e)),
        };
        match self.chat_prompt(&chat, &thinking, true) {
            Ok(p) => conn.send(&Response::json(200, &json!({"input_tokens": p.tokens.len()}))),
            Err(r) => conn.send(&error_shape(r)),
        }
    }

    fn complete_message(&self, conn: &mut Conn, id: u64, rx: Receiver<GenEvent>, chat: &ChatRequest) -> io::Result<()> {
        let out = match self.finish_chat(conn, id, rx, chat) {
            Ok(o) => o,
            Err(r) => return conn.send(&error_shape(r)),
        };
        let mut content = Vec::new();
        if !out.reasoning.is_empty() {
            content.push(json!({"type": "thinking", "thinking": out.reasoning, "signature": ""}));
        }
        if !out.content.is_empty() || (out.reasoning.is_empty() && out.calls.is_empty()) {
            content.push(json!({"type": "text", "text": out.content}));
        }
        for c in &out.calls {
            content.push(json!({"type": "tool_use", "id": self.uid("toolu"), "name": c.name, "input": c.arguments}));
        }
        let e = &out.ending;
        let body = json!({
            "id": self.uid("msg"),
            "type": "message",
            "role": "assistant",
            "model": self.model_id,
            "content": content,
            "stop_reason": stop_reason(e),
            "stop_sequence": e.stop,
            "usage": usage(e),
            "timings": e.timings.to_json(),
        });
        conn.send(&Response::json(200, &body))
    }

    /// Anthropic's event sequence: `message_start`, `ping`, per content
    /// block `content_block_start`, `content_block_delta`s,
    /// `content_block_stop`, then `message_delta` (stop reason, usage) and
    /// `message_stop`.  A timeout, a failure or a shutdown ends it with an
    /// `error` event instead.
    fn stream_message(&self, conn: &mut Conn, id: u64, rx: Receiver<GenEvent>, chat: &ChatRequest) -> io::Result<()> {
        self.start_sse(conn)?;
        send(
            conn,
            json!({
                "type": "message_start",
                "message": {
                    "id": self.uid("msg"),
                    "type": "message",
                    "role": "assistant",
                    "model": self.model_id,
                    "content": [],
                    "stop_reason": Value::Null,
                    "stop_sequence": Value::Null,
                    // the prefix cache's share is known once the request has
                    // a slot; `message_delta` carries the final counts
                    "usage": {"input_tokens": chat.prompt_tokens, "output_tokens": 0,
                              "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0},
                },
            }),
        )?;
        send(conn, json!({"type": "ping"}))?;
        let mut blocks = Blocks::default();
        self.drive_chat(conn, id, rx, chat, PING, |conn, piece| match piece {
            Piece::Idle => send(conn, json!({"type": "ping"})),
            Piece::Reasoning(t) => blocks.delta(conn, true, t),
            Piece::Text(t) => blocks.delta(conn, false, t),
            Piece::Calls(calls) => {
                blocks.close(conn)?;
                for c in calls {
                    let i = blocks.next;
                    blocks.next += 1;
                    send(conn, json!({"type": "content_block_start", "index": i, "content_block":
                                      {"type": "tool_use", "id": self.uid("toolu"), "name": c.name, "input": {}}}))?;
                    send(conn, json!({"type": "content_block_delta", "index": i,
                                      "delta": {"type": "input_json_delta", "partial_json": c.arguments_json()}}))?;
                    send(conn, json!({"type": "content_block_stop", "index": i}))?;
                }
                Ok(())
            }
            Piece::End(e) => {
                blocks.close(conn)?;
                if e.finish == Finish::Shutdown {
                    return send(conn, error_body("overloaded_error", "the server is shutting down; the response is incomplete"));
                }
                send(conn, json!({"type": "message_delta",
                                  "delta": {"stop_reason": stop_reason(&e), "stop_sequence": e.stop},
                                  "usage": usage(&e), "timings": e.timings.to_json()}))?;
                send(conn, json!({"type": "message_stop"}))
            }
            Piece::Timeout(n) => send(conn, error_body("timeout_error", &self.timeout_message(n))),
            Piece::Failed(m) => send(conn, error_body("api_error", &m)),
        })?;
        conn.finish_chunked()
    }
}

/// One SSE event, named after its `type`.
fn send(conn: &mut Conn, v: Value) -> io::Result<()> {
    let kind = v["type"].as_str().unwrap_or("error").to_string();
    conn.write_chunk(format!("event: {kind}\ndata: {v}\n\n").as_bytes())
}

/// A streamed message's content blocks: the open text or thinking block,
/// and the next index.
#[derive(Default)]
struct Blocks {
    /// Index, and whether it is a thinking block.
    open: Option<(usize, bool)>,
    next: usize,
}

impl Blocks {
    fn close(&mut self, conn: &mut Conn) -> io::Result<()> {
        if let Some((i, thinking)) = self.open.take() {
            if thinking {
                // the block a client sends back carries a signature; this
                // server checks none
                send(conn, json!({"type": "content_block_delta", "index": i,
                                  "delta": {"type": "signature_delta", "signature": ""}}))?;
            }
            send(conn, json!({"type": "content_block_stop", "index": i}))?;
        }
        Ok(())
    }

    fn delta(&mut self, conn: &mut Conn, thinking: bool, text: String) -> io::Result<()> {
        if self.open.is_some_and(|(_, t)| t != thinking) {
            self.close(conn)?;
        }
        let i = match self.open {
            Some((i, _)) => i,
            None => {
                let i = self.next;
                self.next += 1;
                let block = if thinking {
                    json!({"type": "thinking", "thinking": "", "signature": ""})
                } else {
                    json!({"type": "text", "text": ""})
                };
                send(conn, json!({"type": "content_block_start", "index": i, "content_block": block}))?;
                self.open = Some((i, thinking));
                i
            }
        };
        let d = if thinking {
            json!({"type": "thinking_delta", "thinking": text})
        } else {
            json!({"type": "text_delta", "text": text})
        };
        send(conn, json!({"type": "content_block_delta", "index": i, "delta": d}))
    }
}

fn stop_reason(e: &Ending) -> &'static str {
    if e.calls {
        "tool_use"
    } else if e.finish == Finish::Length {
        "max_tokens"
    } else if e.stop.is_some() {
        "stop_sequence"
    } else {
        "end_turn"
    }
}

/// Anthropic's `usage`: `input_tokens` excludes what the prefix cache
/// reused, which is `cache_read_input_tokens`.
fn usage(e: &Ending) -> Value {
    json!({
        "input_tokens": e.prompt_tokens - e.cached_tokens.min(e.prompt_tokens),
        "output_tokens": e.completion_tokens,
        "cache_read_input_tokens": e.cached_tokens,
        "cache_creation_input_tokens": 0,
    })
}

// ---------------------------------------------------------------- requests

/// A Messages request as a chat completions request.  `generate`: a
/// `/v1/messages` request, which must say `max_tokens` (count_tokens need not).
pub(super) fn to_chat(body: &Value, generate: bool) -> Result<ChatRequest, String> {
    let b = body.as_object().ok_or("the request body must be a JSON object")?;
    let mut out = Map::new();
    let mut messages = Vec::new();

    if let Some(sys) = b.get("system").filter(|v| !v.is_null()) {
        messages.push(json!({"role": "system", "content": system_text(Some(sys))?}));
    }
    // ---- tools (first: a tool_result may load a deferred one) ---------------
    let mut deferred = Map::new();
    if let Some(tools) = b.get("tools").filter(|v| !v.is_null()) {
        let tools = tools.as_array().ok_or("tools must be an array")?;
        let mut mapped = Vec::with_capacity(tools.len());
        for t in tools {
            match t.get("type").and_then(Value::as_str) {
                None | Some("custom") => {}
                Some(other) => {
                    return Err(format!(
                        "tool type {other:?} is a server or Anthropic-defined tool, which this server cannot run; \
                         give it as a custom tool (name, description, input_schema)"
                    ))
                }
            }
            let name = t.get("name").and_then(Value::as_str).ok_or("every tool needs a name")?;
            let mut f = json!({"name": name, "parameters": t.get("input_schema").cloned().unwrap_or(json!({"type": "object"}))});
            if let Some(d) = t.get("description").filter(|v| !v.is_null()) {
                f["description"] = d.clone();
            }
            if let Some(s) = t.get("strict").filter(|v| !v.is_null()) {
                f["strict"] = s.clone();
            }
            if t.get("defer_loading") == Some(&Value::Bool(true)) {
                // shown only where a tool_reference loads it
                deferred.insert(name.to_string(), f);
            } else {
                mapped.push(json!({"type": "function", "function": f}));
            }
        }
        if !mapped.is_empty() {
            out.insert("tools".into(), Value::Array(mapped));
        }
    }

    let msgs = b.get("messages").and_then(Value::as_array).ok_or("messages must be an array")?;
    for (i, m) in msgs.iter().enumerate() {
        match m.get("role").and_then(Value::as_str) {
            Some("user") => user_message(m.get("content"), &mut messages, &deferred)?,
            // Claude Code puts its environment in a system message mid-conversation
            Some("system") => messages.push(json!({"role": "system", "content": system_text(m.get("content"))?})),
            Some("assistant") => {
                if generate && i + 1 == msgs.len() {
                    return Err("a final assistant message (prefill) is not supported: the response always starts a new assistant turn".into());
                }
                messages.push(assistant_message(m.get("content"))?);
            }
            other => return Err(format!("messages[{i}].role must be user, assistant or system, got {other:?}")),
        }
    }
    out.insert("messages".into(), Value::Array(messages));

    if let Some(m) = b.get("model") {
        out.insert("model".into(), m.clone());
    }
    match b.get("max_tokens") {
        Some(v) if !v.is_null() => {
            out.insert("max_tokens".into(), v.clone());
        }
        _ if generate => return Err("max_tokens is required".into()),
        _ => {}
    }
    // Anthropic's sampling fields, and the chat endpoint's extensions
    for k in ["temperature", "top_p", "top_k", "stream", "min_p", "seed", "min_tokens", "presence_penalty",
              "frequency_penalty", "repetition_penalty", "logit_bias"] {
        if let Some(v) = b.get(k).filter(|v| !v.is_null()) {
            out.insert(k.into(), v.clone());
        }
    }
    if let Some(s) = b.get("stop_sequences").filter(|v| !v.is_null()) {
        out.insert("stop".into(), s.clone());
    }
    if b.get("mcp_servers").and_then(Value::as_array).is_some_and(|a| !a.is_empty()) {
        return Err("mcp_servers is not supported: give the tools as custom tools".into());
    }

    if let Some(tc) = b.get("tool_choice").filter(|v| !v.is_null()) {
        let choice = match tc.get("type").and_then(Value::as_str) {
            Some("auto") => json!("auto"),
            Some("any") => json!("required"),
            Some("none") => json!("none"),
            Some("tool") => {
                let name = tc.get("name").and_then(Value::as_str).ok_or("tool_choice of type tool needs a name")?;
                json!({"type": "function", "function": {"name": name}})
            }
            other => return Err(format!("tool_choice type must be auto, any, tool or none, got {other:?}")),
        };
        out.insert("tool_choice".into(), choice);
        if tc.get("disable_parallel_tool_use") == Some(&Value::Bool(true)) {
            out.insert("parallel_tool_calls".into(), json!(false));
        }
    }

    // ---- thinking ---------------------------------------------------------
    let oc = b.get("output_config").filter(|v| !v.is_null());
    let effort = oc.and_then(|o| o.get("effort")).filter(|v| !v.is_null());
    match b.get("thinking").filter(|v| !v.is_null()) {
        None => {
            if let Some(e) = effort {
                out.insert("reasoning_effort".into(), e.clone());
            }
        }
        Some(t) => match t.get("type").and_then(Value::as_str) {
            Some("disabled") => {
                out.insert("reasoning_effort".into(), json!("off"));
            }
            Some("enabled") => {
                let e = match effort {
                    Some(e) => e.clone(),
                    None => {
                        let budget = t.get("budget_tokens").and_then(Value::as_u64).ok_or("thinking.budget_tokens must be a positive integer")?;
                        json!(budget_effort(budget))
                    }
                };
                out.insert("reasoning_effort".into(), e);
            }
            Some("adaptive") => match effort {
                Some(e) => {
                    out.insert("reasoning_effort".into(), e.clone());
                }
                None => {
                    out.insert("enable_thinking".into(), json!(true));
                }
            },
            other => return Err(format!("thinking.type must be enabled, disabled or adaptive, got {other:?}")),
        },
    }

    // ---- structured output ------------------------------------------------
    let format = oc.and_then(|o| o.get("format")).or_else(|| b.get("output_format")).filter(|v| !v.is_null());
    if let Some(f) = format {
        match f.get("type").and_then(Value::as_str) {
            Some("json_schema") => {
                let schema = f.get("schema").cloned().unwrap_or(json!({"type": "object"}));
                out.insert("response_format".into(), json!({"type": "json_schema", "json_schema": {"name": "output", "schema": schema}}));
            }
            other => return Err(format!("output format type must be json_schema, got {other:?}")),
        }
    }
    serde_json::from_value(Value::Object(out)).map_err(|e| format!("could not parse the request: {e}"))
}

/// `thinking.budget_tokens` as one of the model's effort levels.
fn budget_effort(budget: u64) -> &'static str {
    match budget {
        0..4096 => "low",
        4096..16384 => "high",
        _ => "xhigh",
    }
}

/// A system prompt: a string, or text blocks joined with a blank line.
fn system_text(v: Option<&Value>) -> Result<String, String> {
    match v {
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Array(blocks)) => Ok(blocks.iter().map(|x| text_of(x, "system")).collect::<Result<Vec<_>, _>>()?.join("\n\n")),
        other => Err(format!("system must be a string or an array of text blocks, got {other:?}")),
    }
}

fn text_of(block: &Value, what: &str) -> Result<String, String> {
    match (block.get("type").and_then(Value::as_str), block.get("text").and_then(Value::as_str)) {
        (Some("text"), Some(t)) => Ok(t.to_string()),
        _ => Err(format!("{what} blocks must be text blocks, got {block}")),
    }
}

/// An image block's source as a URL the media layer fetches: a data URL
/// for `base64`, the URL itself for `url`.
fn image_part(block: &Value) -> Result<Value, String> {
    let src = block.get("source").ok_or("an image block needs a source")?;
    let url = match src.get("type").and_then(Value::as_str) {
        Some("base64") => {
            let mt = src.get("media_type").and_then(Value::as_str).ok_or("a base64 image source needs a media_type")?;
            let data = src.get("data").and_then(Value::as_str).ok_or("a base64 image source needs data")?;
            format!("data:{mt};base64,{data}")
        }
        Some("url") => src.get("url").and_then(Value::as_str).ok_or("a url image source needs a url")?.to_string(),
        other => return Err(format!("image source type {other:?} is not supported (base64 or url)")),
    };
    Ok(json!({"type": "image_url", "image_url": {"url": url}}))
}

/// A block of user content (or of a tool result) as a chat content part.
/// A `tool_reference` (tool search) becomes the deferred tool's definition,
/// in the tools block's own encoding.
fn user_part(block: &Value, deferred: &Map<String, Value>) -> Result<Value, String> {
    match block.get("type").and_then(Value::as_str) {
        Some("text") => Ok(json!({"type": "text", "text": text_of(block, "text")?})),
        Some("tool_reference") => {
            let name = block.get("tool_name").and_then(Value::as_str).ok_or("a tool_reference needs a tool_name")?;
            let def = deferred.get(name).ok_or(format!("tool_reference {name:?} names no deferred tool"))?;
            Ok(json!({"type": "text", "text": format!("<function>{}</function>\n", json!({"type": "function", "function": def}))}))
        }
        Some("image") => image_part(block),
        Some("document") => Err("document blocks are not supported; send the document's text as a text block".into()),
        other => Err(format!("content block type {other:?} is not supported here")),
    }
}

/// A user message: its text and images, and each `tool_result` as a tool
/// message, in the order they come.
fn user_message(content: Option<&Value>, out: &mut Vec<Value>, deferred: &Map<String, Value>) -> Result<(), String> {
    let blocks = match content {
        Some(Value::String(s)) => {
            out.push(json!({"role": "user", "content": s}));
            return Ok(());
        }
        Some(Value::Array(blocks)) => blocks,
        other => return Err(format!("a message's content must be a string or an array of blocks, got {other:?}")),
    };
    let mut parts = Vec::new();
    for block in blocks {
        if block.get("type").and_then(Value::as_str) != Some("tool_result") {
            parts.push(user_part(block, deferred)?);
            continue;
        }
        if !parts.is_empty() {
            out.push(json!({"role": "user", "content": std::mem::take(&mut parts)}));
        }
        let id = block.get("tool_use_id").and_then(Value::as_str).ok_or("a tool_result block needs a tool_use_id")?;
        let content = match block.get("content") {
            None | Some(Value::Null) => json!(""),
            Some(Value::String(s)) => json!(s),
            Some(Value::Array(items)) => Value::Array(items.iter().map(|x| user_part(x, deferred)).collect::<Result<_, _>>()?),
            Some(other) => return Err(format!("tool_result content must be a string or blocks, got {other}")),
        };
        out.push(json!({"role": "tool", "tool_call_id": id, "content": content}));
    }
    if !parts.is_empty() {
        out.push(json!({"role": "user", "content": parts}));
    }
    Ok(())
}

/// An assistant message: text, reasoning (`thinking` blocks) and tool calls
/// (`tool_use` blocks).
fn assistant_message(content: Option<&Value>) -> Result<Value, String> {
    let blocks = match content {
        Some(Value::String(s)) => return Ok(json!({"role": "assistant", "content": s})),
        Some(Value::Array(blocks)) => blocks,
        other => return Err(format!("a message's content must be a string or an array of blocks, got {other:?}")),
    };
    let (mut text, mut reasoning, mut calls) = (String::new(), String::new(), Vec::new());
    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => text.push_str(&text_of(block, "text")?),
            Some("thinking") => reasoning.push_str(block.get("thinking").and_then(Value::as_str).unwrap_or_default()),
            Some("redacted_thinking") => {}
            Some("tool_use") => {
                let id = block.get("id").and_then(Value::as_str).ok_or("a tool_use block needs an id")?;
                let name = block.get("name").and_then(Value::as_str).ok_or("a tool_use block needs a name")?;
                let input = block.get("input").cloned().unwrap_or(json!({}));
                calls.push(json!({"id": id, "type": "function", "function": {"name": name, "arguments": input}}));
            }
            other => return Err(format!("assistant content block type {other:?} is not supported")),
        }
    }
    let mut m = json!({"role": "assistant", "content": text});
    if !reasoning.is_empty() {
        m["reasoning_content"] = json!(reasoning);
    }
    if !calls.is_empty() {
        m["tool_calls"] = Value::Array(calls);
    }
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_conversation_maps_to_chat_messages() {
        let body = json!({
            "model": "claude-anything",
            "max_tokens": 100,
            "system": [{"type": "text", "text": "a"}, {"type": "text", "text": "b", "cache_control": {"type": "ephemeral"}}],
            "stop_sequences": ["END"],
            "thinking": {"type": "enabled", "budget_tokens": 2000},
            "tools": [{"name": "get", "description": "d", "input_schema": {"type": "object", "properties": {"x": {"type": "string"}}}}],
            "tool_choice": {"type": "any", "disable_parallel_tool_use": true},
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "look"},
                                             {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"}}]},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "hmm", "signature": "s"},
                                                  {"type": "text", "text": "calling"},
                                                  {"type": "tool_use", "id": "t1", "name": "get", "input": {"x": "1"}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "42"},
                                             {"type": "text", "text": "and?"}]},
            ],
        });
        let c = to_chat(&body, true).unwrap();
        assert_eq!(c.messages[0], json!({"role": "system", "content": "a\n\nb"}));
        assert_eq!(c.messages[1]["content"][1]["image_url"]["url"], "data:image/png;base64,AAAA");
        assert_eq!(c.messages[2]["reasoning_content"], "hmm");
        assert_eq!(c.messages[2]["tool_calls"][0]["function"]["arguments"], json!({"x": "1"}));
        assert_eq!(c.messages[3], json!({"role": "tool", "tool_call_id": "t1", "content": "42"}));
        assert_eq!(c.messages[4]["role"], "user");
        assert_eq!(c.max_tokens, Some(100));
        assert_eq!(c.stop, Some(json!(["END"])));
        assert_eq!(c.reasoning_effort.as_deref(), Some("low"));
        assert_eq!(c.tool_choice, Some(json!("required")));
        assert_eq!(c.parallel_tool_calls, Some(false));
        assert_eq!(c.tools.as_ref().unwrap()[0]["function"]["parameters"]["properties"]["x"]["type"], "string");
    }

    #[test]
    fn refusals() {
        let base = |extra: Value| {
            let mut b = json!({"model": "m", "max_tokens": 10, "messages": [{"role": "user", "content": "hi"}]});
            for (k, v) in extra.as_object().unwrap() {
                b[k] = v.clone();
            }
            to_chat(&b, true)
        };
        assert!(base(json!({})).is_ok());
        assert!(to_chat(&json!({"messages": [{"role": "user", "content": "hi"}]}), true).is_err(), "max_tokens is required");
        assert!(to_chat(&json!({"messages": [{"role": "user", "content": "hi"}]}), false).is_ok(), "count_tokens needs none");
        assert!(base(json!({"tools": [{"type": "web_search_20250305", "name": "web_search"}]})).is_err());
        assert!(base(json!({"messages": [{"role": "user", "content": [{"type": "document", "source": {}}]}]})).is_err());
        assert!(base(json!({"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "{"}]})).is_err());
        assert!(base(json!({"messages": [{"role": "tool", "content": "a"}]})).is_err());
        let c = base(json!({"messages": [{"role": "user", "content": "a"}, {"role": "system", "content": [{"type": "text", "text": "env"}]},
                                         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t",
                                          "content": [{"type": "tool_reference", "tool_name": "Later"}]}]}],
                            "tools": [{"name": "Now", "input_schema": {}}, {"name": "Later", "input_schema": {}, "defer_loading": true}]}))
        .unwrap();
        assert_eq!(c.messages[1], json!({"role": "system", "content": "env"}));
        assert_eq!(c.tools.as_ref().unwrap().len(), 1, "a deferred tool is not in the tools block");
        assert!(c.messages[2]["content"][0]["text"].as_str().unwrap().contains("\"name\":\"Later\""));
        assert!(base(json!({"thinking": {"type": "sometimes"}})).is_err());
        assert_eq!(base(json!({"thinking": {"type": "disabled"}})).unwrap().reasoning_effort.as_deref(), Some("off"));
        assert_eq!(base(json!({"thinking": {"type": "enabled", "budget_tokens": 31999}})).unwrap().reasoning_effort.as_deref(), Some("xhigh"));
        assert_eq!(base(json!({"thinking": {"type": "adaptive"}})).unwrap().enable_thinking, Some(true));
        assert_eq!(
            base(json!({"thinking": {"type": "enabled", "budget_tokens": 1024}, "output_config": {"effort": "max"}})).unwrap().reasoning_effort.as_deref(),
            Some("max")
        );
    }

    #[test]
    fn errors_take_anthropics_shape() {
        let r = error_shape(error(429, "rate_limit_exceeded", "busy").with_header("Retry-After", "1"));
        let v: Value = serde_json::from_slice(&r.body).unwrap();
        assert_eq!(v, json!({"type": "error", "error": {"type": "rate_limit_error", "message": "busy"}}));
        assert!(r.headers.iter().any(|(k, v)| k == "Retry-After" && v == "1"));
        assert_eq!(r.headers.iter().filter(|(k, _)| k.eq_ignore_ascii_case("content-type")).count(), 1);
    }
}
