//! Mistral v15 (Tekken) chat encoding and response parsing protocol.
//!
//! Mirrors `mistral_common==2.0.0rc1`'s `InstructTokenizerV15` and the v15
//! request normalizer: every data piece is encoded separately with the
//! ordinary Tekken BPE, control tokens are inserted as ids, tools and model
//! settings live on the first user message, and the model settings JSON is
//! written with CPython's `json.dumps` formatting.


use serde_json::{Map, Value};

use crate::bpe::CoreBpe;
use crate::error::{chat_err, Result, TokenizerError};
use crate::json::py_dumps;
use crate::vocab::{
    MISTRAL_ARGS, MISTRAL_BOS, MISTRAL_CALL_ID, MISTRAL_EOS, MISTRAL_IMG, MISTRAL_INST_C,
    MISTRAL_INST_O, MISTRAL_SETTINGS_C, MISTRAL_SETTINGS_O, MISTRAL_SYSTEM_C, MISTRAL_SYSTEM_O,
    MISTRAL_THINK_C, MISTRAL_THINK_O, MISTRAL_TOOLS_C, MISTRAL_TOOLS_O, MISTRAL_TOOL_CALLS,
    MISTRAL_TOOL_RESULTS_C, MISTRAL_TOOL_RESULTS_O,
};

use super::{
    dt, reasoning_to_text, require_special, sp, value_to_key, ChatEncoder, ChatOptions, Message,
    ParsedResponse, ParsedToolCall, ReasoningEffort, Segment,
};

/// The model's three reasoning-effort levels; reasoning cannot be turned off,
/// so `off` becomes the lowest level and the other unsupported levels fold
/// onto the nearest supported one.
fn effort_str(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::XHigh => "max",
        ReasoningEffort::High | ReasoningEffort::Medium => "high",
        ReasoningEffort::Low | ReasoningEffort::Minimal | ReasoningEffort::Off => "low",
    }
}

#[derive(Clone, Debug)]
enum Chunk {
    Text(String),
    Think { text: String, closed: bool },
    Image,
}

#[derive(Clone, Debug)]
enum AggContent {
    Text(String),
    Chunks(Vec<Chunk>),
}

impl AggContent {
    fn is_empty(&self) -> bool {
        match self {
            AggContent::Text(s) => s.is_empty(),
            AggContent::Chunks(c) => c.is_empty(),
        }
    }
}

#[derive(Clone, Debug)]
struct NormToolCall {
    name: String,
    arguments: Value,
    id: Option<String>,
}

impl NormToolCall {
    fn id_key(&self) -> String {
        self.id.clone().unwrap_or_else(|| "null".to_string())
    }
}

#[derive(Clone, Debug)]
enum NMsg {
    System { content: AggContent },
    User { content: AggContent },
    Assistant { content: AggContent, tool_calls: Vec<NormToolCall> },
    Tool { content: AggContent },
}

fn audio_err<T>() -> Result<T> {
    chat_err("Mistral audio content is not supported")
}

fn convert_content(content: Option<&Value>, role: &str) -> Result<Vec<Chunk>> {
    let Some(content) = content.filter(|v| !v.is_null()) else {
        return match role {
            "assistant" => Ok(Vec::new()),
            _ => chat_err(format!("{role} message content must be a string or an array")),
        };
    };
    match content {
        Value::String(s) => Ok(vec![Chunk::Text(s.clone())]),
        Value::Array(parts) => {
            let mut chunks = Vec::with_capacity(parts.len());
            for part in parts {
                let Some(obj) = part.as_object() else {
                    return chat_err(format!(
                        "content chunk must be a mapping, got {part}"
                    ));
                };
                let kind = obj
                    .get("type")
                    .and_then(Value::as_str)
                    .ok_or_else(|| TokenizerError::Chat(
                        "Content chunk must have a type field.".to_string(),
                    ))?;
                match kind {
                    "text" => {
                        let text = obj
                            .get("text")
                            .and_then(Value::as_str)
                            .ok_or_else(|| TokenizerError::Chat(
                                "text chunk needs a string \"text\" field".to_string(),
                            ))?;
                        chunks.push(Chunk::Text(text.to_string()));
                    }
                    "thinking" => {
                        if role != "assistant" {
                            return chat_err(
                                "thinking chunks are only allowed in assistant messages",
                            );
                        }
                        let text = obj
                            .get("thinking")
                            .and_then(Value::as_str)
                            .ok_or_else(|| TokenizerError::Chat(
                                "thinking chunk needs a string \"thinking\" field".to_string(),
                            ))?;
                        let closed = match obj.get("closed") {
                            None | Some(Value::Null) => true,
                            Some(Value::Bool(b)) => *b,
                            Some(other) => {
                                return chat_err(format!(
                                    "thinking chunk \"closed\" must be a boolean, got {other}"
                                ))
                            }
                        };
                        chunks.push(Chunk::Think { text: text.to_string(), closed });
                    }
                    "image" | "image_url" | "input_image" => {
                        if role != "user" && role != "tool" {
                            return chat_err(format!(
                                "image chunks are only allowed in user and tool messages, got {role}"
                            ));
                        }
                        chunks.push(Chunk::Image);
                    }
                    "input_audio" | "audio" | "audio_url" => return audio_err(),
                    other => {
                        return chat_err(format!("Unknown content chunk type: {other}"));
                    }
                }
            }
            Ok(chunks)
        }
        other => chat_err(format!("Unknown content type: {other}")),
    }
}

/// The v15 normalizer's `_aggregate_content_chunks_impl` for V15
/// (`chunk_join_str = ""`, `msg_join_str = "\n\n"`).
fn aggregate_content(groups: &[Vec<Chunk>]) -> AggContent {
    let mut all: Vec<Chunk> = Vec::new();
    let mut text = String::new();
    for chunks in groups {
        let mut needs_new_msg_sep = !text.is_empty();
        for chunk in chunks {
            match chunk {
                Chunk::Text(t) => {
                    if t.is_empty() {
                        continue;
                    }
                    if !text.is_empty() && needs_new_msg_sep {
                        text.push_str("\n\n");
                    }
                    text.push_str(t);
                    needs_new_msg_sep = false;
                }
                Chunk::Think { text: t, closed } => {
                    if !text.is_empty() {
                        all.push(Chunk::Text(std::mem::take(&mut text)));
                    }
                    all.push(Chunk::Think { text: t.clone(), closed: *closed });
                }
                Chunk::Image => {
                    if !text.is_empty() {
                        all.push(Chunk::Text(std::mem::take(&mut text)));
                    }
                    all.push(Chunk::Image);
                }
            }
        }
    }
    if all.is_empty() {
        AggContent::Text(text)
    } else {
        if !text.is_empty() {
            all.push(Chunk::Text(text));
        }
        AggContent::Chunks(all)
    }
}

fn prepare_value(v: &Value) -> Result<Value> {
    match v {
        Value::String(s) => {
            let normalized = if s.is_empty() {
                "{}".to_string()
            } else {
                match serde_json::from_str::<Value>(s) {
                    Ok(parsed) => py_dumps(&parsed),
                    Err(_) => s.clone(),
                }
            };
            match serde_json::from_str::<Value>(&normalized) {
                Ok(parsed) => Ok(parsed),
                Err(_) => Ok(Value::String(normalized)),
            }
        }
        Value::Object(map) => Ok(Value::Object(map.clone())),
        Value::Null => Ok(Value::Object(Map::new())),
        other => chat_err(format!(
            "tool call arguments must be a JSON object or string, got {other}"
        )),
    }
}

fn normalize_tool_call(tc: &Value) -> Result<NormToolCall> {
    let Some(obj) = tc.as_object() else {
        return chat_err(format!("tool call must be an object, got {tc}"));
    };
    let f = match obj.get("function") {
        Some(Value::Object(f)) => f,
        Some(other) => {
            return chat_err(format!("tool call function must be an object, got {other}"));
        }
        None => obj,
    };
    let name = f
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| TokenizerError::Chat("tool call function name must be a string".to_string()))?
        .to_string();
    let arguments = match f.get("arguments") {
        None => Value::Object(Map::new()),
        Some(v) => prepare_value(v)?,
    };
    let id = match obj.get("id") {
        Some(Value::String(s)) if !s.is_empty() && s != "null" => Some(s.clone()),
        _ => None,
    };
    Ok(NormToolCall { name, arguments, id })
}

fn tool_result_key(m: &Message) -> String {
    match &m.tool_call_id {
        Some(Value::String(s)) if !s.is_empty() => s.clone(),
        Some(Value::Null) | Some(Value::String(_)) | None => "null".to_string(),
        Some(other) => value_to_key(other),
    }
}

/// `_maybe_put_image_first`: a trailing image after only text chunks moves to
/// the front (`force_img_first=True` for user and tool messages).
fn put_image_first(content: &mut AggContent) {
    if let AggContent::Chunks(chunks) = content {
        if chunks.len() >= 2
            && matches!(chunks.last(), Some(Chunk::Image))
            && chunks[..chunks.len() - 1].iter().all(|c| matches!(c, Chunk::Text(_)))
        {
            let image = chunks.pop().expect("checked non-empty");
            chunks.insert(0, image);
        }
    }
}

/// The order the messages are written in: a run of tool results follows the order of
/// the calls it answers (unknown ids last, ties in request order), the rest keeps its place.
pub(crate) fn message_order(messages: &[Message]) -> Result<Vec<usize>> {
    let mut out: Vec<usize> = Vec::with_capacity(messages.len());
    let mut latest_ids: Vec<String> = Vec::new();
    for run in messages.chunk_by(|a, b| a.role == b.role) {
        let start = out.len();
        out.extend(start..start + run.len());
        match run[0].role.as_str() {
            "assistant" => {
                latest_ids.clear();
                for tc in run.iter().flat_map(|m| m.tool_calls.iter().flatten()) {
                    latest_ids.push(normalize_tool_call(tc)?.id_key());
                }
            }
            "tool" => {
                out[start..].sort_by_key(|&i| {
                    let key = tool_result_key(&messages[i]);
                    latest_ids.iter().rposition(|id| *id == key).unwrap_or(usize::MAX)
                });
                latest_ids.clear();
            }
            _ => {}
        }
    }
    Ok(out)
}

fn normalize_messages(messages: &[Message]) -> Result<Vec<NMsg>> {
    let order = message_order(messages)?;
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < messages.len() {
        let role = messages[i].role.as_str();
        let mut j = i + 1;
        while j < messages.len() && messages[j].role == role {
            j += 1;
        }
        let group = &messages[i..j];
        match role {
            "system" => {
                for m in group {
                    let chunks = convert_content(m.content.as_ref(), "system")?;
                    out.push(NMsg::System { content: aggregate_content(&[chunks]) });
                }
            }
            "user" => {
                let mut groups = Vec::with_capacity(group.len());
                for m in group {
                    groups.push(convert_content(m.content.as_ref(), "user")?);
                }
                let mut content = aggregate_content(&groups);
                put_image_first(&mut content);
                out.push(NMsg::User { content });
            }
            "assistant" => {
                let mut groups = Vec::with_capacity(group.len());
                let mut tool_calls = Vec::new();
                for m in group {
                    let mut chunks = convert_content(m.content.as_ref(), "assistant")?;
                    let has_think = chunks.iter().any(|c| matches!(c, Chunk::Think { .. }));
                    let reasoning = reasoning_to_text(m.reasoning_content.as_ref());
                    if !reasoning.is_empty() {
                        if has_think {
                            return chat_err(
                                "Message cannot have both thinking chunks in `content` and a \
                                 top-level `reasoning` or `reasoning_content` field.",
                            );
                        }
                        chunks.insert(
                            0,
                            Chunk::Think { text: reasoning, closed: true },
                        );
                    }
                    groups.push(chunks);
                    for tc in m.tool_calls.iter().flatten() {
                        tool_calls.push(normalize_tool_call(tc)?);
                    }
                }
                let content = aggregate_content(&groups);
                if content.is_empty() && tool_calls.is_empty() {
                    return chat_err(
                        "Assistant message must have either content or tool_calls, but not none.",
                    );
                }
                out.push(NMsg::Assistant { content, tool_calls });
            }
            "tool" => {
                for &k in &order[i..j] {
                    let chunks = convert_content(messages[k].content.as_ref(), "tool")?;
                    let mut content = aggregate_content(&[chunks]);
                    put_image_first(&mut content);
                    out.push(NMsg::Tool { content });
                }
            }
            other => {
                return chat_err(format!("unsupported message role: {other:?}"));
            }
        }
        i = j;
    }
    Ok(out)
}

fn normalize_tools(tools: Option<&[Value]>) -> Result<Vec<Value>> {
    let Some(tools) = tools else {
        return Ok(Vec::new());
    };
    let mut out = Vec::with_capacity(tools.len());
    for t in tools {
        let Some(obj) = t.as_object() else {
            return chat_err(format!("unsupported tool spec: {t}"));
        };
        if let Some(ty) = obj.get("type") {
            if ty != &Value::String("function".to_string()) && !ty.is_null() {
                return chat_err(format!("unsupported tool type: {ty}"));
            }
        }
        let f = obj
            .get("function")
            .and_then(Value::as_object)
            .ok_or_else(|| TokenizerError::Chat(format!("tool function must be an object: {t}")))?;
        let name = f
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| TokenizerError::Chat("tool function name must be a string".to_string()))?;
        let description = match f.get("description") {
            None | Some(Value::Null) => String::new(),
            Some(Value::String(s)) => s.clone(),
            Some(other) => {
                return chat_err(format!("tool function description must be a string, got {other}"));
            }
        };
        let parameters = match f.get("parameters") {
            None | Some(Value::Null) => Value::Object(Map::new()),
            Some(v @ Value::Object(_)) => v.clone(),
            Some(other) => {
                return chat_err(format!("tool function parameters must be an object, got {other}"));
            }
        };
        let mut fn_map = Map::new();
        fn_map.insert("name".to_string(), Value::String(name.to_string()));
        fn_map.insert("description".to_string(), Value::String(description));
        fn_map.insert("parameters".to_string(), parameters);
        let mut tool = Map::new();
        tool.insert("type".to_string(), Value::String("function".to_string()));
        tool.insert("function".to_string(), Value::Object(fn_map));
        out.push(Value::Object(tool));
    }
    Ok(out)
}

fn settings_json(effort: ReasoningEffort) -> String {
    let mut map = Map::new();
    map.insert(
        "reasoning_effort".to_string(),
        Value::String(effort_str(effort).to_string()),
    );
    py_dumps(&Value::Object(map))
}

fn emit_plain_content(
    segs: &mut Vec<Segment>,
    content: &AggContent,
    tag: &str,
    trainable: bool,
) -> Result<()> {
    match content {
        AggContent::Text(s) => dt(segs, s, tag, trainable),
        AggContent::Chunks(chunks) => {
            for chunk in chunks {
                match chunk {
                    Chunk::Text(s) => dt(segs, s, tag, trainable),
                    Chunk::Image => sp(segs, MISTRAL_IMG, &format!("{tag}/image"), trainable),
                    Chunk::Think { .. } => {
                        return chat_err("thinking chunks are only allowed in assistant messages")
                    }
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn encode(messages: &[Message], opts: &ChatOptions) -> Result<Vec<Segment>> {
    let effort = ChatEncoder::normalize_thinking_controls(
        opts.enable_thinking,
        opts.reasoning_effort,
    )?;
    let preserve_thinking = opts.preserve_thinking.unwrap_or(true);
    let msgs = ChatEncoder::normalize_messages_basic(messages, preserve_thinking)?;
    let norm = normalize_messages(&msgs)?;
    let tools = normalize_tools(opts.tools.as_deref())?;
    let tools_json = if tools.is_empty() {
        None
    } else {
        Some(py_dumps(&Value::Array(tools)))
    };
    let settings = settings_json(effort);

    let mut segs = Vec::new();
    sp(&mut segs, MISTRAL_BOS, "bos", false);
    let mut first_user = true;
    for msg in &norm {
        match msg {
            NMsg::System { content } => {
                sp(&mut segs, MISTRAL_SYSTEM_O, "sys/role", false);
                emit_plain_content(&mut segs, content, "sys/content", false)?;
                sp(&mut segs, MISTRAL_SYSTEM_C, "sys/role", false);
            }
            NMsg::User { content } => {
                if first_user {
                    if let Some(json) = &tools_json {
                        sp(&mut segs, MISTRAL_TOOLS_O, "user/tools", false);
                        dt(&mut segs, json, "user/tools", false);
                        sp(&mut segs, MISTRAL_TOOLS_C, "user/tools", false);
                    }
                    sp(&mut segs, MISTRAL_SETTINGS_O, "user/settings", false);
                    dt(&mut segs, &settings, "user/settings", false);
                    sp(&mut segs, MISTRAL_SETTINGS_C, "user/settings", false);
                    first_user = false;
                }
                sp(&mut segs, MISTRAL_INST_O, "user/role", false);
                emit_plain_content(&mut segs, content, "user/content", false)?;
                sp(&mut segs, MISTRAL_INST_C, "user/role", false);
            }
            NMsg::Assistant { content, tool_calls } => {
                match content {
                    AggContent::Text(s) => dt(&mut segs, s, "asst/content", true),
                    AggContent::Chunks(chunks) => {
                        for chunk in chunks {
                            match chunk {
                                Chunk::Text(s) => dt(&mut segs, s, "asst/content", true),
                                Chunk::Think { text, closed } => {
                                    sp(&mut segs, MISTRAL_THINK_O, "asst/think", true);
                                    dt(&mut segs, text, "asst/think", true);
                                    if *closed {
                                        sp(&mut segs, MISTRAL_THINK_C, "asst/think", true);
                                    }
                                }
                                Chunk::Image => {
                                    return chat_err("image chunks are only allowed in user and tool messages")
                                }
                            }
                        }
                    }
                }
                for tc in tool_calls {
                    sp(&mut segs, MISTRAL_TOOL_CALLS, "asst/tc", true);
                    dt(&mut segs, &tc.name, "asst/tc", true);
                    sp(&mut segs, MISTRAL_ARGS, "asst/tc", true);
                    dt(&mut segs, &py_dumps(&tc.arguments), "asst/tc", true);
                }
                sp(&mut segs, MISTRAL_EOS, "asst/end", true);
            }
            NMsg::Tool { content } => {
                sp(&mut segs, MISTRAL_TOOL_RESULTS_O, "tool/role", false);
                emit_plain_content(&mut segs, content, "tool/content", false)?;
                sp(&mut segs, MISTRAL_TOOL_RESULTS_C, "tool/role", false);
            }
        }
    }
    Ok(segs)
}

fn decode_run(tok: &CoreBpe, ids: &mut Vec<u32>, out: &mut String) {
    if !ids.is_empty() {
        out.push_str(&tok.decode(ids));
        ids.clear();
    }
}

fn parse_tool_calls(
    tok: &CoreBpe,
    tail: &[u32],
    tool_calls: u32,
    args: u32,
    call_id_tok: Option<u32>,
) -> Result<Vec<ParsedToolCall>> {
    let mut calls = Vec::new();
    let mut pos = 0usize;
    while pos < tail.len() {
        if tail[pos] != tool_calls {
            pos += 1;
            continue;
        }
        let start = pos + 1;
        let end = tail[start..]
            .iter()
            .position(|&t| t == tool_calls)
            .map(|p| p + start)
            .unwrap_or(tail.len());
        let segment = &tail[start..end];
        let mut parsed: Option<(String, Option<String>, String)> = None;
        if let Some(args_idx) = segment.iter().position(|&t| t == args) {
            let name_end = segment[..args_idx]
                .iter()
                .position(|&t| Some(t) == call_id_tok)
                .unwrap_or(args_idx);
            let name = tok.decode(&segment[..name_end]);
            let id = call_id_tok.and_then(|cid| {
                segment[..args_idx]
                    .iter()
                    .position(|&t| t == cid)
                    .map(|ci| tok.decode(&segment[ci + 1..args_idx]))
            });
            parsed = Some((name, id, tok.decode(&segment[args_idx + 1..])));
        } else {
            // A call may also be written `name{args}` with no `[ARGS]`.
            let whole = tok.decode(segment);
            if let Some(pos) = whole.find('{') {
                parsed = Some((whole[..pos].to_string(), None, whole[pos..].to_string()));
            }
        }
        let Some((name, id, args_text)) = parsed else {
            return chat_err("a tool call without arguments");
        };
        let mut stream = serde_json::Deserializer::from_str(args_text.trim()).into_iter::<Value>();
        let Some(Ok(Value::Object(arguments))) = stream.next() else {
            return chat_err(format!("the arguments of tool call {name:?} are not a JSON object"));
        };
        calls.push(ParsedToolCall {
            id: id.filter(|s| !s.is_empty()),
            name,
            arguments,
            raw_arguments: Vec::new(),
        });
        pos = end;
    }
    Ok(calls)
}

/// Decode Mistral v13+/v15 generated output: `[THINK]...[/THINK]` reasoning,
/// plain content, and one or more `[TOOL_CALLS]name[CALL_ID]id[ARGS]{json}`
/// calls.  A call that is cut off or malformed is an error: the caller then keeps
/// the raw text.
pub(crate) fn parse_response_ids(tok: &CoreBpe, ids: &[u32]) -> Result<ParsedResponse> {
    let think_o = require_special(tok, MISTRAL_THINK_O)?;
    let think_c = require_special(tok, MISTRAL_THINK_C)?;
    let tool_calls = require_special(tok, MISTRAL_TOOL_CALLS)?;
    let args = require_special(tok, MISTRAL_ARGS)?;
    let call_id_tok = tok.special_id(MISTRAL_CALL_ID);
    let eos = tok.special_id(MISTRAL_EOS);

    let stop_at = ids
        .iter()
        .position(|&t| Some(t) == eos)
        .unwrap_or(ids.len());
    let ids = &ids[..stop_at];

    let first_tool = ids.iter().position(|&t| t == tool_calls);
    let head = match first_tool {
        Some(i) => &ids[..i],
        None => ids,
    };

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut saw_think = false;
    let mut in_reasoning = false;
    let mut run: Vec<u32> = Vec::new();
    for &t in head {
        if t == think_o {
            if !in_reasoning {
                decode_run(tok, &mut run, &mut content);
                in_reasoning = true;
                saw_think = true;
            }
        } else if t == think_c {
            if in_reasoning {
                decode_run(tok, &mut run, &mut reasoning);
                in_reasoning = false;
            }
        } else {
            run.push(t);
        }
    }
    if in_reasoning {
        decode_run(tok, &mut run, &mut reasoning);
    } else {
        decode_run(tok, &mut run, &mut content);
    }

    let tool_calls = match first_tool {
        Some(i) => parse_tool_calls(tok, &ids[i..], tool_calls, args, call_id_tok)?,
        None => Vec::new(),
    };

    Ok(ParsedResponse {
        reasoning_content: if saw_think { Some(reasoning) } else { None },
        content: if content.is_empty() { None } else { Some(content) },
        tool_calls,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effort_mapping_covers_the_model_levels() {
        assert_eq!(effort_str(ReasoningEffort::Low), "low");
        assert_eq!(effort_str(ReasoningEffort::Minimal), "low");
        assert_eq!(effort_str(ReasoningEffort::High), "high");
        assert_eq!(effort_str(ReasoningEffort::Medium), "high");
        assert_eq!(effort_str(ReasoningEffort::XHigh), "max");
        assert_eq!(effort_str(ReasoningEffort::Off), "low");
    }

    #[test]
    fn image_content_renders_one_placeholder_and_reorders_a_trailing_image() {
        let image = serde_json::json!({"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}});
        let msg = Message::from_value(&serde_json::json!({
            "role": "user",
            "content": [{"type": "text", "text": "look"}, image]
        }))
        .unwrap();
        let segs = encode(&[msg], &ChatOptions::new()).unwrap();
        let rendered: String = segs.iter().map(|s| s.text.as_str()).collect();
        assert!(rendered.contains("[INST][IMG]look[/INST]"), "{rendered}");
        // Image content in an assistant message is refused.
        let bad = Message::from_value(&serde_json::json!({
            "role": "assistant",
            "content": [image]
        }))
        .unwrap();
        assert!(encode(&[bad], &ChatOptions::new()).is_err());
    }

    #[test]
    fn tool_results_are_written_in_call_order() {
        let msgs: Vec<Message> = [
            serde_json::json!({"role": "user", "content": "go"}),
            serde_json::json!({"role": "assistant", "content": null, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}),
            serde_json::json!({"role": "tool", "tool_call_id": "x", "content": "other"}),
            serde_json::json!({"role": "tool", "tool_call_id": "b", "content": "second"}),
            serde_json::json!({"role": "tool", "tool_call_id": "a", "content": "first"}),
        ]
        .iter()
        .map(|m| Message::from_value(m).unwrap())
        .collect();
        assert_eq!(message_order(&msgs).unwrap(), [0, 1, 4, 3, 2]);
        let rendered: String =
            encode(&msgs, &ChatOptions::new()).unwrap().iter().map(|s| s.text.as_str()).collect();
        let at = |t: &str| rendered.find(t).unwrap();
        assert!(at("first") < at("second") && at("second") < at("other"), "{rendered}");
    }

    #[test]
    fn prepare_tool_arguments_matches_mistral_common() {
        assert_eq!(
            py_dumps(&prepare_value(&Value::String("".into())).unwrap()),
            "{}"
        );
        assert_eq!(
            py_dumps(&prepare_value(&Value::String("not json".into())).unwrap()),
            "\"not json\""
        );
        assert_eq!(
            py_dumps(
                &prepare_value(&serde_json::json!({"a": 1, "b": "é"})).unwrap()
            ),
            r#"{"a": 1, "b": "é"}"#
        );
        assert!(prepare_value(&serde_json::json!([1, 2])).is_err());
    }
}
