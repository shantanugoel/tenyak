//! Inkling-2-Mini chat encoding and response parsing protocol.
//!
//! Mirrors `models/inkling-2-mini/chat_template.jinja` and the
//! `response_template` in `models/inkling-2-mini/tokenizer_config.json`.

use serde_json::{Map, Value};

use crate::bpe::CoreBpe;
use crate::error::{chat_err, Result, TokenizerError};
use crate::json::py_dumps_compact;
use crate::vocab::{
    CONTENT_IMAGE, CONTENT_INVOKE_TOOL_JSON, CONTENT_INVOKE_TOOL_TEXT,
    CONTENT_MODEL_END_SAMPLING, CONTENT_TEXT, CONTENT_THINKING, CONTENT_TOOL_ERROR, CONTENT_XML,
    END_MESSAGE, INKLING_IMAGE_TOKEN, MESSAGE_MODEL, MESSAGE_SYSTEM, MESSAGE_TOOL, MESSAGE_USER,
};

use super::{
    dt, find_from, reasoning_to_text, require_special, sp, value_to_key, ChatEncoder, ChatOptions,
    Message, ParsedResponse, ParsedToolCall, ReasoningEffort, Segment, SUPPORTED_ROLES,
};

fn effort_str(effort: ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::Off => "0",
        ReasoningEffort::Minimal => "0.1",
        ReasoningEffort::Low => "0.2",
        ReasoningEffort::Medium => "0.7",
        ReasoningEffort::High => "0.9",
        ReasoningEffort::XHigh => "0.99",
    }
}

fn emit_thinking_effort(segs: &mut Vec<Segment>, effort: ReasoningEffort) {
    sp(segs, MESSAGE_SYSTEM, "sys/role", false);
    sp(segs, CONTENT_TEXT, "sys/effort", false);
    dt(
        segs,
        &format!("Thinking effort level: {}", effort_str(effort)),
        "sys/effort",
        false,
    );
    sp(segs, END_MESSAGE, "sys/effort", false);
}

fn render_tools_declare(segs: &mut Vec<Segment>, tools: &[Value]) -> Result<()> {
    let mut specs = Vec::with_capacity(tools.len());
    for tool in tools {
        let tool_obj = tool.as_object().ok_or_else(|| {
            TokenizerError::Chat(format!("unsupported tool spec: {tool}"))
        })?;
        let fn_obj = if let Some(f) = tool_obj.get("function") {
            f.as_object().ok_or_else(|| {
                TokenizerError::Chat(format!("tool.function must be an object: {tool}"))
            })?
        } else {
            tool_obj
        };
        let name = fn_obj
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| TokenizerError::Chat("tool function name must be a string".into()))?;
        let description = match fn_obj.get("description") {
            Some(Value::String(s)) if !s.is_empty() => Value::String(s.clone()),
            Some(Value::Null) | Some(Value::String(_)) | None => Value::String(String::new()),
            Some(other) => other.clone(),
        };
        let parameters = match fn_obj.get("parameters") {
            Some(Value::Object(m)) if !m.is_empty() => Value::Object(m.clone()),
            Some(Value::Null) | Some(Value::Object(_)) | None => Value::Object(Map::new()),
            Some(other) => other.clone(),
        };
        let tool_type = match tool_obj.get("type") {
            Some(Value::String(s)) if !s.is_empty() => Value::String(s.clone()),
            _ => Value::String("function".to_string()),
        };

        let mut spec = Map::new();
        spec.insert("description".to_string(), description);
        spec.insert("name".to_string(), Value::String(name.to_string()));
        spec.insert("parameters".to_string(), parameters);
        spec.insert("type".to_string(), tool_type);
        specs.push(Value::Object(spec));
    }

    let json = py_dumps_compact(&Value::Array(specs), true);
    sp(segs, MESSAGE_SYSTEM, "tools/open", false);
    dt(segs, "tool_declare", "tools/name", false);
    sp(segs, CONTENT_XML, "tools/open", false);
    dt(segs, &json, "tools/schema", false);
    sp(segs, END_MESSAGE, "tools/close", false);
    Ok(())
}

fn resolve_header_name(m: &Message, msgs: &[Message]) -> Option<String> {
    if m.role == "tool" {
        if let Some(Value::String(s)) = &m.name {
            if !s.is_empty() {
                return Some(s.clone());
            }
        }
        if let Some(cid) = &m.tool_call_id {
            if !cid.is_null() {
                let cid_key = value_to_key(cid);
                if !cid_key.is_empty() {
                    let mut resolved = String::new();
                    for prev in msgs {
                        if prev.role == "assistant" {
                            if let Some(tcs) = &prev.tool_calls {
                                for tc in tcs {
                                    let Some(obj) = tc.as_object() else {
                                        continue;
                                    };
                                    let Some(tc_id) = obj.get("id") else {
                                        continue;
                                    };
                                    if tc_id.is_null() || value_to_key(tc_id) != cid_key {
                                        continue;
                                    }
                                    let fn_name = obj
                                        .get("function")
                                        .and_then(|f| f.get("name"))
                                        .and_then(Value::as_str)
                                        .or_else(|| obj.get("name").and_then(Value::as_str));
                                    if let Some(name) = fn_name {
                                        resolved.push_str(name);
                                    }
                                }
                            }
                        }
                    }
                    if !resolved.is_empty() {
                        return Some(resolved);
                    }
                }
            }
        }
        return None;
    }
    if m.role == "assistant" {
        if let Some(Value::String(s)) = &m.name {
            if !s.is_empty() {
                return Some(s.clone());
            }
        }
    }
    None
}

fn emit_rtok(
    segs: &mut Vec<Segment>,
    emitted_role_tag: &mut bool,
    role_tok: &str,
    header_name: Option<&str>,
    role_prefix: &str,
    trainable: bool,
) {
    let tag = if !*emitted_role_tag {
        *emitted_role_tag = true;
        format!("{role_prefix}/role")
    } else {
        format!("{role_prefix}/part")
    };
    sp(segs, role_tok, &tag, trainable);
    if let Some(name) = header_name {
        if !name.is_empty() {
            dt(segs, name, &format!("{role_prefix}/name"), trainable);
        }
    }
}

fn parse_tool_call_args(arguments: Option<&Value>) -> Result<Map<String, Value>> {
    let Some(args) = arguments else {
        return Ok(Map::new());
    };
    match args {
        Value::Null => Ok(Map::new()),
        Value::Object(map) => Ok(map.clone()),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok(Map::new());
            }
            let parsed: Value = serde_json::from_str(trimmed).map_err(|e| {
                TokenizerError::Chat(format!("tool arguments not valid JSON: {s:?} ({e})"))
            })?;
            match parsed {
                Value::Object(map) => Ok(map),
                _ => chat_err("tool call arguments must be an object"),
            }
        }
        _ => chat_err("tool call arguments must be an object"),
    }
}

pub(crate) fn encode(messages: &[Message], opts: &ChatOptions) -> Result<Vec<Segment>> {
    let reasoning_effort =
        ChatEncoder::normalize_thinking_controls(opts.enable_thinking, opts.reasoning_effort)?;
    let preserve_thinking = opts.preserve_thinking.unwrap_or(true);
    let msgs = ChatEncoder::normalize_messages_basic(messages, preserve_thinking)?;

    let mut segs: Vec<Segment> = Vec::new();
    if let Some(tools) = opts.tools.as_deref() {
        if !tools.is_empty() {
            render_tools_declare(&mut segs, tools)?;
        }
    }

    let mut effort_emitted = false;
    for m in &msgs {
        let (role_tok, role_prefix) = match m.role.as_str() {
            "user" => (MESSAGE_USER, "user"),
            "assistant" => (MESSAGE_MODEL, "asst"),
            "system" => (MESSAGE_SYSTEM, "sys"),
            "tool" => (MESSAGE_TOOL, "tool"),
            other => {
                return chat_err(format!(
                    "unsupported message role: {other:?}, expected {SUPPORTED_ROLES:?}"
                ))
            }
        };

        if !effort_emitted && m.role != "system" {
            emit_thinking_effort(&mut segs, reasoning_effort);
            effort_emitted = true;
        }

        let trainable = m.role == "assistant";
        let header_name = resolve_header_name(m, &msgs);
        let mut emitted_role_tag = false;

        let reasoning_text = reasoning_to_text(m.reasoning_content.as_ref());
        let has_reasoning = m.role == "assistant" && !reasoning_text.is_empty();
        let has_tool_calls =
            m.role == "assistant" && m.tool_calls.as_ref().is_some_and(|v| !v.is_empty());

        if has_reasoning {
            emit_rtok(
                &mut segs,
                &mut emitted_role_tag,
                role_tok,
                header_name.as_deref(),
                role_prefix,
                trainable,
            );
            sp(&mut segs, CONTENT_THINKING, "asst/think", true);
            dt(&mut segs, &reasoning_text, "asst/think", true);
            sp(&mut segs, END_MESSAGE, "asst/think", true);
        }

        match &m.content {
            Some(Value::String(s))
                if !s.is_empty() || !(m.role == "assistant" && (has_tool_calls || has_reasoning)) =>
            {
                emit_rtok(
                    &mut segs,
                    &mut emitted_role_tag,
                    role_tok,
                    header_name.as_deref(),
                    role_prefix,
                    trainable,
                );
                sp(
                    &mut segs,
                    CONTENT_TEXT,
                    &format!("{role_prefix}/content"),
                    trainable,
                );
                dt(&mut segs, s, &format!("{role_prefix}/content"), trainable);
                sp(
                    &mut segs,
                    END_MESSAGE,
                    &format!("{role_prefix}/content"),
                    trainable,
                );
            }
            Some(Value::Array(parts)) if !parts.is_empty() => {
                for part in parts {
                    match part {
                        Value::String(s) => {
                            emit_rtok(
                                &mut segs,
                                &mut emitted_role_tag,
                                role_tok,
                                header_name.as_deref(),
                                role_prefix,
                                trainable,
                            );
                            sp(
                                &mut segs,
                                CONTENT_TEXT,
                                &format!("{role_prefix}/content"),
                                trainable,
                            );
                            dt(&mut segs, s, &format!("{role_prefix}/content"), trainable);
                            sp(
                                &mut segs,
                                END_MESSAGE,
                                &format!("{role_prefix}/content"),
                                trainable,
                            );
                        }
                        Value::Object(obj) => {
                            let ptype = obj.get("type").and_then(Value::as_str);
                            match ptype {
                                None | Some("text") | Some("input_text") => {
                                    let text = obj
                                        .get("text")
                                        .and_then(Value::as_str)
                                        .unwrap_or_default();
                                    emit_rtok(
                                        &mut segs,
                                        &mut emitted_role_tag,
                                        role_tok,
                                        header_name.as_deref(),
                                        role_prefix,
                                        trainable,
                                    );
                                    sp(
                                        &mut segs,
                                        CONTENT_TEXT,
                                        &format!("{role_prefix}/content"),
                                        trainable,
                                    );
                                    dt(
                                        &mut segs,
                                        text,
                                        &format!("{role_prefix}/content"),
                                        trainable,
                                    );
                                    sp(
                                        &mut segs,
                                        END_MESSAGE,
                                        &format!("{role_prefix}/content"),
                                        trainable,
                                    );
                                }
                                Some("image") | Some("input_image") | Some("image_url") => {
                                    if m.role != "user" && m.role != "tool" {
                                        return chat_err(
                                            "Image content is only supported for user and tool messages",
                                        );
                                    }
                                    emit_rtok(
                                        &mut segs,
                                        &mut emitted_role_tag,
                                        role_tok,
                                        header_name.as_deref(),
                                        role_prefix,
                                        trainable,
                                    );
                                    sp(
                                        &mut segs,
                                        CONTENT_IMAGE,
                                        &format!("{role_prefix}/image"),
                                        false,
                                    );
                                    sp(
                                        &mut segs,
                                        INKLING_IMAGE_TOKEN,
                                        &format!("{role_prefix}/image"),
                                        false,
                                    );
                                    sp(
                                        &mut segs,
                                        END_MESSAGE,
                                        &format!("{role_prefix}/image"),
                                        false,
                                    );
                                }
                                Some("audio") | Some("input_audio") | Some("audio_url") => {
                                    return chat_err("Inkling 2 does not accept audio input");
                                }
                                Some(other) => {
                                    return chat_err(format!(
                                        "Unsupported content part type: {other}"
                                    ));
                                }
                            }
                        }
                        other => {
                            return chat_err(format!("Unsupported content part type: {other}"));
                        }
                    }
                }
            }
            _ => {}
        }

        if m.role == "assistant" {
            for tc in m.tool_calls.iter().flatten() {
                let (fn_name, raw_args) = ChatEncoder::tc_fields(tc);
                let has_fn_name_str = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
                    .is_some()
                    || tc.get("name").and_then(Value::as_str).is_some();
                if !has_fn_name_str {
                    return chat_err("tool call function name must be a string");
                }
                if let Some(msg_name) = header_name.as_deref() {
                    if !msg_name.is_empty() && msg_name != fn_name {
                        return chat_err(format!(
                            "assistant name {msg_name} does not match its tool call {fn_name}"
                        ));
                    }
                }
                let args = parse_tool_call_args(raw_args)?;
                let mut entries: Vec<(&String, &Value)> = args.iter().collect();
                entries.sort_by_key(|(a, _)| *a);

                let mut payload = String::new();
                payload.push_str(r#"{"name":"#);
                payload.push_str(&py_dumps_compact(&Value::String(fn_name.clone()), false));
                payload.push_str(r#","args":{"#);
                for (i, (k, v)) in entries.into_iter().enumerate() {
                    if i > 0 {
                        payload.push(',');
                    }
                    payload.push_str(&py_dumps_compact(&Value::String(k.clone()), false));
                    payload.push(':');
                    payload.push_str(&py_dumps_compact(v, false));
                }
                payload.push_str("}}");

                emit_rtok(
                    &mut segs,
                    &mut emitted_role_tag,
                    MESSAGE_MODEL,
                    Some(&fn_name),
                    "asst",
                    true,
                );
                sp(&mut segs, CONTENT_INVOKE_TOOL_JSON, "tc/open", true);
                dt(&mut segs, &payload, "tc/body", true);
                sp(&mut segs, END_MESSAGE, "tc/close", true);
            }

            let end_tag = if !emitted_role_tag {
                "asst/role"
            } else {
                "asst/end"
            };
            sp(&mut segs, CONTENT_MODEL_END_SAMPLING, end_tag, true);
        }
    }

    if !effort_emitted {
        emit_thinking_effort(&mut segs, reasoning_effort);
    }

    // Inkling-2 generates `<|message_model|>` itself, so no trailing generation prompt is emitted.
    Ok(segs)
}

/// Parse an Inkling-2-Mini assistant response matching `response_template` in
/// `tokenizer_config.json`.
pub(crate) fn parse_response_ids(tok: &CoreBpe, ids: &[u32]) -> Result<ParsedResponse> {
    let message_model = require_special(tok, MESSAGE_MODEL)?;
    let content_thinking = require_special(tok, CONTENT_THINKING)?;
    let content_text = require_special(tok, CONTENT_TEXT)?;
    let content_tool_error = require_special(tok, CONTENT_TOOL_ERROR)?;
    let content_invoke_tool_text = require_special(tok, CONTENT_INVOKE_TOOL_TEXT)?;
    let content_invoke_tool_json = require_special(tok, CONTENT_INVOKE_TOOL_JSON)?;
    let end_message = require_special(tok, END_MESSAGE)?;
    let end_sampling = require_special(tok, CONTENT_MODEL_END_SAMPLING)?;
    let end_of_text = tok.special_id("<|endoftext|>");

    let end_pos = ids
        .iter()
        .position(|&id| id == end_sampling || end_of_text == Some(id))
        .unwrap_or(ids.len());
    let ids = &ids[..end_pos];

    let is_content_open = |id: u32| -> bool {
        id == content_thinking
            || id == content_text
            || id == content_tool_error
            || id == content_invoke_tool_text
            || id == content_invoke_tool_json
    };

    let mut saw_reasoning = false;
    let mut reasoning_buf = String::new();
    let mut saw_content = false;
    let mut content_buf = String::new();
    let mut tool_calls = Vec::new();

    let mut pos = 0usize;
    while pos < ids.len() {
        if ids[pos] == message_model {
            pos += 1;
            while pos < ids.len()
                && !is_content_open(ids[pos])
                && ids[pos] != message_model
                && ids[pos] != end_message
            {
                pos += 1;
            }
            if pos >= ids.len() {
                break;
            }
        }

        let kind = ids[pos];
        if !is_content_open(kind) {
            return chat_err(format!(
                "unexpected token ID {kind} while parsing Inkling2 assistant response"
            ));
        }

        let body_start = pos + 1;
        let Some(close) = find_from(ids, end_message, body_start) else {
            let body = &ids[body_start..];
            if kind == content_thinking {
                saw_reasoning = true;
                reasoning_buf.push_str(&tok.decode(body));
            } else if kind == content_text
                || kind == content_tool_error
                || kind == content_invoke_tool_text
            {
                saw_content = true;
                content_buf.push_str(&tok.decode(body));
            }
            break;
        };
        let body = &ids[body_start..close];

        if kind == content_thinking {
            saw_reasoning = true;
            reasoning_buf.push_str(&tok.decode(body));
        } else if kind == content_text
            || kind == content_tool_error
            || kind == content_invoke_tool_text
        {
            saw_content = true;
            content_buf.push_str(&tok.decode(body));
        } else if kind == content_invoke_tool_json {
            let raw_json = tok.decode(body);
            let val: Value = serde_json::from_str(&raw_json).map_err(|e| {
                TokenizerError::Chat(format!("invalid tool-call JSON {raw_json:?}: {e}"))
            })?;
            let obj = val.as_object().ok_or_else(|| {
                TokenizerError::Chat("tool-call JSON must be an object".into())
            })?;
            let name = obj
                .get("name")
                .and_then(Value::as_str)
                .ok_or_else(|| {
                    TokenizerError::Chat("tool-call JSON missing string \"name\"".into())
                })?
                .to_string();
            let arguments = match obj.get("args") {
                Some(Value::Object(m)) => m.clone(),
                Some(Value::Null) | None => Map::new(),
                Some(other) => {
                    return chat_err(format!("tool-call JSON \"args\" must be an object, got {other}"));
                }
            };
            tool_calls.push(ParsedToolCall {
                name,
                arguments,
                raw_arguments: Vec::new(),
            });
        }

        pos = close + 1;
    }

    Ok(ParsedResponse {
        reasoning_content: if saw_reasoning {
            Some(reasoning_buf)
        } else {
            None
        },
        content: if saw_content { Some(content_buf) } else { None },
        tool_calls,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::bpe::O200K_PAT_STR;

    fn test_inkling_bpe() -> CoreBpe {
        let base: Vec<Vec<u8>> = (0u16..=255).map(|b| vec![b as u8]).collect();
        let specials = vec![
            ("<|endoftext|>".to_string(), 256),
            (MESSAGE_USER.to_string(), 257),
            (MESSAGE_MODEL.to_string(), 258),
            (MESSAGE_SYSTEM.to_string(), 259),
            (MESSAGE_TOOL.to_string(), 260),
            (CONTENT_TEXT.to_string(), 261),
            (CONTENT_IMAGE.to_string(), 262),
            (CONTENT_MODEL_END_SAMPLING.to_string(), 263),
            (CONTENT_THINKING.to_string(), 264),
            (END_MESSAGE.to_string(), 265),
            (CONTENT_TOOL_ERROR.to_string(), 266),
            (CONTENT_XML.to_string(), 267),
            (CONTENT_INVOKE_TOOL_JSON.to_string(), 268),
            (CONTENT_INVOKE_TOOL_TEXT.to_string(), 269),
        ];
        CoreBpe::with_pattern(base, specials, O200K_PAT_STR).unwrap()
    }

    #[test]
    fn encode_preserves_tool_message_order_and_resolves_names() {
        let messages = vec![
            Message::new("user", "Run both"),
            Message::from_value(&json!({
                "role": "assistant",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "fn_a", "arguments": {}}},
                    {"id": "c2", "type": "function", "function": {"name": "fn_b", "arguments": {}}}
                ]
            }))
            .unwrap(),
            Message::from_value(&json!({"role": "tool", "tool_call_id": "c2", "content": "res_b"})).unwrap(),
            Message::from_value(&json!({"role": "tool", "tool_call_id": "c1", "content": "res_a"})).unwrap(),
        ];
        let segs = encode(&messages, &ChatOptions::new()).unwrap();
        let rendered: String = segs.iter().map(|s| s.text.as_str()).collect();
        let pos_b = rendered
            .find("<|message_tool|>fn_b<|content_text|>res_b<|end_message|>")
            .expect("second tool call result rendered with resolved name");
        let pos_a = rendered
            .find("<|message_tool|>fn_a<|content_text|>res_a<|end_message|>")
            .expect("first tool call result rendered with resolved name");
        assert!(pos_b < pos_a, "consecutive tool results must not be reordered: {rendered}");
    }

    #[test]
    fn encode_segments_are_pinned() {
        // One encode() over every path that emits a text segment, in order.  The
        // expected segments are the output of the encoder before emit_text_content()
        // was extracted, with all four Segment fields: allow_special included, so
        // swapping sp() and dt() inside the helper cannot pass unnoticed.
        let messages = vec![
            // 1. system, string content: the sys/role path, trainable false
            Message::new("system", "be brief"),
            // 2. user, string content: the string branch with emitted_role_tag false
            Message::new("user", "hello"),
            // 3. user, array content: the string-part arm; the text-object arm with
            //    "text", without it, as input_text and with no "type"; the image arm;
            //    an empty string part, for which dt emits nothing
            Message::from_value(&json!({
                "role": "user",
                "content": ["plain", {"type": "text", "text": "t1"}, {"type": "text"},
                            {"type": "input_text", "text": "t2"}, {"text": "t3"},
                            {"type": "image_url"}, ""]
            }))
            .unwrap(),
            // 4. tool with a name, array content: the header name
            Message::from_value(&json!({
                "role": "tool",
                "name": "fn_a",
                "content": [{"type": "text", "text": "r"}]
            }))
            .unwrap(),
            // 5. assistant with reasoning, empty string content and tool calls: the
            //    guard skips the content
            Message::from_value(&json!({
                "role": "assistant",
                "reasoning_content": "why",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": "fn_a", "arguments": {}}}]
            }))
            .unwrap(),
            // 6. assistant with reasoning and non-empty string content: the string
            //    branch with emitted_role_tag already true (asst/part), trainable true
            Message::from_value(&json!({
                "role": "assistant",
                "reasoning_content": "think",
                "content": "answer"
            }))
            .unwrap(),
            // 7. assistant with array content: both array arms with trainable true,
            //    and the asst/role -> asst/part transition
            Message::from_value(&json!({
                "role": "assistant",
                "content": ["a1", {"type": "text", "text": "a2"}]
            }))
            .unwrap(),
            // 8. assistant with a name and string content
            Message::from_value(&json!({"role": "assistant", "name": "bot", "content": "named"})).unwrap(),
            // 9. user with empty string content
            Message::new("user", ""),
        ];
        let segs = encode(&messages, &ChatOptions::new()).unwrap();
        let got: Vec<(&str, bool, bool, &str)> = segs
            .iter()
            .map(|s| (s.text.as_str(), s.allow_special, s.trainable, s.tag.as_str()))
            .collect();
        let want: Vec<(&str, bool, bool, &str)> = vec![
            // 1. system: sys/role, then its text content
            ("<|message_system|>", true, false, "sys/role"),
            ("<|content_text|>", true, false, "sys/content"),
            ("be brief", false, false, "sys/content"),
            ("<|end_message|>", true, false, "sys/content"),
            // the thinking effort, emitted once before the first non-system message
            ("<|message_system|>", true, false, "sys/role"),
            ("<|content_text|>", true, false, "sys/effort"),
            ("Thinking effort level: 0.9", false, false, "sys/effort"),
            ("<|end_message|>", true, false, "sys/effort"),
            // 2. user "hello": user/role, then the text content
            ("<|message_user|>", true, false, "user/role"),
            ("<|content_text|>", true, false, "user/content"),
            ("hello", false, false, "user/content"),
            ("<|end_message|>", true, false, "user/content"),
            // 3. user array: the string part (user/role), then every later part (user/part)
            ("<|message_user|>", true, false, "user/role"),
            ("<|content_text|>", true, false, "user/content"),
            ("plain", false, false, "user/content"),
            ("<|end_message|>", true, false, "user/content"),
            //    {"type":"text","text":"t1"}
            ("<|message_user|>", true, false, "user/part"),
            ("<|content_text|>", true, false, "user/content"),
            ("t1", false, false, "user/content"),
            ("<|end_message|>", true, false, "user/content"),
            //    {"type":"text"} with no "text": dt emits nothing
            ("<|message_user|>", true, false, "user/part"),
            ("<|content_text|>", true, false, "user/content"),
            ("<|end_message|>", true, false, "user/content"),
            //    {"type":"input_text","text":"t2"}
            ("<|message_user|>", true, false, "user/part"),
            ("<|content_text|>", true, false, "user/content"),
            ("t2", false, false, "user/content"),
            ("<|end_message|>", true, false, "user/content"),
            //    {"text":"t3"} with no "type"
            ("<|message_user|>", true, false, "user/part"),
            ("<|content_text|>", true, false, "user/content"),
            ("t3", false, false, "user/content"),
            ("<|end_message|>", true, false, "user/content"),
            //    {"type":"image_url"}: the image arm, never trainable
            ("<|message_user|>", true, false, "user/part"),
            ("<|content_image|>", true, false, "user/image"),
            ("<|unused_200054|>", true, false, "user/image"),
            ("<|end_message|>", true, false, "user/image"),
            //    "": an empty string part, for which dt emits nothing
            ("<|message_user|>", true, false, "user/part"),
            ("<|content_text|>", true, false, "user/content"),
            ("<|end_message|>", true, false, "user/content"),
            // 4. tool: the header name, then the text content
            ("<|message_tool|>", true, false, "tool/role"),
            ("fn_a", false, false, "tool/name"),
            ("<|content_text|>", true, false, "tool/content"),
            ("r", false, false, "tool/content"),
            ("<|end_message|>", true, false, "tool/content"),
            // 5. assistant with reasoning, empty content and a tool call: no content
            ("<|message_model|>", true, true, "asst/role"),
            ("<|content_thinking|>", true, true, "asst/think"),
            ("why", false, true, "asst/think"),
            ("<|end_message|>", true, true, "asst/think"),
            ("<|message_model|>", true, true, "asst/part"),
            ("fn_a", false, true, "asst/name"),
            ("<|content_invoke_tool_json|>", true, true, "tc/open"),
            ("{\"name\":\"fn_a\",\"args\":{}}", false, true, "tc/body"),
            ("<|end_message|>", true, true, "tc/close"),
            ("<|content_model_end_sampling|>", true, true, "asst/end"),
            // 6. assistant with reasoning and "answer": asst/part, trainable
            ("<|message_model|>", true, true, "asst/role"),
            ("<|content_thinking|>", true, true, "asst/think"),
            ("think", false, true, "asst/think"),
            ("<|end_message|>", true, true, "asst/think"),
            ("<|message_model|>", true, true, "asst/part"),
            ("<|content_text|>", true, true, "asst/content"),
            ("answer", false, true, "asst/content"),
            ("<|end_message|>", true, true, "asst/content"),
            ("<|content_model_end_sampling|>", true, true, "asst/end"),
            // 7. assistant array: both array arms, trainable, asst/role then asst/part
            ("<|message_model|>", true, true, "asst/role"),
            ("<|content_text|>", true, true, "asst/content"),
            ("a1", false, true, "asst/content"),
            ("<|end_message|>", true, true, "asst/content"),
            ("<|message_model|>", true, true, "asst/part"),
            ("<|content_text|>", true, true, "asst/content"),
            ("a2", false, true, "asst/content"),
            ("<|end_message|>", true, true, "asst/content"),
            ("<|content_model_end_sampling|>", true, true, "asst/end"),
            // 8. assistant with a name
            ("<|message_model|>", true, true, "asst/role"),
            ("bot", false, true, "asst/name"),
            ("<|content_text|>", true, true, "asst/content"),
            ("named", false, true, "asst/content"),
            ("<|end_message|>", true, true, "asst/content"),
            ("<|content_model_end_sampling|>", true, true, "asst/end"),
            // 9. user "": the empty content still frames the message
            ("<|message_user|>", true, false, "user/role"),
            ("<|content_text|>", true, false, "user/content"),
            ("<|end_message|>", true, false, "user/content"),
        ];
        assert_eq!(got, want);
    }

    #[test]
    fn parse_response_ids_stops_at_endoftext() {
        let bpe = test_inkling_bpe();
        let ids = bpe.encode_with_specials(
            "<|message_model|><|content_text|>hello<|end_message|><|endoftext|><|message_model|><|content_text|>ignored",
        );
        let parsed = parse_response_ids(&bpe, &ids).unwrap();
        assert_eq!(parsed.content.as_deref(), Some("hello"));
        assert!(parsed.reasoning_content.is_none());
        assert!(parsed.tool_calls.is_empty());
    }

    #[test]
    fn parse_response_ids_preserves_completed_blocks_on_mid_block_truncation() {
        let bpe = test_inkling_bpe();

        // Completed tool call followed by truncated content_text.
        let ids_text = bpe.encode_with_specials(
            "<|message_model|>fn_a<|content_invoke_tool_json|>{\"name\":\"fn_a\",\"args\":{\"x\":1}}<|end_message|>\
             <|message_model|><|content_text|>partial",
        );
        let parsed = parse_response_ids(&bpe, &ids_text).unwrap();
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "fn_a");
        assert_eq!(parsed.tool_calls[0].arguments["x"], 1);
        assert_eq!(parsed.content.as_deref(), Some("partial"));

        // Completed tool call followed by truncated content_thinking.
        let ids_think = bpe.encode_with_specials(
            "<|message_model|>fn_a<|content_invoke_tool_json|>{\"name\":\"fn_a\",\"args\":{}}<|end_message|>\
             <|message_model|><|content_thinking|>still thinking",
        );
        let parsed_think = parse_response_ids(&bpe, &ids_think).unwrap();
        assert_eq!(parsed_think.tool_calls.len(), 1);
        assert_eq!(parsed_think.reasoning_content.as_deref(), Some("still thinking"));

        // Completed tool call followed by truncated second tool call JSON.
        let ids_tc = bpe.encode_with_specials(
            "<|message_model|>fn_a<|content_invoke_tool_json|>{\"name\":\"fn_a\",\"args\":{}}<|end_message|>\
             <|message_model|>fn_b<|content_invoke_tool_json|>{\"name\":\"fn_b\"",
        );
        let parsed_tc = parse_response_ids(&bpe, &ids_tc).unwrap();
        assert_eq!(parsed_tc.tool_calls.len(), 1);
        assert_eq!(parsed_tc.tool_calls[0].name, "fn_a");

        // Completed tool call followed by truncated header.
        let ids_hdr = bpe.encode_with_specials(
            "<|message_model|>fn_a<|content_invoke_tool_json|>{\"name\":\"fn_a\",\"args\":{}}<|end_message|>\
             <|message_model|>fn_",
        );
        let parsed_hdr = parse_response_ids(&bpe, &ids_hdr).unwrap();
        assert_eq!(parsed_hdr.tool_calls.len(), 1);
        assert_eq!(parsed_hdr.tool_calls[0].name, "fn_a");
    }
}
