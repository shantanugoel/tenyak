//! Qwen4 chat encoding and response parsing protocol.

use std::sync::OnceLock;

use fancy_regex::Regex;
use serde_json::{Map, Value};

use crate::bpe::CoreBpe;
use crate::error::{chat_err, Result, TokenizerError};
use crate::json::py_dumps;
use crate::vocab::{
    AUDIO_END, AUDIO_PAD, AUDIO_START, IMAGE_PAD, IM_END, IM_START, THINK_C, THINK_O,
    TOOL_CALL_C, TOOL_CALL_O, VIDEO_PAD, VISION_END, VISION_START,
};

use super::{
    as_text, dt, find_from, py_strip, py_strip_end, py_strip_start, reasoning_to_text,
    require_special, sp, ChatEncoder, ChatOptions, Message, ParsedResponse, ParsedToolCall,
    ReasoningEffort, Segment, SUPPORTED_ROLES,
};

/// Qwen4 protocol control tokens.
struct Controls {
    think_o: u32,
    think_c: u32,
    tool_call_o: u32,
    tool_call_c: u32,
    im_end: u32,
}

pub(crate) fn encode(messages: &[Message], opts: &ChatOptions) -> Result<Vec<Segment>> {
    // Qwen4 only defines xhigh, high, low, off; fold medium/minimal onto high/low.
    let reasoning_effort = match ChatEncoder::normalize_thinking_controls(
        opts.enable_thinking,
        opts.reasoning_effort,
    )? {
        ReasoningEffort::Medium => ReasoningEffort::High,
        ReasoningEffort::Minimal => ReasoningEffort::Low,
        other => other,
    };
    let preserve_thinking = opts.preserve_thinking.unwrap_or(true);
    let mut msgs = ChatEncoder::normalize_messages(messages, preserve_thinking)?;

    let mut segs: Vec<Segment> = Vec::new();
    let tools_norm = ChatEncoder::normalize_tools(opts.tools.as_deref())?;

    // The reasoning-effort instruction always becomes the first system turn.
    msgs.insert(
        0,
        Message {
            role: "system".to_string(),
            content: Some(Value::String(ChatEncoder::reasoning_instruction(
                reasoning_effort,
            ))),
            ..Default::default()
        },
    );

    // Tools are attached to the first system turn.
    let tools_target = if tools_norm.is_empty() {
        None
    } else {
        Some(0usize)
    };

    for (i, m) in msgs.iter().enumerate() {
        match m.role.as_str() {
            "system" => {
                let tools = if tools_target == Some(i) {
                    Some(tools_norm.as_slice())
                } else {
                    None
                };
                render_system(&mut segs, m, tools)?;
            }
            "user" => render_user(&mut segs, m)?,
            "assistant" => {
                render_assistant(&mut segs, m, reasoning_effort == ReasoningEffort::Off)?
            }
            "tool" => render_tool(&mut segs, m)?,
            other => {
                return chat_err(format!(
                    "unsupported message role: {other:?}, expected {SUPPORTED_ROLES:?}"
                ))
            }
        }
    }

    if opts.add_generation_prompt {
        sp(&mut segs, &format!("{IM_START}assistant\n"), "gen", false);
        // Adaptive mode: the next token may be </think> or reasoning text.
        sp(&mut segs, THINK_O, "gen", false);
        if reasoning_effort == ReasoningEffort::Off {
            sp(&mut segs, THINK_C, "gen", false);
        }
    }
    Ok(segs)
}

fn render_system(
    segs: &mut Vec<Segment>,
    m: &Message,
    tools: Option<&[Value]>,
) -> Result<()> {
    sp(segs, &format!("{IM_START}system\n"), "sys/role", false);
    let mut content_segs: Vec<Segment> = Vec::new();
    render_content(&mut content_segs, m.content.as_ref(), "sys/content", false)?;
    let has_text = content_segs.iter().any(|s| !s.text.is_empty());
    segs.extend(content_segs);
    if let Some(tools) = tools {
        if has_text {
            sp(segs, "\n\n", "sys/sep", false);
        }
        render_tools_block(segs, tools);
    }
    sp(segs, &format!("{IM_END}\n"), "sys/role", false);
    Ok(())
}

fn render_user(segs: &mut Vec<Segment>, m: &Message) -> Result<()> {
    sp(segs, &format!("{IM_START}user\n"), "user/role", false);
    render_content(segs, m.content.as_ref(), "user/content", false)?;
    sp(segs, &format!("{IM_END}\n"), "user/role", false);
    Ok(())
}

fn render_tool(segs: &mut Vec<Segment>, m: &Message) -> Result<()> {
    sp(segs, &format!("{IM_START}tool\n"), "tool/role", false);
    render_content(segs, m.content.as_ref(), "tool/content", false)?;
    sp(segs, &format!("\n{IM_END}\n"), "tool/role", false);
    Ok(())
}

fn render_assistant(
    segs: &mut Vec<Segment>,
    m: &Message,
    thinking_off: bool,
) -> Result<()> {
    sp(segs, &format!("{IM_START}assistant\n"), "asst/role", false);

    let mut content_block: Vec<Segment> = Vec::new();
    render_content(&mut content_block, m.content.as_ref(), "asst/content", true)?;

    // Canonicalise the outer whitespace of the content field so that the
    // same history always encodes to the same token run.
    for segment in content_block.iter_mut() {
        if segment.text.is_empty() {
            continue;
        }
        if segment.allow_special {
            break;
        }
        segment.text = py_strip_start(&segment.text).to_string();
        if !segment.text.is_empty() {
            break;
        }
    }
    for segment in content_block.iter_mut().rev() {
        if segment.text.is_empty() {
            continue;
        }
        if segment.allow_special {
            break;
        }
        segment.text = py_strip_end(&segment.text).to_string();
        if !segment.text.is_empty() {
            break;
        }
    }

    let reasoning_text = py_strip(&reasoning_to_text(m.reasoning_content.as_ref())).to_string();

    sp(segs, THINK_O, "asst/think", false);
    dt(segs, &reasoning_text, "asst/think", true);
    sp(
        segs,
        THINK_C,
        "asst/think",
        !(thinking_off && reasoning_text.is_empty()),
    );

    segs.extend(content_block);
    for tc in m.tool_calls.iter().flatten() {
        segs.extend(tool_call_segments(tc)?);
    }

    sp(segs, IM_END, "asst/role", true);
    sp(segs, "\n", "asst/role", false);
    Ok(())
}

fn tool_call_segments(tc: &Value) -> Result<Vec<Segment>> {
    let (name, arguments) = ChatEncoder::tc_fields(tc);
    let pairs = normalize_arguments(arguments)?;

    let mut body = String::new();
    body.push_str("<function=");
    body.push_str(&name);
    body.push_str(">\n");
    for (k, v) in pairs {
        body.push_str("<parameter=");
        body.push_str(&k);
        body.push_str(">\n");
        body.push_str(&v);
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");

    Ok(vec![
        Segment {
            text: format!("{TOOL_CALL_O}\n"),
            allow_special: true,
            trainable: true,
            tag: "tc/open".to_string(),
        },
        Segment {
            text: body,
            allow_special: false,
            trainable: true,
            tag: "tc/body".to_string(),
        },
        Segment {
            text: TOOL_CALL_C.to_string(),
            allow_special: true,
            trainable: true,
            tag: "tc/close".to_string(),
        },
    ])
}

fn render_tools_block(segs: &mut Vec<Segment>, tools: &[Value]) {
    sp(
        segs,
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n",
        "tools/prose",
        false,
    );
    for t in tools {
        dt(segs, &py_dumps(t), "tools/schema", false);
        sp(segs, "\n", "tools/sep", false);
    }
    sp(
        segs,
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
        "tools/prose2",
        false,
    );
    sp(segs, &format!("{TOOL_CALL_O}\n"), "tools/ex", false);
    dt(
        segs,
        "<function={function-name}>\n\
         <parameter={parameter-name}>\n\
         {parameter-value}\n\
         </parameter>\n\
         </function>\n",
        "tools/ex",
        false,
    );
    sp(segs, TOOL_CALL_C, "tools/ex", false);
}

fn render_content(
    segs: &mut Vec<Segment>,
    content: Option<&Value>,
    tag: &str,
    trainable: bool,
) -> Result<()> {
    let Some(content) = content else {
        return Ok(());
    };
    // Python's `None` (an absent *or* a null content) renders nothing.
    if content.is_null() {
        return Ok(());
    }
    match content {
        Value::String(s) => {
            dt(segs, s, tag, trainable);
        }
        Value::Array(parts) => {
            for part in parts {
                match part {
                    Value::String(s) => dt(segs, s, tag, trainable),
                    Value::Object(obj) => {
                        let ptype = obj.get("type").and_then(Value::as_str);
                        match ptype {
                            Some("text") => {
                                let text = obj
                                    .get("text")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default();
                                dt(segs, text, tag, trainable);
                            }
                            Some("image") | Some("image_url") => {
                                sp(
                                    segs,
                                    &format!("{VISION_START}{IMAGE_PAD}{VISION_END}"),
                                    &format!("{tag}/image"),
                                    false,
                                );
                            }
                            Some("video") | Some("video_url") => {
                                sp(
                                    segs,
                                    &format!("{VISION_START}{VIDEO_PAD}{VISION_END}"),
                                    &format!("{tag}/video"),
                                    false,
                                );
                            }
                            Some("audio") | Some("audio_url") => {
                                sp(
                                    segs,
                                    &format!("{AUDIO_START}{AUDIO_PAD}{AUDIO_END}"),
                                    &format!("{tag}/audio"),
                                    false,
                                );
                            }
                            other => {
                                return chat_err(format!(
                                    "unsupported content part type: {other:?}"
                                ))
                            }
                        }
                    }
                    other => {
                        return chat_err(format!(
                            "unsupported content part type: {other}"
                        ))
                    }
                }
            }
        }
        other => {
            dt(segs, &py_dumps(other), tag, trainable);
        }
    }
    Ok(())
}

/// Normalise tool arguments into an ordered list of `(key, text)` pairs.
pub(crate) fn normalize_arguments(arguments: Option<&Value>) -> Result<Vec<(String, String)>> {
    let Some(arguments) = arguments else {
        return Ok(Vec::new());
    };
    match arguments {
        Value::Null => Ok(Vec::new()),
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Ok(Vec::new());
            }
            let parsed: Value = serde_json::from_str(trimmed).map_err(|e| {
                TokenizerError::Chat(format!("tool arguments not valid JSON: {s:?} ({e})"))
            })?;
            normalize_arguments(Some(&parsed))
        }
        Value::Object(map) => Ok(map
            .iter()
            .map(|(k, v)| (k.clone(), as_text(v)))
            .collect()),
        Value::Array(items) => {
            let mut pairs = Vec::new();
            for item in items {
                match item {
                    Value::Object(map) => {
                        for (k, v) in map.iter() {
                            pairs.push((k.clone(), as_text(v)));
                        }
                    }
                    other => {
                        return chat_err(format!(
                            "list argument element must be dict, got {other}"
                        ))
                    }
                }
            }
            Ok(pairs)
        }
        other => chat_err(format!("unsupported arguments type: {other}")),
    }
}

/// Parse a generated Qwen4 assistant response into content, reasoning and tool calls.
pub(crate) fn parse_response_ids(tok: &CoreBpe, ids: &[u32]) -> Result<ParsedResponse> {
    let controls = Controls {
        think_o: require_special(tok, THINK_O)?,
        think_c: require_special(tok, THINK_C)?,
        tool_call_o: require_special(tok, TOOL_CALL_O)?,
        tool_call_c: require_special(tok, TOOL_CALL_C)?,
        im_end: require_special(tok, IM_END)?,
    };
    let mut control_ids: Vec<u32> = vec![
        controls.think_o,
        controls.think_c,
        controls.tool_call_o,
        controls.tool_call_c,
        controls.im_end,
    ];
    control_ids.sort_unstable();
    control_ids.dedup();
    if control_ids.len() != 5 {
        return chat_err("protocol control token IDs must be distinct");
    }

    // A terminal <|im_end|> is optional and is dropped.
    let mut ids: Vec<u32> = ids.to_vec();
    if let Some(pos) = ids.iter().position(|&x| x == controls.im_end) {
        ids.truncate(pos);
    }

    let mut reasoning_content: Option<String> = None;
    let mut start = 0usize;
    if !ids.is_empty() && ids[0] == controls.think_o {
        let close = find_from(&ids, controls.think_c, 1).ok_or_else(|| {
            TokenizerError::Chat("incomplete assistant block: missing </think> control ID".into())
        })?;
        reasoning_content = Some(tok.decode(&ids[1..close]));
        start = close + 1;
    }

    let first = ids[start..]
        .iter()
        .position(|&x| x == controls.tool_call_o)
        .map(|p| p + start)
        .unwrap_or(ids.len());

    let prefix = tok.decode(&ids[start..first]);
    let mut result = ParsedResponse {
        reasoning_content,
        content: if prefix.is_empty() { None } else { Some(prefix) },
        tool_calls: Vec::new(),
    };
    if first == ids.len() {
        return Ok(result);
    }

    static TOOLCALL_RE: OnceLock<Regex> = OnceLock::new();
    let toolcall_re = TOOLCALL_RE.get_or_init(|| {
        Regex::new(&format!(
            r"\A(?s:{}\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n{})\z",
            regex_escape(TOOL_CALL_O),
            regex_escape(TOOL_CALL_C),
        ))
        .expect("valid tool-call regex")
    });

    let mut pos = first;
    while pos < ids.len() {
        let close = find_from(&ids, controls.tool_call_c, pos + 1).ok_or_else(|| {
            TokenizerError::Chat("incomplete assistant block: missing tool-call close ID".into())
        })?;
        let inner = tok.decode(&ids[pos + 1..close]);
        let full = format!("{TOOL_CALL_O}{inner}{TOOL_CALL_C}");
        let caps = toolcall_re
            .captures(&full)
            .map_err(|e| TokenizerError::Chat(format!("tool-call regex failed: {e}")))?;
        let caps = caps.ok_or_else(|| {
            TokenizerError::Chat("invalid tool-call function/parameter markup".into())
        })?;
        let name = caps
            .name("name")
            .map(|m| m.as_str().to_string())
            .unwrap_or_default();
        let body = caps.name("body").map(|m| m.as_str()).unwrap_or("");
        let raw_arguments = parameters_raw(body);
        result.tool_calls.push(ParsedToolCall {
            id: None,
            name,
            arguments: parse_parameters(&raw_arguments),
            raw_arguments,
        });
        pos = ids[close + 1..]
            .iter()
            .position(|&x| x == controls.tool_call_o)
            .map(|p| p + close + 1)
            .unwrap_or(ids.len());
    }
    Ok(result)
}

/// Escape a literal string for use inside a regular expression.
fn regex_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if "\\.+*?()|[]{}^$#&-~".contains(c) {
            out.push('\\');
        }
        out.push(c);
    }
    out
}

/// The `<parameter=...>` blocks of a tool-call body, as `(key, text)`.
fn parameters_raw(body: &str) -> Vec<(String, String)> {
    static PARAM_RE: OnceLock<Regex> = OnceLock::new();
    let re = PARAM_RE.get_or_init(|| {
        Regex::new(r"(?s)(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>")
            .expect("valid parameter regex")
    });
    re.captures_iter(body)
        .filter_map(|m| m.ok())
        .map(|caps| {
            let key = caps.name("key").map(|m| m.as_str()).unwrap_or("");
            let value = caps.name("value").map(|m| m.as_str()).unwrap_or("");
            (key.to_string(), value.to_string())
        })
        .collect()
}

/// Read each parameter as JSON, or as a string when it is not JSON.
fn parse_parameters(raw: &[(String, String)]) -> Map<String, Value> {
    let mut args = Map::new();
    for (key, value) in raw {
        let parsed = serde_json::from_str::<Value>(value)
            .unwrap_or_else(|_| Value::String(value.clone()));
        args.insert(key.clone(), parsed);
    }
    args
}
