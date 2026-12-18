//! Qwen3 chat encoding and response parsing protocol (the thin model #3 trial).

use serde_json::{Map, Value};

use crate::bpe::CoreBpe;
use crate::error::{chat_err, Result, TokenizerError};
use crate::json::py_dumps;
use crate::vocab::{IM_END, IM_START, THINK_C, THINK_O, TOOL_CALL_C, TOOL_CALL_O};

use super::{
    dt, find_from, require_special, sp, ChatEncoder, ChatOptions, Message, ParsedResponse,
    ParsedToolCall, ReasoningEffort, Segment, SUPPORTED_ROLES,
};

fn thinking_off(opts: &ChatOptions) -> bool {
    matches!((opts.enable_thinking, opts.reasoning_effort), (Some(false), _) | (_, Some(ReasoningEffort::Off)))
}

pub(crate) fn encode(messages: &[Message], opts: &ChatOptions) -> Result<Vec<Segment>> {
    let preserve_thinking = opts.preserve_thinking.unwrap_or(true);
    let msgs = ChatEncoder::normalize_messages_basic(messages, preserve_thinking)?;
    let tools = opts.tools.as_deref().unwrap_or(&[]);
    let mut segs: Vec<Segment> = Vec::new();

    if !tools.is_empty() {
        sp(&mut segs, &format!("{IM_START}system\n"), "sys/role", false);
        if msgs.first().is_some_and(|m| m.role == "system") {
            if let Some(c) = msgs[0].content.as_ref().and_then(|v| v.as_str()) {
                dt(&mut segs, c, "sys/content", false);
                dt(&mut segs, "\n\n", "sys/sep", false);
            }
        }
        sp(
            &mut segs,
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>",
            "sys/tools",
            false,
        );
        for t in tools {
            dt(&mut segs, "\n", "sys/tools", false);
            dt(&mut segs, &py_dumps(t), "sys/tools", false);
        }
        let tag_open = TOOL_CALL_O;
        let tag_close = TOOL_CALL_C;
        sp(
            &mut segs,
            &format!(
                "\n</tools>\n\nFor each function call, return a json object with function name and arguments within \
                 {tag_open}{tag_close} XML tags:\n{tag_open}\n\
                 {{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n{tag_close}<|im_end|>\n"
            ),
            "sys/tools",
            false,
        );
    } else if msgs.first().is_some_and(|m| m.role == "system") {
        sp(&mut segs, &format!("{IM_START}system\n"), "sys/role", false);
        if let Some(c) = msgs[0].content.as_ref().and_then(|v| v.as_str()) {
            dt(&mut segs, c, "sys/content", false);
        }
        sp(&mut segs, &format!("{IM_END}\n"), "sys/role", false);
    }

    let last_query_index = msgs
        .iter()
        .enumerate()
        .rev()
        .find(|(_, m)| {
            m.role == "user"
                && m.content.as_ref().and_then(|v| v.as_str()).is_some_and(|c| {
                    !(c.starts_with("<tool_response>") && c.ends_with("</tool_response>"))
                })
        })
        .map(|(i, _)| i)
        .unwrap_or(msgs.len().saturating_sub(1));

    for (i, m) in msgs.iter().enumerate() {
        let content = m.content.as_ref().and_then(|v| v.as_str()).unwrap_or("");
        match m.role.as_str() {
            "user" => {
                sp(&mut segs, &format!("{IM_START}user\n"), "user/role", false);
                dt(&mut segs, content, "user/content", false);
                sp(&mut segs, &format!("{IM_END}\n"), "user/role", false);
            }
            "system" if i != 0 => {
                sp(&mut segs, &format!("{IM_START}system\n"), "sys/role", false);
                dt(&mut segs, content, "sys/content", false);
                sp(&mut segs, &format!("{IM_END}\n"), "sys/role", false);
            }
            "system" => {}
            "assistant" => {
                let mut reasoning = m
                    .reasoning_content
                    .as_ref()
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .unwrap_or_default();
                let mut visible = content.to_string();
                if reasoning.is_empty() {
                    if let Some(pos) = content.find("</think>") {
                        let before = &content[..pos];
                        reasoning = before
                            .rsplit_once("<think>")
                            .map(|(_, r)| r)
                            .unwrap_or(before)
                            .trim_end_matches('\n')
                            .trim_start_matches('\n')
                            .to_string();
                        visible = content[pos + "</think>".len()..]
                            .trim_start_matches('\n')
                            .to_string();
                    }
                }
                if i > last_query_index && (i + 1 == msgs.len() || !reasoning.is_empty()) {
                    sp(&mut segs, &format!("{IM_START}assistant\n{THINK_O}\n"), "asst/role", false);
                    dt(&mut segs, reasoning.trim_matches('\n'), "asst/think", false);
                    sp(&mut segs, &format!("\n{THINK_C}\n\n"), "asst/think", false);
                    dt(&mut segs, visible.trim_start_matches('\n'), "asst/content", true);
                } else {
                    sp(&mut segs, &format!("{IM_START}assistant\n"), "asst/role", false);
                    dt(&mut segs, &visible, "asst/content", true);
                }
                if let Some(calls) = &m.tool_calls {
                    for (j, tc) in calls.iter().enumerate() {
                        let obj = tc.get("function").unwrap_or(tc);
                        let name = obj.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        if (j == 0 && !visible.is_empty()) || j > 0 {
                            dt(&mut segs, "\n", "asst/tool", false);
                        }
                        sp(&mut segs, &format!("{TOOL_CALL_O}\n{{\"name\": \""), "asst/tool", false);
                        dt(&mut segs, name, "asst/tool", false);
                        sp(&mut segs, "\", \"arguments\": ", "asst/tool", false);
                        match obj.get("arguments") {
                            Some(Value::String(s)) => sp(&mut segs, s, "asst/tool", false),
                            Some(v) => sp(&mut segs, &py_dumps(v), "asst/tool", false),
                            None => sp(&mut segs, "{}", "asst/tool", false),
                        }
                        sp(&mut segs, &format!("}}\n{TOOL_CALL_C}"), "asst/tool", false);
                    }
                }
                sp(&mut segs, &format!("{IM_END}\n"), "asst/role", false);
            }
            "tool" => {
                if i == 0 || msgs[i - 1].role != "tool" {
                    sp(&mut segs, &format!("{IM_START}user"), "tool/role", false);
                }
                sp(&mut segs, "\n<tool_response>\n", "tool/role", false);
                dt(&mut segs, content, "tool/content", false);
                sp(&mut segs, "\n</tool_response>", "tool/role", false);
                if i + 1 == msgs.len() || msgs[i + 1].role != "tool" {
                    sp(&mut segs, &format!("{IM_END}\n"), "tool/role", false);
                }
            }
            other => {
                return chat_err(format!(
                    "unsupported message role: {other:?}, expected {SUPPORTED_ROLES:?}"
                ))
            }
        }
    }
    if opts.add_generation_prompt {
        sp(&mut segs, &format!("{IM_START}assistant\n"), "gen", false);
        if thinking_off(opts) {
            sp(&mut segs, &format!("{THINK_O}\n\n{THINK_C}\n\n"), "gen", false);
        }
    }
    Ok(segs)
}

pub(crate) fn parse_response_ids(tok: &CoreBpe, ids: &[u32]) -> Result<ParsedResponse> {
    let think_o = require_special(tok, THINK_O)?;
    let think_c = require_special(tok, THINK_C)?;
    let tool_o = require_special(tok, TOOL_CALL_O)?;
    let tool_c = require_special(tok, TOOL_CALL_C)?;
    let im_end = require_special(tok, IM_END)?;
    let mut control_ids = vec![think_o, think_c, tool_o, tool_c, im_end];
    control_ids.sort_unstable();
    control_ids.dedup();
    if control_ids.len() != 5 {
        return chat_err("protocol control token IDs must be distinct");
    }
    let mut ids = ids.to_vec();
    if let Some(pos) = ids.iter().position(|&x| x == im_end) {
        ids.truncate(pos);
    }
    let mut reasoning_content = None;
    let mut start = 0usize;
    if ids.first() == Some(&think_o) {
        let close = find_from(&ids, think_c, 1).ok_or_else(|| {
            TokenizerError::Chat("incomplete assistant block: missing </think> control ID".into())
        })?;
        reasoning_content = Some(tok.decode(&ids[1..close]));
        start = close + 1;
    }
    let first = ids[start..]
        .iter()
        .position(|&x| x == tool_o)
        .map(|p| p + start)
        .unwrap_or(ids.len());
    let prefix = tok.decode(&ids[start..first]);
    let mut result = ParsedResponse {
        reasoning_content,
        content: if prefix.is_empty() { None } else { Some(prefix) },
        tool_calls: Vec::new(),
    };
    let mut pos = first;
    while pos < ids.len() {
        let close = find_from(&ids, tool_c, pos + 1).ok_or_else(|| {
            TokenizerError::Chat("incomplete assistant block: missing tool-call close ID".into())
        })?;
        let inner = tok.decode(&ids[pos + 1..close]);
        let value: Value = serde_json::from_str(inner.trim()).map_err(|e| {
            TokenizerError::Chat(format!("invalid tool-call JSON: {inner:?} ({e})"))
        })?;
        let obj = value.as_object().ok_or_else(|| {
            TokenizerError::Chat(format!("tool call is not a JSON object: {inner:?}"))
        })?;
        let name = obj.get("name").and_then(|v| v.as_str()).unwrap_or_default().to_string();
        let arguments = obj.get("arguments").cloned().unwrap_or(Value::Object(Map::new()));
        let args_map = match arguments {
            Value::Object(m) => m,
            Value::String(s) if s.trim().is_empty() => Map::new(),
            Value::String(s) => serde_json::from_str::<Value>(&s)
                .ok()
                .and_then(|v| v.as_object().cloned())
                .unwrap_or_else(|| {
                    let mut m = Map::new();
                    m.insert("input".to_string(), Value::String(s));
                    m
                }),
            Value::Null => Map::new(),
            other => {
                let mut m = Map::new();
                m.insert("input".to_string(), other);
                m
            }
        };
        let raw_arguments = args_map
            .iter()
            .map(|(k, v)| (k.clone(), v.as_str().map(str::to_string).unwrap_or_else(|| py_dumps(v))))
            .collect();
        result.tool_calls.push(ParsedToolCall { name, arguments: args_map, raw_arguments });
        pos = ids[close + 1..]
            .iter()
            .position(|&x| x == tool_o)
            .map(|p| p + close + 1)
            .unwrap_or(ids.len());
    }
    Ok(result)
}
