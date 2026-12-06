//! The Qwen4 chat encoding protocol.
//!
//! This is a faithful port of `models/qwen4-35b-a3b/encoding_qwen4.py`.
//! The protocol renders a conversation into a list of *segments*; every
//! segment carries an `allow_special` flag that decides whether control
//! tokens inside it are recognised. Protocol scaffolding is `allow_special =
//! true`, user/model data is `allow_special = false` — that is what keeps a
//! literal `<think>` in a user message from becoming the control token.

use std::collections::HashMap;

use fancy_regex::Regex;
use serde::Serialize;
use serde_json::{Map, Value};

use crate::bpe::CoreBpe;
use crate::error::{chat_err, Result, TokenizerError};
use crate::json::py_dumps;
use crate::vocab::{
    AUDIO_END, AUDIO_PAD, AUDIO_START, IMAGE_PAD, IM_END, IM_START, THINK_C, THINK_O,
    TOOL_CALL_C, TOOL_CALL_O, VIDEO_PAD, VISION_END, VISION_START,
};

/// Label for a non-trainable (masked) token, matching the reference.
pub const IGNORE_INDEX: i64 = -100;

const SUPPORTED_ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];

/// The reasoning effort levels understood by the protocol.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    XHigh,
    High,
    Low,
    Off,
}

impl ReasoningEffort {
    pub fn as_str(&self) -> &'static str {
        match self {
            ReasoningEffort::XHigh => "xhigh",
            ReasoningEffort::High => "high",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Off => "off",
        }
    }
}

impl std::str::FromStr for ReasoningEffort {
    type Err = TokenizerError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "xhigh" => Ok(ReasoningEffort::XHigh),
            "high" => Ok(ReasoningEffort::High),
            "low" => Ok(ReasoningEffort::Low),
            "off" => Ok(ReasoningEffort::Off),
            other => Err(TokenizerError::Chat(format!(
                "unsupported reasoning_effort value: {other:?}, expected one of xhigh, high, low, off"
            ))),
        }
    }
}

/// One contiguous chunk of a rendered conversation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    /// The raw text.
    pub text: String,
    /// Whether control tokens in this chunk are recognised.
    pub allow_special: bool,
    /// Whether these tokens contribute to the training loss.
    pub trainable: bool,
    /// Provenance label, for debugging.
    pub tag: String,
}

/// A chat message. Mirrors the OpenAI-compatible dicts the reference accepts.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Message {
    pub role: String,
    pub content: Option<Value>,
    /// Reasoning / thinking content of an assistant turn.
    pub reasoning_content: Option<Value>,
    /// Alias for `reasoning_content`, as accepted by the reference.
    pub reasoning: Option<Value>,
    pub tool_calls: Option<Vec<Value>>,
    pub tool_call_id: Option<Value>,
    pub id: Option<Value>,
    pub name: Option<Value>,
}

impl Message {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Message {
            role: role.into(),
            content: Some(Value::String(content.into())),
            ..Default::default()
        }
    }

    /// Build a message from a JSON object (extra keys are ignored).
    pub fn from_value(value: &Value) -> Result<Self> {
        let obj = value.as_object().ok_or_else(|| {
            TokenizerError::Chat(format!("message must be an object, got {value}"))
        })?;
        let get = |key: &str| obj.get(key).cloned();
        Ok(Message {
            role: obj
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            content: get("content"),
            reasoning_content: get("reasoning_content"),
            reasoning: get("reasoning"),
            tool_calls: match get("tool_calls") {
                Some(Value::Array(items)) => Some(items),
                Some(Value::Null) | None => None,
                Some(other) => {
                    return chat_err(format!("tool_calls must be an array, got {other}"));
                }
            },
            tool_call_id: get("tool_call_id"),
            id: get("id"),
            name: get("name"),
        })
    }
}

/// Options for [`crate::Tokenizer::apply_chat_template`].
#[derive(Clone, Debug, Default)]
pub struct ChatOptions {
    /// Tool definitions (OpenAI "function" schema style).
    pub tools: Option<Vec<Value>>,
    /// Append the assistant generation prefix.
    pub add_generation_prompt: bool,
    /// Legacy switch; conflicts with an explicit `reasoning_effort`.
    pub enable_thinking: Option<bool>,
    /// The reasoning effort level.
    pub reasoning_effort: Option<ReasoningEffort>,
    /// Keep the reasoning of historical assistant turns.
    pub preserve_thinking: Option<bool>,
}

impl ChatOptions {
    /// Options equivalent to `apply_chat_template(messages, tools=[])`.
    pub fn new() -> Self {
        ChatOptions {
            tools: None,
            add_generation_prompt: true,
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: Some(true),
        }
    }
}

/// A tool call parsed out of a generated response.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: Map<String, Value>,
    /// Each parameter's text as written, before the JSON-or-string reading
    /// of `arguments` (which turns a string parameter written `42` into a
    /// number); a caller that knows the schema can read it as a string.
    #[serde(skip)]
    pub raw_arguments: Vec<(String, String)>,
}

/// The result of parsing a generated assistant response.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ParsedResponse {
    /// The thinking block, if the response had one.
    pub reasoning_content: Option<String>,
    /// The visible content.
    pub content: Option<String>,
    /// Tool calls, in order.
    pub tool_calls: Vec<ParsedToolCall>,
}

/// Protocol control tokens.
pub struct Controls {
    pub think_o: u32,
    pub think_c: u32,
    pub tool_call_o: u32,
    pub tool_call_c: u32,
    pub im_end: u32,
}

/// CPython's `str.strip()` whitespace set: Unicode `White_Space` plus the
/// four C0 separators U+001C..U+001F.
fn is_py_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

fn py_strip_start(s: &str) -> &str {
    s.trim_start_matches(is_py_space)
}

fn py_strip_end(s: &str) -> &str {
    s.trim_end_matches(is_py_space)
}

fn py_strip(s: &str) -> &str {
    py_strip_end(py_strip_start(s))
}

/// `str(value)` for the id-ish values the protocol compares as strings.
fn value_to_key(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Bool(b) => if *b { "True" } else { "False" }.to_string(),
        Value::Null => "None".to_string(),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.to_string()
            } else if let Some(u) = n.as_u64() {
                u.to_string()
            } else {
                n.to_string()
            }
        }
        other => py_dumps(other),
    }
}

/// The chat encoder. Holds no state beyond the tokenizer it borrows.
pub struct ChatEncoder<'a> {
    tok: &'a CoreBpe,
}

impl<'a> ChatEncoder<'a> {
    pub fn new(tok: &'a CoreBpe) -> Self {
        ChatEncoder { tok }
    }

    /// Validate and normalise the thinking controls.
    ///
    /// Mirrors `Qwen4ChatEncoder.normalize_thinking_controls`.
    pub fn normalize_thinking_controls(
        enable_thinking: Option<bool>,
        reasoning_effort: Option<ReasoningEffort>,
    ) -> Result<ReasoningEffort> {
        match (enable_thinking, reasoning_effort) {
            (None, None) => Ok(ReasoningEffort::High),
            (None, Some(e)) => Ok(e),
            (Some(false), None) => Ok(ReasoningEffort::Off),
            (Some(false), Some(ReasoningEffort::Off)) => Ok(ReasoningEffort::Off),
            (Some(false), Some(_)) => chat_err(format!(
                "conflict thinking settings: enable_thinking=Some(false) reasoning_effort={:?}",
                reasoning_effort
            )),
            (Some(true), None) => Ok(ReasoningEffort::High),
            (Some(true), Some(ReasoningEffort::Off)) => chat_err(
                "conflict thinking settings: enable_thinking=Some(true) reasoning_effort=Some(Off)",
            ),
            (Some(true), Some(e)) => Ok(e),
        }
    }

    /// The instruction injected as a leading system turn.
    pub fn reasoning_instruction(effort: ReasoningEffort) -> String {
        format!("Reasoning effort is set to {}.", effort.as_str())
    }

    /// Tokenize a list of segments (mirrors `Qwen4ChatEncoder.to_tokens`).
    pub fn to_tokens(&self, segments: &[Segment]) -> Vec<u32> {
        let mut ids = Vec::new();
        for segment in segments {
            ids.extend(self.tok.tokenize_segment(&segment.text, segment.allow_special));
        }
        ids
    }

    /// Render a conversation into segments.
    pub fn encode(
        &self,
        messages: &[Message],
        opts: &ChatOptions,
    ) -> Result<Vec<Segment>> {
        let reasoning_effort = Self::normalize_thinking_controls(
            opts.enable_thinking,
            opts.reasoning_effort,
        )?;
        let preserve_thinking = opts.preserve_thinking.unwrap_or(true);
        let mut msgs = Self::normalize_messages(messages, preserve_thinking)?;

        let mut segs: Vec<Segment> = Vec::new();
        let tools_norm = Self::normalize_tools(opts.tools.as_deref())?;

        // The reasoning-effort instruction always becomes the first system turn.
        msgs.insert(
            0,
            Message {
                role: "system".to_string(),
                content: Some(Value::String(Self::reasoning_instruction(reasoning_effort))),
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
                    self.render_system(&mut segs, m, tools);
                }
                "user" => self.render_user(&mut segs, m),
                "assistant" => {
                    self.render_assistant(&mut segs, m, reasoning_effort == ReasoningEffort::Off)?
                }
                "tool" => self.render_tool(&mut segs, m),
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

    /// Normalise roles, reasoning aliases and tool-result ordering.
    pub fn normalize_messages(
        messages: &[Message],
        preserve_thinking: bool,
    ) -> Result<Vec<Message>> {
        let mut msgs: Vec<Message> = messages.to_vec();
        for m in msgs.iter_mut() {
            if m.role == "developer" {
                m.role = "system".to_string();
            }
            if !SUPPORTED_ROLES.contains(&m.role.as_str()) {
                return chat_err(format!(
                    "unsupported message role: {:?}, expected {SUPPORTED_ROLES:?}",
                    m.role
                ));
            }
            if m.reasoning_content.is_none() {
                if let Some(r) = m.reasoning.take() {
                    m.reasoning_content = Some(r);
                }
            }
        }

        if !preserve_thinking {
            // A tool or system message does not begin a new user task; with no
            // user turn at all we keep every reasoning block.
            let last_user = msgs
                .iter()
                .rposition(|m| m.role == "user")
                .map(|i| i as i64)
                .unwrap_or(-1);
            for (i, m) in msgs.iter_mut().enumerate() {
                if (i as i64) < last_user && m.role == "assistant" {
                    m.reasoning_content = Some(Value::Array(Vec::new()));
                }
            }
        }

        Ok(Self::reorder_tool_results(msgs))
    }

    /// Map tool-call ids to their rendered position and function name.
    fn tool_call_id_index(tool_calls: Option<&[Value]>) -> HashMap<String, (usize, Option<String>)> {
        let mut index = HashMap::new();
        let Some(tool_calls) = tool_calls else {
            return index;
        };
        for (position, tool_call) in tool_calls.iter().enumerate() {
            let start = position + 1;
            let Some(obj) = tool_call.as_object() else {
                continue;
            };
            let Some(call_id) = obj.get("id") else {
                continue;
            };
            if call_id.is_null() {
                continue;
            }
            let key = value_to_key(call_id);
            if index.contains_key(&key) {
                continue;
            }
            let name = match obj.get("function") {
                Some(Value::Object(f)) => f.get("name").and_then(Value::as_str).map(str::to_string),
                _ => obj.get("name").and_then(Value::as_str).map(str::to_string),
            };
            index.insert(key, (start, name));
        }
        index
    }

    /// Reorder each run of consecutive tool messages to match the preceding
    /// assistant's tool-call order. Runs that cannot be fully matched are left
    /// untouched.
    fn reorder_tool_results(messages: Vec<Message>) -> Vec<Message> {
        let mut out: Vec<Message> = Vec::with_capacity(messages.len());
        let mut id_index: HashMap<String, (usize, Option<String>)> = HashMap::new();
        let mut i = 0usize;
        let n = messages.len();
        while i < n {
            let m = &messages[i];
            if m.role == "assistant" {
                id_index = Self::tool_call_id_index(m.tool_calls.as_deref());
                out.push(m.clone());
                i += 1;
                continue;
            }
            if m.role != "tool" {
                out.push(m.clone());
                i += 1;
                continue;
            }
            let mut run: Vec<(Option<usize>, usize, Message, Option<String>)> = Vec::new();
            let mut off = 0usize;
            let mut unresolved = false;
            while i < n && messages[i].role == "tool" {
                let tm = messages[i].clone();
                // Python's `tm.get("tool_call_id", tm.get("id"))`: the fallback is
                // only used when "tool_call_id" is absent, not when it is null.
                let cid = match &tm.tool_call_id {
                    Some(v) => Some(v.clone()),
                    None => tm.id.clone(),
                };
                let matched = cid
                    .as_ref()
                    .filter(|v| !v.is_null())
                    .and_then(|v| id_index.get(&value_to_key(v)));
                match matched {
                    None => {
                        unresolved = true;
                        run.push((None, off, tm, None));
                    }
                    Some((pos, name)) => {
                        run.push((Some(*pos), off, tm, name.clone()));
                    }
                }
                off += 1;
                i += 1;
            }
            if unresolved {
                for (_, _, tm, _) in run {
                    out.push(tm);
                }
            } else {
                run.sort_by_key(|(pos, off, _, _)| (pos.unwrap_or(usize::MAX), *off));
                for (_, _, mut tm, name) in run {
                    if let Some(name) = name {
                        tm.name = Some(Value::String(name));
                    }
                    out.push(tm);
                }
            }
        }
        out
    }

    // ---- rendering -----------------------------------------------------

    fn render_system(&self, segs: &mut Vec<Segment>, m: &Message, tools: Option<&[Value]>) {
        sp(segs, &format!("{IM_START}system\n"), "sys/role", false);
        let mut content_segs: Vec<Segment> = Vec::new();
        let _ = self.render_content(&mut content_segs, m.content.as_ref(), "sys/content", false);
        let has_text = content_segs.iter().any(|s| !s.text.is_empty());
        segs.extend(content_segs);
        if let Some(tools) = tools {
            if has_text {
                sp(segs, "\n\n", "sys/sep", false);
            }
            self.render_tools_block(segs, tools);
        }
        sp(segs, &format!("{IM_END}\n"), "sys/role", false);
    }

    fn render_user(&self, segs: &mut Vec<Segment>, m: &Message) {
        sp(segs, &format!("{IM_START}user\n"), "user/role", false);
        let _ = self.render_content(segs, m.content.as_ref(), "user/content", false);
        sp(segs, &format!("{IM_END}\n"), "user/role", false);
    }

    fn render_tool(&self, segs: &mut Vec<Segment>, m: &Message) {
        sp(segs, &format!("{IM_START}tool\n"), "tool/role", false);
        let _ = self.render_content(segs, m.content.as_ref(), "tool/content", false);
        sp(segs, &format!("\n{IM_END}\n"), "tool/role", false);
    }

    fn render_assistant(
        &self,
        segs: &mut Vec<Segment>,
        m: &Message,
        thinking_off: bool,
    ) -> Result<()> {
        sp(segs, &format!("{IM_START}assistant\n"), "asst/role", false);

        let mut content_block: Vec<Segment> = Vec::new();
        self.render_content(&mut content_block, m.content.as_ref(), "asst/content", true)?;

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
            segs.extend(self.tool_call_segments(tc)?);
        }

        sp(segs, IM_END, "asst/role", true);
        sp(segs, "\n", "asst/role", false);
        Ok(())
    }

    fn tool_call_segments(&self, tc: &Value) -> Result<Vec<Segment>> {
        let (name, arguments) = Self::tc_fields(tc);
        let pairs = Self::normalize_arguments(arguments)?;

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

    fn render_tools_block(&self, segs: &mut Vec<Segment>, tools: &[Value]) {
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

    /// Render the message content into segments.
    fn render_content(
        &self,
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

    // ---- helpers -------------------------------------------------------

    fn tc_fields(tc: &Value) -> (String, Option<&Value>) {
        let Some(obj) = tc.as_object() else {
            return (String::new(), None);
        };
        if let Some(Value::Object(function)) = obj.get("function") {
            let name = function
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string();
            return (name, function.get("arguments"));
        }
        let name = obj
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string();
        (name, obj.get("arguments"))
    }

    /// Normalise tool arguments into an ordered list of `(key, text)` pairs.
    ///
    /// The reference is strict: unparseable JSON raises.
    fn normalize_arguments(arguments: Option<&Value>) -> Result<Vec<(String, String)>> {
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
                Self::normalize_arguments(Some(&parsed))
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

    /// Normalise tool specs into the `{"type": "function", "function": {...}}`
    /// shape the protocol renders.
    pub fn normalize_tools(tools: Option<&[Value]>) -> Result<Vec<Value>> {
        let Some(tools) = tools else {
            return Ok(Vec::new());
        };
        let mut out = Vec::with_capacity(tools.len());
        for t in tools {
            let Some(obj) = t.as_object() else {
                return chat_err(format!("unsupported tool spec: {t}"));
            };
            let is_function = obj.get("type").and_then(Value::as_str) == Some("function");
            if is_function && obj.contains_key("function") {
                out.push(t.clone());
            } else if obj.contains_key("function") {
                let mut map = Map::new();
                map.insert("type".to_string(), Value::String("function".to_string()));
                map.insert("function".to_string(), obj["function"].clone());
                out.push(Value::Object(map));
            } else {
                let mut map = Map::new();
                map.insert("type".to_string(), Value::String("function".to_string()));
                map.insert("function".to_string(), t.clone());
                out.push(Value::Object(map));
            }
        }
        Ok(out)
    }
}

/// Render text as data (control tokens are *not* recognised).
fn dt(segs: &mut Vec<Segment>, text: &str, tag: &str, trainable: bool) {
    if text.is_empty() {
        return;
    }
    segs.push(Segment {
        text: text.to_string(),
        allow_special: false,
        trainable,
        tag: tag.to_string(),
    });
}

/// Render text as scaffolding (control tokens *are* recognised).
fn sp(segs: &mut Vec<Segment>, text: &str, tag: &str, trainable: bool) {
    if text.is_empty() {
        return;
    }
    segs.push(Segment {
        text: text.to_string(),
        allow_special: true,
        trainable,
        tag: tag.to_string(),
    });
}

/// The protocol's `_as_text`: strings verbatim, everything else as JSON.
fn as_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => py_dumps(other),
    }
}

/// The protocol's `_reasoning_to_text`.
fn reasoning_to_text(reasoning: Option<&Value>) -> String {
    match reasoning {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for part in parts {
                match part {
                    Value::String(s) => out.push_str(s),
                    Value::Object(obj)
                        if matches!(obj.get("type"), None | Some(Value::Null))
                            || obj.get("type").and_then(Value::as_str) == Some("text") =>
                    {
                        out.push_str(obj.get("text").and_then(Value::as_str).unwrap_or_default());
                    }
                    other => out.push_str(&as_text(other)),
                }
            }
            out
        }
        Some(other) => as_text(other),
    }
}

// ---- response parsing -------------------------------------------------

/// Parse a generated assistant response into content, reasoning and tool calls.
///
/// Mirrors `parse_assistant_response_ids` from `encoding_qwen4.py`.
pub fn parse_assistant_response_ids(
    tok: &CoreBpe,
    ids: &[u32],
) -> Result<ParsedResponse> {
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

    let toolcall_re = Regex::new(&format!(
        r"\A(?s:{}\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n{})\z",
        regex_escape(TOOL_CALL_O),
        regex_escape(TOOL_CALL_C),
    ))
    .map_err(|e| TokenizerError::Chat(format!("invalid tool-call regex: {e}")))?;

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

fn find_from(ids: &[u32], needle: u32, from: usize) -> Option<usize> {
    ids[from..].iter().position(|&x| x == needle).map(|p| p + from)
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

fn require_special(tok: &CoreBpe, content: &str) -> Result<u32> {
    tok.special_id(content)
        .ok_or_else(|| TokenizerError::Chat(format!("{content:?} is not a control token")))
}

/// The `<parameter=...>` blocks of a tool-call body, as `(key, text)`.
fn parameters_raw(body: &str) -> Vec<(String, String)> {
    let re = match Regex::new(
        r"(?s)(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>",
    ) {
        Ok(re) => re,
        Err(_) => return Vec::new(),
    };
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
        let parsed = serde_json::from_str::<Value>(value).unwrap_or_else(|_| Value::String(value.clone()));
        args.insert(key.clone(), parsed);
    }
    args
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The reference `THINKING_MAPPING` table.
    #[test]
    fn thinking_controls_mapping() {
        use ReasoningEffort::*;
        let cases: &[(Option<bool>, Option<ReasoningEffort>, Option<ReasoningEffort>)] = &[
            (None, None, Some(High)),
            (None, Some(Off), Some(Off)),
            (None, Some(Low), Some(Low)),
            (None, Some(High), Some(High)),
            (None, Some(XHigh), Some(XHigh)),
            (Some(false), None, Some(Off)),
            (Some(false), Some(Off), Some(Off)),
            (Some(false), Some(Low), None),
            (Some(false), Some(High), None),
            (Some(false), Some(XHigh), None),
            (Some(true), None, Some(High)),
            (Some(true), Some(Off), None),
            (Some(true), Some(Low), Some(Low)),
            (Some(true), Some(High), Some(High)),
            (Some(true), Some(XHigh), Some(XHigh)),
        ];
        for (enable, effort, expected) in cases {
            let got = ChatEncoder::normalize_thinking_controls(*enable, *effort);
            match expected {
                Some(e) => assert_eq!(got.unwrap(), *e, "enable={enable:?} effort={effort:?}"),
                None => assert!(got.is_err(), "enable={enable:?} effort={effort:?} must conflict"),
            }
        }
    }

    #[test]
    fn reasoning_instruction_text() {
        assert_eq!(
            ChatEncoder::reasoning_instruction(ReasoningEffort::High),
            "Reasoning effort is set to high."
        );
        assert_eq!(
            ChatEncoder::reasoning_instruction(ReasoningEffort::XHigh),
            "Reasoning effort is set to xhigh."
        );
    }

    #[test]
    fn python_strip_semantics() {
        assert_eq!(py_strip("  hi  "), "hi");
        assert_eq!(py_strip("\u{1c}x\u{1f}"), "x");
        assert_eq!(py_strip_start("  hi  "), "hi  ");
        assert_eq!(py_strip_end("  hi  "), "  hi");
        assert_eq!(py_strip("   "), "");
    }

    #[test]
    fn tool_spec_normalisation() {
        let bare = serde_json::json!({"name": "f", "parameters": {"type": "object"}});
        let normalized = ChatEncoder::normalize_tools(Some(std::slice::from_ref(&bare))).unwrap();
        assert_eq!(normalized[0]["type"], "function");
        assert_eq!(normalized[0]["function"]["name"], "f");

        let wrapped = serde_json::json!({"type": "function", "function": {"name": "f"}});
        let normalized = ChatEncoder::normalize_tools(Some(std::slice::from_ref(&wrapped))).unwrap();
        assert_eq!(normalized[0], wrapped);
    }

    #[test]
    fn arguments_normalisation() {
        let from_string = serde_json::json!({"a": 1, "b": "x"});
        let pairs = ChatEncoder::normalize_arguments(Some(&serde_json::json!("{\"a\": 1, \"b\": \"x\"}")))
            .unwrap();
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0], ("a".to_string(), "1".to_string()));

        let from_dict = serde_json::json!({"a": 1});
        let pairs =
            ChatEncoder::normalize_arguments(Some(&from_dict)).unwrap();
        assert_eq!(pairs, vec![("a".to_string(), "1".to_string())]);

        // strict: unparseable JSON is an error
        assert!(ChatEncoder::normalize_arguments(Some(&serde_json::json!("not json"))).is_err());
        // strict: a JSON scalar is not a valid argument container
        assert!(ChatEncoder::normalize_arguments(Some(&serde_json::json!("\"scalar\""))).is_err());
        assert_eq!(from_string["a"], 1);
    }
}

