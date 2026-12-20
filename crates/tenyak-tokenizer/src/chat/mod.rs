//! Chat encoding protocols for Qwen4, Inkling-2-Mini and Mistral v15 (Tekken).
//!
//! Each protocol renders a conversation into a list of [`Segment`]s; every
//! segment carries an `allow_special` flag that decides whether control
//! tokens inside it are recognised. Protocol scaffolding is `allow_special =
//! true`, user/model data is `allow_special = false` — that keeps literal
//! control-token strings in user text from becoming special token IDs.

mod inkling2;
mod mistral;
mod qwen4;

use std::collections::HashMap;
use std::path::Path;

use serde::Serialize;
use serde_json::{Map, Value};

use crate::bpe::CoreBpe;
use crate::error::{chat_err, Result, TokenizerError};
use crate::json::py_dumps;

/// Label for a non-trainable (masked) token, matching the reference.
pub const IGNORE_INDEX: i64 = -100;

pub(crate) const SUPPORTED_ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];

/// The chat template / response parsing format used by a loaded model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ChatFormat {
    Qwen4,
    Inkling2,
    Mistral,
}

/// Which grammar builder a format uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrammarDialect {
    /// Tool calls are XML `<function=...>` blocks inside tool-call tags.
    ToolCallXml,
    /// Responses are message/content special-token blocks.
    MessageBlocks,
    /// Tool calls are `[TOOL_CALLS]name[ARGS]json` blocks (Mistral v15).
    ToolCallArgs,
    /// No grammar builder for this format (yet).
    Unsupported,
}

/// Which streaming state machine a format uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamProtocol {
    /// Reasoning and tool-call delimiter tags inside a plain stream.
    ThinkToolTags,
    /// `message_model` / content-phase special-token messages.
    MessagePhases,
    /// `[THINK]`/`[/THINK]` and `[TOOL_CALLS]` / `[ARGS]` markers.
    ThinkArgsTags,
    /// No streaming parser for this format (yet).
    Unsupported,
}

/// How an image placeholder expands into patch placeholders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImagePlaceholders {
    /// Merged spatial patches (`placeholders_for` with the spatial merge).
    SpatialMerge,
    /// One placeholder per grid cell.
    GridCells,
    /// Row-wise merged cells: `cols` `[IMG]` tokens then `[IMG_BREAK]` per
    /// row, with the last row ending in `[IMG_END]` (Mistral).
    MistralRows,
}

impl ImagePlaceholders {
    /// Number of prompt tokens one image with patch grid `[t, h, w]` occupies.
    pub fn token_count(self, grid: [u32; 3], spatial_merge_size: usize) -> std::result::Result<usize, String> {
        let merge = spatial_merge_size.max(1) as u64;
        match self {
            ImagePlaceholders::SpatialMerge => {
                let count = grid[0] as u64 * grid[1] as u64 * grid[2] as u64 / (merge * merge);
                usize::try_from(count).map_err(|_| "image token count overflows".to_string())
            }
            ImagePlaceholders::GridCells => {
                let count = grid[1] as u64 * grid[2] as u64;
                usize::try_from(count).map_err(|_| "image token count overflows".to_string())
            }
            ImagePlaceholders::MistralRows => {
                let (rows, cols) = row_grid(grid, spatial_merge_size)?;
                rows.checked_mul(cols + 1).ok_or_else(|| "image token count overflows".to_string())
            }
        }
    }

    /// Expand one image placeholder token into the prompt token layout for a
    /// patch grid `[t, h, w]`.  Mistral's row layout needs the break and end
    /// token ids; the other layouts only use `image_token`.
    pub fn expand(
        self,
        grid: [u32; 3],
        spatial_merge_size: usize,
        image_token: u32,
        image_break_token: Option<u32>,
        image_end_token: Option<u32>,
    ) -> std::result::Result<Vec<u32>, String> {
        match self {
            ImagePlaceholders::SpatialMerge | ImagePlaceholders::GridCells => {
                let count = self.token_count(grid, spatial_merge_size)?;
                Ok(vec![image_token; count])
            }
            ImagePlaceholders::MistralRows => {
                let (rows, cols) = row_grid(grid, spatial_merge_size)?;
                let brk = image_break_token.ok_or_else(|| "image_break_token is missing".to_string())?;
                let end = image_end_token.ok_or_else(|| "image_end_token is missing".to_string())?;
                let mut out = Vec::with_capacity(rows * (cols + 1));
                for row in 0..rows {
                    out.extend(std::iter::repeat_n(image_token, cols));
                    out.push(if row + 1 == rows { end } else { brk });
                }
                Ok(out)
            }
        }
    }
}

fn row_grid(grid: [u32; 3], spatial_merge_size: usize) -> std::result::Result<(usize, usize), String> {
    let merge = spatial_merge_size.max(1);
    let h = grid[1] as usize;
    let w = grid[2] as usize;
    if !h.is_multiple_of(merge) || !w.is_multiple_of(merge) {
        return Err(format!("image patch grid {h}x{w} is not divisible by the spatial merge size {merge}"));
    }
    let (rows, cols) = (h / merge, w / merge);
    if rows == 0 || cols == 0 {
        return Err("image has an empty patch grid".to_string());
    }
    Ok((rows, cols))
}

/// What starts a message in a rendered segment stream.
#[derive(Clone, Copy, Debug)]
pub struct RoleStartMarkers {
    /// A segment whose text starts with one of these is a message start.
    pub prefixes: &'static [&'static str],
    /// A segment whose text equals one of these is a message start.
    pub exact: &'static [&'static str],
}

/// Every per-format difference used by the tokenizer, serving, grammars and
/// streaming. Adding a format adds its row here and its chat module; feature
/// sites read this table instead of matching [`ChatFormat`].
#[derive(Clone, Copy, Debug)]
pub struct ChatFormatCaps {
    pub name: &'static str,
    /// The control tokens the encoder and the parser cannot work without.
    /// Image and audio tokens are not among them: a text-only tokenizer lacks
    /// them.
    pub markers: &'static [&'static str],
    pub end_of_turn_token: &'static str,
    pub stop_token_names: &'static [&'static str],
    pub reasoning_delimiters: (&'static str, &'static str),
    pub opens_thinking_in_prompt: bool,
    pub tool_delimiters: (&'static str, &'static str),
    pub image_token_name: Option<&'static str>,
    pub image_break_token_name: Option<&'static str>,
    pub vision_end_token: Option<&'static str>,
    pub role_start: RoleStartMarkers,
    pub grammar: GrammarDialect,
    /// Whether the grammar's tool-call rules use the tool delimiters' control
    /// tokens (resolved by the caller into [`crate::ChatFormat`]-specific ids).
    pub grammar_tool_tokens: bool,
    /// Whether a tool-call opener implicitly ends an open reasoning block.
    pub tool_ends_reasoning: bool,
    pub stream: StreamProtocol,
    pub image_placeholders: ImagePlaceholders,
    /// Whether a plain text prompt (`/v1/completions`, `/tokenize`) gets a
    /// leading BOS token unless `add_special_tokens` is false.
    pub text_prompt_bos: bool,
}

static QWEN4_CAPS: ChatFormatCaps = ChatFormatCaps {
    name: "qwen4",
    markers: &[
        crate::vocab::IM_START,
        crate::vocab::IM_END,
        crate::vocab::THINK_O,
        crate::vocab::THINK_C,
        crate::vocab::TOOL_CALL_O,
        crate::vocab::TOOL_CALL_C,
    ],
    end_of_turn_token: crate::vocab::IM_END,
    stop_token_names: &[crate::vocab::IM_END, "<|endoftext|>"],
    reasoning_delimiters: (crate::vocab::THINK_O, crate::vocab::THINK_C),
    opens_thinking_in_prompt: true,
    tool_delimiters: (crate::vocab::TOOL_CALL_O, crate::vocab::TOOL_CALL_C),
    image_token_name: None,
    image_break_token_name: None,
    vision_end_token: Some(crate::vocab::VISION_END),
    role_start: RoleStartMarkers { prefixes: &[crate::vocab::IM_START], exact: &[] },
    grammar: GrammarDialect::ToolCallXml,
    grammar_tool_tokens: true,
    tool_ends_reasoning: false,
    stream: StreamProtocol::ThinkToolTags,
    image_placeholders: ImagePlaceholders::SpatialMerge,
    text_prompt_bos: false,
};

static INKLING2_CAPS: ChatFormatCaps = ChatFormatCaps {
    name: "inkling2",
    markers: &[
        crate::vocab::MESSAGE_SYSTEM,
        crate::vocab::MESSAGE_USER,
        crate::vocab::MESSAGE_MODEL,
        crate::vocab::MESSAGE_TOOL,
        crate::vocab::CONTENT_TEXT,
        crate::vocab::CONTENT_THINKING,
        crate::vocab::CONTENT_INVOKE_TOOL_JSON,
        crate::vocab::END_MESSAGE,
        crate::vocab::CONTENT_MODEL_END_SAMPLING,
    ],
    end_of_turn_token: crate::vocab::CONTENT_MODEL_END_SAMPLING,
    stop_token_names: &[crate::vocab::CONTENT_MODEL_END_SAMPLING, "<|endoftext|>"],
    reasoning_delimiters: (crate::vocab::CONTENT_THINKING, crate::vocab::END_MESSAGE),
    opens_thinking_in_prompt: false,
    tool_delimiters: (crate::vocab::CONTENT_INVOKE_TOOL_JSON, crate::vocab::END_MESSAGE),
    image_token_name: Some(crate::vocab::INKLING_IMAGE_TOKEN),
    image_break_token_name: None,
    vision_end_token: None,
    role_start: RoleStartMarkers {
        prefixes: &["<|message_"],
        exact: &[crate::vocab::CONTENT_MODEL_END_SAMPLING],
    },
    grammar: GrammarDialect::MessageBlocks,
    grammar_tool_tokens: false,
    tool_ends_reasoning: false,
    stream: StreamProtocol::MessagePhases,
    image_placeholders: ImagePlaceholders::GridCells,
    text_prompt_bos: false,
};

static MISTRAL_CAPS: ChatFormatCaps = ChatFormatCaps {
    name: "mistral",
    markers: &[
        crate::vocab::MISTRAL_BOS,
        crate::vocab::MISTRAL_EOS,
        crate::vocab::MISTRAL_INST_O,
        crate::vocab::MISTRAL_INST_C,
        crate::vocab::MISTRAL_SYSTEM_O,
        crate::vocab::MISTRAL_SYSTEM_C,
        crate::vocab::MISTRAL_TOOLS_O,
        crate::vocab::MISTRAL_TOOLS_C,
        crate::vocab::MISTRAL_TOOL_RESULTS_O,
        crate::vocab::MISTRAL_TOOL_RESULTS_C,
        crate::vocab::MISTRAL_TOOL_CALLS,
        crate::vocab::MISTRAL_ARGS,
        crate::vocab::MISTRAL_THINK_O,
        crate::vocab::MISTRAL_THINK_C,
        crate::vocab::MISTRAL_SETTINGS_O,
        crate::vocab::MISTRAL_SETTINGS_C,
    ],
    end_of_turn_token: crate::vocab::MISTRAL_EOS,
    stop_token_names: &[crate::vocab::MISTRAL_EOS],
    reasoning_delimiters: (crate::vocab::MISTRAL_THINK_O, crate::vocab::MISTRAL_THINK_C),
    opens_thinking_in_prompt: false,
    // For Mistral the delimiters are the tool-call opener and its `[ARGS]`
    // separator; the call itself ends at the end-of-turn token.
    tool_delimiters: (crate::vocab::MISTRAL_TOOL_CALLS, crate::vocab::MISTRAL_ARGS),
    image_token_name: Some(crate::vocab::MISTRAL_IMG),
    image_break_token_name: Some(crate::vocab::MISTRAL_IMG_BREAK),
    vision_end_token: Some(crate::vocab::MISTRAL_IMG_END),
    role_start: RoleStartMarkers { prefixes: &["[INST]"], exact: &[] },
    grammar: GrammarDialect::ToolCallArgs,
    grammar_tool_tokens: true,
    tool_ends_reasoning: true,
    stream: StreamProtocol::ThinkArgsTags,
    image_placeholders: ImagePlaceholders::MistralRows,
    text_prompt_bos: true,
};

impl std::str::FromStr for ChatFormat {
    type Err = TokenizerError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        Self::ALL.into_iter().find(|f| f.name() == s).ok_or_else(|| {
            TokenizerError::ChatFormat(format!("unknown chat format {s:?}"))
        })
    }
}

impl ChatFormat {
    pub const ALL: [ChatFormat; 3] = [ChatFormat::Qwen4, ChatFormat::Inkling2, ChatFormat::Mistral];

    /// The one capability table: every per-format difference is a row here.
    pub fn caps(self) -> &'static ChatFormatCaps {
        match self {
            ChatFormat::Qwen4 => &QWEN4_CAPS,
            ChatFormat::Inkling2 => &INKLING2_CAPS,
            ChatFormat::Mistral => &MISTRAL_CAPS,
        }
    }

    /// The order the template writes `messages` in, as indices (media parts are
    /// matched to their placeholders by position).
    pub fn message_order(self, messages: &[Message]) -> Result<Vec<usize>> {
        match self {
            ChatFormat::Mistral => mistral::message_order(messages),
            ChatFormat::Qwen4 | ChatFormat::Inkling2 => Ok((0..messages.len()).collect()),
        }
    }

    pub fn name(self) -> &'static str {
        self.caps().name
    }

    /// The control tokens the encoder and the parser cannot work without.
    /// Image and audio tokens are not among them: a text-only tokenizer lacks
    /// them.
    pub fn markers(self) -> &'static [&'static str] {
        self.caps().markers
    }

    /// The format of the tokenizer in `dir`, whose vocabulary `has` the
    /// control tokens: the one whose [`Self::markers`] are all there, or
    /// `declared` (`tokenizer_config.json`'s `tenyak_chat_format`, for a
    /// vocabulary too small to hold any).  Anything else is refused.
    pub(crate) fn detect(
        dir: &Path,
        has: impl Fn(&str) -> bool,
        declared: Option<&str>,
    ) -> Result<Self> {
        let complete: Vec<Self> = Self::ALL
            .into_iter()
            .filter(|f| f.markers().iter().all(|m| has(m)))
            .collect();
        let refuse = |why: String| Err(TokenizerError::ChatFormat(format!("{}: {why}", dir.display())));
        if let Some(name) = declared {
            let Ok(format) = name.parse::<Self>() else {
                let known = Self::ALL.map(Self::name).join(", ");
                return refuse(format!(
                    "unknown chat format {name:?} in tenyak_chat_format (known: {known})"
                ));
            };
            return match complete.iter().find(|&&f| f != format) {
                Some(other) => refuse(format!(
                    "tenyak_chat_format declares {name}, but the vocabulary holds {}'s control tokens",
                    other.name()
                )),
                None => Ok(format),
            };
        }
        match complete[..] {
            [format] => Ok(format),
            [] => {
                let lacks = Self::ALL.map(|f| {
                    let missing: Vec<&str> =
                        f.markers().iter().copied().filter(|m| !has(m)).collect();
                    format!("{} lacks {}", f.name(), missing.join(", "))
                });
                refuse(format!("unknown chat format: {}", lacks.join("; ")))
            }
            _ => {
                let both = complete.iter().map(|f| f.name()).collect::<Vec<_>>().join(" and ");
                refuse(format!("ambiguous chat format: both {both} control tokens"))
            }
        }
    }

    /// `load_as`'s check: the requested format's markers, or a matching
    /// `tenyak_chat_format` when the vocabulary holds no complete set.  The
    /// vocabulary may also match other formats (they share every marker);
    /// `format` decides.
    pub(crate) fn detect_as(
        dir: &Path,
        format: Self,
        has: impl Fn(&str) -> bool,
        declared: Option<&str>,
    ) -> Result<Self> {
        let refuse = |why: String| Err(TokenizerError::ChatFormat(format!("{}: {why}", dir.display())));
        if let Some(name) = declared {
            let Ok(d) = name.parse::<Self>() else {
                let known = Self::ALL.map(Self::name).join(", ");
                return refuse(format!(
                    "unknown chat format {name:?} in tenyak_chat_format (known: {known})"
                ));
            };
            if d != format {
                return refuse(format!(
                    "tenyak_chat_format declares {name}, but {} was requested",
                    format.name()
                ));
            }
        }
        let have_all = format.markers().iter().all(|m| has(m));
        if have_all {
            return Ok(format);
        }
        let any_complete = Self::ALL
            .into_iter()
            .any(|f| f.markers().iter().all(|m| has(m)));
        if !any_complete && declared == Some(format.name()) {
            return Ok(format);
        }
        let missing: Vec<&str> = format.markers().iter().copied().filter(|m| !has(m)).collect();
        refuse(format!("{} lacks {}", format.name(), missing.join(", ")))
    }

    /// End-of-turn special token name (`<|im_end|>` for Qwen4,
    /// `<|content_model_end_sampling|>` for Inkling2).
    pub fn end_of_turn_token(self) -> &'static str {
        self.caps().end_of_turn_token
    }

    /// Control token names that terminate generation for this format.
    pub fn stop_token_names(self) -> &'static [&'static str] {
        self.caps().stop_token_names
    }

    /// Reasoning delimiter token names `(open, close)`.
    pub fn reasoning_delimiters(self) -> (&'static str, &'static str) {
        self.caps().reasoning_delimiters
    }

    /// Whether `apply_chat_template` opens the reasoning block inside the prompt
    /// when thinking is enabled (`true` for Qwen4, `false` for Inkling2).
    pub fn opens_thinking_in_prompt(self) -> bool {
        self.caps().opens_thinking_in_prompt
    }

    /// Tool-call delimiter token names `(open, close)`.
    pub fn tool_delimiters(self) -> (&'static str, &'static str) {
        self.caps().tool_delimiters
    }

    /// Format-specific image placeholder special token name when `config.json`
    /// omits `image_token_id` (`<|unused_200054|>` for Inkling2).
    pub fn image_token_name(self) -> Option<&'static str> {
        self.caps().image_token_name
    }

    /// Image row separator token name when the layout uses one
    /// (`[IMG_BREAK]` for Mistral).
    pub fn image_break_token_name(self) -> Option<&'static str> {
        self.caps().image_break_token_name
    }

    /// Video end marker token name, if this format uses one (`<|vision_end|>`
    /// for Qwen4).
    pub fn vision_end_token(self) -> Option<&'static str> {
        self.caps().vision_end_token
    }

    /// Whether a rendered segment's text starts a message (for prefix-cache
    /// boundaries).
    pub fn is_role_start(self, text: &str) -> bool {
        let markers = &self.caps().role_start;
        markers.prefixes.iter().any(|p| text.starts_with(p))
            || markers.exact.contains(&text)
    }
}

/// The reasoning effort levels understood by the chat protocols.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReasoningEffort {
    XHigh,
    High,
    Medium,
    Low,
    Minimal,
    Off,
}

impl ReasoningEffort {
    pub fn as_str(&self) -> &'static str {
        match self {
            ReasoningEffort::XHigh => "xhigh",
            ReasoningEffort::High => "high",
            ReasoningEffort::Medium => "medium",
            ReasoningEffort::Low => "low",
            ReasoningEffort::Minimal => "minimal",
            ReasoningEffort::Off => "off",
        }
    }
}

impl std::str::FromStr for ReasoningEffort {
    type Err = TokenizerError;

    fn from_str(s: &str) -> std::result::Result<Self, Self::Err> {
        match s {
            "xhigh" | "max" => Ok(ReasoningEffort::XHigh),
            "high" => Ok(ReasoningEffort::High),
            "medium" => Ok(ReasoningEffort::Medium),
            "low" => Ok(ReasoningEffort::Low),
            "minimal" => Ok(ReasoningEffort::Minimal),
            "off" | "none" => Ok(ReasoningEffort::Off),
            other => Err(TokenizerError::Chat(format!(
                "unsupported reasoning_effort value: {other:?}, expected one of xhigh, max, high, medium, low, minimal, off, none"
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
    /// Tool-call id when the protocol carries one (Mistral `[CALL_ID]`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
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

/// The chat encoder.
pub struct ChatEncoder {
    format: ChatFormat,
}

impl ChatEncoder {
    /// Construct a chat encoder for the given [`ChatFormat`].
    pub fn with_format(format: ChatFormat) -> Self {
        ChatEncoder { format }
    }

    /// The chat format this encoder targets.
    pub fn format(&self) -> ChatFormat {
        self.format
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

    /// The instruction injected as a leading system turn (Qwen4 format).
    pub fn reasoning_instruction(effort: ReasoningEffort) -> String {
        format!("Reasoning effort is set to {}.", effort.as_str())
    }

    /// Render a conversation into segments.
    pub fn encode(&self, messages: &[Message], opts: &ChatOptions) -> Result<Vec<Segment>> {
        match self.format {
            ChatFormat::Qwen4 => qwen4::encode(messages, opts),
            ChatFormat::Inkling2 => inkling2::encode(messages, opts),
            ChatFormat::Mistral => mistral::encode(messages, opts),
        }
    }

    /// Normalise roles, reasoning aliases and `preserve_thinking` without
    /// reordering tool results.
    pub(crate) fn normalize_messages_basic(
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

        Ok(msgs)
    }

    /// Normalise roles, reasoning aliases and tool-result ordering.
    pub fn normalize_messages(
        messages: &[Message],
        preserve_thinking: bool,
    ) -> Result<Vec<Message>> {
        let msgs = Self::normalize_messages_basic(messages, preserve_thinking)?;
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
                    if tm.name.as_ref().and_then(Value::as_str).is_none_or(str::is_empty) {
                        if let Some(name) = name {
                            tm.name = Some(Value::String(name));
                        }
                    }
                    out.push(tm);
                }
            }
        }
        out
    }

    /// Normalise tool specs into the `{"type": "function", "function": {...}}`
    /// shape the Qwen4 protocol renders.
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

    pub(crate) fn tc_fields(tc: &Value) -> (String, Option<&Value>) {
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
    #[cfg(test)]
    pub(crate) fn normalize_arguments(arguments: Option<&Value>) -> Result<Vec<(String, String)>> {
        qwen4::normalize_arguments(arguments)
    }
}

/// Split a generated assistant response into content, reasoning and tool calls.
pub fn parse_assistant_response_ids_with_format(
    tok: &CoreBpe,
    ids: &[u32],
    format: ChatFormat,
) -> Result<ParsedResponse> {
    match format {
        ChatFormat::Qwen4 => qwen4::parse_response_ids(tok, ids),
        ChatFormat::Inkling2 => inkling2::parse_response_ids(tok, ids),
        ChatFormat::Mistral => mistral::parse_response_ids(tok, ids),
    }
}

// ---- shared helpers ---------------------------------------------------

/// Render text as data (control tokens are *not* recognised).
pub(crate) fn dt(segs: &mut Vec<Segment>, text: &str, tag: &str, trainable: bool) {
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
pub(crate) fn sp(segs: &mut Vec<Segment>, text: &str, tag: &str, trainable: bool) {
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

/// CPython's `str.strip()` whitespace set: Unicode `White_Space` plus the
/// four C0 separators U+001C..U+001F.
fn is_py_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

pub(crate) fn py_strip_start(s: &str) -> &str {
    s.trim_start_matches(is_py_space)
}

pub(crate) fn py_strip_end(s: &str) -> &str {
    s.trim_end_matches(is_py_space)
}

pub(crate) fn py_strip(s: &str) -> &str {
    py_strip_end(py_strip_start(s))
}

/// `str(value)` for the id-ish values the protocol compares as strings.
pub(crate) fn value_to_key(value: &Value) -> String {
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

/// The protocol's `_as_text`: strings verbatim, everything else as JSON.
pub(crate) fn as_text(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        other => py_dumps(other),
    }
}

/// The protocol's `_reasoning_to_text`.
pub(crate) fn reasoning_to_text(reasoning: Option<&Value>) -> String {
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

pub(crate) fn find_from(ids: &[u32], needle: u32, from: usize) -> Option<usize> {
    ids[from..].iter().position(|&x| x == needle).map(|p| p + from)
}

pub(crate) fn require_special(tok: &CoreBpe, content: &str) -> Result<u32> {
    tok.special_id(content)
        .ok_or_else(|| TokenizerError::Chat(format!("{content:?} is not a control token")))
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
            (None, Some(Minimal), Some(Minimal)),
            (None, Some(Low), Some(Low)),
            (None, Some(Medium), Some(Medium)),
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

    /// A temp tokenizer directory: the `tests/fixtures/chat/<case>` config
    /// beside 256 byte ranks, so the case's control tokens are ids 256+.
    struct Fixture(std::path::PathBuf);

    impl Fixture {
        fn new(test: &str, case: &str) -> Self {
            let root = Path::new(env!("CARGO_MANIFEST_DIR"));
            let dir = std::env::temp_dir()
                .join(format!("tenyak-chat-{test}-{case}-{}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let config = root.join("tests/fixtures/chat").join(case).join("tokenizer_config.json");
            std::fs::copy(&config, dir.join("tokenizer_config.json"))
                .unwrap_or_else(|e| panic!("{}: {e}", config.display()));
            let ranks = root.join("../../tools/oracle/tiny-qwen4-tokenizer/tiktoken.model");
            std::fs::copy(ranks, dir.join("tiktoken.model")).unwrap();
            Self(dir)
        }
    }

    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn chat_format_is_detected_or_refused() {
        use ChatFormat::*;
        for (case, want) in [("qwen4", Qwen4), ("inkling2", Inkling2), ("declared-qwen4", Qwen4)] {
            let f = Fixture::new("accept", case);
            let tok = crate::Tokenizer::load(&f.0).unwrap_or_else(|e| panic!("{case}: {e}"));
            assert_eq!(tok.chat_format(), want, "{case}");
        }
        let refused: &[(&str, &[&str])] = &[
            ("unknown", &["unknown chat format", "<|im_start|>", "<|message_model|>"]),
            ("partial-inkling2", &["inkling2 lacks <|message_model|>"]),
            ("both", &["ambiguous chat format"]),
            ("declared-conflict", &["declares qwen4, but", "inkling2"]),
            ("declared-unknown", &["\"llama3\"", "qwen4, inkling2"]),
            ("declared-not-string", &["tenyak_chat_format must be a string"]),
            ("class-only", &["unknown chat format"]),
        ];
        for (case, wants) in refused {
            let f = Fixture::new("refuse", case);
            let e = match crate::Tokenizer::load(&f.0) {
                Ok(tok) => panic!("{case}: accepted as {:?}", tok.chat_format()),
                Err(e) => e.to_string(),
            };
            let dir = f.0.display().to_string();
            for want in wants.iter().copied().chain([dir.as_str()]) {
                assert!(e.contains(want), "{case}: {want:?} not in {e:?}");
            }
        }
    }

    #[test]
    fn load_as_resolves_an_ambiguous_vocabulary_by_the_requested_format() {
        let f = Fixture::new("load-as", "both");
        assert!(
            crate::Tokenizer::load(&f.0).is_err(),
            "strict load must refuse an ambiguous directory"
        );
        for format in ChatFormat::ALL.into_iter().filter(|f| *f != ChatFormat::Mistral) {
            let tok = crate::Tokenizer::load_as(&f.0, format)
                .unwrap_or_else(|e| panic!("{}: {e}", format.name()));
            assert_eq!(tok.chat_format(), format);
        }
        // A declaration names the format when the vocabulary holds no
        // complete marker set, and contradicts a different request.
        let d = Fixture::new("load-as-declared", "declared-qwen4");
        let e = match crate::Tokenizer::load_as(&d.0, ChatFormat::Inkling2) {
            Ok(_) => panic!("declared qwen4 cannot load as inkling2"),
            Err(e) => e.to_string(),
        };
        assert!(e.contains("declares qwen4") && e.contains("inkling2 was requested"), "{e}");
        let tok = crate::Tokenizer::load_as(&d.0, ChatFormat::Qwen4).expect("declared qwen4");
        assert_eq!(tok.chat_format(), ChatFormat::Qwen4);
    }

    #[test]
    fn chat_format_names_round_trip() {
        for f in ChatFormat::ALL {
            assert_eq!(f.name().parse::<ChatFormat>().unwrap(), f);
        }
        assert!("Qwen4".parse::<ChatFormat>().is_err());
    }

    #[test]
    fn text_prompt_bos_is_mistral_only() {
        assert!(!ChatFormat::Qwen4.caps().text_prompt_bos);
        assert!(!ChatFormat::Inkling2.caps().text_prompt_bos);
        assert!(ChatFormat::Mistral.caps().text_prompt_bos);
        for case in ["qwen4", "inkling2"] {
            let f = Fixture::new("prompt-bos", case);
            let tok = crate::Tokenizer::load(&f.0).unwrap();
            assert_eq!(tok.encode_prompt("hello", true), tok.encode_ordinary("hello"), "{case}");
            assert_eq!(tok.encode_prompt("hello", false), tok.encode_ordinary("hello"), "{case}");
        }
    }

    /// Every marker a format is detected by is one its template writes.
    #[test]
    fn templates_use_every_marker() {
        let request = serde_json::json!({
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}],
            "messages": [
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "hi"},
                {"role": "assistant", "reasoning_content": "hm", "content": "ok",
                 "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": {"a": 1}}}]},
                {"role": "tool", "tool_call_id": "1", "content": "2"},
            ],
        });
        let (messages, opts) = crate::chat_request_from_json(&request).unwrap();
        for format in ChatFormat::ALL {
            let f = Fixture::new("markers", format.name());
            let tok = crate::Tokenizer::load(&f.0).unwrap();
            let ids = tok.apply_chat_template(&messages, &opts).unwrap();
            for marker in format.markers() {
                let id = tok.special_token_id(marker).unwrap();
                assert!(ids.contains(&id), "{}: {marker} not in the rendered ids", format.name());
            }
        }
    }

    #[test]
    fn image_placeholders_cover_all_three_layouts() {
        let img = 10u32;
        assert_eq!(
            ImagePlaceholders::SpatialMerge.expand([1, 4, 6], 2, img, None, None).unwrap(),
            vec![img; 6]
        );
        assert_eq!(
            ImagePlaceholders::GridCells.expand([1, 4, 6], 2, img, None, None).unwrap(),
            vec![img; 24]
        );
        let rows = ImagePlaceholders::MistralRows
            .expand([1, 4, 4], 2, img, Some(12), Some(13))
            .unwrap();
        assert_eq!(rows, vec![img, img, 12, img, img, 13]);
        assert_eq!(rows.len(), ImagePlaceholders::MistralRows.token_count([1, 4, 4], 2).unwrap());
        assert!(ImagePlaceholders::MistralRows.expand([1, 3, 4], 2, img, Some(12), Some(13)).is_err());
        assert!(ImagePlaceholders::MistralRows.expand([1, 4, 4], 2, img, None, Some(13)).is_err());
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
        let pairs =
            ChatEncoder::normalize_arguments(Some(&serde_json::json!("{\"a\": 1, \"b\": \"x\"}")))
                .unwrap();
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0], ("a".to_string(), "1".to_string()));

        let from_dict = serde_json::json!({"a": 1});
        let pairs = ChatEncoder::normalize_arguments(Some(&from_dict)).unwrap();
        assert_eq!(pairs, vec![("a".to_string(), "1".to_string())]);

        // strict: unparseable JSON is an error
        assert!(ChatEncoder::normalize_arguments(Some(&serde_json::json!("not json"))).is_err());
        // strict: a JSON scalar is not a valid argument container
        assert!(
            ChatEncoder::normalize_arguments(Some(&serde_json::json!("\"scalar\""))).is_err()
        );
        assert_eq!(from_string["a"], 1);
    }
}
