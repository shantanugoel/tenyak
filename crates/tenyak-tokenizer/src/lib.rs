//! The Qwen4 tokenizer for `tenyak-engine`.
//!
//! Two layers live here:
//!
//! * the **BPE** ([`Tokenizer::encode`] / [`Tokenizer::decode`]), implemented
//!   directly on the `tiktoken.model` ranks so the merge semantics are
//!   tiktoken's, not a re-implementation of some other library's;
//! * the **chat encoding protocol** ([`Tokenizer::apply_chat_template`]),
//!   a port of `models/qwen4-35b-a3b/encoding_qwen4.py`.
//!
//! The important subtlety: control tokens are *protocol delimiters*, not
//! text. The protocol renders a conversation into segments and only the
//! scaffolding segments recognise control tokens; user and assistant content
//! is tokenized as ordinary text. A literal `<think>` inside a user message
//! therefore stays ordinary text and does **not** become token 248068.
//!
//! The chat format ([`ChatFormat`]) is the one whose control tokens
//! ([`ChatFormat::markers`]) the vocabulary all holds.  `tokenizer_config.json`
//! may declare it instead, as `"tenyak_chat_format": "qwen4" | "inkling2"`,
//! for a synthetic vocabulary too small to hold any; `tokenizer_class` is no
//! declaration.  No complete set, both, or a declaration the vocabulary
//! contradicts is an error.  Where there is a model, its config names the
//! format (`ModelConfig::load_tokenizer` calls [`Tokenizer::load_as`] with
//! `ModelCaps::chat_format`), so formats that share markers stay loadable
//! while [`Tokenizer::load`] stays strict.
//!
//! ```no_run
//! use std::path::Path;
//! use tenyak_tokenizer::{ChatOptions, Message, Tokenizer};
//!
//! let tok = Tokenizer::load(Path::new("models/qwen4-35b-a3b")).unwrap();
//! let messages = vec![Message::new("user", "hello")];
//! let ids = tok.apply_chat_template(&messages, &ChatOptions::new()).unwrap();
//! ```

pub mod bpe;
pub mod chat;
pub mod error;
pub mod json;
mod segcache;
pub mod vocab;

use std::path::Path;
use std::sync::OnceLock;

use knobs::Ns;

pub use bpe::{CoreBpe, O200K_PAT_STR, PAT_STR};
pub use chat::{
    ChatEncoder, ChatFormat, ChatFormatCaps, ChatOptions, GrammarDialect, ImagePlaceholders,
    Message, ParsedResponse, ParsedToolCall, ReasoningEffort, RoleStartMarkers, Segment,
    StreamProtocol, IGNORE_INDEX,
};
pub use error::{Result, TokenizerError};
use segcache::SegmentCache;

/// A loaded tokenizer (Qwen4, Inkling-2-Mini or Mistral).
pub struct Tokenizer {
    bpe: CoreBpe,
    chat_format: ChatFormat,
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    pad_id: Option<u32>,
    seg_cache: Option<SegmentCache>,
}

impl Tokenizer {
    /// Load a tokenizer from a model directory, detecting its chat format
    /// strictly from the vocabulary's control tokens or a declaration.
    ///
    /// Supports Qwen4 `tiktoken.model`, Inkling-2-Mini `tiktoken/tokenizer.model`,
    /// HuggingFace `tokenizer.json` (ByteLevel BPE), and Mistral `tekken.json`.
    /// A directory whose vocabulary fits more than one format is refused: use
    /// [`Self::load_as`] when the model config names the format.
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_inner(dir, None)
    }

    /// Load a tokenizer for a model whose chat format is `format` (from
    /// `ModelCaps::chat_format`): the format's markers must all be present, or
    /// `tenyak_chat_format` must name the same format when the vocabulary
    /// holds no complete set.  Unlike [`Self::load`], the match need not be
    /// unique.  There is no fallback to another format.
    pub fn load_as(dir: &Path, format: ChatFormat) -> Result<Self> {
        Self::load_inner(dir, Some(format))
    }

    fn load_inner(dir: &Path, requested: Option<ChatFormat>) -> Result<Self> {
        let loaded = vocab::load_vocab_and_config(dir)?;
        let has = |m: &str| loaded.specials.iter().any(|(content, _)| content == m);
        let chat_format = match requested {
            Some(format) => ChatFormat::detect_as(
                dir,
                format,
                has,
                loaded.declared_format.as_deref(),
            )?,
            None => ChatFormat::detect(dir, has, loaded.declared_format.as_deref())?,
        };
        let bpe = CoreBpe::with_pattern_at(
            loaded.mergeable,
            loaded.specials,
            &loaded.pattern,
            loaded.base_id,
        )
        .map_err(TokenizerError::Vocab)?;
        let lookup = |token: Option<String>| -> Option<u32> {
            token.and_then(|t| bpe.special_id(&t))
        };
        Ok(Tokenizer {
            eos_id: lookup(loaded.eos_tok),
            bos_id: lookup(loaded.bos_tok),
            pad_id: lookup(loaded.pad_tok),
            chat_format,
            bpe,
            seg_cache: None,
        })
    }

    /// Keep the ids of chat segments, up to `cap_bytes` of text and ids, so a
    /// conversation that grows by a turn only encodes what is new.  The ids
    /// are the same with and without it; `0` leaves it off.  For a server:
    /// one-shot users have nothing to hit.
    pub fn with_segment_cache(mut self, cap_bytes: usize) -> Self {
        self.seg_cache = (cap_bytes > 0).then(|| SegmentCache::new(cap_bytes));
        self
    }

    /// `(hits, misses)` of the segment cache, if there is one.
    pub fn segment_cache_stats(&self) -> Option<(u64, u64)> {
        self.seg_cache.as_ref().map(SegmentCache::stats)
    }

    /// The chat template / response parsing format detected for this tokenizer.
    pub fn chat_format(&self) -> ChatFormat {
        self.chat_format
    }

    /// Encode text, recognising control tokens (the reference `encode`
    /// default).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.bpe.encode_with_specials(text)
    }

    /// Encode text without recognising control tokens.
    ///
    /// This is what the protocol uses for message content.
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        self.bpe.encode_ordinary(text)
    }

    /// Encode a plain text prompt for `/v1/completions` and `/tokenize`:
    /// tokenizers of this family (Mistral) put BOS in front unless
    /// `add_special_tokens` is false; Qwen4 and Inkling-2 add nothing.
    pub fn encode_prompt(&self, text: &str, add_special_tokens: bool) -> Vec<u32> {
        let mut ids = Vec::new();
        if add_special_tokens && self.chat_format.caps().text_prompt_bos {
            if let Some(bos) = self.bos_id {
                ids.push(bos);
            }
        }
        ids.extend(self.encode_ordinary(text));
        ids
    }

    /// Encode one protocol segment.
    pub fn tokenize_segment(&self, text: &str, allow_special: bool) -> Vec<u32> {
        if allow_special {
            self.bpe.encode_with_specials(text)
        } else {
            self.bpe.encode_ordinary(text)
        }
    }

    /// Decode ids back into text (UTF-8, invalid bytes become U+FFFD).
    pub fn decode(&self, ids: &[u32]) -> String {
        self.bpe.decode(ids)
    }

    /// Decode ids back into raw bytes.
    pub fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        self.bpe.decode_bytes(ids)
    }

    /// Render a conversation and tokenize it.
    ///
    /// Returns an error for malformed conversations (unknown role, broken tool
    /// spec, ...), mirroring the `ValueError`s of the reference protocol.
    pub fn apply_chat_template(
        &self,
        messages: &[Message],
        opts: &ChatOptions,
    ) -> Result<Vec<u32>> {
        let segments = self.render_segments(messages, opts)?;
        Ok(self.segments_to_tokens(&segments))
    }

    /// [`Tokenizer::apply_chat_template`], plus the positions in the ids where
    /// a message starts that a prefix cache may snapshot at, in order: where
    /// the leading system block (system messages, tool definitions, and
    /// reasoning instruction) ends, then where each later user message starts.
    pub fn apply_chat_template_with_boundaries(
        &self,
        messages: &[Message],
        opts: &ChatOptions,
    ) -> Result<(Vec<u32>, Vec<usize>)> {
        let segments = self.render_segments(messages, opts)?;
        let mut ids = Vec::new();
        let mut points = Vec::new();
        let mut in_system = true;
        self.for_each_segment_ids(&segments, |segment, segment_ids| {
            let is_role_start = segment.tag.ends_with("/role")
                && self.chat_format.is_role_start(&segment.text);
            if is_role_start {
                let role = segment.tag.split('/').next().unwrap_or("");
                if role != "sys" && (in_system || role == "user") {
                    points.push(ids.len());
                    in_system = false;
                }
            }
            ids.extend_from_slice(segment_ids);
        });
        Ok((ids, points))
    }

    /// Render a conversation into segments without tokenizing it.
    pub fn render_segments(
        &self,
        messages: &[Message],
        opts: &ChatOptions,
    ) -> Result<Vec<Segment>> {
        ChatEncoder::with_format(self.chat_format).encode(messages, opts)
    }

    /// Render the conversation as a single string (debugging aid).
    pub fn render_chat_string(&self, messages: &[Message], opts: &ChatOptions) -> Result<String> {
        Ok(self
            .render_segments(messages, opts)?
            .iter()
            .map(|s| s.text.as_str())
            .collect())
    }

    /// Tokenize a list of segments.
    pub fn segments_to_tokens(&self, segments: &[Segment]) -> Vec<u32> {
        let mut ids = Vec::new();
        self.for_each_segment_ids(segments, |_, segment_ids| ids.extend_from_slice(segment_ids));
        ids
    }

    /// Call `f` with every segment and its ids, in order.
    fn for_each_segment_ids(&self, segments: &[Segment], mut f: impl FnMut(&Segment, &[u32])) {
        let Some(cache) = &self.seg_cache else {
            for segment in segments {
                f(segment, &self.tokenize_segment(&segment.text, segment.allow_special));
            }
            return;
        };
        let held = cache.encode(segments, |text, special| self.tokenize_segment(text, special));
        // `TENYAK_CHECK=tokcache-check`: encode everything again and compare.
        static CHECK: OnceLock<bool> = OnceLock::new();
        let check = *CHECK.get_or_init(|| {
            knobs::ns::flag(Ns::Check, "tokcache-check")
        });
        for (i, (segment, ids)) in segments.iter().zip(&held).enumerate() {
            if check {
                let fresh = self.tokenize_segment(&segment.text, segment.allow_special);
                if fresh[..] != ids[..] {
                    eprintln!(
                        "[tenyak] token cache MISMATCH in segment {i} ({}, {} bytes): using the fresh ids",
                        segment.tag,
                        segment.text.len()
                    );
                    f(segment, &fresh);
                    continue;
                }
            }
            f(segment, ids);
        }
    }

    /// Render a conversation and produce `(ids, labels)` for training.
    ///
    /// Non-trainable tokens get [`IGNORE_INDEX`].
    pub fn apply_chat_template_with_labels(
        &self,
        messages: &[Message],
        opts: &ChatOptions,
    ) -> Result<(Vec<u32>, Vec<i64>)> {
        let segments = self.render_segments(messages, opts)?;
        let mut ids = Vec::new();
        let mut labels = Vec::new();
        for segment in &segments {
            let toks = self.tokenize_segment(&segment.text, segment.allow_special);
            ids.extend(&toks);
            if segment.trainable {
                labels.extend(toks.iter().map(|&t| t as i64));
            } else {
                labels.extend(std::iter::repeat_n(IGNORE_INDEX, toks.len()));
            }
        }
        Ok((ids, labels))
    }

    /// Split generated tokens into content, reasoning content and tool calls.
    pub fn parse_assistant_response_ids(&self, ids: &[u32]) -> Result<ParsedResponse> {
        chat::parse_assistant_response_ids_with_format(&self.bpe, ids, self.chat_format)
    }

    /// The id of a special token, given its literal content.
    pub fn special_token_id(&self, content: &str) -> Option<u32> {
        self.bpe.special_id(content)
    }

    /// All special tokens as `(content, id)` pairs.
    pub fn special_tokens(&self) -> Vec<(&str, u32)> {
        self.bpe.special_tokens()
    }

    /// The end-of-sequence token (`<|im_end|>` for Qwen4).
    pub fn eos_id(&self) -> Option<u32> {
        self.eos_id
    }

    /// The beginning-of-sequence token (`None` for Qwen4).
    pub fn bos_id(&self) -> Option<u32> {
        self.bos_id
    }

    /// The padding token (`<|endoftext|>` for Qwen4).
    pub fn pad_id(&self) -> Option<u32> {
        self.pad_id
    }

    /// Total vocabulary size (mergeable + special).
    pub fn vocab_size(&self) -> usize {
        self.bpe.vocab_size()
    }

    /// Number of mergeable (non-special) tokens.
    pub fn num_base_tokens(&self) -> usize {
        self.bpe.num_base_tokens()
    }

    /// The underlying BPE engine.
    pub fn core(&self) -> &CoreBpe {
        &self.bpe
    }
}

/// A chat request file (`{"messages": [...], "tools": [...],
/// "add_generation_prompt": .., "enable_thinking": .., "reasoning_effort": ..,
/// "preserve_thinking": ..}`, every key optional) as messages and options:
/// what `tenyak-tokenize chat` and the benchmarks' `.json` prompts read.
pub fn chat_request_from_json(
    value: &serde_json::Value,
) -> std::result::Result<(Vec<Message>, ChatOptions), String> {
    use serde_json::Value;

    let messages = match value.get("messages") {
        Some(Value::Array(items)) => items
            .iter()
            .map(|m| Message::from_value(m).map_err(|e| e.to_string()))
            .collect::<std::result::Result<Vec<_>, _>>()?,
        Some(_) => return Err("\"messages\" must be an array".to_string()),
        None => Vec::new(),
    };

    let tools = match value.get("tools") {
        Some(Value::Array(items)) => Some(items.clone()),
        Some(Value::Null) | None => None,
        Some(_) => return Err("\"tools\" must be an array".to_string()),
    };

    let add_generation_prompt = value
        .get("add_generation_prompt")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let enable_thinking = value.get("enable_thinking").and_then(Value::as_bool);
    let reasoning_effort = match value.get("reasoning_effort") {
        Some(Value::String(s)) => Some(s.parse::<ReasoningEffort>().map_err(|e| e.to_string())?),
        Some(Value::Null) | None => None,
        Some(other) => return Err(format!("\"reasoning_effort\" must be a string, got {other}")),
    };
    let preserve_thinking = value.get("preserve_thinking").and_then(Value::as_bool);

    Ok((
        messages,
        ChatOptions {
            tools,
            add_generation_prompt,
            enable_thinking,
            reasoning_effort,
            preserve_thinking,
        },
    ))
}
