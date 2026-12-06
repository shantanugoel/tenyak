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
pub mod vocab;

use std::path::Path;

pub use bpe::CoreBpe;
pub use chat::{
    ChatEncoder, ChatOptions, Message, ParsedResponse, ParsedToolCall, ReasoningEffort, Segment,
    IGNORE_INDEX,
};
pub use error::{Result, TokenizerError};

use vocab::IM_END;

/// A loaded Qwen4 tokenizer.
pub struct Tokenizer {
    bpe: CoreBpe,
    bos_id: Option<u32>,
    eos_id: Option<u32>,
    pad_id: Option<u32>,
}

impl Tokenizer {
    /// Load a tokenizer from a model directory.
    ///
    /// Reads `tiktoken.model` (required) and `tokenizer_config.json`
    /// (optional, but it carries the names of the reserved special tokens).
    pub fn load(dir: &Path) -> Result<Self> {
        let mergeable = vocab::read_vocab_file(dir)?;
        let n_base = mergeable.len();

        let config_path = dir.join("tokenizer_config.json");
        let (known, eos_tok, bos_tok, pad_tok) = if config_path.exists() {
            let bytes = std::fs::read(&config_path)?;
            let config: serde_json::Value = serde_json::from_slice(&bytes)?;
            (
                vocab::parse_added_tokens(&config)?,
                vocab::config_token(&config, "eos_token"),
                vocab::config_token(&config, "bos_token"),
                vocab::config_token(&config, "pad_token"),
            )
        } else {
            (
                vocab::known_specials_fallback(),
                Some(IM_END.to_string()),
                None,
                Some("<|endoftext|>".to_string()),
            )
        };

        let specials = vocab::build_special_tokens(&known, n_base);
        let bpe = CoreBpe::new(mergeable, specials).map_err(TokenizerError::Vocab)?;

        let lookup = |token: Option<String>| -> Option<u32> {
            token.and_then(|t| bpe.special_id(&t))
        };
        Ok(Tokenizer {
            eos_id: lookup(eos_tok),
            bos_id: lookup(bos_tok),
            pad_id: lookup(pad_tok),
            bpe,
        })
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
    /// the leading system block (system messages and the tool definitions)
    /// ends, then where each later user message starts.  Each one is the
    /// position of a `<|im_start|>`.
    pub fn apply_chat_template_with_boundaries(
        &self,
        messages: &[Message],
        opts: &ChatOptions,
    ) -> Result<(Vec<u32>, Vec<usize>)> {
        let segments = self.render_segments(messages, opts)?;
        let mut ids = Vec::new();
        let mut points = Vec::new();
        let mut in_system = true;
        for segment in &segments {
            if segment.tag.ends_with("/role") && segment.text.starts_with(vocab::IM_START) {
                let role = segment.tag.split('/').next().unwrap_or("");
                if role != "sys" && (in_system || role == "user") {
                    points.push(ids.len());
                    in_system = false;
                }
            }
            ids.extend(self.tokenize_segment(&segment.text, segment.allow_special));
        }
        Ok((ids, points))
    }

    /// Render a conversation into segments without tokenizing it.
    pub fn render_segments(
        &self,
        messages: &[Message],
        opts: &ChatOptions,
    ) -> Result<Vec<Segment>> {
        ChatEncoder::new(&self.bpe).encode(messages, opts)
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
        for segment in segments {
            ids.extend(self.tokenize_segment(&segment.text, segment.allow_special));
        }
        ids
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
        chat::parse_assistant_response_ids(&self.bpe, ids)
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
