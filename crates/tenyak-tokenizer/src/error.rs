//! Error type shared by the tokenizer and the chat protocol.

use std::fmt;

#[derive(Debug)]
pub enum TokenizerError {
    /// Filesystem failure while loading the vocabulary.
    Io(std::io::Error),
    /// The `tiktoken.model` file is malformed.
    Vocab(String),
    /// `tokenizer_config.json` is malformed.
    Config(String),
    /// The chat protocol rejected the input (bad role, bad tool spec, ...).
    Chat(String),
    /// The tokenizer's chat format is unknown, ambiguous or misdeclared.  The
    /// message names the directory.
    ChatFormat(String),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenizerError::Io(e) => write!(f, "io error: {e}"),
            TokenizerError::Vocab(m) => write!(f, "vocab error: {m}"),
            TokenizerError::Config(m) => write!(f, "tokenizer config error: {m}"),
            TokenizerError::Chat(m) => write!(f, "chat protocol error: {m}"),
            TokenizerError::ChatFormat(m) => write!(f, "{m}"),
        }
    }
}

impl std::error::Error for TokenizerError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            TokenizerError::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for TokenizerError {
    fn from(e: std::io::Error) -> Self {
        TokenizerError::Io(e)
    }
}

impl From<serde_json::Error> for TokenizerError {
    fn from(e: serde_json::Error) -> Self {
        TokenizerError::Config(e.to_string())
    }
}

pub type Result<T> = std::result::Result<T, TokenizerError>;

pub(crate) fn chat_err<T>(msg: impl Into<String>) -> Result<T> {
    Err(TokenizerError::Chat(msg.into()))
}
