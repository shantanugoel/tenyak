//! Loading of the Qwen4 vocabulary: the tiktoken BPE ranks plus the reserved
//! special-token slots.
//!
//! `tiktoken.model` is a text file with one `<base64 token> <rank>` pair per
//! line (the token is the raw byte string, base64 encoded). The ranks are
//! contiguous and start at 0, so token id == rank for the mergeable part of
//! the vocabulary.

use std::collections::HashMap;
use std::path::Path;

use crate::error::{Result, TokenizerError};

/// Number of reserved special-token slots appended after the mergeable ranks.
///
/// Mirrors `Qwen4Tokenizer.num_reserved_special_tokens` in the reference
/// implementation (`refdata/tokenizer-ref/tokenization_qwen4.py`). The resulting
/// vocabulary size is 248044 + 276 = 248320.
pub const NUM_RESERVED_SPECIAL_TOKENS: usize = 276;

/// Special tokens that the Qwen4 chat protocol relies on.
pub const IM_START: &str = "<|im_start|>";
pub const IM_END: &str = "<|im_end|>";
pub const THINK_O: &str = "<think>";
pub const THINK_C: &str = "</think>";
pub const TOOL_CALL_O: &str = "<tool_call>";
pub const TOOL_CALL_C: &str = "</tool_call>";
pub const TOOL_RESPONSE_O: &str = "<tool_response>";
pub const TOOL_RESPONSE_C: &str = "</tool_response>";
pub const VISION_START: &str = "<|vision_start|>";
pub const VISION_END: &str = "<|vision_end|>";
pub const IMAGE_PAD: &str = "<|image_pad|>";
pub const VIDEO_PAD: &str = "<|video_pad|>";
pub const AUDIO_START: &str = "<|audio_start|>";
pub const AUDIO_END: &str = "<|audio_end|>";
pub const AUDIO_PAD: &str = "<|audio_pad|>";

/// The special tokens that `tokenizer_config.json` lists explicitly.
///
/// Used as a fallback when the config file is not available next to the
/// vocabulary. Ids are the Qwen4 ones.
pub const KNOWN_SPECIALS: &[(&str, u32)] = &[
    ("<|endoftext|>", 248044),
    ("<|im_start|>", 248045),
    ("<|im_end|>", 248046),
    ("<|object_ref_start|>", 248047),
    ("<|object_ref_end|>", 248048),
    ("<|box_start|>", 248049),
    ("<|box_end|>", 248050),
    ("<|quad_start|>", 248051),
    ("<|quad_end|>", 248052),
    ("<|vision_start|>", 248053),
    ("<|vision_end|>", 248054),
    ("<|vision_pad|>", 248055),
    ("<|image_pad|>", 248056),
    ("<|video_pad|>", 248057),
    ("<tool_call>", 248058),
    ("</tool_call>", 248059),
    ("<|fim_prefix|>", 248060),
    ("<|fim_middle|>", 248061),
    ("<|fim_suffix|>", 248062),
    ("<|fim_pad|>", 248063),
    ("<|repo_name|>", 248064),
    ("<|file_sep|>", 248065),
    ("<tool_response>", 248066),
    ("</tool_response>", 248067),
    ("<think>", 248068),
    ("</think>", 248069),
    ("<|audio_start|>", 248070),
    ("<|audio_end|>", 248071),
    ("<tts_pad>", 248072),
    ("<tts_text_bos>", 248073),
    ("<tts_text_eod>", 248074),
    ("<tts_text_bos_single>", 248075),
    ("<|audio_pad|>", 248076),
];

/// Decode standard base64 (with `=` padding). Returns `None` on invalid input.
pub fn base64_decode(input: &str) -> Option<Vec<u8>> {
    fn val(c: u8) -> Option<u32> {
        match c {
            b'A'..=b'Z' => Some((c - b'A') as u32),
            b'a'..=b'z' => Some((c - b'a') as u32 + 26),
            b'0'..=b'9' => Some((c - b'0') as u32 + 52),
            b'+' => Some(62),
            b'/' => Some(63),
            _ => None,
        }
    }

    let bytes = input.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return None;
    }
    let mut out = Vec::with_capacity(bytes.len() / 4 * 3);
    let mut i = 0;
    while i < bytes.len() {
        let chunk = &bytes[i..i + 4];
        let pad = chunk.iter().filter(|&&c| c == b'=').count();
        if pad > 2 {
            return None;
        }
        let mut acc: u32 = 0;
        for (j, &c) in chunk.iter().enumerate() {
            if c == b'=' {
                // Padding is only allowed in the last two positions.
                if j < 2 || i + 4 != bytes.len() {
                    return None;
                }
                acc <<= 6;
                continue;
            }
            acc = (acc << 6) | val(c)?;
        }
        out.push((acc >> 16) as u8);
        if pad < 2 {
            out.push((acc >> 8) as u8);
        }
        if pad < 1 {
            out.push(acc as u8);
        }
        i += 4;
    }
    Some(out)
}

/// Parse a `tiktoken.model` file into `rank -> token bytes`.
///
/// The reference file has contiguous ranks starting at zero; we verify that
/// because token ids are the ranks.
pub fn parse_tiktoken_bpe(contents: &[u8]) -> Result<Vec<Vec<u8>>> {
    let text = std::str::from_utf8(contents)
        .map_err(|e| TokenizerError::Vocab(format!("tiktoken.model is not utf-8: {e}")))?;
    let mut by_rank: HashMap<u32, Vec<u8>> = HashMap::new();
    for (lineno, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let mut parts = line.split_whitespace();
        let b64 = parts
            .next()
            .ok_or_else(|| TokenizerError::Vocab(format!("line {}: missing token", lineno + 1)))?;
        let rank_str = parts.next().ok_or_else(|| {
            TokenizerError::Vocab(format!("line {}: missing rank", lineno + 1))
        })?;
        if parts.next().is_some() {
            return Err(TokenizerError::Vocab(format!(
                "line {}: unexpected trailing fields",
                lineno + 1
            )));
        }
        let rank: u32 = rank_str.parse().map_err(|_| {
            TokenizerError::Vocab(format!("line {}: bad rank {rank_str:?}", lineno + 1))
        })?;
        let token = base64_decode(b64).ok_or_else(|| {
            TokenizerError::Vocab(format!("line {}: bad base64 {b64:?}", lineno + 1))
        })?;
        if by_rank.insert(rank, token).is_some() {
            return Err(TokenizerError::Vocab(format!(
                "line {}: duplicate rank {rank}",
                lineno + 1
            )));
        }
    }
    let n = by_rank.len();
    let mut out: Vec<Vec<u8>> = Vec::with_capacity(n);
    for rank in 0..n as u32 {
        out.push(by_rank.remove(&rank).ok_or_else(|| {
            TokenizerError::Vocab(format!("vocabulary ranks are not contiguous: missing {rank}"))
        })?);
    }
    if !by_rank.is_empty() {
        return Err(TokenizerError::Vocab(
            "vocabulary ranks are not contiguous".to_string(),
        ));
    }
    Ok(out)
}

/// The reserved special-token table: `content -> id`.
///
/// Reproduces the reference construction exactly: every id in
/// `[num_base_tokens, num_base_tokens + NUM_RESERVED_SPECIAL_TOKENS)` gets a
/// slot; ids that the config file does not name get the placeholder
/// `<|reserved_token_{id}|>`.
pub fn build_special_tokens(
    known: &HashMap<u32, String>,
    num_base_tokens: usize,
) -> Vec<(String, u32)> {
    let first = num_base_tokens as u32;
    let last = first + NUM_RESERVED_SPECIAL_TOKENS as u32;
    let mut out = Vec::with_capacity(NUM_RESERVED_SPECIAL_TOKENS);
    for id in first..last {
        let content = known
            .get(&id)
            .cloned()
            .unwrap_or_else(|| format!("<|reserved_token_{id}|>"));
        out.push((content, id));
    }
    out
}

/// Read `added_tokens_decoder` out of a `tokenizer_config.json` document.
pub fn parse_added_tokens(
    config: &serde_json::Value,
) -> Result<HashMap<u32, String>> {
    let mut out = HashMap::new();
    if let Some(added) = config.get("added_tokens_decoder") {
        let obj = added.as_object().ok_or_else(|| {
            TokenizerError::Config("added_tokens_decoder must be an object".to_string())
        })?;
        for (key, value) in obj {
            let id: u32 = key.parse().map_err(|_| {
                TokenizerError::Config(format!("added_tokens_decoder key {key:?} is not an id"))
            })?;
            let content = match value {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Object(o) => o
                    .get("content")
                    .and_then(|c| c.as_str())
                    .ok_or_else(|| {
                        TokenizerError::Config(format!("added token {id} has no content"))
                    })?
                    .to_string(),
                _ => {
                    return Err(TokenizerError::Config(format!(
                        "added token {id} has an unsupported value"
                    )))
                }
            };
            out.insert(id, content);
        }
    }
    Ok(out)
}

/// The fallback special-token table, used when `tokenizer_config.json` is absent.
pub fn known_specials_fallback() -> HashMap<u32, String> {
    KNOWN_SPECIALS
        .iter()
        .map(|(c, id)| (*id, (*c).to_string()))
        .collect()
}

/// Read a string field such as `eos_token` from the config, if present.
pub fn config_token(config: &serde_json::Value, key: &str) -> Option<String> {
    match config.get(key) {
        Some(serde_json::Value::String(s)) => Some(s.clone()),
        Some(serde_json::Value::Object(o)) => o.get("content").and_then(|c| c.as_str()).map(str::to_string),
        _ => None,
    }
}

/// Read the vocabulary file from a model directory.
pub fn read_vocab_file(dir: &Path) -> Result<Vec<Vec<u8>>> {
    let path = dir.join("tiktoken.model");
    let contents = std::fs::read(&path)?;
    parse_tiktoken_bpe(&contents)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_roundtrip() {
        assert_eq!(base64_decode("IQ==").unwrap(), b"!");
        assert_eq!(base64_decode("Ig==").unwrap(), b"\"");
        assert_eq!(base64_decode("aGk=").unwrap(), b"hi");
        assert_eq!(base64_decode("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64_decode("aGVsbG8h").unwrap(), b"hello!");
        assert_eq!(base64_decode("").unwrap(), b"");
        assert!(base64_decode("a").is_none());
        assert!(base64_decode("a===").is_none());
        assert!(base64_decode("!!!!").is_none());
    }

    #[test]
    fn parses_tiny_vocab() {
        let vocab = b"IQ== 0\nIg== 1\nIw== 2\n";
        let parsed = parse_tiktoken_bpe(vocab).unwrap();
        assert_eq!(parsed.len(), 3);
        assert_eq!(parsed[0], b"!");
        assert_eq!(parsed[2], b"#");
    }

    #[test]
    fn rejects_non_contiguous_ranks() {
        let vocab = b"IQ== 0\nIw== 2\n";
        assert!(parse_tiktoken_bpe(vocab).is_err());
    }
}
