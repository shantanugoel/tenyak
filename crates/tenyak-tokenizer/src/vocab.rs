//! Loading of BPE vocabularies: Qwen4 `tiktoken.model`, Inkling-2-Mini
//! `tiktoken/tokenizer.model`, HuggingFace ByteLevel BPE `tokenizer.json`, and
//! Mistral's `tekken.json`.

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;

use crate::bpe::{O200K_PAT_STR, PAT_STR};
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

/// Special tokens that the Inkling-2 chat protocol relies on.
pub const MESSAGE_USER: &str = "<|message_user|>";
pub const MESSAGE_MODEL: &str = "<|message_model|>";
pub const MESSAGE_SYSTEM: &str = "<|message_system|>";
pub const MESSAGE_TOOL: &str = "<|message_tool|>";
pub const CONTENT_TEXT: &str = "<|content_text|>";
pub const CONTENT_IMAGE: &str = "<|content_image|>";
pub const CONTENT_MODEL_END_SAMPLING: &str = "<|content_model_end_sampling|>";
pub const CONTENT_THINKING: &str = "<|content_thinking|>";
pub const END_MESSAGE: &str = "<|end_message|>";
pub const CONTENT_TOOL_ERROR: &str = "<|content_tool_error|>";
pub const CONTENT_XML: &str = "<|content_xml|>";
pub const CONTENT_INVOKE_TOOL_JSON: &str = "<|content_invoke_tool_json|>";
pub const CONTENT_INVOKE_TOOL_TEXT: &str = "<|content_invoke_tool_text|>";
pub const INKLING_IMAGE_TOKEN: &str = "<|unused_200054|>";

/// Special tokens that the Mistral v15 chat protocol relies on.
pub const MISTRAL_BOS: &str = "<s>";
pub const MISTRAL_EOS: &str = "</s>";
pub const MISTRAL_INST_O: &str = "[INST]";
pub const MISTRAL_INST_C: &str = "[/INST]";
pub const MISTRAL_SYSTEM_O: &str = "[SYSTEM_PROMPT]";
pub const MISTRAL_SYSTEM_C: &str = "[/SYSTEM_PROMPT]";
pub const MISTRAL_TOOLS_O: &str = "[AVAILABLE_TOOLS]";
pub const MISTRAL_TOOLS_C: &str = "[/AVAILABLE_TOOLS]";
pub const MISTRAL_TOOL_RESULTS_O: &str = "[TOOL_RESULTS]";
pub const MISTRAL_TOOL_RESULTS_C: &str = "[/TOOL_RESULTS]";
pub const MISTRAL_TOOL_CALLS: &str = "[TOOL_CALLS]";
pub const MISTRAL_ARGS: &str = "[ARGS]";
pub const MISTRAL_CALL_ID: &str = "[CALL_ID]";
pub const MISTRAL_THINK_O: &str = "[THINK]";
pub const MISTRAL_THINK_C: &str = "[/THINK]";
pub const MISTRAL_SETTINGS_O: &str = "[MODEL_SETTINGS]";
pub const MISTRAL_SETTINGS_C: &str = "[/MODEL_SETTINGS]";
pub const MISTRAL_IMG: &str = "[IMG]";
pub const MISTRAL_IMG_BREAK: &str = "[IMG_BREAK]";
pub const MISTRAL_IMG_END: &str = "[IMG_END]";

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

/// Everything loaded from a model directory needed to construct a `Tokenizer`.
pub struct LoadedVocab {
    pub mergeable: Vec<Vec<u8>>,
    pub specials: Vec<(String, u32)>,
    pub pattern: String,
    pub eos_tok: Option<String>,
    pub bos_tok: Option<String>,
    pub pad_tok: Option<String>,
    /// `tokenizer_config.json`'s `tenyak_chat_format`.
    pub declared_format: Option<String>,
    /// Token id of mergeable rank 0 (0 for tiktoken/tokenizer.json; the
    /// special-token count for Mistral Tekken, whose specials come first).
    pub base_id: u32,
}

/// Whether `dir` holds any vocabulary file [`load_vocab_and_config`] reads.
pub fn has_vocab(dir: &Path) -> bool {
    ["tiktoken.model", "tiktoken/tokenizer.model", "tokenizer.json", "tekken.json"]
        .iter()
        .any(|f| dir.join(f).exists())
}

/// Load a Mistral `tekken.json` (version v15) vocabulary.
///
/// Tekken's ids put the `default_num_special_tokens` special tokens first, at
/// their own ranks (`0..1000`; e.g. `1 = <s>`, `2 = </s>`, `3 = [INST]`,
/// `34 = [THINK]`), and offset every mergeable rank by that count
/// (`id = rank + 1000`), matching `mistral_common.Tekkenizer.encode`
/// (`[t + self._num_special_tokens for t in ...]`).
fn load_tekken_vocab(path: &Path) -> Result<LoadedVocab> {
    let err = |msg: String| TokenizerError::Vocab(format!("{}: {msg}", path.display()));
    let bytes = std::fs::read(path)?;
    let root: Value = serde_json::from_slice(&bytes).map_err(|e| err(e.to_string()))?;
    let config = root
        .get("config")
        .and_then(Value::as_object)
        .ok_or_else(|| err("missing config object".to_string()))?;
    let version = config
        .get("version")
        .and_then(Value::as_str)
        .ok_or_else(|| err("missing config.version".to_string()))?;
    if version != "v15" {
        return Err(err(format!("unsupported tekken version {version:?} (expected \"v15\")")));
    }
    let pattern = config
        .get("pattern")
        .and_then(Value::as_str)
        .ok_or_else(|| err("missing config.pattern".to_string()))?;
    let vocab_size = config
        .get("default_vocab_size")
        .and_then(Value::as_u64)
        .ok_or_else(|| err("missing config.default_vocab_size".to_string()))? as usize;
    let num_special_tokens = config
        .get("default_num_special_tokens")
        .and_then(Value::as_u64)
        .ok_or_else(|| err("missing config.default_num_special_tokens".to_string()))?
        as usize;
    if num_special_tokens > vocab_size {
        return Err(err(format!(
            "default_num_special_tokens {num_special_tokens} exceeds default_vocab_size {vocab_size}"
        )));
    }

    let special_entries = root
        .get("special_tokens")
        .and_then(Value::as_array)
        .ok_or_else(|| err("missing special_tokens array".to_string()))?;
    if special_entries.len() > num_special_tokens {
        return Err(err(format!(
            "{} special_tokens entries exceed default_num_special_tokens {num_special_tokens}",
            special_entries.len()
        )));
    }
    let mut specials: Vec<(String, u32)> = Vec::with_capacity(num_special_tokens);
    for (i, entry) in special_entries.iter().enumerate() {
        let rank = entry
            .get("rank")
            .and_then(Value::as_u64)
            .and_then(|r| u32::try_from(r).ok())
            .ok_or_else(|| err(format!("special_tokens[{i}] missing valid rank")))?;
        if rank as usize != i {
            return Err(err(format!(
                "special_tokens[{i}] has rank {rank}; expected contiguous ranks from 0"
            )));
        }
        let token_str = entry
            .get("token_str")
            .and_then(Value::as_str)
            .ok_or_else(|| err(format!("special_tokens[{i}] missing token_str")))?
            .to_string();
        specials.push((token_str, rank));
    }
    for rank in specials.len()..num_special_tokens {
        specials.push((format!("<SPECIAL_{rank}>"), rank as u32));
    }

    let vocab_entries = root
        .get("vocab")
        .and_then(Value::as_array)
        .ok_or_else(|| err("missing vocab array".to_string()))?;
    let inner_vocab_size = vocab_size - num_special_tokens;
    if vocab_entries.len() < inner_vocab_size {
        return Err(err(format!(
            "vocab has {} entries, fewer than the {inner_vocab_size} mergeable ranks",
            vocab_entries.len()
        )));
    }
    let mut mergeable: Vec<Vec<u8>> = Vec::with_capacity(inner_vocab_size);
    for (i, entry) in vocab_entries[..inner_vocab_size].iter().enumerate() {
        let rank = entry
            .get("rank")
            .and_then(Value::as_u64)
            .and_then(|r| u32::try_from(r).ok())
            .ok_or_else(|| err(format!("vocab[{i}] missing valid rank")))?;
        if rank as usize != i {
            return Err(err(format!(
                "vocab[{i}] has rank {rank}; expected contiguous ranks from 0"
            )));
        }
        let b64 = entry
            .get("token_bytes")
            .and_then(Value::as_str)
            .ok_or_else(|| err(format!("vocab[{i}] missing token_bytes")))?;
        let token = base64_decode(b64)
            .ok_or_else(|| err(format!("vocab[{i}] has invalid base64 token_bytes")))?;
        mergeable.push(token);
    }

    let special_named = |name: &str| {
        specials
            .iter()
            .find(|(content, _)| content == name)
            .map(|(content, _)| content.clone())
    };
    let eos_tok = special_named("</s>");
    let bos_tok = special_named("<s>");
    let pad_tok = special_named("<pad>");

    Ok(LoadedVocab {
        mergeable,
        specials,
        pattern: pattern.to_string(),
        eos_tok,
        bos_tok,
        pad_tok,
        declared_format: None,
        base_id: num_special_tokens as u32,
    })
}

/// Load vocabulary, special tokens, pre-tokenizer pattern, and metadata from a
/// model directory.
///
/// Supports:
/// - `tiktoken.model` (Qwen4 root layout) or `tiktoken/tokenizer.model` (Inkling-2-Mini)
/// - HuggingFace `tokenizer.json` (ByteLevel BPE) when no tiktoken file is present
///
/// Overlapping `added_tokens_decoder` / `added_tokens` IDs at the end of the
/// mergeable ranks are split out of `mergeable` into `specials`. Qwen4's 276
/// reserved special-token slots are only appended when loading Qwen4's root
/// `tiktoken.model` layout without overlapping specials.
pub fn load_vocab_and_config(dir: &Path) -> Result<LoadedVocab> {
    let tekken_path = dir.join("tekken.json");
    if tekken_path.is_file() {
        return load_tekken_vocab(&tekken_path);
    }

    let config_path = dir.join("tokenizer_config.json");
    let config = if config_path.exists() {
        let bytes = std::fs::read(&config_path)?;
        Some(serde_json::from_slice::<Value>(&bytes)?)
    } else {
        None
    };

    let declared_format = match config.as_ref().and_then(|c| c.get("tenyak_chat_format")) {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => Some(s.clone()),
        Some(_) => {
            return Err(TokenizerError::Config(format!(
                "{}: tenyak_chat_format must be a string",
                config_path.display()
            )))
        }
    };

    let special_map_path = dir.join("special_tokens_map.json");
    let special_map = if special_map_path.exists() {
        let bytes = std::fs::read(&special_map_path)?;
        Some(serde_json::from_slice::<Value>(&bytes)?)
    } else {
        None
    };

    let mut eos_tok = config.as_ref().and_then(|c| config_token(c, "eos_token"));
    let mut bos_tok = config.as_ref().and_then(|c| config_token(c, "bos_token"));
    let mut pad_tok = config.as_ref().and_then(|c| config_token(c, "pad_token"));
    if let Some(sm) = &special_map {
        eos_tok = eos_tok.or_else(|| config_token(sm, "eos_token"));
        bos_tok = bos_tok.or_else(|| config_token(sm, "bos_token"));
        pad_tok = pad_tok.or_else(|| config_token(sm, "pad_token"));
    }

    let mut known: HashMap<u32, String> = match &config {
        Some(cfg) => parse_added_tokens(cfg)?,
        None => HashMap::new(),
    };

    let tokenizer_json_path = dir.join("tokenizer.json");
    let tj = if tokenizer_json_path.exists() {
        let bytes = std::fs::read(&tokenizer_json_path)?;
        Some(serde_json::from_slice::<Value>(&bytes)?)
    } else {
        None
    };

    let extracted_pattern = tj.as_ref().and_then(extract_pre_tokenizer_pattern);
    if let Some(tj_val) = &tj {
        for (id, content) in parse_hf_added_tokens(tj_val)? {
            known.entry(id).or_insert(content);
        }
    }

    let root_tiktoken = dir.join("tiktoken.model");
    let sub_tiktoken = dir.join("tiktoken").join("tokenizer.model");
    let tiktoken_path = if root_tiktoken.exists() {
        Some((&root_tiktoken, true))
    } else if sub_tiktoken.exists() {
        Some((&sub_tiktoken, false))
    } else {
        None
    };

    let (mergeable, specials) = match tiktoken_path {
        Some((path, at_root)) => {
            let contents = std::fs::read(path)?;
            let mut mergeable = parse_tiktoken_bpe(&contents)?;
            let n_ranks = mergeable.len();

            if config.is_none() && tj.is_none() && at_root {
                known = known_specials_fallback();
                eos_tok = eos_tok.or_else(|| Some(IM_END.to_string()));
                pad_tok = pad_tok.or_else(|| Some("<|endoftext|>".to_string()));
            }

            if let Some(specials) = split_overlapping_specials(&mut mergeable, &known)? {
                (mergeable, specials)
            } else if at_root {
                let specials = build_special_tokens(&known, n_ranks);
                (mergeable, specials)
            } else {
                (mergeable, sorted_specials(&known))
            }
        }
        None => {
            let Some(tj_val) = &tj else {
                // Trigger standard io::Error NotFound for missing vocabulary.
                std::fs::read(&root_tiktoken)?;
                unreachable!()
            };
            let mut mergeable = parse_hf_bpe_vocab(tj_val)?;
            let specials = match split_overlapping_specials(&mut mergeable, &known)? {
                Some(s) => s,
                None => sorted_specials(&known),
            };
            (mergeable, specials)
        }
    };

    let has_inkling = specials.iter().any(|(c, _)| c == MESSAGE_MODEL);
    let pattern = extracted_pattern.unwrap_or_else(|| {
        if has_inkling {
            O200K_PAT_STR.to_string()
        } else {
            PAT_STR.to_string()
        }
    });

    Ok(LoadedVocab {
        mergeable,
        specials,
        pattern,
        eos_tok,
        bos_tok,
        pad_tok,
        declared_format,
        base_id: 0,
    })
}

fn sorted_specials(known: &HashMap<u32, String>) -> Vec<(String, u32)> {
    let mut out: Vec<(String, u32)> = known.iter().map(|(&id, c)| (c.clone(), id)).collect();
    out.sort_by_key(|(_, id)| *id);
    out
}

/// If `known` contains IDs `< mergeable.len()`, verify they form a contiguous
/// suffix `[split_at..mergeable.len())` and split them out of `mergeable` into
/// `specials`.
fn split_overlapping_specials(
    mergeable: &mut Vec<Vec<u8>>,
    known: &HashMap<u32, String>,
) -> Result<Option<Vec<(String, u32)>>> {
    let n_ranks = mergeable.len();
    let Some(split_at) = known
        .keys()
        .copied()
        .filter(|&id| (id as usize) < n_ranks)
        .min()
    else {
        return Ok(None);
    };
    if (split_at as usize) < 256 {
        return Err(TokenizerError::Vocab(format!(
            "special token id {split_at} overlaps base byte ranks"
        )));
    }
    for id in split_at..n_ranks as u32 {
        if !known.contains_key(&id) {
            return Err(TokenizerError::Vocab(format!(
                "non-special rank {id} appears after special token {split_at}"
            )));
        }
    }
    mergeable.truncate(split_at as usize);
    Ok(Some(sorted_specials(known)))
}

/// Read `added_tokens` array out of a HuggingFace `tokenizer.json` document.
pub fn parse_hf_added_tokens(tj: &Value) -> Result<HashMap<u32, String>> {
    let mut out = HashMap::new();
    let Some(added) = tj.get("added_tokens") else {
        return Ok(out);
    };
    let arr = added.as_array().ok_or_else(|| {
        TokenizerError::Config("tokenizer.json added_tokens must be an array".to_string())
    })?;
    for entry in arr {
        let obj = entry.as_object().ok_or_else(|| {
            TokenizerError::Config("tokenizer.json added_tokens entry must be an object".to_string())
        })?;
        let id = obj
            .get("id")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| {
                TokenizerError::Config("tokenizer.json added_token missing valid integer id".to_string())
            })?;
        let content = obj
            .get("content")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                TokenizerError::Config(format!("tokenizer.json added_token {id} missing content"))
            })?;
        out.insert(id, content.to_string());
    }
    Ok(out)
}

/// Extract the pre-tokenizer regex pattern from HuggingFace `tokenizer.json`.
///
/// Handles both a direct `Split` pre-tokenizer and a `Sequence` containing
/// a `Split` pre-tokenizer (such as `[Split, ByteLevel]`).
pub fn extract_pre_tokenizer_pattern(tj: &Value) -> Option<String> {
    fn from_node(node: &Value) -> Option<String> {
        let obj = node.as_object()?;
        let kind = obj.get("type").and_then(Value::as_str)?;
        match kind {
            "Split" => obj
                .get("pattern")
                .and_then(|p| p.get("Regex"))
                .and_then(Value::as_str)
                .map(str::to_string),
            "Sequence" => obj
                .get("pretokenizers")
                .and_then(Value::as_array)?
                .iter()
                .find_map(from_node),
            _ => None,
        }
    }
    tj.get("pre_tokenizer").and_then(from_node)
}

/// Build the inverse GPT-2 ByteLevel mapping: unicode scalar -> raw byte.
fn unicode_to_bytes_map() -> HashMap<char, u8> {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    bs.extend(b'!'..=b'~');
    bs.extend(0xA1u8..=0xACu8);
    bs.extend(0xAEu8..=0xFFu8);
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut extra = 0u32;
    for b in 0u8..=255 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + extra);
            extra += 1;
        }
    }
    let mut u2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs) {
        let ch = char::from_u32(c).expect("valid unicode scalar");
        u2b.insert(ch, b);
    }
    u2b
}

/// Decode a GPT-2 ByteLevel-encoded token string back into raw bytes.
pub fn decode_byte_level_token(s: &str, u2b: &HashMap<char, u8>) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len());
    for ch in s.chars() {
        let Some(&b) = u2b.get(&ch) else {
            return Err(TokenizerError::Vocab(format!(
                "invalid ByteLevel character {ch:?} in token {s:?}"
            )));
        };
        out.push(b);
    }
    Ok(out)
}

/// Parse ByteLevel BPE `model.vocab` + validate `model.merges` from `tokenizer.json`.
///
/// Assumes tiktoken-compatible merge-by-rank ordering (such as Inkling-2-Mini's
/// `tokenizer.json`, where `model.vocab` IDs are contiguous from `0` and
/// directly match tiktoken BPE merge ranks).
pub fn parse_hf_bpe_vocab(tj: &Value) -> Result<Vec<Vec<u8>>> {
    let model = tj
        .get("model")
        .and_then(Value::as_object)
        .ok_or_else(|| TokenizerError::Vocab("tokenizer.json missing model object".to_string()))?;
    if let Some(kind) = model.get("type").and_then(Value::as_str) {
        if kind != "BPE" {
            return Err(TokenizerError::Vocab(format!(
                "unsupported tokenizer.json model type {kind:?}, expected \"BPE\""
            )));
        }
    }
    let vocab_obj = model
        .get("vocab")
        .and_then(Value::as_object)
        .ok_or_else(|| TokenizerError::Vocab("tokenizer.json missing model.vocab".to_string()))?;

    let u2b = unicode_to_bytes_map();
    let mut by_rank: HashMap<u32, Vec<u8>> = HashMap::with_capacity(vocab_obj.len());
    for (tok_str, id_val) in vocab_obj {
        let id = id_val
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| {
                TokenizerError::Vocab(format!("bad vocab id {id_val} for token {tok_str:?}"))
            })?;
        let bytes = decode_byte_level_token(tok_str, &u2b)?;
        if by_rank.insert(id, bytes).is_some() {
            return Err(TokenizerError::Vocab(format!(
                "duplicate vocab id {id} in tokenizer.json"
            )));
        }
    }

    if let Some(merges_val) = model.get("merges") {
        let merges = merges_val.as_array().ok_or_else(|| {
            TokenizerError::Vocab("tokenizer.json model.merges must be an array".to_string())
        })?;
        for (idx, entry) in merges.iter().enumerate() {
            let valid = match entry {
                Value::Array(pair) => {
                    pair.len() == 2 && pair[0].is_string() && pair[1].is_string()
                }
                Value::String(s) => s.split_once(' ').is_some(),
                _ => false,
            };
            if !valid {
                return Err(TokenizerError::Vocab(format!(
                    "invalid merge entry at index {idx} in tokenizer.json"
                )));
            }
        }
    }

    let n = by_rank.len();
    let mut out = Vec::with_capacity(n);
    for rank in 0..n as u32 {
        out.push(by_rank.remove(&rank).ok_or_else(|| {
            TokenizerError::Vocab(format!(
                "tokenizer.json model.vocab ranks are not contiguous: missing {rank}"
            ))
        })?);
    }
    Ok(out)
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

    #[test]
    fn byte_level_decoding_covers_all_256_bytes() {
        let u2b = unicode_to_bytes_map();
        assert_eq!(u2b.len(), 256);
        assert_eq!(decode_byte_level_token("Ġworld", &u2b).unwrap(), b" world");
        assert_eq!(decode_byte_level_token("Ċ", &u2b).unwrap(), b"\n");
    }

    #[test]
    fn extracts_pre_tokenizer_from_split_and_sequence() {
        let split = serde_json::json!({
            "pre_tokenizer": {
                "type": "Split",
                "pattern": {"Regex": "abc"}
            }
        });
        assert_eq!(extract_pre_tokenizer_pattern(&split).as_deref(), Some("abc"));

        let seq = serde_json::json!({
            "pre_tokenizer": {
                "type": "Sequence",
                "pretokenizers": [
                    {"type": "Split", "pattern": {"Regex": "xyz"}},
                    {"type": "ByteLevel", "use_regex": false}
                ]
            }
        });
        assert_eq!(extract_pre_tokenizer_pattern(&seq).as_deref(), Some("xyz"));
    }

    #[test]
    fn splits_overlapping_specials_from_mergeable() {
        let mut mergeable: Vec<Vec<u8>> = (0u16..=255).map(|b| vec![b as u8]).collect();
        mergeable.push(b"<|endoftext|>".to_vec());
        mergeable.push(b"<|message_model|>".to_vec());
        let mut known = HashMap::new();
        known.insert(256, "<|endoftext|>".to_string());
        known.insert(257, "<|message_model|>".to_string());
        let specials = split_overlapping_specials(&mut mergeable, &known)
            .unwrap()
            .unwrap();
        assert_eq!(mergeable.len(), 256);
        assert_eq!(
            specials,
            vec![
                ("<|endoftext|>".to_string(), 256),
                ("<|message_model|>".to_string(), 257),
            ]
        );
    }
}
