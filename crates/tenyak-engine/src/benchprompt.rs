//! Benchmark prompts in the model's own token ids.
//!
//! The prompt sets under `bench/prompts/` and `refdata/prompts/` were saved as
//! Qwen4 token ids (`.ids`) next to their source (`.json` chat requests,
//! `.txt` text).  Fed to another model, those ids are out of its vocabulary
//! (Inkling-2-Mini: "token id 248045 out of range for vocab_size 201024",
//! issue #53).  [`PromptLoader::load`] reads a prompt for whichever model is
//! being measured:
//!
//! * `X.json`: a chat request through the model's chat template
//!   (`tenyak-tokenize chat`);
//! * `X.txt`: the text, encoded with control tokens recognised
//!   (`tenyak-tokenize encode`) -- unless the file is nothing but integers
//!   (`prompt-16k.txt`), which is saved ids like `X.ids`;
//! * `X.ids`: the ids as saved when the model's tokenizer is Qwen4's (so every
//!   Qwen4 number and saved reference stays bit-identical), when the checkpoint
//!   has none (the tiny test models), or when a Mistral checkpoint has no
//!   sibling `X.json` / `X.txt` source (the saved NemoChonk prompt sets); for
//!   any other tokenizer, the sibling `X.json` or `X.txt` tokenized instead, and
//!   an error when there is none.  Ids outside the vocabulary are an error, not
//!   a panic in a kernel.
//!
//! Tokenizing `longdoc.json`, `essay.txt` and every `bench/prompts/*.json`
//! with Qwen4's tokenizer reproduces the saved `.ids` exactly.

use std::path::Path;

use tenyak_tokenizer::{ChatFormat, Tokenizer};

/// The vocabulary the saved `.ids` were tokenized with (Qwen4's, 248,044
/// mergeable + 276 special tokens).
const SAVED_IDS_VOCAB: usize = 248_320;

pub struct PromptLoader {
    /// `None` for a checkpoint without a tokenizer (the tiny test models):
    /// only saved ids can be read, checked against the vocabulary.
    tok: Option<Tokenizer>,
    vocab: usize,
}

impl PromptLoader {
    /// The model's own tokenizer, from `model_dir`.
    pub fn new(model_dir: &Path) -> Result<Self, String> {
        Self::with_tokenizer(model_dir, model_dir)
    }

    /// The tokenizer from `tokenizer_dir`, for the model in `model_dir`.
    pub fn with_tokenizer(model_dir: &Path, tokenizer_dir: &Path) -> Result<Self, String> {
        let cfg = tenyak_model::ModelConfig::from_dir(model_dir)?;
        // only a directory with no vocabulary is "no tokenizer": one that is
        // refused is an error
        let tok = if tenyak_tokenizer::vocab::has_vocab(tokenizer_dir) {
            Some(cfg.load_tokenizer(tokenizer_dir)?)
        } else {
            None
        };
        // the unpadded vocabulary: rows past it are padding the logits never
        // carry
        Ok(Self { tok, vocab: cfg.common.unpadded_vocab_size })
    }

    pub fn tokenizer(&self) -> Option<&Tokenizer> {
        self.tok.as_ref()
    }

    /// Whether saved `.ids` (Qwen4-tokenized) can be fed as they are: the
    /// tokenizer is Qwen4's (its chat format *and* its vocabulary; the tiny
    /// test tokenizer has the format but 532 tokens), or there is none.
    pub fn takes_saved_ids(&self) -> bool {
        self.tok
            .as_ref()
            .is_none_or(|t| t.chat_format() == ChatFormat::Qwen4 && t.vocab_size() == SAVED_IDS_VOCAB)
    }

    fn tok(&self, path: &Path) -> Result<&Tokenizer, String> {
        self.tok
            .as_ref()
            .ok_or_else(|| format!("{}: this checkpoint has no tokenizer to read it with", path.display()))
    }

    /// The prompt at `path` in this model's ids (see the module docs).
    pub fn load(&self, path: impl AsRef<Path>) -> Result<Vec<u32>, String> {
        let path = path.as_ref();
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let saved = match ext {
            "json" => false,
            "txt" => is_id_list(path)?,
            _ => true,
        };
        let ids = if !saved {
            if ext == "json" { self.chat(path)? } else { self.text(path)? }
        } else if self.takes_saved_ids() {
            read_ids(path)?
        } else {
            let json = path.with_extension("json");
            let txt = path.with_extension("txt");
            if json.is_file() {
                self.chat(&json)?
            } else if txt.is_file() && txt != path && !is_id_list(&txt)? {
                self.text(&txt)?
            } else if self.tok.as_ref().is_some_and(|t| t.chat_format() == ChatFormat::Mistral) {
                read_ids(path)?
            } else {
                return Err(format!(
                    "{}: saved Qwen4 ids, and no {} or {} source to tokenize for this model",
                    path.display(),
                    file_name(&json),
                    file_name(&txt)
                ));
            }
        };
        if let Some(&bad) = ids.iter().find(|&&t| t as usize >= self.vocab) {
            return Err(format!("{}: token id {bad} is outside this model's vocab {}", path.display(), self.vocab));
        }
        Ok(ids)
    }

    /// [`Self::load`], panicking with the message (for the bench binaries).
    pub fn must(&self, path: impl AsRef<Path>) -> Vec<u32> {
        self.load(path).unwrap_or_else(|e| panic!("{e}"))
    }

    fn chat(&self, path: &Path) -> Result<Vec<u32>, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let value: serde_json::Value = serde_json::from_str(&raw).map_err(|e| format!("{}: {e}", path.display()))?;
        let (messages, opts) =
            tenyak_tokenizer::chat_request_from_json(&value).map_err(|e| format!("{}: {e}", path.display()))?;
        self.tok(path)?
            .apply_chat_template(&messages, &opts)
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    fn text(&self, path: &Path) -> Result<Vec<u32>, String> {
        let raw = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(self.tok(path)?.encode(&raw))
    }
}

/// Whether a file is nothing but whitespace-separated integers (saved ids).
fn is_id_list(path: &Path) -> Result<bool, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut any = false;
    for t in raw.split_whitespace() {
        if t.parse::<u32>().is_err() {
            return Ok(false);
        }
        any = true;
    }
    Ok(any)
}

/// Fold one token id into a vocabulary it may not fit.
///
/// Ids below `vocab` come back unchanged, so a checkpoint whose vocabulary
/// already holds them (every real Qwen4 id) is fed exactly what it was fed
/// before.  The rest become `8 + id % (vocab - 9)`, the rule the fork
/// benchmarks already use for a model with a smaller vocabulary.  The check
/// binaries that build synthetic prompts (`graphcheck`, `detcheck`, `rowinv`)
/// use it, so they run on any checkpoint instead of tripping a kernel's range
/// check.
pub fn fold_into_vocab(id: u32, vocab: usize) -> u32 {
    assert!(vocab > 9, "fold_into_vocab: vocab {vocab} must be larger than 9");
    if (id as usize) < vocab {
        id
    } else {
        8 + id % ((vocab - 9) as u32)
    }
}

/// A whitespace-separated id file.
pub fn read_ids(path: &Path) -> Result<Vec<u32>, String> {
    std::fs::read_to_string(path)
        .map_err(|e| format!("{}: {e}", path.display()))?
        .split_whitespace()
        .map(|t| t.parse().map_err(|e| format!("{}: token id {t:?}: {e}", path.display())))
        .collect()
}

fn file_name(p: &Path) -> String {
    p.file_name().map_or_else(String::new, |n| n.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ids inside the vocabulary are untouched, ids past it land inside it,
    /// and a vocabulary too small for the rule is refused rather than folded
    /// into nonsense.
    #[test]
    fn fold_into_vocab_keeps_every_id_in_range() {
        for vocab in [10usize, 18, 320, 384, 248_320] {
            for id in [0u32, 1, 8, 9, 17, 18, 319, 383, 384, 7932, 149_999, u32::MAX] {
                let t = fold_into_vocab(id, vocab);
                assert!((t as usize) < vocab, "{id} into vocab {vocab} gave {t}");
                if (id as usize) < vocab {
                    assert_eq!(t, id, "{id} is inside vocab {vocab}");
                } else {
                    assert_eq!(t, 8 + id % (vocab as u32 - 9));
                    assert!(t >= 8);
                }
            }
        }
        // the vocabulary has to leave room for the folded range
        let refused = std::panic::catch_unwind(|| fold_into_vocab(3, 9));
        assert!(refused.is_err(), "a vocabulary of 9 must be refused");
    }

    fn root() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    /// A file the test cannot do without.  A directory with no vocabulary is
    /// read as "no tokenizer" (and `takes_saved_ids` is then true), so every
    /// input is required by name.
    fn require(path: &Path) -> std::path::PathBuf {
        assert!(
            path.is_file(),
            "missing fixture {}: see docs/DEVELOPING.md (\"Where data lives\")",
            path.display()
        );
        path.to_path_buf()
    }

    /// A directory with no vocabulary is "no tokenizer"; a refused one is an
    /// error, not absent.
    #[test]
    fn a_refused_tokenizer_is_not_an_absent_one() {
        let tiny = root().join("tools/oracle/tiny-model-stacked");
        assert!(PromptLoader::new(&tiny).unwrap().tokenizer().is_none());

        // byte ranks and no control tokens: no chat format
        let dir = std::env::temp_dir().join(format!("tenyak-benchprompt-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::copy(
            root().join("tools/oracle/tiny-qwen4-tokenizer/tiktoken.model"),
            dir.join("tiktoken.model"),
        )
        .unwrap();
        let refused = PromptLoader::with_tokenizer(&tiny, &dir).map(|_| ());
        let _ = std::fs::remove_dir_all(&dir);
        let e = refused.unwrap_err();
        assert!(e.contains("qwen4 lacks") && e.contains("Qwen4 models use qwen4"), "{e}");

        // another architecture's tokenizer is refused too
        let other = root().join("tools/oracle/tiny-inkling2-tokenizer");
        let e = PromptLoader::with_tokenizer(&tiny, &other).map(|_| ()).unwrap_err();
        assert!(e.contains("qwen4 lacks") && e.contains("Qwen4 models use qwen4"), "{e}");
    }

    /// Qwen4 reads saved ids as they are, and re-tokenizing their sources
    /// gives the same ids; Inkling gets its own ids, all in its vocabulary.
    #[test]
    fn saved_ids_and_retokenized_sources() {
        let r = root();
        let (qwen, ink) = (r.join("models/qwen4-35b-a3b"), r.join("models/inkling-2-mini"));
        // the two checkpoints' configs, and the tokenizer files each loader reads
        // (`vocab.rs` falls back between layouts, so all of Inkling's are named)
        require(&qwen.join("config.json"));
        require(&qwen.join("tiktoken.model"));
        for p in [
            "config.json",
            "hf_quant_config.json",
            "tokenizer.json",
            "tiktoken/tokenizer.model",
            "tokenizer_config.json",
        ] {
            require(&ink.join(p));
        }
        let doc = require(&r.join("refdata/prompts/longdoc.ids"));
        let doc_json = require(&r.join("refdata/prompts/longdoc.json"));
        let essay = require(&r.join("refdata/prompts/essay.ids"));
        let essay_txt = require(&r.join("refdata/prompts/essay.txt"));
        let p16 = require(&r.join("refdata/prompts/prompt-16k.txt"));
        // every tracked prompt set: its saved ids and the chat request they came from
        let tracked: Vec<(String, std::path::PathBuf, std::path::PathBuf)> = ["write", "code", "zh"]
            .iter()
            .map(|p| {
                (
                    p.to_string(),
                    require(&r.join(format!("bench/prompts/{p}.ids"))),
                    require(&r.join(format!("bench/prompts/{p}.json"))),
                )
            })
            .collect();

        let l = PromptLoader::new(&qwen).unwrap();
        assert_eq!(l.tokenizer().expect("qwen4 tokenizer loaded").chat_format(), ChatFormat::Qwen4);
        assert!(l.takes_saved_ids());
        assert_eq!(l.load(&doc).unwrap(), read_ids(&doc).unwrap());
        assert_eq!(l.load(&doc_json).unwrap(), read_ids(&doc).unwrap());
        assert_eq!(l.load(&essay_txt).unwrap(), read_ids(&essay).unwrap());
        for (p, ids, json) in &tracked {
            assert_eq!(l.load(json).unwrap(), read_ids(ids).unwrap(), "{p}");
        }

        let l = PromptLoader::new(&ink).unwrap();
        assert_eq!(l.tokenizer().expect("inkling2 tokenizer loaded").chat_format(), ChatFormat::Inkling2);
        assert!(!l.takes_saved_ids());
        let ids = l.load(&doc).unwrap();
        assert_ne!(ids, read_ids(&doc).unwrap());
        assert!(ids.len() > 1000);
        // saved ids with no source to re-tokenize are refused
        assert!(l.load(&p16).unwrap_err().contains("saved Qwen4 ids"));

        // NemoChonk has its chat template now, so it re-tokenizes the source too.
        let nemo = r.join("refdata/nemochonk/hf");
        require(&nemo.join("params.json"));
        require(&nemo.join("tekken.json"));
        let l = PromptLoader::new(&nemo).unwrap();
        assert_eq!(l.tokenizer().expect("mistral tokenizer loaded").chat_format(), ChatFormat::Mistral);
        assert!(!l.takes_saved_ids());
        let ids = l.load(&doc).unwrap();
        assert_ne!(ids, read_ids(&doc).unwrap());
        assert!(ids.len() > 1000);
        // a saved Mistral id file with no sibling source is fed as it is
        let nemo_prompt = require(&r.join("refdata/nemochonk/prompts/write.ids"));
        assert_eq!(l.load(&nemo_prompt).unwrap(), read_ids(&nemo_prompt).unwrap());
    }
}
