//! Constrained decoding: `response_format` (`json_object`, `json_schema`),
//! `tool_choice: "required"` / a named function, and `strict` tools.
//!
//! A request with a constraint carries an [`llguidance`] matcher.  Before a
//! token is sampled from a logits row, the matcher's allowed-token set for the
//! current position is applied to the row (every other token gets `-inf`);
//! after the token is committed, the matcher advances over it.  The
//! scheduler offers a speculative verify's rows to the sampler in order and a
//! row is only offered when every earlier row committed its draft token (see
//! `Engine::speculative_step_with`), so the mask applied to row `i` is always
//! the matcher's state after the tokens actually committed before it: the
//! output under a grammar is the same with and without speculation, and a
//! rejected draft never reaches the matcher, so there is nothing to roll back.
//! A draft outside the grammar is simply rejected (its row's sampled token
//! differs from it).
//!
//! The mask for the next position is computed on a helper thread as soon as a
//! token is committed, so in plain decoding it is ready by the time the next
//! forward's logits are (see [`Constraint`]).
//!
//! The vocabulary llguidance sees is built from tenyak's own tokenizer
//! ([`GrammarEnv`]): the bytes of every mergeable token, each named control
//! token as `0xFF` + its name (llguidance's convention, so grammars can only
//! produce one when they name it), and a placeholder for the rest of the
//! logits row.  The end of a constrained response is the chat format's
//! end-of-turn token (`<|im_end|>` for Qwen4, `<|content_model_end_sampling|>`
//! for Inkling2), or the engine's EOS when the tokenizer has no such token.
//!
//! Grammars are Lark text ([`build_lark`]): a JSON schema becomes `%json {..}`;
//! a tool call uses the chat template's format (XML parameter blocks inside
//! `<tool_call>...</tool_call>` for Qwen4; `<|message_model|>NAME<|content_invoke_tool_json|>{"name":...,"args":...}<|end_message|>` for Inkling2).
//!
//! Thinking.  Qwen4's reasoning block is outside the grammar (the grammar
//! starts after `</think>`, and with thinking off the template has already
//! closed it).  Inkling2's reasoning is `<|content_thinking|>` messages, which
//! the grammar itself admits before the constrained output, and only when the
//! request has thinking on: its effort-0 prompt does not stop the model
//! reasoning, so with thinking off the grammar admits no thinking message.

use std::collections::HashMap;
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use llguidance::api::TopLevelGrammar;
use llguidance::toktrie::{SimpleVob, TokRxInfo, TokTrie, TokenId, TokenizerEnv};
use llguidance::{Matcher, ParserFactory};
use serde_json::{json, Map, Value};
use tenyak_tokenizer::vocab::{
    CONTENT_INVOKE_TOOL_JSON, CONTENT_INVOKE_TOOL_TEXT, CONTENT_TEXT, CONTENT_THINKING,
    CONTENT_TOOL_ERROR, END_MESSAGE, MESSAGE_MODEL,
};
use tenyak_tokenizer::{ChatFormat, GrammarDialect, Tokenizer};

/// tenyak's tokenizer as llguidance's `TokenizerEnv`.
pub struct GrammarEnv {
    tok: Arc<Tokenizer>,
    trie: TokTrie,
}

impl GrammarEnv {
    /// `vocab` is the width of a logits row (the model's `vocab_size`), which
    /// may exceed the tokenizer's; `eos` ends a constrained response.
    pub fn new(tok: Arc<Tokenizer>, vocab: usize, eos: u32) -> Self {
        let words = token_words(&tok, vocab);
        let trie = TokTrie::from(&TokRxInfo::new(vocab as u32, eos), &words);
        GrammarEnv { tok, trie }
    }
}

/// The bytes llguidance sees for every id of a `vocab`-wide row.
fn token_words(tok: &Tokenizer, vocab: usize) -> Vec<Vec<u8>> {
    let core = tok.core();
    let specials: HashMap<u32, &str> = core.special_tokens().into_iter().map(|(s, id)| (id, s)).collect();
    let n_base = core.num_base_tokens();
    (0..vocab as u32)
        .map(|id| {
            let mut w = vec![TokTrie::SPECIAL_TOKEN_MARKER];
            if let Some(name) = specials.get(&id) {
                if tok.chat_format() == ChatFormat::Mistral {
                    match *name {
                        "[THINK]" => w.extend_from_slice(b"<MISTRAL_THINK_OPEN>"),
                        "[/THINK]" => w.extend_from_slice(b"<MISTRAL_THINK_CLOSE>"),
                        other => w.extend_from_slice(other.as_bytes()),
                    }
                } else {
                    w.extend_from_slice(name.as_bytes());
                }
            } else if (id as usize) < n_base {
                return core.token_bytes(id).unwrap_or_default().to_vec();
            } else {
                // an id the tokenizer does not define: reachable only by
                // number (`<[id]>`), which no grammar here does
                w.extend_from_slice(format!("<[{id}]>").as_bytes());
            }
            w
        })
        .collect()
}

impl TokenizerEnv for GrammarEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        self.trie.tokenize_with_greedy_fallback(s, |s| self.tok.encode_ordinary(s))
    }
}

/// Compiles grammars for one tokenizer.  The vocabulary tables are built on
/// first use, so a server that never sees a constrained request never builds
/// them.
pub struct Grammars {
    tok: Arc<Tokenizer>,
    vocab: usize,
    eos: u32,
    factory: OnceLock<Result<ParserFactory, String>>,
}

impl Grammars {
    pub fn new(tok: Arc<Tokenizer>, vocab: usize, eos: u32) -> Self {
        Grammars { tok, vocab, eos, factory: OnceLock::new() }
    }

    /// The token that ends a constrained response.
    pub fn eos(&self) -> u32 {
        self.eos
    }

    /// The chat format of the underlying tokenizer.
    pub fn format(&self) -> ChatFormat {
        self.tok.chat_format()
    }

    fn factory(&self) -> Result<&ParserFactory, String> {
        self.factory
            .get_or_init(|| {
                let t0 = Instant::now();
                let env = GrammarEnv::new(self.tok.clone(), self.vocab, self.eos);
                let mut f = ParserFactory::new_simple(&(Arc::new(env) as _)).map_err(|e| e.to_string())?;
                f.quiet();
                eprintln!(
                    "[tenyak] grammar tables for {} tokens built in {:.0} ms",
                    self.vocab,
                    t0.elapsed().as_secs_f64() * 1e3
                );
                Ok(f)
            })
            .as_ref()
            .map_err(|e| format!("could not build the grammar tables: {e}"))
    }

    /// Compile a Lark grammar into a matcher at its start.  A schema or
    /// grammar llguidance cannot handle is an error here, before the request
    /// reaches the engine.
    pub fn compile(&self, lark: &str) -> Result<Matcher, String> {
        let f = self.factory()?;
        let parser = f
            .create_parser(TopLevelGrammar::from_lark(lark.to_string()))
            .map_err(|e| e.to_string())?;
        let m = Matcher::new(Ok(parser));
        match m.get_error() {
            Some(e) => Err(e),
            None => Ok(m),
        }
    }
}

// ------------------------------------------------------------------ grammars

/// A tool the request offered, as far as the grammar is concerned.
#[derive(Clone, Debug)]
pub struct ToolDef {
    pub name: String,
    /// The `parameters` JSON schema (`None`: the function takes none).
    pub parameters: Option<Value>,
    /// `function.strict`: calls to it are constrained even under `auto`.
    pub strict: bool,
}

impl ToolDef {
    /// From one entry of the request's `tools` (either OpenAI shape).
    pub fn from_value(t: &Value) -> Result<Self, String> {
        let f = t.get("function").unwrap_or(t);
        let name = f
            .get("name")
            .and_then(Value::as_str)
            .filter(|n| !n.is_empty())
            .ok_or("every tool needs a function name")?
            .to_string();
        let parameters = f.get("parameters").filter(|p| !p.is_null()).cloned();
        let strict = f.get("strict").and_then(Value::as_bool).unwrap_or(false);
        Ok(ToolDef { name, parameters, strict })
    }
}

/// `tool_choice`, with `none` handled by not offering the tools at all.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolChoice {
    Auto,
    Required,
    Named(String),
}

/// What a request constrains.
#[derive(Clone, Debug)]
pub struct Spec {
    /// The JSON schema the content must follow (`response_format`).
    pub json: Option<Value>,
    pub tools: Vec<ToolDef>,
    pub choice: ToolChoice,
    /// `parallel_tool_calls`: more than one call allowed.
    pub parallel: bool,
}

/// The control tokens a tool-call grammar needs.
#[derive(Clone, Copy, Debug)]
pub struct ToolTokens {
    pub open: u32,
    pub close: u32,
}

impl ToolTokens {
    /// The tool-call control tokens of `tok`'s chat format, or `None` when the
    /// format's grammar does not use control tokens or the vocabulary lacks them.
    pub fn for_tokenizer(tok: &Tokenizer) -> Option<Self> {
        let fmt = tok.chat_format();
        if !fmt.caps().grammar_tool_tokens {
            return None;
        }
        let (open_name, close_name) = fmt.tool_delimiters();
        Some(Self {
            open: tok.special_token_id(open_name)?,
            close: tok.special_token_id(close_name)?,
        })
    }
}

/// The Lark grammar for `spec` in `format`, or `None` when nothing is
/// constrained (no `response_format`, no strict tool, `tool_choice` `auto`).
///
/// `thinking`: the request has thinking on (effort not off).  Inkling2's
/// grammar then admits thinking messages before the constrained output; with it
/// off it admits none.  Qwen4 ignores it: its reasoning block is outside the
/// grammar (the template closes it when thinking is off).
pub fn build_lark(
    format: ChatFormat,
    spec: &Spec,
    toks: Option<ToolTokens>,
    thinking: bool,
) -> Result<Option<String>, String> {
    let forced = spec.choice != ToolChoice::Auto;
    if forced && spec.tools.is_empty() {
        return Err("tool_choice requires tools".into());
    }
    if let ToolChoice::Named(name) = &spec.choice {
        if !spec.tools.iter().any(|t| &t.name == name) {
            return Err(format!("tool_choice names {name:?}, which is not among the tools"));
        }
    }
    let any_strict = spec.tools.iter().any(|t| t.strict);
    if !forced && spec.json.is_none() && !any_strict {
        return Ok(None);
    }
    let g = match format.caps().grammar {
        GrammarDialect::ToolCallXml => build_lark_qwen4(spec, toks, forced, any_strict)?,
        GrammarDialect::MessageBlocks => build_lark_inkling2(spec, forced, any_strict, thinking)?,
        GrammarDialect::ToolCallArgs => build_lark_mistral(spec, toks, forced, any_strict)?,
        GrammarDialect::Unsupported => {
            return Err(format!("chat grammars are not implemented for {}", format.name()))
        }
    };
    Ok(Some(g))
}

/// A grammar that admits any token stream in `format` (the `structbench`
/// `any` arm).
pub fn free_lark(format: ChatFormat) -> Result<String, String> {
    match format.caps().grammar {
        GrammarDialect::ToolCallXml => Ok("start: /(?s:.*)/\n".to_string()),
        GrammarDialect::MessageBlocks => Ok(format!(
            "FREE: /(?s:.*)/\n\
             block: {MESSAGE_MODEL} FREE? ({CONTENT_THINKING} | {CONTENT_TEXT} | {CONTENT_TOOL_ERROR} | {CONTENT_INVOKE_TOOL_TEXT} | {CONTENT_INVOKE_TOOL_JSON}) FREE {END_MESSAGE}\n\
             start: block*\n"
        )),
        GrammarDialect::ToolCallArgs => Ok(
            "FREE: /(?s:.*)/\n\
             think: <MISTRAL_THINK_OPEN> FREE <MISTRAL_THINK_CLOSE>\n\
             start: think? FREE\n".to_string()
        ),
        GrammarDialect::Unsupported => {
            Err(format!("chat grammars are not implemented for {}", format.name()))
        }
    }
}

fn build_lark_qwen4(
    spec: &Spec,
    toks: Option<ToolTokens>,
    forced: bool,
    any_strict: bool,
) -> Result<String, String> {
    let mut g = String::new();
    let content = spec.json.as_ref().map(|s| format!("%json {}", json_text(s)));

    if forced || !spec.tools.is_empty() && (any_strict || content.is_some()) {
        let toks = toks.ok_or("this tokenizer has no <tool_call> / </tool_call> control tokens")?;
        let mut alts = Vec::new();
        match &spec.choice {
            ToolChoice::Named(name) => {
                let (i, t) = spec
                    .tools
                    .iter()
                    .enumerate()
                    .find(|(_, t)| &t.name == name)
                    .expect("checked above");
                tool_rules(&mut g, i, t, toks, true)?;
                alts.push(format!("call{i}"));
            }
            _ => {
                for (i, t) in spec.tools.iter().enumerate() {
                    tool_rules(&mut g, i, t, toks, forced || t.strict)?;
                    alts.push(format!("call{i}"));
                }
            }
        }
        g.push_str(&format!("call: {}\n", alts.join(" | ")));
        let many = spec.parallel && !matches!(spec.choice, ToolChoice::Named(_));
        g.push_str(if many { "calls: call (\"\\n\"? call)*\n" } else { "calls: call\n" });
        if forced {
            g.push_str("start: calls\n");
        } else if let Some(c) = content {
            g.push_str(&format!("content: {c}\nstart: content | calls\n"));
        } else {
            g.push_str("TEXT: /(?s:.+)/\nstart: TEXT? calls?\n");
        }
    } else {
        // response_format only (no tools, or tools none of which is strict)
        let c = content.expect("a content schema");
        g.push_str(&format!("start: {c}\n"));
    }
    Ok(g)
}

fn build_lark_inkling2(
    spec: &Spec,
    forced: bool,
    any_strict: bool,
    thinking: bool,
) -> Result<String, String> {
    let content = spec.json.as_ref().map(|s| format!("%json {}", json_text(s)));
    // `FREE` is the body of a thinking message and of the strict-tools text
    // message (strict tools, `auto`, no schema); define it only where used.
    let mut g = String::new();
    if thinking || (!forced && content.is_none()) {
        g.push_str("FREE: /(?s:.*)/\n");
    }
    if thinking {
        g.push_str(&format!("think_msg: {MESSAGE_MODEL} {CONTENT_THINKING} FREE {END_MESSAGE}\n"));
    }
    let think = if thinking { "think_msg* " } else { "" };

    if forced || !spec.tools.is_empty() && (any_strict || content.is_some()) {
        let mut alts = Vec::new();
        match &spec.choice {
            ToolChoice::Named(name) => {
                let (i, t) = spec
                    .tools
                    .iter()
                    .enumerate()
                    .find(|(_, t)| &t.name == name)
                    .expect("checked above");
                inkling2_tool_rules(&mut g, i, t, true)?;
                alts.push(format!("call{i}"));
            }
            _ => {
                for (i, t) in spec.tools.iter().enumerate() {
                    inkling2_tool_rules(&mut g, i, t, forced || t.strict)?;
                    alts.push(format!("call{i}"));
                }
            }
        }
        g.push_str(&format!("call: {}\n", alts.join(" | ")));
        let many = spec.parallel && !matches!(spec.choice, ToolChoice::Named(_));
        g.push_str(if many { "calls: call+\n" } else { "calls: call\n" });
        if forced {
            g.push_str(&format!("start: {think}calls\n"));
        } else if let Some(c) = content {
            g.push_str(&format!(
                "content_body: {c}\n\
                 text_msg: {MESSAGE_MODEL} {CONTENT_TEXT} content_body {END_MESSAGE}\n\
                 start: {think}(text_msg | calls)\n"
            ));
        } else {
            g.push_str(&format!(
                "text_msg: {MESSAGE_MODEL} ({CONTENT_TEXT} | {CONTENT_TOOL_ERROR} | {CONTENT_INVOKE_TOOL_TEXT}) FREE {END_MESSAGE}\n\
                 start: {think}(text_msg+ calls? | calls)\n"
            ));
        }
    } else {
        let c = content.expect("a content schema");
        g.push_str(&format!(
            "content_body: {c}\n\
             text_msg: {MESSAGE_MODEL} {CONTENT_TEXT} content_body {END_MESSAGE}\n\
             start: {think}text_msg\n"
        ));
    }
    Ok(g)
}

fn inkling2_tool_rules(
    g: &mut String,
    i: usize,
    t: &ToolDef,
    constrained: bool,
) -> Result<(), String> {
    let args_schema = if !constrained {
        json!({"type": "object"})
    } else {
        match &t.parameters {
            None | Some(Value::Bool(true)) => json!({"type": "object"}),
            Some(p @ Value::Object(obj)) => {
                if let Some(ty) = obj.get("type") {
                    if ty != "object" {
                        return Err(format!(
                            "tool {:?}: parameters must be a schema of \"type\": \"object\"",
                            t.name
                        ));
                    }
                    p.clone()
                } else {
                    let mut m = obj.clone();
                    m.insert("type".to_string(), Value::String("object".to_string()));
                    Value::Object(m)
                }
            }
            Some(_) => {
                return Err(format!(
                    "tool {:?}: parameters must be a JSON schema object",
                    t.name
                ))
            }
        }
    };
    let name_lit = lit(&t.name);
    let prefix_lit = lit(&format!(
        "{{\"name\":{},\"args\":",
        json_text(&Value::String(t.name.clone()))
    ));
    g.push_str(&format!(
        "args{i}: %json {}\n\
         call{i}: {MESSAGE_MODEL} {name_lit} {CONTENT_INVOKE_TOOL_JSON} {prefix_lit} args{i} \"}}\" {END_MESSAGE}\n",
        json_text(&args_schema)
    ));
    Ok(())
}

fn build_lark_mistral(
    spec: &Spec,
    toks: Option<ToolTokens>,
    forced: bool,
    any_strict: bool,
) -> Result<String, String> {
    let content = spec.json.as_ref().map(|s| format!("%json {}", mistral_json(s)));
    let uses_tools = forced || !spec.tools.is_empty() && (any_strict || content.is_some());
    let mut g = String::from("SAFE_WS: /[ \\t\\r\\n]{1,8}/\nFREE: /(?s:.*)/\nthink: <MISTRAL_THINK_OPEN> FREE <MISTRAL_THINK_CLOSE>\n");
    if uses_tools {
        let toks = toks.ok_or("this tokenizer has no [TOOL_CALLS] / [ARGS] control tokens")?;
        let mut alts = Vec::new();
        match &spec.choice {
            ToolChoice::Named(name) => {
                let (i, t) = spec
                    .tools
                    .iter()
                    .enumerate()
                    .find(|(_, t)| &t.name == name)
                    .expect("checked above");
                mistral_tool_rules(&mut g, i, t, toks, true)?;
                alts.push(format!("call{i}"));
            }
            _ => {
                for (i, t) in spec.tools.iter().enumerate() {
                    mistral_tool_rules(&mut g, i, t, toks, forced || t.strict)?;
                    alts.push(format!("call{i}"));
                }
            }
        }
        g.push_str(&format!("call: {}\n", alts.join(" | ")));
        let many = spec.parallel && !matches!(spec.choice, ToolChoice::Named(_));
        g.push_str(if many { "calls: call (call)*\n" } else { "calls: call\n" });
        if forced {
            g.push_str("start: think? calls\n");
        } else if let Some(c) = content {
            g.push_str(&format!("json_body: SAFE_WS? {c}\n"));
            g.push_str(r#"pretool: (/[ \t\r\n]+/ | /[^{\[\s](.|\n)*/)+"#);
            g.push('\n');
            g.push_str("start: think? (json_body | pretool? calls)\n");
        } else {
            g.push_str("content: /(?s:.+)/\n");
            g.push_str("start: think? (content | content? calls)\n");
        }
    } else {
        let c = content.expect("a content schema");
        g.push_str(&format!("json_body: SAFE_WS? {c}\nstart: think? json_body\n"));
    }
    Ok(g)
}

fn mistral_tool_rules(
    g: &mut String,
    i: usize,
    t: &ToolDef,
    toks: ToolTokens,
    constrained: bool,
) -> Result<(), String> {
    let schema = if !constrained {
        json!({"type": "object"})
    } else {
        match &t.parameters {
            None | Some(Value::Null) | Some(Value::Bool(true)) => {
                json!({"type": "object", "properties": {}, "additionalProperties": false})
            }
            Some(Value::Object(m)) if m.is_empty() => {
                json!({"type": "object", "properties": {}, "additionalProperties": false})
            }
            Some(v @ Value::Object(_)) => v.clone(),
            Some(_) => {
                return Err(format!(
                    "tool {:?}: parameters must be a JSON schema object",
                    t.name
                ))
            }
        }
    };
    let name_lit = lit(&t.name);
    g.push_str(&format!(
        "args{i}: %json {}\n\
         call{i}: <[{}]> SAFE_WS? {} <[{}]> SAFE_WS? args{i} SAFE_WS?\n",
        mistral_json(&schema),
        toks.open,
        name_lit,
        toks.close
    ));
    Ok(())
}

/// A JSON schema for Mistral's `%json`: a whitespace run between JSON tokens
/// is bounded to 64 bytes (nested pretty-printing still fits), so a model that
/// wants to continue prose after a key (and is masked to JSON syntax there)
/// cannot stall on whitespace instead of the required `:`.  An
/// explicit `x-guidance` in the schema is kept as given.
fn mistral_json(schema: &Value) -> String {
    let mut s = schema.clone();
    if let Some(m) = s.as_object_mut() {
        if !m.contains_key("x-guidance") {
            m.insert("x-guidance".to_string(), json!({"whitespace_pattern": r"[\x20\x0A\x0D\x09]{1,64}"}));
        }
    }
    json_text(&s)
}

/// A JSON value as one line of Lark source.
fn json_text(v: &Value) -> String {
    serde_json::to_string(v).expect("a JSON value serialises")
}

/// A Lark string literal.
fn lit(s: &str) -> String {
    json_text(&Value::String(s.to_string()))
}

/// The rules for calling tool `i`: `call{i}`, constrained to its parameter
/// schema, or (`!constrained`) any body.
fn tool_rules(g: &mut String, i: usize, t: &ToolDef, toks: ToolTokens, constrained: bool) -> Result<(), String> {
    let (o, c) = (toks.open, toks.close);
    let head = lit(&format!("\n<function={}>\n", t.name));
    if !constrained {
        // its name, then anything
        g.push_str(&format!("FREE{i}: /(?s:.*)/\ncall{i}: <[{o}]> {head} FREE{i} <[{c}]>\n"));
        return Ok(());
    }
    let tail = lit("</function>\n");
    let params = param_rules(g, i, t)?;
    g.push_str(&format!("call{i}: <[{o}]> {head} {params} {tail} <[{c}]>\n"));
    Ok(())
}

/// The parameter rules of tool `i`; returns the expression for its body.
fn param_rules(g: &mut String, i: usize, t: &ToolDef) -> Result<String, String> {
    let bad = |why: &str| format!("tool {:?}: {why}", t.name);
    let Some(p) = &t.parameters else {
        return Ok(String::new());
    };
    let Some(obj) = p.as_object() else {
        return Err(bad("parameters must be a JSON schema object"));
    };
    if let Some(ty) = obj.get("type") {
        if ty != "object" {
            return Err(bad("parameters must be a schema of \"type\": \"object\""));
        }
    }
    for k in ["anyOf", "oneOf", "allOf", "$ref", "not", "if", "patternProperties"] {
        if obj.contains_key(k) {
            return Err(bad(&format!("{k} at the top of the parameters schema is not supported")));
        }
    }
    let props = match obj.get("properties") {
        None => None,
        Some(Value::Object(m)) => Some(m),
        Some(_) => return Err(bad("properties must be an object")),
    };
    let required: Vec<&str> = obj
        .get("required")
        .and_then(Value::as_array)
        .map(|a| a.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();
    let closed = obj.get("additionalProperties") == Some(&Value::Bool(false));
    let props = match props {
        Some(m) if !m.is_empty() => m,
        // no declared parameters: any `<parameter=..>` blocks, unless closed
        _ if closed => return Ok(String::new()),
        _ => {
            g.push_str(&format!(
                "PNAME{i}: /[^<>\\n]+/\n{}\nfparam{i}: \"<parameter=\" PNAME{i} \">\\n\" FVAL{i}\n",
                raw_value(&format!("FVAL{i}"))
            ));
            return Ok(format!("fparam{i}*"));
        }
    };
    for r in &required {
        if !props.contains_key(*r) {
            return Err(bad(&format!("required parameter {r:?} is not among the properties")));
        }
    }
    // `$defs` / `definitions` travel with every parameter's schema, so a
    // `$ref` into them still resolves
    let mut defs = Map::new();
    for k in ["$defs", "definitions"] {
        if let Some(d) = obj.get(k) {
            defs.insert(k.to_string(), d.clone());
        }
    }
    let mut seq = Vec::new();
    for (j, (key, schema)) in props.iter().enumerate() {
        if key.contains('>') || key.contains('\n') {
            return Err(bad(&format!("parameter name {key:?} cannot be written in a tool call")));
        }
        let open = lit(&format!("<parameter={key}>\n"));
        let close = lit("\n</parameter>\n");
        let rule = format!("p{i}_{j}");
        match raw_string(schema) {
            Some(RawString::Any) => {
                g.push_str(&format!("{}\n{rule}: {open} V{i}_{j}\n", raw_value(&format!("V{i}_{j}"))));
            }
            Some(RawString::OneOf(vals)) => {
                let alts: Vec<String> = vals.iter().map(|v| lit(v)).collect();
                g.push_str(&format!("{rule}: {open} ({}) {close}\n", alts.join(" | ")));
            }
            None => {
                let mut s = match schema {
                    Value::Bool(true) => json!({}),
                    Value::Object(_) => schema.clone(),
                    _ => return Err(bad(&format!("the schema of parameter {key:?} must be an object"))),
                };
                if let Value::Object(m) = &mut s {
                    for (k, d) in &defs {
                        m.entry(k.clone()).or_insert_with(|| d.clone());
                    }
                }
                g.push_str(&format!("v{i}_{j}: %json {}\n{rule}: {open} v{i}_{j} {close}\n", json_text(&s)));
            }
        }
        seq.push(if required.contains(&key.as_str()) { rule } else { format!("{rule}?") });
    }
    Ok(seq.join(" "))
}

/// A terminal for a raw parameter value and its end: text that does not
/// contain `\n</parameter>`, then `\n</parameter>\n`.  The template's
/// parser ends a value at the first `\n</parameter>`, so a value can never
/// contain one.
///
/// "Does not contain W" is spelled out as a plain regular expression (the
/// automaton that tracks how much of W was just seen) rather than with a
/// lazy terminal or `& ~`: with either of those llguidance cannot use its
/// precomputed token classes and walks the whole 248k vocabulary for every
/// mask (~2 ms a token, against tens of microseconds).
fn raw_value(name: &str) -> String {
    const W: &str = "</parameter>"; // after the newline
    let esc = |c: char| match c {
        '/' => "\\/".to_string(),
        c => c.to_string(),
    };
    let chars: Vec<char> = W.chars().collect();
    // a proper prefix of W (possibly empty), as an alternation
    let prefixes: Vec<String> = (0..chars.len()).map(|k| chars[..k].iter().map(|&c| esc(c)).collect()).collect();
    let pfx = format!("(?:{})", prefixes.join("|"));
    // after a newline: a prefix of W, then a character that breaks it
    let brk: Vec<String> = (0..chars.len())
        .map(|k| {
            let p: String = chars[..k].iter().map(|&c| esc(c)).collect();
            format!("{p}[^{}\\n]", esc(chars[k]))
        })
        .collect();
    let brk = format!("(?:{})", brk.join("|"));
    // newline-separated restarts: `\n` + prefix, then another newline
    let x = format!("(?:[^\\n]|\\n(?:{pfx}\\n)*{brk})*(?:\\n(?:{pfx}\\n)*{pfx})?");
    format!("{name}: /{x}/ \"\\n</parameter>\\n\"")
}

enum RawString {
    /// Any text (not containing `\n</parameter>`).
    Any,
    /// One of these strings.
    OneOf(Vec<String>),
}

/// How a parameter is written when it is a plain string: as raw text, the
/// way the chat template renders string arguments.  `None`: write it as JSON
/// (anything that is not a plain string, or a string with constraints only
/// a JSON string grammar checks).
fn raw_string(schema: &Value) -> Option<RawString> {
    let obj = schema.as_object()?;
    if obj.get("type").and_then(Value::as_str) != Some("string") {
        return None;
    }
    if ["pattern", "format", "minLength", "maxLength", "$ref", "anyOf", "oneOf", "allOf", "not"]
        .iter()
        .any(|k| obj.contains_key(*k))
    {
        return None;
    }
    if let Some(c) = obj.get("const") {
        return Some(RawString::OneOf(vec![c.as_str()?.to_string()]));
    }
    if let Some(e) = obj.get("enum") {
        let vals: Option<Vec<String>> = e.as_array()?.iter().map(|v| v.as_str().map(str::to_string)).collect();
        let vals = vals?;
        if vals.is_empty() || vals.iter().any(|v| v.contains("\n</parameter>")) {
            return None;
        }
        return Some(RawString::OneOf(vals));
    }
    Some(RawString::Any)
}

/// Whether a parameter schema is a string, so that a tool call's raw text for
/// it is the value itself (the template's parser reads `42` as a number).
pub fn is_string_schema(schema: Option<&Value>) -> bool {
    schema.and_then(|s| s.get("type")).and_then(Value::as_str) == Some("string")
}

// --------------------------------------------------------------- matching

/// Set every token `mask` does not allow to `-inf`.  Ids past the mask (a
/// row wider than the vocabulary the mask covers) are disallowed too.
pub fn apply_mask(mask: &SimpleVob, row: &mut [f32]) {
    let words = mask.as_slice();
    for (w, chunk) in row.chunks_mut(32).enumerate() {
        let bits = words.get(w).copied().unwrap_or(0);
        if bits == u32::MAX && chunk.len() == 32 {
            continue;
        }
        if bits == 0 {
            chunk.fill(f32::NEG_INFINITY);
            continue;
        }
        for (b, x) in chunk.iter_mut().enumerate() {
            if bits & (1 << b) == 0 {
                *x = f32::NEG_INFINITY;
            }
        }
    }
}

/// Mask-computation time, for `TENYAK_DEBUG=grammar-trace` and the benchmarks.
#[derive(Clone, Copy, Debug, Default)]
pub struct MaskTime {
    pub masks: u64,
    /// Masks the helper had ready when `sample` asked (computed during the
    /// forward).
    pub ready: u64,
    pub compute_s: f64,
    /// Time `sample` spent getting its masks: computing the ones the helper
    /// had not, or waiting for the helper to finish one.
    pub wait_s: f64,
}

/// The matcher and the work not yet done on it.
struct Shared {
    matcher: Matcher,
    /// Committed tokens the matcher has not consumed yet.
    pending: Vec<u32>,
    /// Tokens consumed.
    consumed: usize,
    /// The mask for the state after `consumed` tokens, when computed and not
    /// yet taken.
    mask: Option<Result<SimpleVob, String>>,
    /// `consumed` when `mask` was last computed.
    mask_at: Option<usize>,
    time: MaskTime,
}

impl Shared {
    /// Consume the pending tokens and compute the mask, unless done already.
    /// Returns whether there was anything to do.
    fn advance(&mut self) -> bool {
        if self.pending.is_empty() && self.mask_at == Some(self.consumed) {
            return false;
        }
        let t0 = Instant::now();
        let mut err = None;
        for t in std::mem::take(&mut self.pending) {
            self.consumed += 1;
            if err.is_none() {
                if let Err(e) = self.matcher.consume_token(t) {
                    err = Some(e.to_string());
                }
            }
        }
        self.mask = Some(match err {
            Some(e) => Err(e),
            None => self.matcher.compute_mask_or_eos().map_err(|e| e.to_string()),
        });
        self.mask_at = Some(self.consumed);
        self.time.masks += 1;
        self.time.compute_s += t0.elapsed().as_secs_f64();
        true
    }
}

/// One request's matcher, shared with a helper thread so the next mask is
/// computed while the GPU runs the next forward.
///
/// [`Constraint::mask`] returns the mask for the state after every committed
/// token, [`Constraint::commit`] queues one more token and wakes the helper.
/// Whichever of the two threads takes the lock first consumes the queued
/// tokens and computes the mask; the other finds it done.  In plain decoding
/// the helper has the whole forward to do it, so `sample` finds the mask
/// ready.  In a speculative verify the rows after the first are sampled
/// right after the previous row's commit, before the helper has woken up, so
/// `sample` computes those masks itself (tens of microseconds each) rather
/// than wait for a thread wake-up and a reply.
pub struct Constraint {
    shared: Arc<Mutex<Shared>>,
    wake: Sender<()>,
    mask: Option<SimpleVob>,
    error: Option<String>,
    wait_s: f64,
    ready: u64,
}

impl Constraint {
    /// Start the helper on a compiled matcher; it computes the first mask
    /// at once (during the prefill).
    pub fn new(matcher: Matcher) -> Self {
        let shared = Arc::new(Mutex::new(Shared {
            matcher,
            pending: Vec::new(),
            consumed: 0,
            mask: None,
            mask_at: None,
            time: MaskTime::default(),
        }));
        let (wake, woken) = channel::<()>();
        let sh = shared.clone();
        std::thread::Builder::new()
            .name("tenyak-grammar".into())
            .spawn(move || {
                let lock = || sh.lock().unwrap_or_else(|e| e.into_inner());
                lock().advance();
                while woken.recv().is_ok() {
                    lock().advance();
                }
            })
            .expect("spawn the grammar helper thread");
        Constraint { shared, wake, mask: None, error: None, wait_s: 0.0, ready: 0 }
    }

    /// The allowed tokens after every committed token.
    pub fn mask(&mut self) -> Result<&SimpleVob, String> {
        if let Some(e) = &self.error {
            return Err(e.clone());
        }
        if self.mask.is_none() {
            let t0 = Instant::now();
            let mut sh = self.shared.lock().unwrap_or_else(|e| e.into_inner());
            if !sh.advance() {
                self.ready += 1;
            }
            let m = sh.mask.take().expect("advance leaves a mask");
            drop(sh);
            self.wait_s += t0.elapsed().as_secs_f64();
            match m {
                Ok(m) => self.mask = Some(m),
                Err(e) => {
                    self.error = Some(e.clone());
                    return Err(e);
                }
            }
        }
        Ok(self.mask.as_ref().expect("a mask"))
    }

    /// Advance over a committed token.
    pub fn commit(&mut self, token: u32) {
        self.mask = None;
        self.shared.lock().unwrap_or_else(|e| e.into_inner()).pending.push(token);
        // the helper is gone only if it panicked; `mask` then computes alone
        let _ = self.wake.send(());
    }

    /// Masks computed so far and the time they took.
    pub fn time(&self) -> MaskTime {
        let t = self.shared.lock().unwrap_or_else(|e| e.into_inner()).time;
        MaskTime { ready: self.ready, wait_s: self.wait_s, ..t }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool(name: &str, params: Value, strict: bool) -> ToolDef {
        ToolDef { name: name.into(), parameters: Some(params), strict }
    }

    #[test]
    fn nothing_to_constrain_is_no_grammar() {
        let spec = Spec {
            json: None,
            tools: vec![tool("f", json!({"type": "object"}), false)],
            choice: ToolChoice::Auto,
            parallel: true,
        };
        for thinking in [true, false] {
            assert!(build_lark(ChatFormat::Qwen4, &spec, None, thinking).unwrap().is_none());
            assert!(build_lark(ChatFormat::Inkling2, &spec, None, thinking).unwrap().is_none());
            assert!(build_lark(ChatFormat::Mistral, &spec, None, thinking).unwrap().is_none());
        }
    }

    #[test]
    fn forced_tools_need_the_control_tokens_and_the_named_tool() {
        let mut spec = Spec {
            json: None,
            tools: vec![tool("f", json!({"type": "object", "properties": {"a": {"type": "string"}}}), false)],
            choice: ToolChoice::Required,
            parallel: true,
        };
        assert!(build_lark(ChatFormat::Qwen4, &spec, None, true).is_err());
        let toks = Some(ToolTokens { open: 10, close: 11 });
        let g = build_lark(ChatFormat::Qwen4, &spec, toks, true).unwrap().unwrap();
        assert!(g.contains("start: calls"), "{g}");
        let gi = build_lark(ChatFormat::Inkling2, &spec, None, true).unwrap().unwrap();
        assert!(gi.contains("start: think_msg* calls"), "{gi}");
        assert!(gi.contains("<|content_invoke_tool_json|>"), "{gi}");
        // thinking off: no thinking message, and no rule for one
        let gi_off = build_lark(ChatFormat::Inkling2, &spec, None, false).unwrap().unwrap();
        assert!(gi_off.contains("start: calls") && !gi_off.contains("think_msg"), "{gi_off}");
        assert!(gi_off.contains("<|content_invoke_tool_json|>"), "{gi_off}");
        spec.choice = ToolChoice::Named("g".into());
        assert!(build_lark(ChatFormat::Qwen4, &spec, toks, true).is_err());
        assert!(build_lark(ChatFormat::Inkling2, &spec, None, true).is_err());
        assert!(build_lark(ChatFormat::Inkling2, &spec, None, false).is_err());
    }

    /// The four shapes `build_lark` has for a constrained request: a schema only;
    /// forced tools; a schema with tools under `auto`; strict tools under `auto`
    /// with no schema.  The schema is any object; the tool is `f`, taking any object.
    fn grammar_shapes() -> [(&'static str, Spec); 4] {
        let obj = || json!({"type": "object"});
        let f = || tool("f", obj(), true);
        let spec = |json: Option<Value>, tools, choice, parallel| Spec { json, tools, choice, parallel };
        [
            ("schema only", spec(Some(obj()), vec![], ToolChoice::Auto, true)),
            ("forced tools", spec(None, vec![f()], ToolChoice::Required, true)),
            ("schema + tools, auto", spec(Some(obj()), vec![f()], ToolChoice::Auto, false)),
            ("strict tools, auto, no schema", spec(None, vec![f()], ToolChoice::Auto, true)),
        ]
    }

    #[test]
    fn qwen4_grammar_ignores_thinking_and_inkling_thinking_on_is_unchanged() {
        let toks = Some(ToolTokens { open: 10, close: 11 });
        let think = "think_msg: <|message_model|> <|content_thinking|> FREE <|end_message|>\n";
        let free = "FREE: /(?s:.*)/\n";
        let tools = "args0: %json {\"type\":\"object\"}\n\
            call0: <|message_model|> \"f\" <|content_invoke_tool_json|> \"{\\\"name\\\":\\\"f\\\",\\\"args\\\":\" args0 \"}\" <|end_message|>\n\
            call: call0\n";
        let body = "content_body: %json {\"type\":\"object\"}\n\
            text_msg: <|message_model|> <|content_text|> content_body <|end_message|>\n";
        // Inkling2's grammar before #97, literally, for each shape (thinking on)
        let before = [
            format!("{free}{think}{body}start: think_msg* text_msg\n"),
            format!("{free}{think}{tools}calls: call+\nstart: think_msg* calls\n"),
            format!("{free}{think}{tools}calls: call\n{body}start: think_msg* (text_msg | calls)\n"),
            format!(
                "{free}{think}{tools}calls: call+\n\
                 text_msg: <|message_model|> (<|content_text|> | <|content_tool_error|> | <|content_invoke_tool_text|>) FREE <|end_message|>\n\
                 start: think_msg* (text_msg+ calls? | calls)\n"
            ),
        ];
        for ((name, spec), before) in grammar_shapes().iter().zip(&before) {
            let q = |thinking| build_lark(ChatFormat::Qwen4, spec, toks, thinking).unwrap().unwrap();
            assert_eq!(q(true), q(false), "Qwen4 ignores thinking: {name}");

            let ink = |thinking| build_lark(ChatFormat::Inkling2, spec, None, thinking).unwrap().unwrap();
            assert_eq!(&ink(true), before, "thinking on is unchanged: {name}");
            // thinking off: the same grammar without the thinking message.  `FREE` stays
            // only where `text_msg` uses it (strict tools under auto, no schema).
            let off = ink(false);
            assert!(!off.contains("think_msg") && !off.contains("content_thinking"), "{name}: {off}");
            let keeps_free = name.starts_with("strict tools");
            assert_eq!(off.contains("FREE:"), keeps_free, "{name}: {off}");
            let mut want = before.replace(think, "").replace("think_msg* ", "");
            if !keeps_free {
                want = want.replacen(free, "", 1);
            }
            assert_eq!(off, want, "thinking off drops only the thinking message: {name}");
        }
    }

    #[test]
    fn raw_strings_and_json_values() {
        assert!(matches!(raw_string(&json!({"type": "string"})), Some(RawString::Any)));
        assert!(matches!(raw_string(&json!({"type": "string", "enum": ["a", "b"]})), Some(RawString::OneOf(_))));
        assert!(raw_string(&json!({"type": "string", "pattern": "^a+$"})).is_none());
        assert!(raw_string(&json!({"type": "integer"})).is_none());
        assert!(raw_string(&json!({"type": ["string", "null"]})).is_none());
    }

    #[test]
    fn a_raw_string_value_ends_at_the_first_terminator() {
        let tok = crate::test_tok::qwen4();
        let g = Grammars::new(tok.clone(), 248_320, tok.special_token_id("<|im_end|>").unwrap());
        let lark = format!("{}\nstart: V\n", raw_value("V"));
        let accepts = |text: &str| {
            let mut m = g.compile(&lark).unwrap();
            let ids = tok.encode_ordinary(text);
            m.try_consume_tokens(&ids).unwrap() == ids.len() && m.is_accepting().unwrap()
        };
        assert!(accepts("Paris\n</parameter>\n"));
        assert!(accepts("two\nlines </parameter>\n</param\n\n</parameter>\n"));
        assert!(accepts("\n</parameter>\n"), "an empty value");
        assert!(!accepts("a\n</parameter>\nb\n</parameter>\n"), "nothing past the first terminator");
        assert!(!accepts("a\n</parameter>"), "the terminator's newline");
    }

    #[test]
    fn llguidance_options_inside_a_schema_are_honoured() {
        let tok = crate::test_tok::qwen4();
        let g = Grammars::new(tok.clone(), 248_320, tok.special_token_id("<|im_end|>").unwrap());
        let s = json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"],
                       "additionalProperties": false, "x-guidance": {"whitespace_flexible": false}});
        let lark = build_lark(ChatFormat::Qwen4, &schema_spec(s), None, true).unwrap().unwrap();
        let accepts = |text: &str| {
            let mut m = g.compile(&lark).unwrap();
            let ids = tok.encode_ordinary(text);
            m.try_consume_tokens(&ids).unwrap() == ids.len()
        };
        assert!(accepts("{\"a\":1}"));
        assert!(!accepts("{ \"a\": 1}"));
    }

    #[test]
    fn inkling2_grammar_allows_optional_thinking_and_enforces_schema_and_tools() {
        let tok = crate::test_tok::inkling2();
        let eos = tok.special_token_id(ChatFormat::Inkling2.end_of_turn_token()).unwrap();
        let g = Grammars::new(tok.clone(), 201_024, eos);

        let schema = json!({
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a"],
            "additionalProperties": false
        });
        let lark = build_lark(ChatFormat::Inkling2, &schema_spec(schema.clone()), None, true).unwrap().unwrap();
        let accepts = |lark: &str, text: &str| {
            let mut m = g.compile(lark).unwrap();
            let ids = tok.encode(text);
            m.try_consume_tokens(&ids).unwrap() == ids.len()
                && m.is_accepting().unwrap()
                && m.compute_mask_or_eos().unwrap().is_allowed(eos)
        };
        assert!(accepts(&lark, "<|message_model|><|content_text|>{\"a\": 1}<|end_message|>"));
        assert!(accepts(
            &lark,
            "<|message_model|><|content_thinking|>let me think<|end_message|><|message_model|><|content_text|>{\"a\": 1}<|end_message|>"
        ));
        assert!(!accepts(&lark, "<|message_model|><|content_text|>{\"a\": 1}"));
        assert!(!accepts(&lark, "<|message_model|><|content_text|>{\"a\": \"bad\"}<|end_message|>"));
        assert!(!accepts(&lark, "{\"a\": 1}"));
        // thinking off: the JSON message alone; a thinking message first is refused
        let lark_off = build_lark(ChatFormat::Inkling2, &schema_spec(schema), None, false).unwrap().unwrap();
        assert!(accepts(&lark_off, "<|message_model|><|content_text|>{\"a\": 1}<|end_message|>"));
        assert!(!accepts(
            &lark_off,
            "<|message_model|><|content_thinking|>let me think<|end_message|><|message_model|><|content_text|>{\"a\": 1}<|end_message|>"
        ));
        assert!(!accepts(&lark_off, "<|message_model|><|content_text|>{\"a\": \"bad\"}<|end_message|>"));

        let spec = Spec {
            json: None,
            tools: vec![
                tool("get_weather", json!({
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                    "additionalProperties": false
                }), true),
            ],
            choice: ToolChoice::Auto,
            parallel: false,
        };
        let tool_lark = build_lark(ChatFormat::Inkling2, &spec, None, true).unwrap().unwrap();
        assert!(accepts(
            &tool_lark,
            "<|message_model|><|content_text|>Sunny today.<|end_message|>"
        ));
        assert!(accepts(
            &tool_lark,
            "<|message_model|><|content_thinking|>check<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>"
        ));
        assert!(!accepts(
            &tool_lark,
            "<|message_model|>other_tool<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>"
        ));
        assert!(accepts(
            &tool_lark,
            "<|message_model|><|content_text|>part 1<|end_message|><|message_model|><|content_text|>part 2<|end_message|>"
        ));
        assert!(accepts(
            &tool_lark,
            "<|message_model|><|content_tool_error|>warn<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>"
        ));

        // thinking off, strict tools under auto (the branch whose `text_msg` uses `FREE`):
        // text and calls as before, no thinking message
        let tool_off = build_lark(ChatFormat::Inkling2, &spec, None, false).unwrap().unwrap();
        let call = "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>";
        let text = "<|message_model|><|content_text|>Sunny today.<|end_message|>";
        let think = "<|message_model|><|content_thinking|>check<|end_message|>";
        assert!(accepts(&tool_off, text));
        assert!(accepts(&tool_off, call));
        assert!(accepts(&tool_off, &format!("{text}{call}")));
        assert!(!accepts(&tool_off, &format!("{think}{call}")));
        assert!(!accepts(&tool_off, &format!("{think}{text}")));

        // Parameters object omitting "type" gets "type": "object" injected.
        let untyped_spec = Spec {
            json: None,
            tools: vec![tool("ping", json!({"properties": {"x": {"type": "integer"}}}), true)],
            choice: ToolChoice::Required,
            parallel: false,
        };
        let untyped_lark = build_lark(ChatFormat::Inkling2, &untyped_spec, None, true).unwrap().unwrap();
        assert!(accepts(
            &untyped_lark,
            "<|message_model|>ping<|content_invoke_tool_json|>{\"name\":\"ping\",\"args\":{\"x\":1}}<|end_message|>"
        ));
        assert!(!accepts(
            &untyped_lark,
            "<|message_model|>ping<|content_invoke_tool_json|>{\"name\":\"ping\",\"args\":123}<|end_message|>"
        ));
    }

    #[test]
    fn mistral_grammar_allows_optional_thinking_schema_and_tool_args() {
        let tok = crate::test_tok::mistral();
        let eos = tok.special_token_id("</s>").unwrap();
        let g = Grammars::new(tok.clone(), 262_144, eos);
        let toks = Some(ToolTokens {
            open: tok.special_token_id("[TOOL_CALLS]").unwrap(),
            close: tok.special_token_id("[ARGS]").unwrap(),
        });

        let schema = json!({
            "type": "object",
            "properties": {"a": {"type": "integer"}},
            "required": ["a"],
            "additionalProperties": false
        });
        let lark = build_lark(ChatFormat::Mistral, &schema_spec(schema.clone()), None, true)
            .unwrap()
            .unwrap();
        let accepts = |lark: &str, text: &str| {
            let mut m = g.compile(lark).unwrap();
            let ids = tok.encode(text);
            m.try_consume_tokens(&ids).unwrap() == ids.len()
                && m.is_accepting().unwrap()
                && m.compute_mask_or_eos().unwrap().is_allowed(eos)
        };
        assert!(accepts(&lark, "{\"a\": 1}"));
        assert!(accepts(&lark, "{\n    \"a\": 1\n}"));
        assert!(accepts(&lark, "[THINK]let me think[/THINK]{\"a\": 1}"));
        assert!(!accepts(&lark, "[THINK]let me think[/THINK]"));
        assert!(!accepts(&lark, "{\"a\": \"bad\"}"));
        // A whitespace run between JSON tokens is bounded so a prose-seeking
        // model cannot stall on whitespace before the required colon; a user's
        // own x-guidance still wins.
        let indented = |n: usize| format!("{{\n{}\"a\": 1}}", " ".repeat(n));
        assert!(accepts(&lark, &indented(63)));
        assert!(!accepts(&lark, &indented(64)));
        let mut explicit = schema.clone();
        explicit.as_object_mut().unwrap().insert("x-guidance".into(), json!({"whitespace_flexible": false}));
        let lark_explicit = build_lark(ChatFormat::Mistral, &schema_spec(explicit), None, true)
            .unwrap()
            .unwrap();
        assert!(accepts(&lark_explicit, "{\"a\":1}"));
        assert!(!accepts(&lark_explicit, "{\"a\": 1}"));
        // Mistral reasoning cannot be turned off, so thinking stays optional
        // in the grammar even with the request's thinking flag off.
        let lark_off = build_lark(ChatFormat::Mistral, &schema_spec(schema.clone()), None, false)
            .unwrap()
            .unwrap();
        assert!(accepts(&lark_off, "[THINK]hmm[/THINK]{\"a\": 1}"));

        let weather = tool(
            "get_weather",
            json!({
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer", "minimum": 1}},
                "required": ["city"],
                "additionalProperties": false
            }),
            true,
        );
        let forced = Spec {
            json: None,
            tools: vec![weather.clone()],
            choice: ToolChoice::Required,
            parallel: true,
        };
        let tool_lark = build_lark(ChatFormat::Mistral, &forced, toks, true)
            .unwrap()
            .unwrap();
        let call = "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\",\"days\":2}";
        assert!(accepts(&tool_lark, call));
        assert!(accepts(
            &tool_lark,
            "[THINK]checking[/THINK][TOOL_CALLS] get_weather[ARGS] {\"city\": \"Oslo\"} "
        ));
        assert!(accepts(
            &tool_lark,
            &format!("{call}[TOOL_CALLS]get_weather[ARGS]{{\"city\":\"Oslo\"}}")
        ));
        assert!(!accepts(&tool_lark, "plain text"));
        assert!(!accepts(
            &tool_lark,
            "[TOOL_CALLS]other_tool[ARGS]{\"city\":\"Paris\"}"
        ));
        assert!(!accepts(
            &tool_lark,
            "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\",\"days\":-1}"
        ));

        // A forced choice constrains even a tool that is not marked strict.
        let loose = tool(
            "search",
            json!({
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
                "additionalProperties": false
            }),
            false,
        );
        let forced_loose = Spec { tools: vec![loose], ..forced.clone() };
        let loose_lark = build_lark(ChatFormat::Mistral, &forced_loose, toks, true)
            .unwrap()
            .unwrap();
        assert!(accepts(&loose_lark, "[TOOL_CALLS]search[ARGS]{\"query\":\"x\"}"));
        assert!(!accepts(&loose_lark, "[TOOL_CALLS]search[ARGS]{\"other\":1}"));

        let single = Spec { parallel: false, ..forced.clone() };
        let single_lark = build_lark(ChatFormat::Mistral, &single, toks, true)
            .unwrap()
            .unwrap();
        assert!(!accepts(
            &single_lark,
            &format!("{call}[TOOL_CALLS]get_weather[ARGS]{{\"city\":\"Oslo\"}}")
        ));

        let named = Spec { choice: ToolChoice::Named("get_weather".into()), ..forced };
        let named_lark = build_lark(ChatFormat::Mistral, &named, toks, true)
            .unwrap()
            .unwrap();
        assert!(accepts(&named_lark, call));

        let strict_auto = Spec {
            json: None,
            tools: vec![weather.clone()],
            choice: ToolChoice::Auto,
            parallel: true,
        };
        let auto_lark = build_lark(ChatFormat::Mistral, &strict_auto, toks, true)
            .unwrap()
            .unwrap();
        assert!(accepts(&auto_lark, "Sunny today."));
        assert!(accepts(&auto_lark, call));
        assert!(accepts(&auto_lark, &format!("Let me look that up. {call}")));

        let schema_and_tools = Spec {
            json: Some(schema.clone()),
            tools: vec![weather],
            choice: ToolChoice::Auto,
            parallel: true,
        };
        let union_lark = build_lark(ChatFormat::Mistral, &schema_and_tools, toks, true)
            .unwrap()
            .unwrap();
        assert!(accepts(&union_lark, "{\"a\": 1}"));
        assert!(accepts(&union_lark, call));
        assert!(accepts(&union_lark, &format!("Calling: {call}")));
        assert!(!accepts(&union_lark, "plain text"));
    }

    fn schema_spec(s: Value) -> Spec {
        Spec { json: Some(s), tools: Vec::new(), choice: ToolChoice::Auto, parallel: true }
    }

    #[test]
    fn mask_application() {
        let mut v = SimpleVob::alloc(70);
        v.allow_token(3);
        v.allow_token(64);
        let mut row = vec![1.0f32; 70];
        apply_mask(&v, &mut row);
        let kept: Vec<usize> = (0..70).filter(|&i| row[i].is_finite()).collect();
        assert_eq!(kept, vec![3, 64]);
    }
}
