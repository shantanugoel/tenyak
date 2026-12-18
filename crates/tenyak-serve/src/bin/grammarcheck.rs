//! Constrained decoding on the real tokenizer, without the model.
//!
//!   ./target/release/grammarcheck [models/qwen4-35b-a3b] [--vocab 248320]
//!
//! For each grammar the server builds (JSON schemas with nested objects,
//! enums, arrays, `$ref` and `anyOf`; `json_object`; forced and strict tool
//! calls in the chat template's format), feeds a valid response token by
//! token and checks that every token is allowed by the mask computed before
//! it and that the end-of-turn token is allowed at the end; then feeds a
//! corrupted response (the negative control) and checks that the mask rejects
//! it, at the position where it goes wrong (for Inkling2 with thinking off, a
//! thinking message is such a corruption).  Reports the time per mask and per
//! mask application on a full-width logits row.  Nothing here touches the
//! GPU.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde_json::{json, Value};
use tenyak_serve::grammar::{apply_mask, build_lark, Grammars, Spec, ToolChoice, ToolDef, ToolTokens};
use tenyak_tokenizer::{ChatFormat, GrammarDialect, Tokenizer};

struct Case {
    name: &'static str,
    spec: Spec,
    /// The request has thinking on (`build_lark`'s `thinking`).  Only Inkling2's
    /// grammar depends on it: with it off no thinking message is admitted.
    thinking: bool,
    good: String,
    /// A response that must be rejected, and the byte offset of its first
    /// wrong character.
    bad: String,
}

fn schema_spec(s: Value) -> Spec {
    Spec { json: Some(s), tools: Vec::new(), choice: ToolChoice::Auto, parallel: true }
}

fn weather() -> ToolDef {
    ToolDef {
        name: "get_weather".into(),
        parameters: Some(json!({
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                "days": {"type": "integer", "minimum": 1, "maximum": 14},
                "hourly": {"type": "boolean"}
            },
            "required": ["city", "days"],
            "additionalProperties": false
        })),
        strict: true,
    }
}

fn search() -> ToolDef {
    ToolDef {
        name: "search".into(),
        parameters: Some(json!({
            "type": "object",
            "properties": {"query": {"type": "string"}, "filters": {"$ref": "#/$defs/f"}},
            "required": ["query"],
            "$defs": {"f": {"type": "object", "properties": {"site": {"type": "string"}}, "required": ["site"],
                            "additionalProperties": false}}
        })),
        strict: false,
    }
}

fn nested_schema() -> Value {
    json!({
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "age": {"type": "integer", "minimum": 0},
            "role": {"enum": ["admin", "user", "guest"]},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 3},
            "address": {"$ref": "#/$defs/address"},
            "contact": {"anyOf": [
                {"type": "object", "properties": {"email": {"type": "string"}}, "required": ["email"],
                 "additionalProperties": false},
                {"type": "null"}
            ]}
        },
        "required": ["name", "age", "role", "tags", "address", "contact"],
        "additionalProperties": false,
        "$defs": {"address": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "zip": {"type": "string", "pattern": "^[0-9]{5}$"}},
            "required": ["city", "zip"],
            "additionalProperties": false
        }}
    })
}

fn cases(fmt: ChatFormat) -> Vec<Case> {
    let nested = nested_schema();
    let good = r#"{"name": "Ada", "age": 36, "role": "admin", "tags": ["math", "engines"], "address": {"city": "London", "zip": "12345"}, "contact": {"email": "ada@example.com"}}"#;
    match fmt.caps().grammar {
        GrammarDialect::ToolCallXml => qwen4_cases(nested, good),
        GrammarDialect::MessageBlocks => inkling2_cases(nested, good),
        GrammarDialect::ToolCallArgs => mistral_cases(nested, good),
        GrammarDialect::Unsupported => Vec::new(),
    }
}

fn qwen4_cases(nested: Value, good: &str) -> Vec<Case> {
    let tc = |body: &str| format!("<tool_call>\n{body}</tool_call>");
    vec![
        Case {
            name: "json_schema: nested object, enum, array, $ref, anyOf, pattern",
            spec: schema_spec(nested.clone()),
            thinking: true,
            good: good.into(),
            bad: good.replace("\"admin\"", "\"root\""),
        },
        Case {
            name: "json_schema: array bounds (maxItems 3)",
            spec: schema_spec(nested.clone()),
            thinking: true,
            good: good.replace(r#"["math", "engines"]"#, r#"["a", "b", "c"]"#),
            bad: good.replace(r#"["math", "engines"]"#, r#"["a", "b", "c", "d"]"#),
        },
        Case {
            name: "json_schema: the pattern of a $ref'd property",
            spec: schema_spec(nested),
            thinking: true,
            good: good.into(),
            bad: good.replace("12345", "1234x"),
        },
        Case {
            name: "json_object",
            spec: schema_spec(json!({"type": "object"})),
            thinking: true,
            good: "{\n  \"anything\": [1, 2.5, null, {\"x\": true}]\n}".into(),
            bad: "[1, 2]".into(),
        },
        Case {
            name: "tool_choice required: one call, raw string, enum, integer",
            spec: Spec { json: None, tools: vec![weather(), search()], choice: ToolChoice::Required, parallel: false },
            thinking: true,
            good: tc("<function=get_weather>\n<parameter=city>\nParis, France\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n"),
            bad: tc("<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=unit>\nkelvin\n</parameter>\n</function>\n"),
        },
        Case {
            name: "tool_choice required: parallel calls, $ref'd object parameter",
            spec: Spec { json: None, tools: vec![weather(), search()], choice: ToolChoice::Required, parallel: true },
            thinking: true,
            good: tc("<function=search>\n<parameter=query>\nrust llguidance\n</parameter>\n<parameter=filters>\n{\"site\": \"github.com\"}\n</parameter>\n</function>\n")
                + "\n"
                + &tc("<function=get_weather>\n<parameter=city>\nOslo\n</parameter>\n<parameter=days>\n1\n</parameter>\n</function>\n"),
            bad: tc("<function=search>\n<parameter=query>\nx\n</parameter>\n<parameter=filters>\n{\"host\": \"github.com\"}\n</parameter>\n</function>\n"),
        },
        Case {
            name: "tool_choice named: only that function",
            spec: Spec { json: None, tools: vec![weather(), search()], choice: ToolChoice::Named("search".into()), parallel: true },
            thinking: true,
            good: tc("<function=search>\n<parameter=query>\na\nmulti-line </parameter> query\n</parameter>\n</function>\n"),
            bad: tc("<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n"),
        },
        Case {
            name: "strict tool under auto: text, then a constrained call",
            spec: Spec { json: None, tools: vec![weather(), search()], choice: ToolChoice::Auto, parallel: true },
            thinking: true,
            good: "Let me look that up.".to_string()
                + &tc("<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n"),
            bad: "Let me look that up.".to_string()
                + &tc("<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n<parameter=days>\n20\n</parameter>\n</function>\n"),
        },
    ]
}

fn inkling2_cases(nested: Value, good: &str) -> Vec<Case> {
    let think = |body: &str| format!("<|message_model|><|content_thinking|>{body}<|end_message|>");
    let txt = |body: &str| format!("<|message_model|><|content_text|>{body}<|end_message|>");
    let tc = |name: &str, args: &str| {
        format!("<|message_model|>{name}<|content_invoke_tool_json|>{{\"name\":\"{name}\",\"args\":{args}}}<|end_message|>")
    };
    vec![
        Case {
            name: "json_schema: nested object, enum, array, $ref, anyOf, pattern",
            spec: schema_spec(nested.clone()),
            thinking: true,
            good: txt(good),
            bad: txt(&good.replace("\"admin\"", "\"root\"")),
        },
        Case {
            name: "json_schema: optional thinking block before JSON",
            spec: schema_spec(nested.clone()),
            thinking: true,
            good: think("Let me construct the JSON.") + &txt(good),
            bad: think("Let me construct the JSON.") + &txt(&good.replace("\"admin\"", "\"root\"")),
        },
        Case {
            name: "json_schema: multiple thinking blocks + array bounds (maxItems 3)",
            spec: schema_spec(nested.clone()),
            thinking: true,
            good: think("step 1") + &think("step 2") + &txt(&good.replace(r#"["math", "engines"]"#, r#"["a", "b", "c"]"#)),
            bad: think("step 1") + &txt(&good.replace(r#"["math", "engines"]"#, r#"["a", "b", "c", "d"]"#)),
        },
        Case {
            name: "json_schema: the pattern of a $ref'd property",
            spec: schema_spec(nested),
            thinking: true,
            good: txt(good),
            bad: txt(&good.replace("12345", "1234x")),
        },
        Case {
            name: "json_object",
            spec: schema_spec(json!({"type": "object"})),
            thinking: true,
            good: txt("{\n  \"anything\": [1, 2.5, null, {\"x\": true}]\n}"),
            bad: txt("[1, 2]"),
        },
        Case {
            name: "tool_choice required: one call, string, enum, integer",
            spec: Spec { json: None, tools: vec![weather(), search()], choice: ToolChoice::Required, parallel: false },
            thinking: true,
            good: tc("get_weather", r#"{"city":"Paris, France","unit":"celsius","days":3}"#),
            bad: tc("get_weather", r#"{"city":"Paris","unit":"kelvin"}"#),
        },
        Case {
            name: "tool_choice required: thinking + parallel calls, $ref'd object parameter",
            spec: Spec { json: None, tools: vec![weather(), search()], choice: ToolChoice::Required, parallel: true },
            thinking: true,
            good: think("Calling search then weather.")
                + &tc("search", r#"{"query":"rust llguidance","filters":{"site":"github.com"}}"#)
                + &tc("get_weather", r#"{"city":"Oslo","days":1}"#),
            bad: tc("search", r#"{"query":"x","filters":{"host":"github.com"}}"#),
        },
        Case {
            name: "tool_choice named: only that function",
            spec: Spec { json: None, tools: vec![weather(), search()], choice: ToolChoice::Named("search".into()), parallel: true },
            thinking: true,
            good: tc("search", r#"{"query":"a\nmulti-line query"}"#),
            bad: tc("get_weather", r#"{"city":"Paris","days":3}"#),
        },
        Case {
            name: "tool_choice required: header name must match JSON name",
            spec: Spec { json: None, tools: vec![weather(), search()], choice: ToolChoice::Required, parallel: false },
            thinking: true,
            good: tc("get_weather", r#"{"city":"Rome","days":2}"#),
            bad: "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"search\",\"args\":{\"query\":\"Rome\"}}<|end_message|>".into(),
        },
        Case {
            name: "strict tool under auto: text, then a constrained call",
            spec: Spec { json: None, tools: vec![weather(), search()], choice: ToolChoice::Auto, parallel: true },
            thinking: true,
            good: txt("Let me look that up.") + &tc("get_weather", r#"{"city":"Rome","days":2}"#),
            bad: txt("Let me look that up.") + &tc("get_weather", r#"{"city":"Rome","days":20}"#),
        },
        Case {
            name: "strict tool under auto: text only",
            spec: Spec { json: None, tools: vec![weather(), search()], choice: ToolChoice::Auto, parallel: true },
            thinking: true,
            good: txt("It is sunny today."),
            bad: tc("get_weather", r#"{"city":"Rome","days":20}"#),
        },
        // Thinking off (#97): the effort-0 prompt does not stop Inkling reasoning, so
        // the grammar admits no thinking message.  Each bad response is the good one
        // behind a thinking message, so the control is rejected at token 1.
        Case {
            name: "json_schema, thinking off: no thinking message",
            spec: schema_spec(nested_schema()),
            thinking: false,
            good: txt(good),
            bad: think("Let me construct the JSON.") + &txt(good),
        },
        Case {
            name: "tool_choice required, thinking off: no thinking message",
            spec: Spec { json: None, tools: vec![weather(), search()], choice: ToolChoice::Required, parallel: false },
            thinking: false,
            good: tc("get_weather", r#"{"city":"Rome","days":2}"#),
            bad: think("Calling the weather tool.") + &tc("get_weather", r#"{"city":"Rome","days":2}"#),
        },
        Case {
            name: "strict tool under auto, thinking off: no thinking message",
            spec: Spec { json: None, tools: vec![weather(), search()], choice: ToolChoice::Auto, parallel: true },
            thinking: false,
            good: txt("Let me look that up.") + &tc("get_weather", r#"{"city":"Rome","days":2}"#),
            bad: think("Let me think.") + &txt("Let me look that up.") + &tc("get_weather", r#"{"city":"Rome","days":2}"#),
        },
    ]
}

fn mistral_cases(nested: Value, good: &str) -> Vec<Case> {
    let think = |body: &str| format!("[THINK]{body}[/THINK]");
    let tc = |name: &str, args: &str| format!("[TOOL_CALLS]{name}[ARGS]{args}");
    vec![
        Case {
            name: "json_schema: nested object, enum, array, $ref, anyOf, pattern",
            spec: schema_spec(nested.clone()),
            thinking: true,
            good: good.into(),
            bad: good.replace("\"admin\"", "\"root\""),
        },
        Case {
            name: "json_schema: optional thinking block before JSON",
            spec: schema_spec(nested.clone()),
            thinking: true,
            good: think("Let me construct the JSON.") + good,
            bad: think("Let me construct the JSON.") + &good.replace("\"admin\"", "\"root\""),
        },
        Case {
            name: "json_object",
            spec: schema_spec(json!({"type": "object"})),
            thinking: true,
            good: "{\n  \"anything\": [1, 2.5, null, {\"x\": true}]\n}".into(),
            bad: "[1, 2]".into(),
        },
        Case {
            name: "tool_choice required: one call, string, enum, integer",
            spec: Spec { json: None, tools: vec![weather(), search()], choice: ToolChoice::Required, parallel: false },
            thinking: true,
            good: tc("get_weather", r#"{"city":"Paris, France","unit":"celsius","days":3}"#),
            bad: tc("get_weather", r#"{"city":"Paris","unit":"kelvin"}"#),
        },
        Case {
            name: "tool_choice required: thinking + parallel calls, $ref'd object parameter",
            spec: Spec { json: None, tools: vec![weather(), search()], choice: ToolChoice::Required, parallel: true },
            thinking: true,
            good: think("Calling search then weather.")
                + &tc("search", r#"{"query":"rust llguidance","filters":{"site":"github.com"}}"#)
                + &tc("get_weather", r#"{"city":"Oslo","days":1}"#),
            bad: tc("search", r#"{"query":"x","filters":{"host":"github.com"}}"#),
        },
        Case {
            name: "tool_choice named: only that function",
            spec: Spec { json: None, tools: vec![weather(), search()], choice: ToolChoice::Named("search".into()), parallel: true },
            thinking: true,
            good: tc("search", r#"{"query":"a\nmulti-line query"}"#),
            bad: tc("get_weather", r#"{"city":"Paris","days":3}"#),
        },
        Case {
            name: "strict tool under auto: text, then a constrained call",
            spec: Spec { json: None, tools: vec![weather(), search()], choice: ToolChoice::Auto, parallel: true },
            thinking: true,
            good: "Let me look that up.".to_string()
                + &tc("get_weather", r#"{"city":"Rome","days":2}"#),
            bad: "Let me look that up.".to_string()
                + &tc("get_weather", r#"{"city":"Rome","days":20}"#),
        },
    ]
}

/// Tokenize a response the way the template renders one: control tokens as
/// single ids, everything else as ordinary text.
fn encode(tok: &Tokenizer, text: &str) -> Vec<u32> {
    tok.encode(text)
}

struct Run {
    accepted: usize,
    eos_ok: bool,
    mask_us: Vec<f64>,
    apply_us: Vec<f64>,
}

fn run(g: &Grammars, lark: &str, toks: &[u32], vocab: usize) -> Result<Run, String> {
    let mut m = g.compile(lark)?;
    let mut row = vec![0.5f32; vocab];
    let mut out = Run { accepted: 0, eos_ok: false, mask_us: Vec::new(), apply_us: Vec::new() };
    for &t in toks {
        let t0 = Instant::now();
        let mask = m.compute_mask().map_err(|e| e.to_string())?;
        out.mask_us.push(t0.elapsed().as_secs_f64() * 1e6);
        row.fill(0.5);
        let t1 = Instant::now();
        apply_mask(&mask, &mut row);
        out.apply_us.push(t1.elapsed().as_secs_f64() * 1e6);
        if !mask.is_allowed(t) || !row[t as usize].is_finite() {
            return Ok(out);
        }
        m.consume_token(t).map_err(|e| e.to_string())?;
        out.accepted += 1;
    }
    let mask = m.compute_mask_or_eos().map_err(|e| e.to_string())?;
    out.eos_ok = mask.is_allowed(g.eos());
    Ok(out)
}

fn pct(v: &mut [f64], p: f64) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn config_vocab_size(dir: &Path) -> Option<usize> {
    let text = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let v: Value = serde_json::from_str(&text).ok()?;
    v.get("text_config")
        .and_then(|tc| tc.get("vocab_size"))
        .or_else(|| v.get("vocab_size"))
        .and_then(Value::as_u64)
        .map(|n| n as usize)
}

fn main() {
    knobs::scan();
    let mut dir = PathBuf::from("models/qwen4-35b-a3b");
    let mut vocab: Option<usize> = None;
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--vocab" => {
                vocab = Some(args[i + 1].parse().expect("--vocab N"));
                i += 2;
            }
            a => {
                dir = PathBuf::from(a);
                i += 1;
            }
        }
    }
    let cfg = tenyak_model::ModelConfig::from_dir(&dir).expect("model config");
    let tok = Arc::new(cfg.load_tokenizer(&dir).expect("load the tokenizer"));
    let fmt = tok.chat_format();
    let vocab = vocab.unwrap_or_else(|| config_vocab_size(&dir).unwrap_or_else(|| tok.vocab_size()));
    let eos = tok
        .special_token_id(fmt.end_of_turn_token())
        .expect("end-of-turn special token");
    let tools = if fmt.caps().grammar_tool_tokens {
        let (open_name, close_name) = fmt.tool_delimiters();
        match (tok.special_token_id(open_name), tok.special_token_id(close_name)) {
            (Some(open), Some(close)) => Some(ToolTokens { open, close }),
            _ => None,
        }
    } else {
        None
    };
    let t0 = Instant::now();
    let g = Grammars::new(tok.clone(), vocab, eos);
    let _ = g.compile("start: \"x\"").expect("a trivial grammar");
    println!("format: {fmt:?}, grammar tables: {vocab} tokens, {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);

    let mut fails = 0;
    let mut all_mask = Vec::new();
    let mut all_apply = Vec::new();
    for c in cases(fmt) {
        let lark = match build_lark(fmt, &c.spec, tools, c.thinking) {
            Ok(Some(l)) => l,
            Ok(None) => {
                println!("FAIL {}: no grammar", c.name);
                fails += 1;
                continue;
            }
            Err(e) => {
                println!("FAIL {}: {e}", c.name);
                fails += 1;
                continue;
            }
        };
        let t_compile = Instant::now();
        if let Err(e) = g.compile(&lark) {
            println!("FAIL {}: compile: {e}\n{lark}", c.name);
            fails += 1;
            continue;
        }
        let compile_ms = t_compile.elapsed().as_secs_f64() * 1e3;
        let good = encode(&tok, &c.good);
        let bad = encode(&tok, &c.bad);
        let r = run(&g, &lark, &good, vocab).expect("good run");
        let ok = r.accepted == good.len() && r.eos_ok;
        // the control: rejected exactly at the first token whose text differs
        // from the good response's (shared prefix tokens are accepted)
        let common = good.iter().zip(&bad).take_while(|(a, b)| a == b).count();
        let rb = run(&g, &lark, &bad, vocab).expect("bad run");
        let rejected = rb.accepted < bad.len() && rb.accepted >= common;
        if std::env::var("GC_TRACE").is_ok() {
            for (k, (&t, us)) in good.iter().zip(&r.mask_us).enumerate() {
                println!("    {k:3} {us:8.0} us  before {:?}", tok.decode(&[t]));
            }
        }
        let mut m = r.mask_us.clone();
        let mut a = r.apply_us.clone();
        println!(
            "{} {}: {} tokens accepted, end-of-turn allowed: {}; control rejected at token {} of {} (diverges at {}); \
             compile {:.1} ms, mask median {:.0} us p90 {:.0} us, apply median {:.0} us",
            if ok && rejected { "ok  " } else { "FAIL" },
            c.name,
            r.accepted,
            r.eos_ok,
            rb.accepted,
            bad.len(),
            common,
            compile_ms,
            pct(&mut m, 0.5),
            pct(&mut m, 0.9),
            pct(&mut a, 0.5),
        );
        if !(ok && rejected) {
            fails += 1;
            println!("{lark}");
        }
        all_mask.extend(r.mask_us);
        all_apply.extend(r.apply_us);
    }
    let n = all_mask.len().max(1) as f64;
    println!(
        "all cases: {} masks, mean {:.0} us (p90 {:.0}, max {:.0}); apply mean {:.0} us",
        all_mask.len(),
        all_mask.iter().sum::<f64>() / n,
        pct(&mut all_mask, 0.9),
        pct(&mut all_mask, 1.0),
        all_apply.iter().sum::<f64>() / n,
    );

    // invalid and unsupported grammars are errors at compile time
    for (name, s) in [
        ("an unknown type", json!({"type": "objekt"})),
        ("a dangling $ref", json!({"$ref": "#/$defs/missing"})),
        ("an unsatisfiable schema", json!({"type": "integer", "minimum": 5, "maximum": 1})),
    ] {
        let lark = build_lark(fmt, &schema_spec(s), tools, true).unwrap().unwrap();
        match g.compile(&lark) {
            Err(e) => println!("ok   refused: {name} ({})", e.lines().next().unwrap_or("")),
            Ok(_) => {
                println!("FAIL accepted: {name}");
                fails += 1;
            }
        }
    }

    if fails > 0 {
        println!("grammarcheck: FAIL ({fails})");
        std::process::exit(1);
    }
    println!("grammarcheck: PASS");
}
