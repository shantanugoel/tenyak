//! `tenyak-tokenize`: a small CLI around the Qwen4 tokenizer.
//!
//! ```text
//! tenyak-tokenize encode  --model-dir DIR [--ordinary] TEXT
//! tenyak-tokenize decode  --model-dir DIR ID [ID ...]
//! tenyak-tokenize chat    --model-dir DIR --chat FILE.json
//! tenyak-tokenize render  --model-dir DIR --chat FILE.json
//! tenyak-tokenize parse   --model-dir DIR ID [ID ...]
//! tenyak-tokenize info    --model-dir DIR
//! tenyak-tokenize chat-bench --model-dir DIR --chat FILE.json [--repeat N] [--cached]
//! ```
//!
//! `encode`, `chat` and `parse` print JSON on stdout; `decode` and `render`
//! print the raw text. `chat-bench` times what a server does to a chat request
//! before the first token: parse, render, encode, and the cost per turn as the
//! conversation grows.  `--cached` also replays the turns through a tokenizer
//! with the server's segment cache and fails if any prompt differs.

use std::hint::black_box;
use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use serde_json::{json, Value};
use tenyak_tokenizer::{ChatFormat, ChatOptions, Message, Tokenizer};

const USAGE: &str = "\
tenyak-tokenize - Qwen4 tokenizer CLI

USAGE:
  tenyak-tokenize encode  --model-dir DIR [--ordinary] TEXT
  tenyak-tokenize encode-batch --model-dir DIR --input FILE.json
  tenyak-tokenize decode  --model-dir DIR ID [ID ...]
  tenyak-tokenize chat    --model-dir DIR --chat FILE.json
  tenyak-tokenize render  --model-dir DIR --chat FILE.json
  tenyak-tokenize parse   --model-dir DIR ID [ID ...]
  tenyak-tokenize info    --model-dir DIR
  tenyak-tokenize chat-bench --model-dir DIR --chat FILE.json [--repeat N] [--cached]

OPTIONS:
  --model-dir DIR   Directory holding tiktoken.model (default: refdata/tokenizer-ref)
  --chat FILE       Chat JSON file, or - for stdin
  --input FILE      JSON array of strings (encode-batch)
  --ordinary        Encode without recognising control tokens
  --ids-only        Print ids as a plain space separated list
  --repeat N        chat-bench: median of N runs after one warm-up (default 7)
  --cached          chat-bench: also replay the turns with the segment cache
";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

struct Args {
    model_dir: PathBuf,
    chat: Option<String>,
    input: Option<String>,
    ordinary: bool,
    ids_only: bool,
    positional: Vec<String>,
    repeat: usize,
    cached: bool,
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut out = Args {
        model_dir: PathBuf::from("refdata/tokenizer-ref"),
        chat: None,
        input: None,
        ordinary: false,
        ids_only: false,
        positional: Vec::new(),
        repeat: 7,
        cached: false,
    };
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" | "-m" => {
                i += 1;
                let v = args.get(i).ok_or("--model-dir needs a value")?;
                out.model_dir = PathBuf::from(v);
            }
            "--chat" => {
                i += 1;
                let v = args.get(i).ok_or("--chat needs a value")?;
                out.chat = Some(v.clone());
            }
            "--input" => {
                i += 1;
                let v = args.get(i).ok_or("--input needs a value")?;
                out.input = Some(v.clone());
            }
            "--repeat" => {
                i += 1;
                let v = args.get(i).ok_or("--repeat needs a value")?;
                out.repeat = v.parse().map_err(|e| format!("--repeat {v}: {e}"))?;
            }
            "--cached" => out.cached = true,
            "--ordinary" => out.ordinary = true,
            "--ids-only" => out.ids_only = true,
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            other if other.starts_with("--") => {
                return Err(format!("unknown option {other}"));
            }
            other => out.positional.push(other.to_string()),
        }
        i += 1;
    }
    Ok(out)
}

/// The chat format a model directory declares, when its `config.json` is
/// readable; a tokenizer-only directory (e.g. `refdata/tokenizer-ref`) has no
/// config and falls back to strict `Tokenizer::load`, then to this Qwen4 CLI's
/// default when the vocabulary is ambiguous between Qwen4 and Qwen3 markers.
fn format_for_dir(dir: &std::path::Path) -> Option<ChatFormat> {
    let raw = std::fs::read_to_string(dir.join("config.json")).ok()?;
    let v: Value = serde_json::from_str(&raw).ok()?;
    let text = v.get("text_config").unwrap_or(&v);
    let mt = v
        .get("model_type")
        .and_then(|x| x.as_str())
        .or_else(|| text.get("model_type").and_then(|x| x.as_str()));
    match mt {
        Some("qwen3" | "qwen3_text") => Some(ChatFormat::Qwen3),
        Some("qwen4_moe" | "qwen4_moe_text") => Some(ChatFormat::Qwen4),
        Some("inkling2_loop" | "inkling2_loop_text" | "inkling2" | "inkling2_text") => {
            Some(ChatFormat::Inkling2)
        }
        _ => {
            for a in v.get("architectures").and_then(|x| x.as_array())?.iter().filter_map(|x| x.as_str()) {
                if a.starts_with("Qwen3") {
                    return Some(ChatFormat::Qwen3);
                }
                if a.starts_with("Qwen4") {
                    return Some(ChatFormat::Qwen4);
                }
                if a.starts_with("Inkling2") {
                    return Some(ChatFormat::Inkling2);
                }
            }
            None
        }
    }
}

fn load_for_dir(dir: &std::path::Path) -> Result<Tokenizer, String> {
    if let Some(fmt) = format_for_dir(dir) {
        return Tokenizer::load_as(dir, fmt).map_err(|e| e.to_string());
    }
    match Tokenizer::load(dir) {
        Ok(tok) => Ok(tok),
        Err(e) if e.to_string().contains("ambiguous chat format") => {
            Tokenizer::load_as(dir, ChatFormat::Qwen4).map_err(|e| e.to_string())
        }
        Err(e) => Err(e.to_string()),
    }
}

fn run(args: &[String]) -> Result<(), String> {
    let Some(command) = args.first() else {
        print!("{USAGE}");
        return Err("no command given".to_string());
    };
    let parsed = parse_args(&args[1..])?;
    let tokenizer = load_for_dir(&parsed.model_dir)?;

    match command.as_str() {
        "encode" => {
            let text = parsed
                .positional
                .first()
                .ok_or("encode needs a text argument")?
                .as_str();
            let ids = if parsed.ordinary {
                tokenizer.encode_ordinary(text)
            } else {
                tokenizer.encode(text)
            };
            emit_ids(&ids, parsed.ids_only);
        }
        "encode-batch" => {
            let Some(path) = parsed.input.as_deref() else {
                return Err("--input FILE is required".to_string());
            };
            let raw = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
            let items: Vec<String> = serde_json::from_str(&raw).map_err(|e| format!("{path}: {e}"))?;
            let out: Vec<Value> = items
                .iter()
                .map(|text| {
                    json!({
                        "ids": tokenizer.encode(text),
                        "ordinary": tokenizer.encode_ordinary(text),
                    })
                })
                .collect();
            println!("{}", serde_json::to_string(&out).map_err(|e| e.to_string())?);
        }
        "decode" => {
            let ids = parse_ids(&parsed.positional)?;
            print!("{}", tokenizer.decode(&ids));
        }
        "chat" => {
            let (_, messages, opts) = load_chat(&parsed.chat)?;
            let ids = tokenizer
                .apply_chat_template(&messages, &opts)
                .map_err(|e| e.to_string())?;
            emit_ids(&ids, parsed.ids_only);
        }
        "chat-bench" => {
            knobs::scan();
            chat_bench(&tokenizer, &parsed)?
        }
        "render" => {
            let (_, messages, opts) = load_chat(&parsed.chat)?;
            let text = tokenizer
                .render_chat_string(&messages, &opts)
                .map_err(|e| e.to_string())?;
            print!("{text}");
        }
        "parse" => {
            let ids = parse_ids(&parsed.positional)?;
            let parsed_response = tokenizer
                .parse_assistant_response_ids(&ids)
                .map_err(|e| e.to_string())?;
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "reasoning_content": parsed_response.reasoning_content,
                    "content": parsed_response.content,
                    "tool_calls": parsed_response.tool_calls,
                }))
                .map_err(|e| e.to_string())?
            );
        }
        "info" => {
            let specials: Vec<Value> = tokenizer
                .special_tokens()
                .into_iter()
                .map(|(content, id)| json!({"id": id, "content": content}))
                .collect();
            println!(
                "{}",
                serde_json::to_string_pretty(&json!({
                    "chat_format": format!("{:?}", tokenizer.chat_format()),
                    "vocab_size": tokenizer.vocab_size(),
                    "num_base_tokens": tokenizer.num_base_tokens(),
                    "eos_id": tokenizer.eos_id(),
                    "bos_id": tokenizer.bos_id(),
                    "pad_id": tokenizer.pad_id(),
                    "specials": specials,
                }))
                .map_err(|e| e.to_string())?
            );
        }
        other => {
            print!("{USAGE}");
            return Err(format!("unknown command {other:?}"));
        }
    }
    Ok(())
}

fn emit_ids(ids: &[u32], ids_only: bool) {
    if ids_only {
        let parts: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
        println!("{}", parts.join(" "));
    } else {
        println!("{}", serde_json::to_string(&json!({"ids": ids})).unwrap());
    }
}

fn parse_ids(values: &[String]) -> Result<Vec<u32>, String> {
    values
        .iter()
        .map(|v| {
            v.parse::<u32>()
                .map_err(|e| format!("bad token id {v:?}: {e}"))
        })
        .collect()
}

/// Median wall time of `n` calls of `f` in ms, after one untimed call.
fn median_ms<T>(n: usize, mut f: impl FnMut() -> T) -> f64 {
    black_box(f());
    let mut ms: Vec<f64> = (0..n.max(1))
        .map(|_| {
            let t = Instant::now();
            black_box(f());
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    ms[ms.len() / 2]
}

/// The message counts of the requests a multi-turn client sends: every prefix
/// of the conversation that ends at a user message.
fn turn_prefixes(messages: &[Message]) -> Vec<usize> {
    (1..=messages.len())
        .filter(|&n| messages[n - 1].role == "user")
        .collect()
}

fn chat_bench(tokenizer: &Tokenizer, args: &Args) -> Result<(), String> {
    let path = args.chat.as_deref().ok_or("--chat FILE is required")?;
    let (raw, messages, opts) = load_chat(&args.chat)?;
    let n = args.repeat;
    let segments = tokenizer
        .render_segments(&messages, &opts)
        .map_err(|e| e.to_string())?;
    let (ids, _) = tokenizer
        .apply_chat_template_with_boundaries(&messages, &opts)
        .map_err(|e| e.to_string())?;

    let parse = median_ms(n, || {
        let value: Value = serde_json::from_str(&raw).expect("parsed once already");
        tenyak_tokenizer::chat_request_from_json(&value).expect("parsed once already")
    });
    let render = median_ms(n, || tokenizer.render_segments(&messages, &opts));
    let encode = median_ms(n, || tokenizer.segments_to_tokens(&segments));
    let total = median_ms(n, || {
        tokenizer.apply_chat_template_with_boundaries(&messages, &opts)
    });
    println!(
        "{path}: {} tokens, {} segments, {} bytes of JSON",
        ids.len(),
        segments.len(),
        raw.len()
    );
    println!("parse {parse:.3} ms  render {render:.3} ms  encode {encode:.3} ms  total {total:.3} ms");

    // The server's cache at its default size, carried from turn to turn.
    let cached = if args.cached {
        let tok = load_for_dir(&args.model_dir)?;
        Some(tok.with_segment_cache(64 << 20))
    } else {
        None
    };
    let mut mismatches = 0;
    for (k, &len) in turn_prefixes(&messages).iter().enumerate() {
        let prefix = &messages[..len];
        let want = tokenizer
            .apply_chat_template_with_boundaries(prefix, &opts)
            .map_err(|e| e.to_string())?;
        let uncached = median_ms(n, || {
            tokenizer.apply_chat_template_with_boundaries(prefix, &opts)
        });
        let mut row = format!(
            "turn {:>3}  {:>7} tokens  uncached {uncached:8.3} ms",
            k + 1,
            want.0.len()
        );
        if let Some(tok) = &cached {
            // One timed call: a repeat would hit what the first one stored.
            let (hits, misses) = tok.segment_cache_stats().expect("cache on");
            let t = Instant::now();
            let got = tok
                .apply_chat_template_with_boundaries(prefix, &opts)
                .map_err(|e| e.to_string())?;
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let after = tok.segment_cache_stats().expect("cache on");
            row += &format!(
                "  cached {ms:8.3} ms  hits {} misses {}",
                after.0 - hits,
                after.1 - misses
            );
            if got != want {
                row += "  MISMATCH";
                mismatches += 1;
            }
        }
        println!("{row}");
    }
    if mismatches > 0 {
        return Err(format!("{mismatches} turns differ with the segment cache"));
    }
    Ok(())
}

/// Read the chat JSON: `{"messages": [...], "tools": [...], ...}`.
fn load_chat(path: &Option<String>) -> Result<(String, Vec<Message>, ChatOptions), String> {
    let Some(path) = path else {
        return Err("--chat FILE is required".to_string());
    };
    let mut raw = String::new();
    if path == "-" {
        std::io::stdin()
            .read_to_string(&mut raw)
            .map_err(|e| e.to_string())?;
    } else {
        raw = std::fs::read_to_string(path).map_err(|e| format!("{path}: {e}"))?;
    }
    let value: Value = serde_json::from_str(&raw).map_err(|e| format!("{path}: {e}"))?;
    let (messages, opts) =
        tenyak_tokenizer::chat_request_from_json(&value).map_err(|e| format!("{path}: {e}"))?;
    Ok((raw, messages, opts))
}
