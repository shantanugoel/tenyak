//! `tenyak-tokenize`: a small CLI around the Qwen4 tokenizer.
//!
//! ```text
//! tenyak-tokenize encode  --model-dir DIR [--ordinary] TEXT
//! tenyak-tokenize decode  --model-dir DIR ID [ID ...]
//! tenyak-tokenize chat    --model-dir DIR --chat FILE.json
//! tenyak-tokenize render  --model-dir DIR --chat FILE.json
//! tenyak-tokenize parse   --model-dir DIR ID [ID ...]
//! tenyak-tokenize info    --model-dir DIR
//! ```
//!
//! `encode`, `chat` and `parse` print JSON on stdout; `decode` and `render`
//! print the raw text.

use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;

use serde_json::{json, Value};
use tenyak_tokenizer::{ChatOptions, Message, ReasoningEffort, Tokenizer};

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

OPTIONS:
  --model-dir DIR   Directory holding tiktoken.model (default: refdata/tokenizer-ref)
  --chat FILE       Chat JSON file, or - for stdin
  --input FILE      JSON array of strings (encode-batch)
  --ordinary        Encode without recognising control tokens
  --ids-only        Print ids as a plain space separated list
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
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let mut out = Args {
        model_dir: PathBuf::from("refdata/tokenizer-ref"),
        chat: None,
        input: None,
        ordinary: false,
        ids_only: false,
        positional: Vec::new(),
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

fn run(args: &[String]) -> Result<(), String> {
    let Some(command) = args.first() else {
        print!("{USAGE}");
        return Err("no command given".to_string());
    };
    let parsed = parse_args(&args[1..])?;
    let tokenizer = Tokenizer::load(&parsed.model_dir).map_err(|e| e.to_string())?;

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
            let (messages, opts) = load_chat(&parsed.chat)?;
            let ids = tokenizer
                .apply_chat_template(&messages, &opts)
                .map_err(|e| e.to_string())?;
            emit_ids(&ids, parsed.ids_only);
        }
        "render" => {
            let (messages, opts) = load_chat(&parsed.chat)?;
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

/// Read the chat JSON: `{"messages": [...], "tools": [...], ...}`.
fn load_chat(path: &Option<String>) -> Result<(Vec<Message>, ChatOptions), String> {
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

    let messages = match value.get("messages") {
        Some(Value::Array(items)) => items
            .iter()
            .map(|m| Message::from_value(m).map_err(|e| e.to_string()))
            .collect::<Result<Vec<_>, _>>()?,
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
