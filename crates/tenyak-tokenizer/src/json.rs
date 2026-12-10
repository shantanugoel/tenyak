//! A JSON writer that matches CPython's `json.dumps(obj, ensure_ascii=False)`.
//!
//! The reference chat protocol renders tool schemas and tool arguments with
//! `json.dumps`, so the byte-level output of the protocol depends on CPython's
//! exact formatting: `", "` / `": "` separators, no ASCII escaping, and
//! CPython's `repr(float)` for floats.

use serde_json::Value;

/// Serialize like `json.dumps(value, ensure_ascii=False)`.
pub fn py_dumps(value: &Value) -> String {
    let mut out = String::new();
    write_value(&mut out, value, false, false);
    out
}

/// Serialize like `json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=sort_keys)`.
pub fn py_dumps_compact(value: &Value, sort_keys: bool) -> String {
    let mut out = String::new();
    write_value(&mut out, value, true, sort_keys);
    out
}

fn write_value(out: &mut String, value: &Value, compact: bool, sort_keys: bool) {
    let item_sep = if compact { "," } else { ", " };
    let kv_sep = if compact { ":" } else { ": " };
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                out.push_str(&py_float_repr(f));
            } else {
                out.push_str(&n.to_string());
            }
        }
        Value::String(s) => write_string(out, s),
        Value::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push_str(item_sep);
                }
                write_value(out, item, compact, sort_keys);
            }
            out.push(']');
        }
        Value::Object(map) => {
            out.push('{');
            if sort_keys {
                let mut entries: Vec<(&String, &Value)> = map.iter().collect();
                entries.sort_by_key(|(a, _)| *a);
                for (i, (key, item)) in entries.into_iter().enumerate() {
                    if i > 0 {
                        out.push_str(item_sep);
                    }
                    write_string(out, key);
                    out.push_str(kv_sep);
                    write_value(out, item, compact, sort_keys);
                }
            } else {
                for (i, (key, item)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push_str(item_sep);
                    }
                    write_string(out, key);
                    out.push_str(kv_sep);
                    write_value(out, item, compact, sort_keys);
                }
            }
            out.push('}');
        }
    }
}

/// CPython's `json.encoder.py_encode_basestring` (the `ensure_ascii=False`
/// flavour): escape `"` and `\`, the short escapes, and other control
/// characters as `\u00xx`. Everything else is emitted verbatim.
fn write_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// CPython's `repr(float)`.
///
/// Rust's `{:e}` already yields the shortest round-tripping digit string;
/// this only has to reproduce CPython's formatting rules: exponential form
/// when the decimal point sits at position <= -4 or > 16, otherwise plain
/// positional notation with a trailing `.0` for integral values.
pub fn py_float_repr(v: f64) -> String {
    if v.is_nan() {
        return "NaN".to_string();
    }
    if v.is_infinite() {
        return if v > 0.0 { "Infinity" } else { "-Infinity" }.to_string();
    }
    let sci = format!("{:e}", v);
    let (mantissa, exponent) = sci
        .split_once('e')
        .expect("Rust's LowerExp always emits an exponent");
    let exponent: i32 = exponent.parse().expect("exponent is an integer");
    let negative = mantissa.starts_with('-');
    let mantissa = mantissa.trim_start_matches('-');
    let digits: String = mantissa.chars().filter(|c| *c != '.').collect();
    // `decpt` is the number of digits before the decimal point.
    let decpt = exponent + 1;

    let mut out = String::new();
    if negative {
        out.push('-');
    }
    if decpt <= -4 || decpt > 16 {
        out.push_str(&digits[0..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        out.push('e');
        let exp = decpt - 1;
        if exp < 0 {
            out.push('-');
        } else {
            out.push('+');
        }
        out.push_str(&format!("{:02}", exp.abs()));
    } else if decpt <= 0 {
        out.push_str("0.");
        for _ in 0..(-decpt) {
            out.push('0');
        }
        out.push_str(&digits);
    } else if (decpt as usize) >= digits.len() {
        out.push_str(&digits);
        for _ in 0..(decpt as usize - digits.len()) {
            out.push('0');
        }
        out.push_str(".0");
    } else {
        out.push_str(&digits[..decpt as usize]);
        out.push('.');
        out.push_str(&digits[decpt as usize..]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn separators_match_cpython() {
        let v = json!({"b": [1, 2], "a": {"z": 1, "m": 2}});
        assert_eq!(py_dumps(&v), r#"{"b": [1, 2], "a": {"z": 1, "m": 2}}"#);
        assert_eq!(
            py_dumps_compact(&v, false),
            r#"{"b":[1,2],"a":{"z":1,"m":2}}"#
        );
        assert_eq!(
            py_dumps_compact(&v, true),
            r#"{"a":{"m":2,"z":1},"b":[1,2]}"#
        );
    }

    #[test]
    fn strings_are_not_ascii_escaped() {
        let v = json!({"k": "héllo → 世界"});
        assert_eq!(py_dumps(&v), "{\"k\": \"héllo → 世界\"}");
    }

    #[test]
    fn control_characters_are_escaped() {
        let v = json!("a\nb\u{1}c");
        assert_eq!(py_dumps(&v), "\"a\\nb\\u0001c\"");
    }

    #[test]
    fn floats_match_cpython_repr() {
        assert_eq!(py_float_repr(1.0), "1.0");
        assert_eq!(py_float_repr(1.5), "1.5");
        assert_eq!(py_float_repr(1e16), "1e+16");
        assert_eq!(py_float_repr(1e15), "1000000000000000.0");
        assert_eq!(py_float_repr(1e-5), "1e-05");
        assert_eq!(py_float_repr(1e-4), "0.0001");
        assert_eq!(py_float_repr(-0.25), "-0.25");
        assert_eq!(py_float_repr(0.1), "0.1");
    }
}
