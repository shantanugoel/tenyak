//! Build-time check that `kernels/tenyak_api.h` and the hand-kept Rust
//! `extern "C"` declarations in `crates/tenyak-cuda/src/*.rs` agree.
//!
//! The `.cu` side is held to the header by nvcc itself (every `.cu` includes
//! the header, so a definition whose parameter types, constness, arity or
//! return type differ is a C-linkage conflict, and a definition with no
//! prototype fails `-Werror=missing-declarations`). This module is the other
//! half: every Rust declaration must match the header prototype of the same
//! name, every header prototype must have a Rust declaration unless it is
//! marked `TY_CUDA_ONLY`, and a `TY_CUDA_ONLY` one must not have one.
//!
//! std only, so build.rs needs no new crates; a few hundred lines because the
//! type vocabulary of the FFI surface is small and closed. Types are compared
//! as canonical Rust spellings (`*const *mut c_void`); parameter names are not
//! compared. Anything the parsers do not understand is an error naming the
//! file and line, never silently skipped.
#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

/// One function signature in canonical Rust spelling.
#[derive(Clone, PartialEq, Eq)]
struct Sig {
    ret: String,
    params: Vec<String>,
}

impl fmt::Display for Sig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "fn({})", self.params.join(", "))?;
        if self.ret != "()" {
            write!(f, " -> {}", self.ret)?;
        }
        Ok(())
    }
}

struct Decl {
    sig: Sig,
    loc: String, // "file:line"
    cuda_only: bool,
}

// ---- tokens ----------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Ident(String),
    Str(String),
    Punct(char),
}

struct Token {
    tok: Tok,
    line: usize,
}

/// Tokenise C or Rust. Comments (nested block comments included) and
/// character literals / lifetimes are dropped; string literals (raw ones
/// too) are kept as `Str`; numbers are `Ident`s; every other character is a
/// `Punct`. `skip_preproc` drops C preprocessor lines (with `\` continuations).
fn tokenize(src: &str, rust: bool, skip_preproc: bool) -> Result<Vec<Token>, String> {
    let b: Vec<char> = src.chars().collect();
    let mut out = Vec::new();
    let (mut i, mut line) = (0usize, 1usize);
    let mut at_line_start = true;
    while i < b.len() {
        let c = b[i];
        if c == '\n' {
            line += 1;
            i += 1;
            at_line_start = true;
            continue;
        }
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if skip_preproc && c == '#' && at_line_start {
            while i < b.len() && b[i] != '\n' {
                if b[i] == '\\' && i + 1 < b.len() && b[i + 1] == '\n' {
                    line += 1;
                    i += 1;
                }
                i += 1;
            }
            continue;
        }
        at_line_start = false;
        if c == '/' && b.get(i + 1) == Some(&'/') {
            while i < b.len() && b[i] != '\n' {
                i += 1;
            }
            continue;
        }
        if c == '/' && b.get(i + 1) == Some(&'*') {
            let mut depth = 1;
            i += 2;
            while i < b.len() && depth > 0 {
                if b[i] == '\n' {
                    line += 1;
                }
                if b[i] == '/' && b.get(i + 1) == Some(&'*') && rust {
                    depth += 1;
                    i += 2;
                } else if b[i] == '*' && b.get(i + 1) == Some(&'/') {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if depth > 0 {
                return Err(format!("line {line}: unterminated block comment"));
            }
            continue;
        }
        // raw string: r"..", r#".."#, br#".."#, cr#".."#
        if rust && (c == 'r' || ((c == 'b' || c == 'c') && b.get(i + 1) == Some(&'r'))) {
            let mut j = i + if c == 'r' { 1 } else { 2 };
            let mut hashes = 0;
            while b.get(j) == Some(&'#') {
                hashes += 1;
                j += 1;
            }
            if b.get(j) == Some(&'"') {
                let start_line = line;
                j += 1;
                let mut s = String::new();
                loop {
                    if j >= b.len() {
                        return Err(format!("line {start_line}: unterminated raw string"));
                    }
                    if b[j] == '"' && (0..hashes).all(|h| b.get(j + 1 + h) == Some(&'#')) {
                        j += 1 + hashes;
                        break;
                    }
                    if b[j] == '\n' {
                        line += 1;
                    }
                    s.push(b[j]);
                    j += 1;
                }
                out.push(Token { tok: Tok::Str(s), line: start_line });
                i = j;
                continue;
            }
        }
        if c == '"' {
            let start_line = line;
            let mut s = String::new();
            i += 1;
            loop {
                if i >= b.len() {
                    return Err(format!("line {start_line}: unterminated string"));
                }
                match b[i] {
                    '\\' => {
                        s.push(b[i]);
                        if let Some(&n) = b.get(i + 1) {
                            if n == '\n' {
                                line += 1;
                            }
                            s.push(n);
                        }
                        i += 2;
                    }
                    '"' => {
                        i += 1;
                        break;
                    }
                    ch => {
                        if ch == '\n' {
                            line += 1;
                        }
                        s.push(ch);
                        i += 1;
                    }
                }
            }
            out.push(Token { tok: Tok::Str(s), line: start_line });
            continue;
        }
        if c == '\'' {
            // char literal ('x', '\n', '{') or a lifetime ('a): skip it
            if b.get(i + 1) == Some(&'\\') {
                // the char after the backslash may itself be `'` ('\'')
                let mut j = i + 3;
                while j < b.len() && b[j] != '\'' {
                    j += 1;
                }
                i = j + 1;
            } else if b.get(i + 2) == Some(&'\'') {
                i += 3;
            } else {
                i += 1; // lifetime tick; the ident that follows is harmless
            }
            continue;
        }
        if c.is_alphanumeric() || c == '_' {
            let s = i;
            while i < b.len() && (b[i].is_alphanumeric() || b[i] == '_') {
                i += 1;
            }
            out.push(Token { tok: Tok::Ident(b[s..i].iter().collect()), line });
            continue;
        }
        out.push(Token { tok: Tok::Punct(c), line });
        i += 1;
    }
    Ok(out)
}

fn is_punct(t: Option<&Token>, c: char) -> bool {
    matches!(t, Some(Token { tok: Tok::Punct(p), .. }) if *p == c)
}

fn ident(t: Option<&Token>) -> Option<&str> {
    match t {
        Some(Token { tok: Tok::Ident(s), .. }) => Some(s),
        _ => None,
    }
}

// ---- header ---------------------------------------------------------------

/// Canonical Rust spelling of a C base type.
fn c_base(words: &[&str]) -> Option<&'static str> {
    Some(match words.join(" ").as_str() {
        "void" => "c_void",
        "char" => "c_char",
        "int" => "i32",
        "float" => "f32",
        "size_t" => "usize",
        "long long" | "int64_t" => "i64",
        "unsigned long long" | "uint64_t" => "u64",
        "TyLt" => "LtHandle",
        _ => return None,
    })
}

/// A C type (`[const] base {* [const]}`, no name) as a canonical Rust type.
/// Constness is per pointer level: `const void **` is `*mut *const c_void`,
/// `void *const *` is `*const *mut c_void`; a `const` after the last `*` is a
/// top-level qualifier of the parameter itself and does not change the ABI.
fn c_type(toks: &[&str]) -> Result<String, String> {
    let mut leading_const = false;
    let mut words: Vec<&str> = Vec::new();
    let mut stars: Vec<bool> = Vec::new(); // per star: followed by const?
    for t in toks {
        match *t {
            "const" if stars.is_empty() => leading_const = true, // `const void *`, `void const *`
            "const" => *stars.last_mut().unwrap() = true,
            "*" => stars.push(false),
            w if stars.is_empty() => words.push(w),
            w => return Err(format!("unexpected `{w}` after `*`")),
        }
    }
    let base = c_base(&words).ok_or_else(|| format!("unknown C type `{}`", words.join(" ")))?;
    let mut t = base.to_string();
    let mut cur_const = leading_const;
    for after in &stars {
        t = format!("*{} {}", if cur_const { "const" } else { "mut" }, t);
        cur_const = *after;
    }
    Ok(t)
}

fn parse_header(text: &str, name: &str) -> (BTreeMap<String, Decl>, Vec<String>) {
    let mut decls = BTreeMap::new();
    let mut errs = Vec::new();
    let toks = match tokenize(text, false, true) {
        Ok(t) => t,
        Err(e) => return (decls, vec![format!("{name}: {e}")]),
    };
    let mut i = 0;
    while i < toks.len() {
        // `extern "C" {` wrapper: step into it
        if ident(toks.get(i)) == Some("extern")
            && matches!(toks.get(i + 1), Some(Token { tok: Tok::Str(s), .. }) if s == "C")
            && is_punct(toks.get(i + 2), '{')
        {
            i += 3;
            continue;
        }
        if is_punct(toks.get(i), '}') {
            i += 1;
            continue;
        }
        // one statement up to `;` at brace depth 0 (a `{ }` body is skipped whole)
        let start = i;
        let mut depth = 0;
        while i < toks.len() {
            if is_punct(toks.get(i), '{') {
                depth += 1;
            } else if is_punct(toks.get(i), '}') {
                depth -= 1;
            } else if depth == 0 && is_punct(toks.get(i), ';') {
                break;
            }
            i += 1;
        }
        let stmt = &toks[start..i.min(toks.len())];
        i += 1;
        if stmt.is_empty() {
            continue;
        }
        let first = ident(stmt.first());
        // a struct/enum definition has `{` (or no `(`); a prototype returning
        // `struct T *` has a parameter list and is checked like any other
        let is_type_def = matches!(first, Some("struct") | Some("enum"))
            && (stmt.iter().any(|t| is_punct(Some(t), '{'))
                || !stmt.iter().any(|t| is_punct(Some(t), '(')));
        if is_type_def || matches!(first, Some("typedef") | Some("static_assert")) {
            continue;
        }
        match parse_proto(stmt, name) {
            Ok((n, d)) => {
                if decls.insert(n.clone(), d).is_some() {
                    errs.push(format!("{name}:{}: `{n}` is declared twice", stmt[0].line));
                }
            }
            Err(e) => errs.push(e),
        }
    }
    (decls, errs)
}

fn parse_proto(stmt: &[Token], file: &str) -> Result<(String, Decl), String> {
    let line = stmt[0].line;
    let at = |m: &str| format!("{file}:{line}: {m}");
    let mut s = stmt;
    let mut cuda_only = false;
    if ident(s.first()) == Some("TY_CUDA_ONLY") {
        cuda_only = true;
        s = &s[1..];
    }
    let lp = s
        .iter()
        .position(|t| t.tok == Tok::Punct('('))
        .ok_or_else(|| at("not a prototype (no `(`)"))?;
    if lp == 0 || !is_punct(s.last(), ')') {
        return Err(at("not a prototype of the form `ret name(params)`"));
    }
    let name = ident(s.get(lp - 1)).ok_or_else(|| at("no function name before `(`"))?;
    let ret_toks: Vec<&str> = s[..lp - 1].iter().map(tok_str).collect();
    if ret_toks.is_empty() {
        return Err(at(&format!("`{name}` has no return type")));
    }
    let ret = if ret_toks == ["void"] {
        "()".to_string()
    } else {
        c_type(&ret_toks).map_err(|e| at(&format!("`{name}` return type: {e}")))?
    };
    let inner = &s[lp + 1..s.len() - 1];
    let mut params = Vec::new();
    if !(inner.len() == 1 && ident(inner.first()) == Some("void")) && !inner.is_empty() {
        for (n, p) in inner.split(|t| t.tok == Tok::Punct(',')).enumerate() {
            let words: Vec<&str> = p.iter().map(tok_str).collect();
            if words.iter().any(|w| *w == "(" || *w == "[") {
                return Err(at(&format!("`{name}` param {}: function pointers/arrays are not supported", n + 1)));
            }
            // the last token is the parameter name; the rest is the type
            let pname = words.last().copied().unwrap_or("");
            if words.len() < 2 || c_base(&[pname]).is_some() || ["const", "long", "unsigned", "*"].contains(&pname) {
                return Err(at(&format!("`{name}` param {}: needs a type and a name, got `{}`", n + 1, words.join(" "))));
            }
            params.push(
                c_type(&words[..words.len() - 1])
                    .map_err(|e| at(&format!("`{name}` param {}: {e}", n + 1)))?,
            );
        }
    }
    Ok((
        name.to_string(),
        Decl { sig: Sig { ret, params }, loc: format!("{file}:{line}"), cuda_only },
    ))
}

fn tok_str(t: &Token) -> &str {
    match &t.tok {
        Tok::Ident(s) => s,
        Tok::Punct('*') => "*",
        Tok::Punct('(') => "(",
        Tok::Punct('[') => "[",
        Tok::Punct(_) => "?",
        Tok::Str(_) => "\"",
    }
}

// ---- Rust -----------------------------------------------------------------

/// Canonical spelling of a Rust type's tokens; returns the type and the index
/// one past it.
fn rust_type(toks: &[Token], mut i: usize) -> Result<(String, usize), String> {
    if is_punct(toks.get(i), '*') {
        let q = ident(toks.get(i + 1)).filter(|q| *q == "const" || *q == "mut");
        let q = q.ok_or("expected `const` or `mut` after `*`")?;
        let (inner, j) = rust_type(toks, i + 2)?;
        return Ok((format!("*{q} {inner}"), j));
    }
    if is_punct(toks.get(i), '(') && is_punct(toks.get(i + 1), ')') {
        return Ok(("()".to_string(), i + 2));
    }
    // a path: a::b::c (only the last segment names the type)
    let last = loop {
        let id = ident(toks.get(i)).ok_or("expected a type")?;
        i += 1;
        if is_punct(toks.get(i), ':') && is_punct(toks.get(i + 1), ':') {
            i += 2;
        } else {
            break id;
        }
    };
    let base = match last {
        "c_int" | "i32" => "i32",
        "f32" => "f32",
        "usize" => "usize",
        "i64" | "c_longlong" => "i64",
        "u64" | "c_ulonglong" => "u64",
        "c_char" => "c_char",
        "c_void" => "c_void",
        "LtHandle" => "LtHandle",
        other => return Err(format!("unsupported Rust type `{other}`")),
    };
    Ok((base.to_string(), i))
}

fn parse_rust(text: &str, file: &str) -> (Vec<(String, Decl)>, Vec<String>) {
    let mut decls = Vec::new();
    let mut errs = Vec::new();
    let toks = match tokenize(text, true, false) {
        Ok(t) => t,
        Err(e) => return (decls, vec![format!("{file}: {e}")]),
    };
    let mut i = 0;
    while i < toks.len() {
        // `extern "C" {`, `extern "C-unwind" {` and a bare `extern {` (ABI "C")
        let is_block = ident(toks.get(i)) == Some("extern");
        let block_open = if !is_block {
            None
        } else if is_punct(toks.get(i + 1), '{') {
            Some(i + 2)
        } else if matches!(toks.get(i + 1), Some(Token { tok: Tok::Str(s), .. }) if s == "C" || s == "C-unwind")
            && is_punct(toks.get(i + 2), '{')
        {
            Some(i + 3)
        } else {
            None
        };
        let Some(open) = block_open else {
            i += 1;
            continue;
        };
        i = open;
        // items until the matching `}`
        while i < toks.len() && !is_punct(toks.get(i), '}') {
            let line = toks[i].line;
            let at = |m: &str| format!("{file}:{line}: {m}");
            // attributes: only #[allow(..)] / #[doc..] are ignorable
            while is_punct(toks.get(i), '#') {
                let kind = ident(toks.get(i + 2)).unwrap_or("").to_string();
                if kind != "allow" && kind != "doc" {
                    errs.push(at(&format!("attribute #[{kind}..] on an extern item is not supported by the FFI check")));
                }
                let mut depth = 0;
                while i < toks.len() {
                    if is_punct(toks.get(i), '[') {
                        depth += 1;
                    } else if is_punct(toks.get(i), ']') {
                        depth -= 1;
                        if depth == 0 {
                            i += 1;
                            break;
                        }
                    }
                    i += 1;
                }
            }
            if ident(toks.get(i)) == Some("pub") {
                i += 1;
                if is_punct(toks.get(i), '(') {
                    while i < toks.len() && !is_punct(toks.get(i), ')') {
                        i += 1;
                    }
                    i += 1;
                }
            }
            if ident(toks.get(i)) != Some("fn") {
                errs.push(at("only `fn` items are supported in an extern \"C\" block"));
                while i < toks.len() && !is_punct(toks.get(i), ';') && !is_punct(toks.get(i), '}') {
                    i += 1;
                }
                if is_punct(toks.get(i), ';') {
                    i += 1;
                }
                continue;
            }
            i += 1;
            let name = match ident(toks.get(i)) {
                Some(n) => n.to_string(),
                None => {
                    errs.push(at("expected a function name"));
                    break;
                }
            };
            i += 1;
            let at = |m: &str| format!("{file}:{line}: `{name}`: {m}");
            if !is_punct(toks.get(i), '(') {
                errs.push(at("expected `(`"));
                break;
            }
            i += 1;
            let mut params = Vec::new();
            let mut bad = false;
            while !is_punct(toks.get(i), ')') {
                if toks.get(i).is_none() {
                    break;
                }
                // `name : type`
                if ident(toks.get(i)).is_none() || !is_punct(toks.get(i + 1), ':') {
                    errs.push(at("parameter must be `name: type`"));
                    bad = true;
                    break;
                }
                match rust_type(&toks, i + 2) {
                    Ok((t, j)) => {
                        params.push(t);
                        i = j;
                    }
                    Err(e) => {
                        errs.push(at(&format!("param {}: {e}", params.len() + 1)));
                        bad = true;
                        break;
                    }
                }
                if is_punct(toks.get(i), ',') {
                    i += 1;
                }
            }
            if bad {
                while i < toks.len() && !is_punct(toks.get(i), ';') {
                    i += 1;
                }
                i += 1;
                continue;
            }
            i += 1; // ')'
            let mut ret = "()".to_string();
            if is_punct(toks.get(i), '-') && is_punct(toks.get(i + 1), '>') {
                match rust_type(&toks, i + 2) {
                    Ok((t, j)) => {
                        ret = t;
                        i = j;
                    }
                    Err(e) => {
                        // skip the rest of the item: no bogus `-> ()` decl, no cascade
                        errs.push(at(&format!("return type: {e}")));
                        while i < toks.len() && !is_punct(toks.get(i), ';') {
                            i += 1;
                        }
                        i += 1;
                        continue;
                    }
                }
            }
            if is_punct(toks.get(i), ';') {
                i += 1;
            } else {
                errs.push(at("expected `;`"));
            }
            decls.push((
                name,
                Decl { sig: Sig { ret, params }, loc: format!("{file}:{line}"), cuda_only: false },
            ));
        }
        i += 1;
    }
    (decls, errs)
}

// ---- the check ------------------------------------------------------------

/// Compare the header text with the Rust sources (`(display name, text)`).
/// Returns every problem found, one per line.
pub fn check(header: &str, header_name: &str, rust: &[(String, String)]) -> Result<(), String> {
    let (hdr, mut errs) = parse_header(header, header_name);
    let mut rs: BTreeMap<String, Decl> = BTreeMap::new();
    for (file, text) in rust {
        let (decls, e) = parse_rust(text, file);
        errs.extend(e);
        for (name, d) in decls {
            if let Some(prev) = rs.get(&name) {
                if prev.sig != d.sig {
                    errs.push(format!(
                        "{name}: declared differently in {} ({}) and {} ({})",
                        prev.loc, prev.sig, d.loc, d.sig
                    ));
                }
                continue;
            }
            rs.insert(name, d);
        }
    }
    for (name, r) in &rs {
        match hdr.get(name) {
            None => errs.push(format!(
                "{}: Rust declares `{name}`, which is missing from {header_name}",
                r.loc
            )),
            Some(h) if h.cuda_only => errs.push(format!(
                "{}: Rust declares `{name}`, but {} marks it TY_CUDA_ONLY",
                r.loc, h.loc
            )),
            Some(h) if h.sig != r.sig => {
                let detail = if h.sig.params.len() != r.sig.params.len() {
                    format!("{} parameters in Rust, {} in the header", r.sig.params.len(), h.sig.params.len())
                } else if let Some(k) = (0..h.sig.params.len()).find(|&k| h.sig.params[k] != r.sig.params[k]) {
                    format!("parameter {}: Rust `{}` vs header `{}`", k + 1, r.sig.params[k], h.sig.params[k])
                } else {
                    format!("return type: Rust `{}` vs header `{}`", r.sig.ret, h.sig.ret)
                };
                errs.push(format!(
                    "{name}: signature mismatch ({detail})\n    Rust   {}  {}\n    header {}  {}",
                    r.loc, r.sig, h.loc, h.sig
                ));
            }
            _ => {}
        }
    }
    for (name, h) in &hdr {
        if !h.cuda_only && !rs.contains_key(name) {
            errs.push(format!(
                "{}: `{name}` has no Rust declaration (declare it, or mark the prototype TY_CUDA_ONLY)",
                h.loc
            ));
        }
    }
    if errs.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "FFI check failed: {header_name} and the Rust extern \"C\" blocks disagree:\n  {}",
            errs.join("\n  ")
        ))
    }
}

/// The real tree: `kernels/tenyak_api.h` against `crates/tenyak-cuda/src/*.rs`
/// (top level only; the bins declare no FFI, and a new subdirectory of src is
/// an error so a declaration cannot hide in it unchecked).
pub fn check_tree(header: &Path, src_dir: &Path) -> Result<(), String> {
    let htext = std::fs::read_to_string(header)
        .map_err(|e| format!("FFI check: cannot read {}: {e}", header.display()))?;
    let mut files = Vec::new();
    let mut entries: Vec<_> = std::fs::read_dir(src_dir)
        .map_err(|e| format!("FFI check: cannot read {}: {e}", src_dir.display()))?
        .filter_map(|e| e.ok())
        .collect();
    entries.sort_by_key(|e| e.path());
    for e in entries {
        let p = e.path();
        if p.is_dir() {
            if p.file_name().and_then(|n| n.to_str()) != Some("bin") {
                return Err(format!(
                    "FFI check: {} is a new source directory; teach build/ffi_check.rs about it",
                    p.display()
                ));
            }
        } else if p.extension().and_then(|x| x.to_str()) == Some("rs") {
            let text = std::fs::read_to_string(&p)
                .map_err(|e| format!("FFI check: cannot read {}: {e}", p.display()))?;
            files.push((format!("src/{}", p.file_name().unwrap().to_string_lossy()), text));
        }
    }
    check(&htext, "kernels/tenyak_api.h", &files)
}
