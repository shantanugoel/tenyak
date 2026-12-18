//! The two namespaces (#108): `TENYAK_DEBUG` and `TENYAK_CHECK`.
//!
//! * [`parse`] applies the grammar to one namespace's text: comma-separated
//!   entries, each `key` or `key=value` (the value is everything after the
//!   first `=`), nothing trimmed, every value checked against its [`Value`].
//! * [`resolve`] reads both namespaces out of a list of environment pairs and
//!   runs the conflict table on the combined state.  It is pure: no
//!   environment, no I/O.
//! * [`flag`], [`value`] and [`list`] read the process snapshot (`scan()` has
//!   already refused an invalid namespace, so they never see one).
//!
//! **No error, warning or banner line ever echoes the caller's text.**  An
//! unknown entry is named by its position, a bad value by its registered key,
//! and a conflict by the two registered keys.

use std::ffi::OsString;
use std::os::unix::ffi::OsStrExt;

use crate::keys::{self, Key, Ns, Value, CONFLICTS, KEYS};

/// One parsed entry: a registered key and its value (`None` when bare).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub key: &'static Key,
    pub value: Option<String>,
}

/// What one environment says about the two namespaces.
#[derive(Clone, Debug, Default)]
pub struct Resolved {
    entries: Vec<Entry>,
    errors: Vec<String>,
    bad_vars: Vec<Ns>,
}

impl Resolved {
    /// The start-up errors, in the order they were found.  Non-empty means the
    /// process must stop.
    pub fn errors(&self) -> &[String] {
        &self.errors
    }

    /// The namespaces whose variable is invalid: dropped from the banner, from
    /// provenance and from every accessor.
    pub fn bad_vars(&self) -> &[Ns] {
        &self.bad_vars
    }

    /// Every resolved entry.
    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    /// The resolved entry of `(ns, key)`.  Panics when the key is not
    /// registered: that is a programming error, never a caller's.
    pub fn entry(&self, ns: Ns, key: &str) -> Option<&Entry> {
        let k = registered(ns, key);
        self.entries.iter().find(|e| std::ptr::eq(e.key, k))
    }

    /// The key is set and carries no value.
    pub fn flag(&self, ns: Ns, key: &str) -> bool {
        matches!(self.entry(ns, key), Some(Entry { value: None, .. }))
    }

    /// The key's value, `""` when the entry is bare, `None` when it is not set.
    pub fn value(&self, ns: Ns, key: &str) -> Option<&str> {
        self.entry(ns, key).map(|e| e.value.as_deref().unwrap_or(""))
    }

    /// The key's list, split at `+`.
    pub fn list(&self, ns: Ns, key: &str) -> Option<Vec<String>> {
        Some(self.value(ns, key)?.split('+').map(str::to_string).collect())
    }
}

fn registered(ns: Ns, key: &str) -> &'static Key {
    keys::find(ns, key).unwrap_or_else(|| panic!("knobs::ns: {key} is not a key of {}", ns.env()))
}

/// Every key of `ns` with its form, for the unknown-entry error.
fn valid_keys(keys: &[Key], ns: Ns) -> String {
    keys.iter().filter(|k| k.ns == ns).map(|k| k.form()).collect::<Vec<_>>().join(", ")
}

fn not_a_key(keys: &[Key], ns: Ns, pos: usize) -> String {
    format!("{}: entry {pos} is not a key; valid keys: {}", ns.env(), valid_keys(keys, ns))
}

/// A plain decimal number: digits only, no sign, and no leading zero beyond
/// `0` itself.  The last rule bounds the text at 10 characters (the largest
/// value a key accepts is `i32::MAX`), which is what the C readers' `char b[32]`
/// relies on: a longer spelling would be truncated to a different number.
fn is_plain_int(text: &[u8]) -> Option<i64> {
    if text.is_empty() || (text.len() > 1 && text[0] == b'0') || !text.iter().all(|b| b.is_ascii_digit()) {
        return None;
    }
    std::str::from_utf8(text).ok()?.parse::<i64>().ok()
}

/// A mask `strtol(.., 0)` reads as the same number: decimal without a leading
/// zero, or `0x` / `0X` hex, at most `0x7fffffff`.  At most 8 hex digits, for
/// the same `char b[32]` reason as [`is_plain_int`].
fn is_mask(text: &[u8]) -> bool {
    const MAX: u64 = 0x7fff_ffff;
    let hex = text.strip_prefix(b"0x").or_else(|| text.strip_prefix(b"0X"));
    match hex {
        Some(digits) => {
            !digits.is_empty()
                && digits.len() <= 8
                && digits.iter().all(|b| b.is_ascii_hexdigit())
                && std::str::from_utf8(digits).ok().and_then(|d| u64::from_str_radix(d, 16).ok()).is_some_and(|v| v <= MAX)
        }
        None => {
            text.iter().all(|b| b.is_ascii_digit())
                && !(text.len() > 1 && text[0] == b'0')
                && std::str::from_utf8(text).ok().and_then(|d| d.parse::<u64>().ok()).is_some_and(|v| v <= MAX)
        }
    }
}

/// Parse one namespace's text.  Pure, and the only place the grammar lives.
///
/// Returns every problem it finds, each built from a position and a registered
/// key name only.  Registration is checked before anything else, so an entry
/// that is not a key is reported by position and its text never reaches a
/// message.
pub fn parse(ns: Ns, raw: &[u8]) -> Result<Vec<Entry>, Vec<String>> {
    parse_in(KEYS, ns, raw)
}

/// [`parse`] against any key table (the tests build a synthetic one to prove a
/// shape the registry does not have yet).
pub fn parse_in(keys: &'static [Key], ns: Ns, raw: &[u8]) -> Result<Vec<Entry>, Vec<String>> {
    // unset or empty means no entries
    if raw.is_empty() {
        return Ok(Vec::new());
    }
    let mut errors: Vec<String> = Vec::new();
    let mut entries: Vec<Entry> = Vec::new();
    let mut seen: Vec<(&'static Key, usize)> = Vec::new();
    for (i, raw_entry) in raw.split(|b| *b == b',').enumerate() {
        let pos = i + 1;
        if raw_entry.is_empty() {
            errors.push(format!("{}: entry {pos} is empty", ns.env()));
            continue;
        }
        let eq = raw_entry.iter().position(|b| *b == b'=');
        let (name, value) = match eq {
            Some(p) => (&raw_entry[..p], Some(&raw_entry[p + 1..])),
            None => (raw_entry, None),
        };
        // registration first: an unknown entry is named by its position alone
        let Some(key) = std::str::from_utf8(name).ok().and_then(|n| keys.iter().find(|k| k.ns == ns && k.key == n)) else {
            errors.push(not_a_key(keys, ns, pos));
            continue;
        };
        let bad = |errors: &mut Vec<String>| errors.push(format!("{}: {}", ns.env(), key.needs()));
        let stored = match (key.value, value) {
            (Value::Flag, None) => None,
            (Value::Flag, Some(_)) => {
                bad(&mut errors);
                continue;
            }
            // a bare enum entry reads as "" (only where the row allows one)
            (Value::Enum { bare_ok: true, .. }, None) => None,
            (_, None) => {
                bad(&mut errors);
                continue;
            }
            (Value::Int { min, max }, Some(v)) => {
                if is_plain_int(v).is_some_and(|n| n >= min && n <= max) {
                    Some(v)
                } else {
                    bad(&mut errors);
                    continue;
                }
            }
            (Value::ZeroOr { min, max }, Some(v)) => {
                if is_plain_int(v).is_some_and(|n| n == 0 || (n >= min && n <= max)) {
                    Some(v)
                } else {
                    bad(&mut errors);
                    continue;
                }
            }
            (Value::Mask, Some(v)) => {
                if is_mask(v) {
                    Some(v)
                } else {
                    bad(&mut errors);
                    continue;
                }
            }
            (Value::Path, Some(v)) => {
                if !v.is_empty() && std::str::from_utf8(v).is_ok() {
                    Some(v)
                } else {
                    bad(&mut errors);
                    continue;
                }
            }
            (Value::Names, Some(v)) => {
                let ok = std::str::from_utf8(v).is_ok_and(|t| t.split('+').all(|p| !p.is_empty()));
                if ok {
                    Some(v)
                } else {
                    bad(&mut errors);
                    continue;
                }
            }
            (Value::Enum { values, .. }, Some(v)) => {
                if std::str::from_utf8(v).is_ok_and(|t| values.contains(&t)) {
                    Some(v)
                } else {
                    bad(&mut errors);
                    continue;
                }
            }
        };
        if let Some((_, first)) = seen.iter().find(|(k, _)| std::ptr::eq(*k, key)) {
            errors.push(format!("{}: {} is set twice (entries {first} and {pos})", ns.env(), key.key));
            continue;
        }
        seen.push((key, pos));
        entries.push(Entry { key, value: stored.map(|v| String::from_utf8_lossy(v).into_owned()) });
    }
    if errors.is_empty() {
        Ok(entries)
    } else {
        Err(errors)
    }
}

/// `ty_ns_find`'s contract in Rust: the value of the entry `key` in `text`
/// (`""` when the entry is bare), `None` when there is no such entry.  Lookup
/// only, exactly like the C helper: it does not validate, and the first entry
/// with that name wins.
pub fn lookup_raw(text: &[u8], key: &str) -> Option<String> {
    for entry in text.split(|b| *b == b',') {
        let (name, value) = match entry.iter().position(|b| *b == b'=') {
            Some(p) => (&entry[..p], &entry[p + 1..]),
            None => (entry, &[][..]),
        };
        if name == key.as_bytes() {
            return Some(String::from_utf8_lossy(value).into_owned());
        }
    }
    None
}

/// Resolve both namespaces out of `pairs`.
///
/// `pairs` may repeat a name: the last one wins, as the classifier does.  A
/// namespace that takes part in a conflict is dropped whole.
pub fn resolve(pairs: &[(OsString, OsString)]) -> Resolved {
    let get = |name: &str| -> Option<&[u8]> {
        pairs.iter().rev().find(|(n, _)| n.as_os_str() == name).map(|(_, v)| v.as_bytes())
    };

    let mut out = Resolved::default();
    let mut entries: Vec<Entry> = Vec::new();
    for ns in Ns::ALL {
        // unset or empty means no entries
        let Some(raw) = get(ns.env()).filter(|raw| !raw.is_empty()) else { continue };
        match parse(ns, raw) {
            Ok(list) => entries.extend(list),
            Err(errors) => {
                out.errors.extend(errors);
                out.bad_vars.push(ns);
            }
        }
    }

    let present = |name: &str| entries.iter().any(|e| e.key.key == name);
    // the conflict table, across both namespaces
    for (a, b) in CONFLICTS {
        if present(a) && present(b) {
            let ns = KEYS.iter().find(|k| k.key == *a).map(|k| k.ns).unwrap_or(Ns::Debug);
            out.errors.push(format!("{}: {a} conflicts with {b}", ns.env()));
            for name in [a, b] {
                if let Some(k) = KEYS.iter().find(|k| k.key == *name) {
                    out.bad_vars.push(k.ns);
                }
            }
        }
    }
    if present("coded-async") && !present("coded-force") {
        out.errors.push("TENYAK_CHECK: coded-async requires coded-force".to_string());
        out.bad_vars.push(Ns::Check);
    }
    // either coded key with TENYAK_CODED switched off
    let coded_off = get("TENYAK_CODED").is_some_and(|raw| matches!(raw, b"0" | b"off" | b"false"));
    if coded_off && (present("coded-force") || present("coded-zero-trailer")) {
        out.errors.push("TENYAK_CHECK: coded-force / coded-zero-trailer need TENYAK_CODED not to be off".to_string());
        out.bad_vars.push(Ns::Check);
    }

    out.bad_vars.sort();
    out.bad_vars.dedup();
    entries.retain(|e| !out.bad_vars.contains(&e.key.ns));
    out.entries = entries;
    out
}

/// `current` with one entry replaced or appended.  `Some("")` counts as `None`,
/// so there is never a leading comma; a malformed entry is left exactly as it
/// is (`scan()` still refuses it).
pub fn with_entry(current: Option<&str>, key: &str, value: Option<&str>) -> String {
    let replacement = match value {
        Some(v) => format!("{key}={v}"),
        None => key.to_string(),
    };
    let mut entries: Vec<String> = current
        .filter(|c| !c.is_empty())
        .map(|c| c.split(',').map(str::to_string).collect())
        .unwrap_or_default();
    let name = |entry: &str| entry.split('=').next().unwrap_or("").to_string();
    let mut replaced = false;
    entries.retain_mut(|entry| {
        if name(entry) != key {
            return true;
        }
        if replaced {
            return false; // a duplicate of the same key: the new entry stands alone
        }
        replaced = true;
        *entry = replacement.clone();
        true
    });
    if !replaced {
        entries.push(replacement);
    }
    entries.join(",")
}

/// The process snapshot, refused when the namespaces are invalid: `scan()`
/// exits 2 first, so only a library test that never scanned can get here.
fn snapshot() -> &'static Resolved {
    let obs = crate::observe();
    assert!(
        obs.ns_errors().is_empty(),
        "knobs::ns: the namespace snapshot has errors; scan() exits 2 before any reader runs"
    );
    &obs.ns
}

/// Whether the key is set and carries no value.
pub fn flag(ns: Ns, key: &str) -> bool {
    snapshot().flag(ns, key)
}

/// The key's value, `""` when the entry is bare, `None` when it is not set.
pub fn value(ns: Ns, key: &str) -> Option<&'static str> {
    snapshot().value(ns, key)
}

/// The key's `+`-separated list.
pub fn list(ns: Ns, key: &str) -> Option<Vec<String>> {
    snapshot().list(ns, key)
}
