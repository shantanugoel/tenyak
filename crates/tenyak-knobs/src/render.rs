//! The two generated projections of the registry: the knob reference inside
//! `docs/CONFIG.md` and the gate's `tools/knob-policy.json`.
//!
//! Nothing here reads the environment, probes a model or writes a file: the
//! `knobgen` example is the only writer, and `--check` and the tests only
//! compare bytes.

use crate::keys::{Key, Legacy, Ns, Value, KEYS, VALUE_ALIAS_ENV};
use crate::{Class, Gate, Knob, Scope, Source, KNOBS, REDACTED};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

pub const BEGIN: &str = "<!-- knobgen:begin -->";
pub const END: &str = "<!-- knobgen:end -->";
pub const REGEN: &str = "cargo run --release -p tenyak-knobs --example knobgen -- --write";
pub const CONFIG_PATH: &str = "docs/CONFIG.md";
pub const POLICY_PATH: &str = "tools/knob-policy.json";
pub const POLICY_SCHEMA: u64 = 1;

const ISSUE_URL: &str = "https://github.com/shantanugoel/tenyak/issues/";

/// The six subsections of the generated region, in document order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Group {
    /// `## Environment`: engine, server and tokenizer settings.
    Runtime,
    /// `## Environment`: bench and check inputs that are not tuning.
    CheckInputs,
    /// `## Engine tuning and debugging`: thresholds, swept tunables, selectors
    /// and the rows a phase-2 issue deletes.
    Tuning,
    /// `## Engine tuning and debugging`: debug, trace and self-check knobs.
    Debug,
    /// `## Engine tuning and debugging`: `build.rs` and the `tools/` launchers.
    BuildLauncher,
    /// `## Engine tuning and debugging`: a macro and a comment, not variables.
    NotEnv,
}

impl Group {
    pub const ALL: [Group; 6] = [
        Group::Runtime,
        Group::CheckInputs,
        Group::Tuning,
        Group::Debug,
        Group::BuildLauncher,
        Group::NotEnv,
    ];

    /// `(section, heading)`: the two `##` anchors the reference has always
    /// had, and one short subsection per group.
    pub const fn section(self) -> (&'static str, &'static str) {
        match self {
            Group::Runtime => ("## Environment", "### Runtime settings"),
            Group::CheckInputs => ("## Environment", "### Check and bench inputs"),
            Group::Tuning => ("## Engine tuning and debugging", "### Tuning, thresholds and selectors"),
            Group::Debug => ("## Engine tuning and debugging", "### Debug, trace and self-checks"),
            Group::BuildLauncher => ("## Engine tuning and debugging", "### Build and launcher variables"),
            Group::NotEnv => ("## Engine tuning and debugging", "### Not environment variables"),
        }
    }
}

/// Every row lands in exactly one group (a test pins it).
pub fn group_of(k: &Knob) -> Group {
    match k.source {
        Source::Define | Source::Historical => Group::NotEnv,
        Source::Env => match k.class {
            Class::Build | Class::Internal => Group::BuildLauncher,
            Class::Config | Class::Numerics => {
                if k.scope == Scope::Check {
                    Group::CheckInputs
                } else {
                    Group::Runtime
                }
            }
            Class::Threshold | Class::Swept | Class::Selector | Class::Delete => Group::Tuning,
            Class::Debug | Class::Check => Group::Debug,
        },
    }
}

/// Every row of the registry, as references (the projections take any table).
pub fn all_refs() -> Vec<&'static Knob> {
    KNOBS.iter().collect()
}

/// The rows of `group` in `rows`, sorted by name.
pub fn rows_of_in(rows: &[&'static Knob], group: Group) -> Vec<&'static Knob> {
    let mut out: Vec<&'static Knob> = rows.iter().copied().filter(|k| group_of(k) == group).collect();
    out.sort_by(|a, b| a.name.as_bytes().cmp(b.name.as_bytes()));
    out
}

/// The rows of `group` in the registry, sorted by name.
pub fn rows_of(group: Group) -> Vec<&'static Knob> {
    rows_of_in(&all_refs(), group)
}

const HEADER: &str = "| variable | type | default | effect | scope / class | owner | expires | numerics |\n\
                      |---|---|---|---|---|---|---|---|";

/// A GFM table cell: a pipe is escaped even inside a code span, so a row's
/// column count never depends on its prose.
fn cell(text: &str) -> String {
    text.replace('|', "\\|")
}

fn type_cell(k: &Knob) -> String {
    if k.values.is_empty() {
        k.kind.as_str().to_string()
    } else {
        format!("{} ({})", k.kind.as_str(), k.values)
    }
}

fn default_cell(k: &Knob) -> String {
    // A secret's default is never a value, and `<redacted>` goes in a code
    // span so GFM does not read it as an HTML tag.
    if k.secret {
        format!("`{REDACTED}`")
    } else {
        cell(k.default)
    }
}

fn expires_cell(k: &Knob) -> String {
    let mut s = k.expires.text();
    if !k.tracking.is_empty() {
        let num = k.tracking.trim_start_matches('#');
        let _ = write!(s, " ([{}]({ISSUE_URL}{num}))", k.tracking);
    }
    s
}

fn row(k: &Knob) -> String {
    format!(
        "| `{}` | {} | {} | {} | {} / {} | {} | {} | {} |",
        k.name,
        cell(&type_cell(k)),
        default_cell(k),
        cell(k.doc),
        k.scope.as_str(),
        k.class.as_str(),
        k.owner.as_str(),
        expires_cell(k),
        if k.affects_numerics { "yes" } else { "no" },
    )
}

const BLURB: &str = "Generated from `crates/tenyak-knobs/src/table.rs`: run `cargo run --release -p tenyak-knobs \
                     --example knobgen -- --write` after changing a row, and `unit` fails when this region is stale. \
                     `type` is how the value is read, with its range; `default` is what an unset variable means; \
                     `scope / class` says where it applies and what its lifecycle is; `owner` is the lane that decides \
                     its disposition; `expires` is the first release in which the knob may not exist any more; \
                     `numerics` marks a knob that changes arithmetic. A row whose `expires` names an issue is that \
                     issue's to delete, merge or promote.";

/// The hand-written lead of the tuning section, kept verbatim.  Its QSA self-check wildcard is
/// assembled from fragments: this file is itself scanned for `TENYAK_[A-Z0-9_]+` tokens, and
/// the wildcard's prefix is not a registered name.
const TUNING_INTRO: &str = concat!(
    "For benchmarks, checks and A/B measurements; the defaults are the measured\n",
    "best. The `TENYAK_",
    "CHECK=qsa-*selfcheck` checks are how the tensor-core QSA path is\n",
    "validated ([`DEVELOPING.md`](DEVELOPING.md)).",
);

/// The one sentence that ties the deprecated variables of the Debug group to
/// the two namespaces (#108).  Generated, so `docs/CONFIG.md` stays 100 %
/// knobgen's.
const NS_INTRO: &str = concat!(
    "Debug and check switches are entries of `TENYAK_",
    "DEBUG` / `TENYAK_",
    "CHECK` (tables below); the old variable names still work, warn, and go in 0.11.0.",
);

const KEY_HEADER: &str = "| key | value | effect | owner | numerics | deprecated name |\n|---|---|---|---|---|---|";

/// A key's value column: how the entry is written, in short.
fn value_cell(k: &Key) -> String {
    match k.value {
        Value::Flag => "flag".to_string(),
        Value::Int { min, max } => {
            if max >= i32::MAX as i64 {
                format!("integer >= {min}")
            } else {
                format!("integer {min}..={max}")
            }
        }
        Value::ZeroOr { min, max } => {
            if max >= i32::MAX as i64 {
                format!("0, or integer >= {min}")
            } else {
                format!("0, or integer {min}..={max}")
            }
        }
        Value::Mask => "mask (`0x..` or decimal)".to_string(),
        Value::Path => "path".to_string(),
        Value::Names => "`a+b`".to_string(),
        Value::Enum { values, bare_ok } => {
            let mut s = values.join(" | ");
            if bare_ok {
                s.push_str(" (or bare)");
            }
            s
        }
    }
}

/// The deprecated spelling column: the variable, or the variable and the
/// table's literal for a value alias.
fn alias_cell(k: &Key) -> String {
    match k.alias {
        None => "\u{2014}".to_string(),
        Some(a) => match (a.env == VALUE_ALIAS_ENV, a.read) {
            (true, Legacy::Eq(literal)) => format!("`{}={literal}`", a.env),
            _ => format!("`{}`", a.env),
        },
    }
}

fn key_row(k: &Key) -> String {
    format!(
        "| `{}` | {} | {} | {} | {} | {} |",
        k.key,
        cell(&value_cell(k)),
        cell(k.doc),
        k.owner.as_str(),
        if k.affects_numerics { "yes" } else { "no" },
        alias_cell(k),
    )
}

/// The generated region of the registry, markers included, ending with a newline.
pub fn config_region() -> String {
    config_region_of(&all_refs())
}

/// [`config_region`] for any table (the tests render a synthetic one).
pub fn config_region_of(rows: &[&'static Knob]) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "{BEGIN}");
    let mut current = "";
    for group in Group::ALL {
        let (section, heading) = group.section();
        if section != current {
            if !current.is_empty() {
                out.push('\n');
            }
            let _ = writeln!(out, "{section}\n");
            if section.starts_with("## Engine tuning") {
                let _ = writeln!(out, "{TUNING_INTRO}\n");
            }
            // the legend explains the whole region: once, under the first heading
            if current.is_empty() {
                let _ = writeln!(out, "{BLURB}\n");
            }
            current = section;
        }
        let group_rows = rows_of_in(rows, group);
        if group_rows.is_empty() {
            continue;
        }
        let _ = writeln!(out, "{heading}\n");
        if group == Group::Debug {
            let _ = writeln!(out, "{NS_INTRO}\n");
        }
        let _ = writeln!(out, "{HEADER}");
        for k in group_rows {
            let _ = writeln!(out, "{}", row(k));
        }
        out.push('\n');
        if group == Group::Debug {
            for ns in Ns::ALL {
                let _ = writeln!(out, "### {} keys\n", ns.env());
                let _ = writeln!(out, "{KEY_HEADER}");
                for k in KEYS.iter().filter(|k| k.ns == ns) {
                    let _ = writeln!(out, "{}", key_row(k));
                }
                out.push('\n');
            }
        }
    }
    // the region ends with the marker on its own line
    while out.ends_with("\n\n") {
        out.pop();
    }
    let _ = writeln!(out, "{END}");
    out
}

fn marker_offsets(doc: &str, marker: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let mut off = 0;
    for line in doc.split_inclusive('\n') {
        if line.trim_end() == marker {
            out.push(off);
        }
        off += line.len();
    }
    out
}

/// `existing` with its generated region replaced by a fresh one.  Everything
/// outside the markers is preserved byte for byte.
pub fn render_config_md(existing: &str) -> Result<String, String> {
    let begins = marker_offsets(existing, BEGIN);
    let ends = marker_offsets(existing, END);
    if begins.len() != 1 {
        return Err(format!("{CONFIG_PATH}: expected exactly one `{BEGIN}` line, found {}", begins.len()));
    }
    if ends.len() != 1 {
        return Err(format!("{CONFIG_PATH}: expected exactly one `{END}` line, found {}", ends.len()));
    }
    if ends[0] < begins[0] {
        return Err(format!("{CONFIG_PATH}: `{END}` comes before `{BEGIN}`"));
    }
    let tail_start = existing[ends[0]..].find('\n').map(|i| ends[0] + i + 1).unwrap_or(existing.len());
    Ok(format!("{}{}{}", &existing[..begins[0]], config_region(), &existing[tail_start..]))
}

fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn json_list(items: &[&str]) -> String {
    format!("[{}]", items.iter().map(|s| json_string(s)).collect::<Vec<_>>().join(", "))
}

/// The gate's minimal projection of the registry.
pub fn policy_json() -> String {
    policy_json_of(&all_refs())
}

/// [`policy_json`] for any table (the tests render a synthetic one).
pub fn policy_json_of(rows: &[&'static Knob]) -> String {
    let mut launcher: Vec<&str> = rows
        .iter()
        .filter(|k| k.scope == Scope::Launcher && k.class == Class::Internal && k.source == Source::Env)
        .map(|k| k.name)
        .collect();
    launcher.sort_unstable();
    let mut dropped: Vec<&str> = rows.iter().filter(|k| k.gate == Gate::Dropped).map(|k| k.name).collect();
    dropped.sort_unstable();
    let mut secret: Vec<&str> = rows.iter().filter(|k| k.secret).map(|k| k.name).collect();
    secret.sort_unstable();
    let own = rows.iter().find(|k| k.gate == Gate::OwnKernels).map(|k| k.name).unwrap_or("");

    let mut due: Vec<&Knob> = rows.iter().copied().filter(|k| k.expires.tuple().is_some()).collect();
    // the earliest release first, then by name: deterministic for any input order
    due.sort_by_key(|k| (k.expires.tuple().unwrap_or((u16::MAX, u16::MAX, u16::MAX)), k.name));
    let earliest = due.first().map(|first| {
        let tuple = first.expires.tuple().unwrap_or((0, 0, 0));
        let count = due.iter().filter(|k| k.expires.tuple() == Some(tuple)).count();
        format!(
            "{{\"release\": [{}, {}, {}], \"name\": {}, \"owner\": {}, \"count\": {count}}}",
            tuple.0,
            tuple.1,
            tuple.2,
            json_string(first.name),
            json_string(first.owner.as_str()),
        )
    });

    let mut out = String::new();
    let _ = writeln!(out, "{{");
    let _ = writeln!(out, "  \"schema\": {POLICY_SCHEMA},");
    let _ = writeln!(out, "  \"launcher\": {},", json_list(&launcher));
    let _ = writeln!(out, "  \"own_kernels\": {},", json_string(own));
    let _ = writeln!(out, "  \"dropped\": {},", json_list(&dropped));
    let _ = writeln!(out, "  \"secret\": {},", json_list(&secret));
    let _ = writeln!(out, "  \"earliest_expiry\": {}", earliest.unwrap_or_else(|| "null".to_string()));
    let _ = writeln!(out, "}}");
    out
}

/// `x.y.z` as a numeric tuple; anything else is `None`.
pub fn parse_version(text: &str) -> Option<(u16, u16, u16)> {
    let mut it = text.trim().split('.');
    let mut out = [0u16; 3];
    for slot in out.iter_mut() {
        *slot = it.next()?.parse().ok()?;
    }
    if it.next().is_some() {
        return None;
    }
    Some((out[0], out[1], out[2]))
}

/// The engine package's version, the expiry authority, read from its manifest.
pub fn engine_version(root: &Path) -> Option<(u16, u16, u16)> {
    let text = std::fs::read_to_string(root.join("crates/tenyak-engine/Cargo.toml")).ok()?;
    let mut in_package = false;
    for line in text.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            in_package = line == "[package]";
            continue;
        }
        if in_package {
            if let Some(rest) = line.strip_prefix("version") {
                let rest = rest.trim_start();
                if let Some(rest) = rest.strip_prefix('=') {
                    return parse_version(rest.trim().trim_matches('"'));
                }
            }
        }
    }
    None
}

/// The repository root, from this crate's manifest: never the caller's cwd.
pub fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).parent().and_then(Path::parent).map(Path::to_path_buf).unwrap_or_default()
}

/// What `--check` and the freshness tests compare.
pub fn freshness(root: &Path) -> Result<(), String> {
    let cfg_path = root.join(CONFIG_PATH);
    let pol_path = root.join(POLICY_PATH);
    let mut stale = Vec::new();
    match std::fs::read_to_string(&cfg_path) {
        Err(e) => stale.push(format!("{}: {e}", cfg_path.display())),
        Ok(text) => match render_config_md(&text) {
            Err(e) => stale.push(e),
            Ok(fresh) => {
                if fresh != text {
                    stale.push(format!("{} is stale", cfg_path.display()));
                }
            }
        },
    }
    match std::fs::read_to_string(&pol_path) {
        Err(e) => stale.push(format!("{}: {e}", pol_path.display())),
        Ok(text) => {
            if text != policy_json() {
                stale.push(format!("{} is stale", pol_path.display()));
            }
        }
    }
    if stale.is_empty() {
        Ok(())
    } else {
        Err(format!("{}\nregenerate: {REGEN}", stale.join("\n")))
    }
}
