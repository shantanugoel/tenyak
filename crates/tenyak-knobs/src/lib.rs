//! One typed table of every `TENYAK_*` name (issue #92).
//!
//! * [`KNOBS`] is the single source: name, type, default, read rule, class,
//!   scope, owner, expiry, numerical effect and secrecy, one row per name.
//! * [`scan`] prints the startup banner: every **non-default** runtime knob the
//!   process environment sets, plus a warning for a name nobody registered.
//!   Observe mode only: no reader, default, CLI precedence or number changes.
//! * [`resolved`] is the same snapshot, silent, for #93's provenance.
//! * [`render`] generates `docs/CONFIG.md`'s knob reference and
//!   `tools/knob-policy.json` from the same rows.
//!
//! The crate is std only, so the tokenizer and the server can link it without
//! CUDA, and it is re-exported as `tenyak_engine::knobs`.

use std::ffi::{OsStr, OsString};
use std::io::Write;
use std::os::unix::ffi::OsStrExt;
use std::sync::OnceLock;

pub mod render;
mod table;

#[cfg(test)]
mod tests;

pub use table::KNOBS;

/// How a knob's text is read: the display type in the generated reference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Only whether the variable is set matters.
    Presence,
    /// A flag compared against one spelling (`== "1"`, `!= "0"`).
    Switch,
    Integer,
    Float,
    /// A bit mask read as a C integer.
    Mask,
    /// A closed set of spellings.
    Enum,
    /// `A,B`.
    Pair,
    /// A comma separated list.
    List,
    /// A filesystem path.
    Path,
    /// Anything else.
    Text,
}

impl Kind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Kind::Presence => "presence",
            Kind::Switch => "switch",
            Kind::Integer => "integer",
            Kind::Float => "float",
            Kind::Mask => "mask",
            Kind::Enum => "enum",
            Kind::Pair => "pair",
            Kind::List => "list",
            Kind::Path => "path",
            Kind::Text => "text",
        }
    }
}

/// The lifecycle class, matching the plan #75 flag table (#106-#109).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Delete,
    Selector,
    Debug,
    Check,
    Threshold,
    Swept,
    Numerics,
    Config,
    Build,
    Internal,
}

impl Class {
    pub const fn as_str(self) -> &'static str {
        match self {
            Class::Delete => "delete",
            Class::Selector => "selector",
            Class::Debug => "debug",
            Class::Check => "check",
            Class::Threshold => "threshold",
            Class::Swept => "swept",
            Class::Numerics => "numerics",
            Class::Config => "config",
            Class::Build => "build",
            Class::Internal => "internal",
        }
    }
}

/// Where the knob is meant to be used.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    /// The engine, the server and the tokenizer: a normal run.
    Engine,
    /// A check, a bench or an A/B run only.
    Check,
    /// `build.rs` and the compiler.
    Build,
    /// The `tools/` launchers.
    Launcher,
}

impl Scope {
    pub const fn as_str(self) -> &'static str {
        match self {
            Scope::Engine => "engine",
            Scope::Check => "check",
            Scope::Build => "build",
            Scope::Launcher => "launcher",
        }
    }

    /// Runtime scopes: what a running process reads and what the banner lists.
    pub const fn is_runtime(self) -> bool {
        matches!(self, Scope::Engine | Scope::Check)
    }
}

/// Where the name exists in the tree, orthogonal to class and scope.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// Read from the process environment.
    Env,
    /// A compile-time macro (`-D`).
    Define,
    /// A comment about a knob that no longer exists.
    Historical,
}

impl Source {
    pub const fn as_str(self) -> &'static str {
        match self {
            Source::Env => "env",
            Source::Define => "define",
            Source::Historical => "historical",
        }
    }
}

/// The subsystem that owns a knob's disposition: a lane label, never a person.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Owner {
    EngineCore,
    EngineQwen4,
    EngineInkling2,
    EngineScheduler,
    EngineMem,
    CudaQsa,
    CudaSkinny,
    CudaMoe,
    CudaGdn,
    CudaHc,
    CudaShim,
    CudaVision,
    CudaBuild,
    ModelStore,
    Serve,
    Tokenizer,
    ToolsGate,
}

impl Owner {
    pub const ALL: [Owner; 17] = [
        Owner::EngineCore,
        Owner::EngineQwen4,
        Owner::EngineInkling2,
        Owner::EngineScheduler,
        Owner::EngineMem,
        Owner::CudaQsa,
        Owner::CudaSkinny,
        Owner::CudaMoe,
        Owner::CudaGdn,
        Owner::CudaHc,
        Owner::CudaShim,
        Owner::CudaVision,
        Owner::CudaBuild,
        Owner::ModelStore,
        Owner::Serve,
        Owner::Tokenizer,
        Owner::ToolsGate,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Owner::EngineCore => "engine/core",
            Owner::EngineQwen4 => "engine/qwen4",
            Owner::EngineInkling2 => "engine/inkling2",
            Owner::EngineScheduler => "engine/scheduler",
            Owner::EngineMem => "engine/mem",
            Owner::CudaQsa => "cuda/qsa",
            Owner::CudaSkinny => "cuda/skinny",
            Owner::CudaMoe => "cuda/moe",
            Owner::CudaGdn => "cuda/gdn",
            Owner::CudaHc => "cuda/hc",
            Owner::CudaShim => "cuda/shim",
            Owner::CudaVision => "cuda/vision",
            Owner::CudaBuild => "cuda/build",
            Owner::ModelStore => "model/store",
            Owner::Serve => "serve",
            Owner::Tokenizer => "tokenizer",
            Owner::ToolsGate => "tools/gate",
        }
    }
}

/// When a knob stops being allowed: a release, or never.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Expiry {
    Stable,
    /// The first release in which the knob may not exist any more.
    Release(u16, u16, u16),
}

impl Expiry {
    pub const fn tuple(self) -> Option<(u16, u16, u16)> {
        match self {
            Expiry::Stable => None,
            Expiry::Release(a, b, c) => Some((a, b, c)),
        }
    }

    /// `current >= expires`, by numeric tuple: no wall clock, no string order.
    pub const fn is_expired(self, current: (u16, u16, u16)) -> bool {
        match self {
            Expiry::Stable => false,
            Expiry::Release(a, b, c) => {
                current.0 > a || (current.0 == a && (current.1 > b || (current.1 == b && current.2 >= c)))
            }
        }
    }

    pub fn text(self) -> String {
        match self {
            Expiry::Stable => "stable".to_string(),
            Expiry::Release(a, b, c) => format!("{a}.{b}.{c}"),
        }
    }
}

/// The one special treatment `tools/gate` gives a name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    /// An ordinary knob: the gate refuses it from the caller's environment.
    None,
    /// Accepted only when it is this checkout's own `kernels/`, as an absolute path.
    OwnKernels,
    /// Dropped from the caller's environment (the gate decides where it is used).
    Dropped,
}

/// How a value is compared with the row's default, following the reader.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Rule {
    /// Only presence is read: any value, empty included, is an override.
    Presence,
    /// Unset is the default; any value at all is an override.
    Any,
    /// Unset or empty is the default (the reader filters the empty string out).
    Path,
    /// The reader turns it on for exactly these spellings; everything else is the default.
    Eq(&'static [&'static str]),
    /// [`Rule::Eq`], compared case-insensitively.
    EqCi(&'static [&'static str]),
    /// The reader turns it off for exactly these spellings; everything else is the default.
    Ne(&'static [&'static str]),
    /// The reader turns it off when the text *starts with* one of these
    /// (`e[0] == '0'` in the kernels); everything else is the default.
    NePrefix(&'static [&'static str]),
    /// The reader reads exactly these spellings as the row's default, and
    /// anything else as an override: a default-**off** switch read as
    /// `v != "0"`, where `0` (like unset) is the default.  [`Rule::Ne`] is the
    /// same read for a default-**on** switch, where `0` is the override.
    Default(&'static [&'static str]),
    /// An integer with a fixed default; an equal number written as plain
    /// digits (after an optional `-`) is the default.  A `+`-signed spelling is
    /// not: the readers do not share one grammar (`ty_row_knob_parse` refuses
    /// it), so it is never provably the default.
    Int { default: i64 },
    /// A float with a fixed default; equal numbers are the default.
    Float { default: f64 },
    /// A closed set: `same` lists every spelling that reads as the row's
    /// default (empty when no spelling does), `values` every accepted one.
    Enum { same: &'static [&'static str], values: &'static [&'static str] },
}

/// One registered name.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knob {
    pub name: &'static str,
    pub kind: Kind,
    /// Human text for the generated reference.  A secret row carries
    /// [`REDACTED`] and nothing else.
    pub default: &'static str,
    pub rule: Rule,
    pub class: Class,
    pub scope: Scope,
    pub source: Source,
    /// One line: what it does, with the operational qualifications.
    pub doc: &'static str,
    /// The range or the permitted values, when the reader defines one.
    pub values: &'static str,
    pub owner: Owner,
    pub expires: Expiry,
    pub affects_numerics: bool,
    pub secret: bool,
    /// An opt-in outside the temporary classes: it must carry a finite expiry.
    pub experimental: bool,
    pub gate: Gate,
    /// The issue that decides this row's disposition, when it has one.
    pub tracking: &'static str,
}

/// The marker that stands in for a secret's value, and the only thing a
/// projection may say about it.
pub const REDACTED: &str = "<redacted>";

/// The anonymous banner marker for a secret override.  Never the name.
pub const SECRET_MARKER: &str = "secret=<redacted>";

/// Case-insensitive fallback for an *unknown* name that looks like a secret.
pub fn looks_secret(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("api_key") || lower.contains("token") || lower.contains("secret")
}

/// The registry row for `name`, if it is registered.
pub fn find(name: &str) -> Option<&'static Knob> {
    KNOBS.binary_search_by(|k| k.name.as_bytes().cmp(name.as_bytes())).ok().map(|i| &KNOBS[i])
}

/// Every row, sorted by name.
pub fn all() -> &'static [Knob] {
    KNOBS
}

/// The rows whose expiry has come at `version`, sorted by name.
pub fn expired(version: (u16, u16, u16)) -> Vec<&'static Knob> {
    KNOBS.iter().filter(|k| k.expires.is_expired(version)).collect()
}

/// `Ok(())` when no row has expired at `version`, else the diagnostic the gate
/// and the tests print: how many rows are due, the first one and its owner.
pub fn validate_expiry(version: (u16, u16, u16)) -> Result<(), String> {
    let due = expired(version);
    let Some(first) = due.first() else { return Ok(()) };
    Err(format!(
        "{} knob(s) expired at {} (first: {}, owner {}); every due row needs an explicit disposition or a \
         reviewed renewal in crates/tenyak-knobs/src/table.rs, then `cargo run --release -p tenyak-knobs \
         --example knobgen -- --write`",
        due.len(),
        first.expires.text(),
        first.name,
        first.owner.as_str(),
    ))
}

/// Self-check of the table: names, order, blanks, and the scope / source /
/// class / policy / secrecy / lifecycle rules.  Every problem is reported.
pub fn validate() -> Result<(), Vec<String>> {
    validate_rows(KNOBS)
}

/// [`validate`] over any table (the tests build deliberately broken ones).
pub fn validate_rows(rows: &[Knob]) -> Result<(), Vec<String>> {
    let mut bad = Vec::new();
    let mut prev: Option<&str> = None;
    for k in rows {
        let n = k.name;
        let suffix = n.strip_prefix("TENYAK_").unwrap_or("");
        if suffix.is_empty()
            || !suffix.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
            || suffix.starts_with('_')
            || suffix.ends_with('_')
        {
            bad.push(format!("{n}: malformed name"));
        }
        if let Some(p) = prev {
            if p == n {
                bad.push(format!("{n}: duplicate row"));
            } else if p > n {
                bad.push(format!("{n}: rows are not sorted by name ({p} comes first)"));
            }
        }
        prev = Some(n);
        if k.doc.trim().is_empty() {
            bad.push(format!("{n}: blank doc"));
        }
        if k.default.trim().is_empty() {
            bad.push(format!("{n}: blank default"));
        }
        if k.secret && k.default != REDACTED {
            bad.push(format!("{n}: a secret row must carry the {REDACTED} default, not a publishable value"));
        }
        if k.secret && k.kind == Kind::Path && k.rule != Rule::Path {
            bad.push(format!("{n}: a secret row with a path kind must read it as Rule::Path"));
        }
        if k.experimental && k.expires.tuple().is_none() {
            bad.push(format!("{n}: an experiment must carry a finite release expiry"));
        }
        match (k.source, k.scope, k.class) {
            (Source::Define, Scope::Build, _) => {}
            (Source::Define, _, _) => bad.push(format!("{n}: a define-only row is build scope")),
            (Source::Historical, _, Class::Internal) => {}
            (Source::Historical, _, _) => bad.push(format!("{n}: a historical row is class internal")),
            (Source::Env, Scope::Build, Class::Build) => {}
            (Source::Env, Scope::Build, _) => bad.push(format!("{n}: build scope is class build")),
            (Source::Env, Scope::Launcher, Class::Internal) => {}
            (Source::Env, Scope::Launcher, _) => bad.push(format!("{n}: launcher scope is class internal")),
            (Source::Env, Scope::Engine | Scope::Check, Class::Build | Class::Internal) => {
                bad.push(format!("{n}: a runtime row cannot be class {}", k.class.as_str()))
            }
            (Source::Env, Scope::Engine | Scope::Check, _) => {}
        }
        match (k.gate, k.class, k.scope) {
            (Gate::None, _, _) => {}
            (Gate::OwnKernels, Class::Build, Scope::Build) => {}
            (Gate::OwnKernels, _, _) => bad.push(format!("{n}: only a build-scope build row may be the gate's own kernel directory")),
            (Gate::Dropped, Class::Config, Scope::Engine) => {}
            (Gate::Dropped, _, _) => bad.push(format!("{n}: only an engine-scope config row may be dropped by the gate")),
        }
        if k.tracking.is_empty() && k.expires.tuple().is_some() && !k.experimental {
            bad.push(format!("{n}: a temporary row must name the issue that decides it"));
        }
        if let Rule::Enum { same, values } = k.rule {
            if values.is_empty() {
                bad.push(format!("{n}: an enum row needs its accepted values"));
            }
            if let Some(s) = same.iter().find(|s| !values.contains(s)) {
                bad.push(format!("{n}: {s:?} reads as the default but is not an accepted value"));
            }
        }
    }
    let own = rows.iter().filter(|k| k.gate == Gate::OwnKernels).count();
    if own != 1 {
        bad.push(format!("exactly one row may be the gate's own kernel directory, found {own}"));
    }
    if bad.is_empty() {
        Ok(())
    } else {
        Err(bad)
    }
}

/// One non-default, non-secret runtime knob the environment sets.
#[derive(Clone, Debug)]
pub struct Override {
    pub knob: &'static Knob,
    raw: Vec<u8>,
}

impl Override {
    pub fn name(&self) -> &'static str {
        self.knob.name
    }

    /// The value as the banner prints it: escaped, one line, no ambiguity.
    pub fn display(&self) -> String {
        escape(&self.raw)
    }

    /// The value as text, for provenance (#93).  Bytes that are not UTF-8 are
    /// replaced, never dropped silently: [`Override::display`] keeps them exact.
    pub fn value(&self) -> String {
        String::from_utf8_lossy(&self.raw).into_owned()
    }
}

/// Why a name in the environment is not an active setting.
#[derive(Clone, Debug, PartialEq)]
pub enum Warning {
    /// A `TENYAK_*` name nobody registered.  The name only, never the value.
    Unknown(String),
    /// An unregistered name that looks like a secret: the name is withheld too.
    UnknownSecret,
    /// A registered compile-time or historical name, set in the environment.
    NoRuntimeEffect(&'static Knob),
}

/// What one process environment says about the registry.
#[derive(Clone, Debug, Default)]
pub struct Observation {
    /// Runtime, non-secret overrides, sorted by name.
    pub overrides: Vec<Override>,
    /// How many registered secrets are set to a non-default value.  Anonymous:
    /// neither the name nor the value is kept.
    pub secrets: usize,
    /// Sorted by name.
    pub warnings: Vec<Warning>,
}

impl Observation {
    /// The banner line: one line, bracket-prefixed, no trailing newline.
    pub fn banner(&self) -> String {
        let mut parts: Vec<String> = self.overrides.iter().map(|o| format!("{}={}", o.name(), o.display())).collect();
        for i in 0..self.secrets {
            parts.push(if i == 0 { SECRET_MARKER.to_string() } else { format!("secret#{}={REDACTED}", i + 1) });
        }
        if parts.is_empty() {
            "[knobs] (defaults)".to_string()
        } else {
            format!("[knobs] {}", parts.join(" "))
        }
    }

    /// The warning lines, one per warning, bracket-prefixed.
    pub fn warning_lines(&self) -> Vec<String> {
        self.warnings
            .iter()
            .map(|w| match w {
                Warning::Unknown(n) => {
                    format!("[knobs] warning: unknown variable {n} (not in the registry; it has no effect)")
                }
                Warning::UnknownSecret => {
                    "[knobs] warning: unknown variable with a secret-like name (name withheld)".to_string()
                }
                Warning::NoRuntimeEffect(k) => format!(
                    "[knobs] warning: {} is {} and has no runtime effect",
                    k.name,
                    match k.source {
                        Source::Define => "a compile-time macro",
                        Source::Historical => "a removed knob kept as a comment",
                        Source::Env => "not a runtime variable",
                    }
                ),
            })
            .collect()
    }

    /// Non-secret, non-default runtime values, sorted by name (#93).
    pub fn resolved(&self) -> Vec<(&'static str, String)> {
        self.overrides.iter().map(|o| (o.name(), o.value())).collect()
    }
}

/// Escape a value for the one-line banner: no line break, no control
/// character, no space, quote or `=` to confuse a reader, and no byte lost.
pub fn escape(raw: &[u8]) -> String {
    let mut out = String::with_capacity(raw.len());
    for &b in raw {
        match b {
            b'\\' => out.push_str("\\\\"),
            b' ' | b'=' | b'"' | b'\'' => out.push_str(&format!("\\x{b:02x}")),
            0x21..=0x7e => out.push(b as char),
            _ => out.push_str(&format!("\\x{b:02x}")),
        }
    }
    out
}

/// Escape a name for a warning line (the same rules).
pub fn escape_name(name: &OsStr) -> String {
    escape(name.as_bytes())
}

fn is_default(knob: &Knob, raw: &[u8]) -> bool {
    // A value the reader cannot even read as text is never claimed to be the
    // default: it is listed, whatever the reader would do with it.
    let Ok(text) = std::str::from_utf8(raw) else { return false };
    match knob.rule {
        Rule::Presence | Rule::Any => false,
        Rule::Path => text.is_empty(),
        Rule::Eq(lits) => !lits.contains(&text),
        Rule::EqCi(lits) => !lits.iter().any(|l| l.eq_ignore_ascii_case(text)),
        Rule::Ne(lits) => !lits.contains(&text),
        Rule::NePrefix(lits) => !lits.iter().any(|l| text.starts_with(l)),
        Rule::Default(lits) => lits.contains(&text),
        Rule::Int { default } => {
            // plain digits (after an optional `-`) only: `i64::from_str` also takes a
            // leading `+`, which the row-crossover grammar refuses at start-up
            let digits = text.strip_prefix('-').unwrap_or(text);
            !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) && text.parse::<i64>() == Ok(default)
        }
        Rule::Float { default } => text.parse::<f64>() == Ok(default),
        Rule::Enum { same, .. } => same.contains(&text),
    }
}

/// Classify `pairs` against `knobs`.  Pure: no environment, no I/O.
pub fn classify_with(knobs: &[&'static Knob], pairs: &[(OsString, OsString)]) -> Observation {
    let mut obs = Observation::default();
    let mut rows: Vec<(Vec<u8>, &'static Knob, Vec<u8>)> = Vec::new();
    let mut unknown: Vec<(Vec<u8>, bool)> = Vec::new();
    for (name, value) in pairs {
        let nb = name.as_bytes().to_vec();
        if !nb.starts_with(b"TENYAK_") {
            continue;
        }
        match knobs.iter().find(|k| k.name.as_bytes() == nb.as_slice()) {
            Some(k) => {
                rows.retain(|(n, _, _)| n != &nb);
                rows.push((nb, k, value.as_bytes().to_vec()));
            }
            None => {
                let secret = looks_secret(&String::from_utf8_lossy(&nb));
                unknown.retain(|(n, _)| n != &nb);
                unknown.push((nb, secret));
            }
        }
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0));
    unknown.sort_by(|a, b| a.0.cmp(&b.0));
    for (_, knob, raw) in rows {
        if !knob.scope.is_runtime() {
            // build and launcher names are recognised, never listed as runtime settings
            if knob.source != Source::Env {
                obs.warnings.push(Warning::NoRuntimeEffect(knob));
            }
            continue;
        }
        if knob.source != Source::Env {
            obs.warnings.push(Warning::NoRuntimeEffect(knob));
            continue;
        }
        if is_default(knob, &raw) {
            continue;
        }
        if knob.secret {
            obs.secrets += 1;
        } else {
            obs.overrides.push(Override { knob, raw });
        }
    }
    for (name, secret) in unknown {
        obs.warnings.push(if secret { Warning::UnknownSecret } else { Warning::Unknown(escape(&name)) });
    }
    obs
}

/// Classify `pairs` against the registry.
pub fn classify(pairs: &[(OsString, OsString)]) -> Observation {
    classify_with(&KNOBS.iter().collect::<Vec<_>>(), pairs)
}

static SNAPSHOT: OnceLock<Observation> = OnceLock::new();

/// The process's own environment, classified once.  Every later caller sees
/// the same snapshot, so a binary that rewrites its own environment afterwards
/// (`visionfwd`, `gdncheck`, `tenyak-hold`) still reports what it started with.
pub fn observe() -> &'static Observation {
    SNAPSHOT.get_or_init(|| classify(&std::env::vars_os().collect::<Vec<_>>()))
}

/// The startup banner and warnings, on stderr, best effort, at most once per
/// process.  Never touches stdout, an exit status or a reader.
pub fn scan() {
    let mut err = std::io::stderr();
    scan_to(&mut err);
}

/// [`scan`] into `w`; `true` when this call emitted, `false` when another
/// already did.  One banner line plus one line per warning.
pub fn scan_to(w: &mut dyn Write) -> bool {
    static ONCE: std::sync::Once = std::sync::Once::new();
    let mut emitted = false;
    ONCE.call_once(|| {
        emitted = true;
        let obs = observe();
        let _ = writeln!(w, "{}", obs.banner());
        for line in obs.warning_lines() {
            let _ = writeln!(w, "{line}");
        }
        let _ = w.flush();
    });
    emitted
}

/// Every non-secret, non-default runtime knob this process started with, sorted
/// by name (#93's provenance).  Silent, and free of redaction markers: a
/// secret is simply absent.
pub fn resolved() -> Vec<(&'static str, String)> {
    observe().resolved()
}
