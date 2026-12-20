//! The registry's own tests: completeness against the tree, freshness of the
//! two generated files, and the classifier's behaviour on injected inputs.
//!
//! No test here mutates the process environment (the snapshot is global and
//! the tests run in parallel): every classification is fed explicit pairs.

use super::*;
use crate::render::{self, Group};
use std::collections::BTreeSet;
use std::os::unix::ffi::OsStringExt;
use std::path::{Path, PathBuf};

fn root() -> PathBuf {
    render::repo_root()
}

// Every synthetic name in this file is assembled from fragments: `registry_complete` scans
// `crates/` for `TENYAK_[A-Z0-9_]+` tokens, and this file is part of the tree it scans.
const FAKE: &str = concat!("TENYAK_", "FAKE");
const TYPO: &str = concat!("TENYAK_", "CODDED");
const EXTRA_TOKEN: &str = concat!("TENYAK_", "EXTRA_TOKEN");
const OTHER: &str = concat!("TENYAK_", "OTHER");
const MANIFEST: &str = concat!("TENYAK_", "MANIFEST");

fn synth(suffix: &str) -> &'static str {
    Box::leak(format!("{}{suffix}", concat!("TENYAK_", "SYNTH_")).into_boxed_str())
}

// ---- the collector -----------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Mention {
    pub name: String,
    pub path: String,
    pub line: usize,
}

const TEXT_EXTS: [&str; 14] =
    ["rs", "toml", "md", "cu", "cuh", "h", "hpp", "c", "cc", "cpp", "py", "sh", "bash", "txt"];

/// Which roots scan extensionless executables (`tools/`).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Root {
    Crates,
    Kernels,
    Tools,
    Docs,
}

fn wanted(path: &Path, root: Root) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if name.starts_with('.') {
        return false;
    }
    match path.extension().and_then(|e| e.to_str()) {
        Some(ext) => TEXT_EXTS.contains(&ext),
        None => root == Root::Tools,
    }
}

/// Every text file under `rel`, as `(relative path, text)`, sorted.  Only
/// `tools/` has extensionless executables to read.
fn text_files(base: &Path, rel: &str) -> Vec<(String, String)> {
    let root = if rel == "tools" { Root::Tools } else { Root::Docs };
    let mut out: Vec<(String, String)> = Vec::new();
    let mut stack = vec![base.join(rel)];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let p = e.path();
            let Ok(md) = std::fs::symlink_metadata(&p) else { continue };
            if md.file_type().is_symlink() {
                continue;
            }
            if md.is_dir() {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name == "target" || name == ".git" {
                    continue;
                }
                stack.push(p);
            } else if md.is_file() && wanted(&p, root) {
                if let Ok(text) = std::fs::read_to_string(&p) {
                    let relp = p.strip_prefix(base).unwrap_or(&p).to_string_lossy().replace('\\', "/");
                    out.push((relp, text));
                }
            }
        }
    }
    out.sort();
    out
}

fn looks_binary(bytes: &[u8]) -> bool {
    bytes[..bytes.len().min(8192)].contains(&0)
}

fn scan_bytes(bytes: &[u8], rel: &str, out: &mut Vec<Mention>) {
    let mut i = 0;
    let mut line = 1;
    while i < bytes.len() {
        if bytes[i] == b'\n' {
            line += 1;
        }
        if bytes[i..].starts_with(b"TENYAK_") {
            let start = i + 7;
            let mut j = start;
            while j < bytes.len() && (bytes[j].is_ascii_uppercase() || bytes[j].is_ascii_digit() || bytes[j] == b'_') {
                j += 1;
            }
            if j > start {
                out.push(Mention {
                    name: String::from_utf8_lossy(&bytes[i..j]).into_owned(),
                    path: rel.to_string(),
                    line,
                });
            }
            i = j.max(i + 1);
        } else {
            i += 1;
        }
    }
}

/// Every `TENYAK_[A-Z0-9_]+` token of one file.  `Err` when it cannot be read.
pub fn collect_file(base: &Path, rel: &str, out: &mut Vec<Mention>) -> Result<usize, String> {
    let path = base.join(rel);
    let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    if looks_binary(&bytes) {
        return Ok(0);
    }
    let before = out.len();
    scan_bytes(&bytes, rel, out);
    Ok(out.len() - before)
}

/// Every token under `rel`, recursively: regular files only (a symlink is
/// skipped, so a linked `models/` or `target/` is never walked), sorted.
pub fn collect_dir(base: &Path, rel: &str, root: Root, out: &mut Vec<Mention>) -> Result<usize, String> {
    let dir = base.join(rel);
    let mut entries: Vec<PathBuf> = Vec::new();
    let mut stack = vec![dir.clone()];
    while let Some(d) = stack.pop() {
        let rd = std::fs::read_dir(&d).map_err(|e| format!("{}: {e}", d.display()))?;
        for e in rd {
            let e = e.map_err(|x| format!("{}: {x}", d.display()))?;
            let p = e.path();
            let md = std::fs::symlink_metadata(&p).map_err(|x| format!("{}: {x}", p.display()))?;
            if md.file_type().is_symlink() {
                continue;
            }
            if md.is_dir() {
                let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
                if name == "target" || name == ".git" {
                    continue;
                }
                stack.push(p);
            } else if md.is_file() {
                entries.push(p);
            }
        }
    }
    entries.sort();
    let before = out.len();
    for p in entries {
        if !wanted(&p, root) {
            continue;
        }
        let relp = p.strip_prefix(base).unwrap_or(&p).to_string_lossy().replace('\\', "/");
        collect_file(base, &relp, out)?;
    }
    Ok(out.len() - before)
}

/// The four roots the registry must cover: `crates/`, `kernels/`, `tools/`
/// and `bench/models.toml` (the manifest landed with #94, so it is not
/// optional).  `Err` on a missing root, an unreadable file or an empty scan.
pub fn mentions(base: &Path) -> Result<Vec<Mention>, String> {
    let mut out = Vec::new();
    for (rel, kind) in [("crates", Root::Crates), ("kernels", Root::Kernels), ("tools", Root::Tools)] {
        let n = collect_dir(base, rel, kind, &mut out)?;
        if n == 0 {
            return Err(format!("{rel}/: no TENYAK_* token found; the scan is not looking at the tree"));
        }
    }
    let n = collect_file(base, "bench/models.toml", &mut out)?;
    if n == 0 {
        return Err("bench/models.toml: no TENYAK_* token found".to_string());
    }
    out.sort();
    out.dedup();
    Ok(out)
}

fn missing(mentions: &[Mention]) -> Vec<String> {
    let known: BTreeSet<&str> = KNOBS.iter().map(|k| k.name).collect();
    let mut out: Vec<String> = mentions
        .iter()
        .filter(|m| !known.contains(m.name.as_str()))
        .map(|m| format!("{} ({}:{})", m.name, m.path, m.line))
        .collect();
    out.sort();
    out.dedup();
    out
}

// ---- completeness ------------------------------------------------------

#[test]
fn registry_is_valid() {
    if let Err(bad) = validate() {
        panic!("the registry is invalid:\n{}", bad.join("\n"));
    }
}

#[test]
fn registry_complete() {
    let all = mentions(&root()).unwrap_or_else(|e| panic!("scan failed: {e}"));
    let missing = missing(&all);
    assert!(missing.is_empty(), "unregistered TENYAK_* name(s):\n{}", missing.join("\n"));
}

#[test]
fn registry_rows_are_referenced() {
    // The reverse direction: a row nobody mentions any more is an obsolete row
    // (its own sources are not evidence).
    let mut all = Vec::new();
    for (rel, kind) in [("crates", Root::Crates), ("kernels", Root::Kernels), ("tools", Root::Tools)] {
        collect_dir(&root(), rel, kind, &mut all).expect("scan");
    }
    collect_file(&root(), "bench/models.toml", &mut all).expect("scan");
    let seen: BTreeSet<&str> = all
        .iter()
        .filter(|m| !m.path.starts_with("crates/tenyak-knobs/"))
        .map(|m| m.name.as_str())
        .collect();
    let orphans: Vec<&str> = KNOBS
        .iter()
        .map(|k| k.name)
        .filter(|n| !seen.contains(n))
        .collect();
    assert!(orphans.is_empty(), "registered but mentioned nowhere outside the registry: {orphans:?}");
}

#[test]
fn collector_sees_a_fake_cuda_reader() {
    // The same collector, on a fixture root: the literals are assembled from
    // fragments so this test source stays clean for the real scan.
    let base = std::env::temp_dir().join(format!("tenyak-knobs-fixture-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("kernels")).unwrap();
    std::fs::create_dir_all(base.join("tools")).unwrap();
    std::fs::create_dir_all(base.join("crates/demo/src")).unwrap();
    let fake = format!("getenv(\"{}{}\");\n", "TENYAK_", "FAKE");
    std::fs::write(base.join("kernels/fake.cu"), &fake).unwrap();
    // a header, a build script, a helper and two tokens on one line
    let two = format!("// {}{} and {}{}\n", "TENYAK_", "HDR", "TENYAK_", "TWO");
    std::fs::write(base.join("kernels/fake.cuh"), &two).unwrap();
    std::fs::write(base.join("crates/demo/src/build.rs"), format!("env::var(\"{}{}\");\n", "TENYAK_", "BUILDSCRIPT")).unwrap();
    std::fs::write(base.join("crates/demo/src/helper.rs"), format!("// {}{}\n", "TENYAK_", "HELPER")).unwrap();
    std::fs::write(base.join("tools/launcher"), format!("export {}{}=1\n", "TENYAK_", "LAUNCHER")).unwrap();
    // a binary and a generated policy are not evidence
    std::fs::write(base.join("kernels/blob.cu"), [0u8, 1, 2, 3]).unwrap();
    std::fs::write(base.join("tools/knob-policy.json"), format!("{{\"secret\": [\"{}{}\"]}}", "TENYAK_", "FAKE")).unwrap();
    // the manifest is a root of its own: an unregistered name in it is missing too
    std::fs::create_dir_all(base.join("bench")).unwrap();
    std::fs::write(base.join("bench/models.toml"), format!("env = {{ {MANIFEST} = \"x\" }}\n")).unwrap();

    let mut out = Vec::new();
    for (rel, kind) in [("crates", Root::Crates), ("kernels", Root::Kernels), ("tools", Root::Tools)] {
        collect_dir(&base, rel, kind, &mut out).unwrap();
    }
    let names: BTreeSet<String> = out.iter().map(|m| m.name.clone()).collect();
    let want: BTreeSet<String> =
        ["FAKE", "HDR", "TWO", "BUILDSCRIPT", "HELPER", "LAUNCHER"].iter().map(|s| format!("TENYAK_{s}")).collect();
    assert_eq!(names, want, "collected {out:?}");
    // the fake reader's token is exactly what the real test would report
    let all = mentions(&base).unwrap_or_else(|e| panic!("{e}"));
    let miss = missing(&all);
    assert_eq!(miss.len(), 7, "{miss:?}");
    assert!(miss.iter().any(|m| m.starts_with(&format!("{FAKE} (kernels/fake.cu:1)"))), "{miss:?}");
    // all four roots: the manifest's own unregistered token is reported with its path
    assert!(miss.iter().any(|m| m.starts_with(&format!("{MANIFEST} (bench/models.toml:1)"))), "{miss:?}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn collector_refuses_a_missing_root() {
    let base = std::env::temp_dir().join(format!("tenyak-knobs-empty-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&base);
    std::fs::create_dir_all(base.join("crates")).unwrap();
    let err = mentions(&base).unwrap_err();
    assert!(err.contains("no TENYAK_* token"), "{err}");
    let _ = std::fs::remove_dir_all(&base);
}

#[test]
fn every_binary_scans() {
    // One banner per process: every check and bench binary, the model tools
    // and the server call scan(); the pure helper does not.
    let mut bins: Vec<PathBuf> = Vec::new();
    for crate_dir in std::fs::read_dir(root().join("crates")).unwrap() {
        let dir = crate_dir.unwrap().path().join("src/bin");
        if let Ok(rd) = std::fs::read_dir(&dir) {
            for f in rd {
                let p = f.unwrap().path();
                if p.extension().and_then(|e| e.to_str()) == Some("rs") {
                    bins.push(p);
                }
            }
        }
    }
    bins.sort();
    assert!(bins.len() >= 58, "only {} binaries found", bins.len());
    let exempt = ["mktinytok.rs"];
    let mut missing_bins = Vec::new();
    for b in &bins {
        let name = b.file_name().unwrap().to_string_lossy().to_string();
        if exempt.contains(&name.as_str()) {
            continue;
        }
        let text = std::fs::read_to_string(b).unwrap();
        if !text.contains("knobs::scan()") {
            missing_bins.push(name);
        }
    }
    assert!(missing_bins.is_empty(), "no knobs::scan() in {missing_bins:?}");
    // the engine's own constructor snapshots too
    let fwd = std::fs::read_to_string(root().join("crates/tenyak-engine/src/forward.rs")).unwrap();
    assert!(fwd.contains("knobs::scan()"), "Engine::build must snapshot the environment");
}

// ---- the generated files ------------------------------------------------

#[test]
fn config_is_current() {
    let path = root().join(render::CONFIG_PATH);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let fresh = render::render_config_md(&text).unwrap_or_else(|e| panic!("{e}"));
    assert!(
        fresh == text,
        "docs/CONFIG.md is stale: regenerate with `{}`",
        render::REGEN
    );
}

#[test]
fn policy_is_current() {
    let path = root().join(render::POLICY_PATH);
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert!(
        text == render::policy_json(),
        "tools/knob-policy.json is stale: regenerate with `{}`",
        render::REGEN
    );
}

#[test]
fn config_markers_are_unique_and_ordered() {
    let good = format!("intro\n\n{}\nbody\n{}\ntail\n", render::BEGIN, render::END);
    // bytes outside the markers survive
    let out = render::render_config_md(&good).unwrap();
    assert!(out.starts_with("intro\n\n"));
    assert!(out.ends_with("tail\n"));
    assert_eq!(out.matches(render::BEGIN).count(), 1);
    assert_eq!(out.matches(render::END).count(), 1);
    for bad in [
        format!("intro\n{}\nbody\n", render::BEGIN),
        format!("intro\nbody\n{}\n", render::END),
        format!("{}\na\n{}\nb\n{}\n", render::BEGIN, render::END, render::BEGIN),
        format!("{}\na\n{}\nb\n{}\n", render::BEGIN, render::END, render::END),
        format!("{}\na\n{}\n", render::END, render::BEGIN),
    ] {
        assert!(render::render_config_md(&bad).is_err(), "accepted {bad:?}");
    }
}

#[test]
fn config_renders_every_row_once() {
    let region = render::config_region();
    let mut seen = BTreeSet::new();
    for line in region.lines() {
        if !line.starts_with("| `TENYAK_") {
            continue;
        }
        // 8 columns: 9 unescaped pipes
        let cells = line.split('|').count() - 1;
        let unescaped = line.matches("|").count() - line.matches("\\|").count();
        assert_eq!(unescaped, 9, "row has {unescaped} unescaped pipes ({cells} cells): {line}");
        let name = line.split('`').nth(1).unwrap();
        assert!(seen.insert(name.to_string()), "{name} rendered twice");
    }
    assert_eq!(seen.len(), KNOBS.len(), "rendered {} of {} rows", seen.len(), KNOBS.len());
    // the two anchors the reference has always had
    assert!(region.contains("\n## Environment\n"));
    assert!(region.contains("\n## Engine tuning and debugging\n"));
    // representative rows of both numerics verdicts, and the column that carries them
    for (name, want) in [
        ("TENYAK_CHECK", true),
        ("TENYAK_LT_TUNE", true),
        ("TENYAK_CODED", true),
        ("TENYAK_DEBUG", false),
        ("TENYAK_SPEC_MTP_K", false),
    ] {
        let k = find(name).unwrap_or_else(|| panic!("{name} is registered"));
        assert_eq!(k.affects_numerics, want, "{name}");
        let line = region.lines().find(|l| l.starts_with(&format!("| `{name}`"))).expect("row");
        assert!(line.ends_with(if want { "| yes |" } else { "| no |" }), "{line}");
    }
    assert!(KNOBS.iter().any(|k| k.affects_numerics) && KNOBS.iter().any(|k| !k.affects_numerics));
}

#[test]
fn every_row_has_exactly_one_group() {
    let mut total = 0;
    for g in Group::ALL {
        total += render::rows_of(g).len();
    }
    assert_eq!(total, KNOBS.len());
    for k in KNOBS.iter() {
        let g = render::group_of(k);
        assert!(render::rows_of(g).iter().any(|r| r.name == k.name), "{} is in no group", k.name);
    }
}

#[test]
fn secret_rows_publish_no_value() {
    let region = render::config_region();
    for k in KNOBS.iter().filter(|k| k.secret) {
        let line = region.lines().find(|l| l.starts_with(&format!("| `{}`", k.name))).expect("row");
        assert!(line.contains("| `<redacted>` |"), "{line}");
    }
    assert!(KNOBS.iter().any(|k| k.secret), "the registry must have a secret row to test");
}

#[test]
fn policy_projection_is_minimal() {
    let json = render::policy_json();
    for needle in [
        "\"schema\": 1",
        "\"launcher\": [\"TENYAK_COLD_INNER\", \"TENYAK_GATE_INNER\", \"TENYAK_GPU_LEASE\"]",
        "\"own_kernels\": \"TENYAK_KERNEL_DIR\"",
        "\"dropped\": [\"TENYAK_HOLD\"]",
        "\"secret\": [\"TENYAK_API_KEY\"]",
        "\"earliest_expiry\": null",
    ] {
        assert!(json.contains(needle), "missing {needle} in\n{json}");
    }
    // no inventory, no values, no docs: every name in it is one the gate needs
    let names = json.matches("TENYAK_").count();
    assert_eq!(names, 6, "{json}");
}

// ---- expiry -------------------------------------------------------------

#[test]
fn expiry_is_numeric() {
    assert!(!Expiry::Stable.is_expired((9, 9, 9)));
    assert!(!Expiry::Release(0, 10, 0).is_expired((0, 9, 0)));
    assert!(!Expiry::Release(0, 10, 0).is_expired((0, 9, 99)));
    assert!(Expiry::Release(0, 10, 0).is_expired((0, 10, 0)));
    assert!(Expiry::Release(0, 10, 0).is_expired((0, 11, 0)));
    assert!(Expiry::Release(0, 10, 0).is_expired((1, 0, 0)));
    assert_eq!(parse_version_for_test("0.9.0"), Some((0, 9, 0)));
    assert_eq!(parse_version_for_test("0.10.0"), Some((0, 10, 0)));
    assert_eq!(parse_version_for_test("1.2"), None);
    assert_eq!(parse_version_for_test("x.y.z"), None);
}

fn parse_version_for_test(s: &str) -> Option<(u16, u16, u16)> {
    render::parse_version(s)
}

#[test]
fn engine_version_is_the_authority() {
    let v = render::engine_version(&root()).expect("crates/tenyak-engine/Cargo.toml");
    assert!(validate_expiry(v).is_ok(), "{}", validate_expiry(v).unwrap_err());
    // no row expires at 0.10.0 or later: the registry is all permanent
    for at in [(0, 10, 0), (0, 11, 0), (1, 0, 0)] {
        assert!(validate_expiry(at).is_ok(), "{at:?}: {}", validate_expiry(at).unwrap_err());
        assert!(expired(at).is_empty(), "{at:?}");
    }
    // the six swept tunables and the permanent config stay
    for name in ["TENYAK_SPEC_COST", "TENYAK_SPEC_CALIB", "TENYAK_SPEC_MTP_K", "TENYAK_SPEC_ROWS",
                 "TENYAK_DF_TAU", "TENYAK_DSPARK_TAU", "TENYAK_LT_TUNE", "TENYAK_LT_CACHE",
                 "TENYAK_API_KEY", "TENYAK_CODED", "TENYAK_NVCC_JOBS", "TENYAK_GATE_INNER",
                 "TENYAK_DFLASH_FP8", "TENYAK_LOOKUP"] {
        let k = find(name).unwrap_or_else(|| panic!("{name} must stay registered"));
        assert_eq!(k.expires, Expiry::Stable, "{name} must not expire");
    }
    let lookup = find("TENYAK_LOOKUP").expect("TENYAK_LOOKUP is registered");
    assert_eq!(lookup.expires, Expiry::Stable);
    assert_eq!((lookup.class, lookup.scope, lookup.owner), (Class::Config, Scope::Engine, Owner::EngineScheduler));
    assert!(!lookup.experimental && lookup.tracking.is_empty());
    assert!(lookup.doc.contains("Opt-in") && lookup.doc.contains("NemoChonk MTP"), "{}", lookup.doc);
    for k in KNOBS {
        assert_eq!(k.expires, Expiry::Stable, "{}", k.name);
    }
}

#[test]
fn an_expired_synthetic_row_is_still_caught() {
    let mut row = synthetic(synth("EXP"));
    row.expires = Expiry::Release(0, 10, 0);
    let row: &'static Knob = Box::leak(Box::new(row));
    assert!(validate_expiry_of(&[row], (0, 9, 99)).is_ok());
    let err = validate_expiry_of(&[row], (0, 10, 0)).unwrap_err();
    assert!(err.contains("1 knob(s) expired at 0.10.0"), "{err}");
    assert!(err.contains(row.name), "{err}");
    assert!(err.contains("owner engine/core"), "{err}");
    assert!(validate_expiry_of(&[row], (1, 0, 0)).is_err());
    let json = render::policy_json_of(&[row]);
    assert!(json.contains("\"earliest_expiry\": {\"release\": [0, 10, 0]"), "{json}");
    assert!(json.contains(&format!("\"name\": \"{}\"", row.name)), "{json}");
}

#[test]
fn the_six_swept_rows_are_the_only_tunables() {
    let swept: Vec<&Knob> = KNOBS.iter().filter(|k| k.class == Class::Swept).collect();
    assert_eq!(
        swept.iter().map(|k| k.name).collect::<Vec<_>>(),
        ["TENYAK_DF_TAU", "TENYAK_DSPARK_TAU", "TENYAK_SPEC_CALIB", "TENYAK_SPEC_COST",
         "TENYAK_SPEC_MTP_K", "TENYAK_SPEC_ROWS"]
    );
    for k in swept {
        assert_eq!((k.scope, k.owner, k.expires), (Scope::Engine, Owner::EngineScheduler, Expiry::Stable), "{}", k.name);
    }
    assert!(!KNOBS.iter().any(|k| matches!(k.class, Class::Delete | Class::Threshold | Class::Selector)));
}

fn synthetic(name: &'static str) -> Knob {
    Knob {
        name,
        kind: Kind::Switch,
        default: "off",
        rule: Rule::Eq(&["1"]),
        class: Class::Config,
        scope: Scope::Engine,
        source: Source::Env,
        doc: "a synthetic row",
        values: "",
        owner: Owner::EngineCore,
        expires: Expiry::Stable,
        affects_numerics: false,
        secret: false,
        experimental: false,
        gate: Gate::None,
        tracking: "",
    }
}

#[test]
fn validate_rejects_broken_tables() {
    let ok = synthetic(synth("A"));
    assert!(validate_rows(&[ok]).is_err(), "a table without the gate's own kernel directory is invalid");

    let mut dup = [synthetic(synth("A")), synthetic(synth("A"))];
    let err = validate_rows(&dup).unwrap_err().join("\n");
    assert!(err.contains("duplicate row"), "{err}");

    dup[1].name = synth("0");
    let err = validate_rows(&dup).unwrap_err().join("\n");
    assert!(err.contains("not sorted"), "{err}");

    let mut blank = synthetic(synth("B"));
    blank.doc = "  ";
    assert!(validate_rows(&[blank]).unwrap_err().join("\n").contains("blank doc"));

    let mut noowner_default = synthetic(synth("C"));
    noowner_default.default = "";
    assert!(validate_rows(&[noowner_default]).unwrap_err().join("\n").contains("blank default"));

    let bad_name = synthetic("TENYAK_synth");
    assert!(validate_rows(&[bad_name]).unwrap_err().join("\n").contains("malformed name"));
    let mut secret = synthetic(synth("D"));
    secret.secret = true;
    assert!(validate_rows(&[secret]).unwrap_err().join("\n").contains("publishable"));

    let mut experiment = synthetic(synth("E"));
    experiment.experimental = true;
    assert!(validate_rows(&[experiment]).unwrap_err().join("\n").contains("finite release"));

    let mut temporary = synthetic(synth("F"));
    temporary.expires = Expiry::Release(0, 10, 0);
    assert!(validate_rows(&[temporary]).unwrap_err().join("\n").contains("must name the issue"));

    let mut define = synthetic(synth("G"));
    define.source = Source::Define;
    assert!(validate_rows(&[define]).unwrap_err().join("\n").contains("build scope"));

    let mut historical = synthetic(synth("H"));
    historical.source = Source::Historical;
    assert!(validate_rows(&[historical]).unwrap_err().join("\n").contains("class internal"));

    let mut launcher = synthetic(synth("I"));
    launcher.scope = Scope::Launcher;
    assert!(validate_rows(&[launcher]).unwrap_err().join("\n").contains("class internal"));

    let mut gate = synthetic(synth("J"));
    gate.gate = Gate::OwnKernels;
    assert!(validate_rows(&[gate]).unwrap_err().join("\n").contains("own kernel directory"));

    let mut enum_row = synthetic(synth("K"));
    enum_row.rule = Rule::Enum { same: &["nope"], values: &["yes"] };
    assert!(validate_rows(&[enum_row]).unwrap_err().join("\n").contains("not an accepted value"));
}

// ---- the classifier ------------------------------------------------------

fn pairs(items: &[(&str, &str)]) -> Vec<(OsString, OsString)> {
    items.iter().map(|(k, v)| (OsString::from(*k), OsString::from(*v))).collect()
}

fn names(obs: &Observation) -> Vec<&'static str> {
    obs.overrides.iter().map(|o| o.name()).collect()
}

#[test]
fn empty_environment_is_the_default_banner() {
    let obs = classify(&pairs(&[("PATH", "/bin"), ("TENYAK", "x")]));
    assert!(obs.overrides.is_empty() && obs.secrets == 0 && obs.warnings.is_empty());
    assert_eq!(obs.banner(), "[knobs] (defaults)");
    assert!(obs.resolved().is_empty());
}

#[test]
fn explicit_overrides_are_listed_in_name_order() {
    let obs = classify(&pairs(&[
        ("TENYAK_SPEC_MTP_K", "0"),
        ("TENYAK_CODED", "0"),
        ("TENYAK_WARM", "1"),          // the default
        ("TENYAK_SPEC_MTP_K", "0"),    // a duplicate pair: the last one wins
    ]));
    assert_eq!(names(&obs), ["TENYAK_CODED", "TENYAK_SPEC_MTP_K"]);
    assert_eq!(obs.banner(), "[knobs] TENYAK_CODED=0 TENYAK_SPEC_MTP_K=0");
    assert_eq!(obs.resolved(), vec![("TENYAK_CODED", "0".to_string()), ("TENYAK_SPEC_MTP_K", "0".to_string())]);
}

#[test]
fn defaults_are_compared_by_the_read_rule() {
    // an explicit value that reads as the default is not an override
    for (k, v) in [
        ("TENYAK_WARM", "1"),
        ("TENYAK_DECODE_STEPS", "2"),
        ("TENYAK_DECODE_STEPS", "02"),   // an equal number
        ("TENYAK_DF_TAU", "0.30"),        // an equal float
        ("TENYAK_CODED", "1"),            // an enum value that reads as the default
        ("TENYAK_DFLASH_FP8", "0"),       // `== "1"` is off, and off is the default
        ("TENYAK_SPEC_MULTI", "1"),       // `!= "0"` is on, and on is the default
        ("TENYAK_SPEC_ROWS", "016"),      // an equal integer
        ("TENYAK_LT_TUNE", "1"),          // `e[0] == '0'` is off, and on is the default
        ("TENYAK_LT_TUNE", "abc"),        // not starting with `0`: still on
    ] {
        let obs = classify(&pairs(&[(k, v)]));
        assert!(obs.overrides.is_empty(), "{k}={v} should be the default, got {obs:?}");
    }
    // and the other side of each rule is an override
    for (k, v) in [
        ("TENYAK_WARM", "0"),
        ("TENYAK_DECODE_STEPS", "3"),
        ("TENYAK_SPEC_MTP_K", "2"),       // the default at <= 2 streams, but it depends on the stream count
        ("TENYAK_DF_TAU", "0.31"),
        ("TENYAK_CODED", "0"),
        ("TENYAK_DFLASH_FP8", "1"),
        ("TENYAK_SPEC_MULTI", "0"),
        ("TENYAK_LT_TUNE", "01"),         // a leading zero is off, whatever it parses to
        ("TENYAK_SPEC_ROWS", "+16"),      // a `+` sign is never provably the default
    ] {
        let obs = classify(&pairs(&[(k, v)]));
        assert_eq!(names(&obs), [k], "{k}={v} should be an override");
    }
    // a default-off switch read as `v != "0"`: `0` is the default, `1` an override
    // that the banner and #93's provenance must both see
    let k = "TENYAK_LOOKUP";
    let off = classify(&pairs(&[(k, "0")]));
    assert!(off.overrides.is_empty() && off.resolved().is_empty(), "{k}=0 is the default, got {off:?}");
    assert_eq!(off.banner(), "[knobs] (defaults)");
    let on = classify(&pairs(&[(k, "1")]));
    assert_eq!(names(&on), [k], "{k}=1 must be an override");
    assert_eq!(on.banner(), format!("[knobs] {k}=1"));
    assert_eq!(on.resolved(), vec![(k, "1".to_string())], "{k}=1 must reach provenance");
}

#[test]
fn presence_and_empty_values() {
    // a namespace entry is listed whatever it holds, `0` included
    let obs = classify(&pairs(&[(DBG, "trace,slice-log"), (CHK, "max-layers=0")]));
    assert_eq!(names(&obs), [CHK, DBG]);
    assert!(obs.ns.flag(Ns::Debug, "trace") && obs.ns.flag(Ns::Debug, "slice-log"));
    assert_eq!(obs.ns.value(Ns::Check, "max-layers"), Some("0"));
    // an empty value is an override, except where the reader filters it out
    let obs = classify(&pairs(&[("TENYAK_CACHE_DIR", ""), ("TENYAK_LT_CACHE", ""), ("TENYAK_API_KEY", "")]));
    assert_eq!(names(&obs), ["TENYAK_LT_CACHE"]);
    assert_eq!(obs.secrets, 0, "an empty API key is ignored by the server");
}

#[test]
fn per_model_and_automatic_defaults_are_always_overrides() {
    for k in ["TENYAK_SPEC_COST", "TENYAK_SPEC_MTP_K"] {
        let obs = classify(&pairs(&[(k, "1")]));
        assert_eq!(names(&obs), [k], "{k} has no fixed default");
    }
}

#[test]
fn masks_and_malformed_values_are_listed() {
    let obs = classify(&pairs(&[(DBG, "pdl=0"), ("TENYAK_DECODE_STEPS", "abc"), ("TENYAK_SPEC_ROWS", "0")]));
    assert_eq!(names(&obs), [DBG, "TENYAK_DECODE_STEPS", "TENYAK_SPEC_ROWS"]);
    assert_eq!(obs.overrides[1].display(), "abc");
}

#[test]
fn unknown_names_warn_without_their_value() {
    let obs = classify(&pairs(&[(TYPO, "0"), (EXTRA_TOKEN, "hunter2"), ("PATH", "/bin")]));
    assert!(obs.overrides.is_empty());
    assert_eq!(obs.warnings, vec![Warning::Unknown(TYPO.to_string()), Warning::UnknownSecret]);
    let lines = obs.warning_lines();
    assert_eq!(lines.len(), 2);
    assert!(lines[0].contains(TYPO) && !lines[0].contains('0'));
    assert!(!lines[1].contains(EXTRA_TOKEN) && !lines[1].contains("hunter2"));
    assert!(lines.iter().all(|l| l.starts_with("[knobs] warning: ")));
}

#[test]
fn define_and_historical_names_warn_and_build_names_do_not() {
    let obs = classify(&pairs(&[
        ("TENYAK_KVQ_FAULT", "1"),
        ("TENYAK_MOE_PIPE_BM", "64"),
        ("TENYAK_NVCC_JOBS", "4"),
        ("TENYAK_KERNEL_DIR", "/somewhere"),
        ("TENYAK_GATE_INNER", "1"),
    ]));
    assert!(obs.overrides.is_empty() && obs.secrets == 0);
    assert_eq!(obs.warnings.len(), 2);
    let lines = obs.warning_lines().join("\n");
    assert!(lines.contains("TENYAK_KVQ_FAULT") && lines.contains("TENYAK_MOE_PIPE_BM"), "{lines}");
    assert!(!lines.contains("TENYAK_NVCC_JOBS") && !lines.contains("TENYAK_KERNEL_DIR"), "{lines}");
    assert_eq!(obs.banner(), "[knobs] (defaults)");
}

#[test]
fn values_are_escaped_and_never_lost() {
    let obs = classify(&pairs(&[("TENYAK_LT_CACHE", "a b=c\nd\"e\\f\u{1}"), (DBG, "dump-dir=x y")]));
    let banner = obs.banner();
    assert_eq!(banner.lines().count(), 1, "{banner:?}");
    assert!(banner.contains("TENYAK_LT_CACHE=a\\x20b\\x3dc\\x0ad\\x22e\\\\f\\x01"), "{banner}");
    assert!(banner.contains("TENYAK_DEBUG=dump-dir\\x3dx\\x20y"), "{banner}");
}

#[test]
fn non_utf8_values_are_listed_not_dropped() {
    let bad = OsString::from_vec(vec![b'0', 0xff, b'x']);
    let obs = classify(&[(OsString::from("TENYAK_SPEC_MTP_K"), bad)]);
    assert_eq!(names(&obs), ["TENYAK_SPEC_MTP_K"]);
    assert_eq!(obs.overrides[0].display(), "0\\xffx");
}

#[test]
fn secrets_are_anonymous_everywhere() {
    let obs = classify(&pairs(&[("TENYAK_API_KEY", "s3cret-value"), ("TENYAK_CODED", "0")]));
    assert_eq!(obs.secrets, 1);
    assert_eq!(names(&obs), ["TENYAK_CODED"]);
    assert_eq!(obs.banner(), "[knobs] TENYAK_CODED=0 secret=<redacted>");
    assert!(!obs.banner().contains("API_KEY") && !obs.banner().contains("s3cret"));
    assert_eq!(obs.resolved(), vec![("TENYAK_CODED", "0".to_string())]);
    // two registered secrets stay two anonymous markers, deterministically ordered
    let api_key = find("TENYAK_API_KEY").expect("the registry's secret row");
    let mut second = synthetic(synth("PW2"));
    second.secret = true;
    second.default = REDACTED;
    second.rule = Rule::Path;
    let second: &'static Knob = Box::leak(Box::new(second));
    let two = [api_key, second];
    let obs = classify_with(&two, &pairs(&[(api_key.name, "a"), (second.name, "b")]));
    let obs2 = classify_with(&two, &pairs(&[(second.name, "b"), (api_key.name, "a")]));
    assert_eq!(obs.secrets, 2);
    assert_eq!(obs.banner(), "[knobs] secret=<redacted> secret#2=<redacted>");
    assert_eq!(obs.banner(), obs2.banner());
    assert!(obs.overrides.is_empty() && obs.resolved().is_empty());
    assert!(!obs.banner().contains("API_KEY") && !obs.banner().contains("PW2"), "{}", obs.banner());
    // an unregistered name is never counted as a secret
    assert_eq!(classify(&pairs(&[(OTHER, "b")])).secrets, 0);
}

#[test]
fn a_synthetic_secret_outside_the_fallback_regex_redacts_too() {
    // A registered secret whose name does not look like one still redacts in
    // every projection: the registry, not the regex, decides.
    let mut row = synthetic(synth("PW"));
    row.secret = true;
    row.default = REDACTED;
    row.rule = Rule::Path;
    let leaked: &'static Knob = Box::leak(Box::new(row));
    assert!(!looks_secret(leaked.name));
    let obs = classify_with(&[leaked], &pairs(&[(leaked.name, "hunter2")]));
    assert_eq!(obs.secrets, 1);
    assert!(obs.overrides.is_empty());
    assert_eq!(obs.banner(), "[knobs] secret=<redacted>");
    assert!(obs.resolved().is_empty());
    assert!(!obs.banner().contains("hunter2") && !obs.banner().contains("SYNTH_PW"));
    // and the generated reference and the gate projection publish no value for it
    let region = render::config_region_of(&[leaked]);
    assert!(region.contains("| `<redacted>` |"), "{region}");
    assert!(!region.contains("hunter2"));
    let policy = render::policy_json_of(&[leaked]);
    assert!(policy.contains(&format!("\"secret\": [\"{}\"]", leaked.name)), "{policy}");
    assert!(!policy.contains("hunter2"));
}

#[test]
fn double_scan_emits_once() {
    let mut first = Vec::new();
    assert!(scan_to(&mut first), "the first scan emits");
    let mut second = Vec::new();
    assert!(!scan_to(&mut second), "the second scan does not");
    assert!(second.is_empty());
    let text = String::from_utf8_lossy(&first).into_owned();
    let banners = text.lines().filter(|l| l.starts_with("[knobs] ") && !l.starts_with("[knobs] warning:")).count();
    assert_eq!(banners, 1, "{text}");
}

// ---- the two namespaces (#108) -------------------------------------------

// The namespace variables are assembled from fragments: the key scanner below
// reads `TENYAK_(DEBUG|CHECK)=<entries>` out of this very file.
const DBG: &str = concat!("TENYAK_", "DEBUG");
const CHK: &str = concat!("TENYAK_", "CHECK");

fn ns_resolve(items: &[(&str, &str)]) -> ns::Resolved {
    ns::resolve(&pairs(items))
}

fn synthetic_key(ns_: Ns, key: &'static str, value: keys::Value) -> &'static Key {
    Box::leak(Box::new(Key {
        ns: ns_,
        key,
        value,
        doc: "a synthetic key",
        owner: Owner::EngineCore,
        affects_numerics: false,
        tracking: "#108",
    }))
}

#[test]
fn ns_grammar() {
    // bare and valued entries, in order
    let ok = ns::parse(Ns::Debug, b"trace,profile,dump-dir=/tmp/x").expect("valid");
    assert_eq!(ok.len(), 3);
    assert_eq!(ok[0].key.key, "trace");
    assert_eq!(ok[0].value, None);
    assert_eq!(ok[2].key.key, "dump-dir");
    assert_eq!(ok[2].value.as_deref(), Some("/tmp/x"));
    // unset or empty means no entries
    assert!(ns::parse(Ns::Debug, b"").expect("empty is no entries").is_empty());
    // nothing is trimmed: a padded key is not a key
    assert!(ns::parse(Ns::Debug, b" trace").is_err());
    // an empty entry, a trailing comma
    for bad in ["trace,,profile", "trace,", ",trace"] {
        assert!(ns::parse(Ns::Debug, bad.as_bytes()).is_err(), "{bad}");
    }
    // `key=` with an empty value
    assert!(ns::parse(Ns::Check, b"max-layers=").is_err());
    assert!(ns::parse(Ns::Debug, b"trace=").is_err());
    // a duplicate key
    assert!(ns::parse(Ns::Debug, b"trace,trace").is_err());
    // non-UTF-8 text
    assert!(ns::parse(Ns::Debug, b"trace,\xff").is_err());
    assert!(ns::parse(Ns::Debug, b"dump-dir=/tmp/\xff").is_err());
    // ranges
    assert!(ns::parse(Ns::Check, b"poison=0").is_ok());
    assert!(ns::parse(Ns::Check, b"poison=255").is_ok());
    assert!(ns::parse(Ns::Check, b"poison=256").is_err());
    assert!(ns::parse(Ns::Check, b"max-layers=0").is_ok());
    assert!(ns::parse(Ns::Check, b"max-layers=-1").is_err());
    assert!(ns::parse(Ns::Check, b"max-layers=+3").is_err());
    // the C readers copy the value into `char b[32]`: a spelling longer than the
    // number itself would be truncated to a different value, so a multi-digit
    // leading zero is refused (`0` itself is fine)
    assert!(ns::parse(Ns::Check, b"poison=00").is_err());
    assert!(ns::parse(Ns::Check, b"max-layers=03").is_err());
    assert!(ns::parse(Ns::Check, b"qsa-selfcheck=0000000002").is_err());
    // the boundary: 10 digits is the longest value a key accepts, and one past it
    assert!(ns::parse(Ns::Check, b"qsa-selfcheck=2147483647").is_ok());
    assert!(ns::parse(Ns::Check, b"qsa-selfcheck=2147483648").is_err());
    assert!(ns::parse(Ns::Check, b"qsa-exactcheck-min-pos=2147483647").is_ok());
    assert!(ns::parse(Ns::Check, b"qsa-exactcheck-min-pos=99999999999").is_err());
    // the #107 ZeroOr shape: 0, or an integer in min..=max, no leading zero
    assert!(ns::parse(Ns::Check, b"moed-max-t=0").is_ok());
    assert!(ns::parse(Ns::Check, b"moed-max-t=16").is_ok());
    assert!(ns::parse(Ns::Check, b"moed-max-t=2147483647").is_ok());
    for bad in ["moed-max-t=1", "moed-max-t=15", "moed-max-t=016", "moed-max-t=2147483648"] {
        assert!(ns::parse(Ns::Check, bad.as_bytes()).is_err(), "{bad}");
    }
    let err = ns::parse(Ns::Check, b"moed-max-t=7").unwrap_err();
    assert_eq!(err[0], "TENYAK_CHECK: moed-max-t needs 0 or an integer >= 16, without a leading zero");
    // the two #107 keys with their own shapes
    assert!(ns::parse(Ns::Check, b"qsa-select=auto").is_ok());
    assert!(ns::parse(Ns::Check, b"qsa-select=legacy").is_ok());
    assert!(ns::parse(Ns::Check, b"qsa-select=force").is_ok());
    assert!(ns::parse(Ns::Check, b"qsa-select=bsearch").is_ok());
    assert!(ns::parse(Ns::Check, b"qsa-select").is_err());
    assert!(ns::parse(Ns::Check, b"qsa-select=tc").is_err());
    assert!(ns::parse(Ns::Check, b"qsa-score-ws-mib=1").is_ok());
    assert!(ns::parse(Ns::Check, b"qsa-score-ws-mib=0").is_err());
    assert!(ns::parse(Ns::Check, b"graph-max-t=0").is_ok());
    assert!(ns::parse(Ns::Check, b"graph-max-t=abc").is_err());
    // a call budget needs its value: a bare entry would read as atoi("") = 0
    assert!(ns::parse(Ns::Check, b"qsa-selfcheck").is_err());
    assert!(ns::parse(Ns::Check, b"qsa-selfcheck=2").is_ok());
    assert!(ns::parse(Ns::Check, b"qsa-selfcheck=0").is_err());
    // masks: decimal without a leading zero, or 0x hex
    assert!(ns::parse(Ns::Debug, b"pdl=0x6").is_ok());
    assert!(ns::parse(Ns::Debug, b"pdl=0X6").is_ok());
    assert!(ns::parse(Ns::Debug, b"pdl=0").is_ok());
    assert!(ns::parse(Ns::Debug, b"pdl=010").is_err());
    assert!(ns::parse(Ns::Debug, b"pdl=0x80000000").is_err());
    // at most 8 hex digits: a longer spelling would not fit the C reader's buffer
    assert!(ns::parse(Ns::Debug, b"pdl=0x7fffffff").is_ok());
    assert!(ns::parse(Ns::Debug, b"pdl=0x00000006").is_ok());
    assert!(ns::parse(Ns::Debug, b"pdl=0x000000006").is_err());
    assert!(ns::parse(Ns::Debug, b"pdl=0x00000000000000000000000000000006").is_err());
    // an enum keeps both levels; a bare entry is allowed only where the row says so
    assert!(ns::parse(Ns::Check, b"reset-poison").is_ok());
    assert!(ns::parse(Ns::Check, b"reset-poison=all").is_ok());
    assert!(ns::parse(Ns::Check, b"reset-poison=x").is_err());
    // the #107 shape: an enum that needs its value refuses a bare entry
    let strict: &'static [Key] = Box::leak(
        vec![*synthetic_key(Ns::Check, "qsa-select", keys::Value::Enum { values: &["auto", "legacy"], bare_ok: false })]
            .into_boxed_slice(),
    );
    assert!(ns::parse_in(strict, Ns::Check, b"qsa-select=auto").is_ok());
    assert!(ns::parse_in(strict, Ns::Check, b"qsa-select").is_err());
    // a `+`-separated list, each part non-empty
    let cap = ns::parse(Ns::Debug, b"cap-only=a+b").expect("valid");
    assert_eq!(cap[0].value.as_deref(), Some("a+b"));
    assert!(ns::parse(Ns::Debug, b"cap-only=a++b").is_err());
    assert!(ns::parse(Ns::Debug, b"cap-only=a+").is_err());
    // a path may hold `=`; a comma ends the entry
    let p = ns::parse(Ns::Debug, b"dump-dir=/tmp/a=b").expect("valid");
    assert_eq!(p[0].value.as_deref(), Some("/tmp/a=b"));
}

#[test]
fn ns_unknown_key_lists_valid_keys() {
    let err = ns::parse(Ns::Check, b"max-layers=3,not-a-key").unwrap_err();
    assert_eq!(err.len(), 1);
    let line = &err[0];
    assert!(line.starts_with("TENYAK_CHECK: entry 2 is not a key; valid keys: "), "{line}");
    assert!(!line.contains("not-a-key"), "{line}");
    for k in KEYS.iter().filter(|k| k.ns == Ns::Check) {
        assert!(line.contains(&k.form()), "{line} lacks {}", k.form());
    }
    // an entry that is not a key is reported by position whatever it holds
    for raw in ["api_key=", "api_key=1,api_key=2", "token"] {
        let err = ns::parse(Ns::Debug, raw.as_bytes()).unwrap_err();
        assert!(err.iter().all(|e| e.contains("is not a key")), "{raw}: {err:?}");
        assert!(err.iter().all(|e| !e.contains("api_key") && !e.contains("token")), "{raw}: {err:?}");
    }
}

#[test]
fn ns_errors_never_print_user_text() {
    // the canaries: an invalid namespace must never reach any projection
    for (name, value) in [(DBG, "api_key=CANARY1"), (CHK, "max-layers=CANARY2"), (CHK, "CANARY3token")] {
        let obs = classify(&pairs(&[(name, value), ("TENYAK_API_KEY", "CANARY4")]));
        assert!(!obs.ns_errors().is_empty(), "{name}={value} must be invalid");
        assert!(!names(&obs).contains(&name), "the errored variable is listed: {name}");
        let mut written = Vec::new();
        obs.write_scan(&mut written);
        let text = String::from_utf8_lossy(&written).into_owned();
        let all = [
            obs.banner(),
            format!("{:?}", obs.resolved()),
            obs.warning_lines().join("\n"),
            obs.ns_errors().join("\n"),
            text.clone(),
        ]
        .join("\n");
        for needle in ["CANARY", "api_key", "token"] {
            assert!(!all.contains(needle), "{name}={value}: {needle} leaked into\n{all}");
        }
        // only the error lines, no banner line
        assert!(text.lines().all(|l| l.starts_with("[knobs] error: ")), "{text}");
        assert!(!text.is_empty());
    }
}

#[test]
fn ns_list_splits_at_plus() {
    let r = ns_resolve(&[(DBG, "cap-only=a+b c,trace")]);
    assert!(r.errors().is_empty(), "{:?}", r.errors());
    assert_eq!(r.list(Ns::Debug, "cap-only"), Some(vec!["a".to_string(), "b c".to_string()]));
    assert_eq!(r.value(Ns::Debug, "cap-only"), Some("a+b c"));
    // one name is one entry, and an absent key has no list
    assert_eq!(ns_resolve(&[(DBG, "cap-only=a")]).list(Ns::Debug, "cap-only"), Some(vec!["a".to_string()]));
    assert_eq!(ns_resolve(&[(DBG, "trace")]).list(Ns::Debug, "cap-only"), None);
}

#[test]
fn ns_absent_empty_and_explicit_values() {
    let none = ns_resolve(&[]);
    let empty = ns_resolve(&[(DBG, ""), (CHK, "")]);
    for r in [&none, &empty] {
        assert!(r.errors().is_empty() && r.entries().is_empty());
        assert_eq!(r.value(Ns::Check, "poison"), None);
        assert!(!r.flag(Ns::Debug, "trace"));
    }
    // a bare entry reads as "", an explicit `0` stays `0`
    let r = ns_resolve(&[(CHK, "reset-poison,poison=0")]);
    assert_eq!(r.value(Ns::Check, "reset-poison"), Some(""));
    assert!(r.flag(Ns::Check, "reset-poison"));
    assert_eq!(r.value(Ns::Check, "poison"), Some("0"));
    assert!(!r.flag(Ns::Check, "poison"));
}

#[test]
fn ns_duplicate_pairs_resolve_to_the_last_one() {
    let r = ns_resolve(&[(CHK, "max-layers=1"), (DBG, "trace"), (CHK, "max-layers=2"), (DBG, "profile")]);
    assert!(r.errors().is_empty(), "{:?}", r.errors());
    assert_eq!(r.value(Ns::Check, "max-layers"), Some("2"));
    assert!(r.flag(Ns::Debug, "profile"));
    assert!(!r.flag(Ns::Debug, "trace"));
    // an earlier invalid value is replaced, not reported
    assert!(ns_resolve(&[(CHK, "nonsense"), (CHK, "poison=1")]).errors().is_empty());
}

#[test]
fn ns_conflicts() {
    // (pairs): every case must leave an error and resolve no value at all
    let cases: &[&[(&str, &str)]] = &[
        &[(DBG, "nopdl,pdl=1")],
        &[(CHK, "coded-async")],
        &[(CHK, "coded-force,coded-zero-trailer")],
        &[("TENYAK_CODED", "0"), (CHK, "coded-force")],
        &[("TENYAK_CODED", "off"), (CHK, "coded-force")],
        &[("TENYAK_CODED", "false"), (CHK, "coded-zero-trailer")],
        &[(CHK, "moed-max-t=7")],
    ];
    for case in cases {
        let r = ns_resolve(case);
        assert!(!r.errors().is_empty(), "{case:?} must conflict");
        assert!(r.entries().is_empty(), "{case:?} resolved {:?}", r.entries());
        assert!(!r.bad_vars().is_empty(), "{case:?}");
        let text = r.errors().join("\n");
        // the message names registered keys only
        assert!(!text.contains("=7") && !text.contains("=1"), "{text}");
    }
    let pdm = ns_resolve(&[(DBG, "nopdl,pdl=1")]);
    assert!(pdm.errors()[0].contains("nopdl conflicts with pdl"), "{:?}", pdm.errors());
    // an invalid namespace is dropped; the valid one stays
    let r = ns_resolve(&[(CHK, "max-layers=x"), (DBG, "trace")]);
    assert_eq!(r.bad_vars(), [Ns::Check]);
    assert!(r.flag(Ns::Debug, "trace") && r.value(Ns::Check, "max-layers").is_none());
    // and the whole projection drops the conflicting variable: it is in neither the
    // banner nor provenance, and `scan` writes only the error lines
    for case in [
        vec![(DBG, "nopdl,pdl=1")],
        vec![("TENYAK_CODED", "off"), (CHK, "coded-force")],
        vec![(CHK, "moed-max-t=7")],
    ] {
        let obs = classify(&pairs(&case));
        assert!(!obs.ns_errors().is_empty(), "{case:?} must conflict");
        let dropped = if case.iter().any(|(n, _)| *n == CHK) { CHK } else { DBG };
        assert!(!names(&obs).contains(&dropped), "{case:?} listed {dropped}: {:?}", names(&obs));
        assert!(!obs.resolved().iter().any(|(n, _)| *n == dropped), "{case:?}");
        assert!(!obs.banner().contains(dropped), "{case:?}: {}", obs.banner());
        let mut written = Vec::new();
        obs.write_scan(&mut written);
        let text = String::from_utf8_lossy(&written).into_owned();
        assert!(text.lines().all(|l| l.starts_with("[knobs] error: ")), "{case:?}: {text}");
        assert!(!text.contains("=7") && !text.contains("=1"), "{case:?}: {text}");
    }
}

#[test]
fn with_entry_replaces_or_appends() {
    assert_eq!(ns::with_entry(None, "max-layers", Some("0")), "max-layers=0");
    assert_eq!(ns::with_entry(Some(""), "max-layers", Some("0")), "max-layers=0");
    assert_eq!(ns::with_entry(Some("coded-force"), "max-layers", Some("0")), "coded-force,max-layers=0");
    assert_eq!(ns::with_entry(Some("max-layers=3,coded-force"), "max-layers", Some("0")), "max-layers=0,coded-force");
    assert_eq!(ns::with_entry(Some("coded-force,max-layers=3"), "max-layers", Some("0")), "coded-force,max-layers=0");
    assert_eq!(ns::with_entry(Some("trace"), "trace", None), "trace");
    // it does not repair a malformed entry: scan() still refuses it
    assert_eq!(ns::with_entry(Some("bogus"), "max-layers", Some("0")), "bogus,max-layers=0");
    assert!(!ns_resolve(&[(CHK, "bogus,max-layers=0")]).errors().is_empty());
}

#[test]
fn banner_shows_a_namespace_override() {
    // the banner escapes `=`, so a namespace reads as one escaped value
    let obs = classify(&pairs(&[(CHK, "max-layers=3,coded-force")]));
    assert_eq!(obs.banner(), "[knobs] TENYAK_CHECK=max-layers\\x3d3,coded-force");
    assert_eq!(obs.resolved(), vec![("TENYAK_CHECK", "max-layers=3,coded-force".to_string())]);
    // an unset namespace, and an empty one, are the default
    for items in [vec![], vec![(CHK, "")]] {
        let obs = classify(&pairs(&items));
        assert_eq!(obs.banner(), "[knobs] (defaults)");
    }
}

// ---- the keys in the tree ------------------------------------------------

/// One namespace key the tree mentions.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct KeyUse {
    pub ns: Ns,
    pub key: String,
    pub path: String,
    pub line: usize,
    /// a reader (`knobs::ns::…` / `ty_ns_get`), not prose or a gate env
    pub reads: bool,
}

fn ns_of(name: &str) -> Option<Ns> {
    match name {
        "Debug" | DBG => Some(Ns::Debug),
        "Check" | CHK => Some(Ns::Check),
        _ => None,
    }
}

/// The leading quoted token of `s` (`"key", rest` -> `key`).
fn quoted(s: &str) -> Option<&str> {
    let rest = s.trim().strip_prefix('"')?;
    let end = rest.find('"')?;
    Some(&rest[..end])
}

/// The entries of a namespace assignment, as keys: an entry holding `*` is
/// wildcard prose (`qsa-*selfcheck`) and is skipped.
fn entry_keys(entries: &str) -> Vec<String> {
    let end = entries
        .find(|c: char| c.is_whitespace() || matches!(c, '`' | '"' | ')' | ';' | '}' | ']'))
        .unwrap_or(entries.len());
    entries[..end]
        .split(',')
        .filter(|e| !e.contains('*'))
        .map(|e| {
            // the key is the leading `[a-z0-9-]+` run: prose (`qsa-exactcheck:`) and the
            // banner's escaped `=` (`max-layers\x3d3`) do not make it another key
            let end = e.find(|c: char| !(c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')).unwrap_or(e.len());
            &e[..end]
        })
        .filter(|k| !k.is_empty())
        .map(str::to_string)
        .collect()
}

fn scan_key_uses(text: &str, rel: &str, out: &mut Vec<KeyUse>) {
    let push = |out: &mut Vec<KeyUse>, ns: Option<Ns>, key: &str, line: usize, reads: bool| {
        if let Some(ns) = ns {
            out.push(KeyUse { ns, key: key.to_string(), path: rel.to_string(), line, reads });
        }
    };
    for (i, line) in text.lines().enumerate() {
        let no = i + 1;
        for marker in ["knobs::ns::flag(", "knobs::ns::value(", "knobs::ns::list("] {
            let mut from = 0;
            while let Some(p) = line[from..].find(marker) {
                let start = from + p + marker.len();
                from = start;
                let Some(end) = line[start..].find(')') else { continue };
                let mut it = line[start..start + end].splitn(2, ',');
                let (Some(ns), Some(key)) = (it.next(), it.next()) else { continue };
                let ns = ns.trim().strip_prefix("Ns::").and_then(ns_of);
                push(out, ns, quoted(key).unwrap_or(""), no, true);
            }
        }
        let mut from = 0;
        while let Some(p) = line[from..].find("ty_ns_get(") {
            let start = from + p + "ty_ns_get(".len();
            from = start;
            let Some(end) = line[start..].find(')') else { continue };
            let mut it = line[start..start + end].splitn(2, ',');
            let (Some(ns), Some(key)) = (it.next(), it.next()) else { continue };
            push(out, quoted(ns).and_then(ns_of), quoted(key).unwrap_or(""), no, true);
        }
        for ns in Ns::ALL {
            let name = ns.env();
            let mut from = 0;
            while let Some(p) = line[from..].find(name) {
                let at = from + p;
                from = at + name.len();
                let rest = &line[from..];
                if let Some(entries) = rest.strip_prefix('=') {
                    for key in entry_keys(entries) {
                        push(out, Some(ns), &key, no, false);
                    }
                } else if let Some(entries) = rest.strip_prefix("\": \"") {
                    let end = entries.find('"').unwrap_or(entries.len());
                    for key in entry_keys(&entries[..end]) {
                        push(out, Some(ns), &key, no, false);
                    }
                }
            }
        }
    }
}

/// Every key mention in `crates/`, `kernels/`, `tools/` and `docs/`.
fn key_uses() -> Vec<KeyUse> {
    let mut out = Vec::new();
    for rel in ["crates", "kernels", "tools", "docs"] {
        for (path, text) in text_files(&root(), rel) {
            scan_key_uses(&text, &path, &mut out);
        }
    }
    out.sort();
    out.dedup();
    out
}

/// The keys read outside `crates/tenyak-knobs/`.
fn read_keys_outside() -> BTreeSet<&'static str> {
    key_uses()
        .iter()
        .filter(|u| u.reads && !u.path.starts_with("crates/tenyak-knobs/"))
        .filter_map(|u| keys::find(u.ns, &u.key).map(|k| k.key))
        .collect()
}

#[test]
fn namespace_keys_complete() {
    let uses = key_uses();
    assert!(!uses.is_empty(), "the scan found nothing");
    let bad: Vec<String> = uses
        .iter()
        .filter(|u| keys::find(u.ns, &u.key).is_none())
        .map(|u| format!("{}={} ({}:{})", u.ns.env(), u.key, u.path, u.line))
        .collect();
    assert!(bad.is_empty(), "key(s) that are not registered in that namespace:\n{}", bad.join("\n"));
    // the scan is looking at the tree: it found both readers and namespace text
    assert!(uses.iter().any(|u| u.reads), "no reader was scanned");
    assert!(uses.iter().any(|u| !u.reads), "no namespace assignment was scanned");
    assert!(uses.iter().any(|u| u.path.starts_with("kernels/")), "kernels/ was not scanned");
}

#[test]
fn keys_are_referenced() {
    let read = read_keys_outside();
    let orphans: Vec<&str> = KEYS.iter().map(|k| k.key).filter(|k| !read.contains(k)).collect();
    assert!(orphans.is_empty(), "key(s) no reader outside crates/tenyak-knobs/ uses: {orphans:?}");
}

#[test]
fn config_renders_the_key_tables() {
    let region = render::config_region();
    let intro = "Debug and check switches are entries of";
    assert_eq!(region.matches(intro).count(), 1, "the intro sentence appears once");
    let heading = "### Debug, trace and self-checks";
    let at = region.find(heading).expect("the Debug subsection");
    assert!(region[at..].starts_with(&format!("{heading}\n\n{intro}")), "the intro sits under the Debug heading");
    for ns in Ns::ALL {
        let table = format!("### {} keys", ns.env());
        let start = region.find(&table).unwrap_or_else(|| panic!("{table}"));
        let end = region[start..].find("\n### ").map(|i| start + i).unwrap_or(region.len());
        let body = &region[start..end];
        let mut seen = BTreeSet::new();
        for line in body.lines() {
            if !line.starts_with("| `") {
                continue;
            }
            let name = line.split('`').nth(1).unwrap();
            assert!(seen.insert(name.to_string()), "{name} rendered twice in {table}");
            assert_eq!(line.matches('|').count() - line.matches("\\|").count(), 6, "5 columns: {line}");
        }
        let want: BTreeSet<String> = KEYS.iter().filter(|k| k.ns == ns).map(|k| k.key.to_string()).collect();
        assert_eq!(seen, want, "{table}");
    }
    // a synthetic table with no Debug rows renders no key tables
    let quiet = render::config_region_of(&[find("TENYAK_WARM").expect("registered")]);
    assert!(!quiet.contains("keys\n"), "{quiet}");
    assert!(!quiet.contains(intro), "{quiet}");
}
