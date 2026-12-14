//! `knobgen`: the only writer of the generated knob reference.
//!
//! ```text
//! cargo run --release -p tenyak-knobs --example knobgen -- --print-config-md
//! cargo run --release -p tenyak-knobs --example knobgen -- --check
//! cargo run --release -p tenyak-knobs --example knobgen -- --write
//! ```
//!
//! CPU only, std only: it reads the registry, never the environment, a model
//! or a kernel directory, and it resolves every path from this crate's
//! manifest.  `--check` never repairs anything; `--write` validates first and
//! then replaces a file atomically, and only when it changed.

use std::io::Write;
use std::path::Path;

use tenyak_knobs::render;

fn write_atomic(path: &Path, text: &str) -> std::io::Result<bool> {
    let old = std::fs::read_to_string(path).ok();
    if old.as_deref() == Some(text) {
        return Ok(false);
    }
    let tmp = path.with_extension("knobgen-tmp");
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, path)?;
    Ok(true)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = render::repo_root();
    let known = ["--print-config-md", "--check", "--write"];
    if args.len() != 1 || !known.contains(&args[0].as_str()) {
        eprintln!("usage: knobgen {}\n  --print-config-md  print the generated region\n  --check            fail when {} or {} is stale\n  --write            regenerate both (the only writer)", known.join(" | "), render::CONFIG_PATH, render::POLICY_PATH);
        std::process::exit(2);
    }
    if let Err(bad) = tenyak_knobs::validate() {
        eprintln!("knobgen: the registry is invalid, nothing written:");
        for b in bad {
            eprintln!("  {b}");
        }
        std::process::exit(1);
    }
    match args[0].as_str() {
        "--print-config-md" => print!("{}", render::config_region()),
        "--check" => match render::freshness(&root) {
            Ok(()) => println!("knobgen: {} and {} are current", render::CONFIG_PATH, render::POLICY_PATH),
            Err(why) => {
                eprintln!("knobgen: {why}");
                std::process::exit(1);
            }
        },
        _ => {
            if let Some(v) = render::engine_version(&root) {
                if let Err(why) = tenyak_knobs::validate_expiry(v) {
                    eprintln!("knobgen: {why}");
                    std::process::exit(1);
                }
            }
            let cfg = root.join(render::CONFIG_PATH);
            let existing = match std::fs::read_to_string(&cfg) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("knobgen: {}: {e}", cfg.display());
                    std::process::exit(1);
                }
            };
            let fresh = match render::render_config_md(&existing) {
                Ok(t) => t,
                Err(e) => {
                    eprintln!("knobgen: {e}");
                    std::process::exit(1);
                }
            };
            for (path, text) in [(&cfg, fresh), (&root.join(render::POLICY_PATH), render::policy_json())] {
                match write_atomic(path, &text) {
                    Ok(true) => println!("knobgen: wrote {}", path.display()),
                    Ok(false) => println!("knobgen: {} unchanged", path.display()),
                    Err(e) => {
                        eprintln!("knobgen: {}: {e}", path.display());
                        std::process::exit(1);
                    }
                }
            }
        }
    }
}
