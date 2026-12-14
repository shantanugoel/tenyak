//! Build script: stamps this crate with the commit it was built from, for the benchmark
//! provenance `--json` (issue #93).  Standard library only, no CUDA, and nothing here
//! touches `tenyak-cuda`'s build script or its nvcc cache key.
//!
//! Two values are emitted, and only these two:
//!
//! * `BENCH_GIT_SHA` — `git rev-parse --verify HEAD`, 40 or 64 lowercase hex digits, or empty
//!   when it cannot be read.  Empty means *unknown* and becomes JSON `null`.
//! * `BENCH_GIT_DIRTY` — `1` when a tracked file under [`BUILD_INPUTS`] differs from that
//!   commit, `0` when none does, empty when the question cannot be answered.
//!
//! `dirty` is deliberately narrower than the gate's whole-tree flag (`tools/gate`): only the
//! tracked paths compiled into these binaries count, so editing a doc or a tool neither
//! rebuilds the engine nor reports a stale bit.  A failed or unusable command makes its own
//! value unknown, independently of the other; nothing guesses a clean tree.
//!
//! Every `cargo:rerun-if-changed` path is absolute and exists when it is emitted.  Cargo
//! resolves a relative path against this manifest's directory (`crates/tenyak-engine`, where
//! `crates/...` does not exist) and treats a missing path as changed on every build, so either
//! mistake would make every build re-run this script and recompile the engine.

use std::ffi::OsStr;
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::process::Command;

/// The tracked paths compiled into these binaries; `dirty` is scoped to them.  `tools/sasscmp`
/// is in the list because `tenyak-cuda`'s build reads it to compute the `KERNEL_ID` it stamps
/// into the archive (#99), so an edit to it changes what the binaries are.
const BUILD_INPUTS: [&str; 5] = ["crates", "kernels", "tools/sasscmp", "Cargo.toml", "Cargo.lock"];

fn main() {
    let manifest = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    // this script itself, always watched (the absolute path resolves the same way the plain
    // name would, and says what it is)
    watch(&manifest.join("build.rs"));

    let Some(root) = canonical(&manifest.join("../..")) else {
        return emit(None, None);
    };
    // Git must agree that `root` is the checkout we are in: every command runs as `git -C
    // <root>`, never from the benchmark's working directory, and a mismatch makes both values
    // unknown rather than reporting another tree's commit.
    let toplevel = git(&root, &["rev-parse", "--show-toplevel"]).and_then(|s| canonical(Path::new(s.trim())));
    if toplevel.as_deref() != Some(root.as_path()) {
        return emit(None, None);
    }

    let sha = git(&root, &["rev-parse", "--verify", "HEAD"])
        .map(|s| s.trim().to_string())
        .filter(|s| is_sha(s));
    let mut status_args = vec!["--no-optional-locks", "status", "--porcelain", "--untracked-files=no", "--"];
    status_args.extend_from_slice(&BUILD_INPUTS);
    let dirty = git_bytes(&root, &status_args).map(|out| !out.is_empty());
    emit(sha, dirty);

    // ---- what to watch ---------------------------------------------------
    // Git's own metadata, each resolved for this checkout (a linked worktree's per-worktree
    // HEAD/index and the common dir's packed-refs come out right), and only when it exists.
    for name in ["HEAD", "index", "packed-refs", "logs/HEAD"] {
        if let Some(p) = git_path(&root, name) {
            watch(&p);
        }
    }
    // An attached HEAD's branch ref: the loose file when it exists, else (a packed-only ref)
    // its nearest existing ancestor directory, up to `refs/heads`.  Cargo rescans a watched
    // directory's mtimes, so creating the loose ref changes the parent's mtime; `logs/HEAD`
    // above is updated by every commit, checkout and reset through HEAD either way.
    if let Some(branch) = git(&root, &["symbolic-ref", "-q", "HEAD"]) {
        if let Some(p) = git_path(&root, branch.trim()) {
            if p.exists() {
                watch(&p);
            } else {
                // the stop is this checkout's own `refs/heads`, not any directory that happens
                // to be named `heads` (a branch like `foo/heads/bar` must not stop early)
                let heads = git_path(&root, "refs/heads");
                let mut cur = p;
                while let Some(parent) = cur.parent().map(Path::to_path_buf) {
                    cur = parent;
                    if cur.exists() {
                        watch(&cur);
                        break;
                    }
                    if Some(&cur) == heads.as_ref() {
                        break;
                    }
                }
            }
        }
    }
    // Every tracked build input, as an absolute path.  A tracked file deleted in the worktree
    // is skipped: its deletion already shows in `dirty`, and watching `index` covers `git rm`.
    if let Some(out) = git_bytes(&root, &ls_files_args()) {
        for rel in out.split(|b| *b == 0).filter(|e| !e.is_empty()) {
            watch(&root.join(Path::new(OsStr::from_bytes(rel))));
        }
    }
}

/// `git ls-files -z -- <BUILD_INPUTS>`, with the inputs appended.
fn ls_files_args() -> Vec<&'static str> {
    let mut args = vec!["ls-files", "-z", "--"];
    args.extend_from_slice(&BUILD_INPUTS);
    args
}

/// `cargo:rustc-env` for the two values; a path, a status line or a guessed clean state is
/// never embedded.
fn emit(sha: Option<String>, dirty: Option<bool>) {
    println!("cargo:rustc-env=BENCH_GIT_SHA={}", sha.unwrap_or_default());
    println!(
        "cargo:rustc-env=BENCH_GIT_DIRTY={}",
        match dirty {
            Some(true) => "1",
            Some(false) => "0",
            None => "",
        }
    );
}

fn watch(path: &Path) {
    if path.exists() {
        println!("cargo:rerun-if-changed={}", path.display());
    }
}

fn canonical(path: &Path) -> Option<PathBuf> {
    std::fs::canonicalize(path).ok()
}

fn git_bytes(root: &Path, args: &[&str]) -> Option<Vec<u8>> {
    let out = Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        // the answer must be about `root`, never about an inherited override
        .env_remove("GIT_DIR")
        .env_remove("GIT_WORK_TREE")
        .env_remove("GIT_COMMON_DIR")
        .output()
        .ok()?;
    out.status.success().then_some(out.stdout)
}

fn git(root: &Path, args: &[&str]) -> Option<String> {
    git_bytes(root, args).and_then(|out| String::from_utf8(out).ok())
}

fn git_path(root: &Path, name: &str) -> Option<PathBuf> {
    git(root, &["rev-parse", "--path-format=absolute", "--git-path", name]).map(|s| PathBuf::from(s.trim()))
}

/// 40 or 64 lowercase hex digits, and nothing else.
fn is_sha(s: &str) -> bool {
    matches!(s.len(), 40 | 64) && s.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
