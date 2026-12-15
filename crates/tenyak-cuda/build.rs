// Build script: compiles every .cu in ../../kernels with nvcc for sm_121 and
// links the resulting archive plus the CUDA runtime / cuBLASLt into the crate.
//
// Each .cu goes through a content-addressed object cache shared by every
// OUT_DIR of one target dir (release, dev-release, debug and clippy all get
// their own OUT_DIR, and cargo hands out a new one whenever this script or its
// env changes): a source whose bytes, header dependencies, nvcc arguments and
// compiler versions are unchanged is a hard link, not an nvcc run.
//
//   cache dir   $TENYAK_NVCC_CACHE, else <target dir>/tenyak-nvcc-cache
//               (`rm -rf` it to clear; each entry is 0.1-3 MB, fatbins compressed)
//   base key    CACHE_FORMAT, nvcc --version, host compiler --version,
//               NVCC_PREPEND/APPEND_FLAGS, canonical kernel dir, the nvcc
//               argv (source and output paths masked: gencode, -I,
//               TENYAK_NVCC_FLAGS), the file name and the file's bytes
//   deps        `nvcc -MD` lists every header the unit read, system ones
//               too. <basekey>.deps stores that list; the full key adds the
//               path and content hash of each entry (ccache "direct mode"),
//               so an edited header is a different key even though the .cu
//               is byte-identical, and a header that gains an #include
//               changes its own bytes before the stale list can matter.
//
// Before any nvcc runs, the FFI check (build/ffi_check.rs) compares
// kernels/tenyak_api.h with every `extern "C"` block in src/*.rs and fails the
// build with both signatures on a mismatch; nvcc is passed
// -Werror=missing-declarations so a definition without a prototype in the
// header is an error too (every .cu includes tenyak_api.h first).
//
// Every file written into the cache or OUT_DIR gets a unique temp name and an
// atomic rename, so concurrent cargo invocations (build + clippy) cannot
// corrupt an entry. TENYAK_NVCC_JOBS caps the parallel nvcc runs (default: one
// per core; the old single-TU skinny build peaked at 1.3 GB RSS, so 20 at once
// is fine on the 121 GiB box).

// kernels/tenyak_api.h against the Rust extern "C" blocks; also run by tests/ffi_check.rs
#[path = "build/ffi_check.rs"]
mod ffi_check;
// the leading `// ty-gencode:` directive parser (issue #120); also run by tests/ffi_check.rs
#[path = "build/gencode.rs"]
mod gencode;

use std::collections::HashMap;
use std::env;
use std::fs;
use std::hash::Hasher;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Bump to invalidate every cache entry (a change to how keys or deps are formed).
const CACHE_FORMAT: &str = "tenyak-nvcc-cache-1";

fn nvcc() -> String {
    if let Ok(p) = env::var("NVCC") {
        return p;
    }
    for candidate in [
        "/usr/local/cuda-13.0/bin/nvcc",
        "/usr/local/cuda/bin/nvcc",
        "/usr/local/cuda-12.8/bin/nvcc",
    ] {
        if Path::new(candidate).exists() {
            return candidate.to_string();
        }
    }
    "nvcc".to_string()
}

fn cuda_root() -> PathBuf {
    let nv = PathBuf::from(nvcc());
    nv.parent()
        .and_then(|p| p.parent())
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| PathBuf::from("/usr/local/cuda"))
}

/// 128-bit key: std SipHash (fixed keys) next to FNV-1a-64. Every field is
/// length-prefixed so two different field sequences cannot concatenate to the
/// same bytes.
struct Key {
    sip: std::collections::hash_map::DefaultHasher,
    fnv: u64,
}

impl Key {
    fn new() -> Self {
        Key {
            sip: std::collections::hash_map::DefaultHasher::new(),
            fnv: 0xcbf29ce484222325,
        }
    }
    fn bytes(&mut self, b: &[u8]) -> &mut Self {
        self.sip.write_u64(b.len() as u64);
        self.sip.write(b);
        for byte in (b.len() as u64).to_le_bytes().iter().chain(b) {
            self.fnv ^= *byte as u64;
            self.fnv = self.fnv.wrapping_mul(0x100000001b3);
        }
        self
    }
    fn str(&mut self, s: &str) -> &mut Self {
        self.bytes(s.as_bytes())
    }
    fn finish(&self) -> String {
        format!("{:016x}{:016x}", self.sip.finish(), self.fnv)
    }
}

fn run_stdout(prog: &str, args: &[&str]) -> String {
    match Command::new(prog).args(args).output() {
        Ok(o) => String::from_utf8_lossy(&o.stdout).into_owned(),
        Err(e) => format!("<{prog} failed: {e}>"),
    }
}

/// The host compiler nvcc will run: `-ccbin X` / `--compiler-bindir X` (or the
/// `=X` form) among the extra flags, else gcc (what nvcc 13 invokes on Linux).
fn host_compiler(extra: &[String]) -> String {
    let mut it = extra.iter();
    while let Some(a) = it.next() {
        for flag in ["-ccbin", "--compiler-bindir"] {
            if a == flag {
                if let Some(v) = it.next() {
                    return v.clone();
                }
            } else if let Some(v) = a.strip_prefix(&format!("{flag}=")) {
                return v.to_string();
            }
        }
    }
    "gcc".to_string()
}

/// Dependencies from an `nvcc -MD` depfile (make syntax: `target: dep dep \`
/// continuation lines, `\ ` for a space in a path).
fn parse_depfile(text: &str) -> Vec<String> {
    let joined = text.replace("\\\r\n", " ").replace("\\\n", " ");
    let mut toks: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut chars = joined.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek() == Some(&' ') => {
                cur.push(' ');
                chars.next();
            }
            c if c.is_whitespace() => {
                if !cur.is_empty() {
                    toks.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        toks.push(cur);
    }
    // everything up to and including the token that ends in ':' is the target
    match toks.iter().position(|t| t.ends_with(':')) {
        Some(i) => toks.split_off(i + 1),
        None => Vec::new(),
    }
}

struct Ctx {
    nvcc: String,
    kernel_dir: PathBuf,
    out_dir: PathBuf,
    cache: PathBuf,
    cuda_inc: PathBuf,
    extra: Vec<String>,
    tool_key: String,
    memo: Mutex<HashMap<PathBuf, String>>,
}

impl Ctx {
    /// The nvcc argument list. `gencode` is resolved once per source from its
    /// leading directive and passed to both the masked key argv and the real
    /// compile argv (`src` is a placeholder when the cache key is built).
    fn argv(&self, gencode: gencode::Gencode, src: &str, obj: &str, dep: Option<&str>) -> Vec<String> {
        let mut a: Vec<String> = [
            "-std=c++17",
            "-O3",
            "--generate-line-info",
            // ZSTD-compress the fatbin. The default only compresses a cubin
            // above ~8 MB: after the skinny split every shard (6.4 MB) fell
            // under it and the binaries grew 28 -> 72 MB. `speed` and
            // `balance` apply the same threshold; `size` always compresses
            // (a shard: 6.4 MB -> 0.66 MB).
            "--compress-mode=size",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        a.extend(gencode.nvcc_argv().iter().map(|s| s.to_string()));
        a.extend(
            [
                "-Xcompiler",
                "-fPIC",
                "-Xcompiler",
                "-Werror=missing-declarations",
                "-I",
                self.cuda_inc.to_str().unwrap(),
            ]
            .iter()
            .map(|s| s.to_string()),
        );
        a.extend(self.extra.iter().cloned());
        if let Some(d) = dep {
            a.extend(["-MD".to_string(), "-MF".to_string(), d.to_string()]);
        }
        a.extend(["-c".to_string(), src.to_string(), "-o".to_string(), obj.to_string()]);
        a
    }

    fn base_key(&self, src: &Path, bytes: &[u8], gencode: gencode::Gencode) -> String {
        let mut k = Key::new();
        k.str(CACHE_FORMAT).str(&self.tool_key);
        k.str(self.kernel_dir.to_str().unwrap());
        // the argv minus the source/output paths, which differ per OUT_DIR
        let name = src.file_name().unwrap().to_string_lossy().into_owned();
        for a in self.argv(gencode, "{SRC}", "{OBJ}", None) {
            k.str(&a);
        }
        k.str(&name);
        k.bytes(bytes);
        k.finish()
    }

    fn file_digest(&self, p: &Path) -> String {
        if let Some(d) = self.memo.lock().unwrap().get(p) {
            return d.clone();
        }
        let d = match fs::read(p) {
            Ok(b) => Key::new().bytes(&b).finish(),
            Err(_) => "missing".to_string(),
        };
        self.memo.lock().unwrap().insert(p.to_path_buf(), d.clone());
        d
    }

    fn full_key(&self, base: &str, deps: &[String]) -> String {
        let mut k = Key::new();
        k.str(base);
        for d in deps {
            k.str(d).str(&self.file_digest(Path::new(d)));
        }
        k.finish()
    }

    fn tmp(&self, p: &Path) -> PathBuf {
        let mut s = p.as_os_str().to_os_string();
        let tid: String = format!("{:?}", std::thread::current().id())
            .chars()
            .filter(|c| c.is_ascii_digit())
            .collect();
        s.push(format!(".{}.{}.tmp", std::process::id(), tid));
        PathBuf::from(s)
    }

    /// Put the cached object at OUT_DIR/<stem>.o: hard link (else copy) under a
    /// temp name, then rename over whatever is there.
    fn install(&self, cached: &Path, obj: &Path) {
        let t = self.tmp(obj);
        let _ = fs::remove_file(&t);
        if fs::hard_link(cached, &t).is_err() {
            fs::copy(cached, &t).unwrap_or_else(|e| panic!("copy {}: {e}", cached.display()));
        }
        fs::rename(&t, obj).unwrap_or_else(|e| panic!("rename {}: {e}", obj.display()));
    }

    fn lookup(&self, base: &str) -> Option<(String, Vec<String>)> {
        let text = fs::read_to_string(self.cache.join(format!("{base}.deps"))).ok()?;
        let deps: Vec<String> = text.lines().map(|s| s.to_string()).collect();
        if deps.is_empty() || deps.iter().any(|d| !Path::new(d).exists()) {
            return None;
        }
        let full = self.full_key(base, &deps);
        self.cache.join(format!("{full}.o")).exists().then_some((full, deps))
    }

    /// Compile, then fill the cache. Returns (full key, deps).
    fn compile(&self, src: &Path, base: &str, obj: &Path, gencode: gencode::Gencode) -> (String, Vec<String>) {
        let tobj = self.tmp(obj);
        let tdep = self.tmp(&self.out_dir.join(format!(
            "{}.d",
            src.file_stem().unwrap().to_string_lossy()
        )));
        let _ = fs::remove_file(&tobj);
        let args = self.argv(gencode, src.to_str().unwrap(), tobj.to_str().unwrap(), tdep.to_str());
        let status = Command::new(&self.nvcc)
            .args(&args)
            .status()
            .expect("failed to launch nvcc");
        if !status.success() {
            let _ = fs::remove_file(&tobj);
            let _ = fs::remove_file(&tdep);
            panic!("nvcc failed on {}", src.display());
        }
        let deps = parse_depfile(&fs::read_to_string(&tdep).expect("nvcc wrote no depfile"));
        let _ = fs::remove_file(&tdep);
        assert!(!deps.is_empty(), "empty depfile for {}", src.display());
        let full = self.full_key(base, &deps);
        // cache entry: copy under a temp name, rename; then the dep list
        let centry = self.cache.join(format!("{full}.o"));
        let tc = self.tmp(&centry);
        fs::copy(&tobj, &tc).unwrap_or_else(|e| panic!("cache copy: {e}"));
        fs::rename(&tc, &centry).expect("cache rename");
        let cdeps = self.cache.join(format!("{base}.deps"));
        let td = self.tmp(&cdeps);
        fs::write(&td, deps.join("\n") + "\n").expect("write deps");
        fs::rename(&td, &cdeps).expect("deps rename");
        fs::rename(&tobj, obj).unwrap_or_else(|e| panic!("rename {}: {e}", obj.display()));
        (full, deps)
    }
}

fn cache_dir(out_dir: &Path) -> PathBuf {
    if let Ok(d) = env::var("TENYAK_NVCC_CACHE") {
        if !d.is_empty() {
            return PathBuf::from(d);
        }
    }
    // OUT_DIR = <target>/<profile>/build/<pkg>/<hash>/out: the target dir is
    // two above the `build` component
    for a in out_dir.ancestors() {
        if a.file_name().and_then(|n| n.to_str()) == Some("build") {
            if let Some(t) = a.parent().and_then(|p| p.parent()) {
                return t.join("tenyak-nvcc-cache");
            }
        }
    }
    out_dir.join("cache")
}

/// Misses start in this order: the long poles first (qsa, the Inkling
/// attention-residual unit, the skinny shards), then the rest, biggest source
/// first.
fn priority(src: &Path) -> (u8, std::cmp::Reverse<u64>) {
    let name = src.file_name().unwrap().to_string_lossy();
    let tier = if name == "tenyak_qsa.cu" {
        0
    } else if name == "tenyak_inkling2_attnres.cu" || name.starts_with("tenyak_skinny_s") {
        1
    } else {
        2
    };
    let size = fs::metadata(src).map(|m| m.len()).unwrap_or(0);
    (tier, std::cmp::Reverse(size))
}

fn main() {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    // TENYAK_KERNEL_DIR overrides where the .cu sources are read from, so the
    // engine can be built against a frozen snapshot while kernels/ is being
    // edited elsewhere.
    let kernel_dir = match env::var("TENYAK_KERNEL_DIR") {
        Ok(d) => PathBuf::from(d),
        Err(_) => manifest.join("../../kernels"),
    };
    let kernel_dir = kernel_dir.canonicalize().unwrap_or(kernel_dir);
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cuda = cuda_root();

    println!("cargo:rerun-if-changed={}", kernel_dir.display());
    // the Rust declarations the FFI check reads: each file, not src/ (an edit to a
    // bin must not re-run this script and rebuild everything that depends on it)
    let src_dir = manifest.join("src");
    let mut rust_files: Vec<PathBuf> = fs::read_dir(&src_dir)
        .expect("src dir missing")
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|e| e.to_str()) == Some("rs"))
        .collect();
    rust_files.sort();
    for f in &rust_files {
        println!("cargo:rerun-if-changed={}", f.display());
    }
    println!("cargo:rerun-if-changed=build/ffi_check.rs");
    println!("cargo:rerun-if-changed=build/gencode.rs");
    if let Err(e) = ffi_check::check_tree(&kernel_dir.join("tenyak_api.h"), &src_dir) {
        panic!("{e}");
    }
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=TENYAK_KERNEL_DIR");
    for v in [
        "TENYAK_NVCC_CACHE",
        "TENYAK_NVCC_JOBS",
        "NVCC_PREPEND_FLAGS",
        "NVCC_APPEND_FLAGS",
    ] {
        println!("cargo:rerun-if-env-changed={v}");
    }

    // By default every .cu in kernels/ is compiled into the archive. While a
    // kernel is being written elsewhere we can pin the set with
    // TENYAK_KERNEL_FILES=tenyak_shim.cu,tenyak_ops.cu so a half-written file
    // does not break this build. An entry ending in `*` is a prefix:
    // `tenyak_skinny*` is the skinny dispatcher and all its shards.
    let pinned: Option<Vec<String>> = env::var("TENYAK_KERNEL_FILES").ok().map(|v| {
        v.split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect()
    });
    println!("cargo:rerun-if-env-changed=TENYAK_KERNEL_FILES");

    let mut sources: Vec<PathBuf> = Vec::new();
    let mut headers: Vec<PathBuf> = Vec::new();
    for entry in fs::read_dir(&kernel_dir)
        .expect("kernels dir missing")
        .filter_map(|e| e.ok())
    {
        let p = entry.path();
        match p.extension().and_then(|e| e.to_str()) {
            Some("cu") => {
                let keep = match &pinned {
                    Some(list) => p
                        .file_name()
                        .and_then(|n| n.to_str())
                        .map(|n| {
                            list.iter().any(|w| match w.strip_suffix('*') {
                                Some(prefix) => n.starts_with(prefix),
                                None => n == w,
                            })
                        })
                        .unwrap_or(false),
                    None => true,
                };
                if keep {
                    sources.push(p);
                }
            }
            Some("cuh") | Some("h") | Some("hpp") => headers.push(p),
            _ => {}
        }
    }
    sources.sort();
    headers.sort();
    assert!(
        !sources.is_empty(),
        "no kernel sources selected in {} (TENYAK_KERNEL_FILES={:?})",
        kernel_dir.display(),
        pinned
    );
    for hdr in &headers {
        println!("cargo:rerun-if-changed={}", hdr.display());
    }
    for src in &sources {
        println!("cargo:rerun-if-changed={}", src.display());
    }

    // TENYAK_NVCC_FLAGS: extra nvcc arguments (space separated), e.g.
    // "-DHS_RPB_DEF=3" for a tuning sweep without editing a kernel.
    println!("cargo:rerun-if-env-changed=TENYAK_NVCC_FLAGS");
    let extra: Vec<String> = env::var("TENYAK_NVCC_FLAGS")
        .map(|v| v.split_whitespace().map(|s| s.to_string()).collect())
        .unwrap_or_default();

    let nvcc_bin = nvcc();
    let host_cc = host_compiler(&extra);
    let mut tool = Key::new();
    tool.str(&run_stdout(&nvcc_bin, &["--version"]));
    tool.str(&run_stdout(&host_cc, &["--version"]));
    for v in ["NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"] {
        tool.str(&env::var(v).unwrap_or_default());
    }
    let cache = cache_dir(&out_dir);
    fs::create_dir_all(&cache).expect("create nvcc cache dir");
    let ctx = Ctx {
        nvcc: nvcc_bin,
        kernel_dir,
        out_dir: out_dir.clone(),
        cache,
        cuda_inc: cuda.join("include"),
        extra,
        tool_key: tool.finish(),
        memo: Mutex::new(HashMap::new()),
    };

    let t0 = Instant::now();
    // fingerprint the kernel dir's own headers now, before any nvcc reads them
    // (the digest is memoized): an edit while nvcc runs cannot get the
    // pre-edit object cached under the post-edit key
    for h in &headers {
        ctx.file_digest(h);
    }
    let objs: Vec<PathBuf> = sources
        .iter()
        .map(|s| out_dir.join(format!("{}.o", s.file_stem().unwrap().to_string_lossy())))
        .collect();
    // read each source once: the same bytes form the cache key and resolve the
    // leading `// ty-gencode:` directive, so masked-key and compile argv agree
    let source_bytes: Vec<Vec<u8>> = sources
        .iter()
        .map(|s| fs::read(s).unwrap_or_else(|e| panic!("read {}: {e}", s.display())))
        .collect();
    let gencodes: Vec<gencode::Gencode> = sources
        .iter()
        .zip(&source_bytes)
        .map(|(s, bytes)| gencode::parse(s, bytes).unwrap_or_else(|e| panic!("{e}")))
        .collect();
    let bases: Vec<String> = sources
        .iter()
        .enumerate()
        .map(|(i, s)| ctx.base_key(s, &source_bytes[i], gencodes[i]))
        .collect();
    // phase 1: cache lookups (cheap, serial)
    let mut full: Vec<Option<String>> = vec![None; sources.len()];
    let mut dep_lists: Vec<Vec<String>> = vec![Vec::new(); sources.len()];
    let mut misses: Vec<usize> = Vec::new();
    for i in 0..sources.len() {
        match ctx.lookup(&bases[i]) {
            Some((k, deps)) => {
                ctx.install(&ctx.cache.join(format!("{k}.o")), &objs[i]);
                full[i] = Some(k);
                dep_lists[i] = deps;
            }
            None => misses.push(i),
        }
    }
    let lookup_secs = t0.elapsed().as_secs_f64();

    // phase 2: compile the misses, longest first
    misses.sort_by_key(|&i| priority(&sources[i]));
    let jobs = env::var("TENYAK_NVCC_JOBS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
        })
        .min(misses.len().max(1));
    let next = AtomicUsize::new(0);
    // set when a worker panics (nvcc failed): the others stop taking new files
    let failed = AtomicBool::new(false);
    struct OnPanic<'a>(&'a AtomicBool);
    impl Drop for OnPanic<'_> {
        fn drop(&mut self) {
            if std::thread::panicking() {
                self.0.store(true, Ordering::Relaxed);
            }
        }
    }
    let results: Mutex<Vec<(usize, String, Vec<String>, f64)>> = Mutex::new(Vec::new());
    std::thread::scope(|s| {
        for _ in 0..jobs {
            s.spawn(|| loop {
                let _guard = OnPanic(&failed);
                if failed.load(Ordering::Relaxed) {
                    break;
                }
                let n = next.fetch_add(1, Ordering::Relaxed);
                if n >= misses.len() {
                    break;
                }
                let i = misses[n];
                let t = Instant::now();
                let (k, deps) = ctx.compile(&sources[i], &bases[i], &objs[i], gencodes[i]);
                results
                    .lock()
                    .unwrap()
                    .push((i, k, deps, t.elapsed().as_secs_f64()));
            });
        }
    });
    let mut compiled: Vec<(String, f64)> = Vec::new();
    for (i, k, deps, secs) in results.into_inner().unwrap() {
        full[i] = Some(k);
        dep_lists[i] = deps;
        compiled.push((
            sources[i].file_name().unwrap().to_string_lossy().into_owned(),
            secs,
        ));
    }
    compiled.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    // a header outside the kernel dir, the CUDA toolkit and /usr (a -I the
    // flags added) must also re-run this script when it changes
    let mut seen = std::collections::BTreeSet::new();
    for d in dep_lists.iter().flatten() {
        let p = Path::new(d);
        let foreign = !p.starts_with(&ctx.kernel_dir) && !p.starts_with(&cuda) && !p.starts_with("/usr/");
        if foreign && seen.insert(d.clone()) {
            println!("cargo:rerun-if-changed={d}");
        }
    }

    // ---- KERNEL_ID (#99) -------------------------------------------------
    // The digest of every kernel's canonical SASS, per kernel and not per
    // object, so it equals `tools/sasscmp`'s notion of IDENTICAL.  Each
    // object's lines live in a cache sidecar keyed by its full key and by the
    // script's own digest (an edit to tools/sasscmp recomputes every sidecar).
    let sasscmp = manifest
        .join("../../tools/sasscmp")
        .canonicalize()
        .unwrap_or_else(|e| panic!("tenyak-cuda: KERNEL_ID needs tools/sasscmp: {e}"));
    println!("cargo:rerun-if-changed={}", sasscmp.display());
    let sasscmp_digest = ctx.file_digest(&sasscmp);
    // nvcc may come from PATH, and then cuda_root() is only a guess: prefer the
    // toolkit's own cuobjdump when it is really there, else the one on PATH.
    let cuobjdump = {
        let p = cuda.join("bin/cuobjdump");
        if p.exists() { p } else { PathBuf::from("cuobjdump") }
    };
    let kid_path = |i: usize| ctx.cache.join(format!("{}.{}.kid", full[i].as_ref().unwrap(), sasscmp_digest));
    let obj_str = |i: usize| objs[i].to_string_lossy().into_owned();
    let missing: Vec<usize> = (0..objs.len()).filter(|&i| !kid_path(i).exists()).collect();
    let kid_fail = |what: &str, stderr: &str| -> ! {
        panic!("tenyak-cuda: KERNEL_ID needs python3 and cuobjdump ({what}): {stderr}")
    };
    if !missing.is_empty() {
        let mut args: Vec<String> =
            vec!["--kernel-lines".into(), "--cuobjdump".into(), cuobjdump.to_string_lossy().into_owned()];
        args.extend(missing.iter().map(|&i| obj_str(i)));
        let out = Command::new("python3")
            .arg(&sasscmp)
            .args(&args)
            .output()
            .unwrap_or_else(|e| kid_fail(&cuobjdump.display().to_string(), &e.to_string()));
        if !out.status.success() {
            kid_fail(&cuobjdump.display().to_string(), String::from_utf8_lossy(&out.stderr).trim());
        }
        // split per `== <path>`; every requested object must appear exactly
        // once and nothing else may, so a sidecar is never written empty by
        // accident
        let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
        let mut blocks: HashMap<String, Vec<&str>> = HashMap::new();
        let mut cur: Option<&str> = None;
        for line in stdout.lines() {
            if let Some(p) = line.strip_prefix("== ") {
                if blocks.insert(p.to_string(), Vec::new()).is_some() {
                    panic!("tenyak-cuda: KERNEL_ID: {p} appears twice in the sasscmp output");
                }
                cur = Some(p);
            } else if let Some(p) = cur {
                blocks.get_mut(p).unwrap().push(line);
            } else {
                panic!("tenyak-cuda: KERNEL_ID: sasscmp output before any `== <path>`: {line:?}");
            }
        }
        let want: Vec<String> = missing.iter().map(|&i| obj_str(i)).collect();
        for w in &want {
            if !blocks.contains_key(w.as_str()) {
                panic!("tenyak-cuda: KERNEL_ID: {w} is missing from the sasscmp output");
            }
        }
        for p in blocks.keys() {
            if !want.iter().any(|w| w == p) {
                panic!("tenyak-cuda: KERNEL_ID: unexpected object {p} in the sasscmp output");
            }
        }
        for &i in &missing {
            let p = kid_path(i);
            let t = ctx.tmp(&p);
            let body: String = blocks[obj_str(i).as_str()].iter().map(|l| format!("{l}\n")).collect();
            fs::write(&t, body).unwrap_or_else(|e| panic!("tenyak-cuda: KERNEL_ID: write {}: {e}", t.display()));
            fs::rename(&t, &p).unwrap_or_else(|e| panic!("tenyak-cuda: KERNEL_ID: rename {}: {e}", p.display()));
        }
    }
    let mut cargs: Vec<String> = vec!["--combine".into()];
    cargs.extend((0..objs.len()).map(|i| kid_path(i).to_string_lossy().into_owned()));
    let cout = Command::new("python3")
        .arg(&sasscmp)
        .args(&cargs)
        .output()
        .unwrap_or_else(|e| kid_fail(&cuobjdump.display().to_string(), &e.to_string()));
    if !cout.status.success() {
        kid_fail(&cuobjdump.display().to_string(), String::from_utf8_lossy(&cout.stderr).trim());
    }
    let kernel_id = String::from_utf8_lossy(&cout.stdout).trim().to_string();
    if kernel_id.len() != 64 || !kernel_id.bytes().all(|b| b.is_ascii_hexdigit()) {
        kid_fail(&cuobjdump.display().to_string(), &format!("sasscmp printed {kernel_id:?}"));
    }
    let bytes: Vec<String> = (0..32).map(|i| format!("0x{}", &kernel_id[2 * i..2 * i + 2])).collect();
    let kid_rs = out_dir.join("kernel_id.rs");
    let tkid = ctx.tmp(&kid_rs);
    fs::write(&tkid, format!("pub const KERNEL_ID: [u8; 32] = [{}];\n", bytes.join(", ")))
        .unwrap_or_else(|e| panic!("write {}: {e}", tkid.display()));
    fs::rename(&tkid, &kid_rs).unwrap_or_else(|e| panic!("rename {}: {e}", kid_rs.display()));

    // the archive is rewritten only when the set of (file, key) changed
    let archive = out_dir.join("libtenyak_kernels.a");
    let keys_file = out_dir.join("archive.keys");
    let mut keys = String::new();
    for (i, o) in objs.iter().enumerate() {
        keys += &format!(
            "{} {}\n",
            o.file_name().unwrap().to_string_lossy(),
            full[i].as_ref().unwrap()
        );
    }
    if archive.exists() && fs::read_to_string(&keys_file).ok().as_deref() == Some(&keys) {
        // up to date
    } else {
        let tarch = ctx.tmp(&archive);
        let _ = fs::remove_file(&tarch); // `ar` would update an old temp in place
        let status = Command::new("ar")
            .arg("rcsD")
            .arg(&tarch)
            .args(&objs)
            .status()
            .expect("failed to run ar");
        assert!(status.success(), "ar failed");
        fs::rename(&tarch, &archive).expect("archive rename");
        let tk = ctx.tmp(&keys_file);
        fs::File::create(&tk)
            .and_then(|mut f| f.write_all(keys.as_bytes()))
            .expect("write archive.keys");
        fs::rename(&tk, &keys_file).expect("keys rename");
    }

    // visible with `cargo build -vv` and in target/*/build/tenyak-cuda/*/output
    println!(
        "tenyak-cuda: {}/{} kernels from cache ({} compiled{}); lookup {:.2} s, {} jobs; cache {}; OUT_DIR {}; kernel_id {}",
        sources.len() - compiled.len(),
        sources.len(),
        compiled.len(),
        if compiled.is_empty() {
            String::new()
        } else {
            format!(
                ": {}",
                compiled
                    .iter()
                    .map(|(n, s)| format!("{n} ({s:.1} s)"))
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        },
        lookup_secs,
        jobs,
        ctx.cache.display(),
        out_dir.display(),
        kernel_id
    );

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=tenyak_kernels");
    println!(
        "cargo:rustc-link-search=native={}",
        cuda.join("lib64").display()
    );
    for lib in ["cudart", "cublasLt", "cublas"] {
        println!("cargo:rustc-link-lib=dylib={lib}");
    }
    println!("cargo:rustc-link-lib=dylib=stdc++");
}
