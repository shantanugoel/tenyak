//! The engine flags every bench and check binary takes, parsed once into [`EngineOptions`].
//!
//! `main` calls [`init`] right after `knobs::scan()`.  It *removes* these flags from the argument
//! list, so each binary's own parsing never sees them:
//!
//! | flag | meaning |
//! |---|---|
//! | `--kv-cache-dtype bf16\|fp8\|nvfp4` | KV cache format |
//! | `--kv-cache-gb G` | pooled KV budget (0: dense) |
//! | `--drafter mtp\|off\|dflash2` | default `mtp`: the checkpoint's own drafter, no DFlash2 (not the server's `auto`) |
//! | `--drafter-dir DIR` | the DFlash2 checkpoint, with `dflash2`; else the one next to the model |
//! | `--mtp-head` | with `dflash2`: keep the MTP head beside the planned DFlash2 |
//! | `--spec-k N` | draft length, 0..=7 (0: no speculation) |
//! | `--print-options` | print the first engine's spec as JSON and exit before any weight opens |
//! | `--slots N`, `--max-len N` | only where [`Accept`] says so: a check's section sizes are pinned |
//!
//! The library never reads what was parsed here; binaries do, through [`options`], [`serving`],
//! [`build`] and the accessors.

use std::path::Path;
use std::sync::OnceLock;

use tenyak_cuda::kernels::KvDtype;
use tenyak_model::ModelConfig;

use crate::options::{effective_spec_k, DrafterPlan, EngineOptions};
use crate::scheduler::SPEC_MAX_K;
use crate::Engine;

pub mod driver;

/// Which sizing flags a binary takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Accept {
    pub slots: bool,
    pub max_len: bool,
}

impl Accept {
    pub const NONE: Accept = Accept { slots: false, max_len: false };
    pub const SLOTS: Accept = Accept { slots: true, max_len: false };
    pub const SIZING: Accept = Accept { slots: true, max_len: true };
}

/// The sizing overrides that were given.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Sizing {
    pub slots: Option<usize>,
    pub max_len: Option<usize>,
}

/// How the drafter was asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Drafter {
    Plan(DrafterPlan),
    /// `--drafter dflash2` without a directory: look next to the model.
    Find { head: bool },
}

#[derive(Clone, Debug)]
struct Flags {
    kv_dtype: Option<KvDtype>,
    kv_pool: Option<usize>,
    drafter: Drafter,
    spec_k: Option<usize>,
    sizing: Sizing,
    print_options: bool,
}

static FLAGS: OnceLock<Flags> = OnceLock::new();

fn exit_usage(why: String) -> ! {
    eprintln!("{why}");
    std::process::exit(2);
}

/// Parse and remove the engine flags from `args`.  Exits 2 on a repeated or malformed flag or a
/// sizing flag the binary does not take.
pub fn init(args: &mut Vec<String>, accept: Accept) {
    match parse(args, accept) {
        Ok(f) => {
            let _ = FLAGS.set(f);
        }
        Err(e) => exit_usage(e),
    }
}

fn flags() -> &'static Flags {
    FLAGS.get_or_init(|| parse(&mut Vec::new(), Accept::NONE).unwrap_or_else(|e| exit_usage(e)))
}

fn parse(args: &mut Vec<String>, accept: Accept) -> Result<Flags, String> {
    let mut kv_dtype = None;
    let mut kv_pool = None;
    let mut drafter: Option<String> = None;
    let mut drafter_dir: Option<String> = None;
    let mut mtp_head = None;
    let mut spec_k = None;
    let mut sizing = Sizing::default();
    let mut print_options = None;

    fn once<T>(slot: &mut Option<T>, v: T, flag: &str) -> Result<(), String> {
        if slot.replace(v).is_some() {
            return Err(format!("{flag}: given twice"));
        }
        Ok(())
    }
    let mut rest = Vec::with_capacity(args.len());
    let mut it = std::mem::take(args).into_iter();
    while let Some(flag) = it.next() {
        let value = |it: &mut std::vec::IntoIter<String>| it.next().ok_or_else(|| format!("{flag} needs a value"));
        let count = |v: String| v.parse::<usize>().map_err(|_| format!("{flag}: not a number: {v:?}"));
        match flag.as_str() {
            "--kv-cache-dtype" => {
                let v = value(&mut it)?;
                let d = KvDtype::parse(&v).map_err(|e| format!("{flag}: {e}"))?;
                once(&mut kv_dtype, d, &flag)?;
            }
            "--kv-cache-gb" => {
                let v = value(&mut it)?;
                let gb = v.parse::<f64>().ok().filter(|g| g.is_finite() && *g >= 0.0);
                let gb = gb.ok_or_else(|| format!("{flag}: not a non-negative number: {v:?}"))?;
                once(&mut kv_pool, crate::kvpool::gib_bytes(gb), &flag)?;
            }
            "--drafter" => {
                let v = value(&mut it)?;
                if !matches!(v.as_str(), "mtp" | "off" | "dflash2") {
                    return Err(format!("{flag}: unknown drafter {v:?} (mtp, off or dflash2)"));
                }
                once(&mut drafter, v, &flag)?;
            }
            "--drafter-dir" => {
                let v = value(&mut it)?;
                once(&mut drafter_dir, v, &flag)?;
            }
            "--mtp-head" => once(&mut mtp_head, (), &flag)?,
            "--spec-k" => {
                let k = count(value(&mut it)?)?;
                if k > SPEC_MAX_K {
                    return Err(format!("{flag}: 0..={SPEC_MAX_K}, got {k}"));
                }
                once(&mut spec_k, k, &flag)?;
            }
            "--slots" | "--max-len" => {
                let (ok, slot) = match flag.as_str() {
                    "--slots" => (accept.slots, &mut sizing.slots),
                    _ => (accept.max_len, &mut sizing.max_len),
                };
                if !ok {
                    return Err(format!("{flag}: this binary's sizes are fixed"));
                }
                let n = count(value(&mut it)?)?;
                if n == 0 {
                    return Err(format!("{flag}: at least 1"));
                }
                once(slot, n, &flag)?;
            }
            "--print-options" => once(&mut print_options, (), &flag)?,
            _ => rest.push(flag),
        }
    }
    *args = rest;

    let dflash2 = drafter.as_deref() == Some("dflash2");
    if mtp_head.is_some() && !dflash2 {
        return Err("--mtp-head needs --drafter dflash2".into());
    }
    if drafter_dir.is_some() && !dflash2 {
        return Err("--drafter-dir needs --drafter dflash2".into());
    }

    let drafter = match drafter.as_deref().map(|d| (d, drafter_dir)) {
        None | Some(("mtp", _)) => Drafter::Plan(DrafterPlan::head()),
        Some(("off", _)) => Drafter::Plan(DrafterPlan::off()),
        Some((_, Some(dir))) if mtp_head.is_some() => Drafter::Plan(DrafterPlan::dflash2_with_head(dir)),
        Some((_, Some(dir))) => Drafter::Plan(DrafterPlan::dflash2(dir)),
        Some((_, None)) => Drafter::Find { head: mtp_head.is_some() },
    };
    Ok(Flags {
        kv_dtype,
        kv_pool: kv_pool.flatten(),
        drafter,
        spec_k,
        sizing,
        print_options: print_options.is_some(),
    })
}

/// The drafter asked for, for a model in `model_dir`.
pub fn drafter(model_dir: &Path) -> DrafterPlan {
    let f = flags();
    match &f.drafter {
        Drafter::Plan(p) => p.clone(),
        Drafter::Find { head } => {
            let cfg = ModelConfig::from_dir(model_dir).unwrap_or_else(|e| exit_usage(e));
            let dir = crate::drafter::find_dflash2(model_dir, Some(cfg.common.unpadded_vocab_size))
                .unwrap_or_else(|| exit_usage("--drafter dflash2: no DFlash2 checkpoint next to the model: pass --drafter-dir".into()));
            if *head {
                DrafterPlan::dflash2_with_head(dir)
            } else {
                DrafterPlan::dflash2(dir)
            }
        }
    }
}

/// `--kv-cache-dtype`, bf16 by default.
pub fn kv_dtype() -> KvDtype {
    flags().kv_dtype.unwrap_or(KvDtype::Bf16)
}

/// The KV format the engine built for `model` will use: the flag when given,
/// else the model architecture's default (`NemoChonk` plans fp8).
pub fn effective_kv_dtype(model: &ModelConfig) -> KvDtype {
    flags().kv_dtype.unwrap_or(model.caps().default_kv_dtype)
}

/// `--kv-cache-gb` in bytes; `None`: dense.
pub fn kv_pool() -> Option<usize> {
    flags().kv_pool
}

/// The draft length an engine built here starts with.
pub fn spec_k() -> usize {
    effective_spec_k(flags().spec_k)
}

/// The `--slots` / `--max-len` that were given.
pub fn sizing() -> Sizing {
    flags().sizing
}

fn fill(opts: EngineOptions) -> EngineOptions {
    let dir = opts.model_dir.clone();
    opts.kv_dtype_override(flags().kv_dtype).kv_pool(kv_pool()).drafter(drafter(&dir)).spec_k(flags().spec_k)
}

/// A binary's own sizes with the parsed engine flags.
pub fn options(model_dir: &Path, max_tokens: usize, slots: usize, max_len: usize, logits_rows: usize) -> EngineOptions {
    fill(EngineOptions::new(model_dir, max_tokens, slots, max_len, logits_rows))
}

/// The server's sizing ([`EngineOptions::serving`]) with the parsed engine flags.
pub fn serving(model_dir: &Path, slots: usize, max_len: usize, row_budget: usize) -> EngineOptions {
    fill(EngineOptions::serving(model_dir, slots, max_len, row_budget))
}

/// Resolve and build.  A refusal made before any weight is opened exits 2 with its one line;
/// `--print-options` prints the spec and exits 0.
pub fn build(opts: EngineOptions) -> Result<Engine, String> {
    let spec = opts.resolve().unwrap_or_else(|e| exit_usage(e));
    if flags().print_options {
        println!("{}", serde_json::to_string_pretty(&spec.to_json()).expect("options JSON"));
        std::process::exit(0);
    }
    Engine::build(&spec)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(args: &str, accept: Accept) -> Result<(Flags, Vec<String>), String> {
        let mut args: Vec<String> = args.split_whitespace().map(str::to_string).collect();
        parse(&mut args, accept).map(|f| (f, args))
    }

    #[test]
    fn flags_are_stripped_wherever_they_are() {
        let (f, rest) = run(
            "bin --kv-cache-gb 2 model --decode 8 --spec-k 0 --print-options --kv-cache-dtype fp8 tail",
            Accept::NONE,
        )
        .unwrap();
        assert_eq!(rest, ["bin", "model", "--decode", "8", "tail"]);
        assert_eq!((f.kv_pool, f.kv_dtype, f.spec_k, f.print_options), (Some(2 << 30), Some(KvDtype::Fp8), Some(0), true));
        assert_eq!(f.drafter, Drafter::Plan(DrafterPlan::head()));
    }

    #[test]
    fn drafter_shapes() {
        let plan = |a: &str| run(a, Accept::NONE).map(|(f, _)| f.drafter);
        assert_eq!(plan("--drafter off"), Ok(Drafter::Plan(DrafterPlan::off())));
        assert_eq!(plan("--drafter mtp"), Ok(Drafter::Plan(DrafterPlan::head())));
        assert_eq!(plan("--drafter dflash2 --drafter-dir d"), Ok(Drafter::Plan(DrafterPlan::dflash2("d"))));
        assert_eq!(
            plan("--mtp-head --drafter-dir d --drafter dflash2"),
            Ok(Drafter::Plan(DrafterPlan::dflash2_with_head("d")))
        );
        assert_eq!(plan("--drafter dflash2"), Ok(Drafter::Find { head: false }));
    }

    #[test]
    fn refusals() {
        for bad in [
            "--spec-k 8",
            "--spec-k x",
            "--spec-k",
            "--drafter mtp --mtp-head",
            "--mtp-head",
            "--drafter-dir d",
            "--drafter auto",
            "--drafter off --drafter off",
            "--kv-cache-gb -1",
            "--kv-cache-dtype int4",
            "--slots 4",
            "--max-len 8",
        ] {
            assert!(run(bad, Accept::NONE).is_err(), "{bad}");
        }
        assert!(run("--slots 4 --max-len 8", Accept::SIZING).is_ok());
        assert!(run("--slots 4", Accept::SLOTS).is_ok());
        assert!(run("--max-len 8", Accept::SLOTS).is_err());
        assert!(run("--slots 0", Accept::SLOTS).is_err());
        let (f, rest) = run("--slots 3 --max-len 9 x", Accept::SIZING).unwrap();
        assert_eq!((f.sizing, rest), (Sizing { slots: Some(3), max_len: Some(9) }, vec!["x".to_string()]));
    }

    #[test]
    fn defaults_and_spellings() {
        let (f, _) = run("", Accept::NONE).unwrap();
        assert_eq!((f.kv_dtype, f.kv_pool, f.spec_k, f.print_options), (None, None, None, false));
        assert_eq!(f.drafter, Drafter::Plan(DrafterPlan::head()));
        let (f, _) = run("--kv-cache-gb 0 --kv-cache-dtype e4m3 --spec-k 7", Accept::NONE).unwrap();
        assert_eq!((f.kv_dtype, f.kv_pool, f.spec_k), (Some(KvDtype::Fp8), None, Some(SPEC_MAX_K)));
    }
}
