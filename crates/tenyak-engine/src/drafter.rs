//! Which speculative drafter a server runs (#57): DFlash2 when its checkpoint
//! is present, the MTP head otherwise.
//!
//! The choice lives in the servers (`tenyak-serve`, `memplan`), never in the
//! engine: every check and bench binary stays environment-driven
//! (`TENYAK_DFLASH`, `TENYAK_MTP`), so `tools/gate`'s MTP rows keep running
//! the MTP head.  [`resolve`] is pure (the environment's values are passed in),
//! so the table below is unit-tested without touching it.
//!
//! | choice | Qwen4 result |
//! |---|---|
//! | `Dflash2` | `dir_flag`, else `TENYAK_DFLASH`, else [`find_dflash2`]; none of them: an error |
//! | `Mtp` | the MTP head |
//! | `Off` | no drafter (and no head) |
//! | `Auto` | `dir_flag`, else `TENYAK_DFLASH`, else a valid [`find_dflash2`], else the MTP head |
//!
//! `TENYAK_MTP` (`1`/`0`) only overrides whether the head is built under
//! `Auto`; an explicit `--drafter` always wins over it.  Inkling-2 keeps its own
//! DSpark drafter, which this module does not touch.

use std::path::{Path, PathBuf};
use std::str::FromStr;

use tenyak_model::{ModelArch, ModelConfig};

/// What was asked for (`--drafter`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DrafterChoice {
    #[default]
    Auto,
    Dflash2,
    Mtp,
    Off,
}

impl FromStr for DrafterChoice {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "auto" => Ok(Self::Auto),
            "dflash2" | "dflash" => Ok(Self::Dflash2),
            "mtp" => Ok(Self::Mtp),
            "off" | "none" => Ok(Self::Off),
            other => Err(format!("unknown drafter {other:?} (auto, dflash2, mtp or off)")),
        }
    }
}

/// What will run.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Kind {
    /// The DFlash2 drafter in this directory.
    Dflash2(PathBuf),
    /// The checkpoint's own drafter: the MTP head (Qwen4), or whatever the
    /// engine builds on its own (Inkling-2's DSpark).
    Mtp,
    /// Speculation off.
    Off,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resolved {
    pub kind: Kind,
    /// Whether to build the MTP head and promote its weights; `None`: the
    /// engine's own default (`mtp_head_wanted`, from the environment).  Must
    /// be known before the engine opens its weight store.
    pub include_mtp: Option<bool>,
    /// Why, for the startup line.
    pub why: String,
}

impl Resolved {
    /// The `drafter:` startup line, given the name the engine reports for its
    /// active drafter (`none` when the checkpoint has no drafter at all).
    pub fn describe(&self, active: &str, block: Option<usize>) -> String {
        let b = block.map(|b| format!(", block {b}")).unwrap_or_default();
        match &self.kind {
            Kind::Dflash2(d) => format!("drafter: {active} ({}{b}; {})", d.display(), self.why),
            Kind::Mtp => format!("drafter: {active} ({})", self.why),
            Kind::Off => format!("drafter: off ({})", self.why),
        }
    }
}

/// The DFlash2 checkpoint next to a model: `<model>/dflash2`, then
/// `<model>/../dflash2`.
pub fn find_dflash2(model_dir: &Path) -> Option<PathBuf> {
    let inside = model_dir.join("dflash2");
    let sibling = model_dir.parent().map(|p| p.join("dflash2"));
    std::iter::once(inside).chain(sibling).find(|d| looks_like_dflash2(d, None))
}

/// Whether `dir` holds a DFlash2 checkpoint the engine can load: a
/// `model.safetensors` and a `config.json` of the shapes `dflash.rs` is built
/// for (hidden 2048, 5 layers, FFN 6144) and, when `vocab` is given, the
/// target's vocabulary.
pub fn looks_like_dflash2(dir: &Path, vocab: Option<usize>) -> bool {
    if !dir.join("model.safetensors").is_file() {
        return false;
    }
    let Ok(text) = std::fs::read_to_string(dir.join("config.json")) else { return false };
    let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) else { return false };
    let num = |k: &str| v.get(k).and_then(|x| x.as_u64());
    num("hidden_size") == Some(2048)
        && num("num_hidden_layers") == Some(5)
        && num("intermediate_size") == Some(6144)
        && vocab.is_none_or(|n| num("vocab_size") == Some(n as u64))
}

fn env_flag(v: Option<&str>) -> Option<bool> {
    match v {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("true") => Some(true),
        Some(v) if v == "0" || v.eq_ignore_ascii_case("false") => Some(false),
        _ => None,
    }
}

/// Decide the drafter.  `dir_flag` is `--drafter-dir`; `env_dflash` and
/// `env_mtp` the values of `TENYAK_DFLASH` and `TENYAK_MTP`.
pub fn resolve(
    model_dir: &Path,
    cfg: &ModelConfig,
    choice: DrafterChoice,
    dir_flag: Option<&Path>,
    env_dflash: Option<&str>,
    env_mtp: Option<&str>,
) -> Result<Resolved, String> {
    let vocab = Some(cfg.common.unpadded_vocab_size);
    if cfg.common.arch != ModelArch::Qwen4Moe {
        // Inkling-2 keeps DSpark; a DFlash2 request cannot be honoured
        // (`enable_dflash` refuses it too).
        let asked = choice == DrafterChoice::Dflash2 || dir_flag.is_some() || env_dflash.is_some();
        if asked && choice != DrafterChoice::Off {
            return Err("DFlash2 drafter is only supported for Qwen4Moe".into());
        }
        return Ok(match choice {
            DrafterChoice::Off => Resolved { kind: Kind::Off, include_mtp: None, why: "--drafter off".into() },
            _ => Resolved { kind: Kind::Mtp, include_mtp: None, why: "the checkpoint's own drafter".into() },
        });
    }
    let dflash = |dir: PathBuf, why: String| Resolved {
        kind: Kind::Dflash2(dir),
        // Only `Auto` lets TENYAK_MTP=1 keep the head beside DFlash2 (diagnostics).
        include_mtp: Some(choice == DrafterChoice::Auto && env_flag(env_mtp) == Some(true)),
        why,
    };
    match choice {
        DrafterChoice::Off => {
            Ok(Resolved { kind: Kind::Off, include_mtp: Some(false), why: "--drafter off".into() })
        }
        DrafterChoice::Mtp => {
            Ok(Resolved { kind: Kind::Mtp, include_mtp: Some(true), why: "--drafter mtp".into() })
        }
        DrafterChoice::Dflash2 => {
            if let Some(d) = dir_flag {
                return Ok(dflash(d.to_path_buf(), "--drafter-dir".into()));
            }
            if let Some(d) = env_dflash {
                return Ok(dflash(PathBuf::from(d), "TENYAK_DFLASH".into()));
            }
            match find_dflash2(model_dir) {
                Some(d) => Ok(dflash(d, "found next to the model".into())),
                None => Err(format!(
                    "no DFlash2 checkpoint at {} or {}: pass --drafter-dir",
                    model_dir.join("dflash2").display(),
                    model_dir.parent().unwrap_or(model_dir).join("dflash2").display()
                )),
            }
        }
        DrafterChoice::Auto => {
            if let Some(d) = dir_flag {
                return Ok(dflash(d.to_path_buf(), "--drafter-dir".into()));
            }
            if let Some(d) = env_dflash {
                return Ok(dflash(PathBuf::from(d), "TENYAK_DFLASH".into()));
            }
            let sibling = [model_dir.join("dflash2"), model_dir.parent().unwrap_or(model_dir).join("dflash2")];
            if let Some(d) = sibling.iter().find(|d| looks_like_dflash2(d, vocab)) {
                return Ok(dflash(d.clone(), "found next to the model".into()));
            }
            let why = format!(
                "no DFlash2 checkpoint at {} or {}",
                sibling[0].display(),
                sibling[1].display()
            );
            Ok(match env_flag(env_mtp) {
                Some(false) => Resolved {
                    kind: Kind::Off,
                    include_mtp: Some(false),
                    why: "TENYAK_MTP=0 and no DFlash2 checkpoint".into(),
                },
                _ => Resolved { kind: Kind::Mtp, include_mtp: Some(true), why },
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("tenyak-drafter-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn fake_dflash(dir: &Path, vocab: usize) {
        std::fs::create_dir_all(dir).unwrap();
        std::fs::write(
            dir.join("config.json"),
            format!(
                r#"{{"hidden_size":2048,"num_hidden_layers":5,"intermediate_size":6144,"vocab_size":{vocab}}}"#
            ),
        )
        .unwrap();
        std::fs::write(dir.join("model.safetensors"), b"x").unwrap();
    }

    /// A Qwen4-shaped target config of this vocabulary (the tiny test model's
    /// config, with the vocabulary the fake drafters name).
    fn target(root: &Path, vocab: usize) -> (PathBuf, ModelConfig) {
        let m = root.join("qwen4");
        std::fs::create_dir_all(&m).unwrap();
        let mut v: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(
                Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/oracle/tiny-model-mtp/config.json"),
            )
            .unwrap(),
        )
        .unwrap();
        let t = if v.get("text_config").is_some() { &mut v["text_config"] } else { &mut v };
        t["vocab_size"] = vocab.into();
        std::fs::write(m.join("config.json"), v.to_string()).unwrap();
        let cfg = ModelConfig::from_dir(&m).unwrap();
        (m, cfg)
    }

    #[test]
    fn choices_parse() {
        assert_eq!("auto".parse(), Ok(DrafterChoice::Auto));
        assert_eq!("dflash2".parse(), Ok(DrafterChoice::Dflash2));
        assert_eq!("mtp".parse(), Ok(DrafterChoice::Mtp));
        assert_eq!("off".parse(), Ok(DrafterChoice::Off));
        assert!("eagle".parse::<DrafterChoice>().is_err());
    }

    #[test]
    fn the_resolution_table() {
        let root = tmpdir("table");
        let (m, cfg) = target(&root, 4096);
        let vocab = cfg.common.unpadded_vocab_size;
        let resolve = |c, flag: Option<&Path>, env: Option<&str>, mtp: Option<&str>| resolve(&m, &cfg, c, flag, env, mtp);

        // nothing next to the model: auto falls back to the head
        let r = resolve(DrafterChoice::Auto, None, None, None).unwrap();
        assert_eq!((r.kind.clone(), r.include_mtp), (Kind::Mtp, Some(true)));
        assert!(r.why.contains("no DFlash2 checkpoint"), "{}", r.why);
        // an explicit dflash2 with nothing to load is an error
        assert!(resolve(DrafterChoice::Dflash2, None, None, None).unwrap_err().contains("--drafter-dir"));

        // a checkpoint of another vocabulary is not ours
        fake_dflash(&root.join("dflash2"), vocab + 1);
        assert_eq!(resolve(DrafterChoice::Auto, None, None, None).unwrap().kind, Kind::Mtp);
        // inside the model directory wins over the sibling
        fake_dflash(&root.join("dflash2"), vocab);
        let r = resolve(DrafterChoice::Auto, None, None, None).unwrap();
        assert_eq!(r.kind, Kind::Dflash2(root.join("dflash2")));
        assert_eq!(r.include_mtp, Some(false));
        fake_dflash(&m.join("dflash2"), vocab);
        assert_eq!(resolve(DrafterChoice::Auto, None, None, None).unwrap().kind, Kind::Dflash2(m.join("dflash2")));

        // precedence: --drafter-dir > TENYAK_DFLASH > a sibling
        let other = root.join("elsewhere");
        let r = resolve(DrafterChoice::Auto, Some(&other), Some("/env/dflash"), None).unwrap();
        assert_eq!(r.kind, Kind::Dflash2(other.clone()));
        let r = resolve(DrafterChoice::Auto, None, Some("/env/dflash"), None).unwrap();
        assert_eq!(r.kind, Kind::Dflash2(PathBuf::from("/env/dflash")));
        // a garbage directory is used when it is named, and not when it is guessed
        std::fs::write(m.join("dflash2/config.json"), "{}").unwrap();
        std::fs::remove_dir_all(root.join("dflash2")).unwrap();
        assert_eq!(resolve(DrafterChoice::Auto, None, None, None).unwrap().kind, Kind::Mtp);

        // explicit choices ignore what is next to the model
        fake_dflash(&root.join("dflash2"), vocab);
        let r = resolve(DrafterChoice::Mtp, None, None, None).unwrap();
        assert_eq!((r.kind, r.include_mtp), (Kind::Mtp, Some(true)));
        let r = resolve(DrafterChoice::Off, None, None, None).unwrap();
        assert_eq!((r.kind, r.include_mtp), (Kind::Off, Some(false)));
        let r = resolve(DrafterChoice::Dflash2, Some(&other), None, None).unwrap();
        assert_eq!((r.kind, r.include_mtp), (Kind::Dflash2(other), Some(false)));

        // TENYAK_MTP only matters to auto
        let r = resolve(DrafterChoice::Auto, None, None, None).unwrap();
        assert_eq!(r.include_mtp, Some(false), "no head beside a found DFlash2 ...");
        let r = resolve(DrafterChoice::Auto, None, None, Some("1")).unwrap();
        assert_eq!(r.include_mtp, Some(true), "... unless TENYAK_MTP=1 asks for it");
        let r = resolve(DrafterChoice::Dflash2, None, None, Some("1")).unwrap();
        assert_eq!(r.include_mtp, Some(false), "--drafter dflash2 beats TENYAK_MTP=1");
        let r = resolve(DrafterChoice::Mtp, None, None, Some("0")).unwrap();
        assert_eq!(r.include_mtp, Some(true), "--drafter mtp beats TENYAK_MTP=0");
        std::fs::remove_dir_all(root.join("dflash2")).unwrap();
        std::fs::remove_dir_all(m.join("dflash2")).unwrap();
        let r = resolve(DrafterChoice::Auto, None, None, Some("0")).unwrap();
        assert_eq!((r.kind, r.include_mtp), (Kind::Off, Some(false)));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn startup_line() {
        let r = Resolved { kind: Kind::Dflash2("models/dflash2".into()), include_mtp: Some(false), why: "found next to the model".into() };
        assert_eq!(r.describe("dflash2", Some(8)), "drafter: dflash2 (models/dflash2, block 8; found next to the model)");
        let r = Resolved { kind: Kind::Mtp, include_mtp: Some(true), why: "--drafter mtp".into() };
        assert_eq!(r.describe("mtp", None), "drafter: mtp (--drafter mtp)");
    }
}
