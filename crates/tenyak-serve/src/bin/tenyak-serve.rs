//! The server binary.
//!
//! ```text
//! tenyak-serve --model models/qwen4-35b-a3b [--tokenizer DIR] [--listen ADDR]
//! ```
//!
//! See `crates/tenyak-serve/README.md` for the full flag list and for how to run
//! it against the tiny oracle model.

use std::path::PathBuf;
use std::sync::Arc;

use tenyak_serve::api::{Api, ModelDefaults};
use tenyak_serve::http::Server;
use tenyak_serve::images::{ImageProcessor, NoImageProcessor, QwenImageProcessor};
use tenyak_serve::worker::{self, EngineConfig};
use tenyak_model::Config;
use tenyak_tokenizer::Tokenizer;

struct Args {
    model: PathBuf,
    tokenizer: PathBuf,
    listen: String,
    slots: usize,
    max_len: usize,
    row_budget: usize,
    prefill_chunk: usize,
    model_id: String,
    vision: bool,
    vision_max_patches: usize,
    default_max_tokens: usize,
    max_max_tokens: usize,
    max_conns: usize,
}

fn usage() -> ! {
    eprintln!(
        "usage: tenyak-serve --model DIR [options]

  --model DIR               checkpoint directory (weights + config.json)
  --tokenizer DIR           tokenizer directory (default: --model)
  --listen ADDR             default 127.0.0.1:8080
  --model-id NAME           the id /v1/models reports (default: the directory name)
  --slots N                 concurrent sequences (default 4)
  --max-len N               context length per sequence (default 8192)
  --row-budget N            rows one scheduler step may feed (default 16384)
  --prefill-chunk N         prompt tokens per sequence per step while other
                            sequences are decoding (default 1024); with none
                            decoding a prompt gets the whole row budget
  --vision                  build the vision tower and accept PNG/JPEG image_url parts
  --vision-max-patches N    patches the tower allocates for (default 4096); a
                            larger image is scaled down to fit
  --default-max-tokens N    when a request does not say (default 512)
  --max-max-tokens N        upper bound on max_tokens (default 4096)
  --max-conns N             concurrent connections (default 64)"
    );
    std::process::exit(2);
}

fn parse() -> Args {
    let argv: Vec<String> = std::env::args().collect();
    let mut a = Args {
        model: PathBuf::new(),
        tokenizer: PathBuf::new(),
        listen: "127.0.0.1:8080".into(),
        slots: 4,
        max_len: 8192,
        row_budget: 16384,
        prefill_chunk: 1024,
        model_id: String::new(),
        vision: false,
        vision_max_patches: 4096,
        default_max_tokens: 512,
        max_max_tokens: 4096,
        max_conns: 64,
    };
    let mut i = 1;
    while i < argv.len() {
        let flag = argv[i].as_str();
        let value = |i: &mut usize| -> String {
            *i += 1;
            argv.get(*i).cloned().unwrap_or_else(|| {
                eprintln!("{flag} needs a value");
                usage()
            })
        };
        match flag {
            "--model" => a.model = PathBuf::from(value(&mut i)),
            "--tokenizer" => a.tokenizer = PathBuf::from(value(&mut i)),
            "--listen" => a.listen = value(&mut i),
            "--model-id" => a.model_id = value(&mut i),
            "--slots" => a.slots = value(&mut i).parse().expect("slots"),
            "--max-len" => a.max_len = value(&mut i).parse().expect("max-len"),
            "--row-budget" => a.row_budget = value(&mut i).parse().expect("row-budget"),
            "--prefill-chunk" => a.prefill_chunk = value(&mut i).parse().expect("prefill-chunk"),
            "--vision" => a.vision = true,
            "--vision-max-patches" => {
                a.vision_max_patches = value(&mut i).parse().expect("vision-max-patches")
            }
            "--default-max-tokens" => {
                a.default_max_tokens = value(&mut i).parse().expect("default-max-tokens")
            }
            "--max-max-tokens" => {
                a.max_max_tokens = value(&mut i).parse().expect("max-max-tokens")
            }
            "--max-conns" => a.max_conns = value(&mut i).parse().expect("max-conns"),
            "-h" | "--help" => usage(),
            other => {
                eprintln!("unknown argument {other}");
                usage()
            }
        }
        i += 1;
    }
    if a.model.as_os_str().is_empty() {
        eprintln!("--model is required");
        usage();
    }
    if a.tokenizer.as_os_str().is_empty() {
        a.tokenizer = a.model.clone();
    }
    if a.model_id.is_empty() {
        a.model_id = a
            .model
            .file_name()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "tenyak".into());
    }
    a
}

fn main() {
    let a = parse();
    let cfg = Config::load(&a.model).unwrap_or_else(|e| {
        eprintln!("could not read {}: {e}", a.model.display());
        std::process::exit(1);
    });
    let tok = Arc::new(Tokenizer::load(&a.tokenizer).unwrap_or_else(|e| {
        eprintln!("could not load the tokenizer from {}: {e}", a.tokenizer.display());
        std::process::exit(1);
    }));

    let t0 = std::time::Instant::now();
    let handle = worker::spawn(
        EngineConfig {
            model_dir: a.model.clone(),
            row_budget: a.row_budget,
            slots: a.slots,
            max_len: a.max_len,
            prefill_chunk: a.prefill_chunk,
            vision_max_patches: a.vision.then_some(a.vision_max_patches),
        },
        tok.clone(),
    )
    .unwrap_or_else(|e| {
        eprintln!("the engine did not come up: {e}");
        std::process::exit(1);
    });
    let info = handle.info().clone();
    eprintln!(
        "engine ready in {:.2}s: vocab {}, eos {}, max_len {}, slots {}, vision {}",
        t0.elapsed().as_secs_f64(),
        info.vocab,
        info.eos,
        info.max_len,
        info.slots,
        info.has_vision
    );

    let (processor, proc_desc): (Arc<dyn ImageProcessor>, String) = if info.has_vision {
        let p = QwenImageProcessor::from_model_dir(&a.model, a.vision_max_patches).unwrap_or_else(|e| {
            eprintln!("image processor: {e}");
            std::process::exit(1);
        });
        let d = format!(
            "PNG/JPEG, {}..{} pixels, patch {}",
            p.cfg.min_pixels, p.cfg.max_pixels, p.cfg.patch_size
        );
        (Arc::new(p), d)
    } else {
        (Arc::new(NoImageProcessor), "none".to_string())
    };
    let mut api = Api::new(handle, tok, a.model_id.clone(), processor);
    api.image_token_id = cfg.image_token_id.map(|t| t as u32);
    api.spatial_merge = cfg
        .vision_config
        .as_ref()
        .map(|v| v.spatial_merge_size)
        .unwrap_or(2);
    api.max_len = info.max_len;
    api.vocab = info.vocab;
    api.engine_eos = info.eos;
    api.defaults = ModelDefaults::load(&a.model);
    api.default_max_tokens = a.default_max_tokens;
    api.max_max_tokens = a.max_max_tokens;
    eprintln!(
        "sampling defaults from generation_config.json: temperature {}, top_p {}, top_k {} \
         (a request that omits them gets these, not the OpenAI defaults)",
        api.defaults.temperature, api.defaults.top_p, api.defaults.top_k
    );
    let cfg_eos = ModelDefaults::eos_ids(&a.model);
    if !cfg_eos.is_empty() {
        eprintln!("generation_config eos_token_id: {cfg_eos:?}");
    }

    let server = Server::bind(&a.listen, a.max_conns).unwrap_or_else(|e| {
        eprintln!("could not bind {}: {e}", a.listen);
        std::process::exit(1);
    });
    eprintln!(
        "listening on http://{} as model {:?} (image processor: {proc_desc})",
        server.local_addr().map(|a| a.to_string()).unwrap_or_default(),
        a.model_id
    );
    if let Err(e) = server.serve(Arc::new(api)) {
        eprintln!("the server stopped: {e}");
        std::process::exit(1);
    }
}
