//! The server binary.
//!
//! ```text
//! tenyak-serve --model models/qwen4-35b-a3b [--tokenizer DIR] [--listen ADDR]
//! ```
//!
//! See `crates/tenyak-serve/README.md` for the full flag list and for how to run
//! it against the tiny oracle model.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};

use tenyak_engine::arch::inkling2::imageproc_inkling2::ImageProcessor as ArchImageProcessor;
use tenyak_engine::prefix::PrefixConfig;
use tenyak_engine::scheduler::SPEC_MAX_K;
use tenyak_engine::{EngineOptions, PlannedStartup};
use tenyak_model::{ModelArch, ModelConfig};
use tenyak_serve::api::{parse_effort, Api, ChatDefaults, ModelDefaults};
use tenyak_serve::http::{Cors, Server};
use tenyak_serve::images::{
    ImageProcessor, InklingImageProcessor, NoImageProcessor, QwenImageProcessor,
};
use tenyak_serve::media::MediaPolicy;
use tenyak_serve::signals;
use tenyak_serve::video::{FfmpegVideoProcessor, NoVideoProcessor, VideoProcessor};
use tenyak_serve::worker::{self, EngineConfig};

struct Args {
    model: PathBuf,
    tokenizer: PathBuf,
    listen: String,
    slots: usize,
    max_len: usize,
    kv_cache_gb: Option<f64>,
    kv_slot_floor: Option<usize>,
    kv_dtype: tenyak_engine::KvDtype,
    row_budget: usize,
    prefill_chunk: usize,
    model_id: String,
    /// `None`: on when the checkpoint has a vision tower.
    vision: Option<bool>,
    vision_max_patches: usize,
    default_max_tokens: Option<usize>,
    max_max_tokens: Option<usize>,
    max_conns: usize,
    // sampling defaults over generation_config.json
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    repetition_penalty: Option<f32>,
    chat: ChatDefaults,
    // media
    no_remote_media: bool,
    local_media: Option<PathBuf>,
    media_max_mb: u64,
    video: bool,
    video_fps: Option<f64>,
    video_max_frames: Option<usize>,
    video_frame_tokens: Option<u64>,
    api_key: Option<String>,
    prefix_cache: bool,
    prefix_checkpoints: usize,
    prefix_min_split: usize,
    prefix_min_spacing: usize,
    prefix_reply_every: usize,
    prefix_cache_gb: Option<f64>,
    prefix_store_dir: Option<PathBuf>,
    prefix_store_gb: Option<f64>,
    prefix_store_ttl: u64,
    prefix_store_trust_build: bool,
    prefix_store_prune: bool,
    logprobs_mode: tenyak_serve::logprobs::LogprobsMode,
    max_queue: Option<usize>,
    request_timeout: Option<f64>,
    shutdown_grace: f64,
    cors: Vec<String>,
    responses_store: usize,
    drafter: tenyak_engine::drafter::DrafterChoice,
    drafter_dir: Option<PathBuf>,
    spec_k: Option<usize>,
    print_options: bool,
}

fn usage() -> ! {
    eprintln!(
        "usage: tenyak-serve --model DIR [options]

  --model DIR               checkpoint directory (weights + config.json)
  --tokenizer DIR           tokenizer directory (default: --model); its chat
                            format must be the model's
  --listen ADDR             default 127.0.0.1:8080
  --model-id NAME           the id /v1/models reports (default: the directory name)
  --slots N                 concurrent sequences (default 4)
  --row-budget N            rows one scheduler step may feed (default 16384)
  --prefill-chunk N         prompt tokens per sequence per step while other
                            sequences are decoding (default 1024); with none
                            decoding a prompt gets the whole row budget
  --max-len N               context length per sequence (default 131072);
                            memory is 61.6 MiB + 20.6 KiB per token per slot
                            (fp8 KV 10.9 KiB, nvfp4 6.6 KiB)
  --kv-cache-gb G           share one KV-cache budget of G GiB between the
                            slots, backed on demand, instead of reserving
                            slots x max-len up front: each slot then costs
                            61.6 MiB + the KV it uses (2 MiB pages), so
                            --slots may exceed what slots x max-len would
                            fit; a prompt waits until it fits, and a request
                            that cannot grow is preempted (default: off)
  --kv-slot-floor N         pooled KV cache per-slot floor in rows (requires
                            --kv-cache-gb; must be below --max-len)
  --kv-cache-dtype T        the KV cache's format: bf16 (default), fp8 (E4M3,
                            a scale per token and head: 1.89x the tokens per
                            GiB) or nvfp4 (E2M1 + E4M3 block scales:
                            3.14x; experimental, see docs/bench/qwen4-35b-a3b.md); the
                            indexer keys stay bf16.  Inkling-2-Mini takes
                            bf16 or fp8 only (nvfp4 is refused)
  --api-key KEY             require `Authorization: Bearer KEY` (default: none;
                            also read from TENYAK_API_KEY)
  --max-conns N             concurrent connections (default 64)
  --max-queue N             at most N requests wait for a slot; more get 429
                            with Retry-After (default: no bound)
  --request-timeout S       end a request S seconds after it takes a slot
                            (prefill + decode, excluding queue wait): a stream
                            ends with an error event, a non-streamed request
                            gets 504 (default: none)
  --shutdown-grace S        on SIGTERM/SIGINT, let running requests finish for
                            up to S seconds, then cancel them (default 30); a
                            second signal exits at once
  --cors-origin ORIGIN      allow browser calls from ORIGIN (scheme://host[:port])
                            or * (any); repeatable or comma-separated
  --responses-store N       /v1/responses: keep the last N responses in memory
                            for previous_response_id (default 64; 0: none)

 prefix cache (a request whose prompt starts with what some slot was fed
 resumes from that state, copied over if it is in another slot)
  --no-prefix-cache         prefill every prompt from scratch
  --prefix-checkpoints N    recurrent-state snapshots in the pool, per slot
                            (default 4; each snapshot is the slot's aligned
                            state, ~62 MiB on Qwen4, ~177 MiB on Inkling, +10.3
                            MiB with DFlash2; the pool is slots x checkpoints
                            segments, counted outside --kv-cache-gb too); 0 keeps
                            only each slot's live end
  --prefix-min-split N      a chat message boundary (end of the system and
                            tools block, start of the last user message) is
                            snapshotted only N+ tokens past the previous
                            cache point; each costs a prefill ~0.25 s on a
                            miss (default 2048)
  --prefix-min-spacing N    boundaries in between: only N+ tokens apart
                            (default 8192)
  --prefix-reply-every N    a request that is still generating takes a snapshot of
                            its live end every N committed tokens (the newest two
                            kept per slot), so a next turn that arrives before the
                            reply is done resumes near its end instead of at the
                            end of the prompt (default 64; 0: off)
  --prefix-cache-gb G       a prefix store RAM arena of G GiB (whole 2 MiB
                            blocks), allocated at startup: an idle slot about to
                            lose its cached state (another conversation takes it,
                            or --kv-cache-gb evicts it) is copied there at its
                            actual length, and prompts resume from it too, so more
                            conversations stay warm than there are slots (default:
                            none).  It is held to the 8 GiB optional floor: below
                            it the whole request drops to 0 with one [memory]
                            auto-off line, keeping snapshots and the disk tier
  --prefix-store-dir DIR    O_DIRECT disk spill tier for the prefix store (must
                            live on an O_DIRECT-capable filesystem, e.g. NVMe):
                            keeps warm entries on disk without touching the OS
                            page cache (default: off); it allocates a 4 x 64 MiB
                            (4 x 4 MiB below a 512 MiB budget) pinned staging
                            ring, and works with --prefix-cache-gb 0 (disk-only)
  --prefix-store-gb G       byte budget in GiB for --prefix-store-dir
                            (default: 64 when --prefix-store-dir is set; disk
                            capacity is not RAM)
  --prefix-store-ttl S      TTL in seconds for disk entries (default: 604800 =
                            7 days; 0 disables expiry)
  --prefix-store-trust-build
                            development only: restore disk entries written by
                            another kernel build or numerics epoch, and tag
                            what this process writes so no normal run restores
                            it (outputs can differ from a cold run); needs
                            --prefix-store-dir
  --prefix-store-prune      delete this model's disk entries from other builds
                            and every entry of an older store layout (they
                            are otherwise kept, outside the budget);
                            needs --prefix-store-dir and the directory to
                            itself: refused while another tenyak process has it
                            open

 completion length
  --default-max-tokens N    when a request does not say (default: the rest of
                            the context, as vLLM does)
  --max-max-tokens N        upper bound on max_tokens (default: none)
  --logprobs-mode M         raw (default): logprobs of the model's own
                            distribution, before logit_bias, penalties, the
                            grammar mask and temperature (vLLM's raw_logprobs);
                            processed: after all of those, before top-k/top-p/
                            min-p (prompt logprobs are always raw)

 speculative decoding
  --drafter D               auto (default), dflash2, mtp or off.  auto runs the
                            DFlash2 drafter when its checkpoint is there
                            (--drafter-dir, or a `dflash2` directory in or
                            next to --model), else the model's MTP head;
                            dflash2 insists on it; off turns speculation off.
                            Greedy output is the same either way
  --drafter-dir DIR         the DFlash2 checkpoint (implies --drafter dflash2
                            unless --drafter says otherwise)
  --spec-k N                tokens drafted per step, 0..=7.  Default: 2 for
                            the MTP head, the block length for DFlash2 and
                            DSpark.  0 turns speculation off and keeps the
                            drafter loaded

 diagnostics
  --print-options           print the resolved engine options as JSON and exit
                            before the tokenizer or any weight is loaded (the
                            JSON's shape may change)

 sampling defaults: a request's own values win, then these flags, then
 the checkpoint's generation_config.json
  --temperature X  --top-p X  --top-k N  --min-p X
  --presence-penalty X  --frequency-penalty X  --repetition-penalty X
  --reasoning-effort L      xhigh | high | low | off (default: the model's, high)
  --no-preserve-thinking    drop earlier turns' reasoning from the prompt

 images and video
  --no-vision               do not build the vision tower (saves its workspace,
                            ~0.17 GiB on Qwen4 and ~0.35 GiB on Inkling); image
                            and video parts are then refused
  --vision-max-patches N    patches the tower allocates for (default 4096); a
                            larger image or video frame is scaled down to fit
  --no-video                refuse video parts even with the tower built
  --video-fps X             frames sampled per second (default: the checkpoint's, 2)
  --video-max-frames N      at most this many frames (default: the checkpoint's, 768)
  --video-frame-tokens N    at most this many tokens per frame pair (default 768)
  --no-remote-media         do not fetch http(s) media URLs
  --allowed-local-media-path DIR
                            serve file:// and absolute-path media under DIR
  --media-max-mb N          largest media file accepted (default 1024)"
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
        max_len: 131072,
        kv_cache_gb: None,
        kv_slot_floor: None,
        kv_dtype: tenyak_engine::KvDtype::Bf16,
        row_budget: 16384,
        prefill_chunk: 1024,
        model_id: String::new(),
        vision: None,
        vision_max_patches: 4096,
        default_max_tokens: None,
        max_max_tokens: None,
        logprobs_mode: Default::default(),
        max_conns: 64,
        max_queue: None,
        request_timeout: None,
        shutdown_grace: 30.0,
        cors: Vec::new(),
        responses_store: tenyak_serve::api::DEFAULT_RESPONSES_KEPT,
        temperature: None,
        top_p: None,
        top_k: None,
        min_p: None,
        presence_penalty: None,
        frequency_penalty: None,
        repetition_penalty: None,
        chat: ChatDefaults::default(),
        no_remote_media: false,
        local_media: None,
        media_max_mb: 1024,
        video: true,
        video_fps: None,
        video_max_frames: None,
        video_frame_tokens: None,
        api_key: std::env::var("TENYAK_API_KEY").ok().filter(|k| !k.is_empty()),
        prefix_cache: true,
        prefix_checkpoints: tenyak_engine::prefix::DEFAULT_CHECKPOINTS,
        prefix_min_split: tenyak_engine::prefix::MIN_SPLIT,
        prefix_min_spacing: tenyak_engine::prefix::MIN_SPACING,
        prefix_reply_every: tenyak_engine::prefix::REPLY_EVERY,
        prefix_cache_gb: None,
        prefix_store_dir: None,
        prefix_store_gb: None,
        prefix_store_ttl: tenyak_engine::prefixdisk::DEFAULT_TTL_SECS,
        prefix_store_trust_build: false,
        prefix_store_prune: false,
        drafter: Default::default(),
        drafter_dir: None,
        spec_k: None,
        print_options: false,
    };
    fn num<T: std::str::FromStr>(flag: &str, v: String) -> T {
        v.parse().unwrap_or_else(|_| {
            eprintln!("{flag}: not a valid value: {v:?}");
            usage()
        })
    }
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
            "--kv-cache-gb" => a.kv_cache_gb = Some(num(flag, value(&mut i))),
            "--kv-slot-floor" => a.kv_slot_floor = Some(num(flag, value(&mut i))),
            "--kv-cache-dtype" => {
                a.kv_dtype = tenyak_engine::KvDtype::parse(&value(&mut i)).unwrap_or_else(|e| {
                    eprintln!("--kv-cache-dtype: {e}");
                    std::process::exit(2);
                })
            }
            "--row-budget" => a.row_budget = value(&mut i).parse().expect("row-budget"),
            "--prefill-chunk" => a.prefill_chunk = value(&mut i).parse().expect("prefill-chunk"),
            "--vision" => a.vision = Some(true),
            "--no-vision" => a.vision = Some(false),
            "--vision-max-patches" => {
                a.vision_max_patches = value(&mut i).parse().expect("vision-max-patches")
            }
            "--default-max-tokens" => a.default_max_tokens = Some(num(flag, value(&mut i))),
            "--max-max-tokens" => a.max_max_tokens = Some(num(flag, value(&mut i))),
            "--logprobs-mode" => {
                a.logprobs_mode = tenyak_serve::logprobs::LogprobsMode::parse(&value(&mut i)).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2)
                })
            }
            "--temperature" => a.temperature = Some(num(flag, value(&mut i))),
            "--top-p" => a.top_p = Some(num(flag, value(&mut i))),
            "--top-k" => {
                let k: i64 = num(flag, value(&mut i));
                a.top_k = Some(k.max(0) as usize);
            }
            "--min-p" => a.min_p = Some(num(flag, value(&mut i))),
            "--presence-penalty" => a.presence_penalty = Some(num(flag, value(&mut i))),
            "--frequency-penalty" => a.frequency_penalty = Some(num(flag, value(&mut i))),
            "--repetition-penalty" | "--repeat-penalty" => {
                a.repetition_penalty = Some(num(flag, value(&mut i)))
            }
            "--reasoning-effort" => {
                a.chat.reasoning_effort = Some(parse_effort(&value(&mut i)).unwrap_or_else(|e| {
                    eprintln!("--reasoning-effort: {e}");
                    usage()
                }))
            }
            "--no-preserve-thinking" => a.chat.preserve_thinking = Some(false),
            "--drafter" => {
                a.drafter = value(&mut i).parse().unwrap_or_else(|e| {
                    eprintln!("--drafter: {e}");
                    usage()
                })
            }
            "--drafter-dir" => a.drafter_dir = Some(PathBuf::from(value(&mut i))),
            "--spec-k" => {
                let k: usize = num(flag, value(&mut i));
                if k > SPEC_MAX_K {
                    eprintln!("--spec-k: 0..={SPEC_MAX_K}, got {k}");
                    usage();
                }
                a.spec_k = Some(k);
            }
            "--print-options" => a.print_options = true,
            "--no-remote-media" => a.no_remote_media = true,
            "--allowed-local-media-path" => a.local_media = Some(PathBuf::from(value(&mut i))),
            "--media-max-mb" => a.media_max_mb = num(flag, value(&mut i)),
            "--no-video" => a.video = false,
            "--video-fps" => a.video_fps = Some(num(flag, value(&mut i))),
            "--video-max-frames" => a.video_max_frames = Some(num(flag, value(&mut i))),
            "--video-frame-tokens" => a.video_frame_tokens = Some(num(flag, value(&mut i))),
            "--api-key" => a.api_key = Some(value(&mut i)),
            "--max-conns" => a.max_conns = value(&mut i).parse().expect("max-conns"),
            "--max-queue" => a.max_queue = Some(num(flag, value(&mut i))),
            "--request-timeout" => a.request_timeout = Some(num(flag, value(&mut i))),
            "--shutdown-grace" => a.shutdown_grace = num(flag, value(&mut i)),
            "--cors-origin" => a.cors.push(value(&mut i)),
            "--responses-store" => a.responses_store = num(flag, value(&mut i)),
            "--no-prefix-cache" => a.prefix_cache = false,
            "--prefix-checkpoints" => a.prefix_checkpoints = num(flag, value(&mut i)),
            "--prefix-min-split" => a.prefix_min_split = num(flag, value(&mut i)),
            "--prefix-min-spacing" => a.prefix_min_spacing = num(flag, value(&mut i)),
            "--prefix-reply-every" => a.prefix_reply_every = num(flag, value(&mut i)),
            "--prefix-cache-gb" => a.prefix_cache_gb = Some(num(flag, value(&mut i))),
            "--prefix-store-dir" => a.prefix_store_dir = Some(PathBuf::from(value(&mut i))),
            "--prefix-store-gb" => a.prefix_store_gb = Some(num(flag, value(&mut i))),
            "--prefix-store-ttl" => a.prefix_store_ttl = num(flag, value(&mut i)),
            "--prefix-store-trust-build" => a.prefix_store_trust_build = true,
            "--prefix-store-prune" => a.prefix_store_prune = true,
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
    for (flag, v) in [("--request-timeout", a.request_timeout), ("--shutdown-grace", Some(a.shutdown_grace))] {
        if v.is_some_and(|x| !(x.is_finite() && x >= 0.0)) || (flag == "--request-timeout" && v == Some(0.0)) {
            eprintln!("{flag}: give a positive number of seconds");
            usage();
        }
    }
    // Refused here, before any model is loaded: neither flag does anything
    // without a disk tier, and the trust flag changes what a run may restore.
    for (flag, on) in [
        ("--prefix-store-trust-build", a.prefix_store_trust_build),
        ("--prefix-store-prune", a.prefix_store_prune),
    ] {
        if on && a.prefix_store_dir.is_none() {
            eprintln!("{flag} needs --prefix-store-dir");
            usage();
        }
        if on && !a.prefix_cache {
            eprintln!("{flag} needs the prefix cache (--no-prefix-cache turns the disk tier off)");
            usage();
        }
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
    // before any thread exists, so that every thread inherits the mask and
    // the signals reach only the shutdown thread's sigwait
    let signal_set = signals::block_termination();
    let a = parse();
    // host-only mark: no CUDA call before masking, parsing and the memory plan
    tenyak_engine::memledger::mark_host("process_start");
    if let Some(rows) = a.kv_slot_floor {
        if rows == 0 {
            eprintln!("--kv-slot-floor must be at least 1 row");
            usage()
        }
        if rows >= a.max_len {
            eprintln!("--kv-slot-floor {rows} must be below --max-len {}", a.max_len);
            usage()
        }
        if a.kv_cache_gb.and_then(tenyak_engine::kvpool::gib_bytes).is_none() {
            eprintln!(
                "--kv-slot-floor needs --kv-cache-gb (find the budget with: memplan MODEL --slots N --len L --kv-slot-floor {rows})"
            );
            usage()
        }
    }
    // after the arguments parse (so `--help` and a usage error print alone) and before any worker exists
    knobs::scan();
    let cors = Cors::parse(&a.cors).unwrap_or_else(|e| {
        eprintln!("{e}");
        usage()
    });
    // Graceful shutdown: the first SIGTERM/SIGINT drains (`Api::drain`) and
    // then stops the accept loop, so `main` exits 0; one that arrives while
    // the engine is still loading exits at once.  A second signal exits at
    // once.
    let serving: Arc<OnceLock<(Arc<Api>, Arc<AtomicBool>)>> = Arc::new(OnceLock::new());
    let grace = std::time::Duration::from_secs_f64(a.shutdown_grace);
    let serving_sig = serving.clone();
    std::thread::Builder::new()
        .name("tenyak-signals".into())
        .spawn(move || {
            let first = signals::wait(&signal_set);
            let Some((api, stop)) = serving_sig.get().cloned() else {
                eprintln!("[tenyak] {} received while starting up: exiting", signals::name(first));
                signals::exit_now(0);
            };
            eprintln!("[tenyak] {} received: shutting down gracefully (a second signal exits at once)", signals::name(first));
            std::thread::spawn(move || {
                api.drain(grace);
                stop.store(true, Ordering::SeqCst);
            });
            let second = signals::wait(&signal_set);
            eprintln!("[tenyak] {} received again: exiting now", signals::name(second));
            signals::exit_now(128 + second);
        })
        .expect("spawn the signal thread");
    let model_cfg = ModelConfig::from_dir(&a.model).unwrap_or_else(|e| {
        eprintln!("could not read {}: {e}", a.model.display());
        std::process::exit(1);
    });
    let drafter = tenyak_engine::drafter::resolve(
        &a.model,
        &model_cfg,
        a.drafter,
        a.drafter_dir.as_deref(),
    )
    .unwrap_or_else(|e| {
        eprintln!("--drafter: {e}");
        std::process::exit(1);
    });

    // the one memory plan (issue #113) includes every start-up attachment
    let store_disk_bytes = match (a.prefix_cache && a.prefix_store_dir.is_some(), a.prefix_store_gb) {
        (false, _) => 0,
        (true, None) => tenyak_engine::prefixdisk::DEFAULT_DISK_BYTES,
        (true, Some(gb)) => match tenyak_engine::kvpool::gib_bytes(gb) {
            Some(b) => b as u64,
            None => {
                eprintln!("--prefix-store-gb must be a positive finite number (got {gb})");
                std::process::exit(1);
            }
        },
    };
    let prefix = a.prefix_cache.then(|| PrefixConfig {
        checkpoints: a.prefix_checkpoints,
        min_split: a.prefix_min_split,
        min_spacing: a.prefix_min_spacing,
        reply_every: a.prefix_reply_every,
        store_bytes: a.prefix_cache_gb.and_then(tenyak_engine::kvpool::gib_bytes).unwrap_or(0),
        store_dir: a.prefix_store_dir.clone(),
        store_disk_bytes,
        store_ttl_secs: a.prefix_store_ttl,
        trust_build: a.prefix_store_trust_build,
        prune: a.prefix_store_prune,
        ..PrefixConfig::default()
    });
    let spec = EngineOptions::serving(&a.model, a.slots, a.max_len, a.row_budget)
        .kv_dtype(a.kv_dtype)
        .kv_pool(a.kv_cache_gb.and_then(tenyak_engine::kvpool::gib_bytes))
        .drafter(drafter.into())
        .spec_k(a.spec_k)
        .startup(PlannedStartup {
            vision_max_patches: a.vision.unwrap_or(model_cfg.vision.is_some()).then_some(a.vision_max_patches),
            prefix,
        })
        .resolve()
        .unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        });
    if a.print_options {
        println!("{}", serde_json::to_string_pretty(&spec.to_json()).expect("options JSON"));
        return;
    }
    // A client resends the whole conversation each turn: keep the ids of the
    // segments already encoded.
    let tok_cache_mb = std::env::var("TENYAK_TOKCACHE_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(64);
    let tok = Arc::new(
        model_cfg
            .load_tokenizer(&a.tokenizer)
            .unwrap_or_else(|e| {
                eprintln!("could not load the tokenizer: {e}");
                std::process::exit(1);
            })
            .with_segment_cache(tok_cache_mb.saturating_mul(1 << 20)),
    );

    let t0 = std::time::Instant::now();
    let handle = worker::spawn(
        EngineConfig {
            spec,
            prefill_chunk: a.prefill_chunk,
            kv_slot_floor: a.kv_slot_floor,
            max_queue: a.max_queue,
            request_timeout: a.request_timeout.map(std::time::Duration::from_secs_f64),
        },
        tok.clone(),
    )
    .unwrap_or_else(|e| {
        eprintln!("the engine did not come up: {e}");
        std::process::exit(1);
    });
    let info = handle.info().clone();
    eprintln!(
        "engine ready in {:.2}s: weights {}, vocab {}, eos {}, max_len {}, slots {}, vision {}",
        t0.elapsed().as_secs_f64(),
        model_cfg.weight_format(),
        info.vocab,
        info.eos,
        info.max_len,
        info.slots,
        info.has_vision
    );
    let gib = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
    match info.kv_budget {
        Some(b) => eprintln!(
            "KV cache: {} rows, pooled, {:.2} GiB shared by {} slots, backed on demand in 2 MiB pages ({:.2} GiB per slot at max_len; {:.0} slots at max_len would fit); per-slot state {:.2} GiB allocated",
            info.kv_dtype.name(),
            gib(b),
            info.slots,
            gib(info.kv_slot_max_bytes),
            b as f64 / info.kv_slot_max_bytes.max(1) as f64,
            gib(info.state_bytes)
        ),
        None => eprintln!(
            "KV cache: {} rows, {} slots x {} tokens, {:.2} GiB allocated up front (with the drafter's and the recurrent state); --kv-cache-gb pools it",
            info.kv_dtype.name(),
            info.slots,
            info.max_len,
            gib(info.state_bytes)
        ),
    }
    match info.prefix_checkpoints {
        Some(n) => eprintln!(
            "prefix cache on: a pool of {} snapshots ({n} per slot) of {:.1} MiB, {:.2} GiB in all; \
             message boundaries {}+ tokens past the last cache point{}",
            n * info.slots,
            info.prefix_snapshot_bytes as f64 / (1024.0 * 1024.0),
            info.prefix_pool_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            a.prefix_min_split,
            // (no pool, no snapshots of any kind: today's text)
            match (n, a.prefix_reply_every) {
                (0, _) => String::new(),
                (_, 0) => ", no reply snapshots".to_string(),
                (_, k) => format!(", a reply snapshot every {k} tokens"),
            }
        ),
        None => eprintln!("prefix cache off"),
    }
    if info.prefix_store_bytes > 0 {
        // a conversation stored with its live end, prompt end and prompt
        // tail: its rows plus three running-state copies
        let conv = |tokens: usize| info.kv_token_bytes * tokens + 3 * info.prefix_snapshot_bytes.next_multiple_of(2 << 20);
        eprintln!(
            "prefix store: {:.2} GiB allocated, cached prefixes beyond the {} slots at their actual length \
             (about {} conversations of 4k tokens, {} of 32k)",
            info.prefix_store_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            info.slots,
            info.prefix_store_bytes / conv(4096).max(1),
            info.prefix_store_bytes / conv(32768).max(1)
        );
    } else if a.prefix_cache && a.prefix_store_dir.is_some() {
        eprintln!("prefix store RAM: off (effective 0 bytes; disk-only tier keeps the configured budget)");
    } else if a.prefix_cache && a.prefix_cache_gb.is_some_and(|g| g > 0.0) {
        eprintln!("prefix store RAM: off (effective 0 bytes)");
    } else if !a.prefix_cache && a.prefix_cache_gb.is_some_and(|g| g > 0.0) {
        eprintln!("prefix store off (the prefix cache is off)");
    }
    if info.prefix_store_disk_bytes > 0 {
        eprintln!(
            "prefix store disk tier (O_DIRECT): {} ({:.2} GiB budget, ttl {} s, {} entries recovered on boot)",
            a.prefix_store_dir.as_ref().map(|p| p.display().to_string()).unwrap_or_default(),
            info.prefix_store_disk_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            a.prefix_store_ttl,
            info.prefix_store_disk_recovered,
        );
    } else if a.prefix_store_dir.is_some() && !a.prefix_cache {
        eprintln!("prefix store disk tier off (the prefix cache is off)");
    }

    let (processor, proc_desc): (Arc<dyn ImageProcessor>, String) = if info.has_vision {
        let (proc, desc) = match model_cfg.common.arch {
            ModelArch::Qwen4Moe => {
                let p = QwenImageProcessor::from_model_dir(&a.model, a.vision_max_patches)
                    .unwrap_or_else(|e| {
                        eprintln!("image processor: {e}");
                        std::process::exit(1);
                    });
                let d = format!(
                    "PNG/JPEG, {}..{} pixels, patch {}",
                    p.cfg.min_pixels, p.cfg.max_pixels, p.cfg.patch_size
                );
                (ArchImageProcessor::Qwen4(p.cfg), d)
            }
            ModelArch::Inkling2Loop => {
                let p = InklingImageProcessor::from_model_dir(&a.model, a.vision_max_patches)
                    .unwrap_or_else(|e| {
                        eprintln!("image processor: {e}");
                        std::process::exit(1);
                    });
                let d = format!(
                    "PNG/JPEG, patch {}x{} ({} merged)",
                    p.cfg.native_patch_size,
                    p.cfg.adapter_merge_size,
                    p.cfg.patch_size()
                );
                (ArchImageProcessor::Inkling2(p.cfg), d)
            }
            ModelArch::Qwen3Dense => {
                eprintln!("image processor: Qwen3 has no vision tower");
                std::process::exit(1);
            }
        };
        (Arc::new(proc), desc)
    } else {
        (Arc::new(NoImageProcessor), "none".to_string())
    };
    let (video, video_desc): (Arc<dyn VideoProcessor>, String) =
        if info.has_vision && a.video && model_cfg.caps().video {
        let mut p = FfmpegVideoProcessor::from_model_dir(&a.model, a.vision_max_patches)
            .unwrap_or_else(|e| {
                eprintln!("video processor: {e}");
                std::process::exit(1);
            });
        if let Some(x) = a.video_fps {
            p.cfg.fps = x;
        }
        if let Some(x) = a.video_max_frames {
            p.cfg.max_frames = x;
        }
        if let Some(x) = a.video_frame_tokens {
            p.cfg.max_video_tokens = x;
        }
        match p.available() {
            Ok(()) => {
                let d = format!(
                    "{} fps, {}..{} frames, <= {} tokens per frame pair",
                    p.cfg.fps, p.cfg.min_frames, p.cfg.max_frames, p.cfg.max_video_tokens
                );
                (Arc::new(p), d)
            }
            Err(e) => {
                eprintln!("video input is off: {e} (install ffmpeg to serve video parts)");
                (Arc::new(NoVideoProcessor), "none (no ffmpeg)".to_string())
            }
        }
    } else {
        (Arc::new(NoVideoProcessor), "none".to_string())
    };
    let mut api = Api::new(handle, tok, a.model_id.clone(), processor);
    api.video = video;
    api.media = MediaPolicy {
        allow_remote: !a.no_remote_media,
        local_root: a.local_media.clone(),
        max_bytes: a.media_max_mb << 20,
        ..MediaPolicy::default()
    };
    api.api_key = a.api_key.clone();
    api.chat_defaults = a.chat;
    api.image_token_id = model_cfg.image_token_id.map(|t| t as u32);
    api.video_token_id = model_cfg.video_token_id.map(|t| t as u32);
    api.spatial_merge = model_cfg
        .vision
        .as_ref()
        .map(|v| v.spatial_merge_size())
        .unwrap_or(2);
    api.max_len = info.max_len;
    api.vocab = info.vocab;
    api.engine_eos = info.eos;
    let mut d = ModelDefaults::load(&a.model);
    d.temperature = a.temperature.unwrap_or(d.temperature);
    d.top_p = a.top_p.unwrap_or(d.top_p);
    d.top_k = a.top_k.unwrap_or(d.top_k);
    d.min_p = a.min_p.unwrap_or(d.min_p);
    d.presence_penalty = a.presence_penalty.unwrap_or(d.presence_penalty);
    d.frequency_penalty = a.frequency_penalty.unwrap_or(d.frequency_penalty);
    d.repetition_penalty = a.repetition_penalty.unwrap_or(d.repetition_penalty);
    if let Err(e) = d.sampling(&Default::default()) {
        eprintln!("bad sampling defaults: {e}");
        std::process::exit(2);
    }
    api.defaults = d;
    api.default_max_tokens = a.default_max_tokens;
    api.max_max_tokens = a.max_max_tokens;
    api.logprobs_mode = a.logprobs_mode;
    api.max_queue = a.max_queue;
    api.responses_kept = a.responses_store;
    api.request_timeout = a.request_timeout.map(std::time::Duration::from_secs_f64);
    eprintln!(
        "sampling defaults (generation_config.json, then flags): temperature {}, top_p {}, \
         top_k {}, min_p {}, presence {}, frequency {}, repetition {}; reasoning effort {}",
        d.temperature,
        d.top_p,
        d.top_k,
        d.min_p,
        d.presence_penalty,
        d.frequency_penalty,
        d.repetition_penalty,
        a.chat.reasoning_effort.map(|e| e.as_str()).unwrap_or("model default (high)")
    );
    if a.api_key.is_none() && !a.listen.starts_with("127.") && !a.listen.starts_with("localhost") {
        eprintln!("warning: listening on {} without --api-key", a.listen);
    }
    let cfg_eos = ModelDefaults::eos_ids(&a.model);
    if !cfg_eos.is_empty() {
        eprintln!("generation_config eos_token_id: {cfg_eos:?}");
        api.config_eos = cfg_eos;
    }

    let server = Server::bind(&a.listen, a.max_conns)
        .unwrap_or_else(|e| {
            eprintln!("could not bind {}: {e}", a.listen);
            std::process::exit(1);
        })
        .with_cors(cors.clone());
    eprintln!(
        "listening on http://{} as model {:?} (images: {proc_desc}; video: {video_desc})",
        server.local_addr().map(|a| a.to_string()).unwrap_or_default(),
        a.model_id
    );
    eprintln!(
        "max queue {}, request timeout {}, shutdown grace {} s, CORS {}",
        a.max_queue.map_or("unbounded".into(), |n| n.to_string()),
        a.request_timeout.map_or("none".into(), |t| format!("{t} s")),
        a.shutdown_grace,
        match &cors {
            None => "off".to_string(),
            Some(c) if c.any => "*".to_string(),
            Some(c) => c.origins.join(", "),
        }
    );

    let api = Arc::new(api);
    let _ = serving.set((api.clone(), server.stop_handle()));
    if let Err(e) = server.serve(api) {
        eprintln!("the server stopped: {e}");
        std::process::exit(1);
    }
    eprintln!("[tenyak] shut down cleanly");
    std::process::exit(0);
}
