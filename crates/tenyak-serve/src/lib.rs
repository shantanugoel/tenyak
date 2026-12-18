//! tenyak-serve: sampler, generate loop and OpenAI-compatible HTTP server for
//! `tenyak-engine`.
//!
//! * [`sampler`] — one logits row in, one token id out, with temperature, top-p,
//!   top-k, the three penalties and a seedable RNG.
//! * [`images`] — the seam between an image's bytes and the engine's
//!   `ImageInput`; the default implementation refuses, and the image processor
//!   drops in here.
//! * [`stop`] — incremental detokenisation and stop-string / stop-token
//!   detection, including a stop that spans a token boundary.
//! * [`generate`] — one request's worth of state: the sampler, the stop matcher
//!   and the per-token event stream.
//! * [`worker`] — the thread that owns the `Scheduler` and steps it.
//! * [`metrics`] — the counters, gauges and histograms `GET /metrics` exports.
//! * [`signals`] — SIGTERM / SIGINT taken with `sigwait`, for a graceful shutdown.
//! * [`http`] — a hand-rolled HTTP/1.1 server: keep-alive, `Content-Length`,
//!   chunked responses and SSE.
//! * [`api`] — the OpenAI (chat completions, completions, Responses) and
//!   Anthropic (Messages) request and response shapes.
//! * [`media`] — where an image's or video's bytes come from (data URLs,
//!   `http(s)` via `curl`, allowed local files).
//! * [`video`] — video decoding with `ffmpeg` and the checkpoint's video
//!   processor (`tenyak_engine::videoproc`).
//!
//! See `README.md` in this crate for how to run the server.

pub mod api;
pub mod generate;
pub mod grammar;
pub mod http;
pub mod images;
pub mod logprobs;
pub mod media;
pub mod metrics;
pub mod proc;
pub mod sampler;
pub mod signals;
pub mod stop;
pub mod tinytok;
pub mod video;
pub mod worker;

pub use api::{Api, ModelDefaults};
pub use generate::{Finish, GenEvent, GenerateRequest, Timings};
pub use images::{
    ImageError, ImageProcessor, ImageRequest, InklingImageProcessor, NemoChonkImageProcessor,
    NoImageProcessor, QwenImageProcessor,
};
pub use sampler::{Rng, Sampler, SamplingParams, TokenHistory};
pub use worker::{WorkerHandle, WorkerStats};

/// The two real checkpoints' tokenizers, for this crate's `--lib` tests.  A
/// missing file fails the test: nothing in a `--lib` test may return early
/// (docs/DEVELOPING.md, "Where data lives").
#[cfg(test)]
pub(crate) mod test_tok {
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use tenyak_tokenizer::{ChatFormat, Tokenizer};

    fn checkpoint(rel: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR")).join(rel)
    }

    fn load(dir: &Path, format: ChatFormat, files: &[&str]) -> Arc<Tokenizer> {
        for f in files {
            let path = dir.join(f);
            assert!(
                path.is_file(),
                "missing fixture {}: see docs/DEVELOPING.md (\"Where data lives\")",
                path.display()
            );
        }
        Arc::new(Tokenizer::load_as(dir, format).unwrap_or_else(|e| panic!("{}: {e}", dir.display())))
    }

    /// `models/qwen4-35b-a3b`
    pub fn qwen4() -> Arc<Tokenizer> {
        load(
            &checkpoint("../../models/qwen4-35b-a3b"),
            ChatFormat::Qwen4,
            &["tiktoken.model"],
        )
    }

    /// `models/inkling-2-mini`.  The vocabulary loader falls back between the
    /// tiktoken and the `tokenizer.json` layout, so all three files are named.
    pub fn inkling2() -> Arc<Tokenizer> {
        load(
            &checkpoint("../../models/inkling-2-mini"),
            ChatFormat::Inkling2,
            &["tokenizer.json", "tiktoken/tokenizer.model", "tokenizer_config.json"],
        )
    }

    /// `refdata/nemochonk/hf` (the Mistral v15 `tekken.json`).
    pub fn mistral() -> Arc<Tokenizer> {
        load(
            &checkpoint("../../refdata/nemochonk/hf"),
            ChatFormat::Mistral,
            &["tekken.json"],
        )
    }
}
