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
pub mod video;
pub mod worker;

pub use api::{Api, ModelDefaults};
pub use generate::{Finish, GenEvent, GenerateRequest, Timings};
pub use images::{
    ImageError, ImageProcessor, ImageRequest, InklingImageProcessor, NoImageProcessor,
    QwenImageProcessor,
};
pub use sampler::{Rng, Sampler, SamplingParams, TokenHistory};
pub use worker::{WorkerHandle, WorkerStats};
