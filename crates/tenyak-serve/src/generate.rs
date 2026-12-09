//! One request's worth of state on top of the scheduler.
//!
//! The scheduler knows how to batch; it does not know what a request wants.
//! [`ServeHooks`] is the `tenyak_engine::RequestHooks` implementation that
//! carries the sampler, the penalty history, the stop matcher and the event
//! stream, so all of that lives outside the engine crate and the scheduler stays
//! a planner.  A request with `n` choices has one per choice
//! ([`ServeHooks::choice`]), sharing the request's event stream.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use tenyak_engine::forward::ImageInput;
use tenyak_engine::scheduler::{FinishReason, RequestHooks};
use tenyak_tokenizer::Tokenizer;

use crate::grammar::{apply_mask, Constraint};
use crate::logprobs::{row_logprobs, rows_logprobs_bf16, LogprobsMode, Scratch as LogprobScratch, TokenLogprob};
use crate::metrics::{Metrics, Outcome};
use crate::sampler::{Sampler, SamplingParams, TokenHistory};
use crate::stop::{StopSpec, StreamDecoder};
use crate::worker::WorkerStats;

/// Why a response ended, in the vocabulary the OpenAI API uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Finish {
    /// An end-of-sequence token or a stop string / stop token sequence.
    Stop,
    /// `max_new_tokens` was reached.
    Length,
    /// The client went away, or the request was cancelled.
    Cancelled,
    /// `--request-timeout` ran out (the HTTP layer answers with an error).
    Timeout,
    /// Cancelled by a graceful shutdown after `--shutdown-grace`.
    Shutdown,
}

impl Finish {
    pub fn as_openai(self) -> &'static str {
        match self {
            Finish::Stop => "stop",
            Finish::Length => "length",
            Finish::Cancelled => "stop",
            Finish::Timeout => "timeout",
            Finish::Shutdown => "abort",
        }
    }

    /// The `finished_reason` `/metrics` counts it under.
    pub fn outcome(self) -> Outcome {
        match self {
            Finish::Stop => Outcome::Stop,
            Finish::Length => Outcome::Length,
            Finish::Cancelled | Finish::Shutdown => Outcome::Abort,
            Finish::Timeout => Outcome::Timeout,
        }
    }
}

/// Why the server, rather than the request itself, ended a request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ServerEnd {
    /// A step failed under it.
    Failed = 1,
    /// `--request-timeout` ran out.
    Timeout = 2,
    /// A graceful shutdown cancelled it.
    Shutdown = 3,
}

/// The worker's note to a request's hooks of why it cancelled the request,
/// read when the scheduler reaps it.
#[derive(Debug, Default)]
pub struct EndedBy(AtomicU8);

impl EndedBy {
    pub fn set(&self, why: ServerEnd) {
        self.0.store(why as u8, Ordering::Relaxed);
    }

    pub fn get(&self) -> Option<ServerEnd> {
        match self.0.load(Ordering::Relaxed) {
            1 => Some(ServerEnd::Failed),
            2 => Some(ServerEnd::Timeout),
            3 => Some(ServerEnd::Shutdown),
            _ => None,
        }
    }
}

/// Where one request's time went, in llama.cpp's `timings` vocabulary.
///
/// Host timestamps taken where the engine thread already waits for the GPU
/// (a token is sampled on the host from logits it copied back), so nothing
/// here adds a synchronisation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Timings {
    /// Prompt tokens reused from the prefix cache.
    pub cache_n: usize,
    /// Prompt tokens prefilled (the prompt minus `cache_n`).
    pub prompt_n: usize,
    /// From getting a slot to the first token.
    pub prompt_ms: f64,
    /// Generated tokens.
    pub predicted_n: usize,
    /// From the first token to the last (llama.cpp's definition: the first
    /// token's own time is in `prompt_ms`).
    pub predicted_ms: f64,
    /// Draft tokens verified, and accepted, by speculative steps.
    pub draft_n: usize,
    pub draft_n_accepted: usize,
    /// Speculative steps that verified at least one draft token: with
    /// `draft_n` it gives the drafts verified per step, which is what makes
    /// `draft_n_accepted / draft_n` comparable between requests (a lone
    /// stream verifies a whole block, several streams only the rows the
    /// planner admits, and a step that carries prefill rows verifies none).
    pub draft_rounds: usize,
    /// From reaching the engine thread to getting a slot.
    pub queue_ms: f64,
    /// From arrival at the HTTP layer to the engine thread: tokenising the
    /// prompt and waiting for the step in flight.  With `queue_ms`,
    /// `prompt_ms` and `predicted_ms` it accounts for the whole request.
    pub intake_ms: f64,
    /// From arrival at the HTTP layer to the first token.
    pub ttft_ms: f64,
}

impl Timings {
    /// The timings of a request with several choices (`n > 1`) from its
    /// choices' own, `choices[0]` being the one that prefilled the prompt:
    /// the prompt fields (`cache_n`, `prompt_n`, `prompt_ms`, `queue_ms`,
    /// `ttft_ms`) are its; `predicted_n` and the draft counts are summed, and
    /// `predicted_ms` spans from the first choice's first token to the last
    /// token of any choice.
    pub fn merged(choices: &[Timings]) -> Timings {
        let Some(first) = choices.first() else {
            return Timings::default();
        };
        if choices.len() == 1 {
            return first.clone();
        }
        let started: Vec<&Timings> = choices.iter().filter(|t| t.ttft_ms > 0.0).collect();
        let t0 = started.iter().map(|t| t.ttft_ms).fold(f64::INFINITY, f64::min);
        let t1 = started.iter().map(|t| t.ttft_ms + t.predicted_ms).fold(0.0, f64::max);
        Timings {
            predicted_n: choices.iter().map(|t| t.predicted_n).sum(),
            predicted_ms: if started.is_empty() { 0.0 } else { (t1 - t0).max(0.0) },
            draft_n: choices.iter().map(|t| t.draft_n).sum(),
            draft_n_accepted: choices.iter().map(|t| t.draft_n_accepted).sum(),
            draft_rounds: choices.iter().map(|t| t.draft_rounds).sum(),
            ..first.clone()
        }
    }

    /// The `timings` object of a response, as llama.cpp's server writes it,
    /// plus `draft_rounds`, `queue_ms`, `intake_ms` and `ttft_ms`.  The four
    /// phases add up to the request's wall time (less the tail after its last
    /// token): `intake_ms` (arrival to the engine thread) + `queue_ms` (to a
    /// slot) + `prompt_ms` (to the first token) + `predicted_ms` (to the last).
    pub fn to_json(&self) -> serde_json::Value {
        let per = |n: usize, ms: f64| if ms > 0.0 { n as f64 * 1e3 / ms } else { 0.0 };
        let per_tok = |n: usize, ms: f64| if n > 0 { ms / n as f64 } else { 0.0 };
        serde_json::json!({
            "cache_n": self.cache_n,
            "prompt_n": self.prompt_n,
            "prompt_ms": self.prompt_ms,
            "prompt_per_token_ms": per_tok(self.prompt_n, self.prompt_ms),
            "prompt_per_second": per(self.prompt_n, self.prompt_ms),
            "predicted_n": self.predicted_n,
            "predicted_ms": self.predicted_ms,
            "predicted_per_token_ms": per_tok(self.predicted_n, self.predicted_ms),
            "predicted_per_second": per(self.predicted_n, self.predicted_ms),
            "draft_n": self.draft_n,
            "draft_n_accepted": self.draft_n_accepted,
            "draft_rounds": self.draft_rounds,
            "queue_ms": self.queue_ms,
            "intake_ms": self.intake_ms,
            "ttft_ms": self.ttft_ms,
        })
    }
}

/// What a request's hooks push to the HTTP thread.
#[derive(Clone, Debug)]
pub enum GenEvent {
    /// One emitted token.  `content` and `reasoning` are the text that became
    /// safe to send with it; both are empty while a stop string is still
    /// possible, and a token that only flips the `<think>` state sends nothing.
    Token {
        /// The choice it belongs to (`0..n`).
        index: usize,
        token: u32,
        content: String,
        reasoning: String,
        /// With `logprobs`: the logprobs of the tokens emitted since the last
        /// `Token` event, this one included (a token that sends no text sends
        /// no event, so its entry rides on the next one, or on `Done`).
        logprobs: Vec<TokenLogprob>,
    },
    /// With `prompt_logprobs`: one entry per prompt token, the first `None`
    /// (nothing precedes it).  Sent once (by choice 0), before its first
    /// `Token`.
    Prompt {
        logprobs: Vec<Option<TokenLogprob>>,
    },
    /// The choice is over.  Sent exactly once per choice.
    Done {
        /// The choice (`0..n`).
        index: usize,
        finish: Finish,
        content: String,
        reasoning: String,
        completion_tokens: usize,
        /// Every token the engine emitted, control tokens included, so the
        /// protocol parser can see the whole response.
        token_ids: Vec<u32>,
        /// Text from the first `<tool_call>` on, which a stream holds back
        /// (it is also in `content`).  Empty when there was none.
        tool_text: String,
        /// The end of `content` / `reasoning` that no `Token` event carried:
        /// what the stop matcher held back as a possible stop-string prefix
        /// or an incomplete UTF-8 sequence when the response ended.  A
        /// stream sends it before its finish.  (Held-back text inside a tool
        /// call is in `tool_text` instead.)
        held_content: String,
        held_reasoning: String,
        /// The stop string that ended the response, when one did.
        stop: Option<String>,
        /// Prompt tokens reused from the prefix cache.
        cached_tokens: usize,
        /// Boxed: it would make every event as large as this one.
        timings: Box<Timings>,
        /// With `logprobs`: one entry per token of `token_ids`.
        logprobs: Vec<TokenLogprob>,
    },
    /// The engine refused or failed the request (every choice of it).
    /// Terminal, like `Done`.
    Failed {
        message: String,
    },
}

impl GenEvent {
    pub fn is_terminal(&self) -> bool {
        matches!(self, GenEvent::Done { .. } | GenEvent::Failed { .. })
    }

    /// The `Done` of a choice the server ended before it got a slot: no
    /// tokens, only the time it waited.
    pub fn ended_in_queue(index: usize, finish: Finish, queue_ms: f64) -> Self {
        GenEvent::Done {
            index,
            finish,
            content: String::new(),
            reasoning: String::new(),
            completion_tokens: 0,
            token_ids: Vec::new(),
            tool_text: String::new(),
            held_content: String::new(),
            held_reasoning: String::new(),
            stop: None,
            cached_tokens: 0,
            timings: Box::new(Timings { queue_ms, ..Timings::default() }),
            logprobs: Vec::new(),
        }
    }
}

/// Everything a request needs, already tokenised.
pub struct GenerateRequest {
    /// The prompt, including one placeholder run per image.
    pub tokens: Vec<u32>,
    /// Positions in `tokens` where a message starts that the prefix cache
    /// may snapshot at (from the chat template; empty for completions).
    pub cache_points: Vec<usize>,
    /// How many of those tokens are the prompt, for the usage report.
    pub prompt_tokens: usize,
    pub images: Vec<ImageInput>,
    pub image_token_id: Option<u64>,
    pub max_new_tokens: usize,
    /// Choices (OpenAI's `n`): the prompt is prefilled once and forked
    /// (`tenyak_engine::Scheduler::submit_n`); choice `i` samples with seed
    /// `seed + i`.  0 is read as 1.
    pub n: usize,
    /// End-of-sequence tokens are masked until this many tokens were emitted.
    pub min_tokens: usize,
    pub sampling: SamplingParams,
    pub seed: Option<u64>,
    pub stops: StopSpec,
    /// Token ids that end the response (`<|im_end|>`, the config's EOS, …).
    pub stop_tokens: Vec<u32>,
    /// `<think>` / `</think>`, when the tokenizer has them.
    pub think_open: Option<u32>,
    pub think_close: Option<u32>,
    /// The generation prompt left a `<think>` block open, so the response
    /// starts in its reasoning.
    pub starts_in_reasoning: bool,
    /// `<tool_call>`, when the request offered tools: content from it on is
    /// held back from the stream and parsed as tool calls at the end.
    pub tool_call_open: Option<u32>,
    /// The grammar the response must follow (`response_format`, enforced
    /// `tool_choice`, strict tools), compiled and at its start.  It applies
    /// from the first token outside the reasoning block.
    pub grammar: Option<llguidance::Matcher>,
    /// Where the events go.
    pub events: Sender<GenEvent>,
    /// When the HTTP layer received the request (time to first token and
    /// end-to-end latency count from here).
    pub arrived: Instant,
    /// Logprobs of the emitted tokens, with this many alternatives each.
    pub logprobs: Option<usize>,
    /// Logprobs of the prompt's tokens, with this many alternatives each
    /// (always of the raw distribution).  The request then never resumes
    /// from the prefix cache.
    pub prompt_logprobs: Option<usize>,
    /// Which distribution `logprobs` describes.
    pub logprobs_mode: LogprobsMode,
    /// Added to the logits before the penalties; `-100` bans the token.
    pub logit_bias: Vec<(u32, f32)>,
}

impl GenerateRequest {
    /// A request with every option at its default: `tokens` as the prompt,
    /// the given sampling, no stops, images, grammar or logprobs.
    pub fn basic(tokens: Vec<u32>, max_new_tokens: usize, sampling: SamplingParams, events: Sender<GenEvent>) -> Self {
        GenerateRequest {
            prompt_tokens: tokens.len(),
            tokens,
            cache_points: Vec::new(),
            images: Vec::new(),
            image_token_id: None,
            max_new_tokens,
            n: 1,
            min_tokens: 0,
            sampling,
            seed: None,
            stops: StopSpec::default(),
            stop_tokens: Vec::new(),
            think_open: None,
            think_close: None,
            starts_in_reasoning: false,
            tool_call_open: None,
            grammar: None,
            events,
            arrived: Instant::now(),
            logprobs: None,
            prompt_logprobs: None,
            logprobs_mode: LogprobsMode::Raw,
            logit_bias: Vec::new(),
        }
    }
}

/// The per-request hooks the scheduler calls.
pub struct ServeHooks {
    sampler: Sampler,
    history: TokenHistory,
    decoder: StreamDecoder,
    stop_tokens: Vec<u32>,
    think_open: Option<u32>,
    think_close: Option<u32>,
    in_reasoning: bool,
    tool_call_open: Option<u32>,
    in_tool_call: bool,
    tool_text: String,
    /// The request's grammar, when it has one (see [`crate::grammar`]).
    constraint: Option<Constraint>,
    min_tokens: usize,
    content: String,
    reasoning: String,
    finish: Option<Finish>,
    events: Sender<GenEvent>,
    completion_tokens: usize,
    token_ids: Vec<u32>,
    done_sent: bool,
    cached_tokens: usize,
    prompt_tokens: usize,
    /// Which choice of the request this is; only choice 0 counts the prompt
    /// in the metrics and computes its logprobs.
    index: usize,
    // ---- timing and accounting ----
    stats: Arc<WorkerStats>,
    /// Set by the worker when it ends this request (a failed step, a
    /// timeout, a shutdown).
    ended: Arc<EndedBy>,
    /// Shared across all choices of a request; stamped once when the request
    /// is first admitted to a slot so `--request-timeout` counts generation
    /// (prefill + decode) rather than queue wait.
    admitted_at: Option<Arc<OnceLock<Instant>>>,
    arrived: Instant,
    submitted: Instant,
    admitted: Option<Instant>,
    first_token: Option<Instant>,
    last_token: Option<Instant>,
    draft_n: usize,
    draft_n_accepted: usize,
    draft_rounds: usize,
    /// Metrics recorded (exactly once per request).
    accounted: bool,
    // ---- logprobs and logit_bias ----
    lp_top: Option<usize>,
    lp_mode: LogprobsMode,
    lp_scratch: LogprobScratch,
    /// The raw row, kept while the sampler modifies its own copy.
    lp_raw: Vec<f32>,
    /// Sampled, not yet through `on_token`.
    lp_queue: VecDeque<TokenLogprob>,
    /// Through `on_token`, not yet sent with a `Token` event.
    lp_pending: Vec<TokenLogprob>,
    lp_all: Vec<TokenLogprob>,
    /// Finite biases, and the tokens a `-100` bias bans.
    bias: Vec<(u32, f32)>,
    banned: Vec<u32>,
    prompt_top: Option<usize>,
    prompt: Vec<u32>,
    prompt_lp: Vec<Option<TokenLogprob>>,
    prompt_filled: usize,
    prompt_sent: bool,
}

impl ServeHooks {
    /// `ended` is where the worker says why it ended this request.
    pub fn new(tok: Arc<Tokenizer>, req: &GenerateRequest, stats: Arc<WorkerStats>, ended: Arc<EndedBy>) -> Self {
        Self::choice(tok, req, stats, ended, 0)
    }

    /// The hooks of choice `index` of a request with `n > 1` choices: its
    /// sampler is seeded with `seed + index` (with no seed, each choice
    /// draws its own), and only choice 0 counts the prompt and computes
    /// its logprobs.
    pub fn choice(tok: Arc<Tokenizer>, req: &GenerateRequest, stats: Arc<WorkerStats>, ended: Arc<EndedBy>, index: usize) -> Self {
        let prompt_top = if index == 0 { req.prompt_logprobs } else { None };
        // A prompt's own tokens are penalised too, which is what the OpenAI
        // presence and frequency penalties mean.
        let history = TokenHistory::with_tokens(&req.tokens);
        ServeHooks {
            sampler: Sampler::new(req.sampling, req.seed.map(|s| s.wrapping_add(index as u64))),
            history,
            decoder: StreamDecoder::new(tok, req.stops.clone()),
            stop_tokens: req.stop_tokens.clone(),
            think_open: req.think_open,
            think_close: req.think_close,
            // The chat template opens the reasoning block itself when thinking
            // is on, so generation starts inside it; with thinking off it
            // writes an empty, closed block and generation starts in content.
            in_reasoning: req.starts_in_reasoning && req.think_close.is_some(),
            tool_call_open: req.tool_call_open,
            in_tool_call: false,
            tool_text: String::new(),
            constraint: None,
            min_tokens: req.min_tokens,
            content: String::new(),
            reasoning: String::new(),
            finish: None,
            events: req.events.clone(),
            completion_tokens: 0,
            token_ids: Vec::new(),
            done_sent: false,
            cached_tokens: 0,
            prompt_tokens: req.tokens.len(),
            index,
            stats,
            ended,
            admitted_at: None,
            arrived: req.arrived,
            submitted: Instant::now(),
            admitted: None,
            first_token: None,
            last_token: None,
            draft_n: 0,
            draft_n_accepted: 0,
            draft_rounds: 0,
            accounted: false,
            lp_top: req.logprobs,
            lp_mode: req.logprobs_mode,
            lp_scratch: LogprobScratch::default(),
            lp_raw: Vec::new(),
            lp_queue: VecDeque::new(),
            lp_pending: Vec::new(),
            lp_all: Vec::new(),
            bias: req.logit_bias.iter().copied().filter(|&(_, b)| b > -100.0 && b != 0.0).collect(),
            banned: req.logit_bias.iter().filter(|&&(_, b)| b <= -100.0).map(|&(t, _)| t).collect(),
            prompt_top,
            prompt: if prompt_top.is_some() { req.tokens.clone() } else { Vec::new() },
            prompt_lp: if prompt_top.is_some() { vec![None; req.tokens.len()] } else { Vec::new() },
            prompt_filled: 0,
            prompt_sent: false,
        }
    }

    /// Send the prompt's logprobs, once (whatever is filled in by then).
    fn send_prompt(&mut self) {
        if self.prompt_top.is_none() || self.prompt_sent {
            return;
        }
        self.prompt_sent = true;
        let _ = self.events.send(GenEvent::Prompt { logprobs: std::mem::take(&mut self.prompt_lp) });
    }

    /// Constrain the response to a grammar (taken out of the request, since
    /// a matcher is not `Clone`).  Starts the helper thread that computes
    /// its masks.
    pub fn with_grammar(mut self, grammar: Option<llguidance::Matcher>) -> Self {
        self.constraint = grammar.map(Constraint::new);
        self
    }

    /// Record the first admission instant in `admitted`, shared across all
    /// choices of a request so `--request-timeout` starts at dequeue.
    pub fn with_admitted(mut self, admitted: Arc<OnceLock<Instant>>) -> Self {
        self.admitted_at = Some(admitted);
        self
    }

    /// Whether the grammar applies to the next token: there is one, and the
    /// response is past its reasoning.
    fn constrained(&self) -> bool {
        self.constraint.is_some() && !self.in_reasoning
    }

    fn metrics(&self) -> &Metrics {
        &self.stats.metrics
    }

    /// This request's timings so far, `now` being its end.
    fn timings(&self, now: Instant) -> Timings {
        let ms = |a: Instant, b: Instant| b.saturating_duration_since(a).as_secs_f64() * 1e3;
        let admitted = self.admitted.unwrap_or(now);
        let first = self.first_token;
        Timings {
            cache_n: self.cached_tokens,
            prompt_n: self.prompt_tokens.saturating_sub(self.cached_tokens),
            prompt_ms: ms(admitted, first.unwrap_or(now)),
            predicted_n: self.completion_tokens,
            predicted_ms: match (first, self.last_token) {
                (Some(f), Some(l)) => ms(f, l),
                _ => 0.0,
            },
            draft_n: self.draft_n,
            draft_n_accepted: self.draft_n_accepted,
            draft_rounds: self.draft_rounds,
            queue_ms: ms(self.submitted, admitted),
            intake_ms: ms(self.arrived, self.submitted),
            ttft_ms: first.map_or(0.0, |f| ms(self.arrived, f)),
        }
    }

    /// Record the finished request in the server-wide metrics.  Once.
    fn account(&mut self, now: Instant) {
        if self.accounted {
            return;
        }
        self.accounted = true;
        let finish = self.finish.unwrap_or(Finish::Length);
        let outcome = if self.ended.get() == Some(ServerEnd::Failed) {
            Outcome::Error
        } else {
            finish.outcome()
        };
        let secs = |a: Instant, b: Instant| b.saturating_duration_since(a).as_secs_f64();
        let m = &self.stats.metrics;
        if self.first_token.is_none() && self.index == 0 {
            // never got past its prefill: count its prompt now
            m.prompt_tokens.fetch_add(self.prompt_tokens as u64, Ordering::Relaxed);
        }
        m.finished(outcome);
        m.e2e.observe(secs(self.arrived, self.last_token.unwrap_or(now)));
        if let (Some(a), Some(f)) = (self.admitted, self.first_token) {
            m.prefill.observe(secs(a, f));
            m.decode.observe(secs(f, self.last_token.unwrap_or(f)));
        }
        if self.index == 0 {
            m.prompt_len.observe(self.prompt_tokens as f64);
        }
        m.gen_len.observe(self.completion_tokens as f64);
    }

    fn send_done(&mut self) {
        if self.done_sent {
            return;
        }
        self.done_sent = true;
        // Whatever the stream held back (an incomplete UTF-8 sequence, or a
        // suffix that never became a stop) belongs in the complete response.
        // A stream has not sent it yet: it goes out with `Done`.
        let tail = self.decoder.take_tail();
        let (mut held_content, mut held_reasoning) = (String::new(), String::new());
        if !tail.is_empty() {
            if self.in_reasoning {
                self.reasoning.push_str(&tail);
                held_reasoning = tail;
            } else {
                if self.in_tool_call {
                    self.tool_text.push_str(&tail);
                } else {
                    held_content.push_str(&tail);
                }
                self.content.push_str(&tail);
            }
        }
        self.send_prompt();
        let finish = self.finish.unwrap_or(Finish::Length);
        let now = Instant::now();
        self.account(now);
        let timings = Box::new(self.timings(now));
        let _ = self.events.send(GenEvent::Done {
            index: self.index,
            finish,
            content: std::mem::take(&mut self.content),
            reasoning: std::mem::take(&mut self.reasoning),
            completion_tokens: self.completion_tokens,
            token_ids: std::mem::take(&mut self.token_ids),
            tool_text: std::mem::take(&mut self.tool_text),
            held_content,
            held_reasoning,
            stop: self.decoder.stop_text().map(str::to_string),
            cached_tokens: self.cached_tokens,
            timings,
            logprobs: std::mem::take(&mut self.lp_all),
        });
    }
}

impl RequestHooks for ServeHooks {
    fn sample(&mut self, row: &mut [f32]) -> u32 {
        let raw_lp = self.lp_top.is_some() && self.lp_mode == LogprobsMode::Raw;
        if raw_lp {
            self.lp_raw.clear();
            self.lp_raw.extend_from_slice(row);
        }
        let constrained = self.constrained();
        let mask = match self.constraint.as_mut().filter(|_| constrained).map(|c| c.mask()) {
            Some(Ok(m)) => {
                apply_mask(m, row);
                Some(m)
            }
            // a matcher error ends the request in `on_token`
            Some(Err(_)) | None => None,
        };
        if self.completion_tokens < self.min_tokens {
            // a grammar that only allows the end keeps it
            let more = mask.is_none_or(|m| m.num_set() > self.stop_tokens.iter().filter(|&&t| m.is_allowed(t)).count());
            if more {
                for &t in &self.stop_tokens {
                    if let Some(x) = row.get_mut(t as usize) {
                        *x = f32::NEG_INFINITY;
                    }
                }
            }
        }
        // logit_bias before the penalties (vLLM's order); -100 bans
        for &(t, b) in &self.bias {
            if let Some(x) = row.get_mut(t as usize) {
                *x += b;
            }
        }
        for &t in &self.banned {
            if let Some(x) = row.get_mut(t as usize) {
                *x = f32::NEG_INFINITY;
            }
        }
        let tok = self.sampler.sample(row, &self.history);
        let tok = match mask {
            // The sampler gives a `-inf` logit a weight of exp(-87) rather
            // than zero (see `exp_f32`), so a disallowed (or banned) token is
            // possible in principle, if never seen; it is never let through.
            Some(m) if !m.is_allowed(tok) => crate::sampler::argmax(row),
            _ if self.banned.contains(&tok) => crate::sampler::argmax(row),
            _ => tok,
        };
        if let Some(k) = self.lp_top {
            let lp = if raw_lp {
                row_logprobs(&self.lp_raw, 1.0, tok, k, &mut self.lp_scratch)
            } else {
                // the row now carries the bias, mask, bans and penalties;
                // temperature is the last step before the truncations
                let t = self.sampler.params().temperature;
                let scale = if t > 0.0 { 1.0 / t } else { 1.0 };
                row_logprobs(row, scale, tok, k, &mut self.lp_scratch)
            };
            self.lp_queue.push_back(lp);
        }
        tok
    }

    fn on_token(&mut self, token: u32) -> bool {
        let now = Instant::now();
        if self.first_token.is_none() {
            self.first_token = Some(now);
            let m = self.metrics();
            if self.index == 0 {
                m.prompt_tokens.fetch_add(self.prompt_tokens as u64, Ordering::Relaxed);
            }
            m.ttft.observe(now.saturating_duration_since(self.arrived).as_secs_f64());
        }
        self.last_token = Some(now);
        self.completion_tokens += 1;
        self.token_ids.push(token);
        self.history.push(token);
        if self.lp_top.is_some() {
            if let Some(lp) = self.lp_queue.pop_front() {
                debug_assert_eq!(lp.token, token, "logprobs out of step with the tokens");
                self.lp_all.push(lp.clone());
                self.lp_pending.push(lp);
            }
        }

        if self.constrained() && !self.stop_tokens.contains(&token) {
            let c = self.constraint.as_mut().expect("constrained");
            if let Err(e) = c.mask() {
                eprintln!("[tenyak] grammar failed, the request ends here: {e}");
                self.finish = Some(Finish::Stop);
                return true;
            }
            c.commit(token);
        }

        // A stop only records the reason: the scheduler reaps the request at
        // the end of this step and `on_finish` sends `Done` then, after a
        // speculative step's `on_spec` has counted its drafts.
        if self.stop_tokens.contains(&token) {
            self.finish = Some(Finish::Stop);
            return true;
        }
        if Some(token) == self.think_close {
            self.in_reasoning = false;
            return false;
        }
        if Some(token) == self.think_open {
            self.in_reasoning = true;
            return false;
        }
        if !self.in_reasoning && Some(token) == self.tool_call_open {
            self.in_tool_call = true;
        }

        let (delta, hit) = self.decoder.push(token);
        if !delta.is_empty() {
            let (content, reasoning) = if self.in_reasoning {
                self.reasoning.push_str(&delta);
                (String::new(), delta)
            } else if self.in_tool_call {
                self.content.push_str(&delta);
                self.tool_text.push_str(&delta);
                (String::new(), String::new())
            } else {
                self.content.push_str(&delta);
                (delta, String::new())
            };
            if self
                .events
                .send(GenEvent::Token {
                    index: self.index,
                    token,
                    content,
                    reasoning,
                    logprobs: std::mem::take(&mut self.lp_pending),
                })
                .is_err()
            {
                // The client is gone: stop burning GPU on it.
                self.finish = Some(Finish::Cancelled);
                self.done_sent = true;
                self.account(Instant::now());
                return true;
            }
        }
        if hit.is_some() {
            self.finish = Some(Finish::Stop);
            return true;
        }
        false
    }

    fn on_admit(&mut self, cached_tokens: usize) {
        if self.prompt.len() <= 1 {
            // no position has a predecessor: nothing to compute
            self.send_prompt();
        }
        self.cached_tokens = cached_tokens;
        let now = Instant::now();
        self.admitted = Some(now);
        if let Some(slot) = &self.admitted_at {
            let _ = slot.set(now);
        }
        // only choice 0 waited for a slot; a later choice starts when the
        // first one's prompt is consumed (`Scheduler::submit_n`)
        if self.index == 0 {
            let waited = now.saturating_duration_since(self.submitted);
            self.metrics().queue.observe(waited.as_secs_f64());
            // the longest wait for a slot since the server started, for /health
            self.stats.max_queue_us.fetch_max(waited.as_micros() as u64, Ordering::Relaxed);
        }
    }

    fn on_spec(&mut self, drafted: usize, accepted: usize) {
        self.draft_n += drafted;
        self.draft_n_accepted += accepted;
        self.draft_rounds += 1;
    }

    fn wants_prompt_logits(&self) -> bool {
        self.prompt_top.is_some()
    }

    fn on_prompt_logits(&mut self, first: usize, rows: &[u16], vocab: usize) {
        let (Some(k), Some(n)) = (self.prompt_top, rows.len().checked_div(vocab)) else {
            return;
        };
        let Some(targets) = self.prompt.get(first + 1..first + 1 + n) else {
            return;
        };
        for (i, lp) in rows_logprobs_bf16(rows, vocab, targets, k).into_iter().enumerate() {
            self.prompt_lp[first + 1 + i] = Some(lp);
        }
        self.prompt_filled += n;
        if self.prompt_filled + 1 >= self.prompt.len() {
            self.send_prompt();
        }
    }

    fn on_finish(&mut self, _tokens: &[u32], reason: FinishReason) {
        if let Some(c) = &self.constraint {
            if grammar_trace() {
                let t = c.time();
                eprintln!(
                    "[grammar] {} masks ({} ready when sampled): computing {:.2} ms in all, sampling spent {:.2} ms",
                    t.masks,
                    t.ready,
                    t.compute_s * 1e3,
                    t.wait_s * 1e3
                );
            }
        }
        if self.finish.is_none() {
            self.finish = Some(match reason {
                FinishReason::Eos | FinishReason::Stopped => Finish::Stop,
                FinishReason::Length | FinishReason::DryRun => Finish::Length,
                FinishReason::Cancelled => match self.ended.get() {
                    Some(ServerEnd::Timeout) => Finish::Timeout,
                    Some(ServerEnd::Shutdown) => Finish::Shutdown,
                    _ => Finish::Cancelled,
                },
            });
        }
        self.send_done();
    }
}

/// `TENYAK_GRAMMAR_TRACE=1`: log each constrained request's mask times.
fn grammar_trace() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| std::env::var("TENYAK_GRAMMAR_TRACE").as_deref() == Ok("1"))
}
