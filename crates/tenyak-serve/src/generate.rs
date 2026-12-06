//! One request's worth of state on top of the scheduler.
//!
//! The scheduler knows how to batch; it does not know what a request wants.
//! [`ServeHooks`] is the `tenyak_engine::RequestHooks` implementation that
//! carries the sampler, the penalty history, the stop matcher and the event
//! stream, so all of that lives outside the engine crate and the scheduler stays
//! a planner.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::time::Instant;

use tenyak_engine::forward::ImageInput;
use tenyak_engine::scheduler::{FinishReason, RequestHooks};
use tenyak_tokenizer::Tokenizer;

use crate::grammar::{apply_mask, Constraint};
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
}

impl Finish {
    pub fn as_openai(self) -> &'static str {
        match self {
            Finish::Stop => "stop",
            Finish::Length => "length",
            Finish::Cancelled => "stop",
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
    /// From reaching the engine thread to getting a slot.
    pub queue_ms: f64,
    /// From arrival at the HTTP layer to the first token.
    pub ttft_ms: f64,
}

impl Timings {
    /// The `timings` object of a response, as llama.cpp's server writes it,
    /// plus `queue_ms` and `ttft_ms`.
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
            "queue_ms": self.queue_ms,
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
        token: u32,
        content: String,
        reasoning: String,
    },
    /// The request is over.  Sent exactly once.
    Done {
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
        /// Prompt tokens reused from the prefix cache.
        cached_tokens: usize,
        timings: Timings,
    },
    /// The engine refused or failed the request.  Terminal, like `Done`.
    Failed {
        message: String,
    },
}

impl GenEvent {
    pub fn is_terminal(&self) -> bool {
        matches!(self, GenEvent::Done { .. } | GenEvent::Failed { .. })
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
    // ---- timing and accounting ----
    stats: Arc<WorkerStats>,
    /// Set by the worker when a step failed under this request.
    failed: Arc<AtomicBool>,
    arrived: Instant,
    submitted: Instant,
    admitted: Option<Instant>,
    first_token: Option<Instant>,
    last_token: Option<Instant>,
    draft_n: usize,
    draft_n_accepted: usize,
    /// Metrics recorded (exactly once per request).
    accounted: bool,
}

impl ServeHooks {
    /// `failed` is the worker's flag for "a step failed under this request".
    pub fn new(tok: Arc<Tokenizer>, req: &GenerateRequest, stats: Arc<WorkerStats>, failed: Arc<AtomicBool>) -> Self {
        // A prompt's own tokens are penalised too, which is what the OpenAI
        // presence and frequency penalties mean.
        let history = TokenHistory::with_tokens(&req.tokens);
        ServeHooks {
            sampler: Sampler::new(req.sampling, req.seed),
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
            stats,
            failed,
            arrived: req.arrived,
            submitted: Instant::now(),
            admitted: None,
            first_token: None,
            last_token: None,
            draft_n: 0,
            draft_n_accepted: 0,
            accounted: false,
        }
    }

    /// Constrain the response to a grammar (taken out of the request, since
    /// a matcher is not `Clone`).  Starts the helper thread that computes
    /// its masks.
    pub fn with_grammar(mut self, grammar: Option<llguidance::Matcher>) -> Self {
        self.constraint = grammar.map(Constraint::new);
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
            queue_ms: ms(self.submitted, admitted),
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
        let outcome = if self.failed.load(Ordering::Relaxed) {
            Outcome::Error
        } else {
            match finish {
                Finish::Stop => Outcome::Stop,
                Finish::Length => Outcome::Length,
                Finish::Cancelled => Outcome::Abort,
            }
        };
        let secs = |a: Instant, b: Instant| b.saturating_duration_since(a).as_secs_f64();
        let m = &self.stats.metrics;
        if self.first_token.is_none() {
            // never got past its prefill: count its prompt now
            m.prompt_tokens.fetch_add(self.prompt_tokens as u64, Ordering::Relaxed);
        }
        m.finished(outcome);
        m.e2e.observe(secs(self.arrived, self.last_token.unwrap_or(now)));
        if let (Some(a), Some(f)) = (self.admitted, self.first_token) {
            m.prefill.observe(secs(a, f));
            m.decode.observe(secs(f, self.last_token.unwrap_or(f)));
        }
        m.prompt_len.observe(self.prompt_tokens as f64);
        m.gen_len.observe(self.completion_tokens as f64);
    }

    fn send_done(&mut self) {
        if self.done_sent {
            return;
        }
        self.done_sent = true;
        // Whatever the stream held back (an incomplete UTF-8 sequence, or a
        // suffix that never became a stop) belongs in the complete response.
        let tail = self.decoder.take_tail();
        if !tail.is_empty() {
            if self.in_reasoning {
                self.reasoning.push_str(&tail);
            } else {
                if self.in_tool_call {
                    self.tool_text.push_str(&tail);
                }
                self.content.push_str(&tail);
            }
        }
        let finish = self.finish.unwrap_or(Finish::Length);
        let now = Instant::now();
        self.account(now);
        let timings = self.timings(now);
        let _ = self.events.send(GenEvent::Done {
            finish,
            content: std::mem::take(&mut self.content),
            reasoning: std::mem::take(&mut self.reasoning),
            completion_tokens: self.completion_tokens,
            token_ids: std::mem::take(&mut self.token_ids),
            tool_text: std::mem::take(&mut self.tool_text),
            cached_tokens: self.cached_tokens,
            timings,
        });
    }
}

impl RequestHooks for ServeHooks {
    fn sample(&mut self, row: &mut [f32]) -> u32 {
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
        let tok = self.sampler.sample(row, &self.history);
        match mask {
            // The sampler gives a `-inf` logit a weight of exp(-87) rather
            // than zero (see `exp_f32`), so a disallowed token is possible in
            // principle, if never seen; it is never let through.
            Some(m) if !m.is_allowed(tok) => crate::sampler::argmax(row),
            _ => tok,
        }
    }

    fn on_token(&mut self, token: u32) -> bool {
        let now = Instant::now();
        if self.first_token.is_none() {
            self.first_token = Some(now);
            let m = self.metrics();
            m.prompt_tokens.fetch_add(self.prompt_tokens as u64, Ordering::Relaxed);
            m.ttft.observe(now.saturating_duration_since(self.arrived).as_secs_f64());
        }
        self.last_token = Some(now);
        self.completion_tokens += 1;
        self.token_ids.push(token);
        self.history.push(token);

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
                    token,
                    content,
                    reasoning,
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
        self.cached_tokens = cached_tokens;
        let now = Instant::now();
        self.admitted = Some(now);
        self.metrics().queue.observe(now.saturating_duration_since(self.submitted).as_secs_f64());
    }

    fn on_spec(&mut self, drafted: usize, accepted: usize) {
        self.draft_n += drafted;
        self.draft_n_accepted += accepted;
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
                FinishReason::Cancelled => Finish::Cancelled,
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
