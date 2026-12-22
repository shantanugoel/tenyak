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

use knobs::Ns;
use tenyak_engine::runner::ImageInput;
use tenyak_engine::scheduler::{FinishReason, RequestHooks};
use tenyak_tokenizer::vocab::{
    CONTENT_INVOKE_TOOL_JSON, CONTENT_INVOKE_TOOL_TEXT, CONTENT_TEXT, CONTENT_THINKING,
    CONTENT_TOOL_ERROR, END_MESSAGE, MESSAGE_MODEL, THINK_C, THINK_O, TOOL_CALL_O,
};
use tenyak_tokenizer::{StreamProtocol, Tokenizer};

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
    /// Token ids that end the response (`<|im_end|>`, `<|content_model_end_sampling|>`,
    /// the config's EOS, …).
    pub stop_tokens: Vec<u32>,
    /// Enable chat-format token routing (`<think>`, `<|message_model|>`,
    /// tool-call buffering) in [`ServeHooks`].  False for raw completions.
    pub chat_stream: bool,
    /// The generation prompt left a `<think>` block open, so the response
    /// starts in its reasoning (Qwen4 when thinking is enabled).
    pub starts_in_reasoning: bool,
    /// Whether the request offered tools (for Qwen4 `<tool_call>` buffering).
    pub parse_tools: bool,
    /// The grammar the response must follow (`response_format`, enforced
    /// `tool_choice`, strict tools), compiled and at its start.  For Qwen4 it
    /// applies from the first token outside the reasoning block; for Inkling2
    /// it applies from token 0.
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
            chat_stream: false,
            starts_in_reasoning: false,
            parse_tools: false,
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

/// Message phase while streaming an Inkling2 assistant turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InklingPhase {
    Idle,
    InHeader,
    InThinking,
    InText,
    InToolJson,
}

/// Per-format streaming state machine for assistant responses.
enum ChatStreamState {
    Plain,
    Qwen4 {
        think_open: Option<u32>,
        think_close: Option<u32>,
        tool_call_open: Option<u32>,
        in_reasoning: bool,
        in_tool_call: bool,
    },
    Inkling2 {
        message_model: u32,
        content_thinking: u32,
        content_text: u32,
        content_tool_error: u32,
        content_invoke_tool_text: u32,
        content_invoke_tool_json: u32,
        end_message: u32,
        parse_tools: bool,
        phase: InklingPhase,
    },
    Mistral {
        think_open: u32,
        think_close: u32,
        tool_calls: Option<u32>,
        in_reasoning: bool,
        in_tool_call: bool,
    },
}

impl ChatStreamState {
    fn new(tok: &Tokenizer, chat_stream: bool, starts_in_reasoning: bool, parse_tools: bool) -> Self {
        if !chat_stream {
            return ChatStreamState::Plain;
        }
        match tok.chat_format().caps().stream {
            StreamProtocol::ThinkToolTags => {
                let think_open = tok.special_token_id(THINK_O);
                let think_close = tok.special_token_id(THINK_C);
                let tool_call_open = if parse_tools {
                    tok.special_token_id(TOOL_CALL_O)
                } else {
                    None
                };
                ChatStreamState::Qwen4 {
                    think_open,
                    think_close,
                    tool_call_open,
                    // The chat template opens the reasoning block itself when thinking
                    // is on, so generation starts inside it; with thinking off it
                    // writes an empty, closed block and generation starts in content.
                    in_reasoning: starts_in_reasoning && think_close.is_some(),
                    in_tool_call: false,
                }
            }
            StreamProtocol::MessagePhases => {
                let sp = |name: &str| tok.special_token_id(name);
                match (
                    sp(MESSAGE_MODEL),
                    sp(CONTENT_THINKING),
                    sp(CONTENT_TEXT),
                    sp(CONTENT_TOOL_ERROR),
                    sp(CONTENT_INVOKE_TOOL_TEXT),
                    sp(CONTENT_INVOKE_TOOL_JSON),
                    sp(END_MESSAGE),
                ) {
                    (
                        Some(message_model),
                        Some(content_thinking),
                        Some(content_text),
                        Some(content_tool_error),
                        Some(content_invoke_tool_text),
                        Some(content_invoke_tool_json),
                        Some(end_message),
                    ) => ChatStreamState::Inkling2 {
                        message_model,
                        content_thinking,
                        content_text,
                        content_tool_error,
                        content_invoke_tool_text,
                        content_invoke_tool_json,
                        end_message,
                        parse_tools,
                        phase: InklingPhase::Idle,
                    },
                    _ => ChatStreamState::Plain,
                }
            }
            StreamProtocol::ThinkArgsTags => {
                let fmt = tok.chat_format();
                let (think_o, think_c) = fmt.reasoning_delimiters();
                let sp = |name: &str| tok.special_token_id(name);
                match (sp(think_o), sp(think_c)) {
                    (Some(think_open), Some(think_close)) => ChatStreamState::Mistral {
                        think_open,
                        think_close,
                        tool_calls: if parse_tools { sp(fmt.tool_delimiters().0) } else { None },
                        in_reasoning: false,
                        in_tool_call: false,
                    },
                    _ => ChatStreamState::Plain,
                }
            }
            StreamProtocol::Unsupported => ChatStreamState::Plain,
        }
    }

    fn in_reasoning(&self) -> bool {
        match self {
            ChatStreamState::Plain => false,
            ChatStreamState::Qwen4 { in_reasoning, .. } => *in_reasoning,
            ChatStreamState::Inkling2 { phase, .. } => *phase == InklingPhase::InThinking,
            ChatStreamState::Mistral { in_reasoning, .. } => *in_reasoning,
        }
    }

    fn in_tool_call(&self) -> bool {
        match self {
            ChatStreamState::Plain => false,
            ChatStreamState::Qwen4 { in_tool_call, .. } => *in_tool_call,
            ChatStreamState::Inkling2 { phase, .. } => *phase == InklingPhase::InToolJson,
            ChatStreamState::Mistral { in_tool_call, .. } => *in_tool_call,
        }
    }

    /// Whether the grammar mask applies to the next token.
    ///
    /// Qwen4's grammar starts after `</think>`; Inkling2's grammar includes
    /// the thinking messages (only when thinking is on) and stays active from
    /// token 0.
    fn grammar_active(&self) -> bool {
        match self {
            ChatStreamState::Qwen4 { in_reasoning, .. } => !*in_reasoning,
            ChatStreamState::Plain
            | ChatStreamState::Inkling2 { .. }
            | ChatStreamState::Mistral { .. } => true,
        }
    }
}

/// The per-request hooks the scheduler calls.
pub struct ServeHooks {
    sampler: Sampler,
    history: TokenHistory,
    decoder: StreamDecoder,
    stop_tokens: Vec<u32>,
    stream_state: ChatStreamState,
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
        let stream_state = ChatStreamState::new(
            &tok,
            req.chat_stream,
            req.starts_in_reasoning,
            req.parse_tools,
        );
        let mut decoder = StreamDecoder::new(tok, req.stops.clone());
        decoder.set_text_stops(!stream_state.in_reasoning());
        ServeHooks {
            sampler: Sampler::new(req.sampling, req.seed.map(|s| s.wrapping_add(index as u64))),
            history,
            decoder,
            stop_tokens: req.stop_tokens.clone(),
            stream_state,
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

    /// Whether the grammar applies to the next token.
    fn constrained(&self) -> bool {
        self.constraint.is_some() && self.stream_state.grammar_active()
    }

    /// Record and emit a text/reasoning/tool delta according to the current stream phase.
    /// Returns `true` if the event receiver hung up (request cancelled).
    fn emit_delta(&mut self, delta: String, token: u32) -> bool {
        if delta.is_empty() {
            return false;
        }
        if self.stream_state.in_tool_call() {
            self.content.push_str(&delta);
            self.tool_text.push_str(&delta);
            return false;
        }
        let (content, reasoning) = if self.stream_state.in_reasoning() {
            self.reasoning.push_str(&delta);
            (String::new(), delta)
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
        false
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
            if self.stream_state.in_reasoning() {
                self.reasoning.push_str(&tail);
                held_reasoning = tail;
            } else {
                if self.stream_state.in_tool_call() {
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
        match &mut self.stream_state {
            ChatStreamState::Plain => {}
            ChatStreamState::Qwen4 {
                think_open,
                think_close,
                tool_call_open,
                in_reasoning,
                in_tool_call,
            } => {
                let (to, tc, tool, ir, itc) = (*think_open, *think_close, *tool_call_open, *in_reasoning, *in_tool_call);
                if Some(token) == tc {
                    if ir {
                        let tail = self.decoder.flush_segment_for(true);
                        let hung = self.emit_delta(tail, token);
                        if let ChatStreamState::Qwen4 { in_reasoning, .. } = &mut self.stream_state {
                            *in_reasoning = false;
                        }
                        if hung {
                            return true;
                        }
                    }
                    return false;
                }
                if Some(token) == to {
                    if !ir {
                        let tail = self.decoder.flush_segment_for(false);
                        let hung = self.emit_delta(tail, token);
                        if let ChatStreamState::Qwen4 { in_reasoning, .. } = &mut self.stream_state {
                            *in_reasoning = true;
                        }
                        if hung {
                            return true;
                        }
                    }
                    return false;
                }
                if !ir && Some(token) == tool && !itc {
                    if let ChatStreamState::Qwen4 { in_tool_call, .. } = &mut self.stream_state {
                        *in_tool_call = true;
                    }
                }
            }
            ChatStreamState::Inkling2 {
                message_model,
                content_thinking,
                content_text,
                content_tool_error,
                content_invoke_tool_text,
                content_invoke_tool_json,
                end_message,
                parse_tools,
                phase,
            } => {
                let (mm, ct, cx, ce, ctt, ctj, em, pt) = (
                    *message_model,
                    *content_thinking,
                    *content_text,
                    *content_tool_error,
                    *content_invoke_tool_text,
                    *content_invoke_tool_json,
                    *end_message,
                    *parse_tools,
                );
                let next_phase = if token == mm {
                    Some(InklingPhase::InHeader)
                } else if token == ct {
                    Some(InklingPhase::InThinking)
                } else if token == cx || token == ce || token == ctt {
                    Some(InklingPhase::InText)
                } else if token == ctj {
                    Some(if pt {
                        InklingPhase::InToolJson
                    } else {
                        InklingPhase::InText
                    })
                } else if token == em {
                    Some(InklingPhase::Idle)
                } else {
                    None
                };
                if let Some(next) = next_phase {
                    let tail = self.decoder.flush_segment_for(next != InklingPhase::InThinking);
                    if self.emit_delta(tail, token) {
                        return true;
                    }
                    if let ChatStreamState::Inkling2 { phase, .. } = &mut self.stream_state {
                        *phase = next;
                    }
                    return false;
                }
                if matches!(phase, InklingPhase::Idle | InklingPhase::InHeader) {
                    return false;
                }
            }
            ChatStreamState::Mistral { think_open, think_close, tool_calls, in_reasoning, in_tool_call } => {
                // (a marker that is not text itself, in reasoning after it, in a tool call after it)
                let next = if token == *think_open {
                    Some((true, true, *in_tool_call))
                } else if token == *think_close {
                    Some((true, false, *in_tool_call))
                } else if Some(token) == *tool_calls && !*in_tool_call {
                    Some((false, false, true))
                } else {
                    None
                };
                if let Some((marker, reasoning, tool)) = next {
                    if (reasoning, tool) != (*in_reasoning, *in_tool_call) {
                        let tail = self.decoder.flush_segment_for(!reasoning);
                        let hung = self.emit_delta(tail, token);
                        if let ChatStreamState::Mistral { in_reasoning, in_tool_call, .. } = &mut self.stream_state {
                            (*in_reasoning, *in_tool_call) = (reasoning, tool);
                        }
                        if hung {
                            return true;
                        }
                    }
                    if marker {
                        return false;
                    }
                }
            }
        }

        let (delta, hit) = self.decoder.push(token);
        if self.emit_delta(delta, token) {
            return true;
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

/// `TENYAK_DEBUG=grammar-trace`: log each constrained request's mask times.
fn grammar_trace() -> bool {
    static T: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *T.get_or_init(|| knobs::ns::flag(Ns::Debug, "grammar-trace"))
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc::channel;

    use serde_json::json;

    use super::*;
    use crate::grammar::{build_lark, Grammars, Spec, ToolChoice, ToolTokens};
    use crate::sampler::SamplingParams;
    use tenyak_tokenizer::ChatFormat;

    fn drive(
        tok: Arc<Tokenizer>,
        tokens: &[u32],
        chat_stream: bool,
        starts_in_reasoning: bool,
        parse_tools: bool,
        stop_tokens: Vec<u32>,
        grammar: Option<llguidance::Matcher>,
    ) -> (Vec<(String, String)>, GenEvent) {
        drive_with_stops(
            tok,
            tokens,
            chat_stream,
            starts_in_reasoning,
            parse_tools,
            stop_tokens,
            grammar,
            StopSpec::default(),
        )
    }

    fn drive_with_stops(
        tok: Arc<Tokenizer>,
        tokens: &[u32],
        chat_stream: bool,
        starts_in_reasoning: bool,
        parse_tools: bool,
        stop_tokens: Vec<u32>,
        grammar: Option<llguidance::Matcher>,
        stops: StopSpec,
    ) -> (Vec<(String, String)>, GenEvent) {
        let (tx, rx) = channel();
        let mut req = GenerateRequest::basic(vec![1, 2], 128, SamplingParams::greedy(), tx);
        req.chat_stream = chat_stream;
        req.starts_in_reasoning = starts_in_reasoning;
        req.parse_tools = parse_tools;
        req.stop_tokens = stop_tokens;
        req.stops = stops;
        let mut hooks = ServeHooks::new(tok, &req, Arc::new(WorkerStats::new(128)), Arc::default())
            .with_grammar(grammar);
        let mut deltas = Vec::new();
        for &t in tokens {
            let stop = hooks.on_token(t);
            while let Ok(ev) = rx.try_recv() {
                if let GenEvent::Token { content, reasoning, .. } = ev {
                    deltas.push((content, reasoning));
                }
            }
            if stop {
                break;
            }
        }
        hooks.on_finish(tokens, FinishReason::Eos);
        let done = loop {
            match rx.recv().expect("GenEvent::Done") {
                ev @ GenEvent::Done { .. } => break ev,
                GenEvent::Token { content, reasoning, .. } => deltas.push((content, reasoning)),
                GenEvent::Prompt { .. } => {}
                GenEvent::Failed { message } => panic!("unexpected failure: {message}"),
            }
        };
        (deltas, done)
    }

    #[test]
    fn inkling2_streaming_routes_thinking_text_tool_calls_and_keeps_grammar_synced() {
        let tok = crate::test_tok::inkling2();
        let eos = tok.special_token_id(ChatFormat::Inkling2.end_of_turn_token()).unwrap();

        // 1. Multiple thinking blocks + text + end_sampling.
        let seq = tok.encode(
            "<|message_model|><|content_thinking|>step 1<|end_message|>\
             <|message_model|><|content_thinking|>step 2<|end_message|>\
             <|message_model|><|content_text|>Hello world!<|end_message|>\
             <|content_model_end_sampling|>",
        );
        let (deltas, done) = drive(tok.clone(), &seq, true, false, false, vec![eos], None);
        let streamed_content: String = deltas.iter().map(|(c, _)| c.as_str()).collect();
        let streamed_reasoning: String = deltas.iter().map(|(_, r)| r.as_str()).collect();
        assert_eq!(streamed_reasoning, "step 1step 2");
        assert_eq!(streamed_content, "Hello world!");
        assert!(deltas.iter().all(|(c, r)| c.is_empty() || r.is_empty()));
        let GenEvent::Done { finish, content, reasoning, tool_text, .. } = done else {
            panic!("expected Done");
        };
        assert_eq!(finish, Finish::Stop);
        assert_eq!(content, "Hello world!");
        assert_eq!(reasoning, "step 1step 2");
        assert!(tool_text.is_empty());

        // 2. Thinking + tool call: header name ignored, JSON buffered in tool_text.
        let tc_seq = tok.encode(
            "<|message_model|><|content_thinking|>check weather<|end_message|>\
             <|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}<|end_message|>\
             <|content_model_end_sampling|>",
        );
        let (deltas, done) = drive(tok.clone(), &tc_seq, true, false, true, vec![eos], None);
        let streamed_content: String = deltas.iter().map(|(c, _)| c.as_str()).collect();
        let streamed_reasoning: String = deltas.iter().map(|(_, r)| r.as_str()).collect();
        assert_eq!(streamed_reasoning, "check weather");
        assert!(streamed_content.is_empty(), "tool JSON must not leak into streamed content: {streamed_content:?}");
        let GenEvent::Done { finish, reasoning, tool_text, .. } = done else {
            panic!("expected Done");
        };
        assert_eq!(finish, Finish::Stop);
        assert_eq!(reasoning, "check weather");
        assert_eq!(tool_text, "{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\"}}");

        // 3. Grammar mask stays active from token 0 across thinking + JSON + EOS.
        let grammars = Grammars::new(tok.clone(), 201_024, eos);
        let schema = json!({"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": false});
        let lark = build_lark(
            ChatFormat::Inkling2,
            &Spec { json: Some(schema), tools: Vec::new(), choice: ToolChoice::Auto, parallel: true },
            None,
            true,
        )
        .unwrap()
        .unwrap();
        let matcher = grammars.compile(&lark).unwrap();
        let g_seq = tok.encode(
            "<|message_model|><|content_thinking|>hmm<|end_message|>\
             <|message_model|><|content_text|>{\"a\":1}<|end_message|>\
             <|content_model_end_sampling|>",
        );
        let (tx, rx) = channel();
        let mut req = GenerateRequest::basic(vec![1, 2], 128, SamplingParams::greedy(), tx);
        req.chat_stream = true;
        req.stop_tokens = vec![eos];
        let mut hooks = ServeHooks::new(tok.clone(), &req, Arc::new(WorkerStats::new(128)), Arc::default())
            .with_grammar(Some(matcher));
        let mut row = vec![0.0f32; 201_024];
        for &t in &g_seq {
            row.fill(0.0);
            let _ = hooks.sample(&mut row);
            assert!(row[t as usize].is_finite(), "token {t} ({:?}) was masked out", tok.decode(&[t]));
            let stop = hooks.on_token(t);
            if t == eos {
                assert!(stop);
            } else {
                assert!(!stop);
            }
        }
        hooks.on_finish(&g_seq, FinishReason::Eos);
        let mut got_done = false;
        while let Ok(ev) = rx.try_recv() {
            if let GenEvent::Done { content, reasoning, finish, .. } = ev {
                assert_eq!(finish, Finish::Stop);
                assert_eq!(reasoning, "hmm");
                assert_eq!(content, "{\"a\":1}");
                got_done = true;
            }
        }
        assert!(got_done);
    }

    #[test]
    fn inkling2_toolless_request_and_phase_transition_flushing() {
        let tok = crate::test_tok::inkling2();
        let eos = tok.special_token_id(ChatFormat::Inkling2.end_of_turn_token()).unwrap();

        // 1. With parse_tools=false, <|content_invoke_tool_json|> streams as ordinary text, not tool_text.
        let tc_seq = tok.encode(
            "<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{}}<|end_message|>\
             <|content_model_end_sampling|>",
        );
        let (deltas, done) = drive(tok.clone(), &tc_seq, true, false, false, vec![eos], None);
        let streamed_content: String = deltas.iter().map(|(c, _)| c.as_str()).collect();
        assert_eq!(streamed_content, "{\"name\":\"get_weather\",\"args\":{}}");
        let GenEvent::Done { finish, content, tool_text, .. } = done else {
            panic!("expected Done");
        };
        assert_eq!(finish, Finish::Stop);
        assert_eq!(content, "{\"name\":\"get_weather\",\"args\":{}}");
        assert!(tool_text.is_empty());

        // 2. With parse_tools=true, tool-call tokens do not emit empty GenEvent::Token events.
        let (tc_deltas, _) = drive(tok.clone(), &tc_seq, true, false, true, vec![eos], None);
        assert!(tc_deltas.is_empty(), "expected no Token events for tool call, got {tc_deltas:?}");

        // 3. Content-open transition without <|end_message|> flushes held stop-prefix under previous phase.
        let split_seq = tok.encode(
            "<|message_model|><|content_thinking|>ST\
             <|content_text|>OP<|end_message|><|content_model_end_sampling|>",
        );
        let (tx, rx) = channel();
        let mut req = GenerateRequest::basic(vec![1, 2], 128, SamplingParams::greedy(), tx);
        req.chat_stream = true;
        req.stop_tokens = vec![eos];
        req.stops = StopSpec {
            texts: vec!["STOP".into()],
            ..StopSpec::default()
        };
        let mut hooks = ServeHooks::new(tok.clone(), &req, Arc::new(WorkerStats::new(128)), Arc::default());
        let mut deltas = Vec::new();
        for &t in &split_seq {
            let stop = hooks.on_token(t);
            while let Ok(GenEvent::Token { content, reasoning, .. }) = rx.try_recv() {
                deltas.push((content, reasoning));
            }
            if stop {
                break;
            }
        }
        hooks.on_finish(&split_seq, FinishReason::Eos);
        let done = loop {
            match rx.recv().expect("Done") {
                ev @ GenEvent::Done { .. } => break ev,
                GenEvent::Token { content, reasoning, .. } => deltas.push((content, reasoning)),
                GenEvent::Prompt { .. } => {}
                GenEvent::Failed { message } => panic!("unexpected failure: {message}"),
            }
        };
        let streamed_reasoning: String = deltas.iter().map(|(_, r)| r.as_str()).collect();
        let streamed_content: String = deltas.iter().map(|(c, _)| c.as_str()).collect();
        assert_eq!(streamed_reasoning, "ST");
        assert_eq!(streamed_content, "OP");
        let GenEvent::Done { finish, content, reasoning, stop, .. } = done else {
            panic!("expected Done");
        };
        assert_eq!(finish, Finish::Stop);
        assert!(stop.is_none(), "stop string must not match across segment boundaries");
        assert_eq!(reasoning, "ST");
        assert_eq!(content, "OP");
    }

    #[test]
    fn mistral_streaming_routes_thinking_text_tool_calls_and_keeps_grammar_synced() {
        let tok = crate::test_tok::mistral();
        let eos = tok.special_token_id("</s>").unwrap();
        let seq = tok.encode(
            "[THINK]plan[/THINK]Hi! [TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}</s>",
        );
        let (deltas, done) = drive(tok.clone(), &seq, true, false, true, vec![eos], None);
        let streamed_content: String = deltas.iter().map(|(c, _)| c.as_str()).collect();
        let streamed_reasoning: String = deltas.iter().map(|(_, r)| r.as_str()).collect();
        assert_eq!(streamed_reasoning, "plan");
        assert_eq!(streamed_content, "Hi! ");
        let GenEvent::Done { finish, reasoning, tool_text, .. } = done else {
            panic!("expected Done");
        };
        assert_eq!(finish, Finish::Stop);
        assert_eq!(reasoning, "plan");
        assert!(tool_text.starts_with("[TOOL_CALLS]get_weather[ARGS]"), "{tool_text:?}");
        assert!(tool_text.ends_with("{\"city\":\"Paris\"}"), "{tool_text:?}");

        // Grammar stays active across the thinking block and the tool call.
        let grammars = Grammars::new(tok.clone(), 262_144, eos);
        let toks = ToolTokens {
            open: tok.special_token_id("[TOOL_CALLS]").unwrap(),
            close: tok.special_token_id("[ARGS]").unwrap(),
        };
        let schema = json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
            "additionalProperties": false
        });
        let lark = build_lark(
            ChatFormat::Mistral,
            &Spec {
                json: None,
                tools: vec![crate::grammar::ToolDef {
                    name: "get_weather".into(),
                    parameters: Some(schema),
                    strict: true,
                }],
                choice: ToolChoice::Required,
                parallel: true,
            },
            Some(toks),
            true,
        )
        .unwrap()
        .unwrap();
        let matcher = grammars.compile(&lark).unwrap();
        let g_seq = tok.encode(
            "[THINK]hmm[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}</s>",
        );
        let (tx, rx) = channel();
        let mut req = GenerateRequest::basic(vec![1, 2], 128, SamplingParams::greedy(), tx);
        req.chat_stream = true;
        req.parse_tools = true;
        req.stop_tokens = vec![eos];
        let mut hooks = ServeHooks::new(tok.clone(), &req, Arc::new(WorkerStats::new(128)), Arc::default())
            .with_grammar(Some(matcher));
        let mut row = vec![0.0f32; 262_144];
        for &t in &g_seq {
            row.fill(0.0);
            let _ = hooks.sample(&mut row);
            assert!(row[t as usize].is_finite(), "token {t} ({:?}) was masked out", tok.decode(&[t]));
            let stop = hooks.on_token(t);
            if t == eos {
                assert!(stop);
            } else {
                assert!(!stop);
            }
        }
        hooks.on_finish(&g_seq, FinishReason::Eos);
        let mut got_done = false;
        while let Ok(ev) = rx.try_recv() {
            if let GenEvent::Done { content, reasoning, finish, .. } = ev {
                assert_eq!(finish, Finish::Stop);
                assert_eq!(reasoning, "hmm");
                assert!(content.starts_with("[TOOL_CALLS]get_weather[ARGS]"), "{content:?}");
                got_done = true;
            }
        }
        assert!(got_done);
    }

    #[test]
    fn mistral_streaming_matches_reference_for_every_byte_split() {
        use std::collections::{HashMap, HashSet};

        let tok = crate::test_tok::mistral();
        let eos = tok.special_token_id("</s>").unwrap();
        let fixture_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../tenyak-tokenizer/tests/fixtures/mistral_chat_reference.json");
        let fixture: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&fixture_path)
                .unwrap_or_else(|e| panic!("{}: {e}", fixture_path.display())),
        )
        .expect("mistral chat fixture is valid JSON");
        let specials: HashSet<u32> =
            tok.special_tokens().into_iter().map(|(_, id)| id).collect();
        let single: HashMap<u8, u32> = (0..tok.vocab_size() as u32)
            .filter(|id| !specials.contains(id))
            .filter_map(|id| {
                let b = tok.core().token_bytes(id)?;
                (b.len() == 1).then_some((b[0], id))
            })
            .collect();
        assert_eq!(single.len(), 256, "every byte has a one-byte token");
        // Split every ordinary token into one token per byte; control tokens stay
        // atomic, as the model emits them.
        let byte_split = |ids: &[u32]| -> Vec<u32> {
            let mut out = Vec::new();
            for &t in ids {
                if specials.contains(&t) {
                    out.push(t);
                    continue;
                }
                for &b in tok.core().token_bytes(t).expect("token bytes") {
                    out.push(*single.get(&b).expect("one-byte token"));
                }
            }
            out
        };
        let fields = |ev: &GenEvent| match ev {
            GenEvent::Done { finish, content, reasoning, tool_text, .. } => {
                (*finish, content.clone(), reasoning.clone(), tool_text.clone())
            }
            _ => panic!("expected Done"),
        };

        let responses = fixture["responses"].as_array().expect("fixture responses");
        assert!(!responses.is_empty());
        for case in responses {
            let name = case["name"].as_str().unwrap();
            let ids: Vec<u32> = case["ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_u64().unwrap() as u32)
                .collect();
            let byte_ids = byte_split(&ids);
            assert_eq!(
                tok.decode(&byte_ids),
                tok.decode(&ids),
                "{name}: byte split changes no text"
            );

            let (deltas, done) = drive(tok.clone(), &ids, true, false, true, vec![eos], None);
            let (byte_deltas, byte_done) =
                drive(tok.clone(), &byte_ids, true, false, true, vec![eos], None);
            let joined = |deltas: &[(String, String)]| -> (String, String) {
                (
                    deltas.iter().map(|(c, _)| c.as_str()).collect(),
                    deltas.iter().map(|(_, r)| r.as_str()).collect(),
                )
            };
            let (streamed_content, streamed_reasoning) = joined(&deltas);
            let (byte_content, byte_reasoning) = joined(&byte_deltas);
            assert_eq!(streamed_content, byte_content, "{name}: streamed content at every byte");
            assert_eq!(streamed_reasoning, byte_reasoning, "{name}: streamed reasoning at every byte");
            assert_eq!(
                fields(&done),
                fields(&byte_done),
                "{name}: Done fields at every byte"
            );

            let want_reasoning = case["reasoning_content"].as_str().unwrap_or("");
            let want_content = case["content"].as_str().unwrap_or("");
            assert_eq!(streamed_reasoning, want_reasoning, "{name}: reasoning");
            assert_eq!(streamed_content, want_content, "{name}: content");

            for (done, tag) in [(&done, "whole"), (&byte_done, "byte-split")] {
                let ids = match done {
                    GenEvent::Done { token_ids, .. } => token_ids,
                    _ => unreachable!(),
                };
                let parsed = tok.parse_assistant_response_ids(ids);
                if case["parse_error"] == true {
                    assert!(parsed.is_err(), "{name} ({tag}) must not parse");
                    continue;
                }
                let parsed = parsed.unwrap_or_else(|e| panic!("{name} ({tag}): parse: {e}"));
                assert_eq!(
                    parsed.reasoning_content.as_deref(),
                    case["reasoning_content"].as_str(),
                    "{name} ({tag}): parsed reasoning"
                );
                assert_eq!(
                    parsed.content.as_deref(),
                    case["content"].as_str(),
                    "{name} ({tag}): parsed content"
                );
                let want_calls = case["tool_calls"].as_array().unwrap();
                assert_eq!(
                    parsed.tool_calls.len(),
                    want_calls.len(),
                    "{name} ({tag}): tool call count"
                );
                for (got, want) in parsed.tool_calls.iter().zip(want_calls) {
                    assert_eq!(
                        got.id.as_deref(),
                        want["id"].as_str(),
                        "{name} ({tag}): tool id"
                    );
                    assert_eq!(
                        got.name,
                        want["name"].as_str().unwrap(),
                        "{name} ({tag}): tool name"
                    );
                    assert_eq!(
                        serde_json::Value::Object(got.arguments.clone()),
                        want["arguments"],
                        "{name} ({tag}): tool arguments"
                    );
                }
            }
        }
    }

    fn stop_texts(texts: &[&str]) -> StopSpec {
        StopSpec {
            texts: texts.iter().map(|s| s.to_string()).collect(),
            ..StopSpec::default()
        }
    }

    fn stopped_done(done: GenEvent) -> (Finish, String, String, Option<String>, Vec<u32>) {
        let GenEvent::Done { finish, content, reasoning, stop, token_ids, .. } = done else {
            panic!("expected Done");
        };
        (finish, content, reasoning, stop, token_ids)
    }

    #[test]
    fn qwen4_stop_strings_ignore_reasoning_and_trim_content() {
        let tok = crate::test_tok::qwen4();
        let eos = tok.special_token_id(ChatFormat::Qwen4.end_of_turn_token()).unwrap();

        // Stop only in reasoning: the whole reasoning and answer survive.
        let seq = tok.encode("thinking STOP hello</think>Hi!<|im_end|>");
        let (deltas, done) = drive_with_stops(
            tok.clone(),
            &seq,
            true,
            true,
            false,
            vec![eos],
            None,
            stop_texts(&["STOP"]),
        );
        assert_eq!(deltas.iter().map(|(_, r)| r.as_str()).collect::<String>(), "thinking STOP hello");
        assert_eq!(deltas.iter().map(|(c, _)| c.as_str()).collect::<String>(), "Hi!");
        let (finish, content, reasoning, stop, _) = stopped_done(done);
        assert_eq!(finish, Finish::Stop);
        assert_eq!(reasoning, "thinking STOP hello");
        assert_eq!(content, "Hi!");
        assert!(stop.is_none(), "a reasoning text stop must not fire");

        // Present in both phases: reasoning is untouched and content cuts at
        // the stop, streamed and non-streamed agreement.
        let seq = tok.encode("thinking STOP hello</think>Hi! STOP world<|im_end|>");
        for include_stop in [false, true] {
            let mut spec = stop_texts(&["STOP"]);
            spec.include_stop = include_stop;
            let (deltas, done) = drive_with_stops(
                tok.clone(),
                &seq,
                true,
                true,
                false,
                vec![eos],
                None,
                spec,
            );
            let streamed_content: String = deltas.iter().map(|(c, _)| c.as_str()).collect();
            let streamed_reasoning: String = deltas.iter().map(|(_, r)| r.as_str()).collect();
            let (finish, content, reasoning, stop, _) = stopped_done(done);
            let want_content = if include_stop { "Hi! STOP" } else { "Hi! " };
            assert_eq!(streamed_content, want_content);
            assert_eq!(content, want_content);
            assert_eq!(streamed_reasoning, "thinking STOP hello");
            assert_eq!(reasoning, "thinking STOP hello");
            assert_eq!(finish, Finish::Stop);
            assert_eq!(stop.as_deref(), Some("STOP"));
        }

        // A stop string cannot span the reasoning/content boundary.
        let seq = tok.encode("ST</think>OP<|im_end|>");
        let (deltas, done) = drive_with_stops(
            tok.clone(),
            &seq,
            true,
            true,
            false,
            vec![eos],
            None,
            stop_texts(&["STOP"]),
        );
        let streamed_content: String = deltas.iter().map(|(c, _)| c.as_str()).collect();
        let streamed_reasoning: String = deltas.iter().map(|(_, r)| r.as_str()).collect();
        let (finish, content, reasoning, stop, _) = stopped_done(done);
        assert_eq!(finish, Finish::Stop);
        assert_eq!(streamed_reasoning, "ST");
        assert_eq!(reasoning, "ST");
        assert_eq!(streamed_content, "OP");
        assert_eq!(content, "OP");
        assert!(stop.is_none());

        // Token-sequence stops (stop_token_ids) still end reasoning globally.
        let seq = tok.encode("thought STOP hi</think>Hi!<|im_end|>");
        let first = seq[0];
        let spec = StopSpec { token_seqs: vec![vec![first]], ..StopSpec::default() };
        let (_, done) = drive_with_stops(
            tok.clone(),
            &seq,
            true,
            true,
            false,
            vec![eos],
            None,
            spec,
        );
        let (finish, _, _, stop, ids) = stopped_done(done);
        assert_eq!(finish, Finish::Stop);
        assert_eq!(ids.len(), 1, "token stop must fire on the first reasoning token");
        assert!(stop.is_none());
    }

    #[test]
    fn inkling2_and_mistral_stop_strings_ignore_reasoning() {
        // Inkling2: reasoning-only stop does not fire; content stop does.
        let tok = crate::test_tok::inkling2();
        let eos = tok.special_token_id(ChatFormat::Inkling2.end_of_turn_token()).unwrap();
        let seq = tok.encode(
            "<|message_model|><|content_thinking|>think STOP hello<|end_message|>\
             <|message_model|><|content_text|>Hi!<|end_message|><|content_model_end_sampling|>",
        );
        let (deltas, done) = drive_with_stops(
            tok.clone(),
            &seq,
            true,
            false,
            false,
            vec![eos],
            None,
            stop_texts(&["STOP"]),
        );
        assert_eq!(deltas.iter().map(|(c, _)| c.as_str()).collect::<String>(), "Hi!");
        assert_eq!(deltas.iter().map(|(_, r)| r.as_str()).collect::<String>(), "think STOP hello");
        let (finish, content, reasoning, stop, _) = stopped_done(done);
        assert_eq!(finish, Finish::Stop);
        assert_eq!(content, "Hi!");
        assert_eq!(reasoning, "think STOP hello");
        assert!(stop.is_none());

        let seq = tok.encode(
            "<|message_model|><|content_thinking|>think STOP hello<|end_message|>\
             <|message_model|><|content_text|>Hi! STOP world<|end_message|><|content_model_end_sampling|>",
        );
        let (deltas, done) = drive_with_stops(
            tok.clone(),
            &seq,
            true,
            false,
            false,
            vec![eos],
            None,
            stop_texts(&["STOP"]),
        );
        assert_eq!(deltas.iter().map(|(c, _)| c.as_str()).collect::<String>(), "Hi! ");
        assert_eq!(deltas.iter().map(|(_, r)| r.as_str()).collect::<String>(), "think STOP hello");
        let (finish, content, reasoning, stop, _) = stopped_done(done);
        assert_eq!(finish, Finish::Stop);
        assert_eq!(content, "Hi! ");
        assert_eq!(reasoning, "think STOP hello");
        assert_eq!(stop.as_deref(), Some("STOP"));

        // Mistral: reasoning-only stop does not fire; content stop does.
        let tok = crate::test_tok::mistral();
        let eos = tok.special_token_id("</s>").unwrap();
        let seq = tok.encode("[THINK]think STOP hello[/THINK]Hi!</s>");
        let (deltas, done) = drive_with_stops(
            tok.clone(),
            &seq,
            true,
            false,
            false,
            vec![eos],
            None,
            stop_texts(&["STOP"]),
        );
        assert_eq!(deltas.iter().map(|(c, _)| c.as_str()).collect::<String>(), "Hi!");
        assert_eq!(deltas.iter().map(|(_, r)| r.as_str()).collect::<String>(), "think STOP hello");
        let (finish, content, reasoning, stop, _) = stopped_done(done);
        assert_eq!(finish, Finish::Stop);
        assert_eq!(content, "Hi!");
        assert_eq!(reasoning, "think STOP hello");
        assert!(stop.is_none());

        let seq = tok.encode("[THINK]think STOP hello[/THINK]Hi! STOP world</s>");
        let (deltas, done) = drive_with_stops(
            tok.clone(),
            &seq,
            true,
            false,
            false,
            vec![eos],
            None,
            stop_texts(&["STOP"]),
        );
        assert_eq!(deltas.iter().map(|(c, _)| c.as_str()).collect::<String>(), "Hi! ");
        assert_eq!(deltas.iter().map(|(_, r)| r.as_str()).collect::<String>(), "think STOP hello");
        let (finish, content, reasoning, stop, _) = stopped_done(done);
        assert_eq!(finish, Finish::Stop);
        assert_eq!(content, "Hi! ");
        assert_eq!(reasoning, "think STOP hello");
        assert_eq!(stop.as_deref(), Some("STOP"));

        // Held content prefix before entering reasoning is flushed as content,
        // and the stop cannot join across the reasoning block.
        let seq = tok.encode("ST[THINK]x[/THINK]OP</s>");
        let (deltas, done) = drive_with_stops(
            tok.clone(),
            &seq,
            true,
            false,
            false,
            vec![eos],
            None,
            stop_texts(&["STOP"]),
        );
        let streamed_content: String = deltas.iter().map(|(c, _)| c.as_str()).collect();
        let streamed_reasoning: String = deltas.iter().map(|(_, r)| r.as_str()).collect();
        let (finish, content, reasoning, stop, _) = stopped_done(done);
        assert_eq!(finish, Finish::Stop);
        assert_eq!(streamed_content, "STOP");
        assert_eq!(content, "STOP");
        assert_eq!(streamed_reasoning, "x");
        assert_eq!(reasoning, "x");
        assert!(stop.is_none());

        // An incomplete UTF-8 tail is flushed as lossy text at a phase boundary.
        use std::collections::{HashMap, HashSet};
        let specials: HashSet<u32> = tok.special_tokens().into_iter().map(|(_, id)| id).collect();
        let single: HashMap<u8, u32> = (0..tok.vocab_size() as u32)
            .filter(|id| !specials.contains(id))
            .filter_map(|id| {
                let b = tok.core().token_bytes(id)?;
                (b.len() == 1).then_some((b[0], id))
            })
            .collect();
        let bytes = |bs: &[u8]| -> Vec<u32> { bs.iter().map(|b| single[b]).collect() };
        let think_o = tok.special_token_id("[THINK]").unwrap();
        let think_c = tok.special_token_id("[/THINK]").unwrap();
        let mut seq = bytes(b"A\xC3");
        seq.push(think_o);
        seq.extend(bytes(b"x"));
        seq.push(think_c);
        seq.extend(bytes(b"B"));
        seq.push(eos);
        let (deltas, done) = drive_with_stops(
            tok.clone(),
            &seq,
            true,
            false,
            false,
            vec![eos],
            None,
            stop_texts(&["STOP"]),
        );
        let streamed_content: String = deltas.iter().map(|(c, _)| c.as_str()).collect();
        let (finish, content, reasoning, stop, _) = stopped_done(done);
        assert_eq!(finish, Finish::Stop);
        assert_eq!(streamed_content, "A\u{FFFD}B");
        assert_eq!(content, "A\u{FFFD}B");
        assert_eq!(reasoning, "x");
        assert!(stop.is_none());
    }

    #[test]
    fn qwen4_streaming_preserves_think_and_tool_call_behavior() {
        let tok = crate::test_tok::qwen4();
        let eos = tok.special_token_id(ChatFormat::Qwen4.end_of_turn_token()).unwrap();
        let seq = tok.encode(
            "thought</think>Hi! \
             <tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call><|im_end|>",
        );
        let (deltas, done) = drive(tok.clone(), &seq, true, true, true, vec![eos], None);
        let streamed_content: String = deltas.iter().map(|(c, _)| c.as_str()).collect();
        let streamed_reasoning: String = deltas.iter().map(|(_, r)| r.as_str()).collect();
        assert_eq!(streamed_reasoning, "thought");
        assert_eq!(streamed_content, "Hi! ");
        let GenEvent::Done { finish, content, reasoning, tool_text, .. } = done else {
            panic!("expected Done");
        };
        assert_eq!(finish, Finish::Stop);
        assert_eq!(reasoning, "thought");
        assert_eq!(content, "Hi! <tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>");
        assert_eq!(tool_text, "<tool_call>\n<function=f>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>");

        // Verify Qwen4 grammar activates only after </think> when starts_in_reasoning=true.
        let grammars = Grammars::new(tok.clone(), 248_320, eos);
        let toks = ToolTokens {
            open: tok.special_token_id("<tool_call>").unwrap(),
            close: tok.special_token_id("</tool_call>").unwrap(),
        };
        let schema = json!({"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"], "additionalProperties": false});
        let lark = build_lark(
            ChatFormat::Qwen4,
            &Spec { json: Some(schema), tools: Vec::new(), choice: ToolChoice::Auto, parallel: true },
            Some(toks),
            true,
        )
        .unwrap()
        .unwrap();
        let matcher = grammars.compile(&lark).unwrap();
        let g_seq = tok.encode("free text reasoning</think>{\"x\":42}<|im_end|>");
        let (tx, _rx) = channel();
        let mut req = GenerateRequest::basic(vec![1, 2], 128, SamplingParams::greedy(), tx);
        req.chat_stream = true;
        req.starts_in_reasoning = true;
        req.stop_tokens = vec![eos];
        let mut hooks = ServeHooks::new(tok.clone(), &req, Arc::new(WorkerStats::new(128)), Arc::default())
            .with_grammar(Some(matcher));
        let mut row = vec![0.0f32; 248_320];
        for &t in &g_seq {
            row.fill(0.0);
            let _ = hooks.sample(&mut row);
            assert!(row[t as usize].is_finite(), "token {t} ({:?}) was masked out", tok.decode(&[t]));
            if hooks.on_token(t) {
                break;
            }
        }
    }
}
