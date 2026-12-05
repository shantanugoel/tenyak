//! One request's worth of state on top of the scheduler.
//!
//! The scheduler knows how to batch; it does not know what a request wants.
//! [`ServeHooks`] is the `tenyak_engine::RequestHooks` implementation that
//! carries the sampler, the penalty history, the stop matcher and the event
//! stream, so all of that lives outside the engine crate and the scheduler stays
//! a planner.

use std::sync::mpsc::Sender;
use std::sync::Arc;

use tenyak_engine::forward::ImageInput;
use tenyak_engine::scheduler::{FinishReason, RequestHooks};
use tenyak_tokenizer::Tokenizer;

use crate::sampler::{Sampler, SamplingParams, TokenHistory};
use crate::stop::{StopSpec, StreamDecoder};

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
    /// Where the events go.
    pub events: Sender<GenEvent>,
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
    min_tokens: usize,
    content: String,
    reasoning: String,
    finish: Option<Finish>,
    events: Sender<GenEvent>,
    completion_tokens: usize,
    token_ids: Vec<u32>,
    done_sent: bool,
    cached_tokens: usize,
}

impl ServeHooks {
    pub fn new(tok: Arc<Tokenizer>, req: &GenerateRequest) -> Self {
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
            min_tokens: req.min_tokens,
            content: String::new(),
            reasoning: String::new(),
            finish: None,
            events: req.events.clone(),
            completion_tokens: 0,
            token_ids: Vec::new(),
            done_sent: false,
            cached_tokens: 0,
        }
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
        let _ = self.events.send(GenEvent::Done {
            finish,
            content: std::mem::take(&mut self.content),
            reasoning: std::mem::take(&mut self.reasoning),
            completion_tokens: self.completion_tokens,
            token_ids: std::mem::take(&mut self.token_ids),
            tool_text: std::mem::take(&mut self.tool_text),
            cached_tokens: self.cached_tokens,
        });
    }
}

impl RequestHooks for ServeHooks {
    fn sample(&mut self, row: &mut [f32]) -> u32 {
        if self.completion_tokens < self.min_tokens {
            for &t in &self.stop_tokens {
                if let Some(x) = row.get_mut(t as usize) {
                    *x = f32::NEG_INFINITY;
                }
            }
        }
        self.sampler.sample(row, &self.history)
    }

    fn on_token(&mut self, token: u32) -> bool {
        self.completion_tokens += 1;
        self.token_ids.push(token);
        self.history.push(token);

        if self.stop_tokens.contains(&token) {
            self.finish = Some(Finish::Stop);
            self.send_done();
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
                return true;
            }
        }
        if hit.is_some() {
            self.finish = Some(Finish::Stop);
            self.send_done();
            return true;
        }
        false
    }

    fn on_admit(&mut self, cached_tokens: usize) {
        self.cached_tokens = cached_tokens;
    }

    fn on_finish(&mut self, _tokens: &[u32], reason: FinishReason) {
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
