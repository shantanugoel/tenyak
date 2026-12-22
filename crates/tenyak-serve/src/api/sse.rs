//! Server-Sent Events (SSE) framing and stream lifecycle helpers shared across
//! the streaming endpoints.

use std::io;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use crate::generate::GenEvent;
use crate::http::Conn;

use super::Api;

/// How often a streaming response checks whether the client is still there.
pub(super) const POLL: Duration = Duration::from_millis(50);

/// How long a stream may stay silent before an SSE keep-alive comment.
pub(super) const KEEPALIVE: Duration = Duration::from_secs(10);

pub(super) enum Next {
    Event(Box<GenEvent>),
    /// Nothing for a while: a keep-alive is due.
    Idle,
    /// The client went away; the request has been cancelled.
    Gone,
    /// The event channel closed without a terminal event.
    Closed,
}

impl Api {
    /// Start an SSE response.
    pub(crate) fn start_sse(&self, conn: &mut Conn) -> io::Result<()> {
        conn.start_chunked(
            200,
            vec![
                ("Content-Type".into(), "text/event-stream".into()),
                ("Cache-Control".into(), "no-cache".into()),
                ("X-Accel-Buffering".into(), "no".into()),
            ],
        )
    }

    /// Wait for the next event, noticing a client that went away meanwhile.
    pub(super) fn next_event(&self, conn: &mut Conn, id: u64, rx: &Receiver<GenEvent>) -> Next {
        loop {
            match rx.recv_timeout(POLL) {
                Ok(ev) => return Next::Event(Box::new(ev)),
                Err(RecvTimeoutError::Timeout) => {
                    if conn.peer_gone() {
                        self.worker.cancel(id);
                        return Next::Gone;
                    }
                }
                Err(RecvTimeoutError::Disconnected) => return Next::Closed,
            }
        }
    }

    /// Wait for the next event, noticing a client that went away and a stream
    /// that has been silent for `idle` since `last`.
    pub(super) fn next_event_idle(
        &self,
        conn: &mut Conn,
        id: u64,
        rx: &Receiver<GenEvent>,
        idle: Duration,
        last: Instant,
    ) -> Next {
        loop {
            let remaining = idle.saturating_sub(last.elapsed());
            if remaining.is_zero() {
                if conn.peer_gone() {
                    self.worker.cancel(id);
                    return Next::Gone;
                }
                return Next::Idle;
            }
            match rx.recv_timeout(remaining.min(POLL)) {
                Ok(ev) => return Next::Event(Box::new(ev)),
                Err(RecvTimeoutError::Timeout) => {
                    if conn.peer_gone() {
                        self.worker.cancel(id);
                        return Next::Gone;
                    }
                }
                Err(RecvTimeoutError::Disconnected) => return Next::Closed,
            }
        }
    }

    /// Wait for the next event in an SSE loop, sending keep-alive comments
    /// when the stream is silent for `idle`, and finishing the chunked stream
    /// and returning `None` if the client disconnected or the channel closed.
    pub(super) fn stream_next_event(
        &self,
        conn: &mut Conn,
        id: u64,
        rx: &Receiver<GenEvent>,
        idle: Duration,
        last: &mut Instant,
    ) -> io::Result<Option<GenEvent>> {
        loop {
            match self.next_event_idle(conn, id, rx, idle, *last) {
                Next::Event(ev) => {
                    *last = Instant::now();
                    return Ok(Some(*ev));
                }
                Next::Idle => {
                    send_keepalive(conn)?;
                    *last = Instant::now();
                }
                Next::Gone => {
                    let _ = conn.finish_chunked();
                    return Ok(None);
                }
                Next::Closed => {
                    let _ = conn.finish_chunked();
                    return Ok(None);
                }
            }
        }
    }
}

/// Write a single unnamed SSE `data:` frame.
pub(super) fn send_data(conn: &mut Conn, data: &Value) -> io::Result<()> {
    conn.write_chunk(format!("data: {data}\n\n").as_bytes())
}

/// Write a named SSE `event:` + `data:` frame.
pub(super) fn send_event(conn: &mut Conn, kind: &str, data: &Value) -> io::Result<()> {
    conn.write_chunk(format!("event: {kind}\ndata: {data}\n\n").as_bytes())
}

/// Write an SSE keep-alive comment frame.
pub(super) fn send_keepalive(conn: &mut Conn) -> io::Result<()> {
    conn.write_chunk(b": keep-alive\n\n")
}

/// Write the OpenAI SSE `[DONE]` sentinel frame.
pub(super) fn send_done(conn: &mut Conn) -> io::Result<()> {
    conn.write_chunk(b"data: [DONE]\n\n")
}

/// JSON body for a mid-stream `server_error` event on OpenAI SSE streams.
pub(super) fn stream_error_body(message: &str) -> Value {
    json!({
        "error": {
            "message": message,
            "type": "server_error",
            "param": Value::Null,
            "code": Value::Null,
        }
    })
}
