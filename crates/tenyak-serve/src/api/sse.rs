//! Server-Sent Events (SSE) framing and stream lifecycle helpers shared across
//! the streaming endpoints.

use std::io;
use std::sync::mpsc::{Receiver, RecvTimeoutError};
use std::time::Duration;

use serde_json::{json, Value};

use crate::generate::GenEvent;
use crate::http::Conn;

use super::Api;

/// How often a streaming response checks whether the client is still there.
pub(super) const POLL: Duration = Duration::from_millis(50);

pub(super) enum Next {
    Event(Box<GenEvent>),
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

    /// Wait for the next event in an SSE loop, finishing the chunked stream and
    /// returning `None` if the client disconnected or the channel closed.
    pub(super) fn stream_next_event(&self, conn: &mut Conn, id: u64, rx: &Receiver<GenEvent>) -> Option<GenEvent> {
        match self.next_event(conn, id, rx) {
            Next::Event(ev) => Some(*ev),
            Next::Gone => {
                self.worker.cancel(id);
                let _ = conn.finish_chunked();
                None
            }
            Next::Closed => {
                let _ = conn.finish_chunked();
                None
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
