//! A hand-rolled HTTP/1.1 server.
//!
//! This is a local, single-purpose server for one model, so it implements
//! exactly what that needs and nothing else: request line + headers +
//! `Content-Length` bodies, keep-alive, `Content-Length` responses, chunked
//! responses (which is how SSE is framed), and a cheap "has the client gone
//! away" probe so a disconnected stream stops burning GPU.
//!
//! What it deliberately does not do: chunked *request* bodies (411), TLS,
//! HTTP/2, compression, virtual hosts, ranges, or pipelining beyond what
//! keep-alive already gives.
//!
//! Threading: one thread per connection, capped.  The cap exists so a stuck
//! client cannot fork-bomb the process; the engine thread is the bottleneck, not
//! these.

use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

/// Largest header block accepted.
const MAX_HEADER: usize = 64 * 1024;
/// Largest request body accepted: a base64 video is the big one (a URL or a
/// local path avoids the 4/3 inflation and this limit altogether).
const MAX_BODY: usize = 256 * 1024 * 1024;
/// How long a connection may sit idle between requests.
const IDLE_TIMEOUT: Duration = Duration::from_secs(300);

/// One parsed request.
#[derive(Debug)]
pub struct Request {
    pub method: String,
    /// The path, without the query string.
    pub path: String,
    pub query: String,
    pub version: String,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    pub fn content_length(&self) -> usize {
        self.header("content-length")
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(0)
    }

    pub fn wants_keep_alive(&self) -> bool {
        match self.header("connection") {
            Some(v) if v.eq_ignore_ascii_case("close") => false,
            Some(v) if v.eq_ignore_ascii_case("keep-alive") => true,
            _ => self.version == "HTTP/1.1",
        }
    }

    pub fn json(&self) -> Result<serde_json::Value, String> {
        serde_json::from_slice(&self.body).map_err(|e| format!("invalid JSON body: {e}"))
    }
}

/// A complete response with a known length.
#[derive(Debug)]
pub struct Response {
    pub status: u16,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Response {
    pub fn json(status: u16, value: &serde_json::Value) -> Self {
        Response {
            status,
            headers: vec![(
                "Content-Type".into(),
                "application/json; charset=utf-8".into(),
            )],
            body: serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec()),
        }
    }

    pub fn text(status: u16, body: impl Into<String>) -> Self {
        Response {
            status,
            headers: vec![("Content-Type".into(), "text/plain; charset=utf-8".into())],
            body: body.into().into_bytes(),
        }
    }
}

pub fn status_text(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        411 => "Length Required",
        413 => "Payload Too Large",
        414 => "URI Too Long",
        415 => "Unsupported Media Type",
        422 => "Unprocessable Entity",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        499 => "Client Closed Request",
        503 => "Service Unavailable",
        _ => "Unknown",
    }
}

/// One connection: reads requests, writes responses.
pub struct Conn {
    stream: TcpStream,
    buf: Vec<u8>,
    keep_alive: bool,
    closed: bool,
}

impl Conn {
    pub fn new(stream: TcpStream) -> Self {
        Conn {
            stream,
            buf: Vec::with_capacity(8192),
            keep_alive: true,
            closed: false,
        }
    }

    /// Read the next request.  `Ok(None)` is a clean end of stream.
    pub fn read_request(&mut self) -> io::Result<Option<Request>> {
        let header_end = loop {
            if let Some(p) = find_header_end(&self.buf) {
                break p;
            }
            if self.buf.len() > MAX_HEADER {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "header block too large",
                ));
            }
            let mut tmp = [0u8; 4096];
            let n = self.stream.read(&mut tmp)?;
            if n == 0 {
                if self.buf.is_empty() {
                    return Ok(None);
                }
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "connection closed mid-request",
                ));
            }
            self.buf.extend_from_slice(&tmp[..n]);
        };

        let head = String::from_utf8_lossy(&self.buf[..header_end]).into_owned();
        let mut lines = head.split("\r\n");
        let request_line = lines
            .next()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "empty request"))?;
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or_default().to_string();
        let target = parts.next().unwrap_or_default().to_string();
        let version = parts.next().unwrap_or("HTTP/1.1").to_string();
        if method.is_empty() || target.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "malformed request line",
            ));
        }
        let (path, query) = match target.split_once('?') {
            Some((p, q)) => (p.to_string(), q.to_string()),
            None => (target.clone(), String::new()),
        };
        let mut headers: Vec<(String, String)> = Vec::new();
        for line in lines {
            if line.is_empty() {
                continue;
            }
            if let Some((k, v)) = line.split_once(':') {
                headers.push((k.trim().to_string(), v.trim().to_string()));
            }
        }
        if headers
            .iter()
            .any(|(k, v)| k.eq_ignore_ascii_case("transfer-encoding") && v.contains("chunked"))
        {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "chunked request bodies are not supported; send Content-Length",
            ));
        }
        let len = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-length"))
            .and_then(|(_, v)| v.trim().parse::<usize>().ok())
            .unwrap_or(0);
        if len > MAX_BODY {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "request body too large",
            ));
        }

        let body_start = header_end + 4;
        while self.buf.len() < body_start + len {
            let mut tmp = [0u8; 8192];
            let n = self.stream.read(&mut tmp)?;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "connection closed mid-body",
                ));
            }
            self.buf.extend_from_slice(&tmp[..n]);
        }
        let body = self.buf[body_start..body_start + len].to_vec();
        self.buf.drain(..body_start + len);
        self.keep_alive = match headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("connection"))
        {
            Some((_, v)) if v.eq_ignore_ascii_case("close") => false,
            Some((_, v)) if v.eq_ignore_ascii_case("keep-alive") => true,
            _ => version == "HTTP/1.1",
        };
        Ok(Some(Request {
            method,
            path,
            query,
            version,
            headers,
            body,
        }))
    }

    pub fn wants_keep_alive(&self) -> bool {
        self.keep_alive && !self.closed
    }

    /// Write a complete response with a `Content-Length`.
    pub fn send(&mut self, resp: &Response) -> io::Result<()> {
        let mut head = format!(
            "HTTP/1.1 {} {}\r\nContent-Length: {}\r\n",
            resp.status,
            status_text(resp.status),
            resp.body.len()
        );
        for (k, v) in &resp.headers {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
        head.push_str(if self.keep_alive {
            "Connection: keep-alive\r\n\r\n"
        } else {
            "Connection: close\r\n\r\n"
        });
        self.stream.write_all(head.as_bytes())?;
        self.stream.write_all(&resp.body)?;
        self.stream.flush()
    }

    /// Begin a chunked response.  Everything after this must be written with
    /// [`Conn::write_chunk`] and finished with [`Conn::finish_chunked`].
    pub fn start_chunked(&mut self, status: u16, headers: Vec<(String, String)>) -> io::Result<()> {
        let mut head = format!(
            "HTTP/1.1 {} {}\r\nTransfer-Encoding: chunked\r\n",
            status,
            status_text(status)
        );
        for (k, v) in &headers {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
        head.push_str("Connection: keep-alive\r\n\r\n");
        self.stream.write_all(head.as_bytes())?;
        self.stream.flush()
    }

    pub fn write_chunk(&mut self, data: &[u8]) -> io::Result<()> {
        if data.is_empty() {
            return Ok(());
        }
        self.stream
            .write_all(format!("{:x}\r\n", data.len()).as_bytes())?;
        self.stream.write_all(data)?;
        self.stream.write_all(b"\r\n")?;
        self.stream.flush()
    }

    pub fn finish_chunked(&mut self) -> io::Result<()> {
        self.stream.write_all(b"0\r\n\r\n")?;
        self.stream.flush()
    }

    /// Whether the peer has gone away, without consuming anything it sent.
    ///
    /// `poll` for readability, then `recv(MSG_PEEK)`: 0 bytes means the client
    /// closed; anything else is pipelined data we have not read yet.  This is
    /// what lets a streaming response notice a disconnect while it is waiting
    /// for the engine rather than at the next write.
    pub fn peer_gone(&mut self) -> bool {
        if self.closed {
            return true;
        }
        let fd = self.stream.as_raw_fd();
        let mut pfd = libc::pollfd {
            fd,
            events: libc::POLLIN | libc::POLLRDHUP,
            revents: 0,
        };
        let n = unsafe { libc::poll(&mut pfd as *mut libc::pollfd, 1, 0) };
        if n <= 0 {
            return false;
        }
        if pfd.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLRDHUP) != 0 {
            self.closed = true;
            return true;
        }
        if pfd.revents & libc::POLLIN != 0 {
            let mut b = [0u8; 1];
            let r = unsafe {
                libc::recv(
                    fd,
                    b.as_mut_ptr() as *mut libc::c_void,
                    1,
                    libc::MSG_PEEK | libc::MSG_DONTWAIT,
                )
            };
            if r == 0 {
                self.closed = true;
                return true;
            }
        }
        false
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

/// What the server calls for every request.
pub trait Handler: Send + Sync + 'static {
    fn handle(&self, req: &Request, conn: &mut Conn) -> io::Result<()>;
}

pub struct Server {
    listener: TcpListener,
    max_conns: usize,
}

impl Server {
    pub fn bind(addr: &str, max_conns: usize) -> io::Result<Self> {
        let listener = TcpListener::bind(addr)?;
        Ok(Server {
            listener,
            max_conns,
        })
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    /// Accept forever, one thread per connection.
    pub fn serve<H: Handler>(self, handler: Arc<H>) -> io::Result<()> {
        let live = Arc::new(AtomicUsize::new(0));
        for stream in self.listener.incoming() {
            let stream = match stream {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("accept failed: {e}");
                    continue;
                }
            };
            if live.load(Ordering::Relaxed) >= self.max_conns {
                let mut conn = Conn::new(stream);
                let _ = conn.send(&Response::text(503, "too many connections\n"));
                continue;
            }
            live.fetch_add(1, Ordering::Relaxed);
            let slot = live.clone();
            let handler = handler.clone();
            let spawned = std::thread::Builder::new()
                .name("tenyak-http".into())
                .spawn(move || {
                    serve_conn(stream, handler);
                    slot.fetch_sub(1, Ordering::Relaxed);
                });
            if let Err(e) = spawned {
                eprintln!("could not spawn a connection thread: {e}");
                live.fetch_sub(1, Ordering::Relaxed);
            }
        }
        Ok(())
    }
}

fn serve_conn<H: Handler>(stream: TcpStream, handler: Arc<H>) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(IDLE_TIMEOUT));
    let mut conn = Conn::new(stream);
    loop {
        let req = match conn.read_request() {
            Ok(Some(r)) => r,
            Ok(None) => return,
            Err(e) => {
                let (status, msg) = match e.kind() {
                    io::ErrorKind::Unsupported => (411, e.to_string()),
                    io::ErrorKind::InvalidData => (400, e.to_string()),
                    io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => (408, "idle timeout".to_string()),
                    _ => (400, e.to_string()),
                };
                let _ = conn.send(&Response::text(status, format!("{msg}\n")));
                return;
            }
        };
        let keep = req.wants_keep_alive();
        if let Err(e) = handler.handle(&req, &mut conn) {
            // A write failed: the client is gone or the socket is broken.
            if e.kind() != io::ErrorKind::BrokenPipe && e.kind() != io::ErrorKind::ConnectionReset
            {
                eprintln!("connection error: {e}");
            }
            return;
        }
        if !keep || !conn.wants_keep_alive() {
            return;
        }
    }
}
