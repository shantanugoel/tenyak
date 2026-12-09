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
//!
//! CORS ([`Cors`]) is handled here, below the API: `OPTIONS` preflights are
//! answered without reaching the handler (or its API key check), and every
//! response on a connection, SSE and errors included, carries the
//! `Access-Control-*` headers for the request's `Origin`.

use std::io::{self, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::os::unix::io::AsRawFd;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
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

    pub fn with_header(mut self, name: &str, value: impl Into<String>) -> Self {
        self.headers.push((name.into(), value.into()));
        self
    }
}

/// `--cors-origin`: which browser origins may call the server.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Cors {
    /// `*`: any origin.
    pub any: bool,
    /// Exact origins (`scheme://host[:port]`), compared case-insensitively.
    pub origins: Vec<String>,
}

impl Cors {
    /// From the flag's values: each an origin, `*`, or a comma-separated
    /// list of them.  `None` when none were given.
    pub fn parse(values: &[String]) -> Result<Option<Cors>, String> {
        let mut c = Cors::default();
        for item in values.iter().flat_map(|v| v.split(',')) {
            let o = item.trim().trim_end_matches('/');
            if o.is_empty() {
                continue;
            }
            if o == "*" {
                c.any = true;
            } else if o.contains("://") && !o[o.find("://").unwrap_or(0) + 3..].contains('/') {
                c.origins.push(o.to_ascii_lowercase());
            } else {
                return Err(format!("--cors-origin {o:?}: an origin is scheme://host[:port] (or *)"));
            }
        }
        Ok((c.any || !c.origins.is_empty()).then_some(c))
    }

    fn allows(&self, origin: &str) -> bool {
        self.any || self.origins.iter().any(|o| o.eq_ignore_ascii_case(origin))
    }

    /// The headers every response to a request from `origin` carries.
    pub fn headers(&self, origin: Option<&str>) -> Vec<(String, String)> {
        let mut h = Vec::new();
        if self.any {
            h.push(("Access-Control-Allow-Origin".into(), "*".into()));
        } else {
            // the answer depends on the request's Origin: caches must know
            h.push(("Vary".into(), "Origin".into()));
            match origin {
                Some(o) if self.allows(o) => h.push(("Access-Control-Allow-Origin".into(), o.to_string())),
                _ => return h,
            }
        }
        h.push(("Access-Control-Expose-Headers".into(), "Retry-After".into()));
        h
    }

    /// The answer to an `OPTIONS` request: 204 with what the preflight asked
    /// for, or 403 for an origin that is not allowed.
    pub fn preflight(&self, req: &Request) -> Response {
        let origin = req.header("origin");
        if !origin.is_some_and(|o| self.allows(o)) && !self.any {
            return Response::text(403, "origin not allowed\n");
        }
        let mut r = Response { status: 204, headers: Vec::new(), body: Vec::new() };
        r.headers.push(("Access-Control-Allow-Methods".into(), "GET, POST, OPTIONS".into()));
        let asked = req.header("access-control-request-headers").map(str::trim).filter(|h| !h.is_empty());
        r.headers.push((
            "Access-Control-Allow-Headers".into(),
            asked.unwrap_or("Authorization, Content-Type, X-API-Key").to_string(),
        ));
        r.headers.push(("Access-Control-Max-Age".into(), "600".into()));
        r
    }
}

pub fn status_text(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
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
        504 => "Gateway Timeout",
        _ => "Unknown",
    }
}

/// One connection: reads requests, writes responses.
pub struct Conn {
    stream: TcpStream,
    buf: Vec<u8>,
    keep_alive: bool,
    closed: bool,
    /// Added to every response to the current request (CORS).
    extra: Vec<(String, String)>,
}

impl Conn {
    pub fn new(stream: TcpStream) -> Self {
        Conn {
            stream,
            buf: Vec::with_capacity(8192),
            keep_alive: true,
            closed: false,
            extra: Vec::new(),
        }
    }

    /// Close the connection after the current response.
    pub fn close_after(&mut self) {
        self.keep_alive = false;
    }

    fn connection_header(&self) -> &'static str {
        if self.keep_alive {
            "Connection: keep-alive\r\n\r\n"
        } else {
            "Connection: close\r\n\r\n"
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
        for (k, v) in resp.headers.iter().chain(&self.extra) {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
        head.push_str(self.connection_header());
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
        for (k, v) in headers.iter().chain(&self.extra) {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
        head.push_str(self.connection_header());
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
    cors: Option<Arc<Cors>>,
    stop: Arc<AtomicBool>,
}

impl Server {
    pub fn bind(addr: &str, max_conns: usize) -> io::Result<Self> {
        let listener = TcpListener::bind(addr)?;
        Ok(Server {
            listener,
            max_conns,
            cors: None,
            stop: Arc::new(AtomicBool::new(false)),
        })
    }

    pub fn with_cors(mut self, cors: Option<Cors>) -> Self {
        self.cors = cors.map(Arc::new);
        self
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    /// Setting this makes [`Server::serve`] return (within ~100 ms).
    /// Connections already open are left to their threads.
    pub fn stop_handle(&self) -> Arc<AtomicBool> {
        self.stop.clone()
    }

    /// Accept until stopped, one thread per connection.
    pub fn serve<H: Handler>(self, handler: Arc<H>) -> io::Result<()> {
        let live = Arc::new(AtomicUsize::new(0));
        self.listener.set_nonblocking(true)?;
        let fd = self.listener.as_raw_fd();
        while !self.stop.load(Ordering::SeqCst) {
            let mut pfd = libc::pollfd { fd, events: libc::POLLIN, revents: 0 };
            // SAFETY: one valid pollfd, for the duration of the call.
            if unsafe { libc::poll(&mut pfd, 1, 100) } <= 0 {
                continue;
            }
            let stream = match self.listener.accept() {
                Ok((s, _)) => s,
                Err(e) if e.kind() == io::ErrorKind::WouldBlock || e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    eprintln!("accept failed: {e}");
                    continue;
                }
            };
            let _ = stream.set_nonblocking(false);
            if live.load(Ordering::Relaxed) >= self.max_conns {
                let mut conn = Conn::new(stream);
                conn.extra = self.cors.as_ref().map(|c| c.headers(None)).unwrap_or_default();
                let _ = conn.send(&Response::text(503, "too many connections\n"));
                continue;
            }
            live.fetch_add(1, Ordering::Relaxed);
            let slot = live.clone();
            let handler = handler.clone();
            let cors = self.cors.clone();
            let spawned = std::thread::Builder::new()
                .name("tenyak-http".into())
                .spawn(move || {
                    serve_conn(stream, handler, cors.as_deref());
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

fn serve_conn<H: Handler>(stream: TcpStream, handler: Arc<H>, cors: Option<&Cors>) {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(IDLE_TIMEOUT));
    let mut conn = Conn::new(stream);
    loop {
        // a request that does not parse has no Origin to answer to
        conn.extra = cors.map(|c| c.headers(None)).unwrap_or_default();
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
        let handled = match cors {
            Some(c) => {
                conn.extra = c.headers(req.header("origin"));
                if req.method == "OPTIONS" {
                    conn.send(&c.preflight(&req))
                } else {
                    handler.handle(&req, &mut conn)
                }
            }
            None => handler.handle(&req, &mut conn),
        };
        if let Err(e) = handled {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn cors(v: &[&str]) -> Cors {
        Cors::parse(&v.iter().map(|s| s.to_string()).collect::<Vec<_>>()).unwrap().unwrap()
    }

    fn get<'a>(h: &'a [(String, String)], k: &str) -> Option<&'a str> {
        h.iter().find(|(n, _)| n.eq_ignore_ascii_case(k)).map(|(_, v)| v.as_str())
    }

    #[test]
    fn cors_origins_parse_and_match() {
        assert_eq!(Cors::parse(&[]).unwrap(), None);
        let c = cors(&["http://a.example", "https://b.example:8443/,http://c.example"]);
        assert_eq!(c.origins.len(), 3);
        assert_eq!(get(&c.headers(Some("https://B.example:8443")), "access-control-allow-origin"), Some("https://B.example:8443"));
        assert_eq!(get(&c.headers(Some("http://d.example")), "access-control-allow-origin"), None);
        assert_eq!(get(&c.headers(None), "vary"), Some("Origin"));
        let any = cors(&["*"]);
        assert_eq!(get(&any.headers(None), "access-control-allow-origin"), Some("*"));
        for bad in ["a.example", "http://a.example/path"] {
            assert!(Cors::parse(&[bad.to_string()]).is_err(), "{bad}");
        }
    }
}
