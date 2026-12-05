//! Where an image's or a video's bytes come from.
//!
//! A content part names its media by URL.  Three kinds are understood:
//!
//! * `data:<mime>;base64,<payload>` — always;
//! * `http://` / `https://` — fetched with `curl` (a subprocess: no TLS stack
//!   in this crate), unless the server was started with `--no-remote-media`;
//! * `file:///abs/path` or a bare absolute path — only under the directory
//!   given with `--allowed-local-media-path`, as vLLM does.
//!
//! Every fetch is capped at `max_bytes` and `timeout`.  A video is handed to
//! `ffmpeg` as a file, so a data URL or a download is written to a temporary
//! file that is removed when the [`MediaFile`] is dropped.

use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use crate::images::decode_data_url;
use crate::proc::wait_with_deadline;

/// What the server is willing to fetch.
#[derive(Clone, Debug)]
pub struct MediaPolicy {
    /// Fetch `http(s)` URLs.
    pub allow_remote: bool,
    /// Serve `file://` URLs and absolute paths under this directory.
    pub local_root: Option<PathBuf>,
    /// Largest download or data URL payload accepted, in bytes.
    pub max_bytes: u64,
    /// How long one download may take.
    pub timeout: Duration,
    /// Where downloads and data-URL videos are staged.
    pub tmp_dir: PathBuf,
}

impl Default for MediaPolicy {
    fn default() -> Self {
        MediaPolicy {
            allow_remote: true,
            local_root: None,
            max_bytes: 1 << 30,
            timeout: Duration::from_secs(120),
            tmp_dir: std::env::temp_dir(),
        }
    }
}

/// A file `ffmpeg` can open; a temporary one is deleted on drop.
#[derive(Debug)]
pub struct MediaFile {
    pub path: PathBuf,
    temp: bool,
}

impl Drop for MediaFile {
    fn drop(&mut self) {
        if self.temp {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

static COUNTER: AtomicU64 = AtomicU64::new(0);

impl MediaPolicy {
    fn temp_path(&self, ext: &str) -> PathBuf {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        self.tmp_dir.join(format!("tenyak-media-{}-{n}.{ext}", std::process::id()))
    }

    /// The bytes behind `url` (an image), with the data URL's media type when
    /// there is one.
    pub fn fetch_bytes(&self, url: &str) -> Result<(Vec<u8>, Option<String>), String> {
        let url = url.trim();
        if url.starts_with("data:") {
            let r = decode_data_url(url)?;
            if r.bytes.len() as u64 > self.max_bytes {
                return Err(format!("the data URL holds {} bytes, more than this server's limit of {}", r.bytes.len(), self.max_bytes));
            }
            return Ok((r.bytes, r.mime));
        }
        if is_remote(url) {
            let mut out = Vec::new();
            self.download(url, &mut out)?;
            return Ok((out, None));
        }
        let path = self.local_path(url)?;
        let meta = std::fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if meta.len() > self.max_bytes {
            return Err(format!("{} is {} bytes, more than this server's limit of {}", path.display(), meta.len(), self.max_bytes));
        }
        let bytes = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok((bytes, None))
    }

    /// A local file holding the media behind `url` (a video).
    pub fn materialise(&self, url: &str) -> Result<MediaFile, String> {
        let url = url.trim();
        if url.starts_with("data:") {
            let r = decode_data_url(url)?;
            if r.bytes.len() as u64 > self.max_bytes {
                return Err(format!("the data URL holds {} bytes, more than this server's limit of {}", r.bytes.len(), self.max_bytes));
            }
            let path = self.temp_path("bin");
            write_new(&path, &r.bytes)?;
            return Ok(MediaFile { path, temp: true });
        }
        if is_remote(url) {
            let path = self.temp_path("bin");
            let mut f = std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)
                .map_err(|e| format!("staging {}: {e}", path.display()))?;
            let file = MediaFile { path, temp: true };
            self.download(url, &mut f)?;
            return Ok(file);
        }
        Ok(MediaFile { path: self.local_path(url)?, temp: false })
    }

    /// `file://` or an absolute path, inside `local_root`.
    fn local_path(&self, url: &str) -> Result<PathBuf, String> {
        let raw = if let Some(rest) = url.strip_prefix("file://") {
            percent_decode(rest)
        } else if url.starts_with('/') {
            url.to_string()
        } else {
            return Err(format!(
                "unsupported media URL {:?}: send a base64 data URL, an http(s) URL, or a file:// path",
                truncate(url, 64)
            ));
        };
        let Some(root) = &self.local_root else {
            return Err("local file paths are disabled; start the server with \
                        --allowed-local-media-path DIR to allow files under DIR"
                .into());
        };
        let root = root.canonicalize().map_err(|e| format!("{}: {e}", root.display()))?;
        let path = Path::new(&raw)
            .canonicalize()
            .map_err(|e| format!("{raw}: {e}"))?;
        if !path.starts_with(&root) {
            return Err(format!("{} is outside the allowed media directory {}", path.display(), root.display()));
        }
        if !path.is_file() {
            return Err(format!("{} is not a file", path.display()));
        }
        Ok(path)
    }

    /// `curl` the URL into `out`, at most `max_bytes`.
    fn download(&self, url: &str, out: &mut dyn Write) -> Result<(), String> {
        if !self.allow_remote {
            return Err("this server does not fetch remote media (--no-remote-media); \
                        send a base64 data URL"
                .into());
        }
        let mut child = Command::new("curl")
            .args([
                "--silent",
                "--show-error",
                "--fail",
                "--location",
                "--max-redirs",
                "5",
                "--proto",
                "=http,https",
                "--proto-redir",
                "=http,https",
                "--max-time",
                &self.timeout.as_secs().max(1).to_string(),
                "--max-filesize",
                &self.max_bytes.to_string(),
                "--user-agent",
                "tenyak-serve",
                "--output",
                "-",
                "--",
                url,
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("could not run curl to fetch the media URL: {e}"))?;
        let mut stdout = child.stdout.take().expect("piped");
        let mut stderr = child.stderr.take().expect("piped");
        let err_reader = std::thread::spawn(move || {
            let mut s = String::new();
            let _ = stderr.read_to_string(&mut s);
            s
        });
        let mut total = 0u64;
        let mut buf = vec![0u8; 1 << 16];
        let mut failure = None;
        loop {
            match stdout.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    total += n as u64;
                    if total > self.max_bytes {
                        failure = Some(format!("the media at the URL is larger than this server's limit of {} bytes", self.max_bytes));
                        break;
                    }
                    if let Err(e) = out.write_all(&buf[..n]) {
                        failure = Some(format!("staging the download: {e}"));
                        break;
                    }
                }
                Err(e) => {
                    failure = Some(format!("reading the download: {e}"));
                    break;
                }
            }
        }
        drop(stdout);
        let status = wait_with_deadline(&mut child, self.timeout + Duration::from_secs(5));
        let err = err_reader.join().unwrap_or_default();
        if let Some(f) = failure {
            return Err(f);
        }
        match status {
            Some(s) if s.success() => Ok(()),
            _ => Err(format!(
                "fetching {} failed: {}",
                truncate(url, 96),
                err.trim().lines().last().unwrap_or("curl exited with an error")
            )),
        }
    }
}

fn is_remote(url: &str) -> bool {
    let l = url.get(..8).unwrap_or(url).to_ascii_lowercase();
    l.starts_with("http://") || l.starts_with("https://")
}

fn write_new(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| format!("staging {}: {e}", path.display()))?;
    f.write_all(bytes).map_err(|e| format!("staging {}: {e}", path.display()))
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn truncate(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(n).collect::<String>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_paths_need_an_allowed_root() {
        let dir = std::env::temp_dir().join(format!("tenyak-media-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("a b.txt");
        std::fs::write(&file, b"hello").unwrap();
        let mut p = MediaPolicy::default();
        assert!(p.fetch_bytes(file.to_str().unwrap()).is_err(), "no root: refused");
        p.local_root = Some(dir.clone());
        assert_eq!(p.fetch_bytes(file.to_str().unwrap()).unwrap().0, b"hello");
        let url = format!("file://{}", file.to_str().unwrap().replace(' ', "%20"));
        assert_eq!(p.fetch_bytes(&url).unwrap().0, b"hello");
        // escaping the root is refused
        assert!(p.fetch_bytes("/etc/hostname").is_err());
        let sneaky = format!("{}/../{}", dir.display(), dir.file_name().unwrap().to_str().unwrap());
        assert!(p.fetch_bytes(&sneaky).is_err(), "a directory is not a file");
        // relative paths and other schemes are refused
        assert!(p.fetch_bytes("a.png").is_err());
        assert!(p.fetch_bytes("ftp://x/y").is_err());
        // a size cap
        p.max_bytes = 3;
        assert!(p.fetch_bytes(file.to_str().unwrap()).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn remote_fetch_can_be_disabled() {
        let p = MediaPolicy { allow_remote: false, ..Default::default() };
        let e = p.fetch_bytes("https://example.com/a.png").unwrap_err();
        assert!(e.contains("--no-remote-media"), "{e}");
    }

    #[test]
    fn data_url_videos_are_staged_and_removed() {
        let p = MediaPolicy::default();
        let f = p.materialise("data:video/mp4;base64,aGVsbG8=").unwrap();
        let path = f.path.clone();
        assert_eq!(std::fs::read(&path).unwrap(), b"hello");
        drop(f);
        assert!(!path.exists());
    }
}
