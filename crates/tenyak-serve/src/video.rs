//! Video: a file in, frame pairs the vision tower can take out.
//!
//! Decoding is `ffmpeg`'s job (a subprocess, like `curl` in [`crate::media`]):
//! there is no video codec in this repository, and `libavcodec` is what the
//! reference decoder (torchcodec) uses anyway.  What happens around it follows
//! `Qwen3VLVideoProcessor` exactly; see `tenyak_engine::videoproc`.
//!
//! 1. `ffprobe` lists the first video stream's packets.  torchcodec's exact
//!    mode counts packets as frames and derives the average frame rate from
//!    their timestamps; [`probe`] does the same.
//! 2. The frames to keep are chosen (`fps = 2` by default, 4..768 frames).
//! 3. `ffmpeg` decodes the stream, keeps those frames (`select`), converts them
//!    to RGB24 (bit-identical to torchcodec's frames on the clips checked) and
//!    pipes them out as PPM.  Rotation metadata is applied by both.
//! 4. Each frame is resized as it arrives (torch's `uint8` antialiased
//!    bicubic), so a long or large clip is never held at full size.
//! 5. Frames are normalised and paired into `(1, h, w)` grids.

use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use tenyak_engine::videoproc::{
    assemble, resize_u8_bicubic_aa, sample_indices, target_size, ProcessedVideo, VideoMeta,
    VideoProcConfig,
};

use crate::images::ImageError;
use crate::proc::{wait_with_deadline, watchdog};

/// Per-request overrides (`mm_processor_kwargs`, or keys on the content part).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct VideoOptions {
    /// Frames to sample per second of video.
    pub fps: Option<f64>,
    /// Exactly this many frames, spread evenly.
    pub num_frames: Option<usize>,
}

/// Turns a video file into frame pairs.
pub trait VideoProcessor: Send + Sync {
    fn process(&self, path: &Path, opts: &VideoOptions) -> Result<ProcessedVideo, ImageError>;

    /// Whether this processor can serve videos at all, so a request can be
    /// refused before its media is fetched.
    fn enabled(&self) -> bool {
        true
    }
}

/// A video's prompt in token space: what the checkpoint's processor makes of
/// its single `<|video_pad|>`, per frame pair
/// `<{t:.1f} seconds><|vision_start|>` + pads + `<|vision_end|>`.
///
/// The processor tokenizes that replacement string with special tokens
/// allowed; the special tokens split it into segments, so tokenizing each
/// pair's head on its own gives the same ids.  `videoproccheck` compares this
/// against the checkpoint's own replacement text.
pub fn placeholder_ids(
    tok: &tenyak_tokenizer::Tokenizer,
    video: &ProcessedVideo,
    video_token: u32,
    vision_end: u32,
    merge: usize,
) -> Vec<u32> {
    let per = video.tokens_per_pair(merge);
    let mut out = Vec::with_capacity(video.timestamps.len() * (per + 8));
    for &t in &video.timestamps {
        let head = format!("<{} seconds><|vision_start|>", tenyak_engine::videoproc::format_seconds(t));
        out.extend(tok.tokenize_segment(&head, true));
        out.extend(std::iter::repeat_n(video_token, per));
        out.push(vision_end);
    }
    out
}

/// Refuses: the server has no vision tower.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoVideoProcessor;

impl VideoProcessor for NoVideoProcessor {
    fn process(&self, _path: &Path, _opts: &VideoOptions) -> Result<ProcessedVideo, ImageError> {
        Err(ImageError::NotConfigured)
    }

    fn enabled(&self) -> bool {
        false
    }
}

/// `ffprobe`/`ffmpeg` decoding plus the checkpoint's video processor.
#[derive(Debug, Clone)]
pub struct FfmpegVideoProcessor {
    pub cfg: VideoProcConfig,
    pub ffmpeg: PathBuf,
    pub ffprobe: PathBuf,
    /// The longest one probe or decode may run.
    pub timeout: Duration,
}

/// One video at a time: a decode holds a few hundred MB of frames, and the
/// HTTP threads must not stack them up next to the model.
static DECODE: std::sync::Mutex<()> = std::sync::Mutex::new(());

impl FfmpegVideoProcessor {
    /// Read `<dir>/video_preprocessor_config.json` (the class defaults when it
    /// is missing).  `tower_max_patches` is what the vision tower holds per
    /// frame pair.
    pub fn from_model_dir(dir: &Path, tower_max_patches: usize) -> Result<Self, String> {
        let mut cfg = VideoProcConfig {
            tower_max_patches: tower_max_patches as u64,
            ..Default::default()
        };
        let path = dir.join("video_preprocessor_config.json");
        if let Ok(text) = std::fs::read_to_string(&path) {
            let v: serde_json::Value =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            let u = |k: &str| v.get(k).and_then(|x| x.as_u64());
            if let Some(x) = u("patch_size") {
                cfg.patch_size = x as u32;
            }
            if let Some(x) = u("temporal_patch_size") {
                cfg.temporal_patch_size = x as u32;
            }
            if let Some(x) = u("merge_size") {
                cfg.merge_size = x as u32;
            }
            let size = v.get("size");
            if let Some(x) = size.and_then(|s| s.get("shortest_edge")).and_then(|x| x.as_u64()) {
                cfg.min_pixels = x;
            }
            if let Some(x) = size.and_then(|s| s.get("longest_edge")).and_then(|x| x.as_u64()) {
                cfg.max_pixels = x;
            }
            if let Some(x) = v.get("fps").and_then(|x| x.as_f64()) {
                cfg.fps = x;
            }
            if let Some(x) = u("min_frames") {
                cfg.min_frames = x as usize;
            }
            if let Some(x) = u("max_frames") {
                cfg.max_frames = x as usize;
            }
            if let Some(x) = v.get("cap_pixels_per_frame").and_then(|x| x.as_bool()) {
                cfg.cap_pixels_per_frame = x;
            }
            if let Some(x) = u("max_video_tokens") {
                cfg.max_video_tokens = x;
            }
            let triple = |k: &str| -> Option<[f32; 3]> {
                let a = v.get(k)?.as_array()?;
                if a.len() != 3 {
                    return None;
                }
                Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32])
            };
            if let Some(m) = triple("image_mean") {
                cfg.image_mean = m;
            }
            if let Some(s) = triple("image_std") {
                cfg.image_std = s;
            }
            if let Some(x) = v.get("rescale_factor").and_then(|x| x.as_f64()) {
                cfg.rescale_factor = x;
            }
        }
        Ok(FfmpegVideoProcessor {
            cfg,
            ffmpeg: PathBuf::from("ffmpeg"),
            ffprobe: PathBuf::from("ffprobe"),
            timeout: Duration::from_secs(600),
        })
    }

    /// Whether `ffmpeg` and `ffprobe` can be run at all.
    pub fn available(&self) -> Result<(), String> {
        for bin in [&self.ffmpeg, &self.ffprobe] {
            let ok = Command::new(bin)
                .arg("-version")
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status()
                .map(|s| s.success())
                .unwrap_or(false);
            if !ok {
                return Err(format!("{} is not installed or does not run", bin.display()));
            }
        }
        Ok(())
    }

    /// The decode itself, without sampling or resizing: the frames at
    /// `indices` (any order, repeats allowed) as `(width, height, frames)`.
    /// Exposed for the oracle comparison.
    pub fn decode_frames(&self, path: &Path, indices: &[usize]) -> Result<(u32, u32, Vec<Vec<u8>>), String> {
        let mut out: Vec<Vec<u8>> = Vec::new();
        let mut dims = (0u32, 0u32);
        self.decode_each(path, indices, |w, h, frame| {
            dims = (w, h);
            out.push(frame);
            Ok(())
        })?;
        let mut uniq: Vec<usize> = indices.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        let frames = indices
            .iter()
            .map(|i| out[uniq.binary_search(i).expect("present")].clone())
            .collect();
        Ok((dims.0, dims.1, frames))
    }

    /// Decode the frames at the (deduplicated, ascending) `indices` and hand
    /// each to `f` as it arrives.
    fn decode_each(
        &self,
        path: &Path,
        indices: &[usize],
        mut f: impl FnMut(u32, u32, Vec<u8>) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut uniq: Vec<usize> = indices.to_vec();
        uniq.sort_unstable();
        uniq.dedup();
        if uniq.is_empty() {
            return Err("no frames to decode".into());
        }
        let expr: Vec<String> = uniq.iter().map(|i| format!("eq(n\\,{i})")).collect();
        let filter = format!("select='{}'", expr.join("+"));
        let mut child = Command::new(&self.ffmpeg)
            .args(["-nostdin", "-hide_banner", "-loglevel", "error", "-i"])
            .arg(path)
            .args(["-map", "0:v:0", "-an", "-sn", "-dn", "-vf", &filter])
            .args(["-fps_mode", "passthrough", "-f", "image2pipe", "-c:v", "ppm", "-pix_fmt", "rgb24", "pipe:1"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("could not run ffmpeg ({}): {e}", self.ffmpeg.display()))?;
        let done = Arc::new(AtomicBool::new(false));
        watchdog(child.id(), self.timeout, done.clone());
        let mut stderr = child.stderr.take().expect("piped");
        let err_reader = std::thread::spawn(move || {
            let mut s = String::new();
            let _ = stderr.read_to_string(&mut s);
            s
        });
        let mut r = BufReader::with_capacity(1 << 20, child.stdout.take().expect("piped"));
        let mut got = 0usize;
        let mut failure = None;
        loop {
            match read_ppm(&mut r) {
                Ok(None) => break,
                Ok(Some((w, h, data))) => {
                    got += 1;
                    if got > uniq.len() {
                        failure = Some("ffmpeg produced more frames than were selected".to_string());
                        break;
                    }
                    if let Err(e) = f(w, h, data) {
                        failure = Some(e);
                        break;
                    }
                }
                Err(e) => {
                    failure = Some(e);
                    break;
                }
            }
        }
        drop(r);
        let status = wait_with_deadline(&mut child, Duration::from_secs(30));
        done.store(true, Ordering::Relaxed);
        let err = err_reader.join().unwrap_or_default();
        if let Some(e) = failure {
            return Err(e);
        }
        if !status.is_some_and(|s| s.success()) {
            return Err(format!(
                "ffmpeg could not decode the video: {}",
                err.trim().lines().last().unwrap_or("it exited with an error (or ran out of time)")
            ));
        }
        if got != uniq.len() {
            return Err(format!(
                "ffmpeg decoded {got} of the {} frames the stream's packets promised; the file may be damaged",
                uniq.len()
            ));
        }
        Ok(())
    }
}

/// What `ffprobe` says about the first video stream, as torchcodec's exact
/// mode would: frames = packets, fps from their timestamps.
pub fn probe(ffprobe: &Path, path: &Path, timeout: Duration) -> Result<VideoMeta, String> {
    let mut child = Command::new(ffprobe)
        .args(["-hide_banner", "-loglevel", "error", "-select_streams", "v:0"])
        .args(["-show_entries", "stream=width,height,time_base,avg_frame_rate"])
        .args(["-show_entries", "packet=pts,dts,duration,flags", "-of", "json"])
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("could not run ffprobe ({}): {e}", ffprobe.display()))?;
    let done = Arc::new(AtomicBool::new(false));
    watchdog(child.id(), timeout, done.clone());
    let mut stderr = child.stderr.take().expect("piped");
    let err_reader = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = stderr.read_to_string(&mut s);
        s
    });
    let mut text = String::new();
    let _ = child.stdout.take().expect("piped").read_to_string(&mut text);
    let status = wait_with_deadline(&mut child, Duration::from_secs(30));
    done.store(true, Ordering::Relaxed);
    let err = err_reader.join().unwrap_or_default();
    if !status.is_some_and(|s| s.success()) {
        return Err(format!(
            "this is not a video ffprobe can read: {}",
            err.trim().lines().last().unwrap_or("ffprobe failed")
        ));
    }
    let v: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("ffprobe output: {e}"))?;
    let stream = v
        .get("streams")
        .and_then(|s| s.as_array())
        .and_then(|a| a.first())
        .ok_or("the file has no video stream")?;
    let width = stream.get("width").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
    let height = stream.get("height").and_then(|x| x.as_u64()).unwrap_or(0) as u32;
    let (tb_num, tb_den) = stream
        .get("time_base")
        .and_then(|x| x.as_str())
        .and_then(parse_ratio)
        .ok_or("the video stream has no time base")?;
    let header_fps = stream
        .get("avg_frame_rate")
        .and_then(|x| x.as_str())
        .and_then(parse_ratio)
        .filter(|&(_, d)| d != 0)
        .map(|(n, d)| n as f64 / d as f64);
    let packets = v.get("packets").and_then(|p| p.as_array()).cloned().unwrap_or_default();
    let mut count = 0usize;
    let mut lo = i64::MAX;
    let mut hi = i64::MIN;
    for p in &packets {
        if p.get("flags").and_then(|f| f.as_str()).is_some_and(|f| f.contains('D')) {
            continue;
        }
        let ts = p
            .get("pts")
            .and_then(|x| x.as_i64())
            .or_else(|| p.get("dts").and_then(|x| x.as_i64()));
        let Some(ts) = ts else {
            continue;
        };
        let dur = p.get("duration").and_then(|x| x.as_i64()).unwrap_or(0);
        lo = lo.min(ts);
        hi = hi.max(ts + dur);
        count += 1;
    }
    if count == 0 {
        return Err("the video stream has no frames".into());
    }
    let fps = VideoMeta::fps_from_packets(count, lo, hi, tb_num, tb_den)
        .or(header_fps)
        .unwrap_or(24.0);
    Ok(VideoMeta { total_frames: count, fps, width, height })
}

fn parse_ratio(s: &str) -> Option<(i64, i64)> {
    let (a, b) = s.split_once('/')?;
    Some((a.trim().parse().ok()?, b.trim().parse().ok()?))
}

/// One binary PPM (`P6`, maxval 255) from the stream; `None` at a clean end.
fn read_ppm(r: &mut impl Read) -> Result<Option<(u32, u32, Vec<u8>)>, String> {
    let mut byte = [0u8; 1];
    let mut fields: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut started = false;
    let mut in_comment = false;
    while fields.len() < 4 {
        match r.read(&mut byte) {
            Ok(0) => {
                return if !started { Ok(None) } else { Err("truncated frame header from ffmpeg".into()) };
            }
            Ok(_) => {}
            Err(e) => return Err(format!("reading ffmpeg output: {e}")),
        }
        started = true;
        let c = byte[0];
        if in_comment {
            in_comment = c != b'\n';
            continue;
        }
        if c == b'#' {
            in_comment = true;
            continue;
        }
        if c.is_ascii_whitespace() {
            if !cur.is_empty() {
                fields.push(std::mem::take(&mut cur));
            }
            continue;
        }
        cur.push(c as char);
        if cur.len() > 16 {
            return Err("malformed frame header from ffmpeg".into());
        }
    }
    if fields[0] != "P6" || fields[3] != "255" {
        return Err(format!("unexpected frame format from ffmpeg: {} {}", fields[0], fields[3]));
    }
    let w: u32 = fields[1].parse().map_err(|_| "bad frame width from ffmpeg")?;
    let h: u32 = fields[2].parse().map_err(|_| "bad frame height from ffmpeg")?;
    if w == 0 || h == 0 || (w as u64 * h as u64) > 178_956_970 {
        return Err(format!("frame size {w}x{h} is out of range"));
    }
    let mut data = vec![0u8; w as usize * h as usize * 3];
    r.read_exact(&mut data).map_err(|e| format!("truncated frame from ffmpeg: {e}"))?;
    Ok(Some((w, h, data)))
}

impl VideoProcessor for FfmpegVideoProcessor {
    fn process(&self, path: &Path, opts: &VideoOptions) -> Result<ProcessedVideo, ImageError> {
        let _one = DECODE.lock().unwrap_or_else(|e| e.into_inner());
        let meta = probe(&self.ffprobe, path, self.timeout).map_err(ImageError::Unsupported)?;
        let indices = sample_indices(&meta, &self.cfg, opts.fps, opts.num_frames).map_err(ImageError::Unsupported)?;
        let mut uniq: Vec<usize> = indices.clone();
        uniq.sort_unstable();
        uniq.dedup();
        let n = indices.len();
        let mut target: Option<(u32, u32, u32, u32)> = None; // (w, h, rw, rh)
        let mut resized: Vec<Vec<u8>> = Vec::with_capacity(uniq.len());
        let cfg = self.cfg;
        self.decode_each(path, &indices, |w, h, frame| {
            let (sw, sh, rw, rh) = match target {
                Some(t) => t,
                None => {
                    let (rh, rw) = target_size(&cfg, n, h, w)?;
                    target = Some((w, h, rw, rh));
                    (w, h, rw, rh)
                }
            };
            if (w, h) != (sw, sh) {
                return Err(format!("the video changes frame size mid-stream ({sw}x{sh} to {w}x{h})"));
            }
            resized.push(resize_u8_bicubic_aa(&frame, w as usize, h as usize, rw as usize, rh as usize));
            Ok(())
        })
        .map_err(ImageError::Failed)?;
        let (_, _, rw, rh) = target.ok_or_else(|| ImageError::Failed("no frames decoded".into()))?;
        let frames: Vec<Vec<u8>> = indices
            .iter()
            .map(|i| resized[uniq.binary_search(i).expect("decoded")].clone())
            .collect();
        drop(resized);
        assemble(frames, rw, rh, &indices, meta.fps, &self.cfg).map_err(ImageError::Failed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ppm_frames_parse_and_end_cleanly() {
        let mut s = b"P6\n2 1\n255\n".to_vec();
        s.extend_from_slice(&[1, 2, 3, 4, 5, 6]);
        s.extend_from_slice(b"P6 # comment\n1 1 255\n");
        s.extend_from_slice(&[9, 9, 9]);
        let mut r = &s[..];
        assert_eq!(read_ppm(&mut r).unwrap(), Some((2, 1, vec![1, 2, 3, 4, 5, 6])));
        assert_eq!(read_ppm(&mut r).unwrap(), Some((1, 1, vec![9, 9, 9])));
        assert_eq!(read_ppm(&mut r).unwrap(), None);
        let mut bad = &b"P6\n2 1\n255\n\x01"[..];
        assert!(read_ppm(&mut bad).is_err());
    }

    #[test]
    fn ratios_parse() {
        assert_eq!(parse_ratio("1/12288"), Some((1, 12288)));
        assert_eq!(parse_ratio("30000/1001"), Some((30000, 1001)));
        assert_eq!(parse_ratio("x"), None);
    }
}
