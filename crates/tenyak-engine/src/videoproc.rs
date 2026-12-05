//! The **video processor**: decoded RGB frames in, per-frame-pair
//! `pixel_values` + patch grids + timestamps out.
//!
//! Decoding is not done here (the server hands frames over from `ffmpeg`, see
//! `tenyak-serve`'s `video.rs`); everything after it is, to match the
//! reference **bit for bit**.
//!
//! # What the reference does
//!
//! The checkpoint's `video_preprocessor_config.json` names
//! `Qwen3VLVideoProcessor` (`transformers/models/qwen3_vl/
//! video_processing_qwen3_vl.py`, transformers 5.27.0.dev0, torchvision 0.29,
//! torchcodec 1.0).  In order:
//!
//! 1. **decode** with torchcodec in `seek_mode="exact"`: the frame count is the
//!    number of video packets and `fps = count / (max(pts + duration) -
//!    min(pts))` ([`VideoMeta`]).
//! 2. **sample frames** ([`sample_indices`]): `n = int(total / video_fps * fps)`
//!    with `fps = 2`, clamped to `[min_frames, max_frames]` and to `total`, then
//!    `np.linspace(0, total - 1, n).round()` (round-half-to-even).
//! 3. **`smart_resize`** over the whole clip ([`smart_resize_video`]):
//!    `t_bar * h_bar * w_bar` is held inside `[shortest_edge, longest_edge]`
//!    pixels, with `t_bar` the frame count rounded up to the temporal patch.
//!    With `cap_pixels_per_frame` (qwen-vl-utils' reference behaviour, which HF
//!    documents as its future default) each frame is also held to
//!    `max_video_tokens * 32²` pixels ([`target_size`]).
//! 4. **resize** with torchvision's `resize(..., BICUBIC, antialias=True)` on
//!    the `uint8` frames, which on CPU is torch's native `uint8` separable
//!    resampler: weights computed in `f64`, quantised to `int16` with one
//!    precision for the whole axis, integer accumulation, horizontal pass first
//!    and an 8-bit intermediate ([`resize_u8_bicubic_aa`]).  It is Pillow-like
//!    but **not** Pillow: the weight precision differs.
//! 5. **rescale + normalise**, fused: `(x - 0.5 * 255) / (0.5 * 255)` in `f32`.
//! 6. **patchify** frame pairs (an odd frame count repeats the last frame):
//!    rows ordered `(t, block_row, block_col, in_row, in_col)`, each row
//!    `(channel, temporal, patch_h, patch_w)`.
//!
//! The vision tower attends within one temporal slice (`cu_seqlens` per frame
//! pair) and repeats its position embeddings per slice, and `get_rope_index`
//! splits a video's grid into `t` grids of `(1, h, w)` because each frame pair
//! sits between timestamp tokens.  So a video is, to the engine, `t` images of
//! grid `(1, h, w)` whose placeholder is `video_token_id` — which is what
//! [`process_frames`] returns.
//!
//! The prompt form (`processing_qwen4.py`'s `replace_video_token`) is, per frame
//! pair, `<{t:.1f} seconds><|vision_start|>` + `<|video_pad|>` × tokens +
//! `<|vision_end|>`, with `t` the mean of the pair's two frame times
//! ([`timestamps`], [`format_seconds`]).

use crate::imageproc::{round_half_even, CHANNELS};
use crate::vision::Grid;

/// `Qwen3VLVideoProcessor`'s knobs, from `video_preprocessor_config.json` and
/// the class defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoProcConfig {
    pub patch_size: u32,
    pub temporal_patch_size: u32,
    pub merge_size: u32,
    /// `size["shortest_edge"]`: the clip's minimum pixels, all frames together.
    pub min_pixels: u64,
    /// `size["longest_edge"]`: the clip's pixel budget, all frames together.
    pub max_pixels: u64,
    /// Frames sampled per second of video.
    pub fps: f64,
    pub min_frames: usize,
    pub max_frames: usize,
    /// qwen-vl-utils' per-frame cap: at most `max_video_tokens` merged tokens
    /// per frame, and an even share of `max_pixels`.
    pub cap_pixels_per_frame: bool,
    pub max_video_tokens: u64,
    pub image_mean: [f32; 3],
    pub image_std: [f32; 3],
    pub rescale_factor: f64,
    /// What the vision tower was allocated for, in patches per frame pair.  A
    /// frame larger than this is scaled down to fit (only possible with
    /// `cap_pixels_per_frame` off, or a `max_video_tokens` above it).
    pub tower_max_patches: u64,
}

impl Default for VideoProcConfig {
    fn default() -> Self {
        Self {
            patch_size: 16,
            temporal_patch_size: 2,
            merge_size: 2,
            min_pixels: 4096,
            max_pixels: 25_165_824,
            fps: 2.0,
            min_frames: 4,
            max_frames: 768,
            cap_pixels_per_frame: true,
            max_video_tokens: 768,
            image_mean: [0.5, 0.5, 0.5],
            image_std: [0.5, 0.5, 0.5],
            rescale_factor: 1.0 / 255.0,
            tower_max_patches: u64::MAX,
        }
    }
}

impl VideoProcConfig {
    /// `patch_size * merge_size`, the edge granularity.
    pub fn factor(&self) -> u32 {
        self.patch_size * self.merge_size
    }

    /// One `pixel_values` row: `3 * temporal_patch_size * patch_size²`.
    pub fn row_len(&self) -> usize {
        CHANNELS * self.temporal_patch_size as usize * self.patch_size as usize * self.patch_size as usize
    }
}

/// What torchcodec's exact-mode scan reports about a stream.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoMeta {
    /// Frames in the stream (packets, in exact mode).
    pub total_frames: usize,
    /// `total_frames / duration`.
    pub fps: f64,
    pub width: u32,
    pub height: u32,
}

impl VideoMeta {
    /// torchcodec's `average_fps` in exact mode from the scanned packets:
    /// `count / (max(pts + duration) - min(pts))`, every timestamp converted
    /// with `pts * (num / den)` as `av_q2d` does.  `None` for a zero duration
    /// (torchcodec then falls back to the header's rate).
    pub fn fps_from_packets(count: usize, min_pts: i64, max_end: i64, tb_num: i64, tb_den: i64) -> Option<f64> {
        if tb_den == 0 {
            return None;
        }
        let q = tb_num as f64 / tb_den as f64;
        let d = max_end as f64 * q - min_pts as f64 * q;
        if d == 0.0 {
            None
        } else {
            Some(count as f64 / d)
        }
    }
}

/// `numpy.linspace(0, stop, num)` for `stop >= 0`, element by element as numpy
/// computes it (`i * step`, the last element set to `stop`).
fn linspace(stop: f64, num: usize) -> Vec<f64> {
    if num == 0 {
        return Vec::new();
    }
    if num == 1 {
        return vec![0.0];
    }
    let div = (num - 1) as f64;
    let step = stop / div;
    let mut y: Vec<f64> = if step == 0.0 {
        (0..num).map(|i| i as f64 / div * stop).collect()
    } else {
        (0..num).map(|i| i as f64 * step).collect()
    };
    y[num - 1] = stop;
    y
}

/// `Qwen3VLVideoProcessor.sample_frames`: which frames to keep.
///
/// `fps` and `num_frames` are the request's overrides (mutually exclusive, as
/// upstream insists); with neither, `cfg.fps` applies.
pub fn sample_indices(
    meta: &VideoMeta,
    cfg: &VideoProcConfig,
    fps: Option<f64>,
    num_frames: Option<usize>,
) -> Result<Vec<usize>, String> {
    if fps.is_some() && num_frames.is_some() {
        return Err("`fps` and `num_frames` are mutually exclusive; set one".into());
    }
    let total = meta.total_frames;
    if total == 0 {
        return Err("the video has no frames".into());
    }
    let n = match num_frames {
        Some(0) => return Err("num_frames must be at least 1".into()),
        Some(n) => n,
        None => {
            let want = fps.unwrap_or(cfg.fps);
            if !(want > 0.0) || !want.is_finite() {
                return Err(format!("fps must be a positive number, got {want}"));
            }
            let video_fps = if meta.fps > 0.0 && meta.fps.is_finite() { meta.fps } else { 24.0 };
            let n = (total as f64 / video_fps * want) as i64; // Python int(): toward zero
            (n.max(cfg.min_frames as i64) as usize).min(cfg.max_frames).min(total)
        }
    };
    Ok(linspace((total - 1) as f64, n)
        .into_iter()
        .map(|x| round_half_even(x).max(0) as usize)
        .collect())
}

/// `smart_resize` from `video_processing_qwen3_vl.py`: `(height, width)` for a
/// clip of `num_frames` frames, all frames together inside
/// `[min_pixels, max_pixels]`.
pub fn smart_resize_video(
    num_frames: usize,
    height: u32,
    width: u32,
    temporal_factor: u32,
    factor: u32,
    min_pixels: u64,
    max_pixels: u64,
) -> Result<(u32, u32), String> {
    if height == 0 || width == 0 {
        return Err("the video has a zero dimension".into());
    }
    // Upstream raises for fewer frames than one temporal patch; a one-frame
    // clip is padded to a pair below, so treat it as that pair here.
    let num_frames = num_frames.max(temporal_factor as usize);
    let f = factor as f64;
    let (mut h, mut w) = (height as f64, width as f64);
    if height < factor || width < factor {
        let scale = (f / h).max(f / w);
        h = (h * scale).trunc();
        w = (w * scale).trunc();
    }
    let (hi, lo) = (h.max(w), h.min(w));
    if hi / lo > 200.0 {
        return Err(format!("absolute aspect ratio must be smaller than 200, got {}", hi / lo));
    }
    let fi = factor as i64;
    let mut h_bar = round_half_even(h / f) * fi;
    let mut w_bar = round_half_even(w / f) * fi;
    let tf = temporal_factor as i64;
    let t_bar = (num_frames as i64 + tf - 1) / tf * tf;
    let vol = |hb: i64, wb: i64| (t_bar as i128) * (hb as i128) * (wb as i128);
    if vol(h_bar, w_bar) > max_pixels as i128 {
        let beta = ((t_bar as f64 * h * w) / max_pixels as f64).sqrt();
        h_bar = fi.max((h / beta / f).floor() as i64 * fi);
        w_bar = fi.max((w / beta / f).floor() as i64 * fi);
    } else if vol(h_bar, w_bar) < min_pixels as i128 {
        let beta = (min_pixels as f64 / (t_bar as f64 * h * w)).sqrt();
        h_bar = (h * beta / f).ceil() as i64 * fi;
        w_bar = (w * beta / f).ceil() as i64 * fi;
    }
    if h_bar <= 0 || w_bar <= 0 || h_bar > u32::MAX as i64 || w_bar > u32::MAX as i64 {
        return Err(format!("smart_resize produced an unusable size {h_bar}x{w_bar}"));
    }
    Ok((h_bar as u32, w_bar as u32))
}

/// The frame size every sampled frame is resized to: `Qwen3VLVideoProcessor.
/// resize`'s budget (with the per-frame cap when it is on), then — only if the
/// result would not fit the vision tower — the same `smart_resize` with the
/// tower's per-frame capacity as the budget.
pub fn target_size(cfg: &VideoProcConfig, num_frames: usize, height: u32, width: u32) -> Result<(u32, u32), String> {
    let factor = cfg.factor();
    let tf = cfg.temporal_patch_size;
    let n = num_frames.max(1) as u64;
    let mut max_pixels = cfg.max_pixels;
    if cfg.cap_pixels_per_frame {
        let frame_cap = cfg.max_video_tokens * factor as u64 * factor as u64;
        // int(shortest_edge * 1.05)
        let floor = (cfg.min_pixels as f64 * 1.05) as u64;
        let per_frame = frame_cap.min(cfg.max_pixels / n).max(floor);
        max_pixels = per_frame * n;
    }
    let (h, w) = smart_resize_video(num_frames, height, width, tf, factor, cfg.min_pixels, max_pixels)?;
    let ps = cfg.patch_size as u64;
    let patches = (h as u64 / ps) * (w as u64 / ps);
    if patches <= cfg.tower_max_patches {
        return Ok((h, w));
    }
    let t_bar = num_frames.max(tf as usize).div_ceil(tf as usize) as u64 * tf as u64;
    let budget = cfg.tower_max_patches * ps * ps * t_bar;
    let (h, w) = smart_resize_video(num_frames, height, width, tf, factor, cfg.min_pixels.min(budget), budget)?;
    if (h as u64 / ps) * (w as u64 / ps) > cfg.tower_max_patches {
        return Err(format!(
            "a {width}x{height} frame cannot be fitted into the vision tower's {} patches",
            cfg.tower_max_patches
        ));
    }
    Ok((h, w))
}

// ---------------------------------------------------------------------------
// torch's uint8 antialiased bicubic
// ---------------------------------------------------------------------------

/// Keys' cubic with `a = -0.5`, the antialiasing filter torch uses for bicubic
/// (`HelperInterpCubic::aa_filter`, `UpSampleKernel.cpp`), in `f64`.
fn aa_cubic(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        ((A * x - 5.0 * A) * x + 8.0 * A) * x - 4.0 * A
    } else {
        0.0
    }
}

/// One axis' taps: `xmin`, `xsize` and `max_taps` int16 weights per output.
struct AxisTaps {
    xmin: Vec<usize>,
    xsize: Vec<usize>,
    max_taps: usize,
    weights: Vec<i32>,
    precision: u32,
}

/// `HelperInterpBase::_compute_index_ranges_int16_weights` for bicubic with
/// antialiasing, `align_corners = false`, no explicit scale.
fn axis_taps(in_size: usize, out_size: usize) -> AxisTaps {
    let scale = in_size as f64 / out_size as f64;
    let support = if scale >= 1.0 { (4.0 * 0.5) * scale } else { 4.0 * 0.5 };
    let max_taps = (support.ceil() as usize) * 2 + 1;
    let invscale = if scale >= 1.0 { 1.0 / scale } else { 1.0 };
    let mut xmin = Vec::with_capacity(out_size);
    let mut xsize = Vec::with_capacity(out_size);
    let mut wf = vec![0f64; out_size * max_taps];
    let mut wt_max = 0f64;
    for i in 0..out_size {
        let center = scale * (i as f64 + 0.5);
        // C++ `static_cast<int64_t>` truncates toward zero
        let lo = ((center - support + 0.5) as i64).max(0);
        let hi = ((center + support + 0.5) as i64).min(in_size as i64);
        let n = (hi - lo).clamp(0, max_taps as i64) as usize;
        let w = &mut wf[i * max_taps..(i + 1) * max_taps];
        let mut total = 0f64;
        for (j, wj) in w.iter_mut().enumerate().take(n) {
            let v = aa_cubic(((j as i64 + lo) as f64 - center + 0.5) * invscale);
            *wj = v;
            total += v;
        }
        let mut row_max = 0f64;
        if total != 0.0 {
            for wj in w.iter_mut().take(n) {
                *wj /= total;
                row_max = row_max.max(*wj);
            }
        }
        wt_max = wt_max.max(row_max);
        xmin.push(lo as usize);
        xsize.push(n);
    }
    let mut precision = 0u32;
    while precision < 22 {
        let next = (0.5 + wt_max * (1i64 << (precision + 1)) as f64) as i32;
        if next >= 1 << 15 {
            break;
        }
        precision += 1;
    }
    let s = (1i64 << precision) as f64;
    let weights = wf
        .iter()
        .map(|&w| {
            let v = w * s;
            // stored as int16; every value fits
            (if v < 0.0 { (-0.5 + v) as i32 } else { (0.5 + v) as i32 }) as i16 as i32
        })
        .collect();
    AxisTaps { xmin, xsize, max_taps, weights, precision }
}

/// `torch.nn.functional.interpolate(frame, size, mode="bicubic",
/// antialias=True)` on a `uint8` tensor, CPU, channels-first contiguous — what
/// torchvision's `resize` does to a video frame.  `src` and the result are
/// row-major `(height, width, 3)`; each channel is resampled independently, so
/// the layout does not change the arithmetic.
pub fn resize_u8_bicubic_aa(src: &[u8], width: usize, height: usize, out_w: usize, out_h: usize) -> Vec<u8> {
    assert_eq!(src.len(), width * height * CHANNELS, "frame size");
    if (out_w, out_h) == (width, height) {
        return src.to_vec();
    }
    // horizontal pass (last dim first), 8-bit intermediate
    let horiz: Vec<u8>;
    let (cur, cur_w): (&[u8], usize) = if out_w != width {
        let t = axis_taps(width, out_w);
        let half = 1i32 << (t.precision - 1);
        let mut out = vec![0u8; height * out_w * CHANNELS];
        for y in 0..height {
            let line = &src[y * width * CHANNELS..(y + 1) * width * CHANNELS];
            let dst = &mut out[y * out_w * CHANNELS..(y + 1) * out_w * CHANNELS];
            for x in 0..out_w {
                let w = &t.weights[x * t.max_taps..x * t.max_taps + t.xsize[x]];
                let x0 = t.xmin[x];
                for c in 0..CHANNELS {
                    let mut acc = half;
                    for (j, &wj) in w.iter().enumerate() {
                        acc += line[(x0 + j) * CHANNELS + c] as i32 * wj;
                    }
                    dst[x * CHANNELS + c] = (acc >> t.precision).clamp(0, 255) as u8;
                }
            }
        }
        horiz = out;
        (&horiz, out_w)
    } else {
        (src, width)
    };
    if out_h == height {
        return cur.to_vec();
    }
    let t = axis_taps(height, out_h);
    let half = 1i32 << (t.precision - 1);
    let stride = cur_w * CHANNELS;
    let mut out = vec![0u8; out_h * stride];
    for y in 0..out_h {
        let w = &t.weights[y * t.max_taps..y * t.max_taps + t.xsize[y]];
        let y0 = t.xmin[y];
        let dst = &mut out[y * stride..(y + 1) * stride];
        for (k, d) in dst.iter_mut().enumerate() {
            let mut acc = half;
            for (j, &wj) in w.iter().enumerate() {
                acc += cur[(y0 + j) * stride + k] as i32 * wj;
            }
            *d = (acc >> t.precision).clamp(0, 255) as u8;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// normalise + patchify
// ---------------------------------------------------------------------------

/// The fused rescale + normalise, per channel and byte value:
/// `(x - mean / rescale) / (std / rescale)` in `f32`, the way
/// `TorchvisionBackend.rescale_and_normalize` folds `1/255` into the mean and
/// standard deviation and then calls `tvF.normalize` (`sub_` then `div_`).
fn normalise_lut(cfg: &VideoProcConfig) -> [[f32; 256]; CHANNELS] {
    let inv = (1.0 / cfg.rescale_factor) as f32;
    let mut lut = [[0f32; 256]; CHANNELS];
    for c in 0..CHANNELS {
        let mean = cfg.image_mean[c] * inv;
        let std = cfg.image_std[c] * inv;
        for v in 0..256usize {
            lut[c][v] = (v as f32 - mean) / std;
        }
    }
    lut
}

/// One frame pair's `pixel_values`: `(gh * gw, row_len)` rows, merge-block
/// major, each row `(channel, temporal, patch_h, patch_w)` with the pair's
/// first frame in temporal slot 0.
fn patchify_pair(
    frames: [&[u8]; 2],
    width: usize,
    cfg: &VideoProcConfig,
    lut: &[[f32; 256]; CHANNELS],
    gh: usize,
    gw: usize,
    out: &mut Vec<f32>,
) {
    let ps = cfg.patch_size as usize;
    let ms = cfg.merge_size as usize;
    let tp = cfg.temporal_patch_size as usize;
    let stride = width * CHANNELS;
    for br in 0..gh / ms {
        for bc in 0..gw / ms {
            for ir in 0..ms {
                for ic in 0..ms {
                    let ph0 = (br * ms + ir) * ps;
                    let pw0 = (bc * ms + ic) * ps;
                    for c in 0..CHANNELS {
                        for frame in frames.iter().take(tp) {
                            for ph in 0..ps {
                                let line = (ph0 + ph) * stride + pw0 * CHANNELS + c;
                                for pw in 0..ps {
                                    out.push(lut[c][frame[line + pw * CHANNELS] as usize]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

/// One processed video: what the engine and the prompt need.
#[derive(Debug, Clone)]
pub struct ProcessedVideo {
    /// One entry per frame pair: its `pixel_values` and its `(1, h, w)` grid.
    pub pairs: Vec<(Vec<f32>, Grid)>,
    /// The frame indices that were kept.
    pub indices: Vec<usize>,
    /// Each pair's timestamp in seconds (the mean of its two frames' times).
    pub timestamps: Vec<f64>,
    /// The resized frame size.
    pub width: u32,
    pub height: u32,
    /// The whole clip's grid, as upstream reports `video_grid_thw`.
    pub grid: Grid,
}

impl ProcessedVideo {
    /// Merged tokens per frame pair.
    pub fn tokens_per_pair(&self, merge: usize) -> usize {
        self.grid[1] as usize * self.grid[2] as usize / (merge * merge).max(1)
    }

    /// The text that replaces the chat template's single `<|video_pad|>`:
    /// `replace_video_token` from `processing_qwen4.py`.  Tokenise it with
    /// special tokens allowed.
    pub fn placeholder_text(&self, merge: usize) -> String {
        let n = self.tokens_per_pair(merge);
        let mut s = String::new();
        for &t in &self.timestamps {
            s.push('<');
            s.push_str(&format_seconds(t));
            s.push_str(" seconds><|vision_start|>");
            for _ in 0..n {
                s.push_str("<|video_pad|>");
            }
            s.push_str("<|vision_end|>");
        }
        s
    }
}

/// Process already-sampled frames (`(height, width, 3)` `uint8`, in the order
/// of `indices`) into frame pairs.
///
/// `fps` is the video's average frame rate, for the timestamps.  Every frame
/// must have the same size.
pub fn process_frames(
    frames: &[Vec<u8>],
    width: u32,
    height: u32,
    indices: &[usize],
    fps: f64,
    cfg: &VideoProcConfig,
) -> Result<ProcessedVideo, String> {
    if frames.is_empty() || frames.len() != indices.len() {
        return Err(format!("{} frames for {} sampled indices", frames.len(), indices.len()));
    }
    let (rh, rw) = target_size(cfg, frames.len(), height, width)?;
    let mut resized: Vec<Vec<u8>> = Vec::with_capacity(frames.len());
    for f in frames {
        if f.len() != width as usize * height as usize * CHANNELS {
            return Err("frames of different sizes".into());
        }
        resized.push(resize_u8_bicubic_aa(f, width as usize, height as usize, rw as usize, rh as usize));
    }
    assemble(resized, rw, rh, indices, fps, cfg)
}

/// Patchify frames that are already at their target size (`rw` x `rh`, a
/// multiple of `patch_size * merge_size`), pairing them along time.
pub fn assemble(
    mut resized: Vec<Vec<u8>>,
    rw: u32,
    rh: u32,
    indices: &[usize],
    fps: f64,
    cfg: &VideoProcConfig,
) -> Result<ProcessedVideo, String> {
    if resized.is_empty() || resized.len() != indices.len() {
        return Err(format!("{} frames for {} sampled indices", resized.len(), indices.len()));
    }
    let ps = cfg.patch_size as usize;
    let f = cfg.factor();
    if rw == 0 || rh == 0 || !rw.is_multiple_of(f) || !rh.is_multiple_of(f) {
        return Err(format!("frame size {rw}x{rh} is not a multiple of {f}"));
    }
    if resized.iter().any(|r| r.len() != rw as usize * rh as usize * CHANNELS) {
        return Err("resized frames of different sizes".into());
    }
    let (gh, gw) = (rh as usize / ps, rw as usize / ps);
    let lut = normalise_lut(cfg);
    let tp = cfg.temporal_patch_size as usize;
    while !resized.len().is_multiple_of(tp) {
        let last = resized.last().expect("non-empty").clone();
        resized.push(last);
    }
    let mut pairs = Vec::with_capacity(resized.len() / tp);
    for k in 0..resized.len() / tp {
        let mut pv = Vec::with_capacity(gh * gw * cfg.row_len());
        let pair = [resized[k * tp].as_slice(), resized[k * tp + tp - 1].as_slice()];
        patchify_pair(pair, rw as usize, cfg, &lut, gh, gw, &mut pv);
        pairs.push((pv, [1, gh as u32, gw as u32]));
    }
    let ts = timestamps(indices, fps, tp);
    let grid = [pairs.len() as u32, gh as u32, gw as u32];
    Ok(ProcessedVideo { pairs, indices: indices.to_vec(), timestamps: ts, width: rw, height: rh, grid })
}

/// `Qwen4VLProcessor._calculate_timestamps`: pad the indices to a multiple of
/// the temporal patch with the last one, convert to seconds, and take each
/// group's midpoint `(first + last) / 2`.
pub fn timestamps(indices: &[usize], fps: f64, temporal: usize) -> Vec<f64> {
    let mut idx: Vec<usize> = indices.to_vec();
    if let Some(&last) = idx.last() {
        while !idx.len().is_multiple_of(temporal.max(1)) {
            idx.push(last);
        }
    }
    let secs: Vec<f64> = idx.iter().map(|&i| i as f64 / fps).collect();
    secs.chunks(temporal.max(1)).map(|g| (g[0] + g[g.len() - 1]) / 2.0).collect()
}

/// Python's `f"{x:.1f}"`: the exact binary value rounded to one decimal,
/// ties to even.
pub fn format_seconds(x: f64) -> String {
    if !x.is_finite() {
        return format!("{x}");
    }
    let neg = x < 0.0;
    let bits = x.abs().to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i64;
    let frac = bits & ((1u64 << 52) - 1);
    let (mant, e) = if exp == 0 { (frac, -1074i64) } else { (frac | (1u64 << 52), exp - 1075) };
    // tenths = round_half_even(mant * 2^e * 10)
    let m10 = mant as u128 * 10;
    let tenths: u128 = if e >= 0 {
        m10 << e.min(64)
    } else {
        let sh = (-e) as u32;
        if sh >= 120 {
            0
        } else {
            let q = m10 >> sh;
            let r = m10 - (q << sh);
            let half = 1u128 << (sh - 1);
            if r > half || (r == half && q % 2 == 1) {
                q + 1
            } else {
                q
            }
        }
    };
    let s = format!("{}.{}", tenths / 10, tenths % 10);
    if neg {
        format!("-{s}")
    } else {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_one_decimal_formatting() {
        // ties on exactly representable values go to even, like Python
        assert_eq!(format_seconds(0.25), "0.2");
        assert_eq!(format_seconds(0.75), "0.8");
        assert_eq!(format_seconds(2.25), "2.2");
        assert_eq!(format_seconds(0.0), "0.0");
        assert_eq!(format_seconds(12.0), "12.0");
        // 0.35 is 0.34999999999999997779...; 0.45 is 0.4500000000000000111...
        assert_eq!(format_seconds(0.35), "0.3");
        assert_eq!(format_seconds(0.45), "0.5");
        assert_eq!(format_seconds(3599.95), "3599.9");
        assert_eq!(format_seconds(0.2708333333333333), "0.3");
    }

    #[test]
    fn linspace_and_sampling_follow_numpy() {
        // np.linspace(0, 119, 10).round() -> [0 13 26 40 53 66 79 93 106 119]
        let meta = VideoMeta { total_frames: 120, fps: 24.0, width: 640, height: 360 };
        let idx = sample_indices(&meta, &VideoProcConfig::default(), None, None).unwrap();
        assert_eq!(idx, vec![0, 13, 26, 40, 53, 66, 79, 93, 106, 119]);
        // too short: min_frames, capped at the frame count
        let meta = VideoMeta { total_frames: 3, fps: 30.0, width: 64, height: 64 };
        assert_eq!(sample_indices(&meta, &VideoProcConfig::default(), None, None).unwrap(), vec![0, 1, 2]);
        assert!(sample_indices(&meta, &VideoProcConfig::default(), Some(1.0), Some(2)).is_err());
        assert_eq!(sample_indices(&meta, &VideoProcConfig::default(), None, Some(2)).unwrap(), vec![0, 2]);
    }

    #[test]
    fn timestamps_are_pair_midpoints() {
        let ts = timestamps(&[0, 13, 26, 40, 53], 24.0, 2);
        assert_eq!(ts.len(), 3);
        assert!((ts[0] - 13.0 / 48.0).abs() < 1e-12);
        assert!((ts[2] - 53.0 / 24.0).abs() < 1e-12);
    }

    #[test]
    fn resize_identity_and_constant() {
        let src: Vec<u8> = (0..(7 * 5 * 3)).map(|i| (i * 13 % 256) as u8).collect();
        assert_eq!(resize_u8_bicubic_aa(&src, 7, 5, 7, 5), src);
        // a constant image stays constant (normalised weights)
        let flat = vec![77u8; 40 * 30 * 3];
        let out = resize_u8_bicubic_aa(&flat, 40, 30, 17, 11);
        assert!(out.iter().all(|&v| v == 77), "{:?}", &out[..12]);
        let out = resize_u8_bicubic_aa(&flat, 40, 30, 96, 64);
        assert!(out.iter().all(|&v| v == 77));
    }

    #[test]
    fn smart_resize_video_matches_upstream_examples() {
        // 640x360, 10 frames: 352x640 (HF: pixel_values_videos 4400 rows, 5 pairs)
        assert_eq!(smart_resize_video(10, 360, 640, 2, 32, 4096, 25_165_824).unwrap(), (352, 640));
        let cfg = VideoProcConfig::default();
        assert_eq!(target_size(&cfg, 10, 360, 640).unwrap(), (352, 640));
        // the per-frame cap: 1080p, 10 frames -> at most 768 tokens per frame
        let (h, w) = target_size(&cfg, 10, 1080, 1920).unwrap();
        assert!((h as u64 / 32) * (w as u64 / 32) <= 768, "{h}x{w}");
    }
}
