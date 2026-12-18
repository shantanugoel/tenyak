//! The seam between an image's bytes and what the engine's vision tower wants.
//!
//! The engine's [`ImageInput`] is *already processed*: one row per patch, each
//! holding `in_channels * temporal_patch_size * patch_size * patch_size` values
//! in `(channel, temporal, patch_h, patch_w)` order, plus the `(t, h, w)` patch
//! grid.  Turning image bytes into that (decode, resize, normalise, patchify)
//! is the image processor's job: [`QwenImageProcessor`] does it with
//! `tenyak_engine::imageproc`, bit-exact with HF's processor.
//!
//! The contract between the server and the processor:
//!
//! ```text
//!   image bytes ──▶ ImageProcessor::process ──▶ ImageInput { pixel_values, grid }
//!                                                 │
//!   prompt tokens ──▶ expand_image_placeholders ──┴──▶ Scheduler::submit_with
//! ```
//!
//! An implementation only has to provide [`ImageProcessor::process`].  The
//! server does the rest: it decodes the base64 data URL, calls the processor,
//! expands the prompt's single `<|image_pad|>` placeholder into one placeholder
//! per merged patch token, and passes the images to the scheduler in prompt
//! order.
//!
//! Without `--vision` the server uses [`NoImageProcessor`], which refuses with
//! a message that says exactly what is missing; the server answers 501.
//!
//! ## Why the placeholder expansion lives here and not in the processor
//!
//! The count depends on the image's grid, so it is only known after processing;
//! and a mistake in it is caught by the engine, which rejects a call whose
//! placeholder count does not match the merged token count.  So a processor
//! cannot silently mis-splice an image.

use std::fmt;
use std::path::Path;

use tenyak_engine::runner::ImageInput;
use tenyak_engine::imageproc::{decode_image, process_rgb, ImageProcConfig};
use tenyak_engine::arch::inkling2::imageproc_inkling2::{
    decode_image as decode_inkling2_image, process_rgb as process_inkling2_rgb,
    ImageProcessor as ArchImageProcessor, Inkling2ImageProcConfig,
};
use tenyak_engine::vision::Grid;

/// One image as the client sent it.
#[derive(Clone, Debug)]
pub struct ImageRequest {
    /// The raw file bytes (PNG, JPEG, …), already base64-decoded.
    pub bytes: Vec<u8>,
    /// The media type from the data URL, when there was one (`image/png`).
    pub mime: Option<String>,
}

/// Why an image could not be turned into an [`ImageInput`].
#[derive(Debug)]
pub enum ImageError {
    /// The server was built without an image processor.
    NotConfigured,
    /// The bytes are not an image this build can read.
    Unsupported(String),
    /// The processor itself failed.
    Failed(String),
}

impl fmt::Display for ImageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ImageError::NotConfigured => write!(
                f,
                "no image processor is configured: this server was built without one, \
                 so image_url content parts cannot be served.  Text-only requests work."
            ),
            ImageError::Unsupported(what) => write!(f, "unsupported image: {what}"),
            ImageError::Failed(what) => write!(f, "image processing failed: {what}"),
        }
    }
}

impl std::error::Error for ImageError {}

/// Turns image bytes into the engine's pre-processed input.
///
/// Implementations must be `Send + Sync`: the server calls them from HTTP
/// threads, before a request is handed to the engine thread.
pub trait ImageProcessor: Send + Sync {
    fn process(&self, image: &ImageRequest) -> Result<ImageInput, ImageError>;

    /// Whether this processor can serve images at all, so a request can be
    /// refused before its media is fetched.
    fn enabled(&self) -> bool {
        true
    }
}

/// The default processor: refuses, with a message that names the gap.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoImageProcessor;

impl ImageProcessor for NoImageProcessor {
    fn process(&self, _image: &ImageRequest) -> Result<ImageInput, ImageError> {
        Err(ImageError::NotConfigured)
    }

    fn enabled(&self) -> bool {
        false
    }
}

/// A processor built from a function, so an implementation can be dropped in
/// without a new type.
pub struct FnImageProcessor<F>(pub F)
where
    F: Fn(&ImageRequest) -> Result<ImageInput, ImageError> + Send + Sync;

impl<F> ImageProcessor for FnImageProcessor<F>
where
    F: Fn(&ImageRequest) -> Result<ImageInput, ImageError> + Send + Sync,
{
    fn process(&self, image: &ImageRequest) -> Result<ImageInput, ImageError> {
        (self.0)(image)
    }
}

fn json_triple(v: &serde_json::Value, k: &str) -> Option<[f32; 3]> {
    let a = v.get(k)?.as_array()?;
    if a.len() != 3 {
        return None;
    }
    Some([a[0].as_f64()? as f32, a[1].as_f64()? as f32, a[2].as_f64()? as f32])
}

/// The checkpoint's own processor: decode (PNG, or JPEG with its EXIF
/// orientation applied, both bit-exact with PIL), `smart_resize`, bicubic resize,
/// normalise and patchify, bit-exact with HF `Qwen2VLImageProcessorPil`
/// (see `tenyak_engine::imageproc`).
///
/// The configuration comes from the checkpoint's `preprocessor_config.json`,
/// with one change: `max_pixels` is lowered to what the vision tower was
/// allocated for (`--vision-max-patches` × `patch_size²`), the same knob as
/// HF's `size={"longest_edge": ...}`.  A larger image is scaled down to fit
/// rather than refused; a smaller one is processed exactly as upstream does.
#[derive(Debug, Clone, Copy)]
pub struct QwenImageProcessor {
    pub cfg: ImageProcConfig,
}

impl QwenImageProcessor {
    /// Read `<dir>/preprocessor_config.json` (the defaults when it is
    /// missing) and cap `max_pixels` at `max_patches` patches.
    pub fn from_model_dir(dir: &Path, max_patches: usize) -> Result<Self, String> {
        let mut cfg = ImageProcConfig::default();
        let path = dir.join("preprocessor_config.json");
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
            if let Some(x) = size.and_then(|s| s.get("shortest_edge")).and_then(|x| x.as_u64()).or(u("min_pixels")) {
                cfg.min_pixels = x;
            }
            if let Some(x) = size.and_then(|s| s.get("longest_edge")).and_then(|x| x.as_u64()).or(u("max_pixels")) {
                cfg.max_pixels = x;
            }
            if let Some(m) = json_triple(&v, "image_mean") {
                cfg.image_mean = m;
            }
            if let Some(s) = json_triple(&v, "image_std") {
                cfg.image_std = s;
            }
            if let Some(x) = v.get("rescale_factor").and_then(|x| x.as_f64()) {
                cfg.rescale_factor = x;
            }
        }
        let cap = max_patches as u64 * cfg.patch_size as u64 * cfg.patch_size as u64;
        cfg.max_pixels = cfg.max_pixels.min(cap);
        if cfg.max_pixels < cfg.min_pixels {
            return Err(format!(
                "the vision tower holds {max_patches} patches ({cap} pixels), fewer than the \
                 processor's minimum of {} pixels; raise --vision-max-patches",
                cfg.min_pixels
            ));
        }
        Ok(Self { cfg })
    }
}

/// What the bytes are, from their signature (the media type a client sends
/// is not trusted).
fn sniff(bytes: &[u8]) -> &'static str {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        "png"
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        "jpeg"
    } else if bytes.starts_with(b"GIF8") {
        "gif"
    } else if bytes.len() > 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        "webp"
    } else {
        "unknown"
    }
}

/// One image is decoded at a time: a decode at the pixel limit holds a few GB
/// of scratch, and the HTTP threads must not be able to stack them up next to
/// a 67 GB model.
static DECODE: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn decode_checked<T>(
    bytes: &[u8],
    decode: impl FnOnce(&[u8]) -> Result<T, String>,
) -> Result<T, ImageError> {
    let _one = DECODE.lock().unwrap_or_else(|e| e.into_inner());
    match sniff(bytes) {
        // PNG eXIf / JPEG EXIF orientation applied, as upstream's loaders do
        "png" | "jpeg" => decode(bytes).map_err(ImageError::Unsupported),
        "unknown" => Err(ImageError::Unsupported(
            "the bytes are neither PNG nor JPEG; send one of those".into(),
        )),
        other => Err(ImageError::Unsupported(format!(
            "{other} images are not supported; send PNG or JPEG"
        ))),
    }
}

impl ImageProcessor for QwenImageProcessor {
    fn process(&self, image: &ImageRequest) -> Result<ImageInput, ImageError> {
        let rgb = decode_checked(&image.bytes, decode_image)?;
        let (pixel_values, grid) = process_rgb(&rgb, &self.cfg).map_err(ImageError::Failed)?;
        Ok(ImageInput { pixel_values, grid })
    }
}

/// Inkling2 image processor matching Hugging Face `Inkling2ImageProcessor`.
#[derive(Debug, Clone, Copy)]
pub struct InklingImageProcessor {
    pub cfg: Inkling2ImageProcConfig,
}

impl InklingImageProcessor {
    /// Read `<dir>/processor_config.json` / `<dir>/preprocessor_config.json`
    /// (plus `config.json` `vision_config` defaults) into an
    /// [`Inkling2ImageProcConfig`] and cap `max_tokens` at `max_patches`
    /// native patches converted to merged adapter tokens.
    pub fn from_model_dir(dir: &Path, max_patches: usize) -> Result<Self, String> {
        let mut cfg = Inkling2ImageProcConfig::default();
        let cfg_path = dir.join("config.json");
        if let Ok(text) = std::fs::read_to_string(&cfg_path) {
            let root: serde_json::Value =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", cfg_path.display()))?;
            if let Some(vis) = root.get("vision_config") {
                if let Some(x) = vis.get("native_patch_size").and_then(|x| x.as_u64()) {
                    cfg.native_patch_size = x as u32;
                }
                if let Some(x) = vis
                    .get("adapter_merge_size")
                    .or_else(|| vis.get("merge_size"))
                    .and_then(|x| x.as_u64())
                {
                    cfg.adapter_merge_size = x as u32;
                }
            }
        }
        for file in ["preprocessor_config.json", "processor_config.json"] {
            let path = dir.join(file);
            let Ok(text) = std::fs::read_to_string(&path) else {
                continue;
            };
            let root: serde_json::Value =
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
            let v = root.get("image_processor").unwrap_or(&root);
            let u = |k: &str| v.get(k).and_then(|x| x.as_u64());
            if let Some(x) = u("adapter_merge_size").or_else(|| u("merge_size")) {
                cfg.adapter_merge_size = x as u32;
            }
            if let Some(x) = u("native_patch_size").or_else(|| u("patch_size")) {
                cfg.native_patch_size = x as u32;
            }
            let size_h = v
                .get("size")
                .and_then(|s| s.get("height"))
                .and_then(|x| x.as_u64());
            let size_w = v
                .get("size")
                .and_then(|s| s.get("width"))
                .and_then(|x| x.as_u64());
            let size_patch = match (size_h, size_w) {
                (Some(h), Some(w)) => {
                    if h != w {
                        return Err(format!(
                            "{}: non-square size {h}x{w} is not supported",
                            path.display()
                        ));
                    }
                    Some(h)
                }
                (Some(h), None) => Some(h),
                (None, Some(w)) => Some(w),
                (None, None) => None,
            };
            if let Some(eff) = size_patch {
                if eff == 0 {
                    return Err(format!("{}: size must be > 0", path.display()));
                }
                let merge = cfg.adapter_merge_size.max(1) as u64;
                if eff.is_multiple_of(merge) {
                    cfg.native_patch_size = (eff / merge) as u32;
                } else {
                    cfg.native_patch_size = eff as u32;
                    cfg.adapter_merge_size = 1;
                }
            }
            if let Some(m) = json_triple(v, "image_mean") {
                cfg.image_mean = m;
            }
            if let Some(s) = json_triple(v, "image_std") {
                cfg.image_std = s;
            }
            if let Some(x) = v.get("rescale_factor").and_then(|x| x.as_f64()) {
                cfg.rescale_factor = x;
            }
            if let Some(x) = v.get("pad_value").and_then(|x| x.as_f64()) {
                cfg.pad_value = x as f32;
            }
        }
        if max_patches > 0 {
            let merge = cfg.adapter_merge_size.max(1) as usize;
            let max_tokens = max_patches / (merge * merge);
            if max_tokens == 0 {
                return Err(format!(
                    "the vision tower holds {max_patches} patches, fewer than one \
                     {merge}x{merge} merged token; raise --vision-max-patches"
                ));
            }
            cfg.max_tokens = Some(max_tokens);
        }
        Ok(Self { cfg })
    }
}

impl ImageProcessor for InklingImageProcessor {
    fn process(&self, image: &ImageRequest) -> Result<ImageInput, ImageError> {
        let rgb = decode_checked(&image.bytes, decode_inkling2_image)?;
        let (pixel_values, grid) =
            process_inkling2_rgb(&rgb, &self.cfg).map_err(ImageError::Failed)?;
        Ok(ImageInput { pixel_values, grid })
    }
}

impl ImageProcessor for ArchImageProcessor {
    fn process(&self, image: &ImageRequest) -> Result<ImageInput, ImageError> {
        match self {
            ArchImageProcessor::Qwen4(cfg) => QwenImageProcessor { cfg: *cfg }.process(image),
            ArchImageProcessor::Inkling2(cfg) => InklingImageProcessor { cfg: *cfg }.process(image),
        }
    }
}

/// How many placeholder tokens an image expands to: `t * h * w / merge²`.
///
/// Mirrors `TowerConfig::merged_per_image`; the engine re-derives it and
/// rejects a mismatch, so this cannot drift silently.
pub fn placeholders_for(grid: Grid, spatial_merge_size: usize) -> usize {
    let merge = spatial_merge_size.max(1);
    (grid[0] as usize * grid[1] as usize * grid[2] as usize) / (merge * merge)
}

/// Expand every run of `image_token` in `tokens` into `n_i` placeholders, where
/// `n_i` is the merged token count of the `i`-th image.
///
/// The chat template renders one `image_url` content part as
/// `<|vision_start|><|image_pad|><|vision_end|>`, i.e. **one** placeholder; the
/// engine wants one per merged patch token.  Runs are matched to images in
/// order, which is the same order the engine splices them in.
pub fn expand_image_placeholders(
    tokens: &[u32],
    image_token: u32,
    counts: &[usize],
) -> Result<Vec<u32>, String> {
    if counts.is_empty() {
        return Ok(tokens.to_vec());
    }
    let mut out = Vec::with_capacity(tokens.len() + counts.iter().sum::<usize>());
    let mut next = 0usize;
    let mut i = 0usize;
    while i < tokens.len() {
        if tokens[i] != image_token {
            out.push(tokens[i]);
            i += 1;
            continue;
        }
        // A whole run of placeholders becomes one image's worth of them.
        let start = i;
        while i < tokens.len() && tokens[i] == image_token {
            i += 1;
        }
        let Some(&n) = counts.get(next) else {
            return Err(format!(
                "the prompt has more image placeholders than the {} images attached",
                counts.len()
            ));
        };
        next += 1;
        let _ = start;
        out.extend(std::iter::repeat_n(image_token, n));
    }
    if next != counts.len() {
        return Err(format!(
            "the prompt has {next} image placeholder runs but {} images were attached",
            counts.len()
        ));
    }
    Ok(out)
}

/// Decode a `data:` URL into its media type and bytes.
///
/// Only base64 payloads are accepted; a percent-encoded `data:` URL and a
/// remote `http(s)` URL are refused with a message that says what to do
/// instead.  This server does not fetch anything.
pub fn decode_data_url(url: &str) -> Result<ImageRequest, String> {
    let Some(rest) = url.strip_prefix("data:") else {
        return Err(
            "image_url must be a base64 data URL (`data:image/png;base64,...`); \
             this server does not fetch remote images"
                .into(),
        );
    };
    let (meta, payload) = match rest.split_once(',') {
        Some(v) => v,
        None => return Err("malformed data URL: no comma after the media type".into()),
    };
    let mut mime = None;
    let mut base64 = false;
    for part in meta.split(';') {
        if part.eq_ignore_ascii_case("base64") {
            base64 = true;
        } else if !part.is_empty() && mime.is_none() {
            mime = Some(part.to_string());
        }
    }
    if !base64 {
        return Err("only base64 data URLs are supported (`;base64,`)".into());
    }
    let bytes = base64_decode(payload)?;
    Ok(ImageRequest { bytes, mime })
}

/// Standard base64 with optional padding and ignored whitespace.
pub fn base64_decode(s: &str) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(s.len() / 4 * 3 + 3);
    let mut acc: u32 = 0;
    let mut bits = 0u32;
    let mut pad = 0usize;
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => {
                pad += 1;
                continue;
            }
            b'\n' | b'\r' | b' ' | b'\t' => continue,
            _ => return Err(format!("invalid base64 byte {c:#x}")),
        };
        if pad > 0 {
            return Err("base64 data after padding".into());
        }
        acc = (acc << 6) | v as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
            acc &= (1 << bits) - 1;
        }
    }
    if pad > 2 {
        return Err("too much base64 padding".into());
    }
    // Six leftover bits means a single data character with nothing to decode:
    // that is a truncated group, not an empty one.
    if bits == 6 {
        return Err("truncated base64".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_decodes_the_standard_alphabet() {
        assert_eq!(base64_decode("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(base64_decode("aGVsbG8h").unwrap(), b"hello!");
        assert_eq!(base64_decode("").unwrap(), b"");
        assert_eq!(base64_decode("IQ==").unwrap(), b"!");
        assert_eq!(base64_decode("I Q==").unwrap(), b"!");
        assert!(base64_decode("!!!!").is_err());
        assert!(base64_decode("a").is_err());
        assert!(base64_decode("a==").is_err());
        assert_eq!(base64_decode("aGk").unwrap(), b"hi");
    }

    #[test]
    fn data_urls_are_parsed() {
        let r = decode_data_url("data:image/png;base64,aGVsbG8=").unwrap();
        assert_eq!(r.mime.as_deref(), Some("image/png"));
        assert_eq!(r.bytes, b"hello");
        assert!(decode_data_url("https://example.com/a.png").is_err());
        assert!(decode_data_url("data:image/png,hello").is_err());
        assert!(decode_data_url("data:image/png;base64").is_err());
    }

    #[test]
    fn placeholder_expansion_matches_the_images() {
        // <|vision_start|> <|image_pad|> <|vision_end|> hello
        let tokens = vec![4u32, 2, 5, 7, 8];
        let out = expand_image_placeholders(&tokens, 2, &[6]).unwrap();
        assert_eq!(out, vec![4, 2, 2, 2, 2, 2, 2, 5, 7, 8]);
        // two images
        let tokens = vec![2u32, 9, 2];
        let out = expand_image_placeholders(&tokens, 2, &[2, 3]).unwrap();
        assert_eq!(out, vec![2, 2, 9, 2, 2, 2]);
        // a mismatch is an error, not a silent mis-splice
        assert!(expand_image_placeholders(&tokens, 2, &[2]).is_err());
        assert!(expand_image_placeholders(&tokens, 2, &[2, 3, 4]).is_err());
        // no images: unchanged
        assert_eq!(expand_image_placeholders(&tokens, 2, &[]).unwrap(), tokens);
    }

    #[test]
    fn placeholder_count_is_the_merged_token_count() {
        // 1200 patches at merge 2 -> 300 tokens
        assert_eq!(placeholders_for([2, 30, 20], 2), 300);
        assert_eq!(placeholders_for([1, 4, 4], 2), 4);
        assert_eq!(placeholders_for([1, 3, 3], 2), 2);
    }

    #[test]
    fn the_default_processor_refuses_clearly() {
        let err = NoImageProcessor
            .process(&ImageRequest {
                bytes: vec![1, 2, 3],
                mime: Some("image/png".into()),
            })
            .unwrap_err();
        assert!(matches!(err, ImageError::NotConfigured));
        let msg = err.to_string();
        assert!(msg.contains("no image processor is configured"), "{msg}");
    }

    #[test]
    fn the_qwen_processor_reads_the_config_and_caps_at_the_tower() {
        let dir = std::env::temp_dir().join(format!("tenyak-imgproc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("preprocessor_config.json"),
            r#"{"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16,
               "temporal_patch_size": 2, "merge_size": 2, "image_mean": [0.5, 0.5, 0.5],
               "image_std": [0.25, 0.5, 0.5]}"#,
        )
        .unwrap();
        let p = QwenImageProcessor::from_model_dir(&dir, 4096).unwrap();
        assert_eq!(p.cfg.max_pixels, 4096 * 256);
        assert_eq!(p.cfg.min_pixels, 65536);
        assert_eq!(p.cfg.image_std, [0.25, 0.5, 0.5]);
        // a tower smaller than the processor's minimum is a configuration error
        assert!(QwenImageProcessor::from_model_dir(&dir, 100).is_err());
        std::fs::remove_dir_all(&dir).ok();
        // no config file: the defaults, capped
        let p = QwenImageProcessor::from_model_dir(Path::new("/nonexistent"), 8192).unwrap();
        assert_eq!(p.cfg.max_pixels, 8192 * 256);
    }

    #[test]
    fn the_qwen_processor_refuses_what_it_cannot_decode() {
        let p = QwenImageProcessor::from_model_dir(Path::new("/nonexistent"), 4096).unwrap();
        let req = |b: &[u8]| ImageRequest { bytes: b.to_vec(), mime: None };
        assert!(matches!(p.process(&req(b"hello")), Err(ImageError::Unsupported(_))));
        assert!(matches!(p.process(&req(b"GIF89a....")), Err(ImageError::Unsupported(_))));
        // a JPEG signature with nothing after it
        assert!(matches!(p.process(&req(&[0xFF, 0xD8, 0xFF, 0xE0])), Err(ImageError::Unsupported(_))));
        // a PNG signature with a broken body
        assert!(p.process(&req(b"\x89PNG\r\n\x1a\n\0\0")).is_err());
    }

    #[test]
    fn the_inkling_processor_reads_processor_config_and_caps_tokens() {
        let dir = std::env::temp_dir().join(format!("tenyak-inkling-imgproc-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("processor_config.json"),
            r#"{
                "image_processor": {
                    "image_mean": [0.25, 0.5, 0.75],
                    "image_std": [0.5, 0.25, 0.5],
                    "rescale_factor": 0.005,
                    "size": {"height": 48, "width": 48}
                }
            }"#,
        )
        .unwrap();
        let p = InklingImageProcessor::from_model_dir(&dir, 4096).unwrap();
        assert_eq!(p.cfg.patch_size(), 48);
        assert_eq!(p.cfg.native_patch_size, 24);
        assert_eq!(p.cfg.adapter_merge_size, 2);
        assert_eq!(p.cfg.image_mean, [0.25, 0.5, 0.75]);
        assert_eq!(p.cfg.image_std, [0.5, 0.25, 0.5]);
        assert_eq!(p.cfg.rescale_factor, 0.005);
        assert_eq!(p.cfg.max_tokens, Some(1024));
        assert!(InklingImageProcessor::from_model_dir(&dir, 2).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }
}
