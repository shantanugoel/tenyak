//! The seam between an image's bytes and what the engine's vision tower wants.
//!
//! The engine's [`ImageInput`] is *already processed*: one row per patch, each
//! holding `in_channels * temporal_patch_size * patch_size * patch_size` values
//! in `(channel, temporal, patch_h, patch_w)` order, plus the `(t, h, w)` patch
//! grid.  Turning a PNG or a JPEG into that — resize, normalise, patchify — is
//! the image processor's job, and it is **not implemented here**.
//!
//! What this module fixes is the contract, so the processor can drop in without
//! anything else moving:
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
//! The default is [`NoImageProcessor`], which refuses with a message that says
//! exactly what is missing.  The server answers 501 in that case.
//!
//! ## Why the placeholder expansion lives here and not in the processor
//!
//! The count depends on the image's grid, so it is only known after processing;
//! and a mistake in it is caught by the engine, which rejects a call whose
//! placeholder count does not match the merged token count.  So a processor
//! cannot silently mis-splice an image.

use std::fmt;

use tenyak_engine::forward::ImageInput;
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
}

/// The default processor: refuses, with a message that names the gap.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoImageProcessor;

impl ImageProcessor for NoImageProcessor {
    fn process(&self, _image: &ImageRequest) -> Result<ImageInput, ImageError> {
        Err(ImageError::NotConfigured)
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
        out.extend(std::iter::repeat(image_token).take(n));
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
}
