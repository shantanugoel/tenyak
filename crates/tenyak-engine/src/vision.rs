//! The Qwen4-MoE **vision tower**: patch embed, position-embed resampling, the
//! 27 transformer blocks and the patch merger.
//!
//! This is the `model.visual.*` half of `Qwen/Qwen4-35B-A3B`.  The text tower
//! is in [`crate::forward`]; this module is deliberately independent of it, so
//! it can be loaded and verified on its own (see `bin/visioncheck.rs`).
//!
//! # The pipeline
//!
//! ```text
//! pixel_values [P, 1536]  +  grid_thw [(t, h, w)]
//!   -> patch_embed   Conv3d(3 -> 1152, kernel (2,16,16), stride (2,16,16))
//!   -> + pos_embed   learned 48x48 grid, bilinearly resampled to (h, w)
//!   -> 27 x { LayerNorm -> qkv -> axial RoPE -> segment attention -> proj
//!             -> + residual
//!             -> LayerNorm -> fc1 -> gelu_pytorch_tanh -> fc2 -> + residual }
//!   -> merger        LayerNorm(1152) -> reshape [P/4, 4608]
//!                    -> fc1 -> nn.GELU() (exact) -> fc2 -> [P/4, 2048]
//! ```
//!
//! # What the reference does that is easy to get wrong
//!
//! * **`pos_embed` is a resampled grid, not a lookup.**  The learned table is
//!   `(48, 48)`; upstream bilinearly resamples it to each image's patch grid
//!   with `align_corners=True` and sums the four neighbours weighted by the
//!   bilinear hat weights ([`get_vision_interpolation_indices_and_weights`]).
//!   The host computes the four taps and their weights; the kernel does the
//!   gather and the weighted sum.
//! * **The patch order is merge-block-major.**  Patches are laid out
//!   `block_row, block_col, in_row, in_col` over the `2x2` spatial-merge
//!   blocks ([`get_vision_position_ids`]), *not* raster order.  The merger
//!   relies on this: it reshapes `[P, 1152]` to `[P/4, 4608]`, i.e. four
//!   consecutive patches form one merged token.
//! * **Attention is non-causal and full within one temporal frame.**  The
//!   segments are `cu_seqlens = repeat_interleave(h*w, t)`, so every patch of a
//!   frame sees every other patch of that frame and frames never see each
//!   other.  There is no window attention in this config.
//! * **RoPE is axial 2-D.**  `spatial_dim = head_dim // 2 = 36`, the frequency
//!   vector is `1 / theta^(2i/36)` for `i < 18`, and the per-token table is
//!   `[h-freqs, w-freqs, h-freqs, w-freqs]` (the frequency vector
//!   concatenated with itself).  It is applied to q and k in fp32 and cast
//!   back to bf16.
//! * **The merger's norm is *pre*-shuffle.**  `use_postshuffle_norm=False`, so
//!   the LayerNorm runs over `hidden_size = 1152` and only then is the tensor
//!   reshaped to `1152 * 2^2 = 4608`.
//! * **Two different GELUs.**  The MLP uses `gelu_pytorch_tanh`
//!   (`ACT2FN[hidden_act]`), the merger uses plain `nn.GELU()`, which is the
//!   exact erf form.
//! * **There is no deepstack.**  `deepstack_visual_indexes` is empty and the
//!   installed `transformers` does not reference it at all, so the tower's
//!   output is just the merged patch embeddings.
//!
//! # Integration with the text tower
//!
//! The tower's output is the merged image embeddings, row-major
//! `[n_tokens, out_hidden_size]` with `out_hidden_size == 2048`, which is also
//! the text model's hidden size — so they can be written straight into the
//! text tower's `inputs_embeds`.
//!
//! `src/forward.rs` (owned by the MTP worker, **not** touched here) has to do
//! three things; the vision side of each is already implemented:
//!
//! 1. **Produce the inputs.**  Run the image processor
//!    (`Qwen4VLProcessor` / `AutoImageProcessor`) on the decoded image to get
//!    `pixel_values` (`[P, 1536]` fp32, one row per patch) and `image_grid_thw`
//!    (`[n, 3]` int, `(t, h, w)` in patch units).  The engine does **not**
//!    implement the processor — it is a Python/CPU-side step.
//! 2. **Encode.**  `VisionTower::encode(stream, &pixel_values, &grid)` returns
//!    the embeddings on the host, or
//!    `VisionTower::encode_into(stream, &pixel_values, &grid, &mut buf)`
//!    writes them as bf16 into a device buffer (no host round-trip).
//!    The tower owns its own cuBLASLt handle and workspace; it uses the
//!    caller's stream, so no extra synchronisation is needed.
//! 3. **Splice.**  After `embed_tokens(input_ids)` has produced the
//!    `[T, 2048]` embedding matrix and *before* the first decoder layer,
//!    overwrite the rows whose token id is `image_token_id` (248056) with the
//!    image embeddings, in image order:
//!
//! ```text
//! inputs_embeds = embed_tokens(input_ids)                  # [T, 2048]
//! inputs_embeds[image_token_positions] = image_embeddings  # [n_img_tokens, 2048]
//! ```
//!
//!    [`splice_image_embeddings`] does that overwrite for a row-major
//!    `[seq, hidden]` host buffer; [`splice_image_embeddings_device`] does it
//!    for the text tower's device-side bf16 embedding matrix, which is the
//!    path `forward.rs` should take (no host round-trip).
//!
//!    In `forward_impl` the splice belongs between `ops::gather_rows` (which
//!    fills `ws.emb`, the `[T, 2048]` embedding matrix) and
//!    `ops::repeat_streams` (which expands it into `ws.hidden`).
//!
//! The number of merged tokens per image is
//! `t * h * w / spatial_merge_size^2` (300 for the 640x480 golden image), and
//! it must match the number of `image_token_id` placeholders the prompt
//! carries for that image.

use std::cell::RefCell;
use std::os::raw::c_void;
use std::rc::Rc;
use std::sync::Arc;

use tenyak_cuda::bufspec::{
    check_drift, observe_device, BufAllocError, BufCursor, BufObservation, BufRow, BufTable,
};
use tenyak_cuda::{
    bf16_to_f32, f32_to_bf16, ops, vision as vk, DeviceBuf, Lt, Stream, MEMCPY_DEVICE_TO_DEVICE,
};
use tenyak_model::{Dtype, ModelStore, VisionConfig};

/// One image's grid in patch units: `(t, h, w)`.
///
/// `h` and `w` are patch counts (pixels / `patch_size`), `t` is the number of
/// temporal frames.
pub type Grid = [u32; 3];

/// The tower's configuration, derived from the model's `vision_config`.
#[derive(Debug, Clone)]
pub struct TowerConfig {
    pub depth: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    /// `hidden_size / num_heads` (72 for this model).
    pub head_dim: usize,
    pub patch_size: usize,
    pub spatial_merge_size: usize,
    pub temporal_patch_size: usize,
    pub out_hidden_size: usize,
    pub in_channels: usize,
    /// Side of the learned position grid (`sqrt(num_position_embeddings)`).
    pub num_grid_per_side: usize,
    pub num_position_embeddings: usize,
    pub rope_theta: f64,
    /// The MLP's activation; only `gelu_pytorch_tanh` is implemented.
    pub hidden_act: String,
    /// LayerNorm epsilon (1e-6 upstream).
    pub norm_eps: f32,
}

impl TowerConfig {
    pub fn from_config(cfg: &VisionConfig) -> Result<Self, String> {
        let hidden = cfg.hidden_size;
        let heads = cfg.num_heads;
        if !hidden.is_multiple_of(heads) {
            return Err(format!("vision hidden_size {hidden} not divisible by {heads} heads"));
        }
        let head_dim = hidden / heads;
        if head_dim != 72 {
            // The attention kernel is compiled for this model's head dim.
            return Err(format!("vision head_dim {head_dim} != 72 (unsupported)"));
        }
        let npos = cfg.num_position_embeddings.unwrap_or(0);
        let side = (npos as f64).sqrt() as usize;
        if side * side != npos || side == 0 {
            return Err(format!(
                "vision num_position_embeddings {npos} is not a square grid"
            ));
        }
        let act = cfg.hidden_act.clone();
        if act != "gelu_pytorch_tanh" {
            return Err(format!("unsupported vision hidden_act {act:?}"));
        }
        let theta = cfg
            .rope_parameters
            .as_ref()
            .map(|r| r.rope_theta)
            .unwrap_or(10_000.0);
        Ok(Self {
            depth: cfg.depth,
            hidden_size: hidden,
            intermediate_size: cfg.intermediate_size,
            num_heads: heads,
            head_dim,
            patch_size: cfg.patch_size,
            spatial_merge_size: cfg.spatial_merge_size,
            temporal_patch_size: cfg.temporal_patch_size,
            out_hidden_size: cfg.out_hidden_size,
            in_channels: cfg.in_channels.unwrap_or(3),
            num_grid_per_side: side,
            num_position_embeddings: npos,
            rope_theta: theta,
            hidden_act: act,
            norm_eps: 1e-6,
        })
    }

    /// Elements of one patch: `in_channels * temporal * patch * patch`.
    pub fn patch_elems(&self) -> usize {
        self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size
    }

    /// Merged tokens per image: `t * h * w / merge^2`.
    pub fn merged_per_image(&self, g: &Grid) -> usize {
        (g[0] as usize * g[1] as usize * g[2] as usize) / (self.spatial_merge_size * self.spatial_merge_size)
    }
}

// ---------------------------------------------------------------- weights

#[derive(Debug, Clone, Copy)]
pub struct BlockWeights {
    pub norm1_w: usize,
    pub norm1_b: usize,
    pub norm2_w: usize,
    pub norm2_b: usize,
    pub qkv_w: usize,
    pub qkv_b: usize,
    pub proj_w: usize,
    pub proj_b: usize,
    pub fc1_w: usize,
    pub fc1_b: usize,
    pub fc2_w: usize,
    pub fc2_b: usize,
}

pub struct VisionWeights {
    pub patch_w: usize,
    pub patch_b: usize,
    pub pos_embed: usize,
    pub blocks: Vec<BlockWeights>,
    pub merger_norm_w: usize,
    pub merger_norm_b: usize,
    pub merger_fc1_w: usize,
    pub merger_fc1_b: usize,
    pub merger_fc2_w: usize,
    pub merger_fc2_b: usize,
}

impl VisionWeights {
    pub fn resolve(store: &Arc<ModelStore>, cfg: &TowerConfig) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let hd = cfg.head_dim;
        let nh = cfg.num_heads;
        let merged = h * cfg.spatial_merge_size * cfg.spatial_merge_size;

        let shaped = |name: &str, want: &[usize]| -> Result<usize, String> {
            let t = store.require(name)?;
            if t.dtype != Dtype::BF16 {
                return Err(format!(
                    "{name}: dtype {:?} is not supported (expected BF16)",
                    t.dtype
                ));
            }
            if t.shape != want {
                return Err(format!(
                    "{name}: shape {:?} does not match the expected {:?}",
                    t.shape, want
                ));
            }
            Ok(t.id)
        };

        let patch_w = shaped(
            "model.visual.patch_embed.proj.weight",
            &[h, cfg.in_channels, cfg.temporal_patch_size, cfg.patch_size, cfg.patch_size],
        )?;
        let patch_b = shaped("model.visual.patch_embed.proj.bias", &[h])?;
        let pos_embed = shaped(
            "model.visual.pos_embed.weight",
            &[cfg.num_position_embeddings, h],
        )?;

        let mut blocks = Vec::with_capacity(cfg.depth);
        for l in 0..cfg.depth {
            let p = format!("model.visual.blocks.{l}.");
            blocks.push(BlockWeights {
                norm1_w: shaped(&format!("{p}norm1.weight"), &[h])?,
                norm1_b: shaped(&format!("{p}norm1.bias"), &[h])?,
                norm2_w: shaped(&format!("{p}norm2.weight"), &[h])?,
                norm2_b: shaped(&format!("{p}norm2.bias"), &[h])?,
                qkv_w: shaped(&format!("{p}attn.qkv.weight"), &[3 * nh * hd, h])?,
                qkv_b: shaped(&format!("{p}attn.qkv.bias"), &[3 * nh * hd])?,
                proj_w: shaped(&format!("{p}attn.proj.weight"), &[h, h])?,
                proj_b: shaped(&format!("{p}attn.proj.bias"), &[h])?,
                fc1_w: shaped(&format!("{p}mlp.linear_fc1.weight"), &[inter, h])?,
                fc1_b: shaped(&format!("{p}mlp.linear_fc1.bias"), &[inter])?,
                fc2_w: shaped(&format!("{p}mlp.linear_fc2.weight"), &[h, inter])?,
                fc2_b: shaped(&format!("{p}mlp.linear_fc2.bias"), &[h])?,
            });
        }

        let merger_norm_w = shaped("model.visual.merger.norm.weight", &[h])?;
        let merger_norm_b = shaped("model.visual.merger.norm.bias", &[h])?;
        let merger_fc1_w = shaped("model.visual.merger.linear_fc1.weight", &[merged, merged])?;
        let merger_fc1_b = shaped("model.visual.merger.linear_fc1.bias", &[merged])?;
        let merger_fc2_w = shaped(
            "model.visual.merger.linear_fc2.weight",
            &[cfg.out_hidden_size, merged],
        )?;
        let merger_fc2_b = shaped(
            "model.visual.merger.linear_fc2.bias",
            &[cfg.out_hidden_size],
        )?;

        Ok(Self {
            patch_w,
            patch_b,
            pos_embed,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1_w,
            merger_fc1_b,
            merger_fc2_w,
            merger_fc2_b,
        })
    }
}

// -------------------------------------------------------------- geometry

/// The host-side tables the tower needs for one call: the position ids, the
/// position-embed interpolation taps and the attention segment boundaries.
struct Geometry {
    patches: usize,
    /// `(h, w)` position id per patch, in patch order.
    positions: Vec<(i32, i32)>,
    /// Four tap indices into the flat position table per patch.
    interp_idx: Vec<i32>,
    /// Four tap weights per patch.
    interp_w: Vec<f32>,
    /// Attention segment boundaries (one segment per temporal frame).
    cu_seqlens: Vec<i32>,
    merged: usize,
    merged_per_image: Vec<usize>,
}

/// Bilinear taps into a `side x side` source table for one target index.
///
/// This is upstream's `_interpolation_axis_taps_weights` with
/// `mode="bilinear"`, `align_corners=True`, `padding="border"`.
fn interp_taps(index: usize, size: usize, side: usize) -> ([usize; 2], [f32; 2]) {
    // src = index * (side - 1) / max(size - 1, 1)
    let src = index as f32 * (side as f32 - 1.0) / ((size as f32 - 1.0).max(1.0));
    let floor = src.floor();
    let base = floor as i64;
    let t0 = base.clamp(0, side as i64 - 1) as usize;
    let t1 = (base + 1).clamp(0, side as i64 - 1) as usize;
    let d0: f32 = (src - floor).abs();
    let d1: f32 = (src - floor - 1.0).abs();
    let w0: f32 = f32::max(1.0 - d0, 0.0);
    let w1: f32 = f32::max(1.0 - d1, 0.0);
    ([t0, t1], [w0, w1])
}

fn build_geometry(grid: &[Grid], merge: usize, side: usize) -> Result<Geometry, String> {
    if merge == 0 {
        return Err("spatial_merge_size must be > 0".to_string());
    }
    let mut positions: Vec<(i32, i32)> = Vec::new();
    let mut interp_idx: Vec<i32> = Vec::new();
    let mut interp_w: Vec<f32> = Vec::new();
    let mut cu_seqlens: Vec<i32> = vec![0];
    let mut merged_per_image = Vec::with_capacity(grid.len());
    let mut merged = 0usize;

    for g in grid {
        let (t, h, w) = (g[0] as usize, g[1] as usize, g[2] as usize);
        if h % merge != 0 || w % merge != 0 {
            return Err(format!(
                "grid ({t}, {h}, {w}) is not divisible by the merge size {merge}"
            ));
        }
        let blocks_h = h / merge;
        let blocks_w = w / merge;

        // position ids: block-major over the merge blocks (upstream's
        // `get_vision_position_ids`), repeated for every frame.
        for _frame in 0..t {
            for block_row in 0..blocks_h {
                for block_col in 0..blocks_w {
                    for in_row in 0..merge {
                        for in_col in 0..merge {
                            positions.push((
                                (block_row * merge + in_row) as i32,
                                (block_col * merge + in_col) as i32,
                            ));
                        }
                    }
                }
            }
        }

        // interpolation taps (upstream's
        // `get_vision_interpolation_indices_and_weights`).
        for _frame in 0..t {
            for within in 0..(h * w) {
                let in_col = within % merge;
                let in_row = (within / merge) % merge;
                let block_col = (within / (merge * merge)) % blocks_w;
                let block_row = within / (merge * merge * blocks_w);
                let row = block_row * merge + in_row;
                let col = block_col * merge + in_col;
                let (h_taps, h_w) = interp_taps(row, h, side);
                let (w_taps, w_w) = interp_taps(col, w, side);
                for a in 0..2 {
                    for b in 0..2 {
                        interp_idx.push((h_taps[a] * side + w_taps[b]) as i32);
                        interp_w.push(h_w[a] * w_w[b]);
                    }
                }
            }
        }

        // attention segments: one per temporal frame.
        for _frame in 0..t {
            let last = *cu_seqlens.last().unwrap();
            cu_seqlens.push(last + (h * w) as i32);
        }

        let m = t * h * w / (merge * merge);
        merged += m;
        merged_per_image.push(m);
    }

    Ok(Geometry {
        patches: positions.len(),
        positions,
        interp_idx,
        interp_w,
        cu_seqlens,
        merged,
        merged_per_image,
    })
}

/// The axial RoPE tables for a set of `(h, w)` positions.
///
/// Upstream's `Qwen4MoeVisionRotaryEmbedding`: `inv_freq` has
/// `head_dim/4 = 18` entries, the per-token table is
/// `[h-freqs, w-freqs, h-freqs, w-freqs]`.
fn rope_tables(cfg: &TowerConfig, positions: &[(i32, i32)]) -> (Vec<f32>, Vec<f32>) {
    let spatial_dim = cfg.head_dim / 2;
    let half = spatial_dim / 2;
    let theta = cfg.rope_theta;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| {
            let e = (2 * i) as f64 / spatial_dim as f64;
            (1.0 / theta.powf(e)) as f32
        })
        .collect();

    let d = cfg.head_dim;
    let mut cos = vec![0f32; positions.len() * d];
    let mut sin = vec![0f32; positions.len() * d];
    for (i, &(h, w)) in positions.iter().enumerate() {
        for j in 0..half {
            let (sh, ch) = (h as f32 * inv_freq[j]).sin_cos();
            let (sw, cw) = (w as f32 * inv_freq[j]).sin_cos();
            let o = i * d;
            cos[o + j] = ch;
            cos[o + half + j] = cw;
            cos[o + spatial_dim + j] = ch;
            cos[o + spatial_dim + half + j] = cw;
            sin[o + j] = sh;
            sin[o + half + j] = sw;
            sin[o + spatial_dim + j] = sh;
            sin[o + spatial_dim + half + j] = sw;
        }
    }
    (cos, sin)
}

/// `p + bytes`, as a device pointer.
pub(crate) unsafe fn at(p: *mut c_void, bytes: usize) -> *mut c_void {
    (p as *mut u8).add(bytes) as *mut c_void
}

/// Require one BF16 tensor with exactly the expected shape, returning its id.
pub(crate) fn require_bf16(
    store: &ModelStore,
    name: &str,
    want: &[usize],
) -> Result<usize, String> {
    let t = store.require(name)?;
    if t.dtype != Dtype::BF16 {
        return Err(format!(
            "{name}: dtype {:?} is not supported (expected BF16)",
            t.dtype
        ));
    }
    if t.shape != want {
        return Err(format!(
            "{name}: shape {:?} does not match expected {want:?}",
            t.shape
        ));
    }
    Ok(t.id)
}

// ------------------------------------------------------------- workspace

pub(crate) struct VisionWorkspace {
    /// `[P, patch_elems]` bf16 — the patchified pixels.
    pixel: DeviceBuf,
    /// `[P, hidden]` bf16 — the residual stream.
    hidden: DeviceBuf,
    /// `[P, hidden]` bf16 — scratch for the norms and the block outputs.
    normed: DeviceBuf,
    /// `[P, hidden]` bf16 — the resampled position embedding.
    pos: DeviceBuf,
    /// `[P, 3 * hidden]` bf16 — the qkv projection.
    qkv: DeviceBuf,
    /// `[P, 2 * hidden]` bf16 — q and k after the rotary embedding.
    qk: DeviceBuf,
    /// `[P, hidden]` bf16 — the attention output.
    attn: DeviceBuf,
    /// `[P, hidden]` bf16 — the attention projection output.
    proj: DeviceBuf,
    /// `[P, intermediate]` bf16.
    fc1: DeviceBuf,
    /// `[P, hidden]` bf16 — the MLP output.
    mlp: DeviceBuf,
    /// `[P, head_dim]` fp32 — the rotary cos table.
    cos: DeviceBuf,
    /// `[P, head_dim]` fp32 — the rotary sin table.
    sin: DeviceBuf,
    /// `[P, 4]` i32 — the position-embed tap indices.
    idx: DeviceBuf,
    /// `[P, 4]` fp32 — the position-embed tap weights.
    iw: DeviceBuf,
    /// `[segments + 1]` i32 — the attention segment boundaries.
    cu: DeviceBuf,
    /// `[P/4, merged]` bf16 — the merger's fc1 output.
    mfc1: DeviceBuf,
    /// `[P/4, out_hidden]` bf16 — the merged image embeddings.
    mout: DeviceBuf,
}

/// Every vision buffer is at least this long (the kernels address whole
/// 256-byte units).
const FLOOR: usize = 256;

/// Allocate the next device row, keeping the owner's error context.
pub(crate) fn alloc(cur: &mut BufCursor<'_>, name: &'static str, what: &str) -> Result<DeviceBuf, String> {
    cur.alloc_device(name, None).map_err(|e| match e {
        BufAllocError::Cuda { row, code } => {
            format!("alloc {what} ({} bytes): {code}", row.spec.bytes)
        }
        other => other.to_string(),
    })
}

impl VisionWorkspace {
    /// The rows [`Self::new`] allocates, in allocation order: `pixel` through
    /// `mout`, every one device memory with the 256-byte floor.  `cos` / `sin`
    /// are sized once for `max_patches`; `cu` starts at 4096 bytes and grows
    /// ([`grow_cu`]) when an image set needs more segment boundaries.
    pub(crate) fn specs(cfg: &TowerConfig, max_patches: usize) -> Vec<BufRow> {
        let p = max_patches.max(1);
        let h = cfg.hidden_size;
        let bf = |rows: usize, cols: usize| rows * cols * 2;
        let merged = p.div_ceil(cfg.spatial_merge_size.max(1) * cfg.spatial_merge_size.max(1)).max(1);
        let f = |bytes: usize| bytes.max(FLOOR);
        vec![
            BufRow::device("pixel", f(bf(p, cfg.patch_elems()))),
            BufRow::device("hidden", f(bf(p, h))),
            BufRow::device("normed", f(bf(p, h))),
            BufRow::device("pos", f(bf(p, h))),
            BufRow::device("qkv", f(bf(p, 3 * h))),
            BufRow::device("qk", f(bf(p, 2 * h))),
            BufRow::device("attn", f(bf(p, h))),
            BufRow::device("proj", f(bf(p, h))),
            BufRow::device("fc1", f(bf(p, cfg.intermediate_size))),
            BufRow::device("mlp", f(bf(p, h))),
            BufRow::device("cos", f(p * cfg.head_dim * 4)),
            BufRow::device("sin", f(p * cfg.head_dim * 4)),
            BufRow::device("idx", f(p * 4 * 4)),
            BufRow::device("iw", f(p * 4 * 4)),
            BufRow::device("cu", f(1024 * 4)),
            BufRow::device(
                "mfc1",
                f(bf(merged, h * cfg.spatial_merge_size * cfg.spatial_merge_size)),
            ),
            BufRow::device("mout", f(bf(merged, cfg.out_hidden_size))),
        ]
    }

    /// The live buffers in the order [`Self::specs`] asks for them.
    fn buffers(&self) -> Vec<(&'static str, &DeviceBuf)> {
        vec![
            ("pixel", &self.pixel),
            ("hidden", &self.hidden),
            ("normed", &self.normed),
            ("pos", &self.pos),
            ("qkv", &self.qkv),
            ("qk", &self.qk),
            ("attn", &self.attn),
            ("proj", &self.proj),
            ("fc1", &self.fc1),
            ("mlp", &self.mlp),
            ("cos", &self.cos),
            ("sin", &self.sin),
            ("idx", &self.idx),
            ("iw", &self.iw),
            ("cu", &self.cu),
            ("mfc1", &self.mfc1),
            ("mout", &self.mout),
        ]
    }

    fn new(cfg: &TowerConfig, max_patches: usize) -> Result<Self, String> {
        let table = BufTable::from_rows("vision workspace", Self::specs(cfg, max_patches));
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let ws = Self {
            pixel: alloc(&mut cur, "pixel", "vision pixel")?,
            hidden: alloc(&mut cur, "hidden", "vision hidden")?,
            normed: alloc(&mut cur, "normed", "vision normed")?,
            pos: alloc(&mut cur, "pos", "vision pos")?,
            qkv: alloc(&mut cur, "qkv", "vision qkv")?,
            qk: alloc(&mut cur, "qk", "vision qk")?,
            attn: alloc(&mut cur, "attn", "vision attn")?,
            proj: alloc(&mut cur, "proj", "vision proj")?,
            fc1: alloc(&mut cur, "fc1", "vision fc1")?,
            mlp: alloc(&mut cur, "mlp", "vision mlp")?,
            cos: alloc(&mut cur, "cos", "vision cos")?,
            sin: alloc(&mut cur, "sin", "vision sin")?,
            idx: alloc(&mut cur, "idx", "vision idx")?,
            iw: alloc(&mut cur, "iw", "vision iw")?,
            cu: alloc(&mut cur, "cu", "vision cu")?,
            mfc1: alloc(&mut cur, "mfc1", "vision mfc1")?,
            mout: alloc(&mut cur, "mout", "vision mout")?,
        };
        cur.finish().map_err(|e| e.to_string())?;
        // the observations come from the live buffers alone: a buffer the
        // table does not know about is drift, not a truncated zip
        check_drift("vision workspace", table.rows(), &ws.observations())
            .map_err(|e| e.to_string())?;
        Ok(ws)
    }

    /// The live buffers as `check_drift` observations, in the order
    /// [`Self::specs`] asks for them.
    fn observations(&self) -> Vec<BufObservation> {
        self.buffers()
            .into_iter()
            .map(|(name, buf)| observe_device(name, None, buf, None))
            .collect()
    }
}

/// The one row a grown `cu` is allocated from, with the 256-byte floor.
fn cu_specs(bytes: usize) -> BufTable {
    BufTable::from_rows("vision cu", [BufRow::device("cu", bytes.max(FLOOR))])
}

fn grow_cu(bytes: usize) -> Result<DeviceBuf, String> {
    let table = cu_specs(bytes);
    let mut cur = table.cursor().map_err(|e| e.to_string())?;
    let buf = alloc(&mut cur, "cu", "vision cu")?;
    cur.finish().map_err(|e| e.to_string())?;
    Ok(buf)
}

// --------------------------------------------------------------- output

/// The tower's output: the merged image embeddings.
#[derive(Debug, Clone)]
pub struct VisionOutput {
    /// Row-major `[n_tokens, out_hidden_size]`, fp32.
    pub tokens: Vec<f32>,
    /// How many merged tokens each image contributed.
    pub tokens_per_image: Vec<usize>,
    pub out_hidden_size: usize,
}

impl VisionOutput {
    pub fn rows(&self) -> usize {
        self.tokens.len() / self.out_hidden_size.max(1)
    }
}

/// Overwrite the embedding rows at `positions` with `image_embeds`.
///
/// `inputs_embeds` is row-major `[seq, hidden]`; `positions` are the token
/// positions that hold the image placeholder token, in order.  This is the
/// splice the text tower's `forward` has to do — see the module docs.
pub fn splice_image_embeddings(
    inputs_embeds: &mut [f32],
    positions: &[usize],
    image_embeds: &[f32],
    hidden: usize,
) -> Result<(), String> {
    let need = positions.len() * hidden;
    if image_embeds.len() < need {
        return Err(format!(
            "splice: need {need} embedding values, got {}",
            image_embeds.len()
        ));
    }
    for (i, &p) in positions.iter().enumerate() {
        if p * hidden + hidden > inputs_embeds.len() {
            return Err(format!("splice: position {p} is outside the embedding buffer"));
        }
        let dst = &mut inputs_embeds[p * hidden..p * hidden + hidden];
        let src = &image_embeds[i * hidden..(i + 1) * hidden];
        dst.copy_from_slice(src);
    }
    Ok(())
}

/// The device-side splice: copy the image embeddings into the rows of a
/// device-side `[seq, hidden]` bf16 embedding matrix.
///
/// `embeds` holds `positions.len() * hidden` bf16 values, row-major;
/// `dst` is the text tower's embedding buffer.  This is what `forward.rs`
/// calls after it has gathered the token embeddings.
pub fn splice_image_embeddings_device(
    stream: &Stream,
    embeds: &DeviceBuf,
    positions: &[usize],
    dst: &mut DeviceBuf,
    hidden: usize,
) -> Result<(), String> {
    let need = positions.len() * hidden * 2;
    if embeds.bytes() < need {
        return Err(format!(
            "splice: the image embeddings hold {} bytes, need {need}",
            embeds.bytes()
        ));
    }
    if positions.iter().any(|&p| (p + 1) * hidden * 2 > dst.bytes()) {
        let p = positions
            .iter()
            .find(|&&p| (p + 1) * hidden * 2 > dst.bytes())
            .copied()
            .unwrap();
        return Err(format!("splice: position {p} is outside the embedding buffer"));
    }
    unsafe { splice_image_embeddings_device_ptr(stream, embeds.as_ptr(), positions, dst.as_ptr(), hidden) }
}

/// The same splice over raw device pointers: `embeds` is the first of
/// `positions.len()` rows and `dst` is the `[seq, hidden]` bf16 matrix.
///
/// # Safety
/// Both pointers must be valid for the given row counts for the stream's
/// lifetime.
pub(crate) unsafe fn splice_image_embeddings_device_ptr(
    stream: &Stream,
    embeds: *const c_void,
    positions: &[usize],
    dst: *mut c_void,
    hidden: usize,
) -> Result<(), String> {
    for (i, &p) in positions.iter().enumerate() {
        let src = at(embeds as *mut c_void, i * hidden * 2);
        let out = at(dst, p * hidden * 2);
        tenyak_cuda::memcpy_async(out, src, hidden * 2, MEMCPY_DEVICE_TO_DEVICE, stream)
            .map_err(|e| format!("splice row {i}: {e}"))?;
    }
    Ok(())
}

// ---------------------------------------------------------------- tower

pub struct VisionTower {
    pub cfg: TowerConfig,
    pub weights: VisionWeights,
    pub store: Arc<ModelStore>,
    lt: Rc<Lt>,
    ws: VisionWorkspace,
    /// Verification only: download named intermediates.
    capture: bool,
    /// Verification only: blocks whose internals are captured.
    capture_blocks: Vec<usize>,
    captures: RefCell<Vec<(String, Vec<f32>)>>,
    /// Verification only: the reference's own residual stream, injected before
    /// each block (see [`VisionTower::set_injection`]).
    inject: Option<Vec<Vec<f32>>>,
    /// Verification only: the reference's residual stream before the merger.
    inject_merger: Option<Vec<f32>>,
    /// Verification only: a deliberately wrong weight id, used by the negative
    /// control to prove the per-stage check has teeth.  `(block, field, id)`.
    sabotage: Option<(usize, &'static str, usize)>,
    /// Diagnostics: microseconds spent in the host-side input preparation
    /// (geometry, f32->bf16 pixels, rotary tables, uploads) on the last call.
    pub prep_us: u128,
    /// Diagnostics: microseconds from the first kernel launch to the end of the
    /// last one, on the last call.
    pub gpu_us: u128,
    /// Verification only: which wrong activation to substitute into the MLP.
    /// `0` = none (the correct `gelu_pytorch_tanh`), `1` = the merger's exact
    /// erf GELU, `2` = SiLU.  See [`VisionTower::set_mlp_activation_override`].
    sabotage_gelu: u8,
    /// Which attention implementation to run (`tenyak_cuda::vision::variant`).
    /// Defaults to [`tenyak_cuda::vision::default_variant`]; benchmarks set it
    /// explicitly so one process can measure both.
    pub attn_variant: i32,
}

impl VisionTower {
    /// Resolve the weights and allocate the workspace for up to `max_patches`
    /// patches (one image of `h x w` patches needs `t * h * w`).
    pub fn new(
        store: &Arc<ModelStore>,
        cfg: &VisionConfig,
        max_patches: usize,
    ) -> Result<Self, String> {
        let _scope = tenyak_cuda::memledger::scope("vision workspace");
        let lt = Rc::new(Lt::new(64).ok_or("vision cuBLASLt init failed")?);
        Self::new_with_lt(store, cfg, max_patches, lt)
    }

    /// Like [`VisionTower::new`], sharing an existing cuBLASLt handle/workspace
    /// (e.g. `Engine.lt`) instead of allocating a second 64 MiB workspace.
    pub fn new_with_lt(
        store: &Arc<ModelStore>,
        cfg: &VisionConfig,
        max_patches: usize,
        lt: Rc<Lt>,
    ) -> Result<Self, String> {
        let tc = TowerConfig::from_config(cfg)?;
        let weights = VisionWeights::resolve(store, &tc)?;
        let ws = VisionWorkspace::new(&tc, max_patches)?;
        Ok(Self {
            cfg: tc,
            weights,
            store: store.clone(),
            lt,
            ws,
            capture: false,
            capture_blocks: Vec::new(),
            captures: RefCell::new(Vec::new()),
            inject: None,
            inject_merger: None,
            sabotage: None,
            sabotage_gelu: 0,
            attn_variant: vk::default_variant(),
            prep_us: 0,
            gpu_us: 0,
        })
    }

    /// Choose the attention implementation
    /// (`tenyak_cuda::vision::variant::FMA` or `variant::MMA`).
    pub fn set_attn_variant(&mut self, variant: i32) {
        self.attn_variant = variant;
    }

    /// Verification only: capture named intermediates.
    pub fn set_capture(&mut self, on: bool, blocks: &[usize]) {
        self.capture = on;
        self.capture_blocks = blocks.to_vec();
        if !on {
            self.captures.borrow_mut().clear();
        }
    }

    /// Verification only: replay the reference's residual stream.
    ///
    /// This is `forwardcheck`'s injected run, transposed to a tower with no
    /// discrete decisions.  `blocks[l]` is the reference's hidden state *before*
    /// block `l` (`blocks[0]` is the post-position-embedding stream), and
    /// `merger` is the reference's stream before the merger.  Each is uploaded
    /// as bf16 and replaces the engine's own value, so every stage downstream of
    /// it is computed from exactly the reference's input and its error is purely
    /// local.
    ///
    /// With no injection the tower runs free, and the difference between the two
    /// runs is a measurement of this engine's own sensitivity to its bf16
    /// rounding — the term the free run's bound needs.
    pub fn set_injection(&mut self, blocks: Option<Vec<Vec<f32>>>, merger: Option<Vec<f32>>) {
        self.inject = blocks;
        self.inject_merger = merger;
    }

    /// Verification only: make one block read a *wrong* weight tensor.
    ///
    /// `field` is one of `"norm1_w"`, `"norm1_b"`, `"norm2_w"`, `"norm2_b"`,
    /// `"qkv_w"`, `"qkv_b"`, `"proj_w"`, `"proj_b"`, `"fc1_w"`, `"fc1_b"`,
    /// `"fc2_w"`, `"fc2_b"`.  Used by the negative control.
    pub fn set_sabotage(&mut self, spec: Option<(usize, &'static str, usize)>) {
        self.sabotage = spec;
    }

    /// Verification only: substitute a different activation into the MLP.
    ///
    /// `None` restores the correct `gelu_pytorch_tanh`.  `Some(1)` uses the
    /// merger's exact `nn.GELU()` — a legitimate alternative that turns out to
    /// be numerically indistinguishable at bf16.  `Some(2)` uses SiLU, which is
    /// genuinely wrong.  Both exist only for `visioncheck`'s negative controls.
    pub fn set_mlp_activation_override(&mut self, which: Option<u8>) {
        self.sabotage_gelu = which.unwrap_or(0);
    }

    /// Resolve a block weight id, applying the negative control's sabotage.
    fn block_ptr(&self, l: usize, field: &str, id: usize) -> Result<*mut c_void, String> {
        if let Some((bl, bf, bid)) = self.sabotage {
            if bl == l && bf == field {
                return self.store.device_ptr(bid);
            }
        }
        self.store.device_ptr(id)
    }

    pub fn take_captures(&mut self) -> Vec<(String, Vec<f32>)> {
        std::mem::take(&mut *self.captures.borrow_mut())
    }

    fn cap(&self, stream: &Stream, name: &str, p: *mut c_void, n: usize) {
        if !self.capture {
            return;
        }
        stream.sync().expect("capture sync");
        let mut bits = vec![0u16; n];
        unsafe {
            let rc = tenyak_cuda::device_to_host(
                bits.as_mut_ptr() as *mut c_void,
                p as *const c_void,
                n * 2,
            );
            assert_eq!(rc, 0, "capture {name}");
        }
        self.captures
            .borrow_mut()
            .push((name.to_string(), bits.into_iter().map(bf16_to_f32).collect()));
    }

    /// Capture an fp32 tensor (the rotary tables).
    fn cap_f32(&self, stream: &Stream, name: &str, p: *mut c_void, n: usize) {
        if !self.capture {
            return;
        }
        stream.sync().expect("capture sync");
        let mut v = vec![0f32; n];
        unsafe {
            let rc = tenyak_cuda::device_to_host(
                v.as_mut_ptr() as *mut c_void,
                p as *const c_void,
                n * 4,
            );
            assert_eq!(rc, 0, "capture {name}");
        }
        self.captures.borrow_mut().push((name.to_string(), v));
    }

    /// Capture `rows x cols` bf16 with a row stride of `row_bytes`.
    ///
    /// The q / k / v slices live inside the packed `qkv` / `qk` buffers, so
    /// they are **not** contiguous: one row of a slice is `cols` elements but
    /// the next row starts `row_bytes` further on.
    fn cap_rows(
        &self,
        stream: &Stream,
        name: &str,
        p: *mut c_void,
        rows: usize,
        cols: usize,
        row_bytes: usize,
    ) {
        if !self.capture {
            return;
        }
        stream.sync().expect("capture sync");
        let mut out = vec![0f32; rows * cols];
        let mut bits = vec![0u16; cols];
        for r in 0..rows {
            unsafe {
                let src = (p as *mut u8).add(r * row_bytes) as *const c_void;
                let rc = tenyak_cuda::device_to_host(bits.as_mut_ptr() as *mut c_void, src, cols * 2);
                assert_eq!(rc, 0, "capture {name}");
            }
            for (i, b) in bits.iter().enumerate() {
                out[r * cols + i] = bf16_to_f32(*b);
            }
        }
        self.captures.borrow_mut().push((name.to_string(), out));
    }

    /// Encode one or more images into LLM-space embeddings.
    ///
    /// `pixel_values` is the processor's output: one row per patch, each row
    /// holding `in_channels * temporal_patch_size * patch_size * patch_size`
    /// values in `(channel, temporal, patch_h, patch_w)` order.  `grid_thw`
    /// gives each image's `(t, h, w)` patch grid.
    ///
    /// The merged embeddings land in the tower's output buffer; see
    /// [`VisionTower::encode_into`] to have them copied straight into the
    /// text tower's embedding buffer.
    pub fn encode(
        &mut self,
        stream: &Stream,
        pixel_values: &[f32],
        grid_thw: &[Grid],
    ) -> Result<VisionOutput, String> {
        let (rows, per_image) = self.run(stream, pixel_values, grid_thw)?;
        stream.sync().map_err(|e| format!("vision sync: {e}"))?;
        let mut bits = vec![0u16; rows * self.cfg.out_hidden_size];
        self.ws
            .mout
            .copy_to_host(&mut bits)
            .map_err(|e| format!("merger out D2H: {e}"))?;
        Ok(VisionOutput {
            tokens: bits.into_iter().map(bf16_to_f32).collect(),
            tokens_per_image: per_image,
            out_hidden_size: self.cfg.out_hidden_size,
        })
    }

    /// Encode into a caller-provided device buffer.
    ///
    /// `out` receives the merged image embeddings as bf16, row-major
    /// `[n_tokens, out_hidden_size]` — the same layout the text tower's
    /// `inputs_embeds` has — so the splice needs no host round-trip.  The
    /// number of rows written is returned.
    pub fn encode_into(
        &mut self,
        stream: &Stream,
        pixel_values: &[f32],
        grid_thw: &[Grid],
        out: &mut DeviceBuf,
    ) -> Result<usize, String> {
        let (rows, _) = self.run(stream, pixel_values, grid_thw)?;
        let bytes = rows * self.cfg.out_hidden_size * 2;
        if out.bytes() < bytes {
            return Err(format!(
                "encode_into: the output buffer holds {} bytes, need {bytes}",
                out.bytes()
            ));
        }
        // cudaMemcpyDeviceToDevice
        tenyak_cuda::memcpy_async(out.as_ptr(), self.ws.mout.as_ptr(), bytes, MEMCPY_DEVICE_TO_DEVICE, stream)
            .map_err(|e| format!("merger out D2D: {e}"))?;
        stream.sync().map_err(|e| format!("vision sync: {e}"))?;
        Ok(rows)
    }

    /// The tower's forward pass; the merged embeddings end up in `ws.mout`.
    fn run(
        &mut self,
        stream: &Stream,
        pixel_values: &[f32],
        grid_thw: &[Grid],
    ) -> Result<(usize, Vec<usize>), String> {
        let t_prep = std::time::Instant::now();
        let geo = build_geometry(grid_thw, self.cfg.spatial_merge_size, self.cfg.num_grid_per_side)?;
        let p = geo.patches;
        let want = p * self.cfg.patch_elems();
        if pixel_values.len() != want {
            return Err(format!(
                "pixel_values has {} values, expected {want} ({} patches)",
                pixel_values.len(),
                p
            ));
        }
        if p == 0 {
            return Err("no patches".to_string());
        }

        // The host-side geometry is a stage like any other: upstream's
        // `get_vision_position_ids` / `get_vision_cu_seqlens` decide the patch
        // order and the attention segmentation, and a mistake in either is
        // invisible in a magnitude comparison, so capture them exactly.
        if self.capture {
            let flat: Vec<f32> = geo
                .positions
                .iter()
                .flat_map(|&(h, w)| [h as f32, w as f32])
                .collect();
            self.captures
                .borrow_mut()
                .push(("position_ids".to_string(), flat));
            self.captures.borrow_mut().push((
                "cu_seqlens".to_string(),
                geo.cu_seqlens.iter().map(|v| *v as f32).collect(),
            ));
        }

        // ---- upload the inputs -------------------------------------------
        let pixels: Vec<u16> = pixel_values.iter().map(|v| f32_to_bf16(*v)).collect();
        self.ws.pixel.copy_from_host(&pixels).map_err(|e| format!("pixel H2D: {e}"))?;
        self.ws.idx.copy_from_host(&geo.interp_idx).map_err(|e| format!("idx H2D: {e}"))?;
        self.ws.iw.copy_from_host(&geo.interp_w).map_err(|e| format!("iw H2D: {e}"))?;
        let cu_bytes = geo.cu_seqlens.len() * 4;
        if cu_bytes > self.ws.cu.bytes() {
            self.ws.cu = grow_cu(cu_bytes)?;
        }
        self.ws.cu.copy_from_host(&geo.cu_seqlens).map_err(|e| format!("cu H2D: {e}"))?;
        let (cos, sin) = rope_tables(&self.cfg, &geo.positions);
        self.ws.cos.copy_from_host(&cos).map_err(|e| format!("cos H2D: {e}"))?;
        self.ws.sin.copy_from_host(&sin).map_err(|e| format!("sin H2D: {e}"))?;
        stream.sync().map_err(|e| format!("vision input sync: {e}"))?;
        self.prep_us = t_prep.elapsed().as_micros();
        let t_gpu = std::time::Instant::now();

        // ---- patch embed ---------------------------------------------------
        let h = self.cfg.hidden_size;
        let patch_w = self.weights.patch_w;
        let patch_b = self.weights.patch_b;
        let pw = self.store.device_ptr(patch_w)?;
        let pb = self.store.device_ptr(patch_b)?;
        self.lt.linear_bias(
            stream,
            self.ws.pixel.as_ptr(),
            pw,
            pb,
            self.ws.hidden.as_ptr(),
            p,
            h,
            self.cfg.patch_elems(),
        )
        .map_err(|e| format!("patch embed: {e}"))?;
        self.cap(stream, "patch_embed", self.ws.hidden.as_ptr(), p * h);

        // ---- position embedding -------------------------------------------
        let table = self.store.device_ptr(self.weights.pos_embed)?;
        vk::pos_embed(
            stream,
            table,
            self.ws.idx.as_ptr(),
            self.ws.iw.as_ptr(),
            self.ws.pos.as_ptr(),
            p,
            h,
        )
        .map_err(|e| format!("pos embed: {e}"))?;
        self.cap(stream, "pos_embed", self.ws.pos.as_ptr(), p * h);

        ops::add(
            stream,
            self.ws.hidden.as_ptr(),
            self.ws.pos.as_ptr(),
            self.ws.hidden.as_ptr(),
            p * h,
        )
        .map_err(|e| format!("pos add: {e}"))?;
        self.cap(stream, "hidden_pos", self.ws.hidden.as_ptr(), p * h);
        self.cap_f32(
            stream,
            "rope.cos",
            self.ws.cos.as_ptr() as *mut c_void,
            p * self.cfg.head_dim,
        );
        self.cap_f32(
            stream,
            "rope.sin",
            self.ws.sin.as_ptr() as *mut c_void,
            p * self.cfg.head_dim,
        );

        // ---- the blocks ----------------------------------------------------
        let hd = self.cfg.head_dim;
        let nh = self.cfg.num_heads;
        let scale = (hd as f32).powf(-0.5);
        let segments = geo.cu_seqlens.len() - 1;
        let max_seg_len = geo
            .cu_seqlens
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap_or(1)
            .max(1);

        for (l, bw) in self.weights.blocks.iter().enumerate() {
            let full = self.capture && self.capture_blocks.contains(&l);

            // Replay the reference's residual stream into this block's input.
            if let Some(inj) = &self.inject {
                if let Some(h) = inj.get(l) {
                    let bits: Vec<u16> = h.iter().map(|v| f32_to_bf16(*v)).collect();
                    self.ws
                        .hidden
                        .copy_from_host(&bits)
                        .map_err(|e| format!("inject block {l}: {e}"))?;
                    stream.sync().map_err(|e| format!("inject sync {l}: {e}"))?;
                }
            }

            // norm1
            let w = self.block_ptr(l, "norm1_w", bw.norm1_w)?;
            let b = self.block_ptr(l, "norm1_b", bw.norm1_b)?;
            vk::layernorm(
                stream,
                self.ws.hidden.as_ptr(),
                w,
                b,
                self.ws.normed.as_ptr(),
                p,
                h,
                self.cfg.norm_eps,
            )
            .map_err(|e| format!("block {l} norm1: {e}"))?;
            if full {
                self.cap(stream, &format!("block.{l}.norm1"), self.ws.normed.as_ptr(), p * h);
            }

            // qkv
            let w = self.block_ptr(l, "qkv_w", bw.qkv_w)?;
            let b = self.block_ptr(l, "qkv_b", bw.qkv_b)?;
            self.lt.linear_bias(
                stream,
                self.ws.normed.as_ptr(),
                w,
                b,
                self.ws.qkv.as_ptr(),
                p,
                3 * h,
                h,
            )
            .map_err(|e| format!("block {l} qkv: {e}"))?;
            if full {
                self.cap(stream, &format!("block.{l}.qkv"), self.ws.qkv.as_ptr(), p * 3 * h);
            }

            // axial rotary on q and k
            //
            // The qkv buffer holds [q | k | v] per token (row stride 3*h) and
            // the rope output holds [q | k] per token (row stride 2*h), so
            // both strides have to be given to the kernel.
            let h_bytes = h * 2; // bytes of one of q / k
            vk::rope_axial(
                stream,
                self.ws.qkv.as_ptr(),
                self.ws.qk.as_ptr(),
                self.ws.cos.as_ptr(),
                self.ws.sin.as_ptr(),
                p,
                nh,
                hd,
                0,      // q's column in the qkv buffer
                3 * h,  // the qkv row stride
                0,      // q's column in the rope buffer
                2 * h,  // the rope row stride
            )
            .map_err(|e| format!("block {l} rope q: {e}"))?;
            vk::rope_axial(
                stream,
                self.ws.qkv.as_ptr(),
                self.ws.qk.as_ptr(),
                self.ws.cos.as_ptr(),
                self.ws.sin.as_ptr(),
                p,
                nh,
                hd,
                h,      // k's column in the qkv buffer
                3 * h,  // the qkv row stride
                h,      // k's column in the rope buffer
                2 * h,  // the rope row stride
            )
            .map_err(|e| format!("block {l} rope k: {e}"))?;
            if full {
                // q and k live in the `qk` buffer ([q | k] per token) and v in
                // the `qkv` buffer ([q | k | v] per token): all three are
                // strided, so they are captured row by row.
                self.cap_rows(stream, &format!("block.{l}.q"), self.ws.qk.as_ptr(), p, h, 2 * h_bytes);
                self.cap_rows(
                    stream,
                    &format!("block.{l}.k"),
                    unsafe { at(self.ws.qk.as_ptr(), h_bytes) },
                    p,
                    h,
                    2 * h_bytes,
                );
                self.cap_rows(
                    stream,
                    &format!("block.{l}.v"),
                    unsafe { at(self.ws.qkv.as_ptr(), 2 * h_bytes) },
                    p,
                    h,
                    3 * h_bytes,
                );
            }

            // attention: q and k come from the rotated buffer, v from the qkv
            // buffer's third slice.
            vk::attn_variant(
                stream,
                self.ws.qk.as_ptr(),
                self.ws.qk.as_ptr(),
                self.ws.qkv.as_ptr(),
                self.ws.cu.as_ptr(),
                self.ws.attn.as_ptr(),
                p,
                nh,
                hd,
                segments,
                max_seg_len,
                0,      // q's column
                2 * h,  // q's row stride
                h,      // k's column
                2 * h,  // k's row stride
                2 * h,  // v's column
                3 * h,  // v's row stride
                scale,
                self.attn_variant,
            )
            .map_err(|e| format!("block {l} attention: {e}"))?;
            if full {
                self.cap(stream, &format!("block.{l}.attn"), self.ws.attn.as_ptr(), p * h);
            }

            // attention projection + residual
            let w = self.block_ptr(l, "proj_w", bw.proj_w)?;
            let b = self.block_ptr(l, "proj_b", bw.proj_b)?;
            self.lt.linear_bias(
                stream,
                self.ws.attn.as_ptr(),
                w,
                b,
                self.ws.proj.as_ptr(),
                p,
                h,
                h,
            )
            .map_err(|e| format!("block {l} proj: {e}"))?;
            if full {
                self.cap(stream, &format!("block.{l}.attn_proj"), self.ws.proj.as_ptr(), p * h);
            }
            ops::add(
                stream,
                self.ws.hidden.as_ptr(),
                self.ws.proj.as_ptr(),
                self.ws.hidden.as_ptr(),
                p * h,
            )
            .map_err(|e| format!("block {l} attn residual: {e}"))?;
            if full {
                self.cap(stream, &format!("block.{l}.hidden_attn"), self.ws.hidden.as_ptr(), p * h);
            }

            // norm2 + MLP + residual
            let w = self.block_ptr(l, "norm2_w", bw.norm2_w)?;
            let b = self.block_ptr(l, "norm2_b", bw.norm2_b)?;
            vk::layernorm(
                stream,
                self.ws.hidden.as_ptr(),
                w,
                b,
                self.ws.normed.as_ptr(),
                p,
                h,
                self.cfg.norm_eps,
            )
            .map_err(|e| format!("block {l} norm2: {e}"))?;
            if full {
                self.cap(stream, &format!("block.{l}.norm2"), self.ws.normed.as_ptr(), p * h);
            }

            let w = self.block_ptr(l, "fc1_w", bw.fc1_w)?;
            let b = self.block_ptr(l, "fc1_b", bw.fc1_b)?;
            self.lt.linear_bias(
                stream,
                self.ws.normed.as_ptr(),
                w,
                b,
                self.ws.fc1.as_ptr(),
                p,
                self.cfg.intermediate_size,
                h,
            )
            .map_err(|e| format!("block {l} fc1: {e}"))?;
            if full {
                self.cap(stream, &format!("block.{l}.fc1"), self.ws.fc1.as_ptr(), p * self.cfg.intermediate_size);
            }
            let n_act = p * self.cfg.intermediate_size;
            match self.sabotage_gelu {
                1 => vk::gelu_erf(stream, self.ws.fc1.as_ptr(), n_act),
                2 => vk::silu(stream, self.ws.fc1.as_ptr(), n_act),
                _ => vk::gelu_tanh(stream, self.ws.fc1.as_ptr(), n_act),
            }
            .map_err(|e| format!("block {l} gelu: {e}"))?;

            let w = self.block_ptr(l, "fc2_w", bw.fc2_w)?;
            let b = self.block_ptr(l, "fc2_b", bw.fc2_b)?;
            self.lt.linear_bias(
                stream,
                self.ws.fc1.as_ptr(),
                w,
                b,
                self.ws.mlp.as_ptr(),
                p,
                h,
                self.cfg.intermediate_size,
            )
            .map_err(|e| format!("block {l} fc2: {e}"))?;
            ops::add(
                stream,
                self.ws.hidden.as_ptr(),
                self.ws.mlp.as_ptr(),
                self.ws.hidden.as_ptr(),
                p * h,
            )
            .map_err(|e| format!("block {l} mlp residual: {e}"))?;
            if full {
                self.cap(stream, &format!("block.{l}.mlp"), self.ws.mlp.as_ptr(), p * h);
            }
            self.cap(stream, &format!("block.{l}.hidden_out"), self.ws.hidden.as_ptr(), p * h);
        }

        // ---- merger --------------------------------------------------------
        // Replay the reference's stream into the merger's input.
        if let Some(h) = &self.inject_merger {
            let bits: Vec<u16> = h.iter().map(|v| f32_to_bf16(*v)).collect();
            self.ws
                .hidden
                .copy_from_host(&bits)
                .map_err(|e| format!("inject merger: {e}"))?;
            stream.sync().map_err(|e| format!("inject merger sync: {e}"))?;
        }
        let w = self.store.device_ptr(self.weights.merger_norm_w)?;
        let b = self.store.device_ptr(self.weights.merger_norm_b)?;
        vk::layernorm(
            stream,
            self.ws.hidden.as_ptr(),
            w,
            b,
            self.ws.normed.as_ptr(),
            p,
            h,
            self.cfg.norm_eps,
        )
        .map_err(|e| format!("merger norm: {e}"))?;
        self.cap(stream, "merger.norm", self.ws.normed.as_ptr(), p * h);

        let merged_dim = h * self.cfg.spatial_merge_size * self.cfg.spatial_merge_size;
        let m = geo.merged;
        let w = self.store.device_ptr(self.weights.merger_fc1_w)?;
        let b = self.store.device_ptr(self.weights.merger_fc1_b)?;
        self.lt.linear_bias(
            stream,
            self.ws.normed.as_ptr(),
            w,
            b,
            self.ws.mfc1.as_ptr(),
            m,
            merged_dim,
            merged_dim,
        )
        .map_err(|e| format!("merger fc1: {e}"))?;
        self.cap(stream, "merger.fc1", self.ws.mfc1.as_ptr(), m * merged_dim);
        vk::gelu_erf(stream, self.ws.mfc1.as_ptr(), m * merged_dim)
            .map_err(|e| format!("merger gelu: {e}"))?;

        let w = self.store.device_ptr(self.weights.merger_fc2_w)?;
        let b = self.store.device_ptr(self.weights.merger_fc2_b)?;
        self.lt.linear_bias(
            stream,
            self.ws.mfc1.as_ptr(),
            w,
            b,
            self.ws.mout.as_ptr(),
            m,
            self.cfg.out_hidden_size,
            merged_dim,
        )
        .map_err(|e| format!("merger fc2: {e}"))?;
        self.cap(stream, "merger.out", self.ws.mout.as_ptr(), m * self.cfg.out_hidden_size);

        stream.sync().map_err(|e| format!("vision sync: {e}"))?;
        self.gpu_us = t_gpu.elapsed().as_micros();

        Ok((m, geo.merged_per_image))
    }
}

#[cfg(test)]
mod bufspec_c4_tests {
    //! CPU only: the vision workspace's request table against the arithmetic
    //! written out again here.
    use super::*;
    use tenyak_cuda::bufspec::BufBacking;

    fn cfg() -> TowerConfig {
        TowerConfig {
            depth: 2,
            hidden_size: 144,
            intermediate_size: 288,
            num_heads: 2,
            head_dim: 72,
            patch_size: 14,
            spatial_merge_size: 2,
            temporal_patch_size: 2,
            out_hidden_size: 96,
            in_channels: 3,
            num_grid_per_side: 4,
            num_position_embeddings: 16,
            rope_theta: 10_000.0,
            hidden_act: "gelu_pytorch_tanh".to_string(),
            norm_eps: 1e-6,
        }
    }

    /// 17 device roots in allocation order, each with the 256-byte floor,
    /// summing to the arithmetic of the field list.
    #[test]
    fn bufspec_vision_workspace_table() {
        let c = cfg();
        for p in [0usize, 1, 3, 4, 16, 17, 1024] {
            let ctx = format!("p={p}");
            let rows = VisionWorkspace::specs(&c, p);
            let table = BufTable::from_rows("vision workspace", rows.clone());
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(rows.len(), 17, "{ctx}");
            assert!(
                rows.iter().all(|r| r.backing == BufBacking::Device && !r.is_alias() && r.index.is_none()),
                "{ctx}"
            );
            let pp = p.max(1);
            let h = c.hidden_size;
            let merged = pp.div_ceil(2 * 2).max(1);
            let want = [
                pp * c.patch_elems() * 2,
                pp * h * 2,
                pp * h * 2,
                pp * h * 2,
                pp * 3 * h * 2,
                pp * 2 * h * 2,
                pp * h * 2,
                pp * h * 2,
                pp * c.intermediate_size * 2,
                pp * h * 2,
                pp * c.head_dim * 4,
                pp * c.head_dim * 4,
                pp * 16,
                pp * 16,
                4096,
                merged * (h * 2 * 2) * 2,
                merged * c.out_hidden_size * 2,
            ];
            for (row, w) in rows.iter().zip(want) {
                assert_eq!(row.spec.bytes, w.max(256), "{ctx}: {}", row.spec.name);
            }
            let sum: usize = want.iter().map(|&b| b.max(256)).sum();
            assert_eq!(table.total(BufBacking::Device).unwrap(), sum, "{ctx}");
            assert_eq!(table.committed().unwrap(), sum, "{ctx}");
            for backing in [BufBacking::Pinned, BufBacking::Reserve, BufBacking::Map, BufBacking::External] {
                assert_eq!(table.total(backing).unwrap(), 0, "{ctx}: {backing:?}");
            }
        }
    }

    /// The grown `cu` is its own one-row request, with the 256-byte floor the
    /// workspace's rows carry (the production table `grow_cu` allocates from).
    #[test]
    fn bufspec_vision_cu_row() {
        for bytes in [0usize, 16, 256, 8192] {
            let ctx = format!("bytes={bytes}");
            let table = cu_specs(bytes);
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(table.rows().len(), 1, "{ctx}");
            assert_eq!(table.rows()[0].key(), ("cu", None), "{ctx}");
            assert_eq!(table.rows()[0].spec.bytes, bytes.max(256), "{ctx}");
            assert_eq!(table.total(BufBacking::Device).unwrap(), bytes.max(256), "{ctx}");
            // the cursor hands out exactly that row
            let mut cur = table.cursor().unwrap();
            assert_eq!(cur.next_device("cu", None).unwrap(), bytes.max(256), "{ctx}");
            cur.finish().unwrap();
        }
    }
}
