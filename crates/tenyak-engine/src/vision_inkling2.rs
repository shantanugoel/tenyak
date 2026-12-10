//! The Inkling-2-Mini **vision tower**: patch unmerge, patch/CLS embeddings,
//! bilinear position-embed resampling, 2D axial pairwise RoPE, LayerScale
//! transformer blocks, and the 2-layer MLP projector.
//!
//! # Pipeline
//!
//! ```text
//! images: &[ImageInput { pixel_values, grid: [t, rows, cols] }]
//!   -> unmerge_patches      [num_patches, C * P * P] BF16 (transpose dims 2, 3)
//!   -> patch_embedding      [num_patches, H] BF16 (no bias)
//!   -> + pos_embed          [num_patches, H] BF16 (align_corners=False)
//!   -> scatter CLS + patch  [total_seq, H] BF16 (CLS at cu_seqlens[img])
//!   -> ln_pre               [total_seq, H] BF16
//!   -> L x { ln_1 -> q/k/v -> pairwise 2D RoPE -> segment attn -> out_proj
//!            -> + ls_1.gamma * out_proj
//!            -> ln_2 -> c_fc -> gelu_erf -> c_proj -> + ls_2.gamma * mlp_out }
//!   -> gather_patches       [num_patches, H] -> view [total_tokens, merge^2 * H]
//!   -> proj_in -> gelu_erf -> proj_out -> [total_tokens, text_hidden_size] BF16
//! ```

use std::os::raw::c_void;
use std::rc::Rc;
use std::sync::Arc;

use tenyak_cuda::{
    bf16_to_f32, memcpy_async, vision as vk, DeviceBuf, Event, Lt, Stream,
    MEMCPY_DEVICE_TO_DEVICE, MEMCPY_HOST_TO_DEVICE,
};
use tenyak_model::{Dtype, Inkling2VisionConfig, ModelStore};

use crate::runner::ImageInput;

const ROPE_THETA: f64 = 10_000.0;

#[derive(Debug, Clone)]
struct Inkling2TowerCfg {
    num_hidden_layers: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_heads: usize,
    head_dim: usize,
    native_patch_size: usize,
    adapter_merge_size: usize,
    num_channels: usize,
    posemb_grid_size: usize,
    projection_hidden_dim: usize,
    text_hidden_size: usize,
    projector_bias: bool,
    layer_norm_eps: f32,
    use_gelu_tanh: bool,
}

impl Inkling2TowerCfg {
    fn from_config(cfg: &Inkling2VisionConfig) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let nh = cfg.num_attention_heads;
        if h == 0 || nh == 0 || !h.is_multiple_of(nh) {
            return Err(format!(
                "inkling2 vision hidden_size {h} is not divisible by {nh} heads"
            ));
        }
        let head_dim = h / nh;
        if head_dim != 64 && head_dim != 32 && head_dim != 72 {
            return Err(format!(
                "inkling2 vision head_dim {head_dim} unsupported (expected 64, 32, or 72)"
            ));
        }
        if !head_dim.is_multiple_of(4) {
            return Err(format!(
                "inkling2 vision head_dim {head_dim} must be divisible by 4 for 2D RoPE"
            ));
        }
        if cfg.native_patch_size == 0
            || cfg.adapter_merge_size == 0
            || cfg.num_channels == 0
            || cfg.posemb_grid_size == 0
            || cfg.projection_hidden_dim == 0
            || cfg.text_hidden_size == 0
        {
            return Err("inkling2 vision dimensions must all be > 0".to_string());
        }
        let intermediate_size = cfg
            .intermediate_size
            .unwrap_or_else(|| (h as f64 * cfg.mlp_ratio).round() as usize);
        if intermediate_size == 0 {
            return Err("inkling2 vision intermediate_size must be > 0".to_string());
        }
        let use_gelu_tanh = match cfg.hidden_act.as_str() {
            "gelu" | "gelu_new" => false,
            "gelu_pytorch_tanh" | "gelu_fast" => true,
            other => {
                return Err(format!("unsupported inkling2 vision hidden_act {other:?}"));
            }
        };
        Ok(Self {
            num_hidden_layers: cfg.num_hidden_layers,
            hidden_size: h,
            intermediate_size,
            num_heads: nh,
            head_dim,
            native_patch_size: cfg.native_patch_size,
            adapter_merge_size: cfg.adapter_merge_size,
            num_channels: cfg.num_channels,
            posemb_grid_size: cfg.posemb_grid_size,
            projection_hidden_dim: cfg.projection_hidden_dim,
            text_hidden_size: cfg.text_hidden_size,
            projector_bias: cfg.projector_bias,
            layer_norm_eps: cfg.layer_norm_eps,
            use_gelu_tanh,
        })
    }

    fn patch_elems(&self) -> usize {
        self.num_channels * self.native_patch_size * self.native_patch_size
    }

    fn merged_input_dim(&self) -> usize {
        self.adapter_merge_size * self.adapter_merge_size * self.hidden_size
    }

    fn eff_patch_size(&self) -> usize {
        self.adapter_merge_size * self.native_patch_size
    }
}

// ------------------------------------------------------------------ weights

struct Inkling2LayerWeights {
    ln1_w: usize,
    ln1_b: usize,
    ln2_w: usize,
    ln2_b: usize,
    ls1_gamma: usize,
    ls2_gamma: usize,
    qkv_w: DeviceBuf,
    qkv_b: DeviceBuf,
    o_w: usize,
    o_b: usize,
    fc1_w: usize,
    fc1_b: usize,
    fc2_w: usize,
    fc2_b: usize,
}

struct Inkling2VisionWeights {
    class_embedding: usize,
    cls_position_embedding: usize,
    patch_embedding_w: usize,
    position_embedding: usize,
    ln_pre_w: usize,
    ln_pre_b: usize,
    layers: Vec<Inkling2LayerWeights>,
    proj_in_w: usize,
    proj_in_b: Option<usize>,
    proj_out_w: usize,
    proj_out_b: Option<usize>,
}

fn require_bf16(store: &ModelStore, name: &str, want: &[usize]) -> Result<usize, String> {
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

impl Inkling2VisionWeights {
    fn resolve(store: &ModelStore, cfg: &Inkling2TowerCfg) -> Result<Self, String> {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let grid_sq = cfg.posemb_grid_size * cfg.posemb_grid_size;
        let patch_in = cfg.patch_elems();
        let merged_in = cfg.merged_input_dim();
        let proj_h = cfg.projection_hidden_dim;
        let text_h = cfg.text_hidden_size;

        let vp = "model.visual.";
        let emb = "model.visual.backbone.embeddings.";

        let class_embedding = require_bf16(store, &format!("{emb}class_embedding"), &[h])?;
        let cls_position_embedding =
            require_bf16(store, &format!("{emb}cls_position_embedding"), &[h])?;
        let patch_embedding_w = require_bf16(
            store,
            &format!("{emb}patch_embedding.weight"),
            &[h, patch_in],
        )?;
        let position_embedding =
            require_bf16(store, &format!("{emb}position_embedding"), &[grid_sq, h])?;
        let ln_pre_w = require_bf16(store, &format!("{vp}backbone.ln_pre.weight"), &[h])?;
        let ln_pre_b = require_bf16(store, &format!("{vp}backbone.ln_pre.bias"), &[h])?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("{vp}backbone.layers.{l}.");
            let q_w = require_bf16(store, &format!("{lp}self_attn.q_proj.weight"), &[h, h])?;
            let q_b = require_bf16(store, &format!("{lp}self_attn.q_proj.bias"), &[h])?;
            let k_w = require_bf16(store, &format!("{lp}self_attn.k_proj.weight"), &[h, h])?;
            let k_b = require_bf16(store, &format!("{lp}self_attn.k_proj.bias"), &[h])?;
            let v_w = require_bf16(store, &format!("{lp}self_attn.v_proj.weight"), &[h, h])?;
            let v_b = require_bf16(store, &format!("{lp}self_attn.v_proj.bias"), &[h])?;

            let mut qkv_w_host = Vec::with_capacity(3 * h * h * 2);
            qkv_w_host.extend_from_slice(store.host_bytes(q_w));
            qkv_w_host.extend_from_slice(store.host_bytes(k_w));
            qkv_w_host.extend_from_slice(store.host_bytes(v_w));
            let qkv_w = alloc_buf(qkv_w_host.len(), "inkling2 vision qkv_w")?;
            qkv_w
                .copy_from_host(&qkv_w_host)
                .map_err(|e| format!("inkling2 vision qkv_w H2D: {e}"))?;

            let mut qkv_b_host = Vec::with_capacity(3 * h * 2);
            qkv_b_host.extend_from_slice(store.host_bytes(q_b));
            qkv_b_host.extend_from_slice(store.host_bytes(k_b));
            qkv_b_host.extend_from_slice(store.host_bytes(v_b));
            let qkv_b = alloc_buf(qkv_b_host.len(), "inkling2 vision qkv_b")?;
            qkv_b
                .copy_from_host(&qkv_b_host)
                .map_err(|e| format!("inkling2 vision qkv_b H2D: {e}"))?;

            layers.push(Inkling2LayerWeights {
                ln1_w: require_bf16(store, &format!("{lp}ln_1.weight"), &[h])?,
                ln1_b: require_bf16(store, &format!("{lp}ln_1.bias"), &[h])?,
                ln2_w: require_bf16(store, &format!("{lp}ln_2.weight"), &[h])?,
                ln2_b: require_bf16(store, &format!("{lp}ln_2.bias"), &[h])?,
                ls1_gamma: require_bf16(store, &format!("{lp}ls_1.gamma"), &[h])?,
                ls2_gamma: require_bf16(store, &format!("{lp}ls_2.gamma"), &[h])?,
                qkv_w,
                qkv_b,
                o_w: require_bf16(store, &format!("{lp}self_attn.out_proj.weight"), &[h, h])?,
                o_b: require_bf16(store, &format!("{lp}self_attn.out_proj.bias"), &[h])?,
                fc1_w: require_bf16(store, &format!("{lp}mlp.c_fc.weight"), &[inter, h])?,
                fc1_b: require_bf16(store, &format!("{lp}mlp.c_fc.bias"), &[inter])?,
                fc2_w: require_bf16(store, &format!("{lp}mlp.c_proj.weight"), &[h, inter])?,
                fc2_b: require_bf16(store, &format!("{lp}mlp.c_proj.bias"), &[h])?,
            });
        }

        let proj_in_w = require_bf16(store, &format!("{vp}proj_in.weight"), &[proj_h, merged_in])?;
        let proj_out_w = require_bf16(store, &format!("{vp}proj_out.weight"), &[text_h, proj_h])?;
        let (proj_in_b, proj_out_b) = if cfg.projector_bias {
            (
                Some(require_bf16(
                    store,
                    &format!("{vp}proj_in.bias"),
                    &[proj_h],
                )?),
                Some(require_bf16(
                    store,
                    &format!("{vp}proj_out.bias"),
                    &[text_h],
                )?),
            )
        } else {
            (None, None)
        };

        Ok(Self {
            class_embedding,
            cls_position_embedding,
            patch_embedding_w,
            position_embedding,
            ln_pre_w,
            ln_pre_b,
            layers,
            proj_in_w,
            proj_in_b,
            proj_out_w,
            proj_out_b,
        })
    }

    fn device_bytes(&self) -> usize {
        self.layers
            .iter()
            .map(|l| l.qkv_w.bytes() + l.qkv_b.bytes())
            .sum()
    }
}

// ----------------------------------------------------------------- geometry

struct Inkling2Geometry {
    total_tokens: usize,
    num_patches: usize,
    total_seq: usize,
    cu_seqlens: Vec<i32>,
    patch_index: Vec<i32>,
    interp_idx: Vec<i32>,
    interp_w: Vec<f32>,
    /// 2D RoPE `(h_pos, w_pos)` per token in `0..total_seq`: CLS at `(0, 0)`,
    /// patches at `(row + 1, col + 1)` in spatial-merge-block order.
    positions: Vec<(i32, i32)>,
}

/// Bilinear taps and weights into a `side`-element axis for `index` in `0..size`
/// matching `F.interpolate(..., mode="bilinear", align_corners=False)` with
/// border clamping.
fn bilinear_taps_align_corners_false(
    index: usize,
    size: usize,
    side: usize,
) -> ([usize; 2], [f32; 2]) {
    let src = (index as f32 + 0.5) * (side as f32) / (size as f32) - 0.5;
    let fl = src.floor();
    let fl_i = fl as i32;
    let max_idx = side as i32 - 1;
    let t0 = fl_i.clamp(0, max_idx) as usize;
    let t1 = (fl_i + 1).clamp(0, max_idx) as usize;
    let d0 = (src - fl).abs();
    let d1 = (src - fl - 1.0).abs();
    let w0 = (1.0 - d0).max(0.0);
    let w1 = (1.0 - d1).max(0.0);
    ([t0, t1], [w0, w1])
}

fn build_geometry(
    images: &[ImageInput],
    merge: usize,
    side: usize,
    eff_patch: usize,
    channels: usize,
) -> Result<Inkling2Geometry, String> {
    let num_images = images.len();
    let mut total_tokens = 0usize;
    let mut num_patches = 0usize;
    let mut cu_seqlens = Vec::with_capacity(num_images + 1);
    cu_seqlens.push(0i32);

    for (img_idx, img) in images.iter().enumerate() {
        let t = img.grid[0] as usize;
        let rows = img.grid[1] as usize;
        let cols = img.grid[2] as usize;
        if t == 0 || rows == 0 || cols == 0 {
            return Err(format!(
                "image {img_idx} has empty grid [{}, {}, {}]",
                img.grid[0], img.grid[1], img.grid[2]
            ));
        }
        if t != 1 {
            return Err(format!(
                "Inkling2 vision currently supports single-frame images (grid[0] == 1), got {t}"
            ));
        }
        let n_tok = t * rows * cols;
        let want_elems = n_tok * eff_patch * eff_patch * channels;
        if img.pixel_values.len() != want_elems {
            return Err(format!(
                "image {img_idx}: pixel_values has {} elements, expected {want_elems} for grid {:?}",
                img.pixel_values.len(),
                img.grid
            ));
        }
        let p_img = n_tok * merge * merge;
        total_tokens += n_tok;
        num_patches += p_img;
        let last = *cu_seqlens.last().unwrap();
        cu_seqlens.push(last + p_img as i32 + 1);
    }

    let total_seq = num_patches + num_images;
    let mut patch_index = Vec::with_capacity(num_patches);
    let mut interp_idx = Vec::with_capacity(num_patches * 4);
    let mut interp_w = Vec::with_capacity(num_patches * 4);
    let mut positions = Vec::with_capacity(total_seq);

    let mut global_patch = 0usize;
    for (img_idx, img) in images.iter().enumerate() {
        let t = img.grid[0] as usize;
        let blocks_h = img.grid[1] as usize;
        let blocks_w = img.grid[2] as usize;
        let h = blocks_h * merge;
        let w = blocks_w * merge;

        // Leading CLS token for this image.
        positions.push((0, 0));

        for _frame in 0..t {
            for within in 0..(h * w) {
                let in_col = within % merge;
                let in_row = (within / merge) % merge;
                let block_col = (within / (merge * merge)) % blocks_w;
                let block_row = within / (merge * merge * blocks_w);
                let row = block_row * merge + in_row;
                let col = block_col * merge + in_col;

                let (h_taps, h_w) = bilinear_taps_align_corners_false(row, h, side);
                let (w_taps, w_w) = bilinear_taps_align_corners_false(col, w, side);
                for a in 0..2 {
                    for b in 0..2 {
                        interp_idx.push((h_taps[a] * side + w_taps[b]) as i32);
                        interp_w.push(h_w[a] * w_w[b]);
                    }
                }

                patch_index.push((global_patch + img_idx + 1) as i32);
                positions.push((row as i32 + 1, col as i32 + 1));
                global_patch += 1;
            }
        }
    }

    Ok(Inkling2Geometry {
        total_tokens,
        num_patches,
        total_seq,
        cu_seqlens,
        patch_index,
        interp_idx,
        interp_w,
        positions,
    })
}

/// Build `[total_seq, head_dim]` cos and sin tables for Inkling2 2D axial
/// pairwise RoPE: `cat([cos(freq_w), cos(freq_h)], dim=-1).repeat_interleave(2)`.
fn build_rope_cos_sin(
    head_dim: usize,
    theta: f64,
    positions: &[(i32, i32)],
) -> (Vec<f32>, Vec<f32>) {
    let spatial_dim = head_dim / 2;
    let half = spatial_dim / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| {
            let e = (2 * i) as f64 / spatial_dim as f64;
            (1.0 / theta.powf(e)) as f32
        })
        .collect();

    let mut cos = vec![0f32; positions.len() * head_dim];
    let mut sin = vec![0f32; positions.len() * head_dim];
    for (i, &(h_pos, w_pos)) in positions.iter().enumerate() {
        let base = i * head_dim;
        for j in 0..half {
            let (sw, cw) = (w_pos as f32 * inv_freq[j]).sin_cos();
            let (sh, ch) = (h_pos as f32 * inv_freq[j]).sin_cos();
            cos[base + 2 * j] = cw;
            cos[base + 2 * j + 1] = cw;
            sin[base + 2 * j] = sw;
            sin[base + 2 * j + 1] = sw;

            cos[base + spatial_dim + 2 * j] = ch;
            cos[base + spatial_dim + 2 * j + 1] = ch;
            sin[base + spatial_dim + 2 * j] = sh;
            sin[base + spatial_dim + 2 * j + 1] = sh;
        }
    }
    (cos, sin)
}

// ---------------------------------------------------------------- workspace

fn alloc_buf(bytes: usize, what: &str) -> Result<DeviceBuf, String> {
    DeviceBuf::new(bytes.max(256)).map_err(|e| format!("alloc {what} ({bytes} bytes): {e}"))
}

unsafe fn at(p: *mut c_void, bytes: usize) -> *mut c_void {
    (p as *mut u8).add(bytes) as *mut c_void
}

struct Inkling2Workspace {
    cap_seq: usize,
    /// `[max_tokens, eff_patch, eff_patch, channels]` f32
    pixel_f32: DeviceBuf,
    /// `[max_patches, patch_elems]` bf16
    patches: DeviceBuf,
    /// `[max_patches, hidden]` bf16
    patch_emb: DeviceBuf,
    /// `[max_patches, hidden]` bf16
    pos_emb: DeviceBuf,
    /// `[max_patches, hidden]` bf16 (also viewed as `[max_tokens, merge^2 * hidden]`)
    patch_states: DeviceBuf,
    /// `[cap_seq, hidden]` bf16
    hidden: DeviceBuf,
    /// `[cap_seq, hidden]` bf16
    normed: DeviceBuf,
    /// `[cap_seq, 3 * hidden]` bf16
    qkv: DeviceBuf,
    /// `[cap_seq, hidden]` bf16
    q_rot: DeviceBuf,
    /// `[cap_seq, hidden]` bf16
    k_rot: DeviceBuf,
    /// `[cap_seq, hidden]` bf16
    attn: DeviceBuf,
    /// `[cap_seq, hidden]` bf16
    proj: DeviceBuf,
    /// `[cap_seq, inter]` bf16
    fc1: DeviceBuf,
    /// `[cap_seq, hidden]` bf16
    mlp: DeviceBuf,
    /// `[cap_seq, head_dim]` f32
    cos: DeviceBuf,
    /// `[cap_seq, head_dim]` f32
    sin: DeviceBuf,
    /// `[max_patches, 4]` i32
    idx: DeviceBuf,
    /// `[max_patches, 4]` f32
    iw: DeviceBuf,
    /// `[max_patches]` i32
    patch_index: DeviceBuf,
    /// `[segments + 1]` i32
    cu: DeviceBuf,
    /// `[max_tokens, projection_hidden_dim]` bf16
    proj_hidden: DeviceBuf,
    /// `[max_tokens, text_hidden_size]` bf16
    mout: DeviceBuf,
}

impl Inkling2Workspace {
    fn new(cfg: &Inkling2TowerCfg, max_tokens: usize) -> Result<Self, String> {
        let tok = max_tokens.max(1);
        let mm = cfg.adapter_merge_size * cfg.adapter_merge_size;
        let max_patches = tok * mm;
        let cap_seq = max_patches + tok.max(16);
        let h = cfg.hidden_size;
        let eff = cfg.eff_patch_size();
        let bf = |rows: usize, cols: usize| rows * cols * 2;

        Ok(Self {
            cap_seq,
            pixel_f32: alloc_buf(
                tok * eff * eff * cfg.num_channels * 4,
                "inkling2 vision pixel_f32",
            )?,
            patches: alloc_buf(
                bf(max_patches, cfg.patch_elems()),
                "inkling2 vision patches",
            )?,
            patch_emb: alloc_buf(bf(max_patches, h), "inkling2 vision patch_emb")?,
            pos_emb: alloc_buf(bf(max_patches, h), "inkling2 vision pos_emb")?,
            patch_states: alloc_buf(bf(max_patches, h), "inkling2 vision patch_states")?,
            hidden: alloc_buf(bf(cap_seq, h), "inkling2 vision hidden")?,
            normed: alloc_buf(bf(cap_seq, h), "inkling2 vision normed")?,
            qkv: alloc_buf(bf(cap_seq, 3 * h), "inkling2 vision qkv")?,
            q_rot: alloc_buf(bf(cap_seq, h), "inkling2 vision q_rot")?,
            k_rot: alloc_buf(bf(cap_seq, h), "inkling2 vision k_rot")?,
            attn: alloc_buf(bf(cap_seq, h), "inkling2 vision attn")?,
            proj: alloc_buf(bf(cap_seq, h), "inkling2 vision proj")?,
            fc1: alloc_buf(bf(cap_seq, cfg.intermediate_size), "inkling2 vision fc1")?,
            mlp: alloc_buf(bf(cap_seq, h), "inkling2 vision mlp")?,
            cos: alloc_buf(cap_seq * cfg.head_dim * 4, "inkling2 vision cos")?,
            sin: alloc_buf(cap_seq * cfg.head_dim * 4, "inkling2 vision sin")?,
            idx: alloc_buf(max_patches * 4 * 4, "inkling2 vision idx")?,
            iw: alloc_buf(max_patches * 4 * 4, "inkling2 vision iw")?,
            patch_index: alloc_buf(max_patches * 4, "inkling2 vision patch_index")?,
            cu: alloc_buf(1024 * 4, "inkling2 vision cu")?,
            proj_hidden: alloc_buf(
                bf(tok, cfg.projection_hidden_dim),
                "inkling2 vision proj_hidden",
            )?,
            mout: alloc_buf(bf(tok, cfg.text_hidden_size), "inkling2 vision mout")?,
        })
    }

    fn ensure_seq_capacity(
        &mut self,
        cfg: &Inkling2TowerCfg,
        total_seq: usize,
        stream: &Stream,
    ) -> Result<(), String> {
        if total_seq <= self.cap_seq {
            return Ok(());
        }
        stream
            .sync()
            .map_err(|e| format!("inkling2 vision resize sync: {e}"))?;
        let h = cfg.hidden_size;
        let bf = |rows: usize, cols: usize| rows * cols * 2;
        self.hidden = alloc_buf(bf(total_seq, h), "inkling2 vision hidden")?;
        self.normed = alloc_buf(bf(total_seq, h), "inkling2 vision normed")?;
        self.qkv = alloc_buf(bf(total_seq, 3 * h), "inkling2 vision qkv")?;
        self.q_rot = alloc_buf(bf(total_seq, h), "inkling2 vision q_rot")?;
        self.k_rot = alloc_buf(bf(total_seq, h), "inkling2 vision k_rot")?;
        self.attn = alloc_buf(bf(total_seq, h), "inkling2 vision attn")?;
        self.proj = alloc_buf(bf(total_seq, h), "inkling2 vision proj")?;
        self.fc1 = alloc_buf(bf(total_seq, cfg.intermediate_size), "inkling2 vision fc1")?;
        self.mlp = alloc_buf(bf(total_seq, h), "inkling2 vision mlp")?;
        self.cos = alloc_buf(total_seq * cfg.head_dim * 4, "inkling2 vision cos")?;
        self.sin = alloc_buf(total_seq * cfg.head_dim * 4, "inkling2 vision sin")?;
        self.cap_seq = total_seq;
        Ok(())
    }

    fn device_bytes(&self) -> usize {
        [
            &self.pixel_f32,
            &self.patches,
            &self.patch_emb,
            &self.pos_emb,
            &self.patch_states,
            &self.hidden,
            &self.normed,
            &self.qkv,
            &self.q_rot,
            &self.k_rot,
            &self.attn,
            &self.proj,
            &self.fc1,
            &self.mlp,
            &self.cos,
            &self.sin,
            &self.idx,
            &self.iw,
            &self.patch_index,
            &self.cu,
            &self.proj_hidden,
            &self.mout,
        ]
        .iter()
        .filter(|b| b.is_owned())
        .map(|b| b.bytes())
        .sum()
    }
}

// ------------------------------------------------------------------- tower

/// Inkling-2-Mini vision encoder and multimodal projector.
pub struct Inkling2VisionTower {
    cfg: Inkling2TowerCfg,
    weights: Inkling2VisionWeights,
    store: Arc<ModelStore>,
    lt: Rc<Lt>,
    ws: Inkling2Workspace,
    h2d_event: Event,
    max_tokens: usize,
    wrong_act_for_test: bool,
}

impl Inkling2VisionTower {
    /// Resolve all `model.visual.*` BF16 weights and allocate the vision
    /// workspace for up to `max_tokens` merged image tokens.
    pub fn load(
        store: Arc<ModelStore>,
        cfg: &Inkling2VisionConfig,
        max_tokens: usize,
    ) -> Result<Self, String> {
        let lt = Rc::new(Lt::new(64).ok_or("inkling2 vision cuBLASLt init failed")?);
        Self::load_with_lt(store, cfg, max_tokens, lt)
    }

    /// Like [`Inkling2VisionTower::load`], sharing an existing cuBLASLt handle.
    pub fn load_with_lt(
        store: Arc<ModelStore>,
        cfg: &Inkling2VisionConfig,
        max_tokens: usize,
        lt: Rc<Lt>,
    ) -> Result<Self, String> {
        let tc = Inkling2TowerCfg::from_config(cfg)?;
        let weights = Inkling2VisionWeights::resolve(&store, &tc)?;
        let ws = Inkling2Workspace::new(&tc, max_tokens)?;
        let h2d_event =
            Event::new().map_err(|e| format!("inkling2 vision h2d_event: cuda {e}"))?;
        Ok(Self {
            cfg: tc,
            weights,
            store,
            lt,
            ws,
            h2d_event,
            max_tokens,
            wrong_act_for_test: false,
        })
    }

    /// Maximum number of merged image tokens this tower's workspace is sized for.
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Output embedding dimension (`text_hidden_size`).
    pub fn text_hidden_size(&self) -> usize {
        self.cfg.text_hidden_size
    }

    /// Total bytes of device buffers owned by this tower (workspace + fused QKV weights).
    pub fn device_bytes(&self) -> usize {
        self.ws.device_bytes() + self.weights.device_bytes()
    }

    /// Negative control for verification: substitute SiLU for GELU in the
    /// encoder MLP layers.
    pub fn set_wrong_act_for_test(&mut self, wrong: bool) {
        self.wrong_act_for_test = wrong;
    }

    /// Encode `images` into a caller-provided BF16 device buffer `[total_tokens,
    /// text_hidden_size]`, returning `total_tokens`.
    pub fn encode_into(
        &mut self,
        stream: &Stream,
        images: &[ImageInput],
        out: &mut DeviceBuf,
    ) -> Result<usize, String> {
        let cap_tokens = out.bytes() / (self.cfg.text_hidden_size * 2);
        self.encode_into_ptr(stream, images, out.as_ptr(), cap_tokens)
    }

    /// Encode `images` into a caller-provided BF16 device pointer
    /// `[total_tokens, text_hidden_size]` with capacity `dst_cap_tokens`
    /// tokens, returning `total_tokens`.
    pub fn encode_into_ptr(
        &mut self,
        stream: &Stream,
        images: &[ImageInput],
        dst_ptr: *mut c_void,
        dst_cap_tokens: usize,
    ) -> Result<usize, String> {
        if images.is_empty() {
            return Ok(0);
        }
        let total_tokens = self.run(stream, images)?;
        if total_tokens > dst_cap_tokens {
            return Err(format!(
                "encode_into_ptr: output buffer holds {dst_cap_tokens} tokens, need {total_tokens}"
            ));
        }
        let bytes = total_tokens * self.cfg.text_hidden_size * 2;
        memcpy_async(
            dst_ptr,
            self.ws.mout.as_ptr(),
            bytes,
            MEMCPY_DEVICE_TO_DEVICE,
            stream,
        )
        .map_err(|e| format!("inkling2 vision out D2D: {e}"))?;
        Ok(total_tokens)
    }

    /// Encode `images` and return host FP32 `[total_tokens * text_hidden_size]`.
    pub fn encode(&mut self, stream: &Stream, images: &[ImageInput]) -> Result<Vec<f32>, String> {
        if images.is_empty() {
            return Ok(Vec::new());
        }
        let total_tokens = self.run(stream, images)?;
        stream
            .sync()
            .map_err(|e| format!("inkling2 vision sync: {e}"))?;
        let mut bits = vec![0u16; total_tokens * self.cfg.text_hidden_size];
        self.ws
            .mout
            .copy_to_host(&mut bits)
            .map_err(|e| format!("inkling2 vision out D2H: {e}"))?;
        Ok(bits.into_iter().map(bf16_to_f32).collect())
    }

    fn linear_opt_bias(
        &self,
        stream: &Stream,
        a: *const c_void,
        weight: (usize, Option<usize>),
        c: *mut c_void,
        dims: [usize; 3],
        label: &str,
    ) -> Result<(), String> {
        let (w_id, b_id) = weight;
        let [m, n, k] = dims;
        let w = self.store.device_ptr(w_id)?;
        match b_id {
            Some(bid) => {
                let b = self.store.device_ptr(bid)?;
                self.lt
                    .linear_bias(stream, a, w, b, c, m, n, k)
                    .map_err(|e| format!("{label}: {e}"))
            }
            None => self
                .lt
                .gemm_bf16_raw(stream, a, w, c, m, n, k)
                .map_err(|e| format!("{label}: {e}")),
        }
    }

    fn run(&mut self, stream: &Stream, images: &[ImageInput]) -> Result<usize, String> {
        let merge = self.cfg.adapter_merge_size;
        let patch = self.cfg.native_patch_size;
        let channels = self.cfg.num_channels;
        let eff_patch = self.cfg.eff_patch_size();

        let geo = build_geometry(
            images,
            merge,
            self.cfg.posemb_grid_size,
            eff_patch,
            channels,
        )?;
        let total_tokens = geo.total_tokens;
        let num_patches = geo.num_patches;
        let total_seq = geo.total_seq;
        let num_images = images.len();

        if total_tokens > self.max_tokens {
            return Err(format!(
                "inkling2 vision: total image tokens {total_tokens} exceeds max_tokens {}",
                self.max_tokens
            ));
        }

        self.ws.ensure_seq_capacity(&self.cfg, total_seq, stream)?;
        let cu_bytes = geo.cu_seqlens.len() * 4;
        if cu_bytes > self.ws.cu.bytes() {
            stream
                .sync()
                .map_err(|e| format!("inkling2 vision cu resize sync: {e}"))?;
            self.ws.cu = alloc_buf(cu_bytes, "inkling2 vision cu")?;
        }

        // Upload FP32 pixel_values per image and geometry tables asynchronously on `stream`.
        let mut pv_off = 0usize;
        for img in images {
            let bytes = img.pixel_values.len() * 4;
            memcpy_async(
                unsafe { at(self.ws.pixel_f32.as_ptr(), pv_off) },
                img.pixel_values.as_ptr() as *const c_void,
                bytes,
                MEMCPY_HOST_TO_DEVICE,
                stream,
            )
            .map_err(|e| format!("inkling2 pixel_f32 H2D: {e}"))?;
            pv_off += bytes;
        }

        let (cos, sin) = build_rope_cos_sin(self.cfg.head_dim, ROPE_THETA, &geo.positions);
        for (dst, ptr, bytes, label) in [
            (
                self.ws.idx.as_ptr(),
                geo.interp_idx.as_ptr() as *const c_void,
                std::mem::size_of_val(&geo.interp_idx[..]),
                "inkling2 idx H2D",
            ),
            (
                self.ws.iw.as_ptr(),
                geo.interp_w.as_ptr() as *const c_void,
                std::mem::size_of_val(&geo.interp_w[..]),
                "inkling2 iw H2D",
            ),
            (
                self.ws.cu.as_ptr(),
                geo.cu_seqlens.as_ptr() as *const c_void,
                std::mem::size_of_val(&geo.cu_seqlens[..]),
                "inkling2 cu H2D",
            ),
            (
                self.ws.patch_index.as_ptr(),
                geo.patch_index.as_ptr() as *const c_void,
                std::mem::size_of_val(&geo.patch_index[..]),
                "inkling2 patch_index H2D",
            ),
            (
                self.ws.cos.as_ptr(),
                cos.as_ptr() as *const c_void,
                std::mem::size_of_val(&cos[..]),
                "inkling2 cos H2D",
            ),
            (
                self.ws.sin.as_ptr(),
                sin.as_ptr() as *const c_void,
                std::mem::size_of_val(&sin[..]),
                "inkling2 sin H2D",
            ),
        ] {
            if bytes > 0 {
                memcpy_async(dst, ptr, bytes, MEMCPY_HOST_TO_DEVICE, stream)
                    .map_err(|e| format!("{label}: {e}"))?;
            }
        }

        // Wait for all host-to-device transfers (borrowed pixel_values slices and
        // local geometry/RoPE Vecs) to complete before leaving `run()` or dropping them,
        // while keeping the transformer layers and projector asynchronous on `stream`.
        self.h2d_event
            .record(stream)
            .map_err(|e| format!("inkling2 vision h2d_event record: {e}"))?;
        self.h2d_event
            .sync()
            .map_err(|e| format!("inkling2 vision h2d_event sync: {e}"))?;

        let h = self.cfg.hidden_size;
        let nh = self.cfg.num_heads;
        let hd = self.cfg.head_dim;
        let inter = self.cfg.intermediate_size;
        let eps = self.cfg.layer_norm_eps;

        // 1. Unmerge FP32 [total_tokens, merge, patch, merge, patch, 3]
        //    -> BF16 [num_patches, patch * patch * 3]
        vk::unmerge_patches(
            stream,
            self.ws.pixel_f32.as_ptr(),
            self.ws.patches.as_ptr(),
            total_tokens,
            merge,
            patch,
            channels,
        )
        .map_err(|e| format!("inkling2 unmerge_patches: {e}"))?;

        // 2. Patch embedding (no bias)
        let pw = self.store.device_ptr(self.weights.patch_embedding_w)?;
        self.lt
            .gemm_bf16_raw(
                stream,
                self.ws.patches.as_ptr(),
                pw,
                self.ws.patch_emb.as_ptr(),
                num_patches,
                h,
                self.cfg.patch_elems(),
            )
            .map_err(|e| format!("inkling2 patch_embedding: {e}"))?;

        // 3. Position embedding (bilinear align_corners=False)
        let pos_table = self.store.device_ptr(self.weights.position_embedding)?;
        vk::pos_embed(
            stream,
            pos_table,
            self.ws.idx.as_ptr(),
            self.ws.iw.as_ptr(),
            self.ws.pos_emb.as_ptr(),
            num_patches,
            h,
        )
        .map_err(|e| format!("inkling2 pos_embed: {e}"))?;

        // 4. Scatter CLS + patch embeddings into [total_seq, h]
        let class_emb = self.store.device_ptr(self.weights.class_embedding)?;
        let cls_pos_emb = self.store.device_ptr(self.weights.cls_position_embedding)?;
        vk::scatter_cls_and_patches(
            stream,
            class_emb,
            cls_pos_emb,
            self.ws.patch_emb.as_ptr(),
            self.ws.pos_emb.as_ptr(),
            self.ws.cu.as_ptr(),
            self.ws.patch_index.as_ptr(),
            self.ws.hidden.as_ptr(),
            num_images,
            num_patches,
            h,
        )
        .map_err(|e| format!("inkling2 scatter_cls_and_patches: {e}"))?;

        // 5. ln_pre (out-of-place into normed, then swap with hidden)
        let ln_pre_w = self.store.device_ptr(self.weights.ln_pre_w)?;
        let ln_pre_b = self.store.device_ptr(self.weights.ln_pre_b)?;
        vk::layernorm(
            stream,
            self.ws.hidden.as_ptr(),
            ln_pre_w,
            ln_pre_b,
            self.ws.normed.as_ptr(),
            total_seq,
            h,
            eps,
        )
        .map_err(|e| format!("inkling2 ln_pre: {e}"))?;
        std::mem::swap(&mut self.ws.hidden, &mut self.ws.normed);

        // 6. Encoder layers
        let scale = (hd as f32).powf(-0.5);
        let max_seg_len = geo
            .cu_seqlens
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .max()
            .unwrap_or(1)
            .max(1);

        for (l, lw) in self.weights.layers.iter().enumerate() {
            // ln_1
            let w = self.store.device_ptr(lw.ln1_w)?;
            let b = self.store.device_ptr(lw.ln1_b)?;
            vk::layernorm(
                stream,
                self.ws.hidden.as_ptr(),
                w,
                b,
                self.ws.normed.as_ptr(),
                total_seq,
                h,
                eps,
            )
            .map_err(|e| format!("inkling2 layer {l} ln_1: {e}"))?;

            // fused qkv_proj
            self.lt
                .linear_bias(
                    stream,
                    self.ws.normed.as_ptr(),
                    lw.qkv_w.as_ptr(),
                    lw.qkv_b.as_ptr(),
                    self.ws.qkv.as_ptr(),
                    total_seq,
                    3 * h,
                    h,
                )
                .map_err(|e| format!("inkling2 layer {l} qkv_proj: {e}"))?;

            // 2D axial pairwise RoPE on q and k from strided qkv
            vk::rope_pairwise(
                stream,
                self.ws.qkv.as_ptr(),
                self.ws.q_rot.as_ptr(),
                self.ws.cos.as_ptr(),
                self.ws.sin.as_ptr(),
                total_seq,
                nh,
                hd,
                0,
                3 * h,
                0,
                h,
            )
            .map_err(|e| format!("inkling2 layer {l} rope q: {e}"))?;

            vk::rope_pairwise(
                stream,
                self.ws.qkv.as_ptr(),
                self.ws.k_rot.as_ptr(),
                self.ws.cos.as_ptr(),
                self.ws.sin.as_ptr(),
                total_seq,
                nh,
                hd,
                h,
                3 * h,
                0,
                h,
            )
            .map_err(|e| format!("inkling2 layer {l} rope k: {e}"))?;

            // Full non-causal per-image attention (including CLS token)
            vk::attn(
                stream,
                self.ws.q_rot.as_ptr(),
                self.ws.k_rot.as_ptr(),
                self.ws.qkv.as_ptr(),
                self.ws.cu.as_ptr(),
                self.ws.attn.as_ptr(),
                total_seq,
                nh,
                hd,
                num_images,
                max_seg_len,
                0,
                h,
                0,
                h,
                2 * h,
                3 * h,
                scale,
            )
            .map_err(|e| format!("inkling2 layer {l} attn: {e}"))?;

            // out_proj + ls_1 residual
            let ow = self.store.device_ptr(lw.o_w)?;
            let ob = self.store.device_ptr(lw.o_b)?;
            self.lt
                .linear_bias(
                    stream,
                    self.ws.attn.as_ptr(),
                    ow,
                    ob,
                    self.ws.proj.as_ptr(),
                    total_seq,
                    h,
                    h,
                )
                .map_err(|e| format!("inkling2 layer {l} out_proj: {e}"))?;

            let ls1 = self.store.device_ptr(lw.ls1_gamma)?;
            vk::layerscale_add(
                stream,
                self.ws.proj.as_ptr(),
                ls1,
                self.ws.hidden.as_ptr(),
                total_seq,
                h,
            )
            .map_err(|e| format!("inkling2 layer {l} ls_1: {e}"))?;

            // ln_2
            let w = self.store.device_ptr(lw.ln2_w)?;
            let b = self.store.device_ptr(lw.ln2_b)?;
            vk::layernorm(
                stream,
                self.ws.hidden.as_ptr(),
                w,
                b,
                self.ws.normed.as_ptr(),
                total_seq,
                h,
                eps,
            )
            .map_err(|e| format!("inkling2 layer {l} ln_2: {e}"))?;

            // mlp: c_fc -> gelu_erf -> c_proj
            let fc1_w = self.store.device_ptr(lw.fc1_w)?;
            let fc1_b = self.store.device_ptr(lw.fc1_b)?;
            self.lt
                .linear_bias(
                    stream,
                    self.ws.normed.as_ptr(),
                    fc1_w,
                    fc1_b,
                    self.ws.fc1.as_ptr(),
                    total_seq,
                    inter,
                    h,
                )
                .map_err(|e| format!("inkling2 layer {l} c_fc: {e}"))?;

            let n_act = total_seq * inter;
            if self.wrong_act_for_test {
                vk::silu(stream, self.ws.fc1.as_ptr(), n_act)
            } else if self.cfg.use_gelu_tanh {
                vk::gelu_tanh(stream, self.ws.fc1.as_ptr(), n_act)
            } else {
                vk::gelu_erf(stream, self.ws.fc1.as_ptr(), n_act)
            }
            .map_err(|e| format!("inkling2 layer {l} act: {e}"))?;

            let fc2_w = self.store.device_ptr(lw.fc2_w)?;
            let fc2_b = self.store.device_ptr(lw.fc2_b)?;
            self.lt
                .linear_bias(
                    stream,
                    self.ws.fc1.as_ptr(),
                    fc2_w,
                    fc2_b,
                    self.ws.mlp.as_ptr(),
                    total_seq,
                    h,
                    inter,
                )
                .map_err(|e| format!("inkling2 layer {l} c_proj: {e}"))?;

            let ls2 = self.store.device_ptr(lw.ls2_gamma)?;
            vk::layerscale_add(
                stream,
                self.ws.mlp.as_ptr(),
                ls2,
                self.ws.hidden.as_ptr(),
                total_seq,
                h,
            )
            .map_err(|e| format!("inkling2 layer {l} ls_2: {e}"))?;
        }

        // 7. Drop CLS & Merger: gather patches -> proj_in -> gelu_erf -> proj_out
        vk::gather_patches(
            stream,
            self.ws.hidden.as_ptr(),
            self.ws.patch_index.as_ptr(),
            self.ws.patch_states.as_ptr(),
            num_patches,
            h,
        )
        .map_err(|e| format!("inkling2 gather_patches: {e}"))?;

        let merged_dim = self.cfg.merged_input_dim();
        let proj_h = self.cfg.projection_hidden_dim;
        let text_h = self.cfg.text_hidden_size;

        self.linear_opt_bias(
            stream,
            self.ws.patch_states.as_ptr(),
            (self.weights.proj_in_w, self.weights.proj_in_b),
            self.ws.proj_hidden.as_ptr(),
            [total_tokens, proj_h, merged_dim],
            "inkling2 proj_in",
        )?;

        vk::gelu_erf(stream, self.ws.proj_hidden.as_ptr(), total_tokens * proj_h)
            .map_err(|e| format!("inkling2 merger gelu_erf: {e}"))?;

        self.linear_opt_bias(
            stream,
            self.ws.proj_hidden.as_ptr(),
            (self.weights.proj_out_w, self.weights.proj_out_b),
            self.ws.mout.as_ptr(),
            [total_tokens, text_h, proj_h],
            "inkling2 proj_out",
        )?;

        Ok(total_tokens)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use tenyak_model::{ModelConfig, StoreOptions, StorePolicy, VisionArchConfig};

    #[test]
    fn bilinear_taps_align_corners_false_matches_reference() {
        // Identity size == side: exact unit weights on diagonal.
        for idx in 0..4 {
            let (taps, weights) = bilinear_taps_align_corners_false(idx, 4, 4);
            assert_eq!(taps[0], idx);
            assert!((weights[0] - 1.0).abs() < 1e-6);
            assert!(weights[1].abs() < 1e-6);
        }

        // Upsampling 32 -> 64: border-clamped endpoints and unit weight sum.
        let (t0, w0) = bilinear_taps_align_corners_false(0, 64, 32);
        assert_eq!(t0, [0, 0]);
        assert!((w0[0] + w0[1] - 1.0).abs() < 1e-6);

        let (t_end, w_end) = bilinear_taps_align_corners_false(63, 64, 32);
        assert_eq!(t_end, [31, 31]);
        assert!((w_end[0] + w_end[1] - 1.0).abs() < 1e-6);

        // Downsampling 32 -> 24 (640x480 image height = 12 * 2 = 24 patches).
        let (t_first, w_first) = bilinear_taps_align_corners_false(0, 24, 32);
        assert_eq!(t_first, [0, 1]);
        assert!((w_first[0] - 5.0 / 6.0).abs() < 1e-6);
        assert!((w_first[1] - 1.0 / 6.0).abs() < 1e-6);

        for i in 0..24 {
            let (_, w) = bilinear_taps_align_corners_false(i, 24, 32);
            assert!((w[0] + w[1] - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn build_rope_cos_sin_layout_and_values() {
        for head_dim in [32usize, 64usize] {
            let spatial_dim = head_dim / 2;
            let half = spatial_dim / 2;
            let positions = vec![(0, 0), (1, 1), (3, 7)];
            let (cos, sin) = build_rope_cos_sin(head_dim, ROPE_THETA, &positions);
            assert_eq!(cos.len(), positions.len() * head_dim);
            assert_eq!(sin.len(), positions.len() * head_dim);

            // CLS at (0, 0) -> cos = 1, sin = 0
            for d in 0..head_dim {
                assert_eq!(cos[d], 1.0);
                assert_eq!(sin[d], 0.0);
            }

            // Patch (row=2, col=6) -> 1-indexed position_id = (3, 7).
            // Width (7) comes first in 0..spatial_dim, height (3) in spatial_dim..head_dim,
            // each repeated across (2k, 2k+1).
            let off = 2 * head_dim;
            for j in 0..half {
                let inv = (1.0 / ROPE_THETA.powf((2 * j) as f64 / spatial_dim as f64)) as f32;
                let (sw, cw) = (7.0f32 * inv).sin_cos();
                let (sh, ch) = (3.0f32 * inv).sin_cos();

                assert!((cos[off + 2 * j] - cw).abs() < 1e-6);
                assert_eq!(cos[off + 2 * j], cos[off + 2 * j + 1]);
                assert!((sin[off + 2 * j] - sw).abs() < 1e-6);
                assert_eq!(sin[off + 2 * j], sin[off + 2 * j + 1]);

                assert!((cos[off + spatial_dim + 2 * j] - ch).abs() < 1e-6);
                assert_eq!(
                    cos[off + spatial_dim + 2 * j],
                    cos[off + spatial_dim + 2 * j + 1]
                );
                assert!((sin[off + spatial_dim + 2 * j] - sh).abs() < 1e-6);
                assert_eq!(
                    sin[off + spatial_dim + 2 * j],
                    sin[off + spatial_dim + 2 * j + 1]
                );
            }
        }
    }

    #[test]
    fn build_geometry_cls_and_merge_order() {
        let merge = 2usize;
        let eff_patch = 4usize;
        let channels = 3usize;
        let tok0 = 2usize; // [1, 1, 2] -> h=2, w=4 -> 8 patches + 1 CLS = 9
        let tok1 = 2usize; // [1, 2, 1] -> h=4, w=2 -> 8 patches + 1 CLS = 9
        let images = vec![
            ImageInput {
                pixel_values: vec![0.0; tok0 * eff_patch * eff_patch * channels],
                grid: [1, 1, 2],
            },
            ImageInput {
                pixel_values: vec![0.0; tok1 * eff_patch * eff_patch * channels],
                grid: [1, 2, 1],
            },
        ];
        let geo = build_geometry(&images, merge, 4, eff_patch, channels).unwrap();
        assert_eq!(geo.total_tokens, 4);
        assert_eq!(geo.num_patches, 16);
        assert_eq!(geo.total_seq, 18);
        assert_eq!(geo.cu_seqlens, vec![0, 9, 18]);
        assert_eq!(
            geo.patch_index,
            vec![1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14, 15, 16, 17]
        );
        // Image 0: CLS + merge-block-ordered (row+1, col+1)
        assert_eq!(
            &geo.positions[0..9],
            &[
                (0, 0),
                (1, 1),
                (1, 2),
                (2, 1),
                (2, 2),
                (1, 3),
                (1, 4),
                (2, 3),
                (2, 4),
            ]
        );
        // Image 1: CLS at index 9
        assert_eq!(geo.positions[9], (0, 0));
        assert_eq!(geo.positions[10], (1, 1));
        assert_eq!(geo.positions[14], (3, 1));
    }

    fn read_f32_bin(path: &Path) -> Vec<f32> {
        let bytes = std::fs::read(path).expect("read f32 bin");
        assert_eq!(bytes.len() % 4, 0);
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn read_i64_bin(path: &Path) -> Vec<i64> {
        let bytes = std::fs::read(path).expect("read i64 bin");
        assert_eq!(bytes.len() % 8, 0);
        bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect()
    }

    fn compare_metrics(got: &[f32], want: &[f32]) -> (f64, f64, f32) {
        assert_eq!(got.len(), want.len());
        let mut dot = 0.0f64;
        let mut norm_g = 0.0f64;
        let mut norm_w = 0.0f64;
        let mut diff_sq = 0.0f64;
        let mut max_abs = 0.0f32;
        for (&g, &w) in got.iter().zip(want.iter()) {
            let gf = g as f64;
            let wf = w as f64;
            dot += gf * wf;
            norm_g += gf * gf;
            norm_w += wf * wf;
            let d = gf - wf;
            diff_sq += d * d;
            max_abs = max_abs.max((g - w).abs());
        }
        let cos = dot / (norm_g.sqrt() * norm_w.sqrt());
        let rel_l2 = diff_sq.sqrt() / norm_w.sqrt();
        (cos, rel_l2, max_abs)
    }

    #[test]
    fn gpu_inkling2_vision_matches_oracle() {
        let _gpu_guard = crate::GPU_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let model_dir = root.join("models/inkling-2-mini");
        let oracle_dir = root.join("refdata/oracle/inkling2/real-mm-fp32-w4a4");
        if !model_dir.exists() || !oracle_dir.exists() {
            eprintln!(
                "skipping gpu_inkling2_vision_matches_oracle: missing {} or {}",
                model_dir.display(),
                oracle_dir.display()
            );
            return;
        }

        let mcfg = ModelConfig::from_dir(&model_dir).expect("load model config");
        let vcfg = match &mcfg.vision {
            Some(VisionArchConfig::Inkling2(v)) => v.clone(),
            other => panic!("expected Inkling2 vision config, got {other:?}"),
        };

        let pixel_values = read_f32_bin(&oracle_dir.join("pixel_values.bin"));
        let grid_raw = read_i64_bin(&oracle_dir.join("image_grid_thw.bin"));
        assert_eq!(grid_raw.len(), 3);
        let grid = [grid_raw[0] as u32, grid_raw[1] as u32, grid_raw[2] as u32];
        let want = read_f32_bin(&oracle_dir.join("vision_out.bin"));

        let policy = StorePolicy::from_config(&mcfg, false);
        let store = Arc::new(
            ModelStore::open_prefixed_with_policy(
                &model_dir,
                "model.visual.",
                policy,
                StoreOptions { include_mtp: false },
            )
            .expect("open vision store"),
        );

        let n_tokens = (grid[0] * grid[1] * grid[2]) as usize;
        let mut tower =
            Inkling2VisionTower::load(store, &vcfg, n_tokens).expect("load inkling2 vision tower");
        let stream = Stream::new().expect("create cuda stream");

        let images = vec![ImageInput { pixel_values, grid }];
        let got = tower.encode(&stream, &images).expect("encode");
        let (cos, rel_l2, max_abs) = compare_metrics(&got, &want);
        eprintln!(
            "inkling2 vision vs oracle: cos={cos:.6}, rel_l2={rel_l2:.6}, max_abs={max_abs:.6}"
        );
        assert!(cos > 0.999, "cosine similarity too low: {cos}");
        assert!(rel_l2 < 0.03, "relative L2 error too high: {rel_l2}");

        // encode_into must match encode bit-for-bit.
        let mut dev_out =
            DeviceBuf::new(n_tokens * tower.text_hidden_size() * 2).expect("alloc dev_out");
        let written = tower
            .encode_into(&stream, &images, &mut dev_out)
            .expect("encode_into");
        assert_eq!(written, n_tokens);
        let mut bits = vec![0u16; n_tokens * tower.text_hidden_size()];
        dev_out.copy_to_host(&mut bits).expect("copy dev_out");
        let got_into: Vec<f32> = bits.into_iter().map(bf16_to_f32).collect();
        assert_eq!(got, got_into);

        // Negative control: SiLU instead of GELU must diverge strongly.
        tower.set_wrong_act_for_test(true);
        let bad = tower.encode(&stream, &images).expect("encode wrong act");
        let (bad_cos, bad_rel_l2, _) = compare_metrics(&bad, &want);
        eprintln!(
            "inkling2 vision negative control (SiLU): cos={bad_cos:.6}, rel_l2={bad_rel_l2:.6}"
        );
        assert!(
            bad_rel_l2 > 0.1 || bad_cos < 0.99,
            "negative control failed to diverge: cos={bad_cos}, rel_l2={bad_rel_l2}"
        );
    }
}
