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

use tenyak_cuda::bufspec::{
    check_drift, observe_device, BufAllocError, BufCursor, BufObservation, BufRow, BufTable,
};
use tenyak_cuda::{
    bf16_to_f32, memcpy_async, vision as vk, DeviceBuf, Event, Lt, Stream,
    MEMCPY_DEVICE_TO_DEVICE, MEMCPY_HOST_TO_DEVICE,
};
use tenyak_model::{Dtype, Inkling2VisionConfig, ModelStore};

use crate::runner::ImageInput;

const ROPE_THETA: f64 = 10_000.0;

#[derive(Debug, Clone)]
pub(crate) struct Inkling2TowerCfg {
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
    pub(crate) fn from_config(cfg: &Inkling2VisionConfig) -> Result<Self, String> {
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

            let mut qkv_b_host = Vec::with_capacity(3 * h * 2);
            qkv_b_host.extend_from_slice(store.host_bytes(q_b));
            qkv_b_host.extend_from_slice(store.host_bytes(k_b));
            qkv_b_host.extend_from_slice(store.host_bytes(v_b));

            // the layer's two derived copies, in allocation order
            let layer = layer_specs(qkv_w_host.len(), qkv_b_host.len());
            let mut lcur = layer.cursor().map_err(|e| e.to_string())?;
            let qkv_w = alloc(&mut lcur, "qkv_w", "inkling2 vision qkv_w")?;
            let qkv_b = alloc(&mut lcur, "qkv_b", "inkling2 vision qkv_b")?;
            lcur.finish().map_err(|e| e.to_string())?;
            let layer_observed = [
                observe_device("qkv_w", None, &qkv_w, None),
                observe_device("qkv_b", None, &qkv_b, None),
            ];
            check_drift("inkling2 vision layer", layer.rows(), &layer_observed)
                .map_err(|e| e.to_string())?;
            qkv_w
                .copy_from_host(&qkv_w_host)
                .map_err(|e| format!("inkling2 vision qkv_w H2D: {e}"))?;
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

/// The ordered workspace rows for a vision tower configured for `max_tokens`
/// merged image tokens.  Pure: metadata only, no GPU allocation.
pub(crate) fn vision_workspace_rows(
    cfg: &Inkling2VisionConfig,
    max_tokens: usize,
) -> Result<Vec<BufRow>, String> {
    let tc = Inkling2TowerCfg::from_config(cfg)?;
    Ok(Inkling2Workspace::specs(&tc, max_tokens))
}

/// The derived fused per-layer weight copies (`qkv_w`, `qkv_b`), one pair per
/// vision layer, as rows.  Pure: derived from the config's shapes.
pub(crate) fn vision_weight_rows(cfg: &Inkling2VisionConfig) -> Result<Vec<BufRow>, String> {
    let tc = Inkling2TowerCfg::from_config(cfg)?;
    let h = tc.hidden_size;
    let mut rows = Vec::with_capacity(2 * tc.num_hidden_layers);
    for _ in 0..tc.num_hidden_layers {
        let table = layer_specs(3 * h * h * 2, 3 * h * 2);
        rows.extend(table.rows().iter().copied());
    }
    Ok(rows)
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

/// Every Inkling vision buffer is at least this long.
const FLOOR: usize = 256;

/// Allocate the next device row, keeping the owner's error context.
fn alloc(cur: &mut BufCursor<'_>, name: &'static str, what: &str) -> Result<DeviceBuf, String> {
    cur.alloc_device(name, None).map_err(|e| match e {
        BufAllocError::Cuda { row, code } => {
            format!("alloc {what} ({} bytes): {code}", row.spec.bytes)
        }
        other => other.to_string(),
    })
}

/// The two fused copies one physical layer allocates, in allocation order.
fn layer_specs(qkv_w_bytes: usize, qkv_b_bytes: usize) -> BufTable {
    BufTable::from_rows(
        "inkling2 vision layer",
        [
            BufRow::device("qkv_w", qkv_w_bytes.max(FLOOR)),
            BufRow::device("qkv_b", qkv_b_bytes.max(FLOOR)),
        ],
    )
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
    /// The rows [`Self::new`] allocates, in allocation order.  `cap_seq` is
    /// `patches + max(tokens, 16)`: the CLS / frame tokens extend the patch
    /// rows, so the per-token buffers are sized for the longer sequence.
    fn specs(cfg: &Inkling2TowerCfg, max_tokens: usize) -> Vec<BufRow> {
        let tok = max_tokens.max(1);
        let mm = cfg.adapter_merge_size * cfg.adapter_merge_size;
        let max_patches = tok * mm;
        let cap_seq = max_patches + tok.max(16);
        let h = cfg.hidden_size;
        let eff = cfg.eff_patch_size();
        let bf = |rows: usize, cols: usize| rows * cols * 2;
        let f = |bytes: usize| bytes.max(FLOOR);
        vec![
            BufRow::device("pixel_f32", f(tok * eff * eff * cfg.num_channels * 4)),
            BufRow::device("patches", f(bf(max_patches, cfg.patch_elems()))),
            BufRow::device("patch_emb", f(bf(max_patches, h))),
            BufRow::device("pos_emb", f(bf(max_patches, h))),
            BufRow::device("patch_states", f(bf(max_patches, h))),
            BufRow::device("hidden", f(bf(cap_seq, h))),
            BufRow::device("normed", f(bf(cap_seq, h))),
            BufRow::device("qkv", f(bf(cap_seq, 3 * h))),
            BufRow::device("q_rot", f(bf(cap_seq, h))),
            BufRow::device("k_rot", f(bf(cap_seq, h))),
            BufRow::device("attn", f(bf(cap_seq, h))),
            BufRow::device("proj", f(bf(cap_seq, h))),
            BufRow::device("fc1", f(bf(cap_seq, cfg.intermediate_size))),
            BufRow::device("mlp", f(bf(cap_seq, h))),
            BufRow::device("cos", f(cap_seq * cfg.head_dim * 4)),
            BufRow::device("sin", f(cap_seq * cfg.head_dim * 4)),
            BufRow::device("idx", f(max_patches * 4 * 4)),
            BufRow::device("iw", f(max_patches * 4 * 4)),
            BufRow::device("patch_index", f(max_patches * 4)),
            BufRow::device("cu", f(1024 * 4)),
            BufRow::device("proj_hidden", f(bf(tok, cfg.projection_hidden_dim))),
            BufRow::device("mout", f(bf(tok, cfg.text_hidden_size))),
        ]
    }

    /// The rows [`Self::ensure_seq_capacity`] replaces, in replacement order:
    /// the eleven per-sequence buffers, never `cu` (which grows on its own).
    fn seq_specs(cfg: &Inkling2TowerCfg, total_seq: usize) -> Vec<BufRow> {
        let h = cfg.hidden_size;
        let bf = |rows: usize, cols: usize| rows * cols * 2;
        let f = |bytes: usize| bytes.max(FLOOR);
        vec![
            BufRow::device("hidden", f(bf(total_seq, h))),
            BufRow::device("normed", f(bf(total_seq, h))),
            BufRow::device("qkv", f(bf(total_seq, 3 * h))),
            BufRow::device("q_rot", f(bf(total_seq, h))),
            BufRow::device("k_rot", f(bf(total_seq, h))),
            BufRow::device("attn", f(bf(total_seq, h))),
            BufRow::device("proj", f(bf(total_seq, h))),
            BufRow::device("fc1", f(bf(total_seq, cfg.intermediate_size))),
            BufRow::device("mlp", f(bf(total_seq, h))),
            BufRow::device("cos", f(total_seq * cfg.head_dim * 4)),
            BufRow::device("sin", f(total_seq * cfg.head_dim * 4)),
        ]
    }

    /// The live buffers in the order [`Self::specs`] asks for them.
    fn buffers(&self) -> Vec<(&'static str, &DeviceBuf)> {
        vec![
            ("pixel_f32", &self.pixel_f32),
            ("patches", &self.patches),
            ("patch_emb", &self.patch_emb),
            ("pos_emb", &self.pos_emb),
            ("patch_states", &self.patch_states),
            ("hidden", &self.hidden),
            ("normed", &self.normed),
            ("qkv", &self.qkv),
            ("q_rot", &self.q_rot),
            ("k_rot", &self.k_rot),
            ("attn", &self.attn),
            ("proj", &self.proj),
            ("fc1", &self.fc1),
            ("mlp", &self.mlp),
            ("cos", &self.cos),
            ("sin", &self.sin),
            ("idx", &self.idx),
            ("iw", &self.iw),
            ("patch_index", &self.patch_index),
            ("cu", &self.cu),
            ("proj_hidden", &self.proj_hidden),
            ("mout", &self.mout),
        ]
    }

    fn new(cfg: &Inkling2TowerCfg, max_tokens: usize) -> Result<Self, String> {
        let tok = max_tokens.max(1);
        let mm = cfg.adapter_merge_size * cfg.adapter_merge_size;
        let cap_seq = tok * mm + tok.max(16);
        let table = BufTable::from_rows("inkling2 vision workspace", Self::specs(cfg, max_tokens));
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let ws = Self {
            cap_seq,
            pixel_f32: alloc(&mut cur, "pixel_f32", "inkling2 vision pixel_f32")?,
            patches: alloc(&mut cur, "patches", "inkling2 vision patches")?,
            patch_emb: alloc(&mut cur, "patch_emb", "inkling2 vision patch_emb")?,
            pos_emb: alloc(&mut cur, "pos_emb", "inkling2 vision pos_emb")?,
            patch_states: alloc(&mut cur, "patch_states", "inkling2 vision patch_states")?,
            hidden: alloc(&mut cur, "hidden", "inkling2 vision hidden")?,
            normed: alloc(&mut cur, "normed", "inkling2 vision normed")?,
            qkv: alloc(&mut cur, "qkv", "inkling2 vision qkv")?,
            q_rot: alloc(&mut cur, "q_rot", "inkling2 vision q_rot")?,
            k_rot: alloc(&mut cur, "k_rot", "inkling2 vision k_rot")?,
            attn: alloc(&mut cur, "attn", "inkling2 vision attn")?,
            proj: alloc(&mut cur, "proj", "inkling2 vision proj")?,
            fc1: alloc(&mut cur, "fc1", "inkling2 vision fc1")?,
            mlp: alloc(&mut cur, "mlp", "inkling2 vision mlp")?,
            cos: alloc(&mut cur, "cos", "inkling2 vision cos")?,
            sin: alloc(&mut cur, "sin", "inkling2 vision sin")?,
            idx: alloc(&mut cur, "idx", "inkling2 vision idx")?,
            iw: alloc(&mut cur, "iw", "inkling2 vision iw")?,
            patch_index: alloc(&mut cur, "patch_index", "inkling2 vision patch_index")?,
            cu: alloc(&mut cur, "cu", "inkling2 vision cu")?,
            proj_hidden: alloc(&mut cur, "proj_hidden", "inkling2 vision proj_hidden")?,
            mout: alloc(&mut cur, "mout", "inkling2 vision mout")?,
        };
        cur.finish().map_err(|e| e.to_string())?;
        // the observations come from the live buffers alone: a buffer the
        // table does not know about is drift, not a truncated zip
        check_drift("inkling2 vision workspace", table.rows(), &ws.observations())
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
        let table = BufTable::from_rows("inkling2 vision sequence", Self::seq_specs(cfg, total_seq));
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let hidden = alloc(&mut cur, "hidden", "inkling2 vision hidden")?;
        let normed = alloc(&mut cur, "normed", "inkling2 vision normed")?;
        let qkv = alloc(&mut cur, "qkv", "inkling2 vision qkv")?;
        let q_rot = alloc(&mut cur, "q_rot", "inkling2 vision q_rot")?;
        let k_rot = alloc(&mut cur, "k_rot", "inkling2 vision k_rot")?;
        let attn = alloc(&mut cur, "attn", "inkling2 vision attn")?;
        let proj = alloc(&mut cur, "proj", "inkling2 vision proj")?;
        let fc1 = alloc(&mut cur, "fc1", "inkling2 vision fc1")?;
        let mlp = alloc(&mut cur, "mlp", "inkling2 vision mlp")?;
        let cos = alloc(&mut cur, "cos", "inkling2 vision cos")?;
        let sin = alloc(&mut cur, "sin", "inkling2 vision sin")?;
        cur.finish().map_err(|e| e.to_string())?;
        let grown = [
            ("hidden", &hidden),
            ("normed", &normed),
            ("qkv", &qkv),
            ("q_rot", &q_rot),
            ("k_rot", &k_rot),
            ("attn", &attn),
            ("proj", &proj),
            ("fc1", &fc1),
            ("mlp", &mlp),
            ("cos", &cos),
            ("sin", &sin),
        ];
        // the observations come from the live buffers alone: a buffer the
        // table does not know about is drift, not a truncated zip
        let observed: Vec<BufObservation> = grown
            .iter()
            .map(|(name, buf)| observe_device(name, None, buf, None))
            .collect();
        check_drift("inkling2 vision sequence", table.rows(), &observed)
            .map_err(|e| e.to_string())?;
        self.hidden = hidden;
        self.normed = normed;
        self.qkv = qkv;
        self.q_rot = q_rot;
        self.k_rot = k_rot;
        self.attn = attn;
        self.proj = proj;
        self.fc1 = fc1;
        self.mlp = mlp;
        self.cos = cos;
        self.sin = sin;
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
            let table =
                BufTable::from_rows("inkling2 vision cu", [BufRow::device("cu", cu_bytes.max(FLOOR))]);
            let mut cur = table.cursor().map_err(|e| e.to_string())?;
            let cu = alloc(&mut cur, "cu", "inkling2 vision cu")?;
            cur.finish().map_err(|e| e.to_string())?;
            self.ws.cu = cu;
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
}

#[cfg(test)]
mod bufspec_c4_tests {
    //! CPU only: the Inkling vision workspace, its sequence regrowth and the
    //! per-layer fused copies.
    use super::*;
    use tenyak_cuda::bufspec::BufBacking;

    fn cfg() -> Inkling2TowerCfg {
        Inkling2TowerCfg {
            num_hidden_layers: 2,
            hidden_size: 64,
            intermediate_size: 128,
            num_heads: 4,
            head_dim: 16,
            native_patch_size: 2,
            adapter_merge_size: 2,
            num_channels: 3,
            posemb_grid_size: 4,
            projection_hidden_dim: 32,
            text_hidden_size: 48,
            projector_bias: true,
            layer_norm_eps: 1e-6,
            use_gelu_tanh: true,
        }
    }

    /// 22 device roots in allocation order: `cap_seq` is patches + max(tokens,
    /// 16), so the CLS / frame tokens have room.
    #[test]
    fn bufspec_inkling2_vision_workspace_table() {
        let c = cfg();
        for t in [0usize, 1, 15, 16, 17, 512] {
            let ctx = format!("t={t}");
            let rows = Inkling2Workspace::specs(&c, t);
            let table = BufTable::from_rows("inkling2 vision workspace", rows.clone());
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(rows.len(), 22, "{ctx}");
            let tok = t.max(1);
            let patches = tok * 2 * 2;
            let cap_seq = patches + tok.max(16);
            let h = c.hidden_size;
            let eff = 2 * 2;
            let want = [
                tok * eff * eff * 3 * 4,
                patches * (3 * 2 * 2) * 2,
                patches * h * 2,
                patches * h * 2,
                patches * h * 2,
                cap_seq * h * 2,
                cap_seq * h * 2,
                cap_seq * 3 * h * 2,
                cap_seq * h * 2,
                cap_seq * h * 2,
                cap_seq * h * 2,
                cap_seq * h * 2,
                cap_seq * 128 * 2,
                cap_seq * h * 2,
                cap_seq * 16 * 4,
                cap_seq * 16 * 4,
                patches * 16,
                patches * 16,
                patches * 4,
                4096,
                tok * 32 * 2,
                tok * 48 * 2,
            ];
            for (row, w) in rows.iter().zip(want) {
                assert_eq!(row.spec.bytes, w.max(256), "{ctx}: {}", row.spec.name);
            }
            let sum: usize = want.iter().map(|&b| b.max(256)).sum();
            assert_eq!(table.total(BufBacking::Device).unwrap(), sum, "{ctx}");
        }
    }

    /// The sequence regrowth replaces the eleven per-sequence buffers, in
    /// order, and never `cu`.
    #[test]
    fn bufspec_inkling2_vision_sequence_table() {
        let c = cfg();
        for seq in [17usize, 64, 1000] {
            let ctx = format!("seq={seq}");
            let rows = Inkling2Workspace::seq_specs(&c, seq);
            let table = BufTable::from_rows("inkling2 vision sequence", rows.clone());
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(rows.len(), 11, "{ctx}");
            let names: Vec<&str> = rows.iter().map(|r| r.spec.name).collect();
            assert_eq!(
                names,
                ["hidden", "normed", "qkv", "q_rot", "k_rot", "attn", "proj", "fc1", "mlp", "cos", "sin"],
                "{ctx}"
            );
            let h = c.hidden_size;
            let want = [
                seq * h * 2,
                seq * h * 2,
                seq * 3 * h * 2,
                seq * h * 2,
                seq * h * 2,
                seq * h * 2,
                seq * h * 2,
                seq * 128 * 2,
                seq * h * 2,
                seq * 16 * 4,
                seq * 16 * 4,
            ];
            for (row, w) in rows.iter().zip(want) {
                assert_eq!(row.spec.bytes, w.max(256), "{ctx}: {}", row.spec.name);
            }
        }
    }

    /// One physical layer's two derived copies, with the 256-byte floor.
    #[test]
    fn bufspec_inkling2_vision_layer_table() {
        for (w, b) in [(3 * 64 * 64 * 2usize, 3 * 64 * 2usize), (1, 1)] {
            let ctx = format!("w={w} b={b}");
            let table = layer_specs(w, b);
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(table.rows().len(), 2, "{ctx}");
            assert_eq!(table.rows()[0].spec.bytes, w.max(256), "{ctx}");
            assert_eq!(table.rows()[1].spec.bytes, b.max(256), "{ctx}");
            assert_eq!(table.total(BufBacking::Device).unwrap(), w.max(256) + b.max(256), "{ctx}");
        }
    }
}
