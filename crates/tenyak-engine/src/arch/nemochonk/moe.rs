//! NemoChonk latent-shortcut routed experts: stacked router/latent matrix,
//! sigmoid+bias top-k, MXFP4 experts with MXFP8 inputs, deterministic weighted
//! sum, the latent RMS norm, and the BF16 up projection.

use std::ffi::c_void;
use std::ptr;

use tenyak_cuda::bufspec::{BufRow, BufTable};
use tenyak_cuda::coded::{CodedMat, W};
use tenyak_cuda::{inkling2, inkling2_mma, kernels, nemochonk, DeviceBuf, Lt, Stream};
use tenyak_model::nemochonk::NemoConfig as C;
use tenyak_model::ModelStore;

use super::cuda;

const DECODE_BM: usize = 16;
const PREFILL_BM: usize = 128;
const ROUTED_SCALE: f32 = 3.16;

#[derive(Clone, Copy)]
pub(crate) struct MoeWeights {
    pub(crate) input: usize,
    pub(crate) bias: usize,
    pub(crate) routed_norm: usize,
    pub(crate) up: usize,
    pub(crate) w1_q: usize,
    pub(crate) w1_s: usize,
    pub(crate) w2_q: usize,
    pub(crate) w2_s: usize,
    pub hidden: usize,
    pub experts: usize,
    pub topk: usize,
    pub inter: usize,
    pub latent: usize,
}

impl MoeWeights {
    /// Resolve a MoE layer's weights from a name prefix such as `layers.5` or
    /// `mtp_layers.0`.
    pub(crate) fn resolve(store: &ModelStore, prefix: &str, cfg: &C) -> Result<Self, String> {
        let id = |name: &str| {
            store
                .require(&format!("{prefix}.{name}"))
                .map(|t| t.id)
        };
        Ok(Self {
            input: id("moe_input.weight")?,
            bias: id("router_biases")?,
            routed_norm: id("routed_expert_norm.weight")?,
            up: id("routed_expert_up_proj.weight")?,
            w1_q: id("experts.w1.weight")?,
            w1_s: id("experts.w1.weight_scale")?,
            w2_q: id("experts.w2.weight")?,
            w2_s: id("experts.w2.weight_scale")?,
            hidden: cfg.hidden,
            experts: cfg.experts,
            topk: cfg.expert_topk,
            inter: cfg.expert_hidden,
            latent: cfg.expert_latent,
        })
    }
}

pub(crate) struct MoeWorkspace {
    pub(crate) capacity: usize,
    pub(crate) hidden: usize,
    pub(crate) experts: usize,
    pub(crate) topk: usize,
    pub(crate) inter: usize,
    pub(crate) latent: usize,
    pub(crate) router_logits: DeviceBuf,
    pub(crate) stacked_tmp: DeviceBuf,
    pub(crate) latent_in: DeviceBuf,
    pub(crate) xq: DeviceBuf,
    pub(crate) xs: DeviceBuf,
    pub(crate) topk_ids: DeviceBuf,
    pub(crate) topk_weights: DeviceBuf,
    pub(crate) dst2src: DeviceBuf,
    pub(crate) src2dst: DeviceBuf,
    pub(crate) pair_token: DeviceBuf,
    pub(crate) expert_count: DeviceBuf,
    pub(crate) expert_offset: DeviceBuf,
    pub(crate) tile_expert: DeviceBuf,
    pub(crate) tile_start: DeviceBuf,
    pub(crate) tile_count: DeviceBuf,
    pub(crate) expert_list: DeviceBuf,
    pub(crate) used_count: DeviceBuf,
    pub(crate) mid_q: DeviceBuf,
    pub(crate) mid_s: DeviceBuf,
    pub(crate) act_mask: DeviceBuf,
    pub(crate) y2: DeviceBuf,
    pub(crate) latent_sum: DeviceBuf,
    pub(crate) normed: DeviceBuf,
    pub(crate) routed_out: DeviceBuf,
}

impl MoeWorkspace {
    pub(crate) fn specs(cfg: &C, capacity: usize) -> BufTable {
        assert!(capacity >= 1);
        let (h, e, k, i, l) = (
            cfg.hidden,
            cfg.experts,
            cfg.expert_topk,
            cfg.expert_hidden,
            cfg.expert_latent,
        );
        let p = capacity * k;
        let dec = capacity.min(crate::ROW_INVARIANT_MAX_T);
        let p_dec = dec * k;
        let tiles = (e + p.div_ceil(PREFILL_BM)).max(e + p_dec.div_ceil(DECODE_BM)).max(1);
        let list_len = 3 * p_dec.max(1);
        BufTable::from_rows(
            "nemochonk MoE",
            [
                BufRow::device("router_logits", capacity * e * 4),
                BufRow::device("stacked_tmp", capacity * (e + l) * 4),
                BufRow::device("latent_in", capacity * l * 2),
                BufRow::device("xq", capacity * l),
                BufRow::device("xs", capacity * (l / 32)),
                BufRow::device("topk_ids", p * 4),
                BufRow::device("topk_weights", p * 4),
                BufRow::device("dst2src", p * 4),
                BufRow::device("src2dst", p * 4),
                BufRow::device("pair_token", p * 4),
                BufRow::device("expert_count", e * 4),
                BufRow::device("expert_offset", (e + 1) * 4),
                BufRow::device("tile_expert", tiles * 4),
                BufRow::device("tile_start", tiles * 4),
                BufRow::device("tile_count", tiles * 4),
                BufRow::device("expert_list", list_len * 4),
                BufRow::device("used_count", 4),
                BufRow::device("mid_q", p * i),
                BufRow::device("mid_s", p * (i / 32)),
                BufRow::device("act_mask", p_dec.max(1) * (i / 32) * 4),
                BufRow::device("y2", p.max(p_dec * 4) * l * 4),
                BufRow::device("latent_sum", capacity * l * 4),
                BufRow::device("normed", capacity * l * 2),
                BufRow::device("routed_out", capacity * h * 2),
            ],
        )
    }

    pub(crate) fn new(cfg: &C, capacity: usize) -> Result<Self, String> {
        let table = Self::specs(cfg, capacity);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        macro_rules! alloc {
            ($name:literal) => {
                cur.alloc_device($name, None).map_err(|e| e.to_string())?
            };
        }
        let router_logits = alloc!("router_logits");
        let stacked_tmp = alloc!("stacked_tmp");
        let latent_in = alloc!("latent_in");
        let xq = alloc!("xq");
        let xs = alloc!("xs");
        let topk_ids = alloc!("topk_ids");
        let topk_weights = alloc!("topk_weights");
        let dst2src = alloc!("dst2src");
        let src2dst = alloc!("src2dst");
        let pair_token = alloc!("pair_token");
        let expert_count = alloc!("expert_count");
        let expert_offset = alloc!("expert_offset");
        let tile_expert = alloc!("tile_expert");
        let tile_start = alloc!("tile_start");
        let tile_count = alloc!("tile_count");
        let expert_list = alloc!("expert_list");
        let used_count = alloc!("used_count");
        let mid_q = alloc!("mid_q");
        let mid_s = alloc!("mid_s");
        let act_mask = alloc!("act_mask");
        let y2 = alloc!("y2");
        let latent_sum = alloc!("latent_sum");
        let normed = alloc!("normed");
        let routed_out = alloc!("routed_out");
        cur.finish().map_err(|e| e.to_string())?;
        Ok(Self {
            capacity,
            hidden: cfg.hidden,
            experts: cfg.experts,
            topk: cfg.expert_topk,
            inter: cfg.expert_hidden,
            latent: cfg.expert_latent,
            router_logits,
            stacked_tmp,
            latent_in,
            xq,
            xs,
            topk_ids,
            topk_weights,
            dst2src,
            src2dst,
            pair_token,
            expert_count,
            expert_offset,
            tile_expert,
            tile_start,
            tile_count,
            expert_list,
            used_count,
            mid_q,
            mid_s,
            act_mask,
            y2,
            latent_sum,
            normed,
            routed_out,
        })
    }

    fn w(store: &ModelStore, id: usize) -> Result<*mut c_void, String> {
        store.device_ptr(id)
    }

    fn check(&self, weights: &MoeWeights, rows: usize, max_rows: usize) {
        assert!(self.capacity >= max_rows);
        assert!(rows >= 1 && rows <= max_rows);
        assert_eq!(weights.hidden, self.hidden);
        assert_eq!(weights.experts, self.experts);
        assert_eq!(weights.topk, self.topk);
        assert_eq!(weights.inter, self.inter);
        assert_eq!(weights.latent, self.latent);
    }

    pub(crate) fn fill_table(store: &ModelStore, weights: &MoeWeights, table: &DeviceBuf) -> Result<(), String> {
        let base = |id: usize| -> Result<u64, String> {
            Ok(store.device_ptr(id)? as usize as u64)
        };
        let (w1q, w1s, w2q, w2s) = (
            base(weights.w1_q)?,
            base(weights.w1_s)?,
            base(weights.w2_q)?,
            base(weights.w2_s)?,
        );
        let s1q = (weights.inter * (weights.latent / 2)) as u64;
        let s1s = (weights.inter * (weights.latent / 32)) as u64;
        let s2q = (weights.latent * (weights.inter / 2)) as u64;
        let s2s = (weights.latent * (weights.inter / 32)) as u64;
        let mut ptrs = Vec::with_capacity(4 * weights.experts);
        for e in 0..weights.experts as u64 {
            ptrs.push(w1q + e * s1q);
            ptrs.push(w1s + e * s1s);
            ptrs.push(w2q + e * s2q);
            ptrs.push(w2s + e * s2s);
        }
        table.copy_from_host(&ptrs).map_err(|e| e.to_string())
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn router_latent_decode(
        &self,
        stream: &Stream,
        store: &ModelStore,
        weights: &MoeWeights,
        coded: Option<&CodedMat>,
        shortcut: *const c_void,
        router_out: *mut f32,
        latent_out: *mut c_void,
        rows: usize,
    ) -> Result<(), String> {
        self.check(
            weights,
            rows,
            self.capacity.min(crate::ROW_INVARIANT_MAX_T),
        );
        if let Some(cm) = coded {
            if cm.n == self.experts + self.latent && cm.k == self.hidden {
                cuda("MoE ", 
                    "router/latent decode coded",
                    nemochonk::stacked_decode_coded(
                        stream,
                        shortcut,
                        cm.cw,
                        cm.rawtab,
                        cm.base,
                        cm.ks,
                        cm.nblk,
                        router_out,
                        latent_out,
                        rows,
                        self.experts,
                        self.latent,
                        self.hidden,
                    ),
                )?;
                return Ok(());
            }
        }
        cuda("MoE ", 
            "router/latent decode",
            nemochonk::stacked_decode(
                stream,
                shortcut,
                Self::w(store, weights.input)?,
                router_out,
                latent_out,
                rows,
                self.experts,
                self.latent,
                self.hidden,
            ),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn router_latent_prefill(
        &self,
        stream: &Stream,
        lt: &Lt,
        store: &ModelStore,
        weights: &MoeWeights,
        shortcut: *const c_void,
        router_out: *mut f32,
        latent_out: *mut c_void,
        rows: usize,
    ) -> Result<(), String> {
        self.check(weights, rows, self.capacity);
        lt.gemm_bf16_f32(
            stream,
            shortcut,
            Self::w(store, weights.input)?,
            self.stacked_tmp.as_ptr() as *mut f32,
            rows,
            self.experts + self.latent,
            self.hidden,
        )
        .map_err(|e| format!("NemoChonk MoE prefill router GEMM: CUDA error {e}"))?;
        cuda("MoE ", 
            "stacked split",
            nemochonk::stacked_split(
                stream,
                self.stacked_tmp.as_ptr() as *const f32,
                router_out,
                latent_out,
                rows,
                self.experts,
                self.latent,
            ),
        )
    }

    pub(crate) fn route(
        &self,
        stream: &Stream,
        store: &ModelStore,
        weights: &MoeWeights,
        router_logits: *const f32,
        ids: *mut i32,
        wts: *mut f32,
        rows: usize,
    ) -> Result<(), String> {
        let bias = Self::w(store, weights.bias)? as *const f32;
        self.topk(stream, router_logits, bias, ids, wts, rows)
    }

    fn topk(
        &self,
        stream: &Stream,
        router_logits: *const f32,
        bias: *const f32,
        ids: *mut i32,
        wts: *mut f32,
        rows: usize,
    ) -> Result<(), String> {
        if rows <= crate::ROW_INVARIANT_MAX_T && self.experts <= 512 && self.topk <= 32 {
            return cuda("MoE ", 
                "route",
                nemochonk::router_topk(
                    stream,
                    router_logits,
                    bias,
                    wts,
                    ids,
                    rows,
                    self.experts,
                    self.topk,
                    ROUTED_SCALE,
                ),
            );
        }
        cuda("MoE ", 
            "route",
            inkling2::router_topk(
                stream,
                router_logits,
                bias,
                wts,
                ids,
                rows,
                self.experts,
                self.topk,
                ROUTED_SCALE,
            ),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn experts_decode(
        &self,
        stream: &Stream,
        store: &ModelStore,
        weights: &MoeWeights,
        table: &DeviceBuf,
        latent_input: *const c_void,
        ids: *const i32,
        wts: *const f32,
        latent_sum_out: *mut f32,
        normed_out: *mut c_void,
        rows: usize,
    ) -> Result<(), String> {
        self.check(
            weights,
            rows,
            self.capacity.min(crate::ROW_INVARIANT_MAX_T),
        );
        let p = rows * self.topk;
        cuda("MoE ", 
            "expert decode quantize",
            nemochonk::mxfp8_quant(
                stream,
                latent_input,
                self.xq.as_ptr(),
                self.xs.as_ptr(),
                rows,
                self.latent,
            ),
        )?;
        cuda("MoE ", 
            "expert group",
            nemochonk::decode_group(
                stream,
                ids,
                self.dst2src.as_ptr() as *mut i32,
                self.pair_token.as_ptr() as *mut i32,
                self.expert_list.as_ptr() as *mut i32,
                self.used_count.as_ptr() as *mut i32,
                rows,
                self.topk,
                self.experts,
            ),
        )?;
        let use_sparse_w2 = self.latent.is_multiple_of(128) && (self.inter / 32) <= 128;
        let split_k = if use_sparse_w2 && (self.inter / 32).is_multiple_of(4) {
            4
        } else {
            1
        };
        let act_mask_mut = if use_sparse_w2 {
            self.act_mask.as_ptr()
        } else {
            ptr::null_mut()
        };
        let act_mask_const = if use_sparse_w2 {
            self.act_mask.as_ptr() as *const c_void
        } else {
            ptr::null()
        };
        cuda("MoE ", 
            "expert decode w1",
            nemochonk::experts_decode_w1(
                stream,
                self.xq.as_ptr(),
                self.xs.as_ptr(),
                table.as_ptr(),
                self.dst2src.as_ptr() as *const i32,
                self.pair_token.as_ptr() as *const i32,
                self.expert_list.as_ptr() as *const i32,
                self.used_count.as_ptr() as *const i32,
                self.mid_q.as_ptr(),
                self.mid_s.as_ptr(),
                act_mask_mut,
                ptr::null_mut(),
                self.inter,
                self.latent,
                p,
            ),
        )?;
        cuda("MoE ", 
            "expert decode w2",
            nemochonk::experts_decode_w2(
                stream,
                self.mid_q.as_ptr(),
                self.mid_s.as_ptr(),
                act_mask_const,
                table.as_ptr(),
                self.dst2src.as_ptr() as *const i32,
                self.expert_list.as_ptr() as *const i32,
                self.used_count.as_ptr() as *const i32,
                self.y2.as_ptr() as *mut f32,
                self.latent,
                self.inter,
                p,
                rows,
                split_k,
            ),
        )?;
        let norm_w = Self::w(store, weights.routed_norm)?;
        cuda("MoE ", 
            "combine/norm",
            nemochonk::moe_combine_norm(
                stream,
                self.y2.as_ptr() as *const f32,
                ptr::null(),
                wts,
                norm_w,
                latent_sum_out,
                normed_out,
                rows,
                self.topk,
                self.latent,
                split_k,
            ),
        )
    }

    fn sort_prefill(&self, stream: &Stream, ids: *const i32, rows: usize) -> Result<(), String> {
        let max_tiles = inkling2_mma::moe_max_tiles(rows, self.experts, self.topk, PREFILL_BM);
        assert!(max_tiles <= self.tile_expert.bytes() / 4);
        unsafe {
            inkling2_mma::moe_sort(
                stream,
                ids,
                self.dst2src.as_ptr() as *mut i32,
                self.src2dst.as_ptr() as *mut i32,
                self.pair_token.as_ptr() as *mut i32,
                self.expert_count.as_ptr() as *mut i32,
                self.expert_offset.as_ptr() as *mut i32,
                self.tile_expert.as_ptr() as *mut i32,
                self.tile_start.as_ptr() as *mut i32,
                self.tile_count.as_ptr() as *mut i32,
                rows,
                self.experts,
                self.topk,
                PREFILL_BM,
            )
            .map_err(|e| format!("NemoChonk MoE prefill sort: CUDA error {e}"))
        }
    }

    /// Route and sort one row of zero logits, to load both modules.
    pub(crate) fn warmup(&self, stream: &Stream) -> Result<(), String> {
        let logits = self.router_logits.as_ptr() as *const f32;
        self.router_logits
            .copy_from_host(&vec![0f32; self.experts])
            .map_err(|e| format!("NemoChonk warm-up: CUDA error {e}"))?;
        let ids = self.topk_ids.as_ptr() as *mut i32;
        self.topk(stream, logits, logits, ids, self.topk_weights.as_ptr() as *mut f32, 1)?;
        self.sort_prefill(stream, ids, 1)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn experts_prefill(
        &self,
        stream: &Stream,
        store: &ModelStore,
        weights: &MoeWeights,
        table: &DeviceBuf,
        latent_input: *const c_void,
        ids: *const i32,
        wts: *const f32,
        latent_sum_out: *mut f32,
        normed_out: *mut c_void,
        rows: usize,
    ) -> Result<(), String> {
        self.check(weights, rows, self.capacity);
        cuda("MoE ", 
            "expert prefill quantize",
            nemochonk::mxfp8_quant(
                stream,
                latent_input,
                self.xq.as_ptr(),
                self.xs.as_ptr(),
                rows,
                self.latent,
            ),
        )?;
        self.sort_prefill(stream, ids, rows)?;
        cuda("MoE ", 
            "expert prefill w1",
            nemochonk::expert_w1_mxfp4(
                stream,
                self.xq.as_ptr(),
                self.xs.as_ptr(),
                table.as_ptr(),
                self.expert_offset.as_ptr() as *const i32,
                self.expert_count.as_ptr() as *const i32,
                self.pair_token.as_ptr() as *const i32,
                self.mid_q.as_ptr(),
                self.mid_s.as_ptr(),
                self.inter,
                self.latent,
                self.experts,
            ),
        )?;
        let w2_res = if self.latent.is_multiple_of(128) && self.inter.is_multiple_of(32) {
            nemochonk::expert_w2_kmajor_mxfp4(
                stream,
                self.mid_q.as_ptr(),
                self.mid_s.as_ptr(),
                table.as_ptr(),
                self.expert_offset.as_ptr() as *const i32,
                self.expert_count.as_ptr() as *const i32,
                self.y2.as_ptr() as *mut f32,
                self.latent,
                self.inter,
                self.experts,
            )
        } else {
            nemochonk::expert_w2_mxfp4(
                stream,
                self.mid_q.as_ptr(),
                self.mid_s.as_ptr(),
                table.as_ptr(),
                self.expert_offset.as_ptr() as *const i32,
                self.expert_count.as_ptr() as *const i32,
                self.y2.as_ptr() as *mut f32,
                self.latent,
                self.inter,
                self.experts,
            )
        };
        cuda("MoE ", "expert prefill w2", w2_res)?;
        let norm_w = Self::w(store, weights.routed_norm)?;
        cuda("MoE ", 
            "combine/norm",
            nemochonk::moe_combine_norm(
                stream,
                self.y2.as_ptr() as *const f32,
                self.src2dst.as_ptr() as *const i32,
                wts,
                norm_w,
                latent_sum_out,
                normed_out,
                rows,
                self.topk,
                self.latent,
                1,
            ),
        )
    }

    pub(crate) fn up_decode(
        &self,
        stream: &Stream,
        store: &ModelStore,
        weights: &MoeWeights,
        coded: Option<(&Lt, &CodedMat)>,
        normed: *const c_void,
        out: *mut c_void,
        rows: usize,
    ) -> Result<(), String> {
        self.check(
            weights,
            rows,
            self.capacity.min(crate::ROW_INVARIANT_MAX_T),
        );
        if let Some((lt, cm)) = coded {
            let raw = Self::w(store, weights.up)?;
            return lt
                .gemm_w(
                    stream,
                    normed,
                    W::Coded { raw, c: cm },
                    out,
                    rows,
                    self.hidden,
                    self.latent,
                )
                .map_err(|e| format!("NemoChonk MoE up decode: CUDA error {e}"));
        }
        cuda("MoE ", 
            "up decode",
            kernels::skinny_gemm(
                stream,
                normed,
                Self::w(store, weights.up)?,
                out,
                rows,
                self.hidden,
                self.latent,
            ),
        )
    }

    pub(crate) fn up_prefill(
        &self,
        stream: &Stream,
        lt: &Lt,
        store: &ModelStore,
        weights: &MoeWeights,
        normed: *const c_void,
        out: *mut c_void,
        rows: usize,
    ) -> Result<(), String> {
        self.check(weights, rows, self.capacity);
        lt.gemm_bf16_raw(
            stream,
            normed,
            Self::w(store, weights.up)?,
            out,
            rows,
            self.hidden,
            self.latent,
        )
        .map_err(|e| format!("NemoChonk MoE up prefill: CUDA error {e}"))
    }

    pub(crate) fn routed_decode(
        &self,
        stream: &Stream,
        store: &ModelStore,
        weights: &MoeWeights,
        coded_input: Option<&CodedMat>,
        coded_up: Option<(&Lt, &CodedMat)>,
        table: &DeviceBuf,
        shortcut: *const c_void,
        rows: usize,
    ) -> Result<(), String> {
        self.router_latent_decode(
            stream,
            store,
            weights,
            coded_input,
            shortcut,
            self.router_logits.as_ptr() as *mut f32,
            self.latent_in.as_ptr(),
            rows,
        )?;
        self.route(
            stream,
            store,
            weights,
            self.router_logits.as_ptr() as *const f32,
            self.topk_ids.as_ptr() as *mut i32,
            self.topk_weights.as_ptr() as *mut f32,
            rows,
        )?;
        self.experts_decode(
            stream,
            store,
            weights,
            table,
            self.latent_in.as_ptr(),
            self.topk_ids.as_ptr() as *const i32,
            self.topk_weights.as_ptr() as *const f32,
            self.latent_sum.as_ptr() as *mut f32,
            self.normed.as_ptr(),
            rows,
        )?;
        self.up_decode(
            stream,
            store,
            weights,
            coded_up,
            self.normed.as_ptr(),
            self.routed_out.as_ptr(),
            rows,
        )
    }

    pub(crate) fn routed_prefill(
        &self,
        stream: &Stream,
        lt: &Lt,
        store: &ModelStore,
        weights: &MoeWeights,
        table: &DeviceBuf,
        shortcut: *const c_void,
        rows: usize,
    ) -> Result<(), String> {
        self.router_latent_prefill(
            stream,
            lt,
            store,
            weights,
            shortcut,
            self.router_logits.as_ptr() as *mut f32,
            self.latent_in.as_ptr(),
            rows,
        )?;
        self.route(
            stream,
            store,
            weights,
            self.router_logits.as_ptr() as *const f32,
            self.topk_ids.as_ptr() as *mut i32,
            self.topk_weights.as_ptr() as *mut f32,
            rows,
        )?;
        self.experts_prefill(
            stream,
            store,
            weights,
            table,
            self.latent_in.as_ptr(),
            self.topk_ids.as_ptr() as *const i32,
            self.topk_weights.as_ptr() as *const f32,
            self.latent_sum.as_ptr() as *mut f32,
            self.normed.as_ptr(),
            rows,
        )?;
        self.up_prefill(
            stream,
            lt,
            store,
            weights,
            self.normed.as_ptr(),
            self.routed_out.as_ptr(),
            rows,
        )
    }
}
