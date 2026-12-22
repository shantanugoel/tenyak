//! Pinned, GPU-free tests for the one memory plan (issue #113).  All inputs
//! are fixed byte metadata; no local CSV, checkpoint payload or GPU is read.

use std::path::Path;

use tenyak_cuda::bufspec::BufRow;
use tenyak_cuda::kernels::KvDtype;
use tenyak_model::{ArchConfig, ModelConfig, StoreOptions, StorePolicy, VisionArchConfig};

use crate::memguard::{MarginPolicy, LATE_MARGIN};
use crate::memplan::layout::LayoutFacts;
use crate::memplan::meta::{collect_inputs, PlanRequest};
use crate::memplan::model::{
    CodedInfo, DflashInfo, DsparkDerivedInfo, DrafterInfo, GranularitySource, InklingInfo, MemoryPlan,
    MemorySnapshot, PlanError, PlanInputs, PlanArch, PrefixInfo, QwenInfo, VisionInfo, WeightInfo,
    normalize_prefix_ram,
};
use crate::memplan::plan::{Lifetime, PhaseKind, PlanBacking, RowKind};
use crate::memplan::PLAN_VMM_GRANULARITY;

const GIB: u64 = 1 << 30;
/// STARTUP_UNMODELED rose from 2 GiB to 3648 MiB (3.5625 GiB, #114 U stop).
const BOOT_DELTA: u64 = 1_677_721_600;
/// The repacked attention copy #133 removed: one `qrg_sink_w` plus `kv_w` per
/// layer, 24 layers of the real (and fixture) Inkling config.
const INKLING_ATTN_COPY: u64 = 951_091_200;
const TOTAL_DEFAULT: u64 = 124608u64 << 20;
const DF_FILE: u64 = 790_326_352;
const DF_PACKED: u64 = 800_804_608;
const WARM_QWEN_BF16: u64 = 70_968_356_856;
const WARM_QWEN_FP8: u64 = 38_763_966_456;
const MTP_QWEN_BF16: u64 = 1_717_249_536;
const MTP_QWEN_FP8: u64 = 912_139_776;
const WARM_INKLING: u64 = 20_161_666_496;

fn testdata(name: &str) -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata").join(name)
}

fn qwen_cfg_and_vision() -> (tenyak_model::TextConfig, tenyak_model::VisionConfig) {
    let cfg = ModelConfig::from_dir(&testdata("qwen4-35b-a3b")).expect("testdata qwen config");
    let tc = match &cfg.arch {
        ArchConfig::Qwen4Moe(t) => (**t).clone(),
        _ => panic!("qwen config"),
    };
    let vc = match &cfg.vision {
        Some(VisionArchConfig::Qwen4(v)) => v.clone(),
        _ => panic!("qwen vision config"),
    };
    (tc, vc)
}

fn inkling_cfg() -> (
    tenyak_model::Inkling2TextConfig,
    tenyak_model::Inkling2MtpConfig,
    tenyak_model::Inkling2VisionConfig,
) {
    let cfg = ModelConfig::from_dir(&testdata("inkling-2-mini")).expect("testdata inkling config");
    let tc = match &cfg.arch {
        ArchConfig::Inkling2Loop(t) => (**t).clone(),
        _ => panic!("inkling config"),
    };
    let mtp = cfg.mtp.clone().expect("inkling mtp config");
    let vc = match &cfg.vision {
        Some(VisionArchConfig::Inkling2(v)) => v.clone(),
        _ => panic!("inkling vision config"),
    };
    (tc, mtp, vc)
}

/// The derived per-physical-layer weight rows, from the checkpoint's shapes
/// (all BF16): the same sums the store-metadata helper produces.
fn derived_layers(cfg: &tenyak_model::Inkling2TextConfig) -> Vec<Vec<BufRow>> {
    let h = cfg.hidden_size;
    let d_rel = cfg.d_rel;
    let mut out = Vec::new();
    for l in 0..cfg.num_hidden_layers {
        let is_global = cfg.is_global_layer(l);
        let rel_extent = if is_global {
            cfg.rel_extent
        } else {
            cfg.sliding_window_size
        };
        // Attention projections are fused at load (#133); only rel_proj_t and
        // the global layers' input norms are still derived copies.
        let mut rows = vec![BufRow::device("rel_proj_t", (rel_extent * d_rel * 2).max(256))];
        if is_global {
            rows.push(BufRow::device("qkv_input_norm", 3 * h * 2));
        }
        out.push(rows);
    }
    out
}

fn dspark_derived(mtp: &tenyak_model::Inkling2MtpConfig, cfg: &tenyak_model::Inkling2TextConfig) -> DsparkDerivedInfo {
    let h = mtp.hidden_size;
    let q_dim = mtp.num_attention_heads * mtp.head_dim;
    let kv_dim = mtp.num_key_value_heads * mtp.head_dim;
    let nl = mtp.num_hidden_layers as u64;
    let ntaps = mtp.target_layer_ids.len();
    let alpha = (((mtp.num_hidden_layers + 1) * ntaps * 4).max(16)) as u64;
    let qkv = nl * ((q_dim * h + 2 * kv_dim * h) * 2) as u64;
    let kv_ctx = nl * (2 * kv_dim * h * 2) as u64;
    let gate_up = nl * (2 * mtp.intermediate_size * h * 2) as u64;
    let vocab = cfg.unpadded_vocab_size() as u64;
    let rank = mtp.markov_rank as u64;
    let fold_w = (vocab * rank * 2).max(16);
    let fold_b = (vocab * 2).max(16);
    DsparkDerivedInfo {
        rows: vec![
            ("alpha_f32", alpha, 1),
            ("qkv_proj", qkv, 1),
            ("kv_proj_ctx", kv_ctx, 1),
            ("gate_up_proj", gate_up, 1),
            ("fold_w", fold_w, 1),
            ("fold_b", fold_b, 1),
        ],
    }
}

fn coded_info(mtp: bool) -> CodedInfo {
    // fixed packer layouts from the real metadata (dense-only and dense+HC;
    // no MTP head vs the MTP head's extra QSA matrices)
    let (dense_slab, dense_pack, both_slab, both_pack) = if mtp {
        (3_005_218_816u64, 3_005_674_312u64, 3_737_124_864u64, 3_738_100_488u64)
    } else {
        (2_963_275_776, 2_963_724_096, 3_670_016_000, 3_670_965_872)
    };
    let mk = |slab: u64, pack: u64| {
        vec![
            BufRow::device("slab", slab as usize),
            BufRow::device("scratch", (pack - slab) as usize),
        ]
    };
    CodedInfo { dense_rows: mk(dense_slab, dense_pack), both_rows: mk(both_slab, both_pack), requested: true }
}

fn inkling_coded_info() -> CodedInfo {
    use tenyak_cuda::coded::{plan_ks, SlabLayout};
    let (cfg, _, _) = inkling_cfg();
    let h = cfg.hidden_size;
    let mut shapes = vec![(cfg.vocab_size, h, plan_ks(cfg.vocab_size, h, false).unwrap())];
    for l in 0..cfg.num_hidden_layers {
        let (nq, hd) = if cfg.is_global_layer(l) {
            (cfg.num_attention_heads, cfg.head_dim)
        } else {
            (cfg.swa_num_attention_heads, cfg.swa_head_dim)
        };
        for (n, k) in [(2 * nq * hd + nq * cfg.d_rel + nq, h), (h, nq * hd)] {
            shapes.push((n, k, plan_ks(n, k, false).unwrap()));
        }
    }
    let dense_rows = SlabLayout::new(&shapes).packer_rows();
    CodedInfo { both_rows: dense_rows.clone(), dense_rows, requested: true }
}

struct Builder {
    arch: PlanArch,
    dtype: KvDtype,
    len: usize,
    slots: usize,
    logits_rows: Option<usize>,
    drafter: &'static str,
    prefix: bool,
    vision: bool,
    disk: bool,
    cap: Option<u64>,
    ram: u64,
    checkpoints: usize,
    weights_delta: i64,
    dflash_file_delta: i64,
    dflash_fp8: bool,
    coded_requested: bool,
}

impl Builder {
    fn qwen(dtype: &str, len: usize, drafter: &'static str) -> Self {
        Self {
            arch: PlanArch::Qwen4Moe,
            dtype: kv(dtype),
            len,
            slots: 4,
            logits_rows: None,
            drafter,
            prefix: true,
            vision: true,
            disk: true,
            cap: None,
            ram: 0,
            checkpoints: 4,
            weights_delta: 0,
            dflash_file_delta: 0,
            dflash_fp8: false,
            coded_requested: true,
        }
    }
    fn inkling(dtype: &str, len: usize, drafter: &'static str) -> Self {
        Self {
            arch: PlanArch::Inkling2Loop,
            dtype: kv(dtype),
            len,
            slots: 4,
            logits_rows: None,
            drafter,
            prefix: true,
            vision: true,
            disk: true,
            cap: None,
            ram: 0,
            checkpoints: 4,
            weights_delta: 0,
            dflash_file_delta: 0,
            dflash_fp8: false,
            coded_requested: false,
        }
    }
    fn build(&self) -> PlanInputs {
        let qwen = self.arch == PlanArch::Qwen4Moe;
        let (qwen_info, inkling_info) = if qwen {
            let (tc, vc) = qwen_cfg_and_vision();
            let gdn_layers = (0..tc.num_hidden_layers).filter(|&l| !tc.is_full_attention(l)).collect();
            (
                Some(QwenInfo {
                    cfg: tc,
                    vision: Some(vc),
                    gdn_layers,
                    ngram_row_bytes: 256,
                    mrope_pool: None,
                    has_mtp: true,
                }),
                None,
            )
        } else {
            let (tc, mtp, vc) = inkling_cfg();
            let dspark = self.drafter == "dspark";
            (
                None,
                Some(InklingInfo {
                    cfg: tc.clone(),
                    mtp: Some(mtp.clone()),
                    has_fuse: true,
                    vision: Some(vc),
                    moed_max_t: 16,
                    derived_layers: derived_layers(&tc),
                    dspark_derived: dspark.then(|| dspark_derived(&mtp, &tc)),
                }),
            )
        };
        let warmable = if qwen {
            // Q vs F checkpoint: callers set weights_delta from F's table.
            WARM_QWEN_BF16
        } else if self.drafter == "dspark" {
            WARM_INKLING
        } else {
            WARM_INKLING - 635_795_744
        };
        let mut warmable = (warmable as i64 + self.weights_delta) as u64;
        if qwen && self.drafter == "mtp" {
            // Q vs F checkpoint is carried in weights_delta (F set it above)
            warmable += if warmable < 50_000_000_000 { MTP_QWEN_FP8 } else { MTP_QWEN_BF16 };
        }
        let drafter = match (qwen, self.drafter) {
            (true, "dflash2") => DrafterInfo::Dflash2(DflashInfo {
                file_len: (DF_FILE as i64 + self.dflash_file_delta) as u64,
                packed_len: DF_PACKED,
                fp8: self.dflash_fp8,
                include_mtp: false,
            }),
            (true, "mtp") => DrafterInfo::CheckpointOwn,
            (false, "dspark") => DrafterInfo::CheckpointOwn,
            _ => DrafterInfo::Off,
        };
        let coded = if !self.coded_requested {
            CodedInfo::none()
        } else if qwen {
            coded_info(self.drafter == "mtp")
        } else {
            inkling_coded_info()
        };
        let paged = self.cap.is_some();
        PlanInputs {
            arch: self.arch,
            slots: self.slots,
            max_len: self.len,
            max_tokens: 16384,
            logits_rows: self.logits_rows.unwrap_or(self.slots.max(16)),
            kv_dtype: self.dtype,
            kv_pool: self.cap,
            granularity: if paged { PLAN_VMM_GRANULARITY as u64 } else { 1 },
            granularity_source: if paged { GranularitySource::Assumed } else { GranularitySource::Dense },
            drafter,
            warm_mode: 1,
            warm_threads: 16,
            vision: self.vision.then_some(VisionInfo { max_patches: 4096 }),
            prefix: self.prefix.then_some(PrefixInfo {
                checkpoints: self.checkpoints,
                store_ram_requested: self.ram,
                disk_dir: self.disk,
                disk_budget: 128u64 << 30,
            }),
            weights: WeightInfo {
                warmable,
                resident: 0,
                imported: false,
                partial: false,
                ngram_bytes: 0,
            },
            coded,
            qwen: qwen_info,
            inkling: inkling_info,
            dense: None,
            nemo: None,
            nemo_vision: None,
            assumptions: vec![],
        }
    }
}

fn kv(s: &str) -> KvDtype {
    match s {
        "fp8" => KvDtype::Fp8,
        "nvfp4" => KvDtype::Nvfp4,
        _ => KvDtype::Bf16,
    }
}

fn snapshot(total: Option<u64>, available: Option<u64>) -> MemorySnapshot {
    MemorySnapshot { total, available, skip: false, holder: false, granularity_from_driver: false }
}

fn plan(inputs: &PlanInputs, total: Option<u64>, available: Option<u64>) -> Result<MemoryPlan, PlanError> {
    MemoryPlan::check(inputs, &snapshot(total, available), &MarginPolicy::DEFAULT)
}

fn raw_plan(inputs: &PlanInputs, total: Option<u64>, available: Option<u64>) -> MemoryPlan {
    MemoryPlan::build(inputs, &snapshot(total, available), &MarginPolicy::DEFAULT).expect("valid plan")
}

fn choice_label(p: &MemoryPlan, stat: bool) -> &'static str {
    if p.layout.dense_slab_bytes == 0 {
        return "-";
    }
    let c = if stat { &p.projections.static_choices } else { &p.projections.effective };
    if c.dense_coded && c.hc_coded { "H" } else if c.dense_coded { "D" } else { "R" }
}

// Fixed byte expectations from the approved inventory (revision1.csv plus the
// named corrections in the plan, not read at test time).
const PUBLISHED: &[(&str, &str, usize, &str, u64, &str, &str, bool)] = &[
    ("Q", "bf16", 327680, "dflash2", 110425951416u64 + BOOT_DELTA, "D", "H", true),
    ("Q", "bf16", 393216, "dflash2", 115986547896 + BOOT_DELTA, "R", "R", true),
    ("Q", "bf16", 524288, "dflash2", 127145491640 + BOOT_DELTA, "R", "refuse", false),
    ("Q", "fp8", 524288, "dflash2", 106341743800 + BOOT_DELTA, "H", "H", true),
    ("Q", "fp8", 655360, "dflash2", 112271439544 + BOOT_DELTA, "R", "H", true),
    ("Q", "fp8", 720896, "dflash2", 115241006264 + BOOT_DELTA, "R", "R", true),
    ("Q", "fp8", 786432, "dflash2", 118201135800 + BOOT_DELTA, "R", "R", true),
    ("Q", "fp8", 1048576, "dflash2", 130098278072 + BOOT_DELTA, "R", "refuse", false),
    ("F", "bf16", 720896, "dflash2", 111641769144 + BOOT_DELTA, "D", "H", true),
    ("F", "bf16", 786432, "dflash2", 117202367160 + BOOT_DELTA, "R", "R", true),
    ("F", "fp8", 1048576, "dflash2", 97893887672 + BOOT_DELTA, "H", "H", true),
    ("I", "bf16", 393216, "dspark", 93_419_317_108, "D", "D", true),
    ("I", "bf16", 524288, "dspark", 112_746_669_940, "D", "D", true),
    ("I", "bf16", 589824, "dspark", 122_410_346_356, "R", "R", true),
    ("I", "fp8", 786432, "dspark", 95_231_256_436, "D", "D", true),
    ("I", "fp8", 917504, "dspark", 105_196_922_740, "D", "D", true),
    ("I", "fp8", 983040, "dspark", 110_179_755_892, "D", "D", true),
    ("I", "fp8", 1048576, "dspark", 115_162_589_044, "R", "D", true),
];

fn builder_for(model: &str, dtype: &str, len: usize, drafter: &'static str) -> Builder {
    let mut b = match model {
        "I" => {
            let mut inkling = Builder::inkling(dtype, len, drafter);
            inkling.coded_requested = true;
            inkling
        }
        _ => Builder::qwen(dtype, len, drafter),
    };
    // FP8 checkpoint has its own warmable weights; the fixture shares the same
    // TextConfig and thus only the raw weight byte total differs.
    if model == "F" {
        b.weights_delta = WARM_QWEN_FP8 as i64 - WARM_QWEN_BF16 as i64;
    }
    b
}

#[test]
fn published_rows_pin_verdicts_thresholds_and_choices_at_115_gib() {
    for &(model, dtype, len, drafter, expected_new, stat, live, pass115) in PUBLISHED {
        let inputs = builder_for(model, dtype, len, drafter).build();
        let plan_none = raw_plan(&inputs, Some(TOTAL_DEFAULT), None);
        assert_eq!(
            plan_none.required_min_available, expected_new,
            "{model} {dtype} {len} {drafter}: boot threshold"
        );
        let p115 = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
        assert_eq!(
            p115.projections.required_refusal.is_none(),
            pass115,
            "{model} {dtype} {len} {drafter}: verdict at 115 GiB"
        );
        if pass115 {
            assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB)).is_ok());
        } else {
            assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB)).is_err());
        }
        assert_eq!(choice_label(&plan_none, true), stat, "{model} {dtype} {len}: static");
        assert_eq!(
            if p115.projections.required_refusal.is_some() { "refuse" } else { choice_label(&p115, false) },
            live,
            "{model} {dtype} {len}: live"
        );
        // equality passes, one byte less refuses
        if pass115 {
            assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(expected_new)).is_ok());
            let err = plan(&inputs, Some(TOTAL_DEFAULT), Some(expected_new - 1)).unwrap_err();
            let msg = err.to_string();
            assert!(msg.contains("limiting row"), "{msg}");
            assert!(msg.contains("phase="), "{msg}");
            assert!(msg.contains("allowance="), "{msg}");
            assert!(msg.contains("deficit"), "{msg}");
        }
    }
    // 116 GiB checks for the two rows whose startup coding the advisor
    // confirmed: row 5 (BF16 checkpoint, fp8 KV, 704k) becomes D, row 8
    // (FP8 checkpoint, bf16 KV, 704k) becomes static D while live stays H.
    let p116_row5 = raw_plan(&builder_for("Q", "fp8", 720896, "dflash2").build(), Some(TOTAL_DEFAULT), Some(116 * GIB));
    assert_eq!(choice_label(&p116_row5, false), "D", "row 5 live at 116");
    assert_eq!(choice_label(&p116_row5, true), "R", "row 5 static at 116");
    let p116_row8 = raw_plan(&builder_for("F", "bf16", 720896, "dflash2").build(), Some(TOTAL_DEFAULT), Some(116 * GIB));
    assert_eq!(choice_label(&p116_row8, false), "H", "row 8 live at 116");
    assert_eq!(choice_label(&p116_row8, true), "D", "row 8 static at 116");
    // Removing the disk ring preserves the published verdicts at 115 GiB.
    for &(model, dtype, len, drafter, _, _, _, pass115) in PUBLISHED {
        let mut b = builder_for(model, dtype, len, drafter);
        b.disk = false;
        let inputs = b.build();
        let p115 = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
        assert_eq!(p115.projections.required_refusal.is_none(), pass115, "{model} no-ring verdict");
    }
}

#[test]
fn six_recommended_maxima_boot_at_110_gib() {
    let maxima = [
        ("Q", "bf16", 327680, "dflash2", 110425951416u64 + BOOT_DELTA),
        ("Q", "fp8", 589824, "dflash2", 110_970_157_240u64),
        ("F", "bf16", 655360, "dflash2", 106_071_733_944 + BOOT_DELTA),
        ("F", "fp8", 1048576, "dflash2", 97893887672 + BOOT_DELTA),
        ("I", "bf16", 524288, "dspark", 112020039540 - INKLING_ATTN_COPY + BOOT_DELTA),
        ("I", "fp8", 1048576, "dspark", 115_162_589_044),
    ];
    for (model, dtype, len, drafter, expected_new) in maxima {
        let inputs = builder_for(model, dtype, len, drafter).build();
        assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(110 * GIB)).is_ok(), "{model} {dtype} {len} at 110 GiB");
        let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), None);
        assert_eq!(p.required_min_available, expected_new);
        assert!(p.required_min_available <= 110 * GIB);
        assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(expected_new - 1)).is_err());
    }
}

#[test]
fn recommended_dflash2_presets_boot_time_admission_keeps_dense_and_hc_at_115() {
    // Startup (boot-time) admission projections at a 115 GiB sample only:
    // the pack-time live recheck can still drop HC, and dense when the measured
    // live start-memory requirement is not met (the unmodeled draw is not part
    // of these static/live plan projections).
    let recs = [
        ("Q", "bf16", 327680, "D"),
        ("Q", "fp8", 589824, "D"),
        ("F", "bf16", 655360, "H"),
        ("F", "fp8", 1048576, "H"),
    ];
    for (model, dtype, len, stat) in recs {
        let inputs = builder_for(model, dtype, len, "dflash2").build();
        let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
        assert!(p.projections.required_refusal.is_none());
        assert_eq!(choice_label(&p, true), stat, "{model} {dtype} {len} static");
        assert_eq!(choice_label(&p, false), "H", "{model} {dtype} {len} live");
        let p116 = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(116 * GIB));
        assert_eq!(choice_label(&p116, false), "H", "{model} {dtype} {len} live at 116");
        let d = p.projections.dense.as_ref().expect("dense candidate");
        let h = p.projections.hc.as_ref().expect("hc candidate");
        let (d_static, h_static) = match stat {
            "H" => (true, true),
            "D" => (true, false),
            "R" => (false, false),
            other => panic!("unexpected static {other}"),
        };
        assert_eq!(d.static_ok, d_static, "{model} {dtype} {len}: {d:?}");
        assert_eq!(h.static_ok, h_static, "{model} {dtype} {len}: {h:?}");
        assert!(d.live_ok && h.live_ok, "{model} {dtype} {len}: {d:?} {h:?}");
        assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(p.required_min_available)).is_ok());
    }
    // The display thresholds for the published Qwen BF16, fp8 KV, 640k row.
    let inputs = builder_for("Q", "fp8", 655360, "dflash2").build();
    let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
    let m = p.minima();
    let fmt = |b: u64| format!("{:.4}", b as f64 / GIB as f64);
    assert_eq!(fmt(m.boot), "106.1234");
    assert_eq!(fmt(m.dense.unwrap()), "116.3834");
    assert_eq!(fmt(m.hc.unwrap()), "118.0420");
    assert_eq!(p.layout.lazy_extra_bytes, 531_808_256);
    // Inkling fp8 1M with vision and disk saves 7.75 GiB of DSpark state.
    // The boot threshold still passes at equality and refuses one byte below.
    let iinputs = builder_for("I", "fp8", 1048576, "dspark").build();
    let ip = raw_plan(&iinputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
    assert_eq!(fmt(ip.minima().boot), "107.2535");
    assert_eq!(ip.required_min_available, 115_162_589_044);
    assert!(ip.projections.required_refusal.is_none());
    assert!(plan(&iinputs, Some(TOTAL_DEFAULT), Some(115 * GIB)).is_ok());
    assert!(plan(&iinputs, Some(TOTAL_DEFAULT), Some(115_162_589_044)).is_ok());
    assert!(plan(&iinputs, Some(TOTAL_DEFAULT), Some(115_162_589_043)).is_err());
    assert_eq!(ip.layout.lazy_extra_bytes, 467_259_504);
    // D3: one byte below each live threshold (whole peak + floor) downgrades;
    // the printed minima above include the startup allowance U.
    let d = p.projections.dense.as_ref().unwrap();
    let h = p.projections.hc.as_ref().unwrap();
    let live_d = (d.whole_peak + d.floor).max(p.required_min_available);
    let p_below_dense = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(live_d - 1));
    assert!(!p_below_dense.projections.effective.dense_coded);
    let live_h = (h.whole_peak + h.floor).max(p.required_min_available);
    let p_below_hc = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(live_h - 1));
    assert!(p_below_hc.projections.effective.dense_coded && !p_below_hc.projections.effective.hc_coded);
}

#[test]
fn mtp_at_recommended_lengths_and_published_640k_at_115_pins_dense_vs_raw() {
    let cases = [
        ("F", "bf16", 655360, "H"),
        ("Q", "bf16", 327680, "D"),
        ("Q", "fp8", 589824, "D"),
        ("Q", "fp8", 655360, "R"),
        ("F", "fp8", 1048576, "H"),
    ];
    for (model, dtype, len, expected) in cases {
        let inputs = builder_for(model, dtype, len, "mtp").build();
        let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
        assert!(p.projections.required_refusal.is_none(), "{model} {dtype} {len} MTP boots raw at 115");
        assert_eq!(choice_label(&p, false), expected, "{model} {dtype} {len} MTP live");
    }
    // Advisor flip: Qwen BF16/bf16 320k with MTP is D at 115 and 116.
    let q320 = builder_for("Q", "bf16", 327680, "mtp").build();
    let q320_116 = raw_plan(&q320, Some(TOTAL_DEFAULT), Some(116 * GIB));
    assert_eq!(choice_label(&q320_116, false), "D", "Q bf16 320k MTP live at 116");
}

#[test]
fn f_bf16_768k_mtp_all_variants_refuse_at_115() {
    // (prefix, vision, ring) -> exact new threshold bytes
    let on = [
        (true, false, false, (123_452_112_152u64 + BOOT_DELTA)),
        (true, true, false, (123_621_985_560 + BOOT_DELTA)),
        (true, false, true, (123_720_547_608 + BOOT_DELTA)),
        (true, true, true, (123_890_421_016 + BOOT_DELTA)),
    ];
    for (prefix, vision, disk, expected_new) in on {
        let mut b = builder_for("F", "bf16", 786432, "mtp");
        b.prefix = prefix;
        b.vision = vision;
        b.disk = disk;
        let inputs = b.build();
        let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), None);
        assert_eq!(p.required_min_available, expected_new, "F bf16 768k MTP p={prefix} v={vision} d={disk}");
        assert!(p.required_min_available > 115 * GIB);
        let p115 = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
        assert!(p115.projections.required_refusal.is_some());
        assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB)).is_err());
    }
    // Even the bare prefix-off variant needs more than 115 GiB under 3.5625 GiB.
    let mut b = builder_for("F", "bf16", 786432, "mtp");
    b.prefix = false;
    b.vision = false;
    b.disk = false;
    let inputs = b.build();
    let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), None);
    assert_eq!(p.required_min_available, 122_419_010_840 + BOOT_DELTA);
    assert!(p.required_min_available > 115 * GIB);
    assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB)).is_err());
}

#[test]
fn qwen_bf16_fp8_768k_mtp_and_inkling_fp8_1m_prefix_variants() {
    // Qwen BF16 checkpoint, fp8 KV, 768k MTP: every prefix attachment variant
    // that was admitted at 115 GiB under 2 GiB now refuses under 3.5625 GiB.
    let q_cases = [
        (true, false, false, 122_135_428_376u64 + BOOT_DELTA),
        (true, true, false, 122_305_301_784 + BOOT_DELTA),
        (true, false, true, 122_403_863_832 + BOOT_DELTA),
        (true, true, true, 122_573_737_240 + BOOT_DELTA),
    ];
    for (prefix, vision, disk, expected_new) in q_cases {
        let mut b = builder_for("Q", "fp8", 786432, "mtp");
        b.prefix = prefix;
        b.vision = vision;
        b.disk = disk;
        let inputs = b.build();
        let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), None);
        assert_eq!(p.required_min_available, expected_new, "Q fp8 768k MTP p={prefix} v={vision} d={disk}");
        assert!(p.required_min_available > 115 * GIB);
        assert!(raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB)).projections.required_refusal.is_some());
        assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB)).is_err());
    }
    // Bare Qwen BF16/fp8 768k MTP (no prefix/vision/disk) still boots at 115.
    let mut b = builder_for("Q", "fp8", 786432, "mtp");
    b.prefix = false;
    b.vision = false;
    b.disk = false;
    let inputs = b.build();
    let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), None);
    assert_eq!(p.required_min_available, 121_102_327_064u64 + BOOT_DELTA);
    assert!(p.required_min_available < 115 * GIB);
    assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB)).is_ok());

    // FP8 DSpark permits all Inkling FP8 1M attachment variants at 115 GiB.
    for (prefix, vision, disk, expected) in [
        (true, false, true, 114_795_687_796),
        (true, true, false, 114_894_153_588),
        (true, true, true, 115_162_589_044),
        (true, false, false, 114_527_252_340),
        (false, false, false, 111_559_180_148),
    ] {
        let mut b = builder_for("I", "fp8", 1048576, "dspark");
        b.prefix = prefix;
        b.vision = vision;
        b.disk = disk;
        let inputs = b.build();
        let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), None);
        assert_eq!(p.required_min_available, expected, "I fp8 1M p={prefix} v={vision} d={disk}");
        assert!(p.required_min_available < 115 * GIB);
        assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB)).is_ok());
    }
}

#[test]
fn one_slot_1m_rope_growth_overlap_is_reconciled() {
    let cases = [
        ("Q", "bf16", (102_253_768_928u64 + BOOT_DELTA)),
        ("Q", "fp8", (91_851_895_008 + BOOT_DELTA)),
        ("Q", "nvfp4", (87_154_274_528 + BOOT_DELTA)),
        ("F", "bf16", (70_049_378_528 + BOOT_DELTA)),
        ("F", "fp8", (59_647_504_608 + BOOT_DELTA)),
        ("F", "nvfp4", (54_949_884_128 + BOOT_DELTA)),
    ];
    for (model, dtype, expected_new) in cases {
        let mut b = builder_for(model, dtype, 1048576, "off");
        b.slots = 1;
        b.prefix = true;
        b.vision = true;
        b.disk = false;
        b.coded_requested = false;
        let inputs = b.build();
        let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), None);
        assert_eq!(p.required_min_available, expected_new, "{model} {dtype} 1-slot 1M");
    }
}

#[test]
fn pooled_32x128k_and_one_checkpoint_presets_pin_thresholds() {
    // (model, dtype, drafter, prefix, vision, disk, ram, expected new threshold)
    let rows = [
        ("Q", "fp8", "off", false, false, false, 0u64, (89_687_393_928u64 + BOOT_DELTA)),
        ("Q", "bf16", "mtp", true, true, false, 0, (102_514_285_576 + BOOT_DELTA)),
        ("F", "bf16", "mtp", true, true, false, 0, (69_504_785_416 + BOOT_DELTA)),
        ("Q", "bf16", "dflash2", true, true, false, 1 << 30, (103_241_517_576 + BOOT_DELTA)),
        ("F", "bf16", "dflash2", true, true, false, 1 << 30, (71_037_127_176 + BOOT_DELTA)),
        ("Q", "bf16", "dflash2", true, true, true, 1 << 30, (103_509_953_032 + BOOT_DELTA)),
    ];
    for (model, dtype, drafter, prefix, vision, disk, ram, expected_new) in rows {
        let mut b = builder_for(model, dtype, 131072, drafter);
        b.slots = 32;
        b.cap = Some(8 * GIB);
        b.prefix = prefix;
        b.vision = vision;
        b.disk = disk;
        b.ram = ram;
        let inputs = b.build();
        let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), None);
        assert_eq!(p.required_min_available, expected_new, "pooled {model} {dtype} {drafter}");
        assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB)).is_ok());
    }
    // README --prefix-checkpoints 1 rows: derived from the no-ring DFlash2
    // entries by replacing 128 snapshot segments with 32.
    for (model, expected_new, expected_pool) in [
        ("Q", (96_006_883_848u64 + BOOT_DELTA), 2_411_544_576u64),
        ("F", (63_802_493_448 + BOOT_DELTA), 2_411_544_576),
    ] {
        let mut b = builder_for(model, "bf16", 131072, "dflash2");
        b.slots = 32;
        b.cap = Some(8 * GIB);
        b.prefix = true;
        b.vision = true;
        b.disk = false;
        b.checkpoints = 1;
        b.ram = 0;
        let inputs = b.build();
        let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), None);
        assert_eq!(p.required_min_available, expected_new, "README 1ckpt {model}");
        assert_eq!(p.layout.prefix_snapshot_bytes, expected_pool, "1ckpt pool bytes {model}");
        assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB)).is_ok());
    }
}

#[test]
fn pooled_kv_reach_clamps_caps_on_both_models_without_overflow() {
    // Qwen: 4 x 10432 rounds to 12288: 260 MiB a slot, 286 MiB with MTP
    let mut q_off = builder_for("Q", "bf16", 10432, "off");
    q_off.cap = Some(64 * GIB);
    q_off.prefix = false;
    q_off.vision = false;
    q_off.disk = false;
    q_off.coded_requested = false;
    let q_off_plan = raw_plan(&q_off.build(), None, None);
    assert_eq!(q_off_plan.layout.kv_counted, 4 * 260 * (1 << 20));
    let mut q_mtp = q_off.clone_builder();
    q_mtp.drafter = "mtp";
    let q_mtp_plan = raw_plan(&q_mtp.build(), None, None);
    assert_eq!(q_mtp_plan.layout.kv_counted, 4 * 286 * (1 << 20));
    // cap = reach - 1, reach, reach + 1, u64::MAX
    let reach = q_mtp_plan.layout.kv_counted;
    for (cap, want) in [
        (reach - 1, reach - 1),
        (reach, reach),
        (reach + 1, reach),
        (u64::MAX, reach),
    ] {
        let mut b = q_mtp.clone_builder();
        b.cap = Some(cap);
        let p = raw_plan(&b.build(), None, None);
        assert_eq!(p.layout.kv_counted, want, "Qwen cap {cap}");
    }
    // Inkling: the same end feeds the trunk and DSpark banks; cap clamps to
    // reach, never turns into dense and never wraps at u64::MAX.
    let mut i = Builder::inkling("bf16", 10432, "dspark");
    i.cap = Some(64 * GIB);
    i.prefix = false;
    i.vision = false;
    i.disk = false;
    let i_plan = raw_plan(&i.build(), None, None);
    assert!(i_plan.layout.kv_counted > 0);
    let reach = i_plan.layout.kv_counted;
    assert_eq!(reach, 1_660_944_384u64, "Inkling reach 4x10432 DSpark"); // 1.546875 GiB (trunk + draft KV)
    for (cap, want) in [
        (reach - 1, reach - 1),
        (reach, reach),
        (reach + 1, reach),
        (u64::MAX, reach),
    ] {
        let mut b = i.clone_builder();
        b.cap = Some(cap);
        let p = raw_plan(&b.build(), None, None);
        assert_eq!(p.layout.kv_counted, want, "Inkling cap {cap}");
        assert!(p.required_peak > 0);
    }
    // Inkling 4x10432 cap64 rows from the inventory (dspark/off, no prefix)
    for (drafter, expected_new) in [
        ("dspark", 32_768_163_700u64 - INKLING_ATTN_COPY + BOOT_DELTA),
        ("off", 30_944_683_552 - INKLING_ATTN_COPY + BOOT_DELTA),
    ] {
        let mut b = Builder::inkling("bf16", 10432, drafter);
        b.cap = Some(64 * GIB);
        b.prefix = false;
        b.vision = false;
        b.disk = false;
        let p = raw_plan(&b.build(), Some(TOTAL_DEFAULT), None);
        assert_eq!(p.required_min_available, expected_new, "Inkling 10432 {drafter}");
    }
}

trait CloneBuilder {
    fn clone_builder(&self) -> Builder;
}
impl CloneBuilder for Builder {
    fn clone_builder(&self) -> Builder {
        Builder {
            arch: self.arch,
            dtype: self.dtype,
            len: self.len,
            slots: self.slots,
            logits_rows: self.logits_rows,
            drafter: self.drafter,
            prefix: self.prefix,
            vision: self.vision,
            disk: self.disk,
            cap: self.cap,
            ram: self.ram,
            checkpoints: self.checkpoints,
            weights_delta: self.weights_delta,
            dflash_file_delta: self.dflash_file_delta,
            dflash_fp8: self.dflash_fp8,
            coded_requested: self.coded_requested,
        }
    }
}

#[test]
fn margin_mutation_moves_the_threshold_by_exactly_delta() {
    let base_b = builder_for("Q", "bf16", 327680, "dflash2");
    let base = raw_plan(&base_b.build(), Some(TOTAL_DEFAULT), Some(115 * GIB));
    let p0 = base.required_peak;
    for delta in [1i64, 256] {
        let mut b = base_b.clone_builder();
        b.weights_delta = delta;
        let p = raw_plan(&b.build(), Some(TOTAL_DEFAULT), None);
        assert_eq!(p.required_peak, p0 + delta as u64, "winning row +{delta}");
        assert_eq!(p.required_min_available, base.required_min_available + delta as u64);
        // old boundary now refuses; new minus 1 refuses; new equality passes
        assert!(plan(&b.build(), Some(TOTAL_DEFAULT), Some(base.required_min_available)).is_err());
        assert!(plan(&b.build(), Some(TOTAL_DEFAULT), Some(p.required_min_available - 1)).is_err());
        assert!(plan(&b.build(), Some(TOTAL_DEFAULT), Some(p.required_min_available)).is_ok());
    }
    // A non-winning row (the DFlash upload's file-length transient) does not
    // move the long-prefill peak or the boot minimum.
    let mut nb = base_b.clone_builder();
    nb.dflash_file_delta = 1 << 20;
    let np = raw_plan(&nb.build(), Some(TOTAL_DEFAULT), None);
    assert_eq!(np.required_peak, p0, "non-winning upload row");
    assert_eq!(np.required_min_available, base.required_min_available);
}

#[test]
fn ram_auto_off_static_and_live_floors_and_validation() {
    // raw coding so the 4 GiB RAM candidate passes static capacity at 124608 MiB
    let mut b = builder_for("Q", "bf16", 327680, "dflash2");
    b.ram = 4 * GIB;
    b.coded_requested = false;
    let inputs = b.build();
    // invalid sub-block explicit requests fail even when skipped/under pressure
    for bad in [1u64, (2u64 << 20) - 1] {
        let mut badb = b.clone_builder();
        badb.ram = bad;
        let bi = badb.build();
        let snap = MemorySnapshot { skip: true, ..snapshot(None, Some(0)) };
        match MemoryPlan::build(&bi, &snap, &MarginPolicy::DEFAULT) {
            Err(PlanError::Invalid(_)) => {}
            other => panic!("{bad} bytes should be invalid: {other:?}"),
        }
    }
    let mut okb = b.clone_builder();
    okb.ram = 2 << 20;
    assert!(MemoryPlan::build(&okb.build(), &snapshot(None, None), &MarginPolicy::DEFAULT).is_ok());

    // find the requested-RAM live threshold
    let with_ram = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
    assert_eq!(with_ram.effective().ram_store_bytes, 4 * GIB);
    let ram = with_ram.projections.ram.as_ref().unwrap();
    // D3: the live check is whole peak + floor; the printed minimum also
    // includes the startup allowance U.  One byte below the live floor drops
    // RAM to 0 as a whole, snapshots and disk remain, exactly one auto-off.
    let ram_live = ram.whole_peak + ram.floor;
    assert_eq!(ram.min_available, (ram_live + MarginPolicy::DEFAULT.startup_unmodeled).max(with_ram.required_min_available));
    let short = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(ram_live - 1));
    assert_eq!(short.effective().ram_store_bytes, 0);
    assert!(short.effective().snapshots && short.effective().disk);
    let ram_offs: Vec<_> = short.auto_offs.iter().filter(|a| a.feature == "prefix RAM").collect();
    assert_eq!(ram_offs.len(), 1, "{:?}", short.auto_offs);
    let line = ram_offs[0].line();
    assert!(line.contains("requested=4.0GiB") && line.contains("effective=0"), "{line}");
    assert!(line.contains("live headroom"), "{line}");
    // equality keeps the requested arena
    let exact = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(ram_live));
    assert_eq!(exact.effective().ram_store_bytes, 4 * GIB);
    assert!(exact.auto_offs.is_empty());

    // snapshots-only late sample: pending + snapshots + ring + 512 MiB − 1
    // refuses; equality passes (RAM zero cannot help mandatory rows)
    let mut sb = builder_for("Q", "bf16", 327680, "dflash2");
    sb.ram = 0;
    sb.coded_requested = false;
    let si = sb.build();
    let mut sp = raw_plan(&si, Some(TOTAL_DEFAULT), Some(115 * GIB));
    let pending = 12_345u64;
    let snapshots = sp.layout.prefix_snapshot_bytes;
    let ring = sp.layout.disk_ring_bytes;
    let mandatory = snapshots + ring + pending;
    let mapped = sp.layout.kv_counted;
    let disk_budget = sp.layout.prefix_info.as_ref().unwrap().disk_budget;
    let raw_snap = sp.layout.prefix_snapshot_seg;
    let r = sp.prepare_prefix(4, 0, true, disk_budget, raw_snap, Some(mandatory + LATE_MARGIN - 1), false, pending, mapped);
    assert!(r.is_err(), "one byte below LATE_MARGIN must refuse");
    assert!(sp.prepare_prefix(4, 0, true, disk_budget, raw_snap, Some(mandatory + LATE_MARGIN), false, pending, mapped).is_ok());
}

#[test]
fn invariant_figures_stay_fixed_across_live_samples() {
    // D3: the required peak/minimum, candidate whole peaks and printed minima
    // are invariant across live samples; the forecast-driven static choice and
    // effective peak depend on the sample.
    for ram in [0u64, 4 * GIB] {
        let mut b = builder_for("Q", "fp8", 655360, "dflash2");
        b.ram = ram;
        let inputs = b.build();
        let p115 = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
        let p35 = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(35 * GIB));
        assert_eq!(p115.required_peak, p35.required_peak, "ram={ram}");
        assert_eq!(p115.required_min_available, p35.required_min_available, "ram={ram}");
        assert_eq!(p115.minima(), p35.minima(), "ram={ram}");
        for (a, b) in [(&p115.projections.dense, &p35.projections.dense), (&p115.projections.hc, &p35.projections.hc)] {
            assert_eq!(
                a.as_ref().map(|c| (c.whole_peak, c.floor, c.min_available)),
                b.as_ref().map(|c| (c.whole_peak, c.floor, c.min_available)),
                "ram={ram}"
            );
        }
        assert!(p35.projections.required_refusal.is_some(), "35 GiB refuses the published maximum");
        assert!(p115.projections.required_refusal.is_none());
        assert_eq!(
            p115.effective_peak_bytes,
            p115.layout.effective_peak(p115.effective().dense_coded, p115.effective().hc_coded, p115.effective().ram_store_bytes).unwrap()
        );
    }
}

#[test]
fn skipped_and_missing_samples_keep_structural_validation() {
    let inputs = builder_for("Q", "bf16", 327680, "dflash2").build();
    let mut snap = snapshot(Some(TOTAL_DEFAULT), Some(0));
    snap.skip = true;
    assert!(MemoryPlan::check(&inputs, &snap, &MarginPolicy::DEFAULT).is_ok());
    // unknown available passes the live comparison
    let snap_none = snapshot(Some(TOTAL_DEFAULT), None);
    assert!(MemoryPlan::check(&inputs, &snap_none, &MarginPolicy::DEFAULT).is_ok());
    // structural errors are not bypassed by skip
    let mut bad = inputs.clone();
    bad.kv_pool = Some(8 * GIB);
    bad.granularity = 0;
    let snap_bad = MemorySnapshot { skip: true, ..snapshot(None, None) };
    assert!(matches!(
        MemoryPlan::build(&bad, &snap_bad, &MarginPolicy::DEFAULT),
        Err(PlanError::Invalid(_))
    ));
    // partial weights never report a verified fit
    let mut partial = inputs.clone();
    partial.weights.warmable = 0;
    partial.weights.partial = true;
    let pp = raw_plan(&partial, Some(TOTAL_DEFAULT), Some(115 * GIB));
    assert!(pp.projections.required_refusal.as_deref().is_some_and(|r| r.contains("partial/unknown")));
    assert!(MemoryPlan::check(&partial, &snapshot(Some(TOTAL_DEFAULT), Some(115 * GIB)), &MarginPolicy::DEFAULT).is_err());
}

#[test]
fn kv_floor_report_matches_a_one_slot_plan_and_the_needed_budget() {
    for (model, dtype, drafter) in [
        ("Q", "bf16", "dflash2"),
        ("Q", "fp8", "dflash2"),
        ("I", "bf16", "dspark"),
        ("I", "fp8", "dspark"),
    ] {
        let slots = 4usize;
        let max_len = 262144usize;
        // 128k rows minus KV_PAD: the floor at this row count maps the same
        // pages as a one-slot plan whose max_len is rounded up to 128k.
        let rows = 131072usize - 128;
        let mut b = builder_for(model, dtype, max_len, drafter);
        b.slots = slots;
        b.cap = Some(64 * GIB);
        let inputs = b.build();
        let plan = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
        let r = plan.kv_floor_report(rows).unwrap_or_else(|e| panic!("{model} {dtype}: {e}"));
        // floor bytes equal a one-slot plan's counted KV at the same length
        let mut b1 = builder_for(model, dtype, rows, drafter);
        b1.slots = 1;
        b1.cap = Some(64 * GIB);
        let p1 = raw_plan(&b1.build(), Some(TOTAL_DEFAULT), Some(115 * GIB));
        assert_eq!(r.floor_bytes, p1.layout.kv_counted, "{model} {dtype} one-slot floor");
        assert!(r.rows == rows && r.reach >= r.needed && r.needed > 0);
        // needed fits and needed - 1 does not: slot_cap covers kv_fresh(max_len)
        let max_fresh = r.needed - (slots as u64 - 1) * r.floor_bytes;
        let check = |cap: u64| {
            let mut b2 = builder_for(model, dtype, max_len, drafter);
            b2.slots = slots;
            b2.cap = Some(cap);
            let p = raw_plan(&b2.build(), Some(TOTAL_DEFAULT), Some(115 * GIB));
            p.kv_floor_report(rows).unwrap()
        };
        let fit = check(r.needed);
        assert_eq!(fit.slot_cap, max_fresh, "{model} {dtype} needed slot_cap");
        let short = check(r.needed - 1);
        assert_eq!(short.slot_cap, max_fresh - 1, "{model} {dtype} needed-1 slot_cap");
        assert!(short.slot_cap < max_fresh);
        // refused inputs: rows 0, rows >= max_len, dense plan
        assert!(plan.kv_floor_report(0).is_err());
        assert!(plan.kv_floor_report(max_len).is_err());
        let mut dense = builder_for(model, dtype, max_len, drafter);
        dense.slots = slots;
        dense.cap = None;
        assert!(raw_plan(&dense.build(), Some(TOTAL_DEFAULT), Some(115 * GIB)).kv_floor_report(rows).is_err());
    }
}

#[test]
fn memledger_scope_names_are_plan_owners() {
    let mut owners: std::collections::BTreeSet<&'static str> = Default::default();
    let cases: Vec<(&str, Builder)> = vec![
        ("Q", builder_for("Q", "bf16", 327680, "dflash2")),
        ("Q-mtp", builder_for("Q", "bf16", 327680, "mtp")),
        ("Q-ram", {
            let mut b = builder_for("Q", "bf16", 327680, "dflash2");
            b.ram = 2 << 20;
            b
        }),
        ("Q-pool", {
            let mut b = builder_for("Q", "bf16", 327680, "dflash2");
            b.cap = Some(64 * GIB);
            b
        }),
        ("I", builder_for("I", "bf16", 524288, "dspark")),
        ("I-pool", {
            let mut b = builder_for("I", "bf16", 524288, "dspark");
            b.cap = Some(64 * GIB);
            b
        }),
    ];
    for (_tag, b) in cases {
        let p = raw_plan(&b.build(), Some(TOTAL_DEFAULT), None);
        for row in &p.rows {
            owners.insert(row.owner);
        }
    }
    let mut missing = Vec::new();
    for &name in tenyak_cuda::memledger::SCOPE_NAMES {
        if !owners.contains(name) {
            missing.push(name);
        }
    }
    assert!(missing.is_empty(), "scope names not in any plan owner list: {missing:?}");
}

#[test]
fn resolve_facts_is_consistent() {
    // Layout facts must expose the checked invariants the policy relies on.
    let inputs = builder_for("Q", "bf16", 327680, "dflash2").build();
    let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
    let f: &LayoutFacts = &p.layout;
    assert!(f.required_peak > 0);
    assert!(f.dense_pack_bytes > f.dense_slab_bytes);
    assert!(f.both_pack_bytes > f.both_slab_bytes);
    assert!(f.both_slab_bytes > f.dense_slab_bytes);
    let _ = RowKind::Required;
}

#[test]
fn warm_budget_deltas_follow_the_pool_clamp_and_selected_slab() {
    let gib = |b: u64| format!("{:.4}", b as f64 / GIB as f64);
    // Q 4x10432 MTP cap64: counted 1.117188 GiB; raw 109.0331; selected H 105.5526
    let mut q = Builder::qwen("bf16", 10432, "mtp");
    q.cap = Some(64 * GIB);
    q.prefix = false;
    q.vision = false;
    q.disk = false;
    let qi = q.build();
    let qp = raw_plan(&qi, Some(TOTAL_DEFAULT), None);
    assert_eq!(format!("{:.6}", qp.layout.kv_counted as f64 / GIB as f64), "1.117188");
    assert_eq!(gib(TOTAL_DEFAULT - qp.layout.warm_claim_without_slab), "109.0331");
    assert_eq!(gib(TOTAL_DEFAULT - qp.layout.warm_claim_without_slab - qp.layout.both_slab_bytes), "105.5526");
    assert!(qp.projections.static_choices.hc_coded && qp.projections.static_choices.dense_coded);
    // Q 4x10432 off cap64: counted 1.015625; raw 109.1347; selected H 105.7167
    let mut qoff = q.clone_builder();
    qoff.drafter = "off";
    let qoi = qoff.build();
    let qop = raw_plan(&qoi, Some(TOTAL_DEFAULT), None);
    assert_eq!(format!("{:.6}", qop.layout.kv_counted as f64 / GIB as f64), "1.015625");
    assert_eq!(gib(TOTAL_DEFAULT - qop.layout.warm_claim_without_slab), "109.1347");
    assert_eq!(gib(TOTAL_DEFAULT - qop.layout.warm_claim_without_slab - qop.layout.both_slab_bytes), "105.7167");
    // I 4x10432 DSpark / off cap64
    let mut i = Builder::inkling("bf16", 10432, "dspark");
    i.cap = Some(64 * GIB);
    i.prefix = false;
    i.vision = false;
    i.disk = false;
    let ip = raw_plan(&i.build(), Some(TOTAL_DEFAULT), None);
    assert_eq!(format!("{:.6}", ip.layout.kv_counted as f64 / GIB as f64), "1.546875");
    assert_eq!(gib(TOTAL_DEFAULT - ip.layout.warm_claim_without_slab), "106.0345");
    let mut ioff = i.clone_builder();
    ioff.drafter = "off";
    let iop = raw_plan(&ioff.build(), Some(TOTAL_DEFAULT), None);
    assert_eq!(format!("{:.6}", iop.layout.kv_counted as f64 / GIB as f64), "1.375000");
    assert_eq!(gib(TOTAL_DEFAULT - iop.layout.warm_claim_without_slab), "107.0920");
    // Q/F 32x131072 pooled cap8 (counted in full), MTP and fp8 off
    for (model, dtype, drafter) in [("Q", "bf16", "mtp"), ("F", "bf16", "mtp"), ("Q", "fp8", "off")] {
        let mut b = builder_for(model, dtype, 131072, drafter);
        b.slots = 32;
        b.cap = Some(8 * GIB);
        b.prefix = false;
        b.vision = false;
        b.disk = false;
        let p = raw_plan(&b.build(), Some(TOTAL_DEFAULT), None);
        assert_eq!(p.layout.kv_counted, 8 * GIB);
        assert_eq!(gib(TOTAL_DEFAULT - p.layout.warm_claim_without_slab), "100.4596");
        let sel = if p.layout.both_slab_bytes > p.layout.dense_slab_bytes {
            p.layout.both_slab_bytes
        } else {
            p.layout.dense_slab_bytes
        };
        let want = if drafter == "mtp" { "96.9792" } else { "97.0417" };
        assert_eq!(gib(TOTAL_DEFAULT - p.layout.warm_claim_without_slab - sel), want, "{model} {dtype} {drafter}");
    }
}

#[test]
fn old_new_boundaries_at_equality_and_one_byte_including_newly_admitted() {
    // Bare Q/fp8 640k MTP threshold under the 3.5625 GiB reserve
    let mut b = builder_for("Q", "fp8", 655360, "mtp");
    b.prefix = false;
    b.vision = false;
    b.disk = false;
    let inputs = b.build();
    let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), None);
    let new = 114_585_428_248u64 + BOOT_DELTA;
    let old = 115_616_454_824u64;
    assert_eq!(p.required_min_available, new);
    assert!(new > old, "the 3.5625 GiB reserve closes the former newly admitted interval");
    assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(new)).is_ok());
    assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(new - 1)).is_err());
    assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(old)).is_err());
    assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(old + 1)).is_err());
    // Positive diff: F/bf16 768k MTP with prefix (old < new)
    let mut b = builder_for("F", "bf16", 786432, "mtp");
    b.vision = false;
    b.disk = false;
    let inputs = b.build();
    let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), None);
    let new = p.required_min_available;
    let old = 123_450_037_416u64;
    assert_eq!(new, (123_452_112_152u64 + BOOT_DELTA));
    assert!(new > old, "positive diff closes [old, new)");
    assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(old)).is_err());
    assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(new - 1)).is_err());
    assert!(plan(&inputs, Some(TOTAL_DEFAULT), Some(new)).is_ok());
}

#[test]
fn optional_floors_warmer_and_negative_headroom_boundaries() {
    // D3: live admission uses whole peak + floor (dense 8 GiB, HC 9 GiB);
    // the printed minimum is T + U + floor.
    let inputs = builder_for("Q", "bf16", 327680, "dflash2").build();
    let base = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
    let d = base.projections.dense.as_ref().unwrap();
    let h = base.projections.hc.as_ref().unwrap();
    assert_eq!(d.floor, 8 * GIB);
    assert_eq!(h.floor, 9 * GIB);
    assert_eq!(h.min_available, (h.whole_peak + h.floor + MarginPolicy::DEFAULT.startup_unmodeled).max(base.required_min_available));
    assert_eq!(d.min_available, (d.whole_peak + d.floor + MarginPolicy::DEFAULT.startup_unmodeled).max(base.required_min_available));
    let live_h = (h.whole_peak + h.floor).max(base.required_min_available);
    let at_h = raw_plan(&inputs, None, Some(live_h));
    assert!(at_h.effective().dense_coded && at_h.effective().hc_coded);
    let below_h = raw_plan(&inputs, None, Some(live_h - 1));
    assert!(below_h.effective().dense_coded && !below_h.effective().hc_coded);
    let live_d = (d.whole_peak + d.floor).max(base.required_min_available);
    let at_d = raw_plan(&inputs, None, Some(live_d));
    assert!(at_d.effective().dense_coded && !at_d.effective().hc_coded);
    let below_d = raw_plan(&inputs, None, Some(live_d - 1));
    assert!(!below_d.effective().dense_coded);
    assert!(below_d.auto_offs.iter().any(|a| a.feature == "coded" && a.line().starts_with("[coded] off for this run: requested=dense+hc effective=raw reason=")));
    assert!(below_h.auto_offs.iter().any(|a| a.feature == "coded hc" && a.line().starts_with("[coded] hc off for this run: requested=dense+hc effective=dense reason=")));

    // negative total-based forecast: optional choices blocked, raw still fits
    let inputs = builder_for("Q", "fp8", 655360, "dflash2").build();
    let p = raw_plan(&inputs, Some(107 * GIB), None);
    assert!(p.projections.required_refusal.is_none());
    assert!(!p.projections.static_choices.dense_coded);
    let h = p.projections.hc.as_ref().unwrap();
    assert!(!h.static_ok);
    assert!(h.static_reason.as_deref().is_some_and(|r| r.contains("static forecast")), "{h:?}");

    // zero snapshots: no snapshot pool row and a smaller peak
    let mut zb = builder_for("Q", "bf16", 327680, "dflash2");
    zb.checkpoints = 0;
    zb.vision = false;
    zb.disk = false;
    zb.coded_requested = false;
    let z = raw_plan(&zb.build(), Some(TOTAL_DEFAULT), None);
    assert_eq!(z.layout.prefix_snapshot_bytes, 0);
    assert_eq!(z.rows.iter().filter(|r| r.owner == "prefix cache").count(), 0);
    // absent MTP head means no MTP rows even if requested
    let mut mb = builder_for("Q", "bf16", 327680, "mtp");
    mb.prefix = false;
    mb.vision = false;
    mb.disk = false;
    mb.coded_requested = false;
    let mut mi = mb.build();
    mi.qwen.as_mut().unwrap().has_mtp = false;
    let mp = raw_plan(&mi, None, None);
    assert!(mp.rows.iter().all(|r| !r.owner.starts_with("mtp")));
}

#[test]
fn report_lines_are_stable_and_downgrades_use_the_shared_format() {
    let inputs = builder_for("Q", "bf16", 393216, "dflash2").build();
    let a = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
    let b = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
    assert_eq!(a.report_lines(), b.report_lines());
    let ar = a.report_lines();
    let minima: Vec<&String> = ar.iter().filter(|l| l.contains("minimum MemAvailable")).collect();
    assert_eq!(minima.len(), 1);
    assert!(minima[0].contains("boot ") && minima[0].contains("keep_dense ") && minima[0].contains("keep_hc "));
    assert!(minima[0].contains("(plan-level)"));
    assert!(ar.iter().any(|l| l.starts_with("[memory] effective_peak_bytes=")));
    assert!(ar.iter().any(|l| l == &format!("[memory] required_peak_bytes={}", a.required_peak)));
    assert!(ar.iter().any(|l| l.contains("phases:") && l.contains("Boot=") && l.contains("Warm=") && l.contains("Steady=") && l.contains("LongPrefill=")));
    // identical inputs at a lower live sample keep the same three minima text
    let c = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(35 * GIB));
    let cr = c.report_lines();
    let min_c: Vec<&String> = cr.iter().filter(|l| l.contains("minimum MemAvailable")).collect();
    assert_eq!(minima, min_c);
}

#[test]
fn recheck_packing_640k_drops_hc_then_dense_and_keeps_dense_above_116_gib() {
    let inputs = builder_for("Q", "fp8", 655360, "dflash2").build();
    let base = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
    assert!(base.effective().dense_coded && base.effective().hc_coded);
    let outstanding = base.layout.lazy_extra_bytes;

    // The measured 10.8346 GiB pack-time sample: HC first, then dense.
    let mut low = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
    let drops = low
        .recheck_packing(Some((10.8346 * GIB as f64) as u64), false, 0, 0, outstanding)
        .unwrap();
    assert_eq!(drops.len(), 2, "Q BF16 fp8 640k at 10.8346 GiB");
    assert_eq!(drops[0].feature, "coded hc");
    assert_eq!(drops[1].feature, "coded");
    assert!(!low.effective().dense_coded && !low.effective().hc_coded);

    // At 11.6 GiB HC goes but dense stays.
    let mut mid = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
    let drops = mid
        .recheck_packing(Some((11.6 * GIB as f64) as u64), false, 0, 0, outstanding)
        .unwrap();
    assert_eq!(drops.len(), 1, "Q BF16 fp8 640k at 11.6 GiB");
    assert_eq!(drops[0].feature, "coded hc");
    assert!(mid.effective().dense_coded && !mid.effective().hc_coded);
}

#[test]
fn row5_planned_dense_at_116_drops_to_raw_with_a_realistic_draw() {
    let inputs = builder_for("Q", "fp8", 720896, "dflash2").build();
    let start = 116 * GIB;
    let base = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(start));
    assert!(base.effective().dense_coded && !base.effective().hc_coded, "row 5 starts dense at 116");
    let dense = base.projections.dense.as_ref().unwrap();
    let slab = base.layout.dense_pack_bytes();
    let outstanding = base.layout.lazy_extra_bytes;
    assert!(dense.whole_peak > slab + outstanding);
    for draw in [2 * GIB, 3 * GIB] {
        // At coding-pack start the dense slab and lazy rows are still
        // unallocated; the engine's unplanned draw (R_boot) has already come
        // out of MemAvailable.  2+ GiB is the range seen from starts near 116.
        let allocated = dense.whole_peak - slab - outstanding;
        let avail = start - allocated - draw;
        let mut p = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(start));
        let drops = p.recheck_packing(Some(avail), false, 0, 0, outstanding).unwrap();
        assert_eq!(drops.len(), 1, "draw {draw}: {drops:?}");
        assert_eq!(drops[0].feature, "coded");
        assert!(!p.effective().dense_coded, "draw {draw}: row 5 goes raw at pack time");
    }
}

#[test]
fn prefix_ram_rounds_down_to_whole_blocks_like_store() {
    use crate::prefixstore::BLOCK;
    let block = BLOCK as u64;
    assert_eq!(normalize_prefix_ram(0).unwrap(), 0);
    for bad in [1u64, block - 1] {
        assert!(matches!(normalize_prefix_ram(bad), Err(PlanError::Invalid(_))), "{bad} bytes");
    }
    assert_eq!(normalize_prefix_ram(block).unwrap(), block);
    assert_eq!(normalize_prefix_ram(block + 1).unwrap(), block);
    assert_eq!(normalize_prefix_ram(block + block - 1).unwrap(), block);
    let ram_0_1 = crate::kvpool::gib_bytes(0.1).unwrap() as u64;
    let norm_0_1 = normalize_prefix_ram(ram_0_1).unwrap();
    assert_eq!(norm_0_1, (ram_0_1 / block) * block);
    assert!(norm_0_1 >= block && norm_0_1 < ram_0_1);
    let ram_1_3 = crate::kvpool::gib_bytes(1.3).unwrap() as u64;
    let norm_1_3 = normalize_prefix_ram(ram_1_3).unwrap();
    assert_eq!(norm_1_3, (ram_1_3 / block) * block);
    assert!(norm_1_3 >= block && norm_1_3 < ram_1_3);
    for (raw, want) in [(ram_0_1, norm_0_1), (ram_1_3, norm_1_3), (block + 1, block)] {
        let mut b = builder_for("Q", "bf16", 131072, "dflash2");
        b.ram = raw;
        b.coded_requested = false;
        let inputs = b.build();
        let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
        assert_eq!(p.layout.ram_store_max, want, "raw={raw}");
        assert_eq!(p.effective().ram_store_bytes, want, "raw={raw}");
    }
    for bad in [1u64, block - 1] {
        let mut b = builder_for("Q", "bf16", 131072, "dflash2");
        b.ram = bad;
        let snap = snapshot(Some(TOTAL_DEFAULT), Some(115 * GIB));
        let r = MemoryPlan::build(&b.build(), &snap, &MarginPolicy::DEFAULT);
        assert!(matches!(r, Err(PlanError::Invalid(_))), "raw={bad} projection");
        let mut base_b = builder_for("Q", "bf16", 131072, "dflash2");
        base_b.ram = 0;
        let mut p = raw_plan(&base_b.build(), Some(TOTAL_DEFAULT), Some(115 * GIB));
        let disk_budget = p.layout.prefix_info.as_ref().unwrap().disk_budget;
        let raw_snap = p.layout.prefix_snapshot_seg;
        let r = p.prepare_prefix(4, bad, true, disk_budget, raw_snap, Some(60 * GIB), false, 0, 0);
        assert!(matches!(r, Err(PlanError::Invalid(_))), "raw={bad} prepare_prefix");
    }
}

fn prepare_prefix_case(label: &str, inputs: &PlanInputs, raw_snap: u64, disk_budget: u64) {
    let base = raw_plan(inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
    assert!(base.projections.required_refusal.is_none(), "{label}: base refuses");
    let mut fit = base.clone();
    let eff = fit
        .prepare_prefix(4, 4 * GIB, true, disk_budget, raw_snap, Some(60 * GIB), false, 0, 0)
        .unwrap_or_else(|e| panic!("{label}: fit: {e}"));
    assert_eq!(eff, 4 * GIB, "{label}: fits and keeps requested RAM");
    assert_eq!(fit.effective().ram_store_bytes, 4 * GIB, "{label}");
    assert!(fit.effective().snapshots && fit.effective().disk, "{label}");
    assert!(fit.auto_offs.iter().all(|a| a.feature != "prefix RAM"), "{label}: {:?}", fit.auto_offs);

    let mut drop = base.clone();
    let eff = drop
        .prepare_prefix(4, 4 * GIB, true, disk_budget, raw_snap, Some(9 * GIB), false, 0, 0)
        .unwrap_or_else(|e| panic!("{label}: drop: {e}"));
    assert_eq!(eff, 0, "{label}: tight sample drops RAM to 0");
    assert_eq!(drop.effective().ram_store_bytes, 0, "{label}");
    assert!(drop.effective().snapshots && drop.effective().disk, "{label}: keeps snapshots/disk");
    let offs: Vec<_> = drop.auto_offs.iter().filter(|a| a.feature == "prefix RAM").collect();
    assert_eq!(offs.len(), 1, "{label}: {:?}", drop.auto_offs);
    let line = offs[0].line();
    assert!(line.starts_with("[memory] prefix RAM requested=4.0GiB effective=0 reason=live headroom"), "{label}: {line}");
    let logged = drop.log_pending_auto_offs();
    assert!(logged.iter().any(|a| a.line() == line), "{label}: log line");
    let snap_seg = if raw_snap == 0 { 0 } else { (raw_snap + 255) & !255 };
    let snap_rows = if snap_seg == 0 { 0 } else { snap_seg * 4 * inputs.slots as u64 };
    let slot_bytes: u64 = if disk_budget < (512u64 << 20) { 4 << 20 } else { 64 << 20 };
    let ring: u64 = slot_bytes * 4;
    let extra = snap_rows.saturating_sub(base.layout.prefix_snapshot_bytes)
        + ring.saturating_sub(base.layout.disk_ring_bytes);
    assert_eq!(drop.effective_peak_bytes, base.effective_peak_bytes + extra, "{label}");
}

#[test]
fn prepare_prefix_keeps_and_drops_ram_on_outstanding_demand_both_models() {
    // Qwen dense, with and without prefix planned.
    for with_prefix in [true, false] {
        let mut b = builder_for("Q", "bf16", 131072, "dflash2");
        b.prefix = with_prefix;
        b.vision = with_prefix;
        b.disk = with_prefix;
        let inputs = b.build();
        let (raw_snap, disk_budget) = if with_prefix {
            let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
            (p.layout.prefix_snapshot_seg, p.layout.prefix_info.as_ref().unwrap().disk_budget)
        } else {
            (64 * 1024, 128 * GIB)
        };
        prepare_prefix_case(&format!("Q dense prefix={with_prefix}"), &inputs, raw_snap, disk_budget);
    }
    // Qwen raw, with and without prefix planned.
    for with_prefix in [true, false] {
        let mut b = builder_for("Q", "bf16", 131072, "dflash2");
        b.prefix = with_prefix;
        b.vision = with_prefix;
        b.disk = with_prefix;
        b.coded_requested = false;
        let inputs = b.build();
        let (raw_snap, disk_budget) = if with_prefix {
            let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
            (p.layout.prefix_snapshot_seg, p.layout.prefix_info.as_ref().unwrap().disk_budget)
        } else {
            (64 * 1024, 128 * GIB)
        };
        prepare_prefix_case(&format!("Q raw prefix={with_prefix}"), &inputs, raw_snap, disk_budget);
    }
    // Inkling raw, with and without prefix planned.
    for with_prefix in [true, false] {
        let mut b = builder_for("I", "bf16", 131072, "dspark");
        b.prefix = with_prefix;
        b.vision = with_prefix;
        b.disk = with_prefix;
        let inputs = b.build();
        let (raw_snap, disk_budget) = if with_prefix {
            let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
            (p.layout.prefix_snapshot_seg, p.layout.prefix_info.as_ref().unwrap().disk_budget)
        } else {
            (64 * 1024, 128 * GIB)
        };
        prepare_prefix_case(&format!("I raw prefix={with_prefix}"), &inputs, raw_snap, disk_budget);
    }
}

#[test]
fn overflow_controls_refuse_instead_of_wrapping() {
    let policy = MarginPolicy::DEFAULT;
    assert!(!policy.required_fits(u64::MAX, Some(u64::MAX), false));
    assert!(!policy.optional_fits(u64::MAX, policy.optional_floor, Some(u64::MAX), false));
    assert_eq!(policy.required_min(u64::MAX), u64::MAX);
    assert!(policy.optional_forecast(Some(u64::MAX), Some(u64::MAX), u64::MAX).is_some());

    let snap = snapshot(Some(TOTAL_DEFAULT), Some(115 * GIB));
    let mut bad_prefix = builder_for("Q", "bf16", 327680, "dflash2");
    bad_prefix.checkpoints = usize::MAX;
    assert!(matches!(
        MemoryPlan::build(&bad_prefix.build(), &snap, &MarginPolicy::DEFAULT),
        Err(PlanError::Invalid(_))
    ));

    let mut huge_ram = builder_for("Q", "bf16", 131072, "dflash2");
    huge_ram.ram = u64::MAX;
    assert!(matches!(
        MemoryPlan::build(&huge_ram.build(), &snap, &MarginPolicy::DEFAULT),
        Err(PlanError::Invalid(_))
    ));

    let dir = std::env::temp_dir().join(format!("tenyak-dflash-overflow-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("model.safetensors"), u64::MAX.to_le_bytes()).unwrap();
    let err = crate::arch::qwen4::dflash::dflash_meta(&dir).unwrap_err();
    assert!(err.contains("header length"), "{err}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn report_peak_table_and_phase_headroom_are_reconcilable() {
    let inputs = builder_for("Q", "bf16", 327680, "dflash2").build();
    let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
    let table = crate::memplan::report::format_peak_table(&p);
    assert!(table.contains("phase=") && table.contains("substep="), "{table}");
    assert!(table.contains("limiting row "), "{table}");
    assert!(table.contains("row owner="), "{table}");
    assert!(table.contains("backing="), "{table}");
    assert!(table.contains("count="), "{table}");
    assert!(table.contains("owner_totals:"), "{table}");
    assert!(table.contains("sum_check: ok"), "{table}");
    let phases = crate::memplan::report::format_phase_headroom(&p);
    for kind in ["Boot", "Warm", "Steady", "LongPrefill"] {
        assert!(phases.contains(&format!("phase {kind}")), "{phases}");
    }
    assert!(phases.contains("planned_headroom_total="), "{phases}");
    assert!(phases.contains("planned_headroom_live="), "{phases}");
    let full = crate::memplan::report::format_plan(&p);
    assert!(full.contains("owner_totals:") && full.contains("planned_headroom_live="), "{full}");
    let err = plan(&inputs, Some(TOTAL_DEFAULT), Some(p.required_min_available - 1)).unwrap_err().to_string();
    assert!(err.contains("row owner=") && err.contains("owner_totals:"), "{err}");
}

#[test]
fn prepare_prefix_exact_boundary_pending_warm_and_unplanned_mandatory() {
    use crate::memguard::LATE_MARGIN;
    // Engine built without PlannedStartup::prefix: raw snapshot/ring bytes are
    // computed by prepare_prefix, not read from the planned rows.
    let mut b = builder_for("Q", "bf16", 131072, "dflash2");
    b.prefix = false;
    b.vision = false;
    b.disk = false;
    let inputs = b.build();
    let base = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
    let disk_budget = 128 * GIB;
    let raw_snap = 64 * 1024;
    let pending = GIB;
    let mut dry = base.clone();
    dry.prepare_prefix(4, 0, true, disk_budget, raw_snap, Some(60 * GIB), false, pending, 0)
        .unwrap();
    let mandatory = dry.layout.prefix_snapshot_bytes
        + dry.layout.disk_ring_bytes
        + dry.layout.kv_counted
        + pending;
    let mut short_mandatory = base.clone();
    let err = short_mandatory
        .prepare_prefix(
            4,
            0,
            true,
            disk_budget,
            raw_snap,
            Some(mandatory + LATE_MARGIN - 1),
            false,
            pending,
            0,
        )
        .unwrap_err();
    let msg = err.to_string();
    assert!(msg.contains("prefix snapshots/ring mandatory shortfall"), "{msg}");
    assert!(msg.contains("row owner=") && msg.contains("limiting row "), "{msg}");
    assert!(base
        .clone()
        .prepare_prefix(
            4,
            0,
            true,
            disk_budget,
            raw_snap,
            Some(mandatory + LATE_MARGIN),
            false,
            pending,
            0
        )
        .is_ok());

    // Exact RAM boundary with pending_warm > 0:
    // outstanding = mandatory + lazy + selected pack + requested RAM.
    let pending_slab_pack = if dry.effective().hc_coded {
        dry.layout.both_pack_bytes
    } else if dry.effective().dense_coded {
        dry.layout.dense_pack_bytes
    } else {
        0
    };
    let outstanding = mandatory
        + dry.layout.lazy_extra_bytes
        + pending_slab_pack
        + 4 * GIB;
    let boundary = outstanding + 8 * GIB;
    let mut exact = base.clone();
    let eff = exact
        .prepare_prefix(4, 4 * GIB, true, disk_budget, raw_snap, Some(boundary), false, pending, 0)
        .unwrap();
    assert_eq!(eff, 4 * GIB, "exact outstanding+floor keeps RAM");
    let mut below = base.clone();
    let eff = below
        .prepare_prefix(4, 4 * GIB, true, disk_budget, raw_snap, Some(boundary - 1), false, pending, 0)
        .unwrap();
    assert_eq!(eff, 0, "one byte below outstanding+floor drops RAM");
    assert!(below
        .auto_offs
        .iter()
        .any(|a| a.feature == "prefix RAM" && a.line().contains("outstanding")));
    assert_eq!(below.layout.prefix_prepared_extra_bytes,
        dry.layout.prefix_snapshot_bytes + dry.layout.disk_ring_bytes);
}

#[test]
fn startup_summary_is_compact_and_has_no_duplicate_lines() {
    use crate::memplan::report::{
        format_phase_headroom, format_phase_headroom_static, format_startup_summary,
    };
    let inputs = builder_for("Q", "fp8", 655360, "dflash2").build();
    let base = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(115 * GIB));
    let hc = base.projections.hc.as_ref().unwrap();
    let live_hc = (hc.whole_peak + hc.floor).max(base.required_min_available);
    let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), Some(live_hc - 1));
    assert!(!p.auto_offs.is_empty(), "need a downgrade line in the fixture");
    let summary = format_startup_summary(&p);
    let summary_lines: Vec<&str> = summary.lines().collect();
    assert_eq!(summary_lines.len(), 6, "heading + four phases + effective: {summary_lines:?}");
    assert!(!summary.contains("row owner="), "{summary}");
    assert!(!summary.contains("minimum MemAvailable"), "{summary}");
    assert!(!summary.contains("[coded]") && !summary.contains("[memory] prefix RAM"), "{summary}");
    assert!(summary.contains("owners[") && summary.contains("planned_headroom_total="), "{summary}");
    assert!(summary.contains("planned_headroom_live="), "{summary}");
    for phase in ["Boot", "Warm", "Steady", "LongPrefill"] {
        assert!(summary.contains(&format!("phase {phase}")), "{summary}");
    }
    let mut all: Vec<String> = p.report_lines();
    all.extend(summary_lines.iter().map(|s| s.to_string()));
    all.extend(p.auto_offs.iter().map(|a| a.line()));
    let mut unique = all.clone();
    unique.sort();
    unique.dedup();
    assert_eq!(unique.len(), all.len(), "duplicate startup lines: {all:?}");
    let live = format_phase_headroom(&p);
    assert!(live.contains("planned_headroom_live="), "{live}");
    let stat = format_phase_headroom_static(&p);
    assert!(stat.contains("planned_headroom_total="), "{stat}");
    assert!(!stat.contains("planned_headroom_live="), "{stat}");
}

#[test]
fn tiny_mtp_pooled_kv_warmer_claim_matches_state_pool_with_head_share() {
    use crate::state::Qwen4StatePlan;
    use crate::workspace::Qwen4WorkspaceSizes;
    // The tiny MTP config carries mtp.* tensors but no mtp_num_hidden_layers
    // count; Qwen4Weights::resolve still builds the head, so the plan must count
    // the MTP head's page-rounded KV share in a pooled cache just as the runner.
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/oracle/tiny-model-mtp");
    let cfg = ModelConfig::from_dir(&dir).expect("tiny mtp config");
    let tc = match &cfg.arch {
        ArchConfig::Qwen4Moe(t) => (**t).clone(),
        _ => panic!("qwen config"),
    };
    let policy = StorePolicy::from_config(&cfg, true);
    let store = std::sync::Arc::new(
        tenyak_model::ModelStore::open_index_with_policy(&dir, policy, StoreOptions { include_mtp: true })
            .expect("tiny mtp store"),
    );
    let req = PlanRequest {
        slots: 4,
        max_len: 1024,
        max_tokens: 512,
        logits_rows: 16,
        kv_dtype: KvDtype::Bf16,
        kv_pool: Some(2 * GIB),
        granularity: PLAN_VMM_GRANULARITY as u64,
        granularity_source: GranularitySource::Assumed,
        drafter: Some(crate::drafter::Kind::Mtp),
        include_mtp: true,
        vision_patches: None,
        ..PlanRequest::default()
    };
    let inputs = collect_inputs(&cfg, &store, &req).expect("plan inputs");
    let qinfo = inputs.qwen.as_ref().expect("qwen info");
    assert!(qinfo.has_mtp, "tiny mtp checkpoint must be detected from mtp.* tensors");
    let state_plan = Qwen4StatePlan::with_granularity(
        &tc,
        req.slots,
        req.max_len,
        true,
        req.kv_dtype,
        PLAN_VMM_GRANULARITY,
    )
    .expect("state plan");
    let n_full = (0..tc.num_hidden_layers).filter(|&l| tc.is_full_attention(l)).count() as u64;
    let fresh = state_plan.kv_fresh(state_plan.max_len) as u64;
    let without_head = req.slots as u64 * fresh;
    let with_head = req.slots as u64 * (fresh + fresh / n_full);
    assert_eq!(crate::memplan::kv_counted_for(&state_plan, false, 2 * GIB).unwrap(), without_head);
    assert_eq!(crate::memplan::kv_counted_for(&state_plan, true, 2 * GIB).unwrap(), with_head);
    assert!(with_head > without_head, "MTP head KV share must be nonzero");

    let plan = MemoryPlan::build(
        &inputs,
        &MemorySnapshot { total: Some(TOTAL_DEFAULT), available: None, ..MemorySnapshot::default() },
        &MarginPolicy::DEFAULT,
    )
    .expect("plan");
    assert_eq!(plan.layout.kv_counted, with_head);
    let ws_device = Qwen4WorkspaceSizes::new(&tc, req.max_tokens, req.logits_rows).owned_total().unwrap() as u64;
    assert_eq!(
        plan.layout.warm_claim_without_slab,
        state_plan.device_bytes() as u64 + with_head + ws_device + (8u64 << 30)
    );
}

#[test]
fn dflash_fp8_option_plans_packed_weights_head_and_host_uploads() {
    let off = raw_plan(
        &builder_for("F", "bf16", 720896, "dflash2").build(),
        Some(TOTAL_DEFAULT),
        None,
    );
    let mut b = builder_for("F", "bf16", 720896, "dflash2");
    b.dflash_fp8 = true;
    let on = raw_plan(&b.build(), Some(TOTAL_DEFAULT), None);
    assert_eq!(on.required_peak, off.required_peak + 381_157_376);
    let upload = on
        .phase(PhaseKind::Boot)
        .substeps
        .iter()
        .find(|s| s.name == "dflash upload")
        .expect("dflash upload substep");
    for (name, bytes) in [("packed_fp8_host", 246_939_648u64), ("packed_head_host", 134_217_728)] {
        let r = upload
            .rows
            .iter()
            .map(|&id| &on.rows[id])
            .find(|r| r.owner == "dflash upload" && r.name == name)
            .unwrap_or_else(|| panic!("{name} in the dflash upload substep"));
        assert_eq!(r.bytes, bytes, "{name}");
        assert_eq!(r.backing, PlanBacking::Host, "{name}");
        assert_eq!(r.lifetime, Lifetime::Boot, "{name}");
        assert!(r.transient, "{name}");
    }
    assert_eq!(choice_label(&on, true), "R");
    assert_eq!(choice_label(&off, true), "D");
    for name in ["packed_fp8_host", "packed_head_host"] {
        assert!(
            off.rows.iter().all(|r| !(r.owner == "dflash upload" && r.name == name)),
            "off has no {name} row"
        );
    }
}

fn dense_inputs(
    cfg: crate::dense_kv::DenseKvConfig,
    cap: Option<u64>,
    prefix: bool,
    resident: u64,
) -> PlanInputs {
    let paged = cap.is_some();
    PlanInputs {
        arch: PlanArch::DenseKv,
        slots: 2,
        max_len: 4096,
        max_tokens: 8,
        logits_rows: 4,
        kv_dtype: KvDtype::Bf16,
        kv_pool: cap,
        granularity: if paged { PLAN_VMM_GRANULARITY as u64 } else { 1 },
        granularity_source: if paged { GranularitySource::Assumed } else { GranularitySource::Dense },
        drafter: DrafterInfo::Off,
        warm_mode: 1,
        warm_threads: 2,
        vision: None,
        prefix: prefix.then_some(PrefixInfo {
            checkpoints: 2,
            store_ram_requested: 0,
            disk_dir: false,
            disk_budget: 0,
        }),
        weights: WeightInfo { warmable: 1000, resident, imported: false, partial: false, ngram_bytes: 0 },
        coded: CodedInfo::none(),
        qwen: None,
        inkling: None,
        dense: Some(cfg),
        nemo: None,
        nemo_vision: None,
        assumptions: vec![],
    }
}

#[test]
fn dense_kv_plan_uses_native_rows_only() {
    use crate::dense_kv::test_config;
    use crate::state::DenseKvStatePlan;
    use crate::workspace::DenseKvWorkspaceSizes;
    let cfg = test_config();
    for (cap, prefix, resident) in [
        (None, false, 0),
        (None, true, 0),
        (Some(2 * GIB), true, 0),
        (None, false, 1000),
    ] {
        let inputs = dense_inputs(cfg.clone(), cap, prefix, resident);
        let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), None);
        assert_eq!(p.arch, PlanArch::DenseKv);
        assert_eq!(p.arch.name(), "Dense-KV");
        assert!(p.rows.iter().all(|r| r.bytes > 0), "zero-byte row: {:?}",
                p.rows.iter().find(|r| r.bytes == 0));
        assert!(p.rows.iter().all(|r| !r.owner.contains("qwen4")), "Qwen4 owner leaked");
        let banned = [
            "gdn_state", "gdn_conv", "ple_conv", "idx_k", "idx_tail", "idx_tail_pos",
            "idx_tail_len", "idx_ngroups", "moe_ws", "gdn_ws", "qsa_ws", "router_logits",
            "route_w", "route_w_bf16", "route_idx", "expert_out", "sh_gate", "sh_up",
            "sh_out", "sh_gate_sig", "hc_inv", "mix_w", "lowrank", "ple_emb", "ple_key",
            "ple_val", "ple_gated", "ple_gated_n", "ple_conv_out", "qkv", "z", "core",
            "gdn_q", "gdn_k", "gdn_v", "idx_qk", "idx_out",
        ];
        for r in &p.rows {
            assert!(!banned.contains(&r.name), "Qwen4-shaped row {}:{}", r.owner, r.name);
        }
        let state = p.rows.iter().filter(|r| r.owner == "dense kv state")
            .map(|r| r.name).collect::<Vec<_>>();
        assert_eq!(state, ["kv_k", "kv_v", "kv_len"]);
        let ws = p.rows.iter().filter(|r| r.owner == "dense kv workspace")
            .map(|r| r.name).collect::<Vec<_>>();
        assert_eq!(ws, [
            "hidden", "normed", "q", "k", "v", "attn", "block_out", "mlp_gate", "mlp_up",
            "token_ids", "positions", "slots", "group_start", "group_slot", "logits",
            "logits_in", "row_idx",
        ]);
        let has_weights = p.rows.iter().any(|r| r.owner == "model weights");
        assert_eq!(has_weights, resident == 0);
        let state_plan = DenseKvStatePlan::with_granularity(
            &cfg, inputs.slots, inputs.max_len, cap.is_some(), inputs.kv_dtype,
            if cap.is_some() { PLAN_VMM_GRANULARITY } else { 1 },
        ).unwrap();
        let reach = inputs.slots as u64 * state_plan.kv_fresh(state_plan.max_len) as u64;
        let want_kv = cap.map_or(0, |c| c.min(reach));
        assert_eq!(p.layout.kv_counted, want_kv);
        assert_eq!(p.rows.iter().any(|r| r.name == "mapped_reachable"), want_kv > 0);
        let ws_device = DenseKvWorkspaceSizes::new(&cfg, inputs.max_tokens, inputs.logits_rows)
            .unwrap().owned_total().unwrap() as u64;
        assert_eq!(
            p.layout.warm_claim_without_slab,
            state_plan.device_bytes() as u64 + want_kv + ws_device + MarginPolicy::DEFAULT.optional_floor
        );
        if cap.is_some() {
            let report = p.kv_floor_report(64).unwrap();
            assert_eq!(report.floor_bytes, state_plan.kv_fresh(64) as u64);
            assert!(report.slot_cap > 0);
        } else {
            assert!(p.kv_floor_report(64).is_err());
        }
        // Tiny vocabulary fits the 4096-byte staging row: no growth row.
        assert!(!p.rows.iter().any(|r| r.name == "logits_stage_grown"));
    }
}

#[test]
fn dense_kv_plan_staging_growth_is_accounted_and_bad_inputs_are_refused() {
    use crate::dense_kv::test_config;
    let mut cfg = test_config();
    cfg.vocab_size = 2048;
    let inputs = dense_inputs(cfg, None, false, 0);
    let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), None);
    let grown = p.rows.iter().find(|r| r.name == "logits_stage_grown").expect("staging growth row");
    assert_eq!(grown.bytes, 4 * 2048 * 2);
    assert_eq!(grown.backing, PlanBacking::Pinned);
    assert_eq!(grown.lifetime, Lifetime::LongPrefill);
    let prior = p.rows.iter().find(|r| r.name == "logits_stage_prior").expect("prior staging row");
    assert_eq!(prior.bytes, 3 * 2048 * 2);
    assert!(prior.transient);
    let long_phase = p.phase(PhaseKind::LongPrefill);
    let growth = long_phase.substeps.iter()
        .find(|s| s.name == "logits stage growth").expect("growth substep");
    let overlap = growth.rows.iter().filter(|&&id| {
        let r = &p.rows[id];
        r.name == "logits_stage_prior" || r.name == "logits_stage_grown"
    }).count();
    assert_eq!(overlap, 2, "prior and new staging overlap during growth");
    assert!(growth.rows.iter().all(|&id| p.rows[id].name != "logits_stage"));
    let long_prefill = long_phase.substeps.iter()
        .find(|s| s.name == "long prefill").expect("long prefill substep");
    assert_eq!(growth.bytes, long_prefill.bytes + 3 * 2048 * 2);
    assert_eq!(growth.bytes, 28672 + long_prefill.bytes - 16384);
    assert_eq!(p.layout.lazy_extra_bytes, 28672 - 4096);

    let bad_cfg = |f: &dyn Fn(&mut crate::dense_kv::DenseKvConfig)| {
        let mut c = test_config();
        f(&mut c);
        c
    };
    for (name, inputs) in [
        ("zero slots", { let mut i = dense_inputs(test_config(), None, false, 0); i.slots = 0; i }),
        ("zero len", { let mut i = dense_inputs(test_config(), None, false, 0); i.max_len = 0; i }),
        ("zero tokens", { let mut i = dense_inputs(test_config(), None, false, 0); i.max_tokens = 0; i }),
        ("zero logits rows", { let mut i = dense_inputs(test_config(), None, false, 0); i.logits_rows = 0; i }),
        ("vision", { let mut i = dense_inputs(test_config(), None, false, 0); i.vision = Some(VisionInfo { max_patches: 16 }); i }),
        ("drafter", { let mut i = dense_inputs(test_config(), None, false, 0); i.drafter = DrafterInfo::CheckpointOwn; i }),
        ("coded", { let mut i = dense_inputs(test_config(), None, false, 0); i.coded = CodedInfo { dense_rows: vec![BufRow::device("slab", 16)], both_rows: vec![], requested: true }; i }),
        ("paged g=0", { let mut i = dense_inputs(test_config(), Some(1 << 20), false, 0); i.granularity = 0; i }),
        ("bad geometry", dense_inputs(bad_cfg(&|c| c.rotary_dim = 64), None, false, 0)),
    ] {
        match MemoryPlan::build(&inputs, &snapshot(Some(TOTAL_DEFAULT), None), &MarginPolicy::DEFAULT) {
            Err(PlanError::Invalid(_)) => {}
            other => panic!("{name}: expected Invalid, got {other:?}"),
        }
    }
}

#[test]
fn dense_kv_plan_prefix_rows_and_constrained_pool_budget() {
    use crate::dense_kv::test_config;
    use crate::state::DenseKvStatePlan;
    let cfg = test_config();
    let cap = 18u64 << 20;
    let mut inputs = dense_inputs(cfg.clone(), Some(cap), true, 0);
    inputs.prefix = Some(PrefixInfo {
        checkpoints: 2,
        store_ram_requested: 2 << 20,
        disk_dir: true,
        disk_budget: 128u64 << 30,
    });
    let p = raw_plan(&inputs, Some(TOTAL_DEFAULT), None);
    assert!(p.rows.iter().all(|r| r.bytes > 0));
    let snap = p.rows.iter().find(|r| r.owner == "prefix cache" && r.name == "snapshot")
        .expect("prefix snapshot row");
    assert_eq!(snap.count, 2 * inputs.slots as u64);
    assert!(p.rows.iter().any(|r| r.owner == "prefix disk ring" && r.name == "staging"));
    let arena = p.rows.iter().find(|r| r.owner == "prefix store arena" && r.name == "arena")
        .expect("prefix RAM arena row");
    assert_eq!(arena.bytes, 2 << 20);

    let state_plan = DenseKvStatePlan::with_granularity(
        &cfg, inputs.slots, inputs.max_len, true, inputs.kv_dtype, PLAN_VMM_GRANULARITY,
    ).unwrap();
    let reach = inputs.slots as u64 * state_plan.kv_fresh(state_plan.max_len) as u64;
    assert_eq!(p.layout.kv_counted, cap.min(reach));
    let report = p.kv_floor_report(64).unwrap();
    let floor = state_plan.kv_fresh(64) as u64;
    assert_eq!(report.budget, cap);
    assert_eq!(report.floor_bytes, floor);
    assert_eq!(report.needed, state_plan.kv_fresh(state_plan.max_len) as u64
        + (inputs.slots as u64 - 1) * floor);
    assert_eq!(report.slot_cap, cap - (inputs.slots as u64 - 1) * floor);
    assert!(report.slot_cap > 0);
}

#[test]
fn dflash2_with_mtp_head_counts_the_mtp_aux_rows_in_the_pooled_reach() {
    // #231: DFlash2 planned with the checkpoint's MTP head (`--mtp-head`) must
    // count the same MTP aux rows in the pooled reach as the runner does.
    let mut b = Builder::qwen("bf16", 256, "dflash2");
    b.slots = 2;
    b.cap = Some(GIB);
    b.prefix = false;
    b.vision = false;
    b.disk = false;
    let mut with_head = b.build();
    let dflash = match &with_head.drafter {
        DrafterInfo::Dflash2(d) => d.clone(),
        other => panic!("expected a DFlash2 drafter, got {other:?}"),
    };
    with_head.drafter = DrafterInfo::Dflash2(DflashInfo { include_mtp: true, ..dflash.clone() });
    assert!(with_head.mtp_built(), "DFlash2 with --mtp-head builds the MTP head");
    let p_head = raw_plan(&with_head, Some(TOTAL_DEFAULT), None);

    let mut without_head = with_head.clone();
    without_head.drafter = DrafterInfo::Dflash2(DflashInfo { include_mtp: false, ..dflash });
    assert!(!without_head.mtp_built());
    let p_no_head = raw_plan(&without_head, Some(TOTAL_DEFAULT), None);
    assert!(
        p_head.layout.kv_counted > p_no_head.layout.kv_counted,
        "the MTP aux rows must count once --mtp-head is planned"
    );

    // The head's pooled reach matches the checkpoint-own MTP plan: same state
    // plan plus the same MTP share.
    let mut own = without_head;
    own.drafter = DrafterInfo::CheckpointOwn;
    assert!(own.mtp_built());
    let p_own = raw_plan(&own, Some(TOTAL_DEFAULT), None);
    assert_eq!(p_head.layout.kv_counted, p_own.layout.kv_counted);
    assert_eq!(p_head.layout.warm_claim_without_slab, p_own.layout.warm_claim_without_slab);
}
