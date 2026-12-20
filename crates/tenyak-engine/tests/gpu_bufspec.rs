//! Live checks for the buffer layout tables (`tenyak_cuda::bufspec`): what an
//! owner allocated must be exactly what its table asked for, in the order it
//! asked.  Tiny or synthetic inputs only; real weights belong in the real
//! stages.
//!
//! Needs the GPU: run through `tools/gpu` with `--test-threads=1`
//! (`tools/gate fast` does).

use std::path::Path;
use std::sync::Mutex;

use tenyak_cuda::bufspec::{BufBacking, BufTable};
use tenyak_engine::state::{Qwen4StatePlan, Qwen4StatePool};
use tenyak_engine::workspace::{Qwen4Workspace, Qwen4WorkspaceSizes};
use tenyak_engine::{KvDtype, RopeTable};

/// The tests share one GPU.
static GPU: Mutex<()> = Mutex::new(());

fn qwen_cfg() -> tenyak_model::TextConfig {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("testdata/qwen4-35b-a3b");
    match tenyak_model::ModelConfig::from_dir(&dir).expect("testdata/qwen4-35b-a3b").arch {
        tenyak_model::ArchConfig::Qwen4Moe(tc) => *tc,
        _ => panic!("not a Qwen4 config"),
    }
}

#[test]
fn workspace_allocates_its_table() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = qwen_cfg();
    // equal and unequal token / logits rows
    for (t, rows) in [(1usize, 1usize), (17, 5), (64, 1), (256, 16)] {
        let ws = Qwen4Workspace::new(&cfg, t, rows).expect("workspace");
        let table = BufTable::from_array("qwen4 workspace", Qwen4WorkspaceSizes::new(&cfg, t, rows).specs());
        table.validate().expect("table");
        let live = ws.buffers();
        assert_eq!(live.len(), table.rows().len(), "t={t} rows={rows}");
        for (row, (name, buf)) in table.rows().iter().zip(&live) {
            assert_eq!(row.spec.name, *name, "t={t} rows={rows}");
            assert_eq!(row.spec.bytes, buf.bytes(), "{name} at t={t} rows={rows}");
            // a view owns nothing; every root does
            assert_eq!(buf.is_owned(), row.spec.alias_of.is_none(), "{name}");
            assert!(buf.bytes() == 0 || !buf.as_ptr().is_null(), "{name}");
        }
        // the view really is a view of `ple_key`
        assert_eq!(ws.ple_conv_out.as_ptr(), ws.ple_key.as_ptr());
        assert_eq!(ws.ple_conv_out.bytes(), ws.ple_key.bytes());
        // the device bytes are the table's roots, and what `memplan` plans
        assert_eq!(ws.device_bytes(), table.total(BufBacking::Device).unwrap());
        assert_eq!(ws.device_bytes(), Qwen4Workspace::plan_bytes(&cfg, t, rows).unwrap());
        // nothing else is allocated here
        assert_eq!(table.total(BufBacking::Pinned).unwrap(), 0);
        assert_eq!(table.total(BufBacking::Reserve).unwrap(), 0);
    }
}

#[test]
fn state_pool_allocates_its_table() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = qwen_cfg();
    for (slots, len, dt, paged) in [
        (2usize, 64usize, KvDtype::Bf16, false),
        (1, 300, KvDtype::Fp8, false),
        (0, 64, KvDtype::Bf16, false),
        (2, 8192, KvDtype::Bf16, true),
        (1, 4096, KvDtype::Fp8, true),
    ] {
        let ctx = format!("{slots}x{len} {} paged={paged}", dt.name());
        let g = if paged { tenyak_cuda::VmmRange::granularity() } else { 1 };
        let plan = Qwen4StatePlan::with_granularity(&cfg, slots, len, paged, dt, g).expect("plan");
        let pool = if paged {
            Qwen4StatePool::new_paged(&cfg, slots, len, dt)
        } else {
            Qwen4StatePool::new(&cfg, slots, len, dt)
        }
        .unwrap_or_else(|e| panic!("{ctx}: {e}"));
        let table = BufTable::from_array("qwen4 state", plan.specs());
        table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
        let live = pool.buffers();
        assert_eq!(live.len(), table.rows().len(), "{ctx}");
        for (row, (name, backing, bytes, base)) in table.rows().iter().zip(&live) {
            assert_eq!(row.spec.name, *name, "{ctx}");
            assert_eq!(row.backing, *backing, "{ctx}: {name}");
            assert_eq!(row.spec.bytes, *bytes, "{ctx}: {name}");
            // a zero-byte request (a pool of no slots) is a null allocation
            assert!(*bytes == 0 || !base.is_null(), "{ctx}: {name}");
        }
        // geometry, read back from the allocation
        assert_eq!(pool.device_bytes(), plan.device_bytes(), "{ctx}");
        assert_eq!(pool.per_slot_bytes(), plan.per_slot_bytes(), "{ctx}");
        assert_eq!((pool.max_len, pool.max_groups), (plan.max_len, plan.max_groups), "{ctx}");
        if slots > 0 {
            assert_eq!(pool.snapshot_bytes(0), plan.snapshot_bytes(), "{ctx}");
        }
        // a paged pool holds only its fixed buffers until a slot commits
        assert_eq!(pool.device_bytes(), table.total(BufBacking::Device).unwrap(), "{ctx}");
        if paged {
            assert_eq!(pool.kv_committed(0), 0, "{ctx}");
        }
    }
}

#[test]
fn paged_commit_and_trim_follow_the_rows() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = qwen_cfg();
    let pool = Qwen4StatePool::new_paged(&cfg, 2, 8192, KvDtype::Bf16).expect("paged pool");
    let base = pool.device_bytes();
    let mut committed = 0usize;
    // the ends cross page boundaries (2048 bf16 rows to a 2 MiB page)
    for end in [1usize, 100, 3000, 8000] {
        let need = pool.kv_need(0, end);
        let added = pool.kv_commit(0, end).expect("kv commit");
        assert_eq!(added, need, "end {end}");
        committed += added;
        assert_eq!(pool.kv_committed(0), committed, "end {end}");
        assert_eq!(pool.device_bytes(), base + committed, "end {end}");
    }
    // the other slot is untouched
    assert_eq!(pool.kv_committed(1), 0);
    // trimming back to 100 rows keeps the first page; trimming all releases everything
    let at_100 = pool.kv_fresh(100);
    let freed = pool.kv_trim(0, Some(100)).expect("kv trim");
    assert!(freed > 0);
    assert_eq!(pool.kv_committed(0), at_100);
    assert_eq!(pool.device_bytes(), base + at_100);
    let freed = pool.kv_trim(0, None).expect("kv trim all");
    assert!(freed > 0);
    assert_eq!(pool.kv_committed(0), 0);
    assert_eq!(pool.device_bytes(), base);
    // and it grows again from nothing
    let added = pool.kv_commit(0, 8000).expect("kv commit again");
    assert_eq!(added, pool.kv_fresh(8000));
    assert_eq!(pool.kv_committed(0), added);
    // a remapped page is still a mapping of the same length
    pool.kv_remap_for_test(0, 0, 0).expect("remap");
    assert_eq!(pool.kv_committed(0), added);
}

#[test]
fn rope_table_allocates_its_rows() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = qwen_cfg();
    let stream = tenyak_cuda::Stream::new().expect("stream");
    let rotary = cfg.rotary_dim();
    let rope = RopeTable::new(&cfg, &stream, 128).expect("rope");
    let rows = RopeTable::specs(&cfg, 128, 0).expect("specs");
    assert_eq!(rope.cos.bytes(), rows[0].spec.bytes);
    assert_eq!(rope.sin.bytes(), rows[1].spec.bytes);
    assert_eq!(rope.bytes(), 2 * 128 * rotary * 4);
    assert_eq!(rope.rows(), 128);
    // the extra region, then a grown table: both allocate `cos` then `sin`.
    // `grown` sizes the extra region, so it holds `max_pos + extra` rows.
    let extra = RopeTable::with_extra(&cfg, &stream, 128, 16).expect("rope extra");
    assert_eq!(extra.rows(), 144);
    assert_eq!(extra.bytes(), 2 * 144 * rotary * 4);
    let grown = extra.grown(&stream, 64).expect("rope grown");
    assert_eq!(grown.rows(), 192);
    assert_eq!(grown.bytes(), 2 * 192 * rotary * 4);
    // the old rows survived the growth
    let mut cos = vec![0f32; 128 * rotary];
    grown.cos.copy_to_host(&mut cos).expect("rope d2h");
    let mut want = vec![0f32; 128 * rotary];
    rope.cos.copy_to_host(&mut want).expect("rope d2h");
    assert_eq!(cos, want);
}

fn inkling_cfg() -> tenyak_model::Inkling2TextConfig {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/oracle/tiny-inkling2");
    match tenyak_model::ModelConfig::from_dir(&dir).expect("tiny inkling config").arch {
        tenyak_model::ArchConfig::Inkling2Loop(tc) => *tc,
        _ => panic!("not an Inkling config"),
    }
}

#[test]
fn inkling_state_pool_allocates_its_table() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = inkling_cfg();
    for (slots, len, dt, paged) in [
        (2usize, 64usize, KvDtype::Bf16, false),
        (1, 256, KvDtype::Fp8, false),
        (2, 4096, KvDtype::Bf16, true),
    ] {
        let ctx = format!("{slots}x{len} {} paged={paged}", dt.name());
        let g = if paged { tenyak_cuda::VmmRange::granularity() } else { 1 };
        let plan = tenyak_engine::arch::inkling2::runner::Inkling2StatePool::plan(&cfg, slots, len, paged, dt)
            .unwrap_or_else(|e| panic!("{ctx}: {e}"));
        // the driver-granularity plan matches the pool and its table
        let gplan = tenyak_engine::arch::inkling2::runner::Inkling2StatePlan::with_granularity(&cfg, slots, len, paged, dt, g).unwrap();
        assert_eq!(plan.max_len, gplan.max_len, "{ctx}");
        let pool = tenyak_engine::arch::inkling2::runner::Inkling2StatePool::build(&cfg, slots, len, paged, dt)
            .unwrap_or_else(|e| panic!("{ctx}: {e}"));
        let table = BufTable::from_rows("inkling2 state", gplan.specs());
        table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
        let live = pool.buffers();
        assert_eq!(live.len(), table.rows().len(), "{ctx}");
        for (row, (name, backing, bytes, base)) in table.rows().iter().zip(&live) {
            assert_eq!(row.spec.name, *name, "{ctx}");
            assert_eq!(row.backing, *backing, "{ctx}: {name}");
            assert_eq!(row.spec.bytes, *bytes, "{ctx}: {name}");
            assert!(*bytes == 0 || !base.is_null(), "{ctx}: {name}");
        }
        assert_eq!(pool.device_bytes(), gplan.device_bytes(), "{ctx}");
        assert_eq!(pool.per_slot_bytes(), (gplan.fixed_per_slot(), gplan.per_token()), "{ctx}");
    }
}

#[test]
fn inkling_workspace_allocates_its_table() {
    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let cfg = inkling_cfg();
    let n_block = cfg.n_layers_per_attn_res_block.max(1);
    let pre = (0..cfg.loop_config.core_start).filter(|l| l.is_multiple_of(n_block)).count();
    for (t, rows) in [(1usize, 1usize), (17, 5), (256, 16)] {
        let ctx = format!("t={t} rows={rows}");
        let ws = tenyak_engine::arch::inkling2::runner::Inkling2Workspace::new(&cfg, t, rows, pre)
            .unwrap_or_else(|e| panic!("{ctx}: {e}"));
        let table = tenyak_engine::arch::inkling2::runner::workspace_rows(&cfg, t, rows, pre, 16);
        table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
        let live = ws.buffers();
        assert_eq!(live.len(), table.rows().len(), "{ctx}");
        for (row, (name, index, buf)) in table.rows().iter().zip(&live) {
            assert_eq!((row.spec.name, row.index), (*name, *index), "{ctx}");
            assert_eq!(row.spec.bytes, buf.bytes(), "{ctx}: {name}");
            assert_eq!(row.backing, BufBacking::Device, "{ctx}: {name}");
            assert!(buf.bytes() == 0 || !buf.as_ptr().is_null(), "{ctx}: {name}");
        }
        assert_eq!(ws.device_bytes(), table.total(BufBacking::Device).unwrap(), "{ctx}");
        assert_eq!(ws.device_bytes(), tenyak_engine::arch::inkling2::runner::Inkling2Workspace::plan_bytes(&cfg, t, rows, pre), "{ctx}");
    }
}

#[test]
fn nemo_state_pool_allocates_its_table() {
    use tenyak_engine::arch::nemochonk::{StatePlan, StatePool};

    let _gpu = GPU.lock().unwrap_or_else(|e| e.into_inner());
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../refdata/nemochonk/tiny-mtp");
    let tenyak_model::ArchConfig::NemoChonk(cfg) =
        tenyak_model::ModelConfig::from_dir(&dir).expect("tiny NemoChonk config").arch
    else {
        panic!("expected a NemoChonk config");
    };
    for dtype in [KvDtype::Bf16, KvDtype::Fp8] {
        for paged in [false, true] {
            let plan = StatePlan::new(&cfg, 2, 4096, paged, dtype).expect("NemoChonk plan");
            let pool = StatePool::build(&cfg, &plan).expect("NemoChonk pool");
            let table = plan.specs(&cfg, plan.slots, paged);
            table.validate().expect("NemoChonk table");
            let live = pool.buffers();
            assert_eq!(live.len(), table.rows().len());
            for (row, (name, index, backing, bytes, base)) in table.rows().iter().zip(&live) {
                assert_eq!((row.spec.name, row.index), (*name, *index));
                assert_eq!(row.backing, *backing, "{name}");
                assert_eq!(row.spec.bytes, *bytes, "{name}");
                assert!(*bytes == 0 || !base.is_null(), "{name}");
            }
            assert_eq!(pool.device_bytes(), table.total(BufBacking::Device).unwrap());
        }
    }
}
