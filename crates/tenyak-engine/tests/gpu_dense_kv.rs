//! GPU allocation smoke test for the native dense-KV state/workspace/RoPE
//! layout (issue #237).  Run under `tools/gpu`:
//!
//!   tools/quiet cargo test --release -p tenyak-engine --test gpu_dense_kv --no-run
//!   tools/gpu --exclusive $(cargo test --release -p tenyak-engine --test gpu_dense_kv --no-run --message-format=json | ...)

use tenyak_cuda::kernels::KvDtype;
use tenyak_engine::dense_kv::DenseKvConfig;
use tenyak_engine::rope::RopeTable;
use tenyak_engine::state::{DenseKvStatePlan, DenseKvStatePool};
use tenyak_engine::workspace::{DenseKvWorkspace, DenseKvWorkspaceSizes};
use tenyak_cuda::Stream;

fn cfg() -> DenseKvConfig {
    DenseKvConfig {
        hidden_size: 96,
        num_hidden_layers: 3,
        num_attention_heads: 4,
        num_key_value_heads: 2,
        head_dim: 32,
        intermediate_size: 128,
        vocab_size: 256,
        rotary_dim: 16,
        rope_theta: 10_000.0,
    }
}

#[test]
fn dense_kv_state_workspace_and_rope_allocate_and_check_drift() {
    let cfg = cfg();
    let slots = 2;
    let max_len = 64;

    // Dense (unpaged) pool and its plan.
    for dtype in [KvDtype::Bf16, KvDtype::Fp8] {
        let plan = DenseKvStatePlan::new(&cfg, slots, max_len, false, dtype).expect("dense state plan");
        let pool = DenseKvStatePool::build_from(&plan).expect("allocate dense state");
        assert_eq!(pool.device_bytes(), plan.device_bytes());
        assert_eq!(pool.per_slot_bytes(), plan.per_slot_bytes());
        assert_eq!(pool.max_len, plan.max_len);
        assert_eq!(pool.kv_row, plan.kv_row);
        assert_eq!(pool.kv_slot_bytes(), plan.kv_per);
        assert_eq!(pool.snapshot_bytes(0), plan.snapshot_bytes());
        assert_eq!(pool.kv_fresh(0), 0);
        pool.reset_slot(0).expect("reset dense slot");
        pool.reset_slot_state(1).expect("reset dense slot state");
    }

    // Paged pool: K/V reservations start with zero backed bytes, commit maps
    // pages for one slot, trim releases them.
    let paged_plan = DenseKvStatePlan::new(&cfg, slots, max_len, true, KvDtype::Bf16).expect("paged plan");
    let paged = DenseKvStatePool::build_from(&paged_plan).expect("allocate paged state");
    assert_eq!(paged.device_bytes(), paged_plan.device_bytes());
    assert_eq!(paged.kv_fresh(0), paged_plan.kv_fresh(0));
    assert_eq!(paged.kv_fresh(paged.max_len), paged_plan.kv_fresh(paged.max_len));
    let committed = paged.kv_commit(0, 17).expect("commit pages");
    assert!(committed > 0);
    assert!(paged.kv_committed(0) > 0);
    assert!(paged.kv_rows(0) >= 17);
    let freed = paged.kv_trim(0, None).expect("trim pages");
    assert!(freed > 0);
    assert_eq!(paged.kv_committed(0), 0);
    paged.reset_slot(0).expect("reset paged slot");

    // Workspace allocation matches its pure size table.
    let ws = DenseKvWorkspace::new(&cfg, 8, 4).expect("allocate dense workspace");
    let want = DenseKvWorkspaceSizes::new(&cfg, 8, 4).expect("sizes").owned_total().expect("total");
    assert_eq!(ws.device_bytes(), want);
    assert_eq!(DenseKvWorkspace::plan_bytes(&cfg, 8, 4).expect("plan bytes"), want);
    assert!(!ws.q.as_ptr().is_null());

    // RoPE allocation from explicit geometry (no synthetic TextConfig).
    let stream = Stream::new().expect("CUDA stream");
    let rope = RopeTable::new_for(cfg.rotary_dim, cfg.rope_theta, &stream, max_len).expect("rope");
    assert_eq!(rope.rows(), max_len);
    assert_eq!(rope.rotary_dim, cfg.rotary_dim);
    assert_eq!(rope.bytes(), 2 * max_len * cfg.rotary_dim * 4);
}
