//! Loads a model through the engine's own registry and checks the RoPE table
//! against the oracle's golden `rope.cos` / `rope.sin`.
//!
//! Run with:
//!   ./target/release/enginecheck tools/oracle/tiny-model-stacked tools/oracle/goldens/tiny-bf16

use std::path::Path;
use std::sync::Arc;

use tenyak_cuda::Stream;
use tenyak_engine::{rope, RopeTable, Weights};
use tenyak_model::safetensors::ShardHeader;
use tenyak_model::{Config, ModelStore};

fn read_f32(dump: &Path, name: &str) -> Vec<f32> {
    let bytes = std::fs::read(dump).expect("read dump");
    let h = ShardHeader::parse(&bytes).expect("header");
    let m = h.tensors.get(name).unwrap_or_else(|| panic!("{name} missing"));
    bytes[h.data_start + m.start..h.data_start + m.end]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = Path::new(&args[1]);
    let dump_dir = Path::new(&args[2]);

    let cfg = Config::load(model_dir).expect("config");
    let tc = &cfg.text_config;
    let store = Arc::new(ModelStore::open(model_dir).expect("store"));
    println!(
        "config: {} layers, hidden {}, hc {}x{}, vocab {}, {} experts top-{}",
        tc.num_hidden_layers, tc.hidden_size, tc.hc_count, tc.hc_lowrank, tc.vocab_size, tc.num_experts, tc.num_experts_per_tok
    );

    let t0 = std::time::Instant::now();
    let w = Weights::resolve(store.clone(), tc).expect("resolve weights");
    println!(
        "resolved {} layers in {:?}: embed {}, lm_head {}, final_hc inject {:?}",
        w.layers.len(),
        t0.elapsed(),
        w.embed_tokens,
        w.lm_head,
        w.final_hc.inject
    );
    for (l, lw) in w.layers.iter().enumerate() {
        println!(
            "  layer {l}: {} {}{}",
            if lw.gdn.is_some() { "gdn" } else { "qsa" },
            if lw.ple.is_some() { "+ple " } else { "" },
            if lw.qsa.is_some() { "(indexer)" } else { "" }
        );
    }

    // ---- RoPE vs oracle ------------------------------------------------
    let stream = Stream::new().expect("stream");
    let n = 48usize;
    let table = RopeTable::new(tc, &stream, n).expect("rope table");
    println!(
        "rope table: {} positions x {} dims, {:.1} KiB",
        table.max_pos,
        table.rotary_dim,
        table.bytes() as f64 / 1024.0
    );

    let dump = dump_dir.join("forward_seq48.safetensors");
    let rd = tc.rotary_dim();
    // The RoPE golden only applies to the model it was dumped from.  When the
    // checkpoint under test is a different one (e.g. the real Qwen4-35B-A3B
    // rather than the tiny oracle model), report the table and stop: the weight
    // registry check above is the part that generalises.
    if !dump.exists() {
        println!("\nno oracle dump at {}: skipping the RoPE comparison", dump.display());
        println!("engine checks passed (weights only)");
        return;
    }
    let want_cos = read_f32(&dump, "rope.cos");
    let want_sin = read_f32(&dump, "rope.sin");
    if want_cos.len() != n * rd {
        println!(
            "\noracle dump has {} rope values, this model needs {} ({} positions x {rd} dims): skipping the RoPE comparison",
            want_cos.len(),
            n * rd,
            n
        );
        println!("engine checks passed (weights only)");
        return;
    }

    let mut max_cos = 0f32;
    let mut max_sin = 0f32;
    for p in 0..n {
        let (c, s) = rope::rope_row(tc, p);
        for i in 0..rd {
            max_cos = max_cos.max((c[i] - want_cos[p * rd + i]).abs());
            max_sin = max_sin.max((s[i] - want_sin[p * rd + i]).abs());
        }
    }
    // The oracle stores cos/sin in bf16 (upstream casts to the input dtype), so
    // the residual is one bf16 rounding of a value in [-1, 1].
    println!("rope vs oracle: max|dcos| {max_cos:.3e}  max|dsin| {max_sin:.3e}");
    let ok = max_cos < 0.01 && max_sin < 0.01;
    println!("\n{}", if ok { "engine checks passed" } else { "ENGINE CHECKS FAILED" });
    if !ok {
        std::process::exit(1);
    }
}
