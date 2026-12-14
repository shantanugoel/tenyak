//! Inspect a Qwen4 checkpoint: what is in it, how big each part is, how long
//! it takes to open, whether the n-gram constants in the checkpoint match the
//! reference construction, and (optionally) how long a full warm takes.

use std::sync::Arc;
use std::time::Instant;

use tenyak_model::ngram;
use tenyak_model::{ArchConfig, Dtype, ModelConfig, ModelStore, VisionArchConfig};

fn read_i64(store: &ModelStore, name: &str) -> Option<Vec<i64>> {
    let info = store.tensor(name)?;
    if info.dtype != Dtype::I64 {
        return None;
    }
    let b = store.host_bytes(info.id);
    Some(
        b.as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect(),
    )
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    let dir = args
        .get(1)
        .cloned()
        .unwrap_or_else(|| "models/qwen4-35b-a3b".to_string());
    let do_warm = args.iter().any(|a| a == "--warm");

    let t0 = Instant::now();
    let model_cfg = match ModelConfig::from_dir(std::path::Path::new(&dir)) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("config: {e}");
            std::process::exit(1);
        }
    };
    let t_cfg = t0.elapsed();

    let t1 = Instant::now();
    let store = match ModelStore::open(std::path::Path::new(&dir)) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("store: {e}");
            std::process::exit(1);
        }
    };
    let t_open = t1.elapsed();

    println!("== {} ==", dir);
    println!(
        "config parsed in {:?}, store opened in {:?} ({} shards, {} tensors)",
        t_cfg,
        t_open,
        store.shards.len(),
        store.infos.len()
    );
    println!(
        "total {:.2} GB / {:.3}B params",
        store.total_bytes() as f64 / 1e9,
        store.total_params() as f64 / 1e9
    );
    println!(
        "  warmable (device) {:.2} GB   n-gram (page cache) {:.2} GB",
        store.warmable_bytes() as f64 / 1e9,
        store.ngram_bytes() as f64 / 1e9
    );

    if let ArchConfig::Inkling2Loop(tc) = &model_cfg.arch {
        let visits = tc.effective_visits();
        let glob_visits = visits.iter().filter(|&&(_, p, _)| tc.is_global_layer(p)).count();
        let swa_visits = visits.len() - glob_visits;
        println!("\n== architecture (Inkling2Loop, {}) ==", model_cfg.weight_format());
        println!(
            "layers {} ({} visits: {} SWA, {} global)  loop [{}..{}) x{} (gate_rank {})  hidden {}",
            tc.num_hidden_layers,
            visits.len(),
            swa_visits,
            glob_visits,
            tc.loop_config.core_start,
            tc.loop_config.core_end,
            tc.loop_config.num_passes,
            tc.loop_config.gate_rank,
            tc.hidden_size
        );
        println!(
            "Global attn: {} q / {} kv heads, head_dim {}, rel_extent {}, d_rel {}",
            tc.num_attention_heads, tc.num_key_value_heads, tc.head_dim, tc.rel_extent, tc.d_rel
        );
        println!(
            "SWA attn: {} q / {} kv heads, head_dim {}, window {}",
            tc.swa_num_attention_heads, tc.swa_num_key_value_heads, tc.swa_head_dim, tc.sliding_window_size
        );
        println!(
            "MoE: {} experts, top-{}, intermediate {}, route_scale {}, vocab {} (unpadded {})",
            tc.n_routed_experts,
            tc.num_experts_per_tok,
            tc.intermediate_size,
            tc.route_scale,
            tc.vocab_size,
            tc.unpadded_vocab_size()
        );
        if let Some(VisionArchConfig::Inkling2(v)) = &model_cfg.vision {
            println!(
                "vision: depth {} hidden {} patch {} merge {}",
                v.num_hidden_layers, v.hidden_size, v.native_patch_size, v.adapter_merge_size
            );
        }
        let kv = tc.kv_bytes_per_token();
        let st = tc.state_bytes_per_seq();
        println!("\n== cache cost ==");
        println!(
            "KV {:.2} KiB/token   fixed state {:.1} MiB/sequence",
            kv as f64 / 1024.0,
            st as f64 / (1024.0 * 1024.0)
        );
        for ctx in [32_768usize, 262_144, 1_048_576] {
            println!(
                "  ctx {:>9}: {:6.2} GB per sequence",
                ctx,
                (kv * ctx + st) as f64 / 1e9
            );
        }
        if do_warm {
            let store = Arc::new(store);
            let total = store.warmable_bytes();
            println!("\n== warming {:.2} GB into device memory ==", total as f64 / 1e9);
            let t = Instant::now();
            let h = store.spawn_warmer();
            h.join().unwrap();
            let dt = t.elapsed();
            println!(
                "warmed {} tensors, {:.2} GB in {:?} ({:.2} GB/s)",
                store.warmed_tensors.load(std::sync::atomic::Ordering::Relaxed),
                store.resident_bytes() as f64 / 1e9,
                dt,
                (total as f64 / 1e9) / dt.as_secs_f64()
            );
        }
        println!("\nOK");
        return;
    }

    let tc = model_cfg.as_qwen4().expect("qwen4 text config");

    // ---- architecture summary ------------------------------------------
    let full = (0..tc.num_hidden_layers)
        .filter(|&l| tc.is_full_attention(l))
        .count();
    println!("\n== architecture ==");
    println!(
        "layers {} ({} full/QSA, {} linear/GDN)  hidden {}  hc_count {}  hc_lowrank {}",
        tc.num_hidden_layers,
        full,
        tc.num_hidden_layers - full,
        tc.hidden_size,
        tc.hc_count,
        tc.hc_lowrank
    );
    println!(
        "QSA: {} q heads / {} kv heads, head_dim {}, rotary_dim {}, theta {:.0}",
        tc.num_attention_heads,
        tc.num_key_value_heads,
        tc.head_dim(),
        tc.rotary_dim(),
        tc.rope_parameters.rope_theta
    );
    println!(
        "GDN: {} v heads / {} k heads, head_dim {}/{}, conv k {}",
        tc.linear_num_value_heads,
        tc.linear_num_key_heads,
        tc.linear_key_head_dim,
        tc.linear_value_head_dim,
        tc.linear_conv_kernel_dim
    );
    println!(
        "MoE: {} experts, top-{}, intermediate {}, shared {}  norm_topk_prob {}",
        tc.num_experts,
        tc.num_experts_per_tok,
        tc.moe_intermediate_size,
        tc.shared_expert_intermediate_size,
        tc.norm_topk_prob
    );
    if let Some(n) = tc.indexer_n_heads {
        println!(
            "indexer: {} q heads / {} kv head, dim {}, budget {}, compress {}",
            n, tc.indexer_kv_heads, tc.indexer_head_dim, tc.indexer_budget, tc.indexer_compress_ratio
        );
    }
    println!(
        "PLE layers {:?} (1-based)  ngram_size {}  heads {}  head_dim {}  seed {}  split {}",
        tc.ple_layer_ids,
        tc.ngram_size,
        tc.ngram_heads(),
        tc.ngram_head_dim(),
        tc.seed,
        tc.split_ngram_parts
    );
    println!(
        "output gate {}  hidden_act {}  rms_eps {:e}  vocab {}",
        tc.output_gate(),
        tc.hidden_act,
        tc.rms_norm_eps,
        tc.vocab_size
    );
    if let Some(VisionArchConfig::Qwen4(v)) = &model_cfg.vision {
        println!(
            "vision: depth {} hidden {} patch {} merge {}",
            v.depth, v.hidden_size, v.patch_size, v.spatial_merge_size
        );
    }

    // ---- cache cost -----------------------------------------------------
    let kv = tc.kv_bytes_per_token();
    let st = tc.state_bytes_per_seq();
    println!("\n== cache cost ==");
    println!(
        "KV {:.2} KiB/token   fixed state {:.1} MiB/sequence",
        kv as f64 / 1024.0,
        st as f64 / (1024.0 * 1024.0)
    );
    for ctx in [32_768usize, 262_144, 1_048_576] {
        println!(
            "  ctx {:>9}: {:6.2} GB per sequence",
            ctx,
            (kv * ctx + st) as f64 / 1e9
        );
    }

    // ---- n-gram table ---------------------------------------------------
    if let Some(t) = &store.ngram {
        println!("\n== n-gram table ==");
        println!(
            "{} shards x {} rows x {} dims = {} rows ({:.2} GB, {:?}), row = {} B stored, {} B gathered",
            t.tensor_ids.len(),
            t.rows_per_shard,
            t.dim,
            t.total_rows,
            (t.total_rows * t.src_row_bytes) as f64 / 1e9,
            store.infos[t.tensor_ids[0]].dtype,
            t.src_row_bytes,
            t.row_bytes
        );
        // Verify the constants against the reference construction.
        let ple_layer = tc.ple_layer_ids.first().map(|&id| id - 1).unwrap_or(0);
        let mult_name = format!(
            "model.language_model.layers.{}.ple.ple_embedding.layer_multipliers",
            ple_layer
        );
        let sz_name = format!(
            "model.language_model.layers.{}.ple.ple_embedding.ngram_heads_vocab_sizes",
            ple_layer
        );
        let of_name = format!(
            "model.language_model.layers.{}.ple.ple_embedding.ngram_heads_offsets",
            ple_layer
        );
        let want_mult = ngram::layer_multipliers(
            tc.vocab_size as u64,
            tc.ngram_size,
            0,
            tc.seed,
        );
        let (want_sizes, want_offsets) = ngram::head_vocab_sizes_and_offsets(
            tc.ngram_vocab_size_base as u64,
            tc.ngram_heads(),
            0,
        );
        let mut ok = true;
        if let Some(got) = read_i64(&store, &mult_name) {
            let same = got.len() == want_mult.len()
                && got
                    .iter()
                    .zip(&want_mult)
                    .all(|(g, w)| *g as u64 == *w);
            println!("layer_multipliers match reference: {same}");
            ok &= same;
        } else {
            println!("layer_multipliers: not present in checkpoint");
        }
        if let Some(got) = read_i64(&store, &sz_name) {
            let same = got.len() == want_sizes.len()
                && got.iter().zip(&want_sizes).all(|(g, w)| *g as u64 == *w);
            println!("ngram_heads_vocab_sizes match reference: {same}");
            ok &= same;
            if !same {
                println!("  got  {:?}", &got[..got.len().min(4)]);
                println!("  want {:?}", &want_sizes[..want_sizes.len().min(4)]);
            }
        }
        if let Some(got) = read_i64(&store, &of_name) {
            let same = got.len() == want_offsets.len()
                && got
                    .iter()
                    .zip(&want_offsets)
                    .all(|(g, w)| *g as u64 == *w);
            println!("ngram_heads_offsets match reference: {same}");
            ok &= same;
        }
        let padded = (want_sizes.iter().sum::<u64>() as usize).div_ceil(
            tc.make_ngram_vocab_size_divisible_by,
        ) * tc.make_ngram_vocab_size_divisible_by;
        println!(
            "computed padded vocab {} vs checkpoint rows {} -> {}",
            padded,
            t.total_rows,
            if padded == t.total_rows { "match" } else { "MISMATCH" }
        );
        ok &= padded == t.total_rows;
        println!("n-gram constants verified: {ok}");
    }

    // ---- optional warm --------------------------------------------------
    if do_warm {
        let store = Arc::new(store);
        let total = store.warmable_bytes();
        println!(
            "\n== warming {:.2} GB into device memory ==",
            total as f64 / 1e9
        );
        let t = Instant::now();
        let h = store.spawn_warmer();
        h.join().unwrap();
        let dt = t.elapsed();
        println!(
            "warmed {} tensors, {:.2} GB in {:?} ({:.2} GB/s)",
            store.warmed_tensors.load(std::sync::atomic::Ordering::Relaxed),
            store.resident_bytes() as f64 / 1e9,
            dt,
            (total as f64 / 1e9) / dt.as_secs_f64()
        );
    }

    println!("\nOK");
}
