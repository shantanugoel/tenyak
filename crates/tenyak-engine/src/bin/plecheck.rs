//! Verifies the PLE n-gram embedding gather: the row ids (already checked by
//! `ngramcheck`) are gathered out of the sharded table across shard boundaries
//! and must reproduce the oracle's `ple.ngram_embeddings`.
//!
//! Run with:
//!   ./target/release/plecheck tools/oracle/tiny-model-stacked tools/oracle/goldens/tiny-bf16

use std::path::Path;
use std::sync::Arc;

use tenyak_cuda::{bf16_to_f32, f32_to_bf16, DeviceBuf, Stream};
use tenyak_engine::golden::{compare, Golden};
use tenyak_model::{Config, ModelStore, NgramHasher};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: plecheck <model-dir> <oracle-dump-dir>");
        std::process::exit(2);
    }
    let model_dir = Path::new(&args[1]);
    let dump_dir = Path::new(&args[2]);

    let cfg = Config::load(model_dir).expect("config");
    let tc = &cfg.text_config;
    let store = Arc::new(ModelStore::open(model_dir).expect("store"));
    let table = store.ngram.as_ref().expect("n-gram table");
    println!(
        "n-gram table: {} shards x {} rows x {} dims ({} bytes/row), {} total rows",
        table.tensor_ids.len(),
        table.rows_per_shard,
        table.dim,
        table.row_bytes,
        table.total_rows
    );

    let ple_layer = tc.ple_layer_ids[0] - 1;
    let ple_index = tc.ple_index_for_layer(ple_layer).unwrap();
    let hasher = NgramHasher::from_store(&store, tc, ple_layer, ple_index).expect("hasher");
    let heads = hasher.ngram_heads;
    let dim = table.dim;
    let embed_dim = heads * dim;
    assert_eq!(embed_dim, tc.ple_embed_dim(), "ple_embed_dim mismatch");

    let mut ok = true;
    for seq in [48usize, 300, 301] {
        let path = dump_dir.join(format!("forward_seq{seq}.safetensors"));
        if !path.exists() {
            println!("skip seq{seq}");
            continue;
        }
        let g = Golden::open(&path).expect("golden");
        let ids: Vec<u64> = g.i64s("input_ids").unwrap().into_iter().map(|v| v as u64).collect();
        let t = ids.len();

        // row ids, then gather across shards on the host
        let ctx = vec![hasher.eos; hasher.context_len];
        let mut rows = Vec::with_capacity(t * heads);
        hasher.rows(&ctx, &ids, &mut rows);

        let want_ids = g.i64s(&format!("ple.ngram_ids.layer{ple_layer}")).unwrap();
        let ids_match = want_ids.iter().map(|v| *v as u32).collect::<Vec<_>>() == rows;
        println!("seq{seq}: row ids {}", if ids_match { "ok" } else { "FAIL" });
        ok &= ids_match;

        let mut host = vec![0u8; t * heads * table.row_bytes];
        let mut max_row = 0usize;
        for (i, row) in rows.iter().enumerate() {
            let r = *row as usize;
            max_row = max_row.max(r);
            store
                .gather_ngram_row(r, &mut host[i * table.row_bytes..(i + 1) * table.row_bytes])
                .expect("gather row");
        }

        // round-trip through a device buffer, like the engine will
        let bits: Vec<u16> = host
            .as_chunks::<2>().0.iter()
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let s = Stream::new().unwrap();
        let buf = DeviceBuf::new(bits.len() * 2).unwrap();
        buf.copy_from_host(&bits).unwrap();
        s.sync().unwrap();
        let mut back = vec![0u16; bits.len()];
        buf.copy_to_host(&mut back).unwrap();
        let got: Vec<f32> = back.into_iter().map(bf16_to_f32).collect();
        let _ = f32_to_bf16(0.0);

        let want = g
            .f32s(&format!("ple.ngram_embeddings.layer{ple_layer}"))
            .unwrap();
        println!("  max row id used: {max_row} (table has {})", table.total_rows);
        ok &= compare(&format!("ple.ngram_embeddings seq{seq}"), &got, &want);
    }

    println!("\n{}", if ok { "PLE gather checks passed" } else { "PLE GATHER CHECKS FAILED" });
    if !ok {
        std::process::exit(1);
    }
}
