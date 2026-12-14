//! Verifies the host-side n-gram row hashing against the oracle's golden
//! `ple.ngram_ids` dumps, both for a single-shot forward and for the
//! incremental prefill + decode path (which exercises the context carry and
//! the EOS window reset).  A missing golden file or tensor is a failure, never
//! a skip.
//!
//! Run with:
//!   ./target/release/ngramcheck tools/oracle/tiny-model-stacked tools/oracle/goldens/tiny-bf16

use std::path::Path;

use tenyak_model::safetensors::{Dtype, ShardHeader};
use tenyak_model::{Config, ModelStore, NgramHasher};

struct Dump {
    bytes: Vec<u8>,
    header: ShardHeader,
}

impl Dump {
    fn open(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let header = ShardHeader::parse(&bytes)?;
        Ok(Self { bytes, header })
    }

    fn raw(&self, name: &str) -> Result<&[u8], String> {
        let m = self
            .header
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found: {name}"))?;
        Ok(&self.bytes[self.header.data_start + m.start..self.header.data_start + m.end])
    }

    fn i64s(&self, name: &str) -> Result<Vec<i64>, String> {
        let m = self
            .header
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found: {name}"))?;
        if m.dtype != Dtype::I64 {
            return Err(format!("{name}: expected I64, got {:?}", m.dtype));
        }
        Ok(self
            .raw(name)?
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| i64::from_le_bytes(*c))
            .collect())
    }
}

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: ngramcheck <model-dir> <oracle-dump-dir>");
        std::process::exit(2);
    }
    let model_dir = Path::new(&args[1]);
    let dump_dir = Path::new(&args[2]);

    let cfg = Config::load(model_dir).expect("config");
    let store = ModelStore::open(model_dir).expect("store");
    let ple_layer = cfg
        .text_config
        .ple_layer_ids
        .first()
        .expect("no ple_layer_ids")
        - 1;
    let ple_index = cfg
        .text_config
        .ple_index_for_layer(ple_layer)
        .expect("ple index");
    let hasher = NgramHasher::from_store(&store, &cfg.text_config, ple_layer, ple_index)
        .expect("hasher");
    println!(
        "ple layer {} (0-based), index {}, ngram_size {}, heads {}, eos {}",
        ple_layer, ple_index, hasher.ngram_size, hasher.ngram_heads, hasher.eos
    );

    let mut failures = 0usize;
    let mut checks = 0usize;

    // ---- single-shot forwards -----------------------------------------
    for seq in [48usize, 300, 301] {
        let path = dump_dir.join(format!("forward_seq{seq}.safetensors"));
        if !path.exists() {
            checks += 1;
            failures += 1;
            println!("forward_seq{seq}: MISSING {} (a required golden)", path.display());
            continue;
        }
        let d = Dump::open(&path).expect("dump");
        let ids: Vec<u64> = d.i64s("input_ids").unwrap().into_iter().map(|v| v as u64).collect();
        let want = d
            .i64s(&format!("ple.ngram_ids.layer{ple_layer}"))
            .unwrap();
        let ctx = vec![hasher.eos; hasher.context_len];
        let mut got = Vec::new();
        hasher.rows(&ctx, &ids, &mut got);

        checks += 1;
        let want_u: Vec<i64> = want.clone();
        let got_i: Vec<i64> = got.iter().map(|v| *v as i64).collect();
        if got_i == want_u {
            println!("forward_seq{seq}: {} row ids match", got.len());
        } else {
            failures += 1;
            let first_bad = got_i
                .iter()
                .zip(&want_u)
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            println!(
                "forward_seq{seq}: MISMATCH at flat index {first_bad} (token {}, head {}) got {} want {}",
                first_bad / hasher.ngram_heads,
                first_bad % hasher.ngram_heads,
                got_i[first_bad],
                want_u[first_bad]
            );
        }

        // The context the oracle stored must be the last context_len ids.
        let want_ctx = d.i64s("ple.ngram_context").unwrap();
        let got_ctx = hasher.next_context(&ctx, &ids);
        checks += 1;
        if want_ctx.iter().map(|v| *v as u64).collect::<Vec<_>>() == got_ctx {
            println!("forward_seq{seq}: ngram_context matches ({got_ctx:?})");
        } else {
            failures += 1;
            println!("forward_seq{seq}: ngram_context MISMATCH got {got_ctx:?} want {want_ctx:?}");
        }
    }

    // ---- prefill + incremental decode ---------------------------------
    let path = dump_dir.join("decode.safetensors");
    if path.exists() {
        let d = Dump::open(&path).expect("decode dump");
        let mut ctx = vec![hasher.eos; hasher.context_len];

        let prefill_ids: Vec<u64> = d
            .i64s("prefill.input_ids")
            .unwrap()
            .into_iter()
            .map(|v| v as u64)
            .collect();
        // The oracle's decode dump carries the prefill's n-gram context, not its row
        // ids (the three forward_seq dumps above cover multi-token prefill row ids).
        let want_ctx = d.i64s("prefill.ple.ngram_context");
        let got_ctx = hasher.next_context(&ctx, &prefill_ids);
        checks += 1;
        match want_ctx {
            Ok(w) if w.iter().map(|v| *v as u64).collect::<Vec<_>>() == got_ctx => {
                println!("decode prefill: ngram_context matches ({got_ctx:?})")
            }
            Ok(w) => {
                failures += 1;
                println!("decode prefill: ngram_context MISMATCH got {got_ctx:?} want {w:?}")
            }
            Err(e) => {
                failures += 1;
                println!("decode prefill: {e}")
            }
        }
        ctx = got_ctx;

        // steps
        let mut step = 0usize;
        loop {
            let ids_name = format!("step.{step}.input_ids");
            if !d.header.tensors.contains_key(&ids_name) {
                break;
            }
            let ids: Vec<u64> = d.i64s(&ids_name).unwrap().into_iter().map(|v| v as u64).collect();
            let mut got = Vec::new();
            hasher.rows(&ctx, &ids, &mut got);
            let want = d.i64s(&format!("step.{step}.ple.ngram_ids.layer{ple_layer}")).unwrap();
            let want_ctx = d.i64s(&format!("step.{step}.ple.ngram_context")).unwrap();
            let got_ctx = hasher.next_context(&ctx, &ids);
            checks += 2;
            let ok_ids = want.iter().map(|v| *v as u32).collect::<Vec<_>>() == got;
            let ok_ctx = want_ctx.iter().map(|v| *v as u64).collect::<Vec<_>>() == got_ctx;
            if ok_ids && ok_ctx {
                println!("decode step {step}: row ids + context match");
            } else {
                failures += 1;
                println!(
                    "decode step {step}: MISMATCH ids={} ctx={} (got {got:?} / {got_ctx:?}, want {want:?} / {want_ctx:?})",
                    ok_ids, ok_ctx
                );
            }
            ctx = got_ctx;
            step += 1;
        }
        println!("decode: checked {step} steps");
    } else {
        checks += 1;
        failures += 1;
        println!("decode: MISSING {} (a required golden)", path.display());
    }

    println!("\n{checks} checks, {failures} failed");
    if failures > 0 {
        std::process::exit(1);
    }
}
