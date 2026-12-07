//! #42: how many DISTINCT n-gram rows does a real-prose token stream touch?
//!
//! The working-set model in `docs/BENCH.md` assumes every one of a token's 16
//! rows lands on its own 4 KiB page.  The measured real-prose footprint was 0.46
//! pages per row access against that model's ~1.0, so this counts the distinct
//! rows directly.

use tenyak_model::{Config, ModelStore, NgramHasher};

fn main() {
    let model = std::path::Path::new("models/qwen4-35b-a3b");
    let cfg = Config::load(model).expect("config");
    let tcfg = &cfg.text_config;
    let store = ModelStore::open(model).expect("store");
    let layer = (0..tcfg.num_hidden_layers)
        .find(|&l| tcfg.ple_index_for_layer(l).is_some())
        .expect("no PLE layer");
    let idx = tcfg.ple_index_for_layer(layer).expect("ple index");
    let hasher = NgramHasher::from_store(&store, tcfg, layer, idx).expect("hasher");

    for (name, path) in [
        ("essay", "refdata/prompts/essay.ids"),
        ("longdoc", "refdata/prompts/longdoc.ids"),
    ] {
        let ids: Vec<u64> = std::fs::read_to_string(path)
            .expect("ids")
            .split_whitespace()
            .map(|s| s.parse::<u32>().expect("token id") as u64)
            .collect();
        let ctx: Vec<u64> = vec![hasher.eos; hasher.context_len];
        let mut out: Vec<u32> = Vec::new();
        hasher.rows(&ctx, &ids, &mut out);
        let distinct = out.iter().collect::<std::collections::HashSet<_>>().len();
        let per_token = distinct as f64 / ids.len() as f64;
        println!(
            "  {name:8} {:6} tokens, {:8} row accesses, {:8} distinct -> {:6.2} rows/token",
            ids.len(),
            out.len(),
            distinct,
            per_token
        );
    }
}
