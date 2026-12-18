//! Real-shape timings of the NemoChonk FFN, router, expert and head kernels.
use std::path::Path;

fn main() {
    knobs::scan();
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        eprintln!("usage: nemobench <model-dir>");
        std::process::exit(2);
    }
    if let Err(e) = tenyak_engine::arch::nemochonk::bench::run(Path::new(&args[1])) {
        eprintln!("nemobench: {e}");
        std::process::exit(1);
    }
}
