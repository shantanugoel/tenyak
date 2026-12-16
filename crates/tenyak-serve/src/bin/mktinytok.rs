//! Write a synthetic tokenizer directory for an oracle tiny model.
//!
//! ```text
//! mktinytok tools/oracle/tiny-qwen4-tokenizer
//! mktinytok --inkling tools/oracle/tiny-inkling2-tokenizer
//! ```
//!
//! The Qwen layout is 256 single-byte ranks with no named specials and a
//! declared chat format, for `tools/oracle/tiny-model-stacked`.  `--inkling` writes the
//! tiny Inkling-2-Mini tokenizer with its named specials at ids 256–319
//! (image 310, end-of-sampling 318).  The generator lives in
//! `tenyak_serve::tinytok`; it never reads `models/`.

use std::path::PathBuf;

use tenyak_serve::tinytok::{write, Layout};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (layout, dir) = match args.as_slice() {
        [_, dir] => (Layout::Qwen, dir.clone()),
        [_, flag, dir] if flag == "--inkling" => (Layout::Inkling, dir.clone()),
        _ => {
            eprintln!("usage: mktinytok [--inkling] <output-dir>");
            std::process::exit(2);
        }
    };
    let dir = PathBuf::from(&dir);
    write(&dir, layout).expect("write tiny tokenizer");
    match layout {
        Layout::Qwen => println!(
            "wrote {} (256 single-byte ranks, no named specials)",
            dir.display()
        ),
        Layout::Inkling => println!(
            "wrote {} (256 single-byte ranks + 64 Inkling specials, image 310, eos 318)",
            dir.display()
        ),
    }
}
