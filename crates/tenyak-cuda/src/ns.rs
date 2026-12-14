//! The Rust side of the kernel namespace lookup (#108): `ty_ns_find`, the pure
//! lookup the kernels read `TENYAK_DEBUG` / `TENYAK_CHECK` entries through.
//!
//! Rust validates every entry at start-up (`knobs::ns`), so the C helper only
//! looks a key up.  This module binds it for the agreement test, which proves
//! the two sides read the same entry out of the same text.

// `#[cfg(test)]` sits on the block, never on an item inside it: build/ffi_check.rs
// accepts only `#[allow(..)]` / `#[doc..]` attributes inside an `extern "C"` block.
#[cfg(test)]
use std::os::raw::{c_char, c_int};

#[cfg(test)]
extern "C" {
    fn ty_ns_find(text: *const c_char, key: *const c_char, buf: *mut c_char, cap: usize) -> c_int;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    /// `ty_ns_find` over a NUL-terminated copy of `text`: `None` when the key
    /// is absent, else the value the C helper wrote (or `""` when `cap` is 0).
    fn c_find(text: &str, key: &str, cap: usize) -> Option<String> {
        let text = CString::new(text).expect("no NUL in the corpus");
        let key = CString::new(key).expect("no NUL in a key");
        let mut buf = vec![0u8; cap];
        let ptr = if cap == 0 { std::ptr::null_mut() } else { buf.as_mut_ptr() as *mut c_char };
        let found = unsafe { ty_ns_find(text.as_ptr(), key.as_ptr(), ptr, cap) } != 0;
        if !found {
            return None;
        }
        if cap == 0 {
            return Some(String::new());
        }
        let end = buf.iter().position(|b| *b == 0).unwrap_or(buf.len());
        Some(String::from_utf8_lossy(&buf[..end]).into_owned())
    }

    /// Every key of both namespaces, plus the two that are prefixes of another.
    fn keys() -> Vec<&'static str> {
        let mut out: Vec<&'static str> = knobs::KEYS.iter().map(|k| k.key).collect();
        out.push("qsa-exactcheck-min-pos");
        out.push("pdl");
        out.push("nopdl");
        out.push("no-such-key");
        out.sort_unstable();
        out.dedup();
        out
    }

    #[test]
    fn ns_c_matches_rust() {
        let corpus = [
            "",
            "trace",
            "trace,profile,gpuprof",
            "profile,trace",
            "trace,dump-dir=/tmp/x,profile",
            "dump-dir=/tmp/a=b",
            "dump-dir=/tmp/a=b=c",
            "cap-only=a+b",
            "pdl=0x6",
            "nopdl",
            "nopdl,pdl=1",
            "pdl=1,nopdl",
            "qsa-exactcheck=2,qsa-exactcheck-min-pos=0",
            "qsa-exactcheck-min-pos=0,qsa-exactcheck=2",
            "trace,qsa-exactcheck=2147483647",
            "qsa-exactcheck=2147483647,trace",
            "tracex",
            "xtrace",
            "trace=",
            "=trace",
            "dump-dir=/tmp/x,",
            "trace,,profile",
        ];
        for text in corpus {
            for key in keys() {
                let rust = knobs::ns::lookup_raw(text.as_bytes(), key);
                assert_eq!(rust, c_find(text, key, 64), "text {text:?} key {key:?}");
                // a flag key: NULL, 0 reports only that the entry is there
                assert_eq!(rust.is_some(), c_find(text, key, 0).is_some(), "text {text:?} key {key:?}");
                // truncation: the first cap - 1 bytes, still NUL-terminated
                if let Some(value) = &rust {
                    for cap in 1..=value.len() {
                        let want = String::from_utf8_lossy(&value.as_bytes()[..cap - 1]).into_owned();
                        assert_eq!(Some(want), c_find(text, key, cap), "text {text:?} key {key:?} cap {cap}");
                    }
                }
            }
        }
    }
}
