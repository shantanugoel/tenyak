//! `ty_lt_set_pins` (the shim's pick-table loader, #141).  A binary of its own,
//! since the loaded table is process state.  Host only, no device.

use std::os::raw::{c_char, c_int};

extern "C" {
    fn ty_lt_set_pins(text: *const c_char, len: usize) -> c_int;
}

fn set(text: &str) -> c_int {
    // SAFETY: a pointer and length of a live string.
    unsafe { ty_lt_set_pins(text.as_ptr().cast(), text.len()) }
}

#[test]
fn set_pins_return_codes() {
    // links the shim into this binary
    assert!(tenyak_cuda::lt::parse_table("").is_ok());
    // a rejected table loads nothing
    let bad = [
        "1 2 3 4",
        "1 2 3 4 5 6",
        "0 2 3 4 0",
        "1 0 3 4 0",
        "1 2 0 4 0",
        "1 2 3 0 0",
        "1 2 3 4 -1",
        "1 2 3 4 0\n1 2 3 4 1\n",
    ];
    for t in bad {
        assert_eq!(set(t), 2, "{t:?}");
    }
    let table = "# comment\n32 64 128 64 0\n";
    assert_eq!(set(table), 0);
    assert_eq!(set(table), 0, "the same bytes again");
    assert_eq!(set("32 64 128 64 1\n"), 1, "different bytes");
}
