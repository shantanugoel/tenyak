//! The FFI check (build/ffi_check.rs, which build.rs also runs): the real tree
//! passes, and each way the two sides can disagree is caught with a message
//! that names the function. Run: `cargo test -p tenyak-cuda --test ffi_check`.

#[path = "../build/ffi_check.rs"]
mod ffi_check;
#[path = "../build/gencode.rs"]
mod gencode;

use std::path::Path;

const HDR: &str = r#"
/* comment with a prototype in it: int ty_ghost(int x); */
#pragma once
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
typedef struct TyLt TyLt;
int ty_a(const void *x, int n, void *stream);
size_t ty_b(int t);
TY_CUDA_ONLY int ty_c(const int *x);
void ty_d(void);
TyLt *ty_e(size_t mb, float **out, const void *const *in, long long v, unsigned long long *w);
#ifdef __cplusplus
}
#endif
"#;

const RS: &str = r#"
use std::os::raw::{c_int, c_void};
// extern "C" { fn ty_ghost(x: c_int); }  (a comment, not a declaration)
extern "C" {
    fn ty_a(x: *const c_void, n: c_int, stream: *mut c_void) -> c_int;
    pub fn ty_b(t: i32) -> usize;
    fn ty_d();
    pub(crate) fn ty_e(
        mb: usize,
        out: *mut *mut f32,
        inp: *const *const c_void,
        v: i64,
        w: *mut u64,
    ) -> *mut LtHandle;
}
const S: &str = "extern \"C\" { fn ty_fake(x: c_int); } }}{{";
const C: char = '}';
"#;

fn run(hdr: &str, rs: &str) -> Result<(), String> {
    ffi_check::check(hdr, "kernels/tenyak_api.h", &[("src/x.rs".to_string(), rs.to_string())])
}

fn must_fail(hdr: &str, rs: &str, needle: &str) {
    match run(hdr, rs) {
        Ok(()) => panic!("expected a failure mentioning {needle:?}, but the check passed"),
        Err(e) => assert!(e.contains(needle), "message lacks {needle:?}:\n{e}"),
    }
}

#[test]
fn real_tree_passes() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let r = ffi_check::check_tree(&root.join("../../kernels/tenyak_api.h"), &root.join("src"));
    if let Err(e) = r {
        panic!("{e}");
    }
}

#[test]
fn fixture_passes() {
    run(HDR, RS).unwrap();
}

#[test]
fn swapped_int_and_size_t() {
    must_fail(HDR, &RS.replace("n: c_int", "n: usize"), "ty_a: signature mismatch (parameter 2: Rust `usize` vs header `i32`)");
}

#[test]
fn const_vs_mut() {
    must_fail(HDR, &RS.replace("x: *const c_void", "x: *mut c_void"), "parameter 1: Rust `*mut c_void` vs header `*const c_void`");
}

#[test]
fn nested_pointer_constness_is_per_level() {
    // header: `const void *const *in` is `*const *const c_void`; `const void **` would be `*mut *const c_void`
    must_fail(HDR, &RS.replace("inp: *const *const c_void", "inp: *const *mut c_void"), "parameter 3: Rust `*const *mut c_void` vs header `*const *const c_void`");
    must_fail(HDR, &RS.replace("inp: *const *const c_void", "inp: *mut *const c_void"), "parameter 3: Rust `*mut *const c_void` vs header `*const *const c_void`");
}

#[test]
fn missing_parameter() {
    must_fail(HDR, &RS.replace("n: c_int, stream", "stream"), "2 parameters in Rust, 3 in the header");
}

#[test]
fn void_vs_int_return() {
    must_fail(HDR, &RS.replace("fn ty_d();", "fn ty_d() -> c_int;"), "return type: Rust `i32` vs header `()`");
}

#[test]
fn rust_only_name() {
    must_fail(HDR, &RS.replace("fn ty_d();", "fn ty_d();\n    fn ty_rust_only(x: c_int);"), "Rust declares `ty_rust_only`, which is missing from kernels/tenyak_api.h");
}

#[test]
fn header_only_name() {
    must_fail(&HDR.replace("void ty_d(void);", "void ty_d(void);\nint ty_header_only(int x);"), RS, "`ty_header_only` has no Rust declaration");
}

#[test]
fn cuda_only_with_a_rust_declaration() {
    must_fail(HDR, &RS.replace("fn ty_d();", "fn ty_d();\n    fn ty_c(x: *const c_int) -> c_int;"), "marks it TY_CUDA_ONLY");
}

#[test]
fn a_missing_format_alias_declaration_is_refused() {
    let hdr = HDR.replace(
        "void ty_d(void);",
        "void ty_d(void);\nint ty_nvfp4_quant(const void *x, int r, void *stream);",
    );
    must_fail(&hdr, RS, "`ty_nvfp4_quant` has no Rust declaration");
}

#[test]
fn a_changed_format_alias_argument_type_is_refused() {
    let hdr = HDR.replace(
        "void ty_d(void);",
        "void ty_d(void);\nint ty_nvfp4_quant(const void *x, int r, void *stream);",
    );
    let rs = RS.replace(
        "fn ty_d();",
        "fn ty_d();\n    fn ty_nvfp4_quant(x: *const c_void, r: i64, stream: *mut c_void) -> c_int;",
    );
    must_fail(
        &hdr,
        &rs,
        "ty_nvfp4_quant: signature mismatch (parameter 2: Rust `i64` vs header `i32`)",
    );
}

#[test]
fn unknown_types() {
    must_fail(&HDR.replace("size_t ty_b(int t);", "size_t ty_b(unsigned int t);"), RS, "unknown C type `unsigned int`");
    must_fail(HDR, &RS.replace("t: i32", "t: u8"), "unsupported Rust type `u8`");
}

#[test]
fn unsupported_rust_items() {
    must_fail(HDR, &RS.replace("fn ty_d();", "#[link_name = \"other\"]\n    fn ty_d();"), "attribute #[link_name..]");
    must_fail(HDR, &RS.replace("fn ty_d();", "fn ty_d();\n    static ty_s: c_int;"), "only `fn` items");
}

#[test]
fn header_style_is_enforced() {
    must_fail(&HDR.replace("int ty_a(const void *x, int n, void *stream);", "int ty_a(const void *, int n, void *stream);"), RS, "needs a type and a name");
    must_fail(&HDR.replace("int ty_a(const void *x,", "int ty_a(void (*cb)(int), const void *x,"), RS, "function pointers");
}

#[test]
fn locations_are_reported() {
    let e = run(HDR, &RS.replace("n: c_int", "n: usize")).unwrap_err();
    assert!(e.contains("src/x.rs:") && e.contains("kernels/tenyak_api.h:"), "{e}");
}

#[test]
fn lexer_edge_cases() {
    // an escaped quote char literal and a C-string raw literal must not hide or
    // invent a declaration
    let rs = format!("{RS}\nconst Q: char = '\\'';\nconst R: &core::ffi::CStr = cr#\"extern \"C\" {{ fn ty_fake(x: c_int); }}\"#;\n");
    run(HDR, &rs).unwrap();
}

#[test]
fn extern_block_spellings() {
    // a bare `extern {` and `extern "C-unwind" {` are checked like `extern "C" {`
    must_fail(HDR, &RS.replace("extern \"C\" {\n    fn ty_a", "extern {\n    fn ty_a").replace("n: c_int", "n: usize"), "ty_a");
    must_fail(HDR, &RS.replace("extern \"C\" {\n    fn ty_a", "extern \"C-unwind\" {\n    fn ty_a").replace("n: c_int", "n: usize"), "ty_a");
}

#[test]
fn header_prototype_returning_a_struct_is_not_skipped() {
    must_fail(
        &HDR.replace("void ty_d(void);", "void ty_d(void);\nstruct TyLt *ty_s(int x);"),
        RS,
        "ty_s",
    );
}

#[test]
fn bad_return_type_reports_once() {
    let e = run(HDR, &RS.replace("fn ty_d();", "fn ty_d() -> Widget;")).unwrap_err();
    assert!(e.contains("return type"), "{e}");
    assert!(!e.contains("expected `;`") && !e.contains("declared differently"), "cascade:\n{e}");
}
