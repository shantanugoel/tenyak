//! Pure parser for the `// ty-gencode:` directive at the top of a `.cu` source
//! (issue #120). Shared by `build.rs` and `tests/ffi_check.rs`, so the fixtures
//! run in the unit stage.

use std::path::Path;

/// The two architectures the kernels are compiled for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gencode {
    Sm121,
    Sm121a,
}

impl Gencode {
    /// The value passed to nvcc after `-gencode`.
    pub const fn flag(self) -> &'static str {
        match self {
            Gencode::Sm121 => "arch=compute_121,code=sm_121",
            Gencode::Sm121a => "arch=compute_121a,code=sm_121a",
        }
    }

    /// The two nvcc arguments that select this target (used by `Ctx::argv`).
    pub const fn nvcc_argv(self) -> [&'static str; 2] {
        ["-gencode", self.flag()]
    }
}

/// Read the target from `bytes` and report errors as `path:line: ...`.
///
/// Phase 1 scans the leading block of blank lines and `//` comment lines (all
/// `kernels/*.cu` files start with `//` headers): at most one exact
/// `// ty-gencode: sm_121` or `// ty-gencode: sm_121a` is accepted. Phase 2
/// scans every later line and refuses any directive there. No directive means
/// sm_121; the file name is never consulted.
pub fn parse(path: &Path, bytes: &[u8]) -> Result<Gencode, String> {
    let text =
        std::str::from_utf8(bytes).map_err(|e| format!("{}: source is not UTF-8: {e}", path.display()))?;
    let mut target: Option<Gencode> = None;
    let mut leading = true;
    for (idx, raw) in text.lines().enumerate() {
        let line_no = idx + 1;
        let line = raw.trim();
        if leading {
            if line.is_empty() || line.starts_with("//") {
                if !raw.starts_with("//") {
                    if let Some(rest) = line.strip_prefix("//") {
                        if rest.trim_start().starts_with("ty-gencode") {
                            return Err(format!(
                                "{}:{line_no}: malformed ty-gencode directive (must start at column 0): {raw:?}",
                                path.display()
                            ));
                        }
                    }
                    continue;
                }
                let rest = &raw[2..];
                if rest.trim_start().starts_with("ty-gencode") {
                    if target.is_some() {
                        return Err(format!(
                            "{}:{line_no}: repeated ty-gencode directive",
                            path.display()
                        ));
                    }
                    target = Some(match raw {
                        "// ty-gencode: sm_121" => Gencode::Sm121,
                        "// ty-gencode: sm_121a" => Gencode::Sm121a,
                        _ => {
                            if let Some(value) = raw.strip_prefix("// ty-gencode:") {
                                let value = value.trim();
                                if value == "sm_121" || value == "sm_121a" {
                                    return Err(format!(
                                        "{}:{line_no}: malformed ty-gencode spacing: {raw:?}",
                                        path.display()
                                    ));
                                }
                                return Err(format!(
                                    "{}:{line_no}: unknown ty-gencode target {value:?} (expected sm_121 or sm_121a)",
                                    path.display()
                                ));
                            }
                            return Err(format!(
                                "{}:{line_no}: malformed ty-gencode directive {raw:?} \
                                 (expected `// ty-gencode: sm_121` or `// ty-gencode: sm_121a`)",
                                path.display()
                            ));
                        }
                    });
                }
                continue;
            }
            leading = false;
        }
        if let Some(rest) = line.strip_prefix("//") {
            if rest.trim_start().starts_with("ty-gencode") {
                return Err(format!(
                    "{}:{line_no}: late ty-gencode directive (must be in the leading comment block)",
                    path.display()
                ));
            }
        }
    }
    Ok(target.unwrap_or(Gencode::Sm121))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn p(name: &str) -> PathBuf {
        PathBuf::from("/tmp/kernels").join(name)
    }

    #[test]
    fn absent_directive_defaults_to_sm_121_even_on_the_old_special_name() {
        let src = b"// header\n// more\n#include \"tenyak_api.h\"\n__global__ void k() {}\n";
        assert_eq!(parse(&p("anything.cu"), src).unwrap(), Gencode::Sm121);
        assert_eq!(parse(&p("tenyak_inkling2_mma.cu"), src).unwrap(), Gencode::Sm121);
        assert_eq!(parse(&p("empty.cu"), b"").unwrap(), Gencode::Sm121);
    }

    #[test]
    fn both_targets_parse_in_the_leading_block() {
        let src = b"\n// ty-gencode: sm_121\n// header\n#include \"x.h\"\n";
        assert_eq!(parse(&p("a.cu"), src).unwrap(), Gencode::Sm121);
        let src = b"// ty-gencode: sm_121a\n// header\n// prose mentioning ty-gencode later\n#include \"x.h\"\n";
        assert_eq!(parse(&p("b.cu"), src).unwrap(), Gencode::Sm121a);
        assert_eq!(Gencode::Sm121.flag(), "arch=compute_121,code=sm_121");
        assert_eq!(Gencode::Sm121a.flag(), "arch=compute_121a,code=sm_121a");
    }

    #[test]
    fn different_targets_change_only_the_gencode_flag_of_the_masked_argv() {
        // The same `nvcc_argv` pair `Ctx::argv` puts in the masked cache key.
        let argv = |g: Gencode| {
            let mut a = vec![
                "-std=c++17".to_string(),
                "-O3".to_string(),
                "--generate-line-info".to_string(),
                "--compress-mode=size".to_string(),
            ];
            a.extend(g.nvcc_argv().iter().map(|s| s.to_string()));
            a.extend(
                ["-c", "{SRC}", "-o", "{OBJ}"]
                    .iter()
                    .map(|s| s.to_string()),
            );
            a
        };
        let a = argv(Gencode::Sm121);
        let b = argv(Gencode::Sm121a);
        assert_ne!(a, b);
        assert_eq!(a[4], "-gencode");
        assert_eq!(b[4], "-gencode");
        for i in 0..a.len() {
            if i != 5 {
                assert_eq!(a[i], b[i], "masked argv entry {i}");
            }
        }
        assert_eq!(a[5], "arch=compute_121,code=sm_121");
        assert_eq!(b[5], "arch=compute_121a,code=sm_121a");
        assert_eq!(a[7], "{SRC}");
        assert_eq!(b[7], "{SRC}");
        assert_eq!(a[9], "{OBJ}");
        assert_eq!(b[9], "{OBJ}");
    }

    #[test]
    fn malformed_and_unknown_directives_are_refused_with_file_and_line() {
        for (src, needle) in [
            ("// ty-gencode: sm_120\n", "unknown ty-gencode target"),
            ("// ty-gencode: sm_121a extra\n", "unknown ty-gencode target"),
            ("// ty-gencode:sm_121a\n", "malformed ty-gencode spacing"),
            ("//ty-gencode: sm_121a\n", "malformed ty-gencode directive"),
            ("//  ty-gencode: sm_121\n", "malformed ty-gencode directive"),
            ("// ty-gencode sm_121a\n", "malformed ty-gencode directive"),
            (" // ty-gencode: sm_121a\n", "malformed ty-gencode directive (must start at column 0)"),
            ("// ty-gencode: sm_121a \n", "malformed ty-gencode spacing"),
        ] {
            let e = parse(&p("bad.cu"), src.as_bytes()).unwrap_err();
            assert!(e.contains("bad.cu:1:"), "{e}");
            assert!(e.contains(needle), "{e}");
        }
    }

    #[test]
    fn a_second_directive_in_the_leading_block_is_refused() {
        let src = b"// ty-gencode: sm_121a\n// header\n\n// ty-gencode: sm_121\n#include \"x.h\"\n";
        let e = parse(&p("twice.cu"), src).unwrap_err();
        assert!(e.contains("twice.cu:4:") && e.contains("repeated"), "{e}");
    }

    #[test]
    fn late_directives_are_refused_with_the_right_line() {
        let after_include = b"// header\n#include \"x.h\"\n// ty-gencode: sm_121a\n";
        let e = parse(&p("late1.cu"), after_include).unwrap_err();
        assert!(e.contains("late1.cu:3:") && e.contains("late ty-gencode"), "{e}");
        let after_define = b"// header\n#define X 1\n//ty-gencode: sm_121\n";
        let e = parse(&p("late2.cu"), after_define).unwrap_err();
        assert!(e.contains("late2.cu:3:") && e.contains("late ty-gencode"), "{e}");
        let after_code = b"// header\n__global__ void k() {}\n// ty-gencode: sm_121a\n";
        let e = parse(&p("late3.cu"), after_code).unwrap_err();
        assert!(e.contains("late3.cu:3:") && e.contains("late ty-gencode"), "{e}");
    }
}
