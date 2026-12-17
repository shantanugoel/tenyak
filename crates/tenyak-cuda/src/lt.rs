//! The checked-in cuBLASLt pick table (#141) and `ltcheck`'s candidate probes.
//!
//! `ltpicks/<GPU>-<cuBLASLt>.txt` fixes the algorithm of every (m, n, k,
//! workspace) it lists, so those picks depend on the commit and not on this
//! machine's cache; `tools/ltpins.py` writes it and `ltcheck --pins` validates
//! it.  A shape it does not list is timed once and cached as before.

use std::os::raw::{c_char, c_int, c_void};
use std::sync::OnceLock;

use crate::{CudaResult, Lt, LtHandle, Stream};

extern "C" {
    fn ty_lt_host_key(buf: *mut c_char, len: c_int) -> c_int;
    fn ty_lt_set_pins(text: *const c_char, len: usize) -> c_int;
    fn ty_lt_cand_info(lt: *mut LtHandle, m: c_int, n: c_int, k: c_int, idx: c_int, info: *mut c_int) -> c_int;
    fn ty_lt_cand_run(
        lt: *mut LtHandle,
        stream: *mut c_void,
        a: *const c_void,
        w: *const c_void,
        c: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        idx: c_int,
    ) -> c_int;
}

/// `(host key, pick table)` for every host with a checked-in table.
const TABLES: &[(&str, &str)] = &[("NVIDIA_GB10-130101", include_str!("../ltpicks/NVIDIA_GB10-130101.txt"))];

/// "<GPU name, non-alnum as _>-<cuBLASLt version>"; `None` without a device.
pub fn host_key() -> Option<String> {
    let mut buf = [0 as c_char; 256];
    let rc = unsafe { ty_lt_host_key(buf.as_mut_ptr(), buf.len() as c_int) };
    // SAFETY: on success the shim wrote a NUL-terminated string that fits.
    (rc == 0).then(|| unsafe { std::ffi::CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned())
}

/// The checked-in table for this host, if there is one.
pub fn host_table() -> Option<&'static str> {
    let key = host_key()?;
    TABLES.iter().find(|(k, _)| *k == key).map(|(_, t)| *t)
}

/// Load this host's table into the shim, once.  Runs before anything takes or
/// reads a pick ([`Lt::new`], [`crate::lt_pick_count`], [`crate::lt_picks`]).
pub fn ensure_pins() {
    static ONCE: OnceLock<()> = OnceLock::new();
    ONCE.get_or_init(|| {
        if let Some(t) = host_table() {
            // SAFETY: a pointer and length of a static string.
            let rc = unsafe { ty_lt_set_pins(t.as_ptr().cast(), t.len()) };
            assert_eq!(rc, 0, "the checked-in cuBLASLt pick table is malformed or was loaded twice (rc {rc})");
        }
    });
}

/// The `[m, n, k, ws_mib, idx]` rows of a pick table ('#' comment lines).
pub fn parse_table(text: &str) -> Result<Vec<[i32; 5]>, String> {
    text.lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| {
            let v: Vec<i32> = l.split(' ').map(str::parse).collect::<Result<_, _>>().map_err(|e| format!("{l:?}: {e}"))?;
            v.try_into().map_err(|_| format!("{l:?}: want five integers"))
        })
        .collect()
}

/// One cuBLASLt candidate of a shape (`ty_lt_cand_info`).
#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    /// How many candidates the heuristic returned for the shape.
    pub returned: i32,
    /// `cublasLtReductionScheme_t`, or -1 (unknown, or the index is out of range).
    pub reduction: i32,
    pub tile: i32,
    pub stages: i32,
    pub split_k: i32,
}

/// The candidate list is the engine's own (the same descriptors, fp32 reduction
/// mask, preference and workspace size).
impl Lt {
    pub fn candidate(&self, m: usize, n: usize, k: usize, idx: i32) -> Option<Candidate> {
        let mut info = [0 as c_int; 5];
        let rc = unsafe { ty_lt_cand_info(self.handle, m as c_int, n as c_int, k as c_int, idx, info.as_mut_ptr()) };
        (rc == 0).then_some(Candidate { returned: info[0], reduction: info[1], tile: info[2], stages: info[3], split_k: info[4] })
    }

    /// `C[m,n] = A[m,k] W[n,k]^T` with candidate `idx`.  Only a
    /// `cublasLtMatmul` once [`Lt::candidate`] has seen the shape, so it can be
    /// captured into a graph.
    pub fn run_candidate(
        &self,
        stream: &Stream,
        a: *const c_void,
        w: *const c_void,
        c: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
        idx: i32,
    ) -> CudaResult<()> {
        let rc = unsafe { ty_lt_cand_run(self.handle, stream.as_ptr(), a, w, c, m as c_int, n as c_int, k as c_int, idx) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn checked_in_tables_parse_and_do_not_repeat_a_key() {
        for (key, text) in TABLES {
            let rows = parse_table(text).unwrap_or_else(|e| panic!("{key}: {e}"));
            let mut seen = HashSet::new();
            for r in &rows {
                assert!(r[0] > 0 && r[1] > 0 && r[2] > 0 && r[3] > 0 && r[4] >= 0, "{key}: {r:?}");
                assert!(seen.insert([r[0], r[1], r[2], r[3]]), "{key}: repeated {r:?}");
            }
        }
    }
}
