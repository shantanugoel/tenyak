//! Safe-ish wrappers over the CUDA shim in `kernels/tenyak_shim.cu`.
//!
//! Everything here is deliberately minimal: raw pointers, explicit streams,
//! and an error code convention (`0` = success). Higher layers own the
//! lifetimes.
//!
//! The kernel wrappers take device pointers and hand them to the GPU; the host
//! never dereferences them, so they are not `unsafe fn` (clippy's
//! `not_unsafe_ptr_arg_deref` cannot see that).
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::CStr;
use std::os::raw::{c_char, c_int, c_void};

pub mod bufspec;
pub mod coded;
pub mod dflash;
pub mod inkling2;
pub mod inkling2_mma;
pub mod kernels;
pub mod lt;
pub mod memledger;
pub mod nemochonk;
pub mod ns;
pub mod nvfp4;
pub mod ops;
pub mod qsa_ref;
pub mod testutil;
pub mod vision;

// The digest of every kernel in this build's canonical SASS, written by
// `build.rs` (issue #99): equal for two builds exactly when `tools/sasscmp`
// reports IDENTICAL for their objects.
include!(concat!(env!("OUT_DIR"), "/kernel_id.rs"));

/// [`KERNEL_ID`] as 64 lowercase hex digits.
pub fn kernel_id_hex() -> String {
    KERNEL_ID.iter().map(|b| format!("{b:02x}")).collect()
}

#[repr(C)]
pub struct LtHandle {
    _private: [u8; 0],
}

extern "C" {
    fn ty_mem_info(free: *mut usize, total: *mut usize) -> c_int;
    fn ty_device_info(
        name: *mut c_char,
        name_len: c_int,
        cc_major: *mut c_int,
        cc_minor: *mut c_int,
        total_mem: *mut usize,
        sm_count: *mut c_int,
    ) -> c_int;

    fn ty_malloc(p: *mut *mut c_void, bytes: usize) -> c_int;
    fn ty_free(p: *mut c_void) -> c_int;
    fn ty_ipc_get(p: *mut c_void, handle: *mut c_void) -> c_int;
    fn ty_ipc_open(p: *mut *mut c_void, handle: *const c_void) -> c_int;
    fn ty_ipc_close(p: *mut c_void) -> c_int;
    fn ty_host_to_device(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    fn ty_device_to_host(dst: *mut c_void, src: *const c_void, bytes: usize) -> c_int;
    fn ty_memset(dst: *mut c_void, value: c_int, bytes: usize) -> c_int;
    fn ty_memset_async(dst: *mut c_void, value: c_int, bytes: usize, stream: *mut c_void) -> c_int;

    fn ty_stream_create(s: *mut *mut c_void) -> c_int;
    fn ty_stream_create_nb(s: *mut *mut c_void) -> c_int;
    fn ty_stream_destroy(s: *mut c_void) -> c_int;
    fn ty_stream_sync(s: *mut c_void) -> c_int;
    fn ty_device_sync() -> c_int;
    fn ty_event_create(ev: *mut *mut c_void) -> c_int;
    fn ty_event_destroy(ev: *mut c_void) -> c_int;
    fn ty_event_record(ev: *mut c_void, stream: *mut c_void) -> c_int;
    fn ty_stream_wait_event(stream: *mut c_void, ev: *mut c_void) -> c_int;
    fn ty_event_sync(ev: *mut c_void) -> c_int;
    fn ty_event_query(ev: *mut c_void) -> c_int;

    fn ty_lt_create(workspace_mb: usize) -> *mut LtHandle;
    fn ty_lt_destroy(lt: *mut LtHandle);
    fn ty_lt_gemm_bf16(
        lt: *mut LtHandle,
        stream: *mut c_void,
        a: *const c_void,
        w: *const c_void,
        c: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
    ) -> c_int;
    fn ty_lt_gemm_bf16_f32(
        lt: *mut LtHandle,
        stream: *mut c_void,
        a: *const c_void,
        w: *const c_void,
        c: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
    ) -> c_int;
    fn ty_lt_gemm_tn_bf16_f32(
        lt: *mut LtHandle,
        stream: *mut c_void,
        a: *const c_void,
        b: *const c_void,
        c: *mut f32,
        m: c_int,
        n: c_int,
        k: c_int,
        beta: f32,
    ) -> c_int;
    fn ty_lt_gemm_bf16_bias(
        lt: *mut LtHandle,
        stream: *mut c_void,
        a: *const c_void,
        w: *const c_void,
        bias: *const c_void,
        c: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
    ) -> c_int;

    fn ty_lt_pick_count() -> c_int;
    fn ty_lt_picks(start: c_int, out: *mut c_int, cap: c_int) -> c_int;

    fn ty_vmm_granularity() -> usize;
    fn ty_vmm_reserve(va: *mut *mut c_void, bytes: usize) -> c_int;
    fn ty_vmm_map(va: *mut c_void, bytes: usize, handle: *mut u64) -> c_int;
    fn ty_vmm_unmap(va: *mut c_void, bytes: usize, handle: u64) -> c_int;
    fn ty_vmm_free(va: *mut c_void, bytes: usize) -> c_int;

    fn ty_host_register(p: *mut c_void, bytes: usize) -> c_int;
    fn ty_host_unregister(p: *mut c_void) -> c_int;
    fn ty_host_device_ptr(dp: *mut *mut c_void, p: *mut c_void) -> c_int;
    fn ty_malloc_host(p: *mut *mut c_void, bytes: usize) -> c_int;
    fn ty_free_host(p: *mut c_void) -> c_int;
    fn ty_memcpy_async(
        dst: *mut c_void,
        src: *const c_void,
        bytes: usize,
        kind: c_int,
        stream: *mut c_void,
    ) -> c_int;
    fn ty_sum_f32(x: *const f32, out: *mut f32, n: usize, stream: *mut c_void) -> c_int;

    fn ty_graph_begin(stream: *mut c_void) -> c_int;
    fn ty_graph_end(stream: *mut c_void, exec: *mut *mut c_void) -> c_int;
    fn ty_graph_launch(exec: *mut c_void, stream: *mut c_void) -> c_int;
    fn ty_graph_destroy(exec: *mut c_void) -> c_int;
}

pub const MEMCPY_HOST_TO_DEVICE: i32 = 1;
pub const MEMCPY_DEVICE_TO_HOST: i32 = 2;
pub const MEMCPY_DEVICE_TO_DEVICE: i32 = 3;

pub type CudaResult<T> = Result<T, i32>;

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub name: String,
    pub cc_major: i32,
    pub cc_minor: i32,
    pub total_mem: usize,
    pub sm_count: i32,
}

/// `cudaMemGetInfo` as `(free, total)` bytes.
pub fn mem_info() -> CudaResult<(usize, usize)> {
    let (mut free, mut total) = (0usize, 0usize);
    let rc = unsafe { ty_mem_info(&mut free, &mut total) };
    if rc != 0 {
        return Err(rc);
    }
    Ok((free, total))
}

pub fn device_info() -> CudaResult<DeviceInfo> {
    let mut buf = [0 as c_char; 256];
    let (mut major, mut minor, mut sm) = (0, 0, 0);
    let mut total = 0usize;
    let rc = unsafe {
        ty_device_info(
            buf.as_mut_ptr(),
            buf.len() as c_int,
            &mut major,
            &mut minor,
            &mut total,
            &mut sm,
        )
    };
    if rc != 0 {
        return Err(rc);
    }
    let name = unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned();
    Ok(DeviceInfo {
        name,
        cc_major: major,
        cc_minor: minor,
        total_mem: total,
        sm_count: sm,
    })
}

/// A device allocation. Freed on drop.
pub struct DeviceBuf {
    ptr: *mut c_void,
    bytes: usize,
    /// false for a view into memory someone else frees (an IPC import)
    owned: bool,
}

impl DeviceBuf {
    pub fn new(bytes: usize) -> CudaResult<Self> {
        let mut ptr = std::ptr::null_mut();
        let rc = memledger::device_malloc(&mut ptr, bytes);
        if rc != 0 {
            return Err(rc);
        }
        Ok(Self { ptr, bytes, owned: true })
    }
    /// A non-owning view of `bytes` at `ptr`, which must stay valid for the
    /// view's lifetime; dropping it frees nothing.
    ///
    /// # Safety
    /// `ptr..ptr+bytes` must be device memory that outlives the view.
    pub unsafe fn borrowed(ptr: *mut c_void, bytes: usize) -> Self {
        Self { ptr, bytes, owned: false }
    }
    /// Whether dropping this buffer frees device memory.  A view made with
    /// [`DeviceBuf::borrowed`] does not own its bytes, so a sum of sizes must
    /// skip it or it double-counts memory another buffer already accounts for.
    pub fn is_owned(&self) -> bool {
        self.owned
    }
    /// The 64-byte CUDA IPC handle of this allocation (it must be a whole
    /// `cudaMalloc` allocation).
    pub fn ipc_handle(&self) -> CudaResult<[u8; 64]> {
        let mut h = [0u8; 64];
        let rc = unsafe { ty_ipc_get(self.ptr, h.as_mut_ptr() as *mut c_void) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(h)
    }
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn copy_from_host<T: Copy>(&self, src: &[T]) -> CudaResult<()> {
        assert!(std::mem::size_of_val(src) <= self.bytes);
        let rc = unsafe {
            ty_host_to_device(
                self.ptr,
                src.as_ptr() as *const c_void,
                std::mem::size_of_val(src),
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    }
    pub fn copy_to_host<T: Copy>(&self, dst: &mut [T]) -> CudaResult<()> {
        assert!(std::mem::size_of_val(dst) <= self.bytes);
        let rc = unsafe {
            ty_device_to_host(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr,
                std::mem::size_of_val(dst),
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    }
    pub fn zero(&self) -> CudaResult<()> {
        let rc = unsafe { ty_memset(self.ptr, 0, self.bytes) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    }
}

impl Drop for DeviceBuf {
    fn drop(&mut self) {
        if self.owned {
            memledger::device_free(self.ptr);
        }
    }
}

/// Another process's device allocation, opened from its CUDA IPC handle and
/// closed on drop.
pub struct IpcImport {
    ptr: *mut c_void,
}

impl IpcImport {
    pub fn open(handle: &[u8; 64]) -> CudaResult<Self> {
        let mut ptr = std::ptr::null_mut();
        let rc = unsafe { ty_ipc_open(&mut ptr, handle.as_ptr() as *const c_void) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(Self { ptr })
    }
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }
}

impl Drop for IpcImport {
    fn drop(&mut self) {
        unsafe { ty_ipc_close(self.ptr) };
    }
}

unsafe impl Send for IpcImport {}
unsafe impl Sync for IpcImport {}

// SAFETY: a device allocation is a plain handle into the process-wide CUDA
// primary context. It may be created on one thread and used on another, and
// concurrent access is serialised by the driver (all our mutations go through
// cudaMemcpy on a stream). The only thing that would be unsound is freeing the
// buffer while another thread uses it, which `Drop` + the borrow checker
// already prevent.
unsafe impl Send for DeviceBuf {}
unsafe impl Sync for DeviceBuf {}

/// A reserved device address range whose pieces are backed by physical memory
/// on demand (the CUDA virtual memory API).  Reserving costs no memory; each
/// [`VmmRange::map`] commits exactly the bytes it covers.  Everything mapped is
/// released on drop.
pub struct VmmRange {
    va: *mut c_void,
    bytes: usize,
    maps: std::sync::Mutex<Vec<(usize, usize, u64)>>,
}

impl VmmRange {
    /// Mapping granularity in bytes, or 0 when the VMM API is unavailable.
    pub fn granularity() -> usize {
        static G: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *G.get_or_init(|| unsafe { ty_vmm_granularity() })
    }
    /// Reserve `bytes` (rounded up to the granularity) of address space.
    pub fn reserve(bytes: usize) -> CudaResult<Self> {
        let g = Self::granularity();
        if g == 0 {
            return Err(-1);
        }
        let bytes = bytes.div_ceil(g) * g;
        let mut va = std::ptr::null_mut();
        let rc = unsafe { ty_vmm_reserve(&mut va, bytes) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(Self { va, bytes, maps: std::sync::Mutex::new(Vec::new()) })
    }
    pub fn as_ptr(&self) -> *mut c_void {
        self.va
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    /// Back `[off, off + len)` with new physical memory.  Both must be
    /// multiples of the granularity, and the range must not be mapped yet.
    pub fn map(&self, off: usize, len: usize) -> CudaResult<()> {
        let g = Self::granularity();
        assert!(off.is_multiple_of(g) && len.is_multiple_of(g) && off + len <= self.bytes);
        let mut h = 0u64;
        let p = unsafe { (self.va as *mut u8).add(off) } as *mut c_void;
        let rc = memledger::vmm_map(p, len, &mut h);
        if rc != 0 {
            return Err(rc);
        }
        self.maps.lock().unwrap_or_else(|e| e.into_inner()).push((off, len, h));
        Ok(())
    }
    /// Release the mapping made by `map(off, len)` (the same two values: a
    /// mapping is released whole).  Nothing may still be reading or writing
    /// the range: the caller synchronises first.
    pub fn unmap(&self, off: usize, len: usize) -> CudaResult<()> {
        let mut maps = self.maps.lock().unwrap_or_else(|e| e.into_inner());
        let Some(k) = maps.iter().rposition(|&(o, l, _)| o == off && l == len) else {
            return Err(-1);
        };
        let (_, _, h) = maps.swap_remove(k);
        let rc = memledger::vmm_unmap(unsafe { (self.va as *mut u8).add(off) } as *mut c_void, len, h);
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    }
    /// Bytes currently backed by physical memory.
    pub fn mapped_bytes(&self) -> usize {
        self.maps.lock().unwrap_or_else(|e| e.into_inner()).iter().map(|m| m.1).sum()
    }
}

impl Drop for VmmRange {
    fn drop(&mut self) {
        let maps = std::mem::take(&mut *self.maps.lock().unwrap_or_else(|e| e.into_inner()));
        for (off, len, h) in maps {
            let _ = memledger::vmm_unmap(unsafe { (self.va as *mut u8).add(off) } as *mut c_void, len, h);
        }
        unsafe { ty_vmm_free(self.va, self.bytes) };
    }
}

// SAFETY: as for DeviceBuf: a handle into the process-wide primary context;
// `maps` is behind a mutex.
unsafe impl Send for VmmRange {}
unsafe impl Sync for VmmRange {}

pub struct Stream {
    ptr: *mut c_void,
}

impl Stream {
    pub fn new() -> CudaResult<Self> {
        let mut ptr = std::ptr::null_mut();
        let rc = unsafe { ty_stream_create(&mut ptr) };
        if rc != 0 {
            return Err(rc);
        }
        memledger::mark("cuda_init");
        Ok(Self { ptr })
    }
    /// A non-blocking stream: it does not synchronise with the legacy default
    /// stream (see `ty_stream_create_nb`).
    pub fn new_nonblocking() -> CudaResult<Self> {
        let mut ptr = std::ptr::null_mut();
        let rc = unsafe { ty_stream_create_nb(&mut ptr) };
        if rc != 0 {
            return Err(rc);
        }
        memledger::mark("cuda_init");
        Ok(Self { ptr })
    }
    pub fn as_ptr(&self) -> *mut c_void {
        self.ptr
    }
    pub fn sync(&self) -> CudaResult<()> {
        let rc = unsafe { ty_stream_sync(self.ptr) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    }
    /// Order all subsequent work on this stream after `ev` completes.
    pub fn wait_event(&self, ev: &Event) -> CudaResult<()> {
        let rc = unsafe { ty_stream_wait_event(self.ptr, ev.ptr) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    }
}

/// A lightweight CUDA event (`cudaEventDisableTiming`) for cross-stream and
/// host-thread synchronisation without stalling the engine stream.
pub struct Event {
    ptr: *mut c_void,
}

impl Event {
    pub fn new() -> CudaResult<Self> {
        let mut ptr = std::ptr::null_mut();
        let rc = unsafe { ty_event_create(&mut ptr) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(Self { ptr })
    }
    pub fn record(&self, s: &Stream) -> CudaResult<()> {
        let rc = unsafe { ty_event_record(self.ptr, s.as_ptr()) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    }
    pub fn sync(&self) -> CudaResult<()> {
        let rc = unsafe { ty_event_sync(self.ptr) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    }
    pub fn is_ready(&self) -> CudaResult<bool> {
        let rc = unsafe { ty_event_query(self.ptr) };
        match rc {
            0 => Ok(true),
            1 => Ok(false),
            neg => Err(-neg),
        }
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        unsafe { ty_event_destroy(self.ptr) };
    }
}

// SAFETY: a CUDA event handle is process-wide; recording on one thread and
// waiting/querying on another is explicitly supported by the CUDA runtime.
unsafe impl Send for Event {}
unsafe impl Sync for Event {}

impl Stream {
    /// Start recording this stream's work into a graph instead of running it
    /// (thread-local capture mode).
    pub fn begin_capture(&self) -> CudaResult<()> {
        let rc = unsafe { ty_graph_begin(self.ptr) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    }

    /// Stop recording and instantiate what was recorded.  Fails if anything
    /// invalidated the capture (an illegal call on this thread while it was
    /// recording); nothing recorded has run either way.
    pub fn end_capture(&self) -> CudaResult<GraphExec> {
        let mut exec = std::ptr::null_mut();
        let rc = unsafe { ty_graph_end(self.ptr, &mut exec) };
        if rc != 0 || exec.is_null() {
            return Err(if rc != 0 { rc } else { -1 });
        }
        Ok(GraphExec { ptr: exec })
    }
}

/// An instantiated CUDA graph.
pub struct GraphExec {
    ptr: *mut c_void,
}

impl GraphExec {
    pub fn launch(&self, s: &Stream) -> CudaResult<()> {
        let rc = unsafe { ty_graph_launch(self.ptr, s.as_ptr()) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        unsafe { ty_graph_destroy(self.ptr) };
    }
}

// SAFETY: an executable graph is a process-wide handle like a stream.
unsafe impl Send for GraphExec {}
unsafe impl Sync for GraphExec {}

impl Drop for Stream {
    fn drop(&mut self) {
        unsafe { ty_stream_destroy(self.ptr) };
    }
}

// SAFETY: a CUDA stream may be used from any thread; the driver serialises the
// operations submitted to it. We only ever submit, never destroy concurrently.
unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

/// Wait for the legacy default stream: the plain `cudaMemcpy` / `cudaMemset`
/// calls (`memset`, `memcpy_*`) go there, and a blocking stream's `sync`
/// does not wait for what was queued on it afterwards.
pub fn legacy_sync() -> CudaResult<()> {
    let rc = unsafe { ty_stream_sync(std::ptr::null_mut()) };
    if rc != 0 {
        return Err(rc);
    }
    Ok(())
}

pub fn device_sync() -> CudaResult<()> {
    let rc = unsafe { ty_device_sync() };
    if rc != 0 {
        return Err(rc);
    }
    Ok(())
}

/// cuBLASLt context with a reusable workspace.
pub struct Lt {
    handle: *mut LtHandle,
}

impl Lt {
    /// The one row an Lt workspace is created from, in bytes.  `ty_lt_create`
    /// takes whole MiB, so the row converts back exactly; nothing is allocated
    /// here (the workspace is the driver's own `cudaMalloc`).
    pub fn specs(workspace_mb: usize) -> Option<crate::bufspec::BufTable> {
        let bytes = workspace_mb.checked_mul(1 << 20)?;
        Some(crate::bufspec::BufTable::from_rows(
            "lt workspace",
            [crate::bufspec::BufRow::device("workspace", bytes)],
        ))
    }

    pub fn new(workspace_mb: usize) -> Option<Self> {
        lt::ensure_pins();
        let table = Self::specs(workspace_mb)?;
        let mut cur = table.cursor().ok()?;
        let bytes = cur.next_device("workspace", None).ok()?;
        cur.finish().ok()?;
        // the row came from whole MiB and goes back as whole MiB
        let workspace_mb = bytes / (1 << 20);
        if workspace_mb * (1 << 20) != bytes {
            return None;
        }
        let handle = memledger::lt_create(workspace_mb);
        if handle.is_null() {
            return None;
        }
        Some(Self { handle })
    }

    /// `C[m,n] = A[m,k] * W[n,k]^T + bias[n]`, all row-major bf16, fp32
    /// accumulate, single rounding via the cuBLASLt bias epilogue.
    pub fn linear_bias(
        &self,
        stream: &Stream,
        a: *const c_void,
        w: *const c_void,
        bias: *const c_void,
        c: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let rc = unsafe {
            ty_lt_gemm_bf16_bias(
                self.handle,
                stream.as_ptr(),
                a,
                w,
                bias,
                c,
                m as c_int,
                n as c_int,
                k as c_int,
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    }

    /// `C[m,n] = A[m,k] * W[n,k]^T`, all row-major bf16, fp32 accumulate.
    ///
    /// Pointers may be device allocations, or page-locked mapped host memory
    /// (see [`MappedHost`]) — which is how weights are read without a copy.
    pub fn gemm_bf16_raw(
        &self,
        stream: &Stream,
        a: *const c_void,
        w: *const c_void,
        c: *mut c_void,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let rc = unsafe {
            ty_lt_gemm_bf16(
                self.handle,
                stream.as_ptr(),
                a,
                w,
                c,
                m as c_int,
                n as c_int,
                k as c_int,
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    }

    /// Convenience wrapper for device-allocated operands.
    pub fn gemm_bf16(
        &self,
        stream: &Stream,
        a: &DeviceBuf,
        w: &DeviceBuf,
        c: &DeviceBuf,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        self.gemm_bf16_raw(stream, a.as_ptr(), w.as_ptr(), c.as_ptr(), m, n, k)
    }

    /// `C_f32[m,n] = A_bf16[m,k] * W_bf16[n,k]^T`, row-major, fp32 compute & output.
    pub fn gemm_bf16_f32(
        &self,
        stream: &Stream,
        a: *const c_void,
        w: *const c_void,
        c: *mut f32,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        let rc = unsafe {
            ty_lt_gemm_bf16_f32(
                self.handle,
                stream.as_ptr(),
                a,
                w,
                c,
                m as c_int,
                n as c_int,
                k as c_int,
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    }

    /// `C_f32[m,n] = beta * C_f32[m,n] + A_bf16[k,m]^T * B_bf16[k,n]`, row-major, fp32 compute.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_tn_bf16_f32(
        &self,
        stream: &Stream,
        a: *const c_void,
        b: *const c_void,
        c: *mut f32,
        m: usize,
        n: usize,
        k: usize,
        beta: f32,
    ) -> CudaResult<()> {
        let rc = unsafe {
            ty_lt_gemm_tn_bf16_f32(
                self.handle,
                stream.as_ptr(),
                a,
                b,
                c,
                m as c_int,
                n as c_int,
                k as c_int,
                beta,
            )
        };
        if rc != 0 {
            return Err(rc);
        }
        Ok(())
    }
}

impl Drop for Lt {
    fn drop(&mut self) {
        memledger::lt_destroy(self.handle);
    }
}

/// Page-lock a host range (typically an mmap'd weight shard) and return the
/// GPU-visible pointer for it. On GB10 this is true zero-copy: the GPU reads
/// the same physical pages the CPU does, so no copy and no duplicate RAM.
pub struct MappedHost {
    host: *mut c_void,
    device: *mut c_void,
    bytes: usize,
}

impl MappedHost {
    pub fn register(host: *mut c_void, bytes: usize) -> CudaResult<Self> {
        let rc = unsafe { ty_host_register(host, bytes) };
        if rc != 0 {
            return Err(rc);
        }
        let mut device = std::ptr::null_mut();
        let rc = unsafe { ty_host_device_ptr(&mut device, host) };
        if rc != 0 {
            unsafe { ty_host_unregister(host) };
            return Err(rc);
        }
        Ok(Self {
            host,
            device,
            bytes,
        })
    }
    pub fn device_ptr(&self) -> *mut c_void {
        self.device
    }
    pub fn host_ptr(&self) -> *mut c_void {
        self.host
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for MappedHost {
    fn drop(&mut self) {
        unsafe { ty_host_unregister(self.host) };
    }
}

// SAFETY: the registered range is immutable host memory for as long as the
// mapping lives; the GPU reads it through the same physical pages.
unsafe impl Send for MappedHost {}
unsafe impl Sync for MappedHost {}

/// Pinned host buffer, mapped into the GPU address space (staging for the
/// n-gram rows we read out of the page cache).
pub struct PinnedBuf {
    host: *mut c_void,
    device: *mut c_void,
    bytes: usize,
}

impl PinnedBuf {
    pub fn new(bytes: usize) -> CudaResult<Self> {
        let mut host = std::ptr::null_mut();
        let rc = memledger::pinned_malloc(&mut host, bytes);
        if rc != 0 {
            return Err(rc);
        }
        let mut device = std::ptr::null_mut();
        let rc = unsafe { ty_host_device_ptr(&mut device, host) };
        if rc != 0 {
            memledger::pinned_free(host);
            return Err(rc);
        }
        Ok(Self {
            host,
            device,
            bytes,
        })
    }
    pub fn host_ptr(&self) -> *mut c_void {
        self.host
    }
    pub fn device_ptr(&self) -> *mut c_void {
        self.device
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    /// # Safety
    /// `len` must not exceed the buffer size.
    pub unsafe fn host_slice_mut<T: Copy>(&mut self, len: usize) -> &mut [T] {
        assert!(len * std::mem::size_of::<T>() <= self.bytes);
        std::slice::from_raw_parts_mut(self.host as *mut T, len)
    }
}

impl Drop for PinnedBuf {
    fn drop(&mut self) {
        memledger::pinned_free(self.host);
    }
}

// SAFETY: same reasoning as DeviceBuf — pinned host memory is a process-wide
// handle, and `host_slice_mut` is `&mut`, so Rust still forbids concurrent
// mutable access.
unsafe impl Send for PinnedBuf {}
unsafe impl Sync for PinnedBuf {}

pub fn memcpy_async(
    dst: *mut c_void,
    src: *const c_void,
    bytes: usize,
    kind: i32,
    s: &Stream,
) -> CudaResult<()> {
    let rc = unsafe { ty_memcpy_async(dst, src, bytes, kind, s.as_ptr()) };
    if rc != 0 {
        return Err(rc);
    }
    Ok(())
}

/// Raw device -> host copy of an arbitrary range (used by the capture hooks).
///
/// # Safety
/// `src` must point at `bytes` readable device bytes and `dst` at that much
/// writable host memory.
pub unsafe fn device_to_host(dst: *mut c_void, src: *const c_void, bytes: usize) -> i32 {
    ty_device_to_host(dst, src, bytes)
}

/// Zero (or fill) a device range. Used to reset one sequence slot's state
/// without touching the others.
pub fn memset(dst: *mut c_void, value: i32, bytes: usize) -> CudaResult<()> {
    let rc = unsafe { ty_memset(dst, value, bytes) };
    if rc != 0 {
        return Err(rc);
    }
    Ok(())
}

/// [`memset`] queued on `s` instead of the legacy default stream: use it when the range is
/// consumed on a non-blocking stream, which does not order against the legacy one.
pub fn memset_async(dst: *mut c_void, value: i32, bytes: usize, s: &Stream) -> CudaResult<()> {
    let rc = unsafe { ty_memset_async(dst, value, bytes, s.as_ptr()) };
    if rc != 0 {
        return Err(rc);
    }
    Ok(())
}

/// Sum `n` floats on the device; used for bandwidth probes.
pub fn sum_f32(x: *const f32, out: *mut f32, n: usize, s: &Stream) -> CudaResult<()> {
    let rc = unsafe { ty_sum_f32(x, out, n, s.as_ptr()) };
    if rc != 0 {
        return Err(rc);
    }
    Ok(())
}

// ---- cuBLASLt autotune picks (host only) -------------------------------

/// How many cuBLASLt picks this process holds, in order (0 when tuning is
/// off).  Loads the pins and the pick cache as the first tuned GEMM would.
pub fn lt_pick_count() -> usize {
    lt::ensure_pins();
    let n = unsafe { ty_lt_pick_count() };
    n.max(0) as usize
}

/// Append the picks `[start, ..)` as `[m, n, k, ws_mb, idx]` rows, in order:
/// the checked-in pins, then what no pin covers.
pub fn lt_picks(start: usize, out: &mut Vec<[i32; 5]>) {
    lt::ensure_pins();
    const CHUNK: usize = 4096;
    let mut buf = vec![0i32; CHUNK * 5];
    let mut at = start;
    while at <= c_int::MAX as usize {
        let got = unsafe { ty_lt_picks(at as c_int, buf.as_mut_ptr(), CHUNK as c_int) };
        if got <= 0 {
            break;
        }
        let got = got as usize;
        #[allow(clippy::chunks_exact_to_as_chunks)]
        for row in buf[..got * 5].chunks_exact(5) {
            out.push([row[0], row[1], row[2], row[3], row[4]]);
        }
        at += got;
        if got < CHUNK {
            break;
        }
    }
}

// ---- bf16 helpers (host side) -------------------------------------------

/// bf16 -> f32 (bf16 is the top 16 bits of an f32).
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// f32 -> bf16, round-to-nearest-even.  Every NaN gives a quiet NaN with the input's sign
/// and top payload bits (bit 6 of the bf16 set); nothing can wrap: the largest non-NaN
/// input, -inf (0xff80_0000), plus the bias stays below 2^32.
pub fn f32_to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    if v.is_nan() {
        return ((b >> 16) | 0x40) as u16;
    }
    let rounding_bias = 0x7fff + ((b >> 16) & 1);
    (b.wrapping_add(rounding_bias) >> 16) as u16
}

#[cfg(test)]
mod bf16_tie_tests {
    //! Round-to-nearest-even at the f32/bf16 tie, the specials, and every NaN (#187).
    use super::{bf16_to_f32, f32_to_bf16};

    #[test]
    fn nan_inputs_stay_nan_with_their_sign() {
        for pos in [0x7f80_0001u32, 0x7fbf_ffff, 0x7fc0_0000, 0x7fc0_8001, 0x7fff_8000, 0x7fff_ffff] {
            for b in [pos, pos | 0x8000_0000] {
                let out = f32_to_bf16(f32::from_bits(b));
                assert!(bf16_to_f32(out).is_nan(), "{b:#010x} -> {out:#06x}");
                assert_eq!(out >> 15, (b >> 31) as u16, "{b:#010x} -> {out:#06x}: sign");
                assert_ne!(out & 0x0040, 0, "{b:#010x} -> {out:#06x}: not quiet");
            }
        }
        assert_eq!(f32_to_bf16(f32::from_bits(0x7f80_0001)), 0x7fc0);
        assert_eq!(f32_to_bf16(f32::from_bits(0xffff_ffff)), 0xffff);
    }

    #[test]
    fn largest_finite_rounds_to_inf() {
        assert_eq!(f32_to_bf16(f32::MAX), 0x7f80);
        assert_eq!(f32_to_bf16(-f32::MAX), 0xff80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x7f7f_7fff)), 0x7f7f);
    }

    #[test]
    fn finite_inputs_match_the_wide_formula() {
        let mut n = 0;
        for hi in 0..=0xffffu32 {
            for lo in [0x0000u32, 0x0001, 0x7fff, 0x8000, 0x8001, 0xffff] {
                let b = hi << 16 | lo;
                let x = f32::from_bits(b);
                if x.is_nan() {
                    continue;
                }
                let wide = ((b as u64 + 0x7fff + ((b as u64 >> 16) & 1)) >> 16) as u16;
                assert_eq!(f32_to_bf16(x), wide, "{b:#010x}");
                n += 1;
            }
        }
        assert_eq!(n, 391_682);
    }

    #[test]
    fn ties_round_to_even_at_both_parities() {
        // upper half even: a tie stays; one ulp above rounds up, below stays
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_7fff)), 0x3f80);
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f80_8001)), 0x3f81);
        // upper half odd: a tie rounds up
        assert_eq!(f32_to_bf16(f32::from_bits(0x3f81_8000)), 0x3f82);
        // negative values follow the same bit-pattern rule
        assert_eq!(f32_to_bf16(f32::from_bits(0xbf80_8000)), 0xbf80);
        assert_eq!(f32_to_bf16(f32::from_bits(0xbf81_8000)), 0xbf82);
    }

    #[test]
    fn exact_values_signs_and_specials() {
        assert_eq!(f32_to_bf16(1.0), 0x3f80);
        assert_eq!(f32_to_bf16(-1.0), 0xbf80);
        assert_eq!(f32_to_bf16(0.0), 0x0000);
        assert_eq!(f32_to_bf16(-0.0), 0x8000);
        // a subnormal and its tie at both parities
        assert_eq!(f32_to_bf16(f32::from_bits(0x0001_0000)), 0x0001);
        assert_eq!(f32_to_bf16(f32::from_bits(0x0000_8000)), 0x0000);
        assert_eq!(f32_to_bf16(f32::from_bits(0x0001_8000)), 0x0002);
        assert_eq!(f32_to_bf16(f32::INFINITY), 0x7f80);
        assert_eq!(f32_to_bf16(f32::NEG_INFINITY), 0xff80);
        assert_eq!(f32_to_bf16(f32::NAN), 0x7fc0);
    }

    #[test]
    fn bf16_roundtrip_is_the_rounded_value() {
        for bits in [0x3f80_0000u32, 0x3f80_8000, 0x3f81_8000, 0xbf80_8000, 0x0001_0000, 0x7f00_0000] {
            let x = f32::from_bits(bits);
            assert_eq!(bf16_to_f32(f32_to_bf16(x)).to_bits(), f32::from_bits((f32_to_bf16(x) as u32) << 16).to_bits());
        }
    }
}

#[cfg(test)]
mod lt_bufspec_tests {
    //! CPU only: the Lt workspace's request row.
    use super::*;

    /// One byte row, consumed in order and converted back to whole MiB.
    #[test]
    fn bufspec_lt_workspace_row() {
        for mb in [32usize, 64] {
            let ctx = format!("mb={mb}");
            let table = Lt::specs(mb).unwrap_or_else(|| panic!("{ctx}: no row"));
            table.validate().unwrap_or_else(|e| panic!("{ctx}: {e}"));
            assert_eq!(table.rows().len(), 1, "{ctx}");
            assert_eq!(table.rows()[0].key(), ("workspace", None), "{ctx}");
            assert_eq!(table.rows()[0].spec.bytes, mb << 20, "{ctx}");
            let mut cur = table.cursor().unwrap();
            let bytes = cur.next_device("workspace", None).unwrap();
            assert_eq!(bytes / (1 << 20), mb, "{ctx}");
            cur.finish().unwrap();
        }
        // an absurd workspace has no row at all
        assert!(Lt::specs(usize::MAX).is_none());
    }
}
