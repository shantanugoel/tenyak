//! O_DIRECT file I/O, the pinned staging ring, and page-residency probing.

use std::collections::VecDeque;
use std::ffi::CString;
use std::os::raw::c_void;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::io::RawFd;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};

use tenyak_cuda::PinnedBuf;

use super::format::{decode_header, DecodedHeader};
use super::{HeaderErr, CHECKSUM_CHUNK, DIRECT_ALIGN, FORMAT_VERSION, MAGIC, V2_FINGERPRINT_END, V2_FINGERPRINT_OFF};

// ------------------------------------------------------------------ strict O_DIRECT I/O

pub(super) struct DirectFd(RawFd);

impl DirectFd {
    pub(super) fn open_write(path: &Path) -> Result<Self, String> {
        let c = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| format!("prefix disk: invalid path {:?}", path))?;
        let flags = libc::O_WRONLY | libc::O_CREAT | libc::O_TRUNC | libc::O_DIRECT;
        let fd = unsafe { libc::open(c.as_ptr(), flags, 0o644) };
        if fd < 0 {
            let err = std::io::Error::last_os_error();
            return Err(format!("prefix disk: open(O_WRONLY|O_DIRECT) {}: {err}", path.display()));
        }
        Ok(Self(fd))
    }

    fn open_read(path: &Path) -> Result<Self, std::io::Error> {
        let c = CString::new(path.as_os_str().as_bytes())
            .map_err(|_| std::io::Error::new(std::io::ErrorKind::InvalidInput, "invalid path"))?;
        let flags = libc::O_RDONLY | libc::O_DIRECT;
        let fd = unsafe { libc::open(c.as_ptr(), flags) };
        if fd < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(Self(fd))
    }

    pub(super) fn raw(&self) -> RawFd {
        self.0
    }

    fn file_len(&self) -> Result<u64, std::io::Error> {
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::fstat(self.0, &mut st) };
        if rc < 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(st.st_size.max(0) as u64)
    }

    pub(super) fn fdatasync(&self) -> Result<(), String> {
        let rc = unsafe { libc::fdatasync(self.0) };
        if rc < 0 {
            return Err(format!("prefix disk: fdatasync: {}", std::io::Error::last_os_error()));
        }
        Ok(())
    }

    pub(super) fn fsync(&self) -> Result<(), String> {
        let rc = unsafe { libc::fsync(self.0) };
        if rc < 0 {
            return Err(format!("prefix disk: fsync: {}", std::io::Error::last_os_error()));
        }
        Ok(())
    }
}

impl Drop for DirectFd {
    fn drop(&mut self) {
        unsafe { libc::close(self.0) };
    }
}

pub(super) fn check_direct_alignment(ptr: *const u8, len: usize, offset: u64) -> Result<(), String> {
    if !(ptr as usize).is_multiple_of(DIRECT_ALIGN) {
        return Err(format!(
            "prefix disk: O_DIRECT buffer {:p} is not {DIRECT_ALIGN}-byte aligned",
            ptr
        ));
    }
    if !len.is_multiple_of(DIRECT_ALIGN) {
        return Err(format!(
            "prefix disk: O_DIRECT length {len} is not a multiple of {DIRECT_ALIGN}"
        ));
    }
    if !(offset as usize).is_multiple_of(DIRECT_ALIGN) {
        return Err(format!(
            "prefix disk: O_DIRECT offset {offset} is not a multiple of {DIRECT_ALIGN}"
        ));
    }
    Ok(())
}

pub(super) fn pwrite_all_direct(fd: RawFd, buf: *const u8, len: usize, offset: u64) -> Result<(), String> {
    check_direct_alignment(buf, len, offset)?;
    let mut done = 0usize;
    while done < len {
        let n = unsafe {
            libc::pwrite(
                fd,
                buf.add(done) as *const c_void,
                len - done,
                (offset + done as u64) as libc::off_t,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(format!("prefix disk: pwrite(O_DIRECT) at {}: {err}", offset + done as u64));
        }
        if n == 0 {
            return Err("prefix disk: pwrite(O_DIRECT) returned 0".into());
        }
        done += n as usize;
    }
    Ok(())
}

pub(super) fn pread_all_direct(fd: RawFd, buf: *mut u8, len: usize, offset: u64) -> Result<(), String> {
    check_direct_alignment(buf as *const u8, len, offset)?;
    let mut done = 0usize;
    while done < len {
        let n = unsafe {
            libc::pread(
                fd,
                buf.add(done) as *mut c_void,
                len - done,
                (offset + done as u64) as libc::off_t,
            )
        };
        if n < 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::Interrupted {
                continue;
            }
            return Err(format!("prefix disk: pread(O_DIRECT) at {}: {err}", offset + done as u64));
        }
        if n == 0 {
            return Err(format!(
                "prefix disk: unexpected EOF reading {len} bytes at {offset} (got {done})"
            ));
        }
        done += n as usize;
    }
    Ok(())
}

// ------------------------------------------------------------------ pinned staging ring

pub(super) struct PinnedRing {
    slots: Vec<PinnedBuf>,
    slot_bytes: usize,
    free: Mutex<VecDeque<usize>>,
    cv: Condvar,
}

impl PinnedRing {
    /// The rows [`Self::new`] allocates, in allocation order: one aligned
    /// pinned staging slot per ring position.
    pub(super) fn specs(count: usize, slot_bytes: usize) -> tenyak_cuda::bufspec::BufTable {
        let rows: Vec<tenyak_cuda::bufspec::BufRow> = (0..count)
            .map(|i| tenyak_cuda::bufspec::BufRow::pinned_at("staging", i, slot_bytes))
            .collect();
        tenyak_cuda::bufspec::BufTable::from_rows("prefix disk ring", rows)
    }

    pub(super) fn new(count: usize, slot_bytes: usize) -> Result<Arc<Self>, String> {
        if !slot_bytes.is_multiple_of(DIRECT_ALIGN) || !slot_bytes.is_multiple_of(CHECKSUM_CHUNK) {
            return Err(format!("prefix disk: ring slot size {slot_bytes} must be aligned to {CHECKSUM_CHUNK}"));
        }
        let table = Self::specs(count, slot_bytes);
        let mut cur = table.cursor().map_err(|e| e.to_string())?;
        let mut slots = Vec::with_capacity(count);
        for i in 0..count {
            let buf = cur.alloc_pinned("staging", Some(i)).map_err(|e| match e {
                tenyak_cuda::bufspec::BufAllocError::Cuda { row, code } => format!(
                    "prefix disk: pinned staging slot {i} ({} B): cuda {code}",
                    row.spec.bytes
                ),
                other => other.to_string(),
            })?;
            if !(buf.host_ptr() as usize).is_multiple_of(DIRECT_ALIGN) {
                return Err(format!(
                    "prefix disk: pinned staging slot {i} ({:p}) is not {DIRECT_ALIGN}-byte aligned",
                    buf.host_ptr()
                ));
            }
            slots.push(buf);
        }
        cur.finish().map_err(|e| e.to_string())?;
        // the observations come from the live slots alone: a slot the table
        // does not know about is drift, not a truncated zip (a pinned buffer
        // always owns its bytes)
        let observed: Vec<tenyak_cuda::bufspec::BufObservation> = slots
            .iter()
            .enumerate()
            .map(|(i, buf)| {
                tenyak_cuda::bufspec::observe(
                    "staging",
                    Some(i),
                    tenyak_cuda::bufspec::BufBacking::Pinned,
                    buf.bytes(),
                    buf.host_ptr() as *mut std::os::raw::c_void,
                    true,
                    None,
                )
            })
            .collect();
        tenyak_cuda::bufspec::check_drift("prefix disk ring", table.rows(), &observed)
            .map_err(|e| e.to_string())?;
        Ok(Arc::new(Self {
            slots,
            slot_bytes,
            free: Mutex::new((0..count).collect()),
            cv: Condvar::new(),
        }))
    }

    pub(super) fn slot_bytes(&self) -> usize {
        self.slot_bytes
    }

    pub(super) fn try_acquire(self: &Arc<Self>) -> Option<RingGuard> {
        let mut free = self.free.lock().unwrap();
        free.pop_front().map(|idx| RingGuard { ring: self.clone(), idx })
    }

    pub(super) fn acquire(self: &Arc<Self>) -> RingGuard {
        let mut free = self.free.lock().unwrap();
        loop {
            if let Some(idx) = free.pop_front() {
                return RingGuard { ring: self.clone(), idx };
            }
            free = self.cv.wait(free).unwrap();
        }
    }
}

pub(super) struct RingGuard {
    ring: Arc<PinnedRing>,
    idx: usize,
}

impl RingGuard {
    pub(super) fn host_ptr(&self) -> *mut u8 {
        self.ring.slots[self.idx].host_ptr() as *mut u8
    }

    pub(super) fn as_slice(&self, len: usize) -> &[u8] {
        debug_assert!(len <= self.ring.slot_bytes);
        unsafe { std::slice::from_raw_parts(self.host_ptr() as *const u8, len) }
    }

    pub(super) fn as_slice_mut(&mut self, len: usize) -> &mut [u8] {
        debug_assert!(len <= self.ring.slot_bytes);
        unsafe { std::slice::from_raw_parts_mut(self.host_ptr(), len) }
    }
}

impl Drop for RingGuard {
    fn drop(&mut self) {
        let mut free = self.ring.free.lock().unwrap();
        free.push_back(self.idx);
        self.ring.cv.notify_one();
    }
}

/// Read and decode an entry header via `O_DIRECT` using `ring`.
pub(super) fn read_header_direct(path: &Path, ring: &Arc<PinnedRing>) -> Result<(DecodedHeader, DirectFd), HeaderErr> {
    let fd = DirectFd::open_read(path)
        .map_err(|e| HeaderErr::Corrupt(format!("prefix disk: open(O_RDONLY|O_DIRECT) {}: {e}", path.display())))?;
    let file_len = fd
        .file_len()
        .map_err(|e| HeaderErr::Corrupt(format!("prefix disk: fstat {}: {e}", path.display())))?;
    if file_len < DIRECT_ALIGN as u64 {
        return Err(HeaderErr::Corrupt(format!("prefix disk: truncated file {} ({file_len} B)", path.display())));
    }
    // Read the first 4 KiB page to learn `header_region_bytes`.
    let g = ring.acquire();
    pread_all_direct(fd.raw(), g.host_ptr(), DIRECT_ALIGN, 0).map_err(HeaderErr::Corrupt)?;
    let first = g.as_slice(DIRECT_ALIGN);
    if first[0..8] != MAGIC {
        return Err(HeaderErr::Corrupt("prefix disk: bad magic (torn or foreign file)".into()));
    }
    // The version before any further read: a layout that moved
    // `header_region_bytes` must be kept as newer, not deleted as corrupt.
    let ver = u32::from_le_bytes(first[8..12].try_into().unwrap());
    if ver == 0 {
        return Err(HeaderErr::Corrupt("prefix disk: format version 0".into()));
    }
    if ver < FORMAT_VERSION {
        let v2_model = (ver == 2).then(|| {
            let mut m = [0u8; 32];
            m.copy_from_slice(&first[V2_FINGERPRINT_OFF..V2_FINGERPRINT_END]);
            m
        });
        return Err(HeaderErr::Older { ver, v2_model, file_bytes: file_len });
    }
    if ver > FORMAT_VERSION {
        return Err(HeaderErr::Newer(ver));
    }
    let header_region_bytes = u64::from_le_bytes(first[16..24].try_into().unwrap());
    if header_region_bytes < DIRECT_ALIGN as u64
        || !(header_region_bytes as usize).is_multiple_of(DIRECT_ALIGN)
        || header_region_bytes > file_len
        || header_region_bytes > (256 << 20)
    {
        return Err(HeaderErr::Corrupt(format!("prefix disk: bogus header_region_bytes {header_region_bytes}")));
    }
    if header_region_bytes as usize <= DIRECT_ALIGN {
        let dec = decode_header(first, path.to_path_buf(), file_len)?;
        return Ok((dec, fd));
    }
    // Header spans multiple 4 KiB pages: read in ring-sized aligned chunks into a Vec.
    let total = header_region_bytes as usize;
    let mut full = Vec::with_capacity(total);
    full.extend_from_slice(first);
    let mut pos = DIRECT_ALIGN;
    while pos < total {
        let step = (total - pos).min(ring.slot_bytes());
        pread_all_direct(fd.raw(), g.host_ptr(), step, pos as u64).map_err(HeaderErr::Corrupt)?;
        full.extend_from_slice(g.as_slice(step));
        pos += step;
    }
    drop(g);
    let dec = decode_header(&full, path.to_path_buf(), file_len)?;
    Ok((dec, fd))
}

pub(super) fn entry_file_path(dir: &Path, uid: u64) -> PathBuf {
    dir.join(format!("entry-{uid:016x}.tpx"))
}

/// Count how many 4 KiB pages of `path` are currently resident in the OS page
/// cache via `mincore(2)` (verification helper: proves O_DIRECT writes and
/// reads leave 0 pages cached).
pub fn file_resident_pages(path: &Path) -> Result<(usize, usize), String> {
    let c = CString::new(path.as_os_str().as_bytes())
        .map_err(|_| format!("mincore: invalid path {}", path.display()))?;
    let fd = unsafe { libc::open(c.as_ptr(), libc::O_RDONLY) };
    if fd < 0 {
        return Err(format!("mincore: open {}: {}", path.display(), std::io::Error::last_os_error()));
    }
    let mut st: libc::stat = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::fstat(fd, &mut st) };
    if rc < 0 {
        unsafe { libc::close(fd) };
        return Err(format!("mincore: fstat: {}", std::io::Error::last_os_error()));
    }
    let len = st.st_size.max(0) as usize;
    if len == 0 {
        unsafe { libc::close(fd) };
        return Ok((0, 0));
    }
    let map = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_SHARED, fd, 0) };
    unsafe { libc::close(fd) };
    if map == libc::MAP_FAILED {
        return Err(format!("mincore: mmap: {}", std::io::Error::last_os_error()));
    }
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let npages = len.div_ceil(page);
    let mut vec = vec![0u8; npages];
    let rc = unsafe { libc::mincore(map, len, vec.as_mut_ptr()) };
    unsafe { libc::munmap(map, len) };
    if rc < 0 {
        return Err(format!("mincore: {}", std::io::Error::last_os_error()));
    }
    let resident = vec.iter().filter(|&&b| (b & 1) != 0).count();
    Ok((resident, npages))
}
