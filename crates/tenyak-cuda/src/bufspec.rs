//! Ordered buffer layout tables: every allocation an owner makes, described as
//! arithmetic, and consumed by the allocator itself.
//!
//! A [`BufRow`] is one request: a [`BufSpec`] (name, bytes, and the root it
//! aliases, if any), the [`BufBacking`] it is made of, and the instance
//! `index` that tells repeated names apart (a layer, a slot, a visit, a
//! tensor id, a mapping ordinal).  Rows are scoped to **one owner instance
//! and one operation**, and are unique by `(spec.name, index)`.
//!
//! An owner builds its rows in request order ([`BufTable`]), and allocates
//! through a [`BufCursor`] that consumes them in that order: the row's bytes
//! are what is allocated, so the table and the allocation cannot drift.
//! Nothing here queries the device, reads a pointer or looks at the
//! environment.
//!
//! An alias row (a view made with `DeviceBuf::borrowed`) carries the view's
//! length and its root's backing, and contributes nothing to a total: the
//! root's bytes already count.  It must name a root that comes earlier in the
//! same table, with the same index or none, and fit inside it.
//!
//! After allocating, an owner checks the live buffers against the table
//! ([`check_drift`]): the keys in order, the lengths, the ownership and, for
//! a view, that its pointer really is the root's base plus an in-bounds
//! offset.

use std::fmt;
use std::os::raw::c_void;

use crate::{DeviceBuf, PinnedBuf, VmmRange};

/// One buffer: its name, its bytes, and the root it is a view of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufSpec {
    pub name: &'static str,
    pub bytes: usize,
    pub alias_of: Option<&'static str>,
}

/// What a buffer's bytes are made of.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BufBacking {
    /// Device memory the owner allocates (`DeviceBuf::new`).
    Device,
    /// Page-locked host memory, mapped into the device address space
    /// (`PinnedBuf::new`): host staging, not device payload.
    Pinned,
    /// Address space reserved but not backed (`VmmRange::reserve`): virtual
    /// capacity, no memory.
    Reserve,
    /// Physical memory committed inside a reservation (`VmmRange::map`).
    Map,
    /// Memory that already lives in another process (`IpcImport::open`).
    External,
}

impl BufBacking {
    /// The backing's name, for messages.
    pub const fn name(self) -> &'static str {
        match self {
            BufBacking::Device => "device",
            BufBacking::Pinned => "pinned",
            BufBacking::Reserve => "reserve",
            BufBacking::Map => "map",
            BufBacking::External => "external",
        }
    }
}

/// One request: a [`BufSpec`], what backs it, and which instance it is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufRow {
    pub spec: BufSpec,
    pub backing: BufBacking,
    /// The instance within the scope: `None` for a singleton, `Some(i)` for a
    /// layer, a slot, a visit, an item, a flattened checkpoint or slot, a
    /// tensor id or a mapping ordinal.
    pub index: Option<usize>,
}

impl BufRow {
    /// A root of `bytes` with no instance index.
    pub const fn root(name: &'static str, backing: BufBacking, bytes: usize) -> Self {
        Self { spec: BufSpec { name, bytes, alias_of: None }, backing, index: None }
    }

    /// A root of `bytes` for instance `index`.
    pub const fn root_at(name: &'static str, backing: BufBacking, index: usize, bytes: usize) -> Self {
        Self { spec: BufSpec { name, bytes, alias_of: None }, backing, index: Some(index) }
    }

    /// A device allocation.
    pub const fn device(name: &'static str, bytes: usize) -> Self {
        Self::root(name, BufBacking::Device, bytes)
    }

    /// A device allocation for instance `index`.
    pub const fn device_at(name: &'static str, index: usize, bytes: usize) -> Self {
        Self::root_at(name, BufBacking::Device, index, bytes)
    }

    /// Page-locked host staging.
    pub const fn pinned(name: &'static str, bytes: usize) -> Self {
        Self::root(name, BufBacking::Pinned, bytes)
    }

    /// Page-locked host staging for instance `index`.
    pub const fn pinned_at(name: &'static str, index: usize, bytes: usize) -> Self {
        Self::root_at(name, BufBacking::Pinned, index, bytes)
    }

    /// Reserved address space (no memory until it is mapped).
    pub const fn reserve(name: &'static str, bytes: usize) -> Self {
        Self::root(name, BufBacking::Reserve, bytes)
    }

    /// Reserved address space for instance `index`.
    pub const fn reserve_at(name: &'static str, index: usize, bytes: usize) -> Self {
        Self::root_at(name, BufBacking::Reserve, index, bytes)
    }

    /// Physical memory committed inside a reservation, for mapping `index`.
    pub const fn map_at(name: &'static str, index: usize, bytes: usize) -> Self {
        Self::root_at(name, BufBacking::Map, index, bytes)
    }

    /// Memory that already lives in another process.
    pub const fn external(name: &'static str, bytes: usize) -> Self {
        Self::root(name, BufBacking::External, bytes)
    }

    /// A view of `root` (an earlier row with the same index or none), `bytes`
    /// long.  It takes the root's backing when the table is validated.
    pub const fn alias(name: &'static str, backing: BufBacking, root: &'static str, bytes: usize) -> Self {
        Self { spec: BufSpec { name, bytes, alias_of: Some(root) }, backing, index: None }
    }

    /// [`BufRow::alias`] for instance `index`.
    pub const fn alias_at(
        name: &'static str,
        backing: BufBacking,
        index: usize,
        root: &'static str,
        bytes: usize,
    ) -> Self {
        Self { spec: BufSpec { name, bytes, alias_of: Some(root) }, backing, index: Some(index) }
    }

    /// The row's key within its scope.
    pub const fn key(&self) -> (&'static str, Option<usize>) {
        (self.spec.name, self.index)
    }

    pub const fn is_alias(&self) -> bool {
        self.spec.alias_of.is_some()
    }

    fn label(&self) -> String {
        match self.index {
            Some(i) => format!("{}[{i}]", self.spec.name),
            None => self.spec.name.to_string(),
        }
    }
}

/// What is wrong with a table, a cursor step or a live buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BufSpecError {
    /// The owner (or operation) the rows belong to.
    pub owner: &'static str,
    /// The key the error is about, when there is one.
    pub key: Option<(&'static str, Option<usize>)>,
    pub message: String,
}

impl BufSpecError {
    fn new(owner: &'static str, key: Option<(&'static str, Option<usize>)>, message: impl Into<String>) -> Self {
        Self { owner, key, message: message.into() }
    }
}

impl fmt::Display for BufSpecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: ", self.owner)?;
        match self.key {
            Some((name, Some(i))) => write!(f, "{name}[{i}]: ")?,
            Some((name, None)) => write!(f, "{name}: ")?,
            None => {}
        }
        f.write_str(&self.message)
    }
}

impl std::error::Error for BufSpecError {}

/// A cursor step that could not allocate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum BufAllocError {
    /// The table did not have the row the step expected.
    Spec(BufSpecError),
    /// The driver refused the row's allocation.
    Cuda { row: BufRow, code: i32 },
}

impl fmt::Display for BufAllocError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BufAllocError::Spec(e) => write!(f, "{e}"),
            BufAllocError::Cuda { row, code } => {
                write!(f, "alloc {} ({} bytes): {code}", row.label(), row.spec.bytes)
            }
        }
    }
}

impl std::error::Error for BufAllocError {}

/// An ordered table of requests: one owner instance, one operation.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BufTable {
    owner: &'static str,
    rows: Vec<BufRow>,
}

impl BufTable {
    /// An empty table for `owner`.
    pub fn new(owner: &'static str) -> Self {
        Self { owner, rows: Vec::new() }
    }

    /// A table of `rows`, in request order.
    pub fn from_rows(owner: &'static str, rows: impl IntoIterator<Item = BufRow>) -> Self {
        Self { owner, rows: rows.into_iter().collect() }
    }

    /// A table of a fixed array of rows.
    pub fn from_array<const N: usize>(owner: &'static str, rows: [BufRow; N]) -> Self {
        Self::from_rows(owner, rows)
    }

    /// The owner (or operation) these rows belong to.
    pub fn owner(&self) -> &'static str {
        self.owner
    }

    pub fn push(&mut self, row: BufRow) {
        self.rows.push(row);
    }

    pub fn rows(&self) -> &[BufRow] {
        &self.rows
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// `Err` unless the rows are well formed: keys unique, every alias
    /// resolving to exactly one earlier root of the same backing that is at
    /// least as large, no alias of an alias.
    pub fn validate(&self) -> Result<(), BufSpecError> {
        let owner = self.owner;
        for (at, row) in self.rows.iter().enumerate() {
            for other in &self.rows[..at] {
                if other.key() == row.key() {
                    return Err(BufSpecError::new(
                        owner,
                        Some(row.key()),
                        format!("duplicate key ({} is already requested)", row.label()),
                    ));
                }
            }
            let Some(root_name) = row.spec.alias_of else { continue };
            // `(alias_name, None)` and `(alias_name, index)` are one candidate
            // when the view has no index of its own
            let mut found: Option<&BufRow> = None;
            for cand in self.rows[..at].iter().filter(|r| r.spec.name == root_name) {
                if cand.index.is_some() && cand.index != row.index {
                    continue;
                }
                if found.is_some() {
                    return Err(BufSpecError::new(
                        owner,
                        Some(row.key()),
                        format!("ambiguous alias target {root_name}"),
                    ));
                }
                found = Some(cand);
            }
            let Some(root) = found else {
                return Err(BufSpecError::new(
                    owner,
                    Some(row.key()),
                    format!("alias target {root_name} is not an earlier root"),
                ));
            };
            if root.is_alias() {
                return Err(BufSpecError::new(
                    owner,
                    Some(row.key()),
                    format!("alias target {root_name} is itself a view"),
                ));
            }
            if root.backing != row.backing {
                return Err(BufSpecError::new(
                    owner,
                    Some(row.key()),
                    format!(
                        "alias backing {:?} is not the root's {:?}",
                        row.backing, root.backing
                    ),
                ));
            }
            if row.spec.bytes > root.spec.bytes {
                return Err(BufSpecError::new(
                    owner,
                    Some(row.key()),
                    format!(
                        "alias of {} bytes does not fit its {}-byte root {root_name}",
                        row.spec.bytes, root.spec.bytes
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Checked sum of the roots made of `backing` (views contribute nothing).
    pub fn total(&self, backing: BufBacking) -> Result<usize, BufSpecError> {
        self.total_of(|row| row.backing == backing)
    }

    /// Checked sum of the roots that are local committed payload: device
    /// allocations plus the mapped parts of a reservation.
    pub fn committed(&self) -> Result<usize, BufSpecError> {
        self.total_of(|row| matches!(row.backing, BufBacking::Device | BufBacking::Map))
    }

    fn total_of(&self, mut keep: impl FnMut(&BufRow) -> bool) -> Result<usize, BufSpecError> {
        let mut sum = 0usize;
        for row in self.rows.iter().filter(|r| !r.is_alias() && keep(r)) {
            sum = sum.checked_add(row.spec.bytes).ok_or_else(|| {
                BufSpecError::new(
                    self.owner,
                    Some(row.key()),
                    format!("the {} sum overflows usize at {}", row.backing.name(), row.label()),
                )
            })?;
        }
        Ok(sum)
    }

    /// A cursor over the rows, once the table is known to be well formed.
    pub fn cursor(&self) -> Result<BufCursor<'_>, BufSpecError> {
        self.validate()?;
        Ok(BufCursor { owner: self.owner, rows: &self.rows, pos: 0 })
    }
}

/// Consumes a table's rows in order, one per allocation.
pub struct BufCursor<'a> {
    owner: &'static str,
    rows: &'a [BufRow],
    pos: usize,
}

impl<'a> BufCursor<'a> {
    /// The next row, which must be the root `name` / `index` of `backing`.
    pub fn next_root(
        &mut self,
        name: &'static str,
        index: Option<usize>,
        backing: BufBacking,
    ) -> Result<&'a BufRow, BufSpecError> {
        let Some(row) = self.rows.get(self.pos) else {
            return Err(BufSpecError::new(
                self.owner,
                Some((name, index)),
                "the table has no row left for it",
            ));
        };
        if row.key() != (name, index) {
            return Err(BufSpecError::new(
                self.owner,
                Some((name, index)),
                format!("expected {}, found {}", key_label((name, index)), row.label()),
            ));
        }
        if row.is_alias() {
            return Err(BufSpecError::new(
                self.owner,
                Some((name, index)),
                "expected a root, found a view",
            ));
        }
        if row.backing != backing {
            return Err(BufSpecError::new(
                self.owner,
                Some((name, index)),
                format!("expected backing {backing:?}, found {:?}", row.backing),
            ));
        }
        self.pos += 1;
        Ok(row)
    }

    /// The next row's bytes: a device allocation.
    pub fn next_device(&mut self, name: &'static str, index: Option<usize>) -> Result<usize, BufSpecError> {
        Ok(self.next_root(name, index, BufBacking::Device)?.spec.bytes)
    }

    /// The next row's bytes: page-locked host staging.
    pub fn next_pinned(&mut self, name: &'static str, index: Option<usize>) -> Result<usize, BufSpecError> {
        Ok(self.next_root(name, index, BufBacking::Pinned)?.spec.bytes)
    }

    /// The next row's bytes: reserved address space.
    pub fn next_reserve(&mut self, name: &'static str, index: Option<usize>) -> Result<usize, BufSpecError> {
        Ok(self.next_root(name, index, BufBacking::Reserve)?.spec.bytes)
    }

    /// The next row's bytes: memory committed inside a reservation.
    pub fn next_map(&mut self, name: &'static str, index: Option<usize>) -> Result<usize, BufSpecError> {
        Ok(self.next_root(name, index, BufBacking::Map)?.spec.bytes)
    }

    /// The next row's bytes: memory that already lives in another process.
    pub fn next_external(&mut self, name: &'static str, index: Option<usize>) -> Result<usize, BufSpecError> {
        Ok(self.next_root(name, index, BufBacking::External)?.spec.bytes)
    }

    /// The next row: a view of an earlier root.  `root_bytes` is the root's
    /// length and `offset` where the view starts inside it; the view must fit.
    pub fn next_alias(
        &mut self,
        name: &'static str,
        index: Option<usize>,
        root_bytes: usize,
        offset: usize,
    ) -> Result<&'a BufRow, BufSpecError> {
        let Some(row) = self.rows.get(self.pos) else {
            return Err(BufSpecError::new(
                self.owner,
                Some((name, index)),
                "the table has no row left for it",
            ));
        };
        if row.key() != (name, index) {
            return Err(BufSpecError::new(
                self.owner,
                Some((name, index)),
                format!("expected {}, found {}", key_label((name, index)), row.label()),
            ));
        }
        let Some(root_name) = row.spec.alias_of else {
            return Err(BufSpecError::new(
                self.owner,
                Some((name, index)),
                "expected a view, found a root",
            ));
        };
        // the root must be one this cursor already handed out
        let root = self.rows[..self.pos]
            .iter()
            .find(|r| r.spec.name == root_name && (r.index.is_none() || r.index == index) && !r.is_alias());
        let Some(root) = root else {
            return Err(BufSpecError::new(
                self.owner,
                Some((name, index)),
                format!("alias target {root_name} was not allocated before it"),
            ));
        };
        if root.backing != row.backing {
            return Err(BufSpecError::new(
                self.owner,
                Some((name, index)),
                format!("alias backing {:?} is not the root's {:?}", row.backing, root.backing),
            ));
        }
        let end = offset.checked_add(row.spec.bytes).ok_or_else(|| {
            BufSpecError::new(self.owner, Some((name, index)), "offset + bytes overflows usize")
        })?;
        if end > root_bytes {
            return Err(BufSpecError::new(
                self.owner,
                Some((name, index)),
                format!(
                    "view of {} bytes at offset {offset} does not fit its {root_bytes}-byte root {root_name}",
                    row.spec.bytes
                ),
            ));
        }
        self.pos += 1;
        Ok(row)
    }

    /// Consume the next device root row and allocate it.
    pub fn alloc_device(&mut self, name: &'static str, index: Option<usize>) -> Result<DeviceBuf, BufAllocError> {
        let row = *self.next_root(name, index, BufBacking::Device).map_err(BufAllocError::Spec)?;
        DeviceBuf::new(row.spec.bytes).map_err(|code| BufAllocError::Cuda { row, code })
    }

    /// Consume the next page-locked staging row and allocate it.
    pub fn alloc_pinned(&mut self, name: &'static str, index: Option<usize>) -> Result<PinnedBuf, BufAllocError> {
        let row = *self.next_root(name, index, BufBacking::Pinned).map_err(BufAllocError::Spec)?;
        PinnedBuf::new(row.spec.bytes).map_err(|code| BufAllocError::Cuda { row, code })
    }

    /// Consume the next reservation row and reserve it.  The range must come
    /// back exactly as long as the row says.
    pub fn alloc_reserve(&mut self, name: &'static str, index: Option<usize>) -> Result<VmmRange, BufAllocError> {
        let row = *self.next_root(name, index, BufBacking::Reserve).map_err(BufAllocError::Spec)?;
        let range = VmmRange::reserve(row.spec.bytes).map_err(|code| BufAllocError::Cuda { row, code })?;
        if range.bytes() != row.spec.bytes {
            return Err(BufAllocError::Spec(BufSpecError::new(
                self.owner,
                Some(row.key()),
                format!(
                    "expected a {} byte reservation, the driver rounded it to {}",
                    row.spec.bytes,
                    range.bytes()
                ),
            )));
        }
        Ok(range)
    }

    /// Consume the next view row and borrow it from `root` at `offset`.
    ///
    /// # Safety
    /// `root` must own at least `offset + bytes` of device memory that
    /// outlives the view.
    pub unsafe fn borrow(
        &mut self,
        name: &'static str,
        index: Option<usize>,
        root: &DeviceBuf,
        offset: usize,
    ) -> Result<DeviceBuf, BufAllocError> {
        let row = *self
            .next_alias(name, index, root.bytes(), offset)
            .map_err(BufAllocError::Spec)?;
        let ptr = unsafe { (root.as_ptr() as *mut u8).add(offset) } as *mut c_void;
        Ok(unsafe { DeviceBuf::borrowed(ptr, row.spec.bytes) })
    }

    /// How many rows have been consumed.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// `Err` unless every row was consumed.
    pub fn finish(self) -> Result<(), BufSpecError> {
        match self.rows.get(self.pos) {
            None => Ok(()),
            Some(row) => Err(BufSpecError::new(
                self.owner,
                Some(row.key()),
                format!("{} rows were left unallocated (first: {})", self.rows.len() - self.pos, row.label()),
            )),
        }
    }
}

fn key_label(key: (&'static str, Option<usize>)) -> String {
    match key.1 {
        Some(i) => format!("{}[{i}]", key.0),
        None => key.0.to_string(),
    }
}

/// A live buffer, as its owner sees it after allocating.
#[derive(Clone, Copy, Debug)]
pub struct BufObservation {
    pub name: &'static str,
    pub index: Option<usize>,
    pub backing: BufBacking,
    /// The buffer's length.
    pub bytes: usize,
    /// Whether dropping it frees the memory (a view does not).
    pub owned: bool,
    /// Its base pointer.
    pub base: *mut c_void,
    /// For a view: the key of the root it points into.
    pub root: Option<(&'static str, Option<usize>)>,
}

impl BufObservation {
    /// An owned allocation.
    pub fn root(
        name: &'static str,
        index: Option<usize>,
        backing: BufBacking,
        bytes: usize,
        base: *mut c_void,
    ) -> Self {
        Self { name, index, backing, bytes, owned: true, base, root: None }
    }

    /// A view of `root` at `base`.
    pub fn view(
        name: &'static str,
        index: Option<usize>,
        backing: BufBacking,
        bytes: usize,
        base: *mut c_void,
        root: (&'static str, Option<usize>),
    ) -> Self {
        Self { name, index, backing, bytes, owned: false, base, root: Some(root) }
    }

    fn key(&self) -> (&'static str, Option<usize>) {
        (self.name, self.index)
    }

    fn label(&self) -> String {
        key_label(self.key())
    }
}

/// A live buffer as its owner sees it, with everything the owner knows:
/// the backing, the length, the base, whether dropping it frees the bytes and
/// — for a view — the key of the root it points into.
pub fn observe(
    name: &'static str,
    index: Option<usize>,
    backing: BufBacking,
    bytes: usize,
    base: *mut c_void,
    owned: bool,
    root: Option<(&'static str, Option<usize>)>,
) -> BufObservation {
    BufObservation { name, index, backing, bytes, owned, base, root }
}

/// [`observe`] for a `DeviceBuf`: the ownership comes from the buffer itself
/// (`is_owned`), never from the table it was allocated from, so a buffer that
/// should have been a view cannot hide behind the expected spec.
pub fn observe_device(
    name: &'static str,
    index: Option<usize>,
    buf: &DeviceBuf,
    root: Option<(&'static str, Option<usize>)>,
) -> BufObservation {
    observe(name, index, BufBacking::Device, buf.bytes(), buf.as_ptr(), buf.is_owned(), root)
}

/// Check live buffers against the table they were allocated from: the same
/// keys in the same order, the same lengths, the same backing, roots owned
/// and views not, and every view really inside its root.
pub fn check_drift(
    owner: &'static str,
    expected: &[BufRow],
    observed: &[BufObservation],
) -> Result<(), BufSpecError> {
    BufTable::from_rows(owner, expected.iter().copied()).validate()?;
    if expected.len() != observed.len() {
        let extra = expected.len().max(observed.len()) - expected.len().min(observed.len());
        let key = match (expected.get(observed.len()), observed.get(expected.len())) {
            (Some(row), _) => Some(row.key()),
            (None, Some(obs)) => Some(obs.key()),
            (None, None) => None,
        };
        return Err(BufSpecError::new(
            owner,
            key,
            format!(
                "the table has {} rows, the allocation has {} ({extra} unaccounted for)",
                expected.len(),
                observed.len()
            ),
        ));
    }
    for (at, (row, obs)) in expected.iter().zip(observed).enumerate() {
        if row.key() != obs.key() {
            return Err(BufSpecError::new(
                owner,
                Some(row.key()),
                format!("expected {}, found {}", row.label(), obs.label()),
            ));
        }
        if row.spec.bytes != obs.bytes {
            return Err(BufSpecError::new(
                owner,
                Some(row.key()),
                format!("expected {} bytes, allocated {}", row.spec.bytes, obs.bytes),
            ));
        }
        if row.backing != obs.backing {
            return Err(BufSpecError::new(
                owner,
                Some(row.key()),
                format!("expected backing {:?}, allocated {:?}", row.backing, obs.backing),
            ));
        }
        match (row.spec.alias_of, obs.root) {
            (None, None) => {
                if !obs.owned {
                    return Err(BufSpecError::new(
                        owner,
                        Some(row.key()),
                        "expected an owned allocation, found a view",
                    ));
                }
            }
            (Some(root_name), Some(root_key)) => {
                if obs.owned {
                    return Err(BufSpecError::new(
                        owner,
                        Some(row.key()),
                        "expected a view, found an owned allocation",
                    ));
                }
                if root_key.0 != root_name || (root_key.1.is_some() && root_key.1 != row.index) {
                    return Err(BufSpecError::new(
                        owner,
                        Some(row.key()),
                        format!(
                            "expected a view of {}, found one of {}",
                            root_name,
                            key_label(root_key)
                        ),
                    ));
                }
                let roots: Vec<&BufObservation> = observed[..at]
                    .iter()
                    .filter(|o| o.name == root_name && (o.index.is_none() || o.index == row.index))
                    .collect();
                let [root] = roots.as_slice() else {
                    return Err(BufSpecError::new(
                        owner,
                        Some(row.key()),
                        format!("the view's root {root_name} is not an earlier allocation"),
                    ));
                };
                if !root.owned {
                    return Err(BufSpecError::new(
                        owner,
                        Some(row.key()),
                        format!("the view's root {root_name} is itself a view"),
                    ));
                }
                let (base, view) = (root.base as usize, obs.base as usize);
                if view < base {
                    return Err(BufSpecError::new(
                        owner,
                        Some(row.key()),
                        format!("the view starts before its root {root_name}"),
                    ));
                }
                let end = view
                    .checked_sub(base)
                    .and_then(|off| off.checked_add(obs.bytes))
                    .ok_or_else(|| {
                        BufSpecError::new(owner, Some(row.key()), "the view's offset overflows usize")
                    })?;
                if end > root.bytes {
                    return Err(BufSpecError::new(
                        owner,
                        Some(row.key()),
                        format!(
                            "the view runs {} bytes past its {}-byte root {root_name}",
                            end.saturating_sub(root.bytes),
                            root.bytes
                        ),
                    ));
                }
            }
            (Some(root_name), None) => {
                return Err(BufSpecError::new(
                    owner,
                    Some(row.key()),
                    format!("expected a view of {root_name}, found an owned allocation"),
                ));
            }
            (None, Some(root_key)) => {
                return Err(BufSpecError::new(
                    owner,
                    Some(row.key()),
                    format!("expected an owned allocation, found a view of {}", key_label(root_key)),
                ));
            }
        }
    }
    crate::memledger::bind(owner, observed.iter().filter(|o| o.owned).map(|o| o.base));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows() -> Vec<BufRow> {
        vec![
            BufRow::device("hidden", 64),
            BufRow::device("ple_key", 128),
            BufRow::alias("ple_conv_out", BufBacking::Device, "ple_key", 128),
            BufRow::device_at("kv_k", 0, 32),
            BufRow::device_at("kv_k", 1, 32),
            BufRow::pinned("staging", 4096),
            BufRow::reserve("pool", 8192),
            BufRow::map_at("pool", 0, 2048),
            BufRow::external("holder_arena", 1024),
            BufRow::alias_at("tensor", BufBacking::External, 7, "holder_arena", 256),
        ]
    }

    fn observed() -> Vec<BufObservation> {
        let base = 0x1000 as *mut c_void;
        let at = |n: usize| unsafe { (base as *mut u8).add(n) } as *mut c_void;
        vec![
            BufObservation::root("hidden", None, BufBacking::Device, 64, at(0)),
            BufObservation::root("ple_key", None, BufBacking::Device, 128, at(64)),
            BufObservation::view("ple_conv_out", None, BufBacking::Device, 128, at(64), ("ple_key", None)),
            BufObservation::root("kv_k", Some(0), BufBacking::Device, 32, at(192)),
            BufObservation::root("kv_k", Some(1), BufBacking::Device, 32, at(224)),
            BufObservation::root("staging", None, BufBacking::Pinned, 4096, at(256)),
            BufObservation::root("pool", None, BufBacking::Reserve, 8192, at(4352)),
            BufObservation::root("pool", Some(0), BufBacking::Map, 2048, at(4352)),
            BufObservation::root("holder_arena", None, BufBacking::External, 1024, at(12544)),
            BufObservation::view("tensor", Some(7), BufBacking::External, 256, at(12800), ("holder_arena", None)),
        ]
    }

    #[test]
    fn a_good_table_validates_and_sums_roots() {
        let t = BufTable::from_rows("owner", rows());
        t.validate().unwrap();
        // views contribute nothing
        assert_eq!(t.total(BufBacking::Device).unwrap(), 64 + 128 + 32 + 32);
        assert_eq!(t.total(BufBacking::Pinned).unwrap(), 4096);
        assert_eq!(t.total(BufBacking::Reserve).unwrap(), 8192);
        assert_eq!(t.total(BufBacking::Map).unwrap(), 2048);
        assert_eq!(t.total(BufBacking::External).unwrap(), 1024);
        // device plus live map is the local committed payload
        assert_eq!(t.committed().unwrap(), 64 + 128 + 32 + 32 + 2048);
    }

    #[test]
    fn a_cursor_consumes_rows_in_order() {
        let t = BufTable::from_rows("owner", rows());
        let mut c = t.cursor().unwrap();
        assert_eq!(c.next_device("hidden", None).unwrap(), 64);
        assert_eq!(c.next_device("ple_key", None).unwrap(), 128);
        assert_eq!(c.next_alias("ple_conv_out", None, 128, 0).unwrap().spec.bytes, 128);
        assert_eq!(c.next_device("kv_k", Some(0)).unwrap(), 32);
        assert_eq!(c.next_device("kv_k", Some(1)).unwrap(), 32);
        assert_eq!(c.next_pinned("staging", None).unwrap(), 4096);
        assert_eq!(c.next_reserve("pool", None).unwrap(), 8192);
        assert_eq!(c.next_map("pool", Some(0)).unwrap(), 2048);
        assert_eq!(c.next_external("holder_arena", None).unwrap(), 1024);
        assert_eq!(c.next_alias("tensor", Some(7), 1024, 256).unwrap().spec.bytes, 256);
        c.finish().unwrap();
    }

    #[test]
    fn a_cursor_rejects_missing_mismatched_and_leftover_rows() {
        let t = BufTable::from_rows("owner", rows());
        let mut c = t.cursor().unwrap();
        // wrong name
        let e = c.next_device("normed", None).unwrap_err();
        assert_eq!(e.owner, "owner");
        assert_eq!(e.key, Some(("normed", None)));
        // wrong backing
        assert!(c.next_pinned("hidden", None).is_err());
        // a view where a root is expected
        let mut c = t.cursor().unwrap();
        assert!(c.next_device("hidden", None).is_ok());
        assert!(c.next_device("ple_key", None).is_ok());
        assert!(c.next_device("ple_conv_out", None).is_err());
        // a root where a view is expected
        let mut c = t.cursor().unwrap();
        assert!(c.next_alias("hidden", None, 64, 0).is_err());
        // past the end
        let mut c = t.cursor().unwrap();
        for _ in 0..rows().len() {
            let _ = c.next_root("hidden", None, BufBacking::Device);
        }
        assert!(c.next_device("hidden", None).is_err());
        // leftover rows
        let mut c = t.cursor().unwrap();
        assert!(c.next_device("hidden", None).is_ok());
        let e = c.finish().unwrap_err();
        assert!(e.message.contains("left unallocated"), "{e}");
        // a view past its root
        let mut c = t.cursor().unwrap();
        c.next_device("hidden", None).unwrap();
        c.next_device("ple_key", None).unwrap();
        assert!(c.next_alias("ple_conv_out", None, 128, 1).is_err());
    }

    #[test]
    fn validation_rejects_duplicate_ambiguous_and_chained_aliases() {
        let dup = BufTable::from_rows("owner", [BufRow::device("a", 1), BufRow::device("a", 1)]);
        assert!(dup.validate().unwrap_err().message.contains("duplicate"));
        // the same name at two indices is fine
        BufTable::from_rows("owner", [BufRow::device_at("a", 0, 1), BufRow::device_at("a", 1, 1)])
            .validate()
            .unwrap();
        // two candidate roots
        let amb = BufTable::from_rows("owner", [
            BufRow::device("r", 16),
            BufRow::device_at("r", 3, 16),
            BufRow::alias_at("v", BufBacking::Device, 3, "r", 8),
        ]);
        assert!(amb.validate().unwrap_err().message.contains("ambiguous"));
        // forward, missing, chained, oversized and misbacked aliases
        let forward = BufTable::from_rows("owner", [
            BufRow::alias("v", BufBacking::Device, "r", 8),
            BufRow::device("r", 16),
        ]);
        assert!(forward.validate().is_err());
        let missing = BufTable::from_rows("owner", [BufRow::alias("v", BufBacking::Device, "r", 8)]);
        assert!(missing.validate().is_err());
        let chained = BufTable::from_rows("owner", [
            BufRow::device("r", 16),
            BufRow::alias("v", BufBacking::Device, "r", 8),
            BufRow::alias("w", BufBacking::Device, "v", 8),
        ]);
        assert!(chained.validate().unwrap_err().message.contains("itself a view"));
        let oversized = BufTable::from_rows("owner", [
            BufRow::device("r", 16),
            BufRow::alias("v", BufBacking::Device, "r", 17),
        ]);
        assert!(oversized.validate().is_err());
        let misbacked = BufTable::from_rows("owner", [
            BufRow::device("r", 16),
            BufRow::alias("v", BufBacking::Pinned, "r", 8),
        ]);
        assert!(misbacked.validate().is_err());
    }

    #[test]
    fn drift_is_reported_with_owner_key_and_bytes() {
        check_drift("owner", &rows(), &observed()).unwrap();
        // a longer view than the table says
        let mut o = observed();
        o[2].bytes = 129;
        let e = check_drift("owner", &rows(), &o).unwrap_err();
        assert_eq!(e.owner, "owner");
        assert_eq!(e.key, Some(("ple_conv_out", None)));
        assert!(e.message.contains("expected 128 bytes, allocated 129"), "{e}");
        // a view that does not start inside its root
        let mut o = observed();
        o[2].base = 0x2000 as *mut c_void;
        assert!(check_drift("owner", &rows(), &o).is_err());
        // a view bound to another root
        let mut o = observed();
        o[2].root = Some(("hidden", None));
        assert!(check_drift("owner", &rows(), &o).is_err());
        // an owned allocation where a view belongs, and the other way round
        let mut o = observed();
        o[2].owned = true;
        assert!(check_drift("owner", &rows(), &o).is_err());
        let mut o = observed();
        o[1].owned = false;
        assert!(check_drift("owner", &rows(), &o).is_err());
        // a missing and an extra buffer
        let mut o = observed();
        o.pop();
        assert!(check_drift("owner", &rows(), &o).is_err());
        let mut o = observed();
        o.push(BufObservation::root("extra", None, BufBacking::Device, 1, std::ptr::null_mut()));
        assert!(check_drift("owner", &rows(), &o).is_err());
    }

    #[test]
    fn sums_are_checked() {
        let t = BufTable::from_rows("owner", [BufRow::device("a", usize::MAX), BufRow::device("b", 1)]);
        assert!(t.total(BufBacking::Device).is_err());
    }
}
