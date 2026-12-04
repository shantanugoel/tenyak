//! Weight store: `mmap`'d safetensors shards plus device residency.
//!
//! Tiers, per `docs/DESIGN.md` §3.1:
//!   * boot does nothing but `mmap` (and parse the tiny JSON headers), so the
//!     process is usable immediately;
//!   * a tensor is copied into device memory the first time it is needed, and
//!     a background warmer does the rest ahead of time;
//!   * the n-gram embedding table is **never** copied — it is 41 GB and each
//!     token touches 16 rows of 128 dims, so rows are gathered straight out of
//!     the page cache.
//!
//! We deliberately do not `cudaHostRegister` the shards: registration
//! page-locks the whole range, and shards mix expert weights with n-gram rows,
//! so registering would pin the very table we want the kernel to evict.

use std::collections::HashMap;
use std::fs::File;
use std::os::raw::c_void;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use memmap2::{Mmap, MmapOptions};
use tenyak_cuda::{DeviceBuf, Stream};

use crate::safetensors::{Dtype, ShardHeader};

#[derive(Debug)]
pub struct TensorInfo {
    pub id: usize,
    pub name: String,
    pub shard: usize,
    /// Absolute byte offset within the shard file.
    pub offset: usize,
    pub nbytes: usize,
    pub shape: Vec<usize>,
    pub dtype: Dtype,
}

impl TensorInfo {
    pub fn elems(&self) -> usize {
        self.shape.iter().product()
    }
    pub fn is_ngram(&self) -> bool {
        self.name.contains("ngram_embedding")
    }
    pub fn is_expert(&self) -> bool {
        self.name.contains(".experts.")
    }
}

pub struct Shard {
    pub path: PathBuf,
    pub mmap: Mmap,
    pub header: ShardHeader,
}

/// The sharded n-gram embedding table.
#[derive(Debug, Clone)]
pub struct NgramTable {
    /// Tensor ids of `shard_0 .. shard_{N-1}`, in order.
    pub tensor_ids: Vec<usize>,
    pub rows_per_shard: usize,
    pub total_rows: usize,
    pub dim: usize,
    pub row_bytes: usize,
}

impl NgramTable {
    /// (tensor id, byte offset inside that tensor) for a global row index.
    pub fn locate(&self, row: usize) -> (usize, usize) {
        let shard = row / self.rows_per_shard;
        let within = row % self.rows_per_shard;
        (self.tensor_ids[shard], within * self.row_bytes)
    }
}

pub struct ModelStore {
    pub dir: PathBuf,
    pub shards: Vec<Shard>,
    pub infos: Vec<TensorInfo>,
    pub index: HashMap<String, usize>,
    pub ngram: Option<NgramTable>,
    resident: Vec<OnceLock<DeviceBuf>>,
    stream: Stream,
    pub warmed_bytes: AtomicU64,
    pub warmed_tensors: AtomicU64,
}

fn page_size() -> usize {
    let v = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if v <= 0 {
        4096
    } else {
        v as usize
    }
}

impl ModelStore {
    /// Open the whole checkpoint: every shard is `mmap`'d and every tensor is
    /// indexed.  Nothing is copied to the device until [`Self::device_ptr`]
    /// asks for a tensor.
    pub fn open(dir: &Path) -> Result<Self, String> {
        Self::open_impl(dir, None)
    }

    /// Open only the tensors whose name starts with `prefix`.
    ///
    /// Shards that hold no such tensor are not opened at all, so a consumer
    /// that needs one module — the vision tower, say — never maps the other
    /// 100 GiB.  Tensors outside the prefix are not indexed and
    /// [`Self::require`] will not find them.
    pub fn open_prefixed(dir: &Path, prefix: &str) -> Result<Self, String> {
        Self::open_impl(dir, Some(prefix))
    }

    fn open_impl(dir: &Path, prefix: Option<&str>) -> Result<Self, String> {
        let files = Self::discover(dir, prefix)?;
        let mut shards = Vec::with_capacity(files.len());
        let mut infos = Vec::new();
        let mut index = HashMap::new();

        for (si, path) in files.iter().enumerate() {
            let file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let mmap = unsafe { MmapOptions::new().map(&file) }
                .map_err(|e| format!("{}: {e}", path.display()))?;
            let header = ShardHeader::parse(&mmap).map_err(|e| format!("{}: {e}", path.display()))?;
            let mut names: Vec<&String> = header.tensors.keys().collect();
            names.sort();
            for name in names {
                if let Some(p) = prefix {
                    if !name.starts_with(p) {
                        continue;
                    }
                }
                let m = &header.tensors[name];
                let id = infos.len();
                infos.push(TensorInfo {
                    id,
                    name: name.clone(),
                    shard: si,
                    offset: header.data_start + m.start,
                    nbytes: m.end - m.start,
                    shape: m.shape.clone(),
                    dtype: m.dtype,
                });
                index.insert(name.clone(), id);
            }
            shards.push(Shard {
                path: path.clone(),
                mmap,
                header,
            });
        }

        let resident = (0..infos.len()).map(|_| OnceLock::new()).collect();
        let ngram = Self::find_ngram_table(&infos, &index);
        Ok(Self {
            dir: dir.to_path_buf(),
            shards,
            infos,
            index,
            ngram,
            resident,
            stream: Stream::new().map_err(|e| format!("cuda stream: {e}"))?,
            warmed_bytes: AtomicU64::new(0),
            warmed_tensors: AtomicU64::new(0),
        })
    }

    fn discover(dir: &Path, prefix: Option<&str>) -> Result<Vec<PathBuf>, String> {
        let idx = dir.join("model.safetensors.index.json");
        if idx.exists() {
            let s = std::fs::read_to_string(&idx).map_err(|e| format!("{}: {e}", idx.display()))?;
            let v: serde_json::Value =
                serde_json::from_str(&s).map_err(|e| format!("{}: {e}", idx.display()))?;
            let wm = v
                .get("weight_map")
                .and_then(|w| w.as_object())
                .ok_or_else(|| "index has no weight_map".to_string())?;
            let mut set: Vec<String> = wm
                .iter()
                .filter(|(name, _)| prefix.map_or(true, |p| name.starts_with(p)))
                .map(|(_, f)| f)
                .filter_map(|f| f.as_str().map(|s| s.to_string()))
                .collect();
            set.sort();
            set.dedup();
            let mut out = Vec::with_capacity(set.len());
            for f in set {
                let p = dir.join(&f);
                if !p.exists() {
                    return Err(format!("missing shard {}", p.display()));
                }
                out.push(p);
            }
            if out.is_empty() {
                return Err(format!(
                    "no shard in {} holds a tensor with prefix {:?}",
                    dir.display(),
                    prefix.unwrap_or("")
                ));
            }
            return Ok(out);
        }
        let single = dir.join("model.safetensors");
        if single.exists() {
            return Ok(vec![single]);
        }
        Err(format!(
            "no model.safetensors[.index.json] in {}",
            dir.display()
        ))
    }

    fn find_ngram_table(
        infos: &[TensorInfo],
        index: &HashMap<String, usize>,
    ) -> Option<NgramTable> {
        // shard_0 .. shard_{N-1} under one ngram_embedding module
        let mut ids: Vec<(usize, usize)> = Vec::new();
        for (name, &id) in index {
            if let Some(rest) = name.split("ngram_embedding.shard_").nth(1) {
                if let Some(num) = rest.split('.').next().and_then(|s| s.parse::<usize>().ok()) {
                    ids.push((num, id));
                }
            }
        }
        if ids.is_empty() {
            return None;
        }
        ids.sort();
        let tensor_ids: Vec<usize> = ids.iter().map(|(_, id)| *id).collect();
        let first = &infos[tensor_ids[0]];
        let rows_per_shard = first.shape[0];
        let dim = first.shape[1];
        Some(NgramTable {
            total_rows: rows_per_shard * tensor_ids.len(),
            tensor_ids,
            rows_per_shard,
            dim,
            row_bytes: dim * first.dtype.bytes(),
        })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&id| &self.infos[id])
    }

    pub fn require(&self, name: &str) -> Result<&TensorInfo, String> {
        self.tensor(name)
            .ok_or_else(|| format!("tensor not found: {name}"))
    }

    /// Raw bytes as they sit in the page cache.
    pub fn host_bytes(&self, id: usize) -> &[u8] {
        let i = &self.infos[id];
        &self.shards[i.shard].mmap[i.offset..i.offset + i.nbytes]
    }

    pub fn is_resident(&self, id: usize) -> bool {
        self.resident[id].get().is_some()
    }

    pub fn resident_bytes(&self) -> u64 {
        self.warmed_bytes.load(Ordering::Relaxed)
    }

    /// Device pointer for a tensor, copying it into device memory on first use.
    pub fn device_ptr(&self, id: usize) -> Result<*mut c_void, String> {
        if let Some(b) = self.resident[id].get() {
            return Ok(b.as_ptr());
        }
        let buf = self.copy_to_device(id)?;
        // If another thread won the race, `set` returns our buffer and drops it.
        let _ = self.resident[id].set(buf);
        Ok(self.resident[id].get().expect("just set").as_ptr())
    }

    fn copy_to_device(&self, id: usize) -> Result<DeviceBuf, String> {
        let info = &self.infos[id];
        let buf = DeviceBuf::new(info.nbytes).map_err(|e| format!("cudaMalloc: {e}"))?;
        buf.copy_from_host(self.host_bytes(id))
            .map_err(|e| format!("H2D {}: {e}", info.name))?;
        self.stream
            .sync()
            .map_err(|e| format!("stream sync: {e}"))?;
        // The device copy is now authoritative; let the kernel reclaim the
        // page-cache pages so we do not pay for the weights twice.
        self.drop_source_pages(id);
        self.warmed_bytes
            .fetch_add(info.nbytes as u64, Ordering::Relaxed);
        self.warmed_tensors.fetch_add(1, Ordering::Relaxed);
        Ok(buf)
    }

    fn drop_source_pages(&self, id: usize) {
        let info = &self.infos[id];
        let ps = page_size();
        let base = self.shards[info.shard].mmap.as_ptr() as usize;
        let start = base + info.offset;
        let aligned = start & !(ps - 1);
        let len = (start + info.nbytes) - aligned;
        unsafe {
            libc::madvise(aligned as *mut c_void, len, libc::MADV_DONTNEED);
        }
    }

    /// Ids in the order the warmer should promote them: dense weights first
    /// (they are needed by every token), then experts, file-sequentially within
    /// each class. The n-gram table is excluded — it is never copied.
    pub fn warm_order(&self) -> Vec<usize> {
        let mut ids: Vec<usize> = self
            .infos
            .iter()
            .filter(|i| !i.is_ngram())
            .map(|i| i.id)
            .collect();
        ids.sort_by_key(|&id| {
            let i = &self.infos[id];
            (i.is_expert() as u8, i.shard, i.offset)
        });
        ids
    }

    pub fn warmable_bytes(&self) -> u64 {
        self.infos
            .iter()
            .filter(|i| !i.is_ngram())
            .map(|i| i.nbytes as u64)
            .sum()
    }

    pub fn ngram_bytes(&self) -> u64 {
        self.infos
            .iter()
            .filter(|i| i.is_ngram())
            .map(|i| i.nbytes as u64)
            .sum()
    }

    /// Promote tensors in the background. Returns a handle; the thread exits
    /// when everything warmable is resident.
    pub fn spawn_warmer(self: &Arc<Self>) -> std::thread::JoinHandle<()> {
        let store = Arc::clone(self);
        std::thread::spawn(move || {
            for id in store.warm_order() {
                if store.is_resident(id) {
                    continue;
                }
                if let Err(e) = store.device_ptr(id) {
                    eprintln!("[warmer] tensor {} failed: {e}", store.infos[id].name);
                }
            }
        })
    }

    /// Copy one n-gram row out of the page cache into `dst`.
    /// `dst` must be `row_bytes` long. Touching a cold row faults it in.
    pub fn gather_ngram_row(&self, row: usize, dst: &mut [u8]) -> Result<(), String> {
        let t = self
            .ngram
            .as_ref()
            .ok_or_else(|| "no n-gram table".to_string())?;
        if row >= t.total_rows {
            return Err(format!("n-gram row {row} out of range {}", t.total_rows));
        }
        let (tid, off) = t.locate(row);
        let src = self.host_bytes(tid);
        dst.copy_from_slice(&src[off..off + t.row_bytes]);
        Ok(())
    }

    pub fn total_bytes(&self) -> u64 {
        self.infos.iter().map(|i| i.nbytes as u64).sum()
    }

    pub fn total_params(&self) -> u64 {
        self.infos.iter().map(|i| i.elems() as u64).sum()
    }
}
