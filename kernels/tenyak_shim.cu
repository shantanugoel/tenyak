// tenyak CUDA shim: a thin C ABI over the CUDA runtime + cuBLASLt that the
// Rust host calls. Keeping the C++ here (instead of Rust bindings) means the
// host needs no CUDA headers and no external crates.
//
// Convention used throughout tenyak: tensors are ROW-MAJOR, and a "linear
// layer" is stored like torch: W[out, in]. So the canonical GEMM is
//     C[m, n] = A[m, k] * W[n, k]^T
// which we express to cuBLAS (column-major) as
//     Ct[n, m] = Wt[k, n]^T * At[k, m]
// with transa = T, transb = N, and lda = ldb = k, ldc = n.

#include <algorithm>
#include <array>
#include <map>
#include <mutex>
#include <vector>
#include <string>
#include <cstring>
#include <cctype>
#include <sys/stat.h>
#include <cublasLt.h>
#include <cstdlib>

#include "tenyak_api.h"
#include "ty_common.cuh"

// ---------------------------------------------------------------- device info

// The default `cudaDeviceScheduleAuto` spins on a many-core host, so the engine
// thread sits at 100% of one core while the other 19 idle (issue #39).  That is
// the *right* default: measured at B=32 over three runs each, blocking sync
// costs ~2% (189.8 tok/s against 193.6).  So the policy is left alone unless
// `TENYAK_CUDA_BLOCK=1` asks for the power saving.
//
// It must be set before the context exists, which is why it rides on the first
// device query -- every entry point calls this early, and it is idempotent.
static void ty_set_sync_policy(void) {
    static int done = 0;
    if (done) return;
    done = 1;
    const char *e = getenv("TENYAK_CUDA_BLOCK");
    if (!e || atoi(e) == 0) return;
    // Best-effort: on a context that already exists this returns
    // cudaErrorSetOnActiveProcess, which is harmless -- the policy simply
    // stays at the default.
    (void)cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
}

extern "C" int ty_device_info(char *name, int name_len, int *cc_major,
                              int *cc_minor, size_t *total_mem,
                              int *sm_count) {
    ty_set_sync_policy();
    int dev = 0;
    TY_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    TY_CHECK(cudaGetDeviceProperties(&prop, dev));
    snprintf(name, (size_t)name_len, "%s", prop.name);
    *cc_major = prop.major;
    *cc_minor = prop.minor;
    *total_mem = prop.totalGlobalMem;
    *sm_count = prop.multiProcessorCount;
    return 0;
}

extern "C" int ty_mem_info(size_t *free_bytes, size_t *total_bytes) {
    size_t f = 0, t = 0;
    cudaError_t e = cudaMemGetInfo(&f, &t);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return (int)e;
    }
    if (free_bytes) *free_bytes = f;
    if (total_bytes) *total_bytes = t;
    return 0;
}

// #108: the namespace lookup every kernel reads its keys through.  Lookup only -- Rust validated
// every entry at start-up, so there is nothing to reject here -- and no allocation: the caller
// passes a stack buffer (or NULL, 0 for a flag key).
extern "C" int ty_ns_find(const char *text, const char *key, char *buf, size_t cap) {
    if (!text || !key) return 0;
    const size_t klen = strlen(key);
    const char *p = text;
    for (;;) {
        const char *comma = strchr(p, ',');
        const size_t len = comma ? (size_t)(comma - p) : strlen(p);
        const char *eq = (const char *)memchr(p, '=', len);
        const size_t nlen = eq ? (size_t)(eq - p) : len;
        if (nlen == klen && memcmp(p, key, klen) == 0) {
            const char *val = eq ? eq + 1 : p + len;  // a bare entry's value is ""
            const size_t vlen = eq ? len - nlen - 1 : 0;
            if (buf && cap) {
                const size_t n = vlen < cap - 1 ? vlen : cap - 1;
                memcpy(buf, val, n);
                buf[n] = '\0';
            }
            return 1;
        }
        if (!comma) return 0;
        p = comma + 1;
    }
}

extern "C" int ty_ns_get(const char *ns, const char *key, char *buf, size_t cap) {
    const char *e = getenv(ns);
    return e ? ty_ns_find(e, key, buf, cap) : 0;
}

// TENYAK_CHECK=poison=<byte> fills every fresh allocation with that byte (debug: an
// uninitialised read then shows up as a fixed pattern, e.g. 255 -> NaN).
extern "C" int ty_malloc(void **p, size_t bytes) {
    TY_CHECK(cudaMalloc(p, bytes));
    static int poison = -2;
    if (poison == -2) {
        char b[32];  // the largest validated value is 10 characters (0x7fffffff / 2147483647)
        poison = ty_ns_get("TENYAK_CHECK", "poison", b, sizeof b) ? atoi(b) : -1;
    }
    if (poison >= 0 && bytes) {
        TY_CHECK(cudaMemset(*p, poison, bytes));
        // the fill runs on the legacy stream, which does not order against a
        // non-blocking stream (the coded packer's): finish it before returning
        TY_CHECK(cudaStreamSynchronize(0));
    }
    return 0;
}
extern "C" int ty_free(void *p) {
    TY_CHECK(cudaFree(p));
    return 0;
}

// Legacy CUDA IPC: share one device allocation with other processes (the
// weight holder, see tenyak-model's `hold` module).  `handle` is 64 bytes.
extern "C" int ty_ipc_get(void *p, void *handle) {
    static_assert(sizeof(cudaIpcMemHandle_t) == 64, "cudaIpcMemHandle_t size");
    TY_CHECK(cudaIpcGetMemHandle((cudaIpcMemHandle_t *)handle, p));
    return 0;
}

extern "C" int ty_ipc_open(void **p, const void *handle) {
    cudaIpcMemHandle_t h;
    memcpy(&h, handle, sizeof h);
    TY_CHECK(cudaIpcOpenMemHandle(p, h, cudaIpcMemLazyEnablePeerAccess));
    return 0;
}

extern "C" int ty_ipc_close(void *p) {
    TY_CHECK(cudaIpcCloseMemHandle(p));
    return 0;
}

extern "C" int ty_host_to_device(void *dst, const void *src, size_t bytes) {
    TY_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    return 0;
}
extern "C" int ty_device_to_host(void *dst, const void *src, size_t bytes) {
    TY_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
    return 0;
}
extern "C" int ty_memset(void *dst, int value, size_t bytes) {
    TY_CHECK(cudaMemset(dst, value, bytes));
    return 0;
}

extern "C" int ty_memset_async(void *dst, int value, size_t bytes, void *stream) {
    TY_CHECK(cudaMemsetAsync(dst, value, bytes, (cudaStream_t)stream));
    return 0;
}

extern "C" int ty_stream_create(void **s) {
    // A *blocking* stream, not cudaStreamNonBlocking: the engine issues its
    // compute here but still uses plain `cudaMemcpy` / `cudaMemset` (the legacy
    // default stream) for host transfers and zeroing.  The legacy stream only
    // serialises against blocking streams, so a non-blocking stream let debug
    // captures read a buffer before the kernel that fills it had run.
    TY_CHECK(cudaStreamCreateWithFlags((cudaStream_t *)s, cudaStreamDefault));
    return 0;
}
// A stream that does not synchronise with the legacy default stream: for
// background copies (weight promotion) that must not stall, or be stalled by,
// the engine's own blocking stream and plain cudaMemcpy calls.
extern "C" int ty_stream_create_nb(void **s) {
    TY_CHECK(cudaStreamCreateWithFlags((cudaStream_t *)s, cudaStreamNonBlocking));
    return 0;
}
extern "C" int ty_stream_destroy(void *s) {
    TY_CHECK(cudaStreamDestroy((cudaStream_t)s));
    return 0;
}
extern "C" int ty_stream_sync(void *s) {
    TY_CHECK(cudaStreamSynchronize((cudaStream_t)s));
    return 0;
}
extern "C" int ty_device_sync(void) {
    TY_CHECK(cudaDeviceSynchronize());
    return 0;
}

extern "C" int ty_event_create(void **ev) {
    TY_CHECK(cudaEventCreateWithFlags((cudaEvent_t *)ev, cudaEventDisableTiming));
    return 0;
}
extern "C" int ty_event_destroy(void *ev) {
    TY_CHECK(cudaEventDestroy((cudaEvent_t)ev));
    return 0;
}
extern "C" int ty_event_record(void *ev, void *stream) {
    TY_CHECK(cudaEventRecord((cudaEvent_t)ev, (cudaStream_t)stream));
    return 0;
}
extern "C" int ty_stream_wait_event(void *stream, void *ev) {
    TY_CHECK(cudaStreamWaitEvent((cudaStream_t)stream, (cudaEvent_t)ev, 0));
    return 0;
}
extern "C" int ty_event_sync(void *ev) {
    TY_CHECK(cudaEventSynchronize((cudaEvent_t)ev));
    return 0;
}
// Returns 0 if ready, 1 if cudaErrorNotReady, or negative CUDA error code.
extern "C" int ty_event_query(void *ev) {
    cudaError_t e = cudaEventQuery((cudaEvent_t)ev);
    if (e == cudaSuccess) return 0;
    if (e == cudaErrorNotReady) return 1;
    fprintf(stderr, "[tenyak] CUDA error cudaEventQuery at %s:%d: %s\n",
            __FILE__, __LINE__, cudaGetErrorString(e));
    return -(int)e;
}

// ------------------------------------------------- zero-copy host mappings

// Page-lock an existing host range (e.g. an mmap'd safetensors shard) and make
// it addressable from the GPU. On GB10 the GPU shares the same LPDDR5x, so a
// registered mapping is true zero-copy: no staging buffer, no duplicate RAM.
// Returns 0 on success, else the CUDA error code.
extern "C" int ty_host_register(void *p, size_t bytes) {
    TY_CHECK(cudaHostRegister(p, bytes, cudaHostRegisterMapped));
    return 0;
}

extern "C" int ty_host_unregister(void *p) {
    TY_CHECK(cudaHostUnregister(p));
    return 0;
}

extern "C" int ty_host_device_ptr(void **dp, void *p) {
    TY_CHECK(cudaHostGetDevicePointer(dp, p, 0));
    return 0;
}

// ------------------------------------------------ virtual memory (VMM)
//
// A tensor whose slices are made resident on demand: the address range is
// reserved up front (no physical memory), and each slice is backed by its own
// physical allocation when it is first needed.  Used for the stacked expert
// tensors, so a short prompt's first token needs only the experts it routes to
// instead of all 256 per layer.  The driver entry points are looked up through
// the runtime, so the host links nothing beyond cudart.
#include <cuda.h>
namespace {
struct Vmm {
    decltype(&cuMemCreate) create = nullptr;
    decltype(&cuMemRelease) release = nullptr;
    decltype(&cuMemAddressReserve) reserve = nullptr;
    decltype(&cuMemAddressFree) addr_free = nullptr;
    decltype(&cuMemMap) map = nullptr;
    decltype(&cuMemUnmap) unmap = nullptr;
    decltype(&cuMemSetAccess) set_access = nullptr;
    decltype(&cuMemGetAllocationGranularity) gran = nullptr;
    bool ok = false;
};
const Vmm &vmm();
CUmemAllocationProp vmm_prop();
const Vmm &vmm() {
    static Vmm v = [] {
        Vmm v;
        auto get = [](const char *name, void **fn) {
            cudaDriverEntryPointQueryResult q;
            // the cuMem* VMM signatures have not changed since CUDA 10.2;
            // ask for the 12.0 ABI explicitly (the unversioned lookup is deprecated)
            return cudaGetDriverEntryPointByVersion(name, fn, 12000, cudaEnableDefault, &q) == cudaSuccess &&
                   q == cudaDriverEntryPointSuccess && *fn != nullptr;
        };
        v.ok = get("cuMemCreate", (void **)&v.create) && get("cuMemRelease", (void **)&v.release) &&
               get("cuMemAddressReserve", (void **)&v.reserve) &&
               get("cuMemAddressFree", (void **)&v.addr_free) && get("cuMemMap", (void **)&v.map) &&
               get("cuMemUnmap", (void **)&v.unmap) && get("cuMemSetAccess", (void **)&v.set_access) &&
               get("cuMemGetAllocationGranularity", (void **)&v.gran);
        return v;
    }();
    return v;
}
CUmemAllocationProp vmm_prop() {
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    int dev = 0;
    cudaGetDevice(&dev);
    prop.location.id = dev;
    return prop;
}
}  // namespace

// Allocation granularity in bytes (0 if the VMM API is unavailable).
extern "C" size_t ty_vmm_granularity(void) {
    const Vmm &v = vmm();
    if (!v.ok) return 0;
    CUmemAllocationProp prop = vmm_prop();
    size_t g = 0;
    if (v.gran(&g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS) return 0;
    return g;
}

// Reserve `bytes` of device address space (a multiple of the granularity).
extern "C" int ty_vmm_reserve(void **va, size_t bytes) {
    const Vmm &v = vmm();
    if (!v.ok) return -1;
    CUdeviceptr p = 0;
    CUresult r = v.reserve(&p, bytes, 0, 0, 0);
    if (r != CUDA_SUCCESS) return (int)r;
    *va = (void *)p;
    return 0;
}

// Back [va, va+bytes) with a fresh physical allocation, readable and writable
// by this device.  `handle` receives the allocation for ty_vmm_unmap.
extern "C" int ty_vmm_map(void *va, size_t bytes, unsigned long long *handle) {
    const Vmm &v = vmm();
    if (!v.ok) return -1;
    CUmemAllocationProp prop = vmm_prop();
    CUmemGenericAllocationHandle h;
    CUresult r = v.create(&h, bytes, &prop, 0);
    if (r != CUDA_SUCCESS) return (int)r;
    r = v.map((CUdeviceptr)va, bytes, 0, h, 0);
    if (r != CUDA_SUCCESS) { v.release(h); return (int)r; }
    CUmemAccessDesc ad = {};
    ad.location = prop.location;
    ad.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    r = v.set_access((CUdeviceptr)va, bytes, &ad, 1);
    if (r != CUDA_SUCCESS) { v.unmap((CUdeviceptr)va, bytes); v.release(h); return (int)r; }
    *handle = (unsigned long long)h;
    return 0;
}

extern "C" int ty_vmm_unmap(void *va, size_t bytes, unsigned long long handle) {
    const Vmm &v = vmm();
    if (!v.ok) return -1;
    CUresult r = v.unmap((CUdeviceptr)va, bytes);
    CUresult r2 = v.release((CUmemGenericAllocationHandle)handle);
    return r != CUDA_SUCCESS ? (int)r : (int)r2;
}

extern "C" int ty_vmm_free(void *va, size_t bytes) {
    const Vmm &v = vmm();
    if (!v.ok) return -1;
    return (int)v.addr_free((CUdeviceptr)va, bytes);
}

// Pinned staging buffer (for the n-gram rows we pread out of the page cache).
extern "C" int ty_malloc_host(void **p, size_t bytes) {
    TY_CHECK(cudaHostAlloc(p, bytes, cudaHostAllocMapped));
    return 0;
}

extern "C" int ty_free_host(void *p) {
    TY_CHECK(cudaFreeHost(p));
    return 0;
}

extern "C" int ty_memcpy_async(void *dst, const void *src, size_t bytes,
                               int kind, void *stream) {
    TY_CHECK(cudaMemcpyAsync(dst, src, bytes, (cudaMemcpyKind)kind, (cudaStream_t)stream));
    return 0;
}

// ------------------------------------------------------------------- kernels

// Grid-stride reduction used to measure achievable read bandwidth.
__global__ void k_sum_f32(const float *__restrict__ x, float *out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    float acc = 0.f;
    for (; i < n; i += stride) acc += x[i];
    atomicAdd(out, acc);
}

extern "C" int ty_sum_f32(const float *x, float *out, size_t n, void *stream) {
    int threads = 256;
    int blocks = 1024;
    k_sum_f32<<<blocks, threads, 0, (cudaStream_t)stream>>>(x, out, n);
    TY_CHECK(cudaGetLastError());
    return 0;
}

// ------------------------------------------------------------------ cuBLASLt

// A resolved plan for one GEMM shape.  Kept inside TyLt rather than in a
// file-scope static: an earlier attempt used a static, and a plan resolved
// against one handle was then reused with another, which cublasLtMatmul rejects
// with CUBLAS_STATUS_NOT_SUPPORTED.
struct LtPlan {
    int m, n, k;
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t la, lb, lc;
    cublasLtMatmulAlgo_t algo;
    bool valid;
};

struct LtBiasPlan {
    int m, n, k;
    bool valid;
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t la, lb, lc;
    cublasLtMatmulAlgo_t algo;
};

static constexpr int LT_PLAN_SLOTS = 512;
static constexpr int LT_BIAS_SLOTS = 16;

// ---- pinned and persisted autotune choices
//
// The timed choice between cuBLASLt candidates is noisy, so two processes can
// pick different algorithms for one shape -- and with them a different fp32
// summation order, which made the real forwardcheck flip between runs.  The
// checked-in pick table (crates/tenyak-cuda/ltpicks, loaded once through
// ty_lt_set_pins) fixes the pick for every live shape it lists, so those
// outputs depend on the commit.  For any other (m, n, k, ws) the first process
// to tune it appends "m n k ws_mb index" to a cache file (per GPU and cuBLASLt
// version) and every later process reuses that index.  TENYAK_LT_CACHE
// overrides the path, TENYAK_LT_CACHE=off disables the file (the pins still
// apply).
struct LtChoice { int m, n, k, ws_mb, idx; };
static std::mutex g_lt_cache_mu;
static std::vector<LtChoice> g_lt_cache;
static std::string g_lt_cache_path;
static bool g_lt_cache_loaded = false;
// the pins in file order, their lookup, and the cache's picks that no pin
// covers, in order: the effective table is g_lt_pins then g_lt_extra
static std::vector<LtChoice> g_lt_pins, g_lt_extra;
static std::map<std::array<int, 4>, int> g_lt_pin_map;
static std::string g_lt_pins_text;
static bool g_lt_pins_set = false;

static bool lt_pinned(const LtChoice &c) {
    return g_lt_pin_map.count({c.m, c.n, c.k, c.ws_mb}) != 0;
}

// "<GPU name, non-alnum as _>-<cuBLASLt version>": names the cache file and
// selects the checked-in pick table.  0, or nonzero with no device.
static int lt_host_key(std::string *out) {
    cudaDeviceProp prop;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        cudaGetLastError();
        return 1;
    }
    std::string name = prop.name;
    for (char &c : name)
        if (!isalnum((unsigned char)c)) c = '_';
    *out = name + "-" + std::to_string((long)cublasLtGetVersion());
    return 0;
}

static void lt_cache_load() {
    if (g_lt_cache_loaded) return;
    g_lt_cache_loaded = true;
    const char *e = getenv("TENYAK_LT_CACHE");
    if (e && strcmp(e, "off") == 0) return;
    std::string path;
    if (e && *e) {
        path = e;
    } else {
        const char *xdg = getenv("XDG_CACHE_HOME");
        const char *home = getenv("HOME");
        std::string dir = xdg && *xdg ? std::string(xdg) : (home ? std::string(home) + "/.cache" : "");
        if (dir.empty()) return;
        dir += "/tenyak";
        mkdir(dir.c_str(), 0755);
        std::string key;
        if (lt_host_key(&key) != 0) return;
        // "2": candidates are drawn from the fp32-reduction-only heuristic
        // list (see ty_lt_gemm_bf16), so indices from the old list are void
        path = dir + "/ltplans2-" + key + ".txt";
    }
    g_lt_cache_path = path;
    FILE *f = fopen(path.c_str(), "r");
    if (!f) return;
    LtChoice c;
    while (fscanf(f, "%d %d %d %d %d", &c.m, &c.n, &c.k, &c.ws_mb, &c.idx) == 5) {
        g_lt_cache.push_back(c);
        if (!lt_pinned(c)) g_lt_extra.push_back(c);
    }
    fclose(f);
}

// A pin past the host's candidate list cannot run: drop it, so that shape is
// tuned, cached and listed like any unpinned one.
static void lt_unpin(const std::array<int, 4> &key) {
    const auto same = [&key](const LtChoice &c) {
        return std::array<int, 4>{c.m, c.n, c.k, c.ws_mb} == key;
    };
    g_lt_pin_map.erase(key);
    g_lt_pins.erase(std::remove_if(g_lt_pins.begin(), g_lt_pins.end(), same), g_lt_pins.end());
    for (const auto &c : g_lt_cache)
        if (same(c)) g_lt_extra.push_back(c);
}

// The pinned or cached index of a shape with `returned` candidates, or -1.
static int lt_cache_find(int m, int n, int k, int ws_mb, int returned) {
    std::lock_guard<std::mutex> g(g_lt_cache_mu);
    auto pin = g_lt_pin_map.find({m, n, k, ws_mb});
    if (pin != g_lt_pin_map.end()) {
        if (pin->second < returned) return pin->second;
        lt_unpin({m, n, k, ws_mb});
    }
    lt_cache_load();
    for (const auto &c : g_lt_cache)
        if (c.m == m && c.n == n && c.k == k && c.ws_mb == ws_mb) return c.idx;
    return -1;
}

static void lt_cache_add(int m, int n, int k, int ws_mb, int idx) {
    std::lock_guard<std::mutex> g(g_lt_cache_mu);
    const LtChoice c = {m, n, k, ws_mb, idx};
    g_lt_cache.push_back(c);
    if (!lt_pinned(c)) g_lt_extra.push_back(c);
    if (g_lt_cache_path.empty()) return;
    FILE *f = fopen(g_lt_cache_path.c_str(), "a");
    if (!f) return;
    fprintf(f, "%d %d %d %d %d\n", m, n, k, ws_mb, idx);
    fclose(f);
}

extern "C" int ty_lt_host_key(char *buf, int len) {
    std::string key;
    if (lt_host_key(&key) != 0 || !buf || len <= (int)key.size()) return 1;
    memcpy(buf, key.c_str(), key.size() + 1);
    return 0;
}

// Load the checked-in pick table: '#' comment lines and "m n k ws_mb index"
// rows.  Idempotent for the same bytes; 1 for different bytes, 2 for a
// malformed or repeated row (nothing is loaded).
extern "C" int ty_lt_set_pins(const char *text, size_t len) {
    if (!text) return 2;
    std::lock_guard<std::mutex> g(g_lt_cache_mu);
    const std::string body(text, len);
    if (g_lt_pins_set) return body == g_lt_pins_text ? 0 : 1;
    std::vector<LtChoice> pins;
    std::map<std::array<int, 4>, int> map;
    size_t at = 0;
    while (at < body.size()) {
        size_t nl = body.find('\n', at);
        if (nl == std::string::npos) nl = body.size();
        const std::string line = body.substr(at, nl - at);
        at = nl + 1;
        if (line.empty() || line[0] == '#') continue;
        LtChoice c;
        int used = 0;
        if (sscanf(line.c_str(), "%d %d %d %d %d%n", &c.m, &c.n, &c.k, &c.ws_mb, &c.idx, &used) != 5 ||
            used != (int)line.size() || c.m <= 0 || c.n <= 0 || c.k <= 0 || c.ws_mb <= 0 || c.idx < 0 ||
            !map.emplace(std::array<int, 4>{c.m, c.n, c.k, c.ws_mb}, c.idx).second)
            return 2;
        pins.push_back(c);
    }
    g_lt_pins.swap(pins);
    g_lt_pin_map.swap(map);
    g_lt_pins_text = body;
    g_lt_pins_set = true;
    g_lt_extra.clear();
    for (const auto &c : g_lt_cache)
        if (!lt_pinned(c)) g_lt_extra.push_back(c);
    return 0;
}

// TENYAK_LT_TUNE=0: take the heuristic's first candidate.  Timing picks can
// differ from process to process (noise), and with them the fp32 summation
// order, so the timed choice is not reproducible.  Read once, thread-safe.
static bool lt_tune_on() {
    static std::once_flag once;
    static bool on = true;
    std::call_once(once, []() {
        const char *e = getenv("TENYAK_LT_TUNE");
        on = !(e && e[0] == '0');
    });
    return on;
}

// The effective picks, in order, for the prefix store's build identity (#99):
// an entry binds to the picks it was computed with.  The pins come first, in
// file order, then the cache's picks that no pin covers, so a host with an
// empty cache and one whose cache only repeats the pins give the same table.
// Host only, no device code.  Loading here matches what the first tuned GEMM
// does.  ty_lt_set_pins must have run first (the Rust wrappers see to it).
extern "C" int ty_lt_pick_count(void) {
    if (!lt_tune_on()) return 0;
    std::lock_guard<std::mutex> g(g_lt_cache_mu);
    lt_cache_load();
    return (int)(g_lt_pins.size() + g_lt_extra.size());
}

extern "C" int ty_lt_picks(int start, int *out, int cap) {
    if (!lt_tune_on()) return 0;
    if (!out || start < 0 || cap <= 0) return 0;
    std::lock_guard<std::mutex> g(g_lt_cache_mu);
    lt_cache_load();
    int n = 0;
    const size_t pinned = g_lt_pins.size(), total = pinned + g_lt_extra.size();
    for (size_t i = (size_t)start; i < total && n < cap; ++i, ++n) {
        const LtChoice &c = i < pinned ? g_lt_pins[i] : g_lt_extra[i - pinned];
        out[n * 5 + 0] = c.m;
        out[n * 5 + 1] = c.n;
        out[n * 5 + 2] = c.k;
        out[n * 5 + 3] = c.ws_mb;
        out[n * 5 + 4] = c.idx;
    }
    return n;
}

static constexpr int LT_MAX_CAND = 8;

// One shape's descriptors and the heuristic's candidate list.
struct LtCand {
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulHeuristicResult_t heur[LT_MAX_CAND];
    int returned = 0;
};

struct TyLt {
    cublasLtHandle_t handle;
    void *workspace;
    size_t workspace_bytes;
    LtPlan plans[LT_PLAN_SLOTS];
    int plan_count;
    LtPlan plans_f32[LT_PLAN_SLOTS];
    int plan_f32_count;
    LtBiasPlan bias_plans[LT_BIAS_SLOTS];
    int bias_next;
    std::map<std::array<int, 3>, LtCand> probes;  // ltcheck's (m, n, k) candidate lists
};

extern "C" TyLt *ty_lt_create(size_t workspace_mb) {
    TyLt *lt = new TyLt();
    if (cublasLtCreate(&lt->handle) != CUBLAS_STATUS_SUCCESS) {
        delete lt;
        return nullptr;
    }
    lt->workspace_bytes = workspace_mb * 1024ull * 1024ull;
    lt->plan_count = 0;
    lt->plan_f32_count = 0;
    for (int i = 0; i < LT_PLAN_SLOTS; ++i) {
        lt->plans[i].valid = false;
        lt->plans_f32[i].valid = false;
    }
    lt->bias_next = 0;
    for (int i = 0; i < LT_BIAS_SLOTS; ++i) {
        lt->bias_plans[i].valid = false;
        lt->bias_plans[i].m = lt->bias_plans[i].n = lt->bias_plans[i].k = -1;
    }
    if (cudaMalloc(&lt->workspace, lt->workspace_bytes) != cudaSuccess) {
        cublasLtDestroy(lt->handle);
        delete lt;
        return nullptr;
    }
    return lt;
}

static void lt_cand_free(LtCand *c) {
    if (c->lc) cublasLtMatrixLayoutDestroy(c->lc);
    if (c->lb) cublasLtMatrixLayoutDestroy(c->lb);
    if (c->la) cublasLtMatrixLayoutDestroy(c->la);
    if (c->op) cublasLtMatmulDescDestroy(c->op);
    c->op = nullptr;
    c->la = c->lb = c->lc = nullptr;
}

// The descriptors and candidates of one GEMM, C[m,n] = A[m,k] W[n,k]^T: the
// one builder for the engine's tuner and ltcheck's probes.  0, or -1 (desc),
// -2 (layouts), -3 (preference), -4 (no algorithm), with `c` left empty.
static int lt_build(TyLt *lt, int m, int n, int k, LtCand *c) {
    if (cublasLtMatmulDescCreate(&c->op, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
        CUBLAS_STATUS_SUCCESS)
        return -1;
    cublasOperation_t transa = CUBLAS_OP_T, transb = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(c->op, CUBLASLT_MATMUL_DESC_TRANSA, &transa,
                                   sizeof(transa));
    cublasLtMatmulDescSetAttribute(c->op, CUBLASLT_MATMUL_DESC_TRANSB, &transb,
                                   sizeof(transb));

    // Column-major views: A_cm is k x m (ld k), W_cm is k x n (ld k),
    // C_cm is n x m (ld n). Result C_cm = W_cm^T * A_cm.
    cublasLtMatmulPreference_t pref = nullptr;
    int status = 0;
    if (cublasLtMatrixLayoutCreate(&c->la, CUDA_R_16BF, k, n, k) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c->lb, CUDA_R_16BF, k, m, k) !=
            CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&c->lc, CUDA_R_16BF, n, m, n) !=
            CUBLAS_STATUS_SUCCESS) {
        status = -2;
    } else if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        status = -3;
    } else {
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
            &lt->workspace_bytes, sizeof(lt->workspace_bytes));
        // Split-K partials must be reduced in fp32.  With the default mask the
        // heuristic also offers kernels that reduce them in the output type
        // (bf16) or in place in C, which rounds every output twice: at m = 2..16
        // the timed choice for 5 of the model's 8 projection shapes was such a
        // kernel, and only ~55-60% of its outputs equalled the once-rounded
        // product (ltcheck).  Upstream's linear rounds once.
        uint32_t mask = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask));
        // Ask for several candidates and time them.  The hyper-connection
        // GEMMs are [T,8192]x[8192,256]: with n=256 a 128x128 tiling leaves only
        // 32 output tiles for 48 SMs, and the single heuristic candidate cuBLASLt
        // returns first is not always the one that handles that well.  These
        // GEMMs are ~11% of prefill, so the choice of algorithm is worth a
        // one-off measurement per shape.
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            lt->handle, c->op, c->la, c->lb, c->lc, c->lc, pref, LT_MAX_CAND, c->heur,
            &c->returned);
        if (hs != CUBLAS_STATUS_SUCCESS || c->returned == 0) status = -4;
    }
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (status != 0) lt_cand_free(c);
    return status;
}

static cublasStatus_t lt_run_cand(TyLt *lt, LtCand *c, int idx, const void *A, const void *W,
                                  void *C, void *stream) {
    const float alpha = 1.0f, beta = 0.0f;
    return cublasLtMatmul(lt->handle, c->op, &alpha, W, c->la, A, c->lb, &beta, C, c->lc, C,
                          c->lc, &c->heur[idx].algo, lt->workspace, lt->workspace_bytes,
                          (cudaStream_t)stream);
}

// Pick the fastest candidate for a shape nothing pins or remembers: 2 warm-ups
// each, then 5 rounds of 10 multiplications interleaved round-robin across the
// candidates, and the median round time decides (so a burst of other load does
// not fall on one candidate).  A candidate cuBLASLt rejects is skipped; -1
// when the events cannot be made or none runs.
static int lt_time_candidates(TyLt *lt, LtCand *c, const void *A, const void *W, void *C,
                              void *stream) {
    constexpr int WARMUPS = 2, ROUNDS = 5, ITERS = 10;
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    if (cudaEventCreate(&ev0) != cudaSuccess) return -1;
    if (cudaEventCreate(&ev1) != cudaSuccess) {
        cudaEventDestroy(ev0);
        return -1;
    }
    bool ok[LT_MAX_CAND];
    std::vector<float> ms[LT_MAX_CAND];
    for (int i = 0; i < c->returned; ++i) {
        ok[i] = true;
        for (int w = 0; w < WARMUPS; ++w)
            ok[i] = ok[i] && lt_run_cand(lt, c, i, A, W, C, stream) == CUBLAS_STATUS_SUCCESS;
    }
    cudaStreamSynchronize((cudaStream_t)stream);
    for (int r = 0; r < ROUNDS; ++r) {
        for (int i = 0; i < c->returned; ++i) {
            if (!ok[i]) continue;
            cudaEventRecord(ev0, (cudaStream_t)stream);
            for (int it = 0; it < ITERS; ++it) lt_run_cand(lt, c, i, A, W, C, stream);
            cudaEventRecord(ev1, (cudaStream_t)stream);
            cudaEventSynchronize(ev1);
            float t = 0.f;
            cudaEventElapsedTime(&t, ev0, ev1);
            ms[i].push_back(t);
        }
    }
    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    int best = -1;
    float best_ms = 0.f;
    for (int i = 0; i < c->returned; ++i) {
        if (!ok[i] || ms[i].empty()) continue;
        std::sort(ms[i].begin(), ms[i].end());
        const float median = ms[i][ms[i].size() / 2];
        if (best < 0 || median < best_ms) {
            best = i;
            best_ms = median;
        }
    }
    return best;
}

extern "C" void ty_lt_destroy(TyLt *lt) {
    if (!lt) return;
    auto destroy_plans = [](LtPlan *plans, int count) {
        for (int i = 0; i < count; ++i) {
            LtPlan *p = &plans[i];
            if (p->valid) {
                if (p->lc) cublasLtMatrixLayoutDestroy(p->lc);
                if (p->lb) cublasLtMatrixLayoutDestroy(p->lb);
                if (p->la) cublasLtMatrixLayoutDestroy(p->la);
                if (p->op) cublasLtMatmulDescDestroy(p->op);
            }
        }
    };
    for (auto &kv : lt->probes) lt_cand_free(&kv.second);
    destroy_plans(lt->plans, lt->plan_count);
    destroy_plans(lt->plans_f32, lt->plan_f32_count);
    for (int i = 0; i < LT_BIAS_SLOTS; ++i) {
        LtBiasPlan *p = &lt->bias_plans[i];
        if (p->valid) {
            if (p->lc) cublasLtMatrixLayoutDestroy(p->lc);
            if (p->lb) cublasLtMatrixLayoutDestroy(p->lb);
            if (p->la) cublasLtMatrixLayoutDestroy(p->la);
            if (p->op) cublasLtMatmulDescDestroy(p->op);
        }
    }
    cudaFree(lt->workspace);
    cublasLtDestroy(lt->handle);
    delete lt;
}


// Up to TY_ROW_INVARIANT_MAX_T rows the weight-streaming kernel in
// tenyak_skinny.cu replaces cuBLASLt.  Its rows are computed independently of M,
// which is what keeps a speculative verify of up to that many rows exact.
//
// Returns 0, -1..-5 (cuBLASLt: descriptor, layouts or preference, no algorithm,
// cublasLtMatmul) or -6 (the skinny kernel failed).
extern "C" int ty_lt_gemm_bf16(TyLt *lt, void *stream, const void *A,
                               const void *W, void *C, int m, int n, int k) {
    const float alpha = 1.0f, beta = 0.0f;

    if (m <= TY_ROW_INVARIANT_MAX_T) {
        int r = ty_skinny_gemm(A, W, C, m, n, k, stream);
        if (r == 0) return 0;
        if (r < 0) {
            fprintf(stderr, "[tenyak] skinny gemm failed: %d\n", -r);
            return -6;
        }
    }

    // Fast path: a plan for this shape was already resolved and tuned.
    for (int i = 0; i < lt->plan_count; ++i) {
        LtPlan *p = &lt->plans[i];
        if (p->valid && p->m == m && p->n == n && p->k == k) {
            cublasStatus_t ms = cublasLtMatmul(
                lt->handle, p->op, &alpha, W, p->la, A, p->lb, &beta, C, p->lc,
                C, p->lc, &p->algo, lt->workspace, lt->workspace_bytes,
                (cudaStream_t)stream);
            if (ms != CUBLAS_STATUS_SUCCESS) {
                fprintf(stderr, "[tenyak] cublasLtMatmul failed: %d\n", (int)ms);
                return -5;
            }
            return 0;
        }
    }

    LtCand c;
    const int built = lt_build(lt, m, n, k, &c);
    if (built != 0) return built;

    // TENYAK_LT_TUNE=0: take the heuristic's first candidate (see
    // lt_tune_on).
    const bool tune = lt_tune_on();
    int best = 0;
    const int ws_mb = (int)(lt->workspace_bytes >> 20);
    const int cached = (tune && c.returned > 1) ? lt_cache_find(m, n, k, ws_mb, c.returned) : -1;
    if (cached >= 0 && cached < c.returned) {
        best = cached;
    } else if (tune && c.returned > 1) {
        const int timed = lt_time_candidates(lt, &c, A, W, C, stream);
        if (timed >= 0) {
            best = timed;
            lt_cache_add(m, n, k, ws_mb, best);
        }
    }

    cublasStatus_t ms = lt_run_cand(lt, &c, best, A, W, C, stream);
    if (ms != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[tenyak] cublasLtMatmul failed: %d\n", (int)ms);
        lt_cand_free(&c);
        return -5;
    }
    if (lt->plan_count < LT_PLAN_SLOTS) {
        LtPlan *p = &lt->plans[lt->plan_count++];
        p->m = m; p->n = n; p->k = k;
        p->op = c.op; p->la = c.la; p->lb = c.lb; p->lc = c.lc;
        p->algo = c.heur[best].algo; p->valid = true;
        return 0; // ownership moved into the plan
    }
    lt_cand_free(&c);
    return 0;
}

// ltcheck's probes of the same candidate list the engine picks from.
// The (m, n, k) entry is built once per TyLt, outside any graph capture.
static LtCand *lt_probe(TyLt *lt, int m, int n, int k) {
    if (!lt || m < 1 || n < 1 || k < 1) return nullptr;
    auto it = lt->probes.find({m, n, k});
    if (it != lt->probes.end()) return &it->second;
    LtCand c;
    if (lt_build(lt, m, n, k, &c) != 0) return nullptr;
    return &lt->probes.emplace(std::array<int, 3>{m, n, k}, c).first->second;
}

// info: [candidates, reduction scheme of `idx` (a cublasLtReductionScheme_t;
// -1 when it has none or `idx` is out of range), tile id, stages, split-K].
extern "C" int ty_lt_cand_info(TyLt *lt, int m, int n, int k, int idx, int *info) {
    LtCand *c = lt_probe(lt, m, n, k);
    if (!c || !info) return 1;
    info[0] = c->returned;
    const cublasLtMatmulAlgoConfigAttributes_t at[4] = {
        CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, CUBLASLT_ALGO_CONFIG_TILE_ID,
        CUBLASLT_ALGO_CONFIG_STAGES_ID, CUBLASLT_ALGO_CONFIG_SPLITK_NUM};
    for (int i = 0; i < 4; ++i) {
        uint32_t v = 0;
        size_t w = 0;
        info[1 + i] = -1;
        if (idx >= 0 && idx < c->returned &&
            cublasLtMatmulAlgoConfigGetAttribute(&c->heur[idx].algo, at[i], &v, sizeof(v), &w) ==
                CUBLAS_STATUS_SUCCESS)
            info[1 + i] = (int)v;
    }
    return 0;
}

extern "C" int ty_lt_cand_run(TyLt *lt, void *stream, const void *A, const void *W, void *C,
                              int m, int n, int k, int idx) {
    LtCand *c = lt_probe(lt, m, n, k);
    if (!c || idx < 0 || idx >= c->returned) return 1;
    return lt_run_cand(lt, c, idx, A, W, C, stream) == CUBLAS_STATUS_SUCCESS ? 0 : -1;
}

static void lt_bias_free(cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t la,
                         cublasLtMatrixLayout_t lb, cublasLtMatrixLayout_t lc) {
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (op) cublasLtMatmulDescDestroy(op);
}

static int lt_bias_plan(TyLt *lt, int m, int n, int k, cublasLtMatmulDesc_t *op_out,
                        cublasLtMatrixLayout_t *la_out, cublasLtMatrixLayout_t *lb_out,
                        cublasLtMatrixLayout_t *lc_out, cublasLtMatmulAlgo_t *algo_out) {
    for (int i = 0; i < LT_BIAS_SLOTS; ++i) {
        LtBiasPlan &e = lt->bias_plans[i];
        if (e.valid && e.m == m && e.n == n && e.k == k) {
            *op_out = e.op;
            *la_out = e.la;
            *lb_out = e.lb;
            *lc_out = e.lc;
            *algo_out = e.algo;
            return 0;
        }
    }

    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS)
        return -1;
    cublasOperation_t transa = CUBLAS_OP_T, transb = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));
    cublasLtEpilogue_t ep = CUBLASLT_EPILOGUE_BIAS;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
    cudaDataType_t bias_type = CUDA_R_16BF;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bias_type,
                                   sizeof(bias_type));

    cublasStatus_t st = cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, k, n, k);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, k, m, k);
    if (st == CUBLAS_STATUS_SUCCESS) st = cublasLtMatrixLayoutCreate(&lc, CUDA_R_16BF, n, m, n);
    if (st != CUBLAS_STATUS_SUCCESS) {
        lt_bias_free(op, la, lb, lc);
        return -1;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        lt_bias_free(op, la, lb, lc);
        return -1;
    }
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                         &lt->workspace_bytes, sizeof(lt->workspace_bytes));
    cublasLtMatmulHeuristicResult_t heur[1];
    int returned = 0;
    cublasStatus_t hs =
        cublasLtMatmulAlgoGetHeuristic(lt->handle, op, la, lb, lc, lc, pref, 1, heur, &returned);
    cublasLtMatmulPreferenceDestroy(pref);
    if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
        fprintf(stderr, "[tenyak] bias Lt heuristic failed: status %d, algos %d (m %d n %d k %d)\n",
                (int)hs, returned, m, n, k);
        lt_bias_free(op, la, lb, lc);
        return -1;
    }

    LtBiasPlan &e = lt->bias_plans[lt->bias_next];
    if (e.valid) lt_bias_free(e.op, e.la, e.lb, e.lc);
    e.m = m;
    e.n = n;
    e.k = k;
    e.valid = true;
    e.op = op;
    e.la = la;
    e.lb = lb;
    e.lc = lc;
    e.algo = heur[0].algo;
    lt->bias_next = (lt->bias_next + 1) % LT_BIAS_SLOTS;

    *op_out = op;
    *la_out = la;
    *lb_out = lb;
    *lc_out = lc;
    *algo_out = heur[0].algo;
    return 0;
}

// C[m, n] = A[m, k] * W[n, k]^T + bias[n], all row-major bf16, fp32 accumulate,
// single rounding via cuBLASLt bias epilogue (reusing the shared TyLt handle/workspace).
extern "C" int ty_lt_gemm_bf16_bias(TyLt *lt, void *stream, const void *A, const void *W,
                                    const void *bias, void *C, int m, int n, int k) {
    if (!bias) return ty_lt_gemm_bf16(lt, stream, A, W, C, m, n, k);
    cublasLtMatmulDesc_t op;
    cublasLtMatrixLayout_t la, lb, lc;
    cublasLtMatmulAlgo_t algo;
    if (lt_bias_plan(lt, m, n, k, &op, &la, &lb, &lc, &algo) != 0) return -1;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
    const float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t ms =
        cublasLtMatmul(lt->handle, op, &alpha, W, la, A, lb, &beta, C, lc, C, lc, &algo,
                       lt->workspace, lt->workspace_bytes, (cudaStream_t)stream);
    if (ms != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[tenyak] bias cublasLtMatmul failed: %d\n", (int)ms);
        return -1;
    }
    return 0;
}

// C_f32[m, n] = A_bf16[m, k] * W_bf16[n, k]^T, row-major, fp32 compute & output.
extern "C" int ty_lt_gemm_bf16_f32(TyLt *lt, void *stream, const void *A,
                                   const void *W, float *C, int m, int n, int k) {
    const float alpha = 1.0f, beta = 0.0f;

    for (int i = 0; i < lt->plan_f32_count; ++i) {
        LtPlan *p = &lt->plans_f32[i];
        if (p->valid && p->m == m && p->n == n && p->k == k) {
            cublasStatus_t ms = cublasLtMatmul(
                lt->handle, p->op, &alpha, W, p->la, A, p->lb, &beta, C, p->lc,
                C, p->lc, &p->algo, lt->workspace, lt->workspace_bytes,
                (cudaStream_t)stream);
            if (ms != CUBLAS_STATUS_SUCCESS) {
                fprintf(stderr, "[tenyak] cublasLtMatmul(f32) failed: %d\n", (int)ms);
                return -5;
            }
            return 0;
        }
    }

    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    int status = 0;

    if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
        CUBLAS_STATUS_SUCCESS)
        return -1;
    cublasOperation_t transa = CUBLAS_OP_T, transb = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));

    if (cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, k, n, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, k, m, k) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, n, m, n) != CUBLAS_STATUS_SUCCESS) {
        status = -2;
        goto cleanup;
    }
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        status = -3;
        goto cleanup;
    }
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &lt->workspace_bytes, sizeof(lt->workspace_bytes));
    {
        uint32_t mask = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask));
    }

    {
        constexpr int MAX_CAND = 8;
        cublasLtMatmulHeuristicResult_t heur[MAX_CAND];
        int returned = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            lt->handle, op, la, lb, lc, lc, pref, MAX_CAND, heur, &returned);
        if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
            status = -4;
            goto cleanup;
        }
        int chosen = -1;
        cublasStatus_t ms = CUBLAS_STATUS_NOT_SUPPORTED;
        for (int c = 0; c < returned; ++c) {
            ms = cublasLtMatmul(
                lt->handle, op, &alpha, W, la, A, lb, &beta, C, lc, C, lc,
                &heur[c].algo, lt->workspace, lt->workspace_bytes,
                (cudaStream_t)stream);
            if (ms == CUBLAS_STATUS_SUCCESS) {
                chosen = c;
                break;
            }
        }
        if (chosen < 0) {
            fprintf(stderr, "[tenyak] cublasLtMatmul(f32) failed: %d\n", (int)ms);
            status = -5;
            goto cleanup;
        }
        cublasLtMatmulPreferenceDestroy(pref);
        pref = nullptr;
        if (lt->plan_f32_count < LT_PLAN_SLOTS) {
            LtPlan *p = &lt->plans_f32[lt->plan_f32_count++];
            p->m = m; p->n = n; p->k = k;
            p->op = op; p->la = la; p->lb = lb; p->lc = lc;
            p->algo = heur[chosen].algo; p->valid = true;
            return 0;
        }
    }

cleanup:
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (op) cublasLtMatmulDescDestroy(op);
    return status;
}

// C_f32[m, n] = beta * C_f32[m, n] + A_bf16[k, m]^T * B_bf16[k, n], row-major, fp32 compute.
extern "C" int ty_lt_gemm_tn_bf16_f32(TyLt *lt, void *stream, const void *A,
                                      const void *B, float *C, int m, int n, int k,
                                      float beta) {
    const float alpha = 1.0f;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    int status = 0;

    if (cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F) !=
        CUBLAS_STATUS_SUCCESS)
        return -1;
    // Row-major C[m,n] = A[k,m]^T * B[k,n] <=> Col-major C[n,m] = B[n,k] * A[m,k]^T
    cublasOperation_t transa = CUBLAS_OP_N, transb = CUBLAS_OP_T;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa));
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb));

    if (cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, n, k, n) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, m, k, m) != CUBLAS_STATUS_SUCCESS ||
        cublasLtMatrixLayoutCreate(&lc, CUDA_R_32F, n, m, n) != CUBLAS_STATUS_SUCCESS) {
        status = -2;
        goto cleanup_tn;
    }
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
        status = -3;
        goto cleanup_tn;
    }
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &lt->workspace_bytes, sizeof(lt->workspace_bytes));
    {
        uint32_t mask = CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE;
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask));
    }

    {
        constexpr int MAX_CAND = 8;
        cublasLtMatmulHeuristicResult_t heur[MAX_CAND];
        int returned = 0;
        cublasStatus_t hs = cublasLtMatmulAlgoGetHeuristic(
            lt->handle, op, la, lb, lc, lc, pref, MAX_CAND, heur, &returned);
        if (hs != CUBLAS_STATUS_SUCCESS || returned == 0) {
            status = -4;
            goto cleanup_tn;
        }
        int chosen = -1;
        cublasStatus_t ms = CUBLAS_STATUS_NOT_SUPPORTED;
        for (int c = 0; c < returned; ++c) {
            ms = cublasLtMatmul(
                lt->handle, op, &alpha, B, la, A, lb, &beta, C, lc, C, lc,
                &heur[c].algo, lt->workspace, lt->workspace_bytes,
                (cudaStream_t)stream);
            if (ms == CUBLAS_STATUS_SUCCESS) {
                chosen = c;
                break;
            }
        }
        if (chosen < 0) {
            fprintf(stderr, "[tenyak] cublasLtMatmul(tn_f32) failed: %d\n", (int)ms);
            status = -5;
        }
    }

cleanup_tn:
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (lc) cublasLtMatrixLayoutDestroy(lc);
    if (lb) cublasLtMatrixLayoutDestroy(lb);
    if (la) cublasLtMatrixLayoutDestroy(la);
    if (op) cublasLtMatmulDescDestroy(op);
    return status;
}

// ---- CUDA graphs -----------------------------------------------------------
// The decode step is ~1350 small launches; replaying them as one graph cuts the
// GPU's kernel-to-kernel gap from ~2.2 us to ~0.9 us on GB10.  Capture is
// thread-local, so other threads' CUDA calls are not affected; any illegal call
// on this thread while capturing (a sync, a cudaMalloc) invalidates the capture
// and `ty_graph_end` reports it, after which the caller runs eagerly.
extern "C" int ty_graph_begin(void *stream) {
    TY_CHECK(cudaStreamBeginCapture((cudaStream_t)stream, cudaStreamCaptureModeThreadLocal));
    return 0;
}
extern "C" int ty_graph_end(void *stream, void **exec) {
    cudaGraph_t g = nullptr;
    *exec = nullptr;
    cudaError_t e = cudaStreamEndCapture((cudaStream_t)stream, &g);
    if (e != cudaSuccess || !g) {
        cudaGetLastError();
        if (g) cudaGraphDestroy(g);
        return e != cudaSuccess ? (int)e : -1;
    }
    cudaGraphExec_t x = nullptr;
    e = cudaGraphInstantiate(&x, g, 0);
    cudaGraphDestroy(g);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return (int)e;
    }
    *exec = (void *)x;
    return 0;
}
extern "C" int ty_graph_launch(void *exec, void *stream) {
    TY_CHECK(cudaGraphLaunch((cudaGraphExec_t)exec, (cudaStream_t)stream));
    return 0;
}
extern "C" int ty_graph_destroy(void *exec) {
    if (exec) cudaGraphExecDestroy((cudaGraphExec_t)exec);
    return 0;
}

