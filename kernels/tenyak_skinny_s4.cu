// Skinny GEMM shard 4: M = 5 and 12 (see tenyak_skinny.cu).
#include "tenyak_skinny.cuh"

template cudaError_t ty_skinny::launch_m<true, 5>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
template cudaError_t ty_skinny::launch_m<false, 5>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
template cudaError_t ty_skinny::launch_m<true, 12>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
template cudaError_t ty_skinny::launch_m<false, 12>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
