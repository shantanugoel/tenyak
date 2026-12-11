// Skinny GEMM shard 0: M = 1 and 16 (see tenyak_skinny.cu).
#include "tenyak_skinny.cuh"

template cudaError_t ty_skinny::launch_m<true, 1>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
template cudaError_t ty_skinny::launch_m<false, 1>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
template cudaError_t ty_skinny::launch_m<true, 16>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
template cudaError_t ty_skinny::launch_m<false, 16>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
