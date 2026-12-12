// Skinny GEMM shard 5: M = 6 and 11 (see tenyak_skinny.cu).
#include "tenyak_skinny.cuh"

template cudaError_t ty_skinny::launch_m<true, 6>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
template cudaError_t ty_skinny::launch_m<false, 6>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
template cudaError_t ty_skinny::launch_m<true, 11>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
template cudaError_t ty_skinny::launch_m<false, 11>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
