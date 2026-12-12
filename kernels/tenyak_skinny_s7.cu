// Skinny GEMM shard 7: M = 8 and 9 (see tenyak_skinny.cu).
#include "tenyak_skinny.cuh"

template cudaError_t ty_skinny::launch_m<true, 8>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
template cudaError_t ty_skinny::launch_m<false, 8>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
template cudaError_t ty_skinny::launch_m<true, 9>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
template cudaError_t ty_skinny::launch_m<false, 9>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
