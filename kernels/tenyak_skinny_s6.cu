// Skinny GEMM shard 6: M = 7 and 10 (see tenyak_skinny.cu).
#include "tenyak_skinny.cuh"

template cudaError_t ty_skinny::launch_m<true, 7>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
template cudaError_t ty_skinny::launch_m<false, 7>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
template cudaError_t ty_skinny::launch_m<true, 10>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
template cudaError_t ty_skinny::launch_m<false, 10>(const void *, const void *, float, void *, int, int, cudaStream_t, int, int);
