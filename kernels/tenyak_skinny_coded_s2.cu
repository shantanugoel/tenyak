// Coded skinny GEMM shard 2: M = 5, 12, 6 and 11 (see tenyak_skinny_coded.cuh, tenyak_skinny.cu).
#include "tenyak_skinny.cuh"
#include "tenyak_skinny_coded.cuh"

template cudaError_t ty_skinny::launch_coded_m<5>(const void *, const void *, const void *, int, int, int, void *, int, int, cudaStream_t);
template cudaError_t ty_skinny::launch_coded_m<12>(const void *, const void *, const void *, int, int, int, void *, int, int, cudaStream_t);
template cudaError_t ty_skinny::launch_coded_m<6>(const void *, const void *, const void *, int, int, int, void *, int, int, cudaStream_t);
template cudaError_t ty_skinny::launch_coded_m<11>(const void *, const void *, const void *, int, int, int, void *, int, int, cudaStream_t);
