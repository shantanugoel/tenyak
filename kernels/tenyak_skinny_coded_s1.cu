// Coded skinny GEMM shard 1: M = 3, 14, 4 and 13 (see tenyak_skinny_coded.cuh, tenyak_skinny.cu).
#include "tenyak_skinny.cuh"
#include "tenyak_skinny_coded.cuh"

template cudaError_t ty_skinny::launch_coded_m<3>(const void *, const void *, const void *, int, int, int, void *, int, int, cudaStream_t);
template cudaError_t ty_skinny::launch_coded_m<14>(const void *, const void *, const void *, int, int, int, void *, int, int, cudaStream_t);
template cudaError_t ty_skinny::launch_coded_m<4>(const void *, const void *, const void *, int, int, int, void *, int, int, cudaStream_t);
template cudaError_t ty_skinny::launch_coded_m<13>(const void *, const void *, const void *, int, int, int, void *, int, int, cudaStream_t);
