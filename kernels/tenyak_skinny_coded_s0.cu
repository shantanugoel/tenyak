// Coded skinny GEMM shard 0: M = 1, 16, 2 and 15 (see tenyak_skinny_coded.cuh, tenyak_skinny.cu).
#include "tenyak_skinny.cuh"
#include "tenyak_skinny_coded.cuh"

template cudaError_t ty_skinny::launch_coded_m<1>(const void *, const void *, const void *, int, int, int, void *, int, int, cudaStream_t);
template cudaError_t ty_skinny::launch_coded_m<16>(const void *, const void *, const void *, int, int, int, void *, int, int, cudaStream_t);
template cudaError_t ty_skinny::launch_coded_m<2>(const void *, const void *, const void *, int, int, int, void *, int, int, cudaStream_t);
template cudaError_t ty_skinny::launch_coded_m<15>(const void *, const void *, const void *, int, int, int, void *, int, int, cudaStream_t);
