// Coded skinny GEMM shard 3: M = 7, 10, 8 and 9 (see tenyak_skinny_coded.cuh, tenyak_skinny.cu).
#include "tenyak_skinny.cuh"
#include "tenyak_skinny_coded.cuh"

template cudaError_t ty_skinny::launch_coded_m<7>(const void *, const void *, const void *, int, int, int, void *, int, int, cudaStream_t);
template cudaError_t ty_skinny::launch_coded_m<10>(const void *, const void *, const void *, int, int, int, void *, int, int, cudaStream_t);
template cudaError_t ty_skinny::launch_coded_m<8>(const void *, const void *, const void *, int, int, int, void *, int, int, cudaStream_t);
template cudaError_t ty_skinny::launch_coded_m<9>(const void *, const void *, const void *, int, int, int, void *, int, int, cudaStream_t);
