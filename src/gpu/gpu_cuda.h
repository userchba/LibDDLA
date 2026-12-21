#ifndef DDLA_GPU_CUDA_H
#define DDLA_GPU_CUDA_H

// CUDA mapping of the vendor-neutral gpu* names (see gpu.h).
//
// The names that differ from HIP only by the family prefix are listed once, in gpu_alias.h; this file defines the
// CUDA prefixes for that list and everything CUDA spells or declares differently.  It and gpu_hip.h keep their own
// entries in the SAME order, so a side-by-side diff shows every vendor difference.  Only gpu/*.h may spell vendor
// API names; the rest of the library uses gpu*.

#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cublas_v2.h>
#if CUBLAS_VERSION >= 111103
#include <cublasLt.h>
#define DDLA_GPUBLAS_HAS_HEURISTICS_CACHE 1
#else
#define DDLA_GPUBLAS_HAS_HEURISTICS_CACHE 0
#endif
#include <curand.h>
#ifdef DDLA_USE_CCL
#include <nccl.h>
#endif

// ---- the family prefixes of the shared alias list ---------------------------------------------
#define DDLA_GPU_RT(name) cuda##name
#define DDLA_GPU_RT_CONST(name) CUDA_##name
#define DDLA_GPU_BLAS(name) cublas##name
#define DDLA_GPU_BLAS_CONST(name) CUBLAS_##name
#define DDLA_GPU_SOLVER(name) cusolverDn##name
#define DDLA_GPU_SOLVER_BASE(name) cusolver##name
#define DDLA_GPU_SOLVER_CONST(name) CUSOLVER_##name
#define DDLA_GPU_RAND(name) curand##name
#define DDLA_GPU_RAND_CONST(name) CURAND_##name
#include "gpu_alias.h"

namespace ddla {

// ---- runtime -----------------------------------------------------------------------------------
using gpuDataType_t = cudaDataType_t;
using gpuPointerAttributes = cudaPointerAttributes;
constexpr auto gpuDevAttrComputeCapabilityMajor = cudaDevAttrComputeCapabilityMajor;
constexpr auto gpuDevAttrComputeCapabilityMinor = cudaDevAttrComputeCapabilityMinor;
constexpr auto gpuDevAttrMaxSharedMemoryPerBlock = cudaDevAttrMaxSharedMemoryPerBlock;
constexpr auto gpuDevAttrMultiProcessorCount = cudaDevAttrMultiProcessorCount;
constexpr auto gpuHostAllocDefault = cudaHostAllocDefault;

// ---- BLAS --------------------------------------------------------------------------------------
using gpublasDoubleComplex = cuDoubleComplex;
using gpublasComplex = cuFloatComplex;

// ---- solver ------------------------------------------------------------------------------------
using gpusolverDoubleComplex = cuDoubleComplex;
using gpusolverComplex = cuFloatComplex;
// cuSOLVER takes the cuBLAS fill mode directly: the converter is the identity.
using gpusolverFillMode_t = gpublasFillMode_t;
constexpr auto GPUSOLVER_FILL_MODE_LOWER = GPUBLAS_FILL_MODE_LOWER;
constexpr auto GPUSOLVER_FILL_MODE_UPPER = GPUBLAS_FILL_MODE_UPPER;
inline gpusolverFillMode_t gpusolverFillMode(gpublasFillMode_t uplo) { return uplo; }

using gpusolverSideMode_t = gpublasSideMode_t;
constexpr auto GPUSOLVER_SIDE_LEFT = GPUBLAS_SIDE_LEFT;
constexpr auto GPUSOLVER_SIDE_RIGHT = GPUBLAS_SIDE_RIGHT;
inline gpusolverSideMode_t gpusolverSideMode(gpublasSideMode_t side) { return side; }

using gpusolverOperation_t = gpublasOperation_t;
constexpr auto GPUSOLVER_OP_N = GPUBLAS_OP_N;
constexpr auto GPUSOLVER_OP_T = GPUBLAS_OP_T;
constexpr auto GPUSOLVER_OP_C = GPUBLAS_OP_C;
inline gpusolverOperation_t gpusolverOperation(gpublasOperation_t op) { return op; }

} // namespace ddla

// ---- functions (global macros) ------------------------------------------------------------

// runtime
#define gpuFreeHost cudaFreeHost
#define gpuHostAlloc cudaHostAlloc

// BLAS
#if DDLA_GPUBLAS_HAS_HEURISTICS_CACHE
#define gpublasHeuristicsCacheGetCapacity cublasLtHeuristicsCacheGetCapacity
#define gpublasHeuristicsCacheSetCapacity cublasLtHeuristicsCacheSetCapacity
#endif

// solver
#define gpusolverClaswp cusolverDnClaswp
#define gpusolverDlaswp cusolverDnDlaswp
#define gpusolverSlaswp cusolverDnSlaswp
#define gpusolverZlaswp cusolverDnZlaswp
// cuSOLVER's getrf has no Lwork argument (the workspace size is implied by the bufferSize call);
// hipSOLVER's has.  The neutral signature is the hipSOLVER one, so call sites are identical.
#define gpusolverSgetrf(h, m, n, A, lda, work, lwork, ipiv, info) \
    cusolverDnSgetrf(h, m, n, A, lda, work, ipiv, info)
#define gpusolverDgetrf(h, m, n, A, lda, work, lwork, ipiv, info) \
    cusolverDnDgetrf(h, m, n, A, lda, work, ipiv, info)
#define gpusolverCgetrf(h, m, n, A, lda, work, lwork, ipiv, info) \
    cusolverDnCgetrf(h, m, n, A, lda, work, ipiv, info)
#define gpusolverZgetrf(h, m, n, A, lda, work, lwork, ipiv, info) \
    cusolverDnZgetrf(h, m, n, A, lda, work, ipiv, info)

// Normalize the native GESVD workspace query (HIP includes job flags).
#define gpusolverSgesvd_bufferSize(h, ju, jv, m, n, work) cusolverDnSgesvd_bufferSize(h, m, n, work)
#define gpusolverDgesvd_bufferSize(h, ju, jv, m, n, work) cusolverDnDgesvd_bufferSize(h, m, n, work)
#define gpusolverCgesvd_bufferSize(h, ju, jv, m, n, work) cusolverDnCgesvd_bufferSize(h, m, n, work)
#define gpusolverZgesvd_bufferSize(h, ju, jv, m, n, work) cusolverDnZgesvd_bufferSize(h, m, n, work)

// Native matrix inverse auxiliaries. Xtrtri was introduced in CUDA11.8.
#if CUDART_VERSION >= 11080
#define GPU_HAS_SOLVER_TRTRI 1
#define gpusolverXtrtri_bufferSize cusolverDnXtrtri_bufferSize
#define gpusolverXtrtri cusolverDnXtrtri
#else
#define GPU_HAS_SOLVER_TRTRI 0
#endif
// NVIDIA fixed Xtrtri_bufferSize's device-byte underreport in cuSOLVER11.6.1
// (CUDA12.4 Update1). Earlier versions require the queried size times sizeof(T).
#if CUSOLVER_VERSION < 11601
#define GPU_NEEDS_TRTRI_WORKSPACE_BYTE_FIX 1
#else
#define GPU_NEEDS_TRTRI_WORKSPACE_BYTE_FIX 0
#endif
#define GPU_HAS_SOLVER_POTRI 1
#define GPU_HAS_SOLVER_LAUUM 1
#define gpusolverSpotri_bufferSize cusolverDnSpotri_bufferSize
#define gpusolverDpotri_bufferSize cusolverDnDpotri_bufferSize
#define gpusolverCpotri_bufferSize cusolverDnCpotri_bufferSize
#define gpusolverZpotri_bufferSize cusolverDnZpotri_bufferSize
#define gpusolverSpotri cusolverDnSpotri
#define gpusolverDpotri cusolverDnDpotri
#define gpusolverCpotri cusolverDnCpotri
#define gpusolverZpotri cusolverDnZpotri
#define gpusolverSlauum_bufferSize cusolverDnSlauum_bufferSize
#define gpusolverDlauum_bufferSize cusolverDnDlauum_bufferSize
#define gpusolverClauum_bufferSize cusolverDnClauum_bufferSize
#define gpusolverZlauum_bufferSize cusolverDnZlauum_bufferSize
#define gpusolverSlauum cusolverDnSlauum
#define gpusolverDlauum cusolverDnDlauum
#define gpusolverClauum cusolverDnClauum
#define gpusolverZlauum cusolverDnZlauum

// ---- vendor features and launch helpers --------------------------------------------------
// cuSOLVER has laswp, hipSOLVER does not (HIP falls back to a row-swap loop, see laswp.cpp).
#define GPU_HAS_SOLVER_LASWP 1
#define GPU_DEFAULT_SHARED_MEM_PER_BLOCK (48 * 1024)   // when the device query fails

// Pointer-attribute memory type: cudaPointerAttributes::type (CUDA >= 11) and
// hipPointerAttribute_t::type (ROCm >= 6) replace the older ::memoryType member.
#define GPU_POINTER_MEMTYPE(attr) ((attr).type)

// Launch a kernel named by a parenthesised type tuple (template kernels whose names contain commas):
//   gpuLaunchKernelGGL((my_kernel<T, 4>), grid, block, shmem, stream, args...)
#define GPU_UNPAREN_KERNEL(...) __VA_ARGS__
#define gpuLaunchKernelGGL(kernel_tuple, grid, block, shmem, stream, ...) \
    GPU_UNPAREN_KERNEL kernel_tuple<<<grid, block, shmem, stream>>>(__VA_ARGS__)

namespace ddla {
namespace gpu_detail {
template <typename T> struct identity { using type = T; };
} // namespace gpu_detail

// Launch a kernel through a function pointer with by-value arguments.  Returns the launch status.
template <typename... Params>
inline gpuError_t gpuLaunchKernelPtr(void (*func)(Params...), dim3 grid, dim3 block, std::size_t shmem,
                                     gpuStream_t stream, typename gpu_detail::identity<Params>::type... args)
{
    void* argv[] = {static_cast<void*>(&args)...};
    return cudaLaunchKernel(reinterpret_cast<const void*>(func), grid, block, argv, shmem, stream);
}

#if defined(__CUDACC__) || defined(__HIP__)
// 32-lane shuffle down (logical width 32 on both vendors; every lane of the group must reach the call).
template <typename T>
__device__ __forceinline__ T gpuShflDown32(T v, int off)
{
    return __shfl_down_sync(0xffffffffu, v, off, 32);
}
template <typename T>
__device__ __forceinline__ T gpuShflXor32(T v, int mask)
{
    return __shfl_xor_sync(0xffffffffu, v, mask, 32);
}
#endif

} // namespace ddla

#endif // DDLA_GPU_CUDA_H

