#include "ddla_connector.h"
#include "ddla_stream.h"
#include "helpers.h"
#include "instantiate.h"

#include <algorithm>
#include <complex>
#include <cstddef>

namespace ddla {
namespace lapack_impl {

#if DDLA_HAS_GPU

namespace {

template <typename U>
__device__ __forceinline__ void herm_batched_make_real(U&) {}

template <typename R>
__device__ __forceinline__ void herm_batched_make_real(thrust::complex<R>& v)
{
    v = thrust::complex<R>(v.real(), R(0));
}

template <typename U>
__global__ void herm_batched_kernel(
    bool upper, bool hermitian, int n, U* const* Aarray, int lda, int batchCount)
{
    const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int c = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (r >= n || c >= n) return;
    if (upper ? (r > c) : (r < c)) return;

    const long long ld = lda;
    for (int b = static_cast<int>(blockIdx.z); b < batchCount; b += static_cast<int>(gridDim.z)) {
        U* const a = Aarray[b];
        if (r == c) {
            if (hermitian)
                herm_batched_make_real(a[c + c * ld]);
        } else {
            a[c + r * ld] = detail::device_conj(a[r + c * ld], hermitian);
        }
    }
}

} // namespace

template <typename T>
void herm_batched_gpu_launch(
    const DdlaHandle_t& handle,
    bool upper,
    int n,
    T* const Aarray[],
    int lda,
    int batchCount,
    bool hermitian)
{
    if (n <= 0 || batchCount <= 0) return;
    using DevT = detail::DeviceScalarT<T>;
    const unsigned blocks_xy = static_cast<unsigned>((n + 15) / 16);
    const unsigned blocks_z = static_cast<unsigned>(std::min(batchCount, 32768));
    const dim3 block(16, 16, 1);
    const dim3 grid(blocks_xy, blocks_xy, blocks_z);
    herm_batched_kernel<DevT><<<grid, block, 0, static_cast<gpuStream_t>(handle->stream)>>>(
        upper,
        hermitian,
        n,
        reinterpret_cast<DevT* const*>(Aarray),
        lda,
        batchCount);
    GPU_CHECK(gpuGetLastError());
}

#define INSTANTIATE_HERM_GPU(TYPE)                                             \
    template void herm_batched_gpu_launch<TYPE>(                               \
        const DdlaHandle_t&, bool, int, TYPE* const[], int, int, bool)

DDLA_FOR_EACH_TYPE(INSTANTIATE_HERM_GPU)
#undef INSTANTIATE_HERM_GPU

#endif // DDLA_HAS_GPU

} // namespace lapack_impl
} // namespace ddla
