#include "ddla_connector.h"
#include "potrf_bottom_right_transform.h"
#include "ddla_stream.h"
#include "helpers.h"
#include "instantiate.h"

#include <cassert>
#include <complex>
#include <cstddef>

namespace ddla::detail
{

namespace
{

#if DDLA_HAS_GPU

constexpr int kTileSize = 16;

template <bool UpperToLower, typename T>
__global__ void reverse_triangle_kernel(int n, const T *src, int lds, T *dst, int ldd)
{
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int column = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= n || column >= n || (UpperToLower ? row < column : row > column))
        return;

    const int source_row = n - 1 - row;
    const int source_column = n - 1 - column;
    dst[row + static_cast<std::size_t>(column) * ldd] =
        src[source_row + static_cast<std::size_t>(source_column) * lds];
}

#endif // DDLA_HAS_GPU

template <bool UpperToLower, DdlaBackend Backend, typename T>
void reverse_triangle(const DdlaHandle_t &handle, int n, const T *src, int lds, T *dst, int ldd)
{
    assert(n >= 0);
    assert(lds >= (n > 0 ? n : 1));
    assert(ldd >= (n > 0 ? n : 1));
    if (n == 0)
        return;
    assert(src != nullptr);
    assert(dst != nullptr);

    if constexpr (Backend == DdlaBackend::CPU)
    {
        // dst(r, c) = src(n-1-r, n-1-c) over the lower (UpperToLower) or upper (!UpperToLower) triangle.
        for (int column = 0; column < n; ++column)
        {
            const int row_begin = UpperToLower ? column : 0;
            const int row_end = UpperToLower ? n : column + 1;
            for (int row = row_begin; row < row_end; ++row)
            {
                dst[row + static_cast<std::size_t>(column) * ldd] =
                    src[(n - 1 - row) + static_cast<std::size_t>(n - 1 - column) * lds];
            }
        }
    }
    else
    {
#if DDLA_HAS_GPU
        const gpuStream_t stream = static_cast<gpuStream_t>(handle->stream);
        using DeviceT = DeviceScalarT<T>;
        static_assert(sizeof(DeviceT) == sizeof(T));
        const dim3 threads(kTileSize, kTileSize);
        const dim3 blocks((n + kTileSize - 1) / kTileSize, (n + kTileSize - 1) / kTileSize);
        reverse_triangle_kernel<UpperToLower, DeviceT><<<blocks, threads, 0, stream>>>(
            n, reinterpret_cast<const DeviceT *>(src), lds, reinterpret_cast<DeviceT *>(dst), ldd);
        DDLA_CHECK(ddlaGetLastError(handle));
#endif
    }
}

} // namespace

template <DdlaBackend Backend, typename T>
void reverse_upper_to_lower(const DdlaHandle_t &handle, int n, const T *A, int lda, T *B, int ldb)
{
    reverse_triangle<true, Backend, T>(handle, n, A, lda, B, ldb);
}

template <DdlaBackend Backend, typename T>
void reverse_lower_to_upper(const DdlaHandle_t &handle, int n, const T *B, int ldb, T *A, int lda)
{
    reverse_triangle<false, Backend, T>(handle, n, B, ldb, A, lda);
}

#define INSTANTIATE_REVERSE(BACKEND, TYPE)                                                         \
    template void reverse_upper_to_lower<BACKEND, TYPE>(const DdlaHandle_t &, int, const TYPE *,   \
                                                        int, TYPE *, int);                         \
    template void reverse_lower_to_upper<BACKEND, TYPE>(const DdlaHandle_t &, int, const TYPE *,   \
                                                        int, TYPE *, int)

DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_REVERSE)

#undef INSTANTIATE_REVERSE

} // namespace ddla::detail
