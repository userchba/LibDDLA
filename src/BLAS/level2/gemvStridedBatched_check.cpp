#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"
#include "checks.h"
#include <limits>

namespace ddla {
namespace blas_impl {
namespace {

template <class T>
void check_stride(long long stride, int count)
{
    if (stride == 0)
        throw std::invalid_argument("gemvStridedBatched: batch strides must be nonzero");
    if (count < 2) return;
    // Every batch base pointer must stay within the addressable object. Avoid
    // taking abs(stride), which would overflow for LLONG_MIN.
    constexpr auto max_elements = std::numeric_limits<std::ptrdiff_t>::max() /
                                  static_cast<std::ptrdiff_t>(sizeof(T));
    const auto limit = max_elements / (count - 1);
    if (stride > limit || stride < -limit)
        throw std::invalid_argument("gemvStridedBatched: batch offset exceeds addressable size");
}

} // namespace

template <DdlaBackend Backend, typename T>
bool gemvStridedBatched_check(
    const DdlaHandle_t& handle, char& trans, int m, int n, const T& alpha, const T* A, int lda,
    long long strideA, const T* x, int incx, long long stridex, const T& beta, T* y, int incy,
    long long stridey, int batchCount)
{
    detail::require_backend<Backend>(handle, "gemvStridedBatched");
    trans = detail::check_trans(trans);
    gemv_batch_dimensions(m, n, lda, incx, incy, batchCount);
    if (m == 0 || n == 0 || batchCount == 0 || (alpha == T(0) && beta == T(1))) return false;
    check_stride<T>(strideA, batchCount);
    check_stride<T>(stridex, batchCount);
    check_stride<T>(stridey, batchCount);
    if (!A || !x || !y) throw std::invalid_argument("gemvStridedBatched: null matrix or vector");
    return true;
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template bool blas_impl::gemvStridedBatched_check<B, T>(const DdlaHandle_t&, char&, int, int, const T&, const T*, int, long long, const T*, int, long long, const T&, T*, int, long long, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
