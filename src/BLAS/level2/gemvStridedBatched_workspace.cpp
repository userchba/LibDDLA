#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"

namespace ddla {
template <DdlaBackend Backend, typename T>
void gemvStridedBatched(
    const DdlaHandle_t& handle, char trans, int m, int n, const T& alpha, const T* A, int lda,
    long long strideA, const T* x, int incx, long long stridex, const T& beta, T* y, int incy,
    long long stridey, int batchCount)
{
    if (!blas_impl::gemvStridedBatched_check<Backend, T>(handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount)) return;
    // The backend owns any scratch required by this operation.
    blas_impl::gemvStridedBatched_run<Backend, T>(handle, trans, m, n, alpha, A, lda, strideA, x, incx, stridex, beta, y, incy, stridey, batchCount);
}

#define INSTANTIATE(B, T) \
    template void gemvStridedBatched<B, T>(const DdlaHandle_t&, char, int, int, const T&, const T*, int, long long, const T*, int, long long, const T&, T*, int, long long, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
