#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"

namespace ddla {
template <DdlaBackend Backend, typename T>
void gemvBatched(
    const DdlaHandle_t& handle, char trans, int m, int n, const T& alpha, const T* const Aarray[],
    int lda, const T* const xarray[], int incx, const T& beta, T* const yarray[], int incy,
    int batchCount)
{
    if (!blas_impl::gemvBatched_check<Backend, T>(handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount)) return;
    // The backend owns any scratch required by this operation.
    blas_impl::gemvBatched_run<Backend, T>(handle, trans, m, n, alpha, Aarray, lda, xarray, incx, beta, yarray, incy, batchCount);
}

#define INSTANTIATE(B, T) \
    template void gemvBatched<B, T>(const DdlaHandle_t&, char, int, int, const T&, const T* const*, int, const T* const*, int, const T&, T* const*, int, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
