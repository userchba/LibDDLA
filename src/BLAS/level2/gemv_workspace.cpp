#include "BLAS/blas_impl.h"
#include "instantiate.h"

namespace ddla {
template <DdlaBackend Backend, typename T>
void gemv(
    const DdlaHandle_t& handle, char trans, int m, int n, const T& alpha, const T* A, int lda,
    const T* x, int incx, const T& beta, T* y, int incy)
{
    blas_impl::gemv_check<Backend, T>(handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
    // The backend owns any scratch required by this operation.
    blas_impl::gemv_run<Backend, T>(handle, trans, m, n, alpha, A, lda, x, incx, beta, y, incy);
}

#define INSTANTIATE(B, T) \
    template void gemv<B, T>(const DdlaHandle_t&, char, int, int, const T&, const T*, int, const T*, int, const T&, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
