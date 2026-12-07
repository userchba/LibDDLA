#include "BLAS/blas_impl.h"
#include "instantiate.h"

namespace ddla {
template <DdlaBackend Backend, typename T>
void hemv(
    const DdlaHandle_t& handle, char uplo, int n, const T& alpha, const T* A, int lda, const T* x,
    int incx, const T& beta, T* y, int incy)
{
    blas_impl::hemv_check<Backend, T>(handle, uplo, n, alpha, A, lda, x, incx, beta, y, incy);
    // The backend owns any scratch required by this operation.
    blas_impl::hemv_run<Backend, T>(handle, uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

#define INSTANTIATE(B, T) \
    template void hemv<B, T>(const DdlaHandle_t&, char, int, const T&, const T*, int, const T*, int, const T&, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
