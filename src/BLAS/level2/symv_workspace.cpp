#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"

namespace ddla {
template <DdlaBackend Backend, typename T>
void symv(
    const DdlaHandle_t& h, char uplo, int n, const T& alpha, const T* A, int lda, const T* x, int incx,
    const T& beta, T* y, int incy)
{
    blas_impl::symv_check<Backend, T>(h, uplo, n, incx, incy, lda);
    // The backend owns any scratch required by this operation.
    blas_impl::symv_run<Backend, T>(h, uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

#define INSTANTIATE(B, T) \
    template void symv<B, T>(const DdlaHandle_t&, char, int, const T&, const T*, int, const T*, int, const T&, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
