#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"

namespace ddla {
template <DdlaBackend Backend, typename T>
void gbmv(
    const DdlaHandle_t& handle, char trans, int m, int n, int kl, int ku, const T& alpha, const T* A,
    int lda, const T* x, int incx, const T& beta, T* y, int incy)
{
    blas_impl::gbmv_check<Backend, T>(handle, trans, m, n, kl, ku, lda, incx, incy);
    // The backend owns any scratch required by this operation.
    blas_impl::gbmv_run<Backend, T>(handle, trans, m, n, kl, ku, alpha, A, lda, x, incx, beta, y, incy);
}

#define INSTANTIATE(B, T) \
    template void gbmv<B, T>(const DdlaHandle_t&, char, int, int, int, int, const T&, const T*, int, const T*, int, const T&, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
