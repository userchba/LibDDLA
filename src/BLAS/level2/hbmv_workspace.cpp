#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"

namespace ddla {
template <DdlaBackend Backend, typename T>
void hbmv(
    const DdlaHandle_t& h, char uplo, int n, int k, const T& alpha, const T* A, int lda, const T* x,
    int incx, const T& beta, T* y, int incy)
{
    blas_impl::hbmv_check<Backend, T>(h, uplo, n, incx, incy, k, lda);
    // The backend owns any scratch required by this operation.
    blas_impl::hbmv_run<Backend, T>(h, uplo, n, k, alpha, A, lda, x, incx, beta, y, incy);
}

#define INSTANTIATE(B, T) \
    template void hbmv<B, T>(const DdlaHandle_t&, char, int, int, const T&, const T*, int, const T*, int, const T&, T*, int)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, std::complex<float>); INSTANTIATE(B, std::complex<double>)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla
