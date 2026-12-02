#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"

namespace ddla {
template <DdlaBackend Backend, typename T>
void hpmv(
    const DdlaHandle_t& h, char uplo, int n, const T& alpha, const T* A, const T* x, int incx,
    const T& beta, T* y, int incy)
{
    blas_impl::hpmv_check<Backend, T>(h, uplo, n, incx, incy);
    // The backend owns any scratch required by this operation.
    blas_impl::hpmv_run<Backend, T>(h, uplo, n, alpha, A, x, incx, beta, y, incy);
}

#define INSTANTIATE(B, T) \
    template void hpmv<B, T>(const DdlaHandle_t&, char, int, const T&, const T*, const T*, int, const T&, T*, int)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, std::complex<float>); INSTANTIATE(B, std::complex<double>)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla
