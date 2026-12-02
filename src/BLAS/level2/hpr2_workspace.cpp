#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"

namespace ddla {
template <DdlaBackend Backend, typename T>
void hpr2(
    const DdlaHandle_t& h, char uplo, int n, const T& alpha, const T* x, int incx, const T* y,
    int incy, T* A)
{
    blas_impl::hpr2_check<Backend, T>(h, uplo, n, incx, incy);
    // The backend owns any scratch required by this operation.
    blas_impl::hpr2_run<Backend, T>(h, uplo, n, alpha, x, incx, y, incy, A);
}

#define INSTANTIATE(B, T) \
    template void hpr2<B, T>(const DdlaHandle_t&, char, int, const T&, const T*, int, const T*, int, T*)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, std::complex<float>); INSTANTIATE(B, std::complex<double>)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla
