#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"

namespace ddla {
template <DdlaBackend Backend, typename T>
void syr2(
    const DdlaHandle_t& h, char uplo, int n, const T& alpha, const T* x, int incx, const T* y,
    int incy, T* A, int lda)
{
    blas_impl::syr2_check<Backend, T>(h, uplo, n, incx, incy, lda);
    // The backend owns any scratch required by this operation.
    blas_impl::syr2_run<Backend, T>(h, uplo, n, alpha, x, incx, y, incy, A, lda);
}

#define INSTANTIATE(B, T) \
    template void syr2<B, T>(const DdlaHandle_t&, char, int, const T&, const T*, int, const T*, int, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
