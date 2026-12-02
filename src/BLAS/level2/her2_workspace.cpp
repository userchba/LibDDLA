#include "BLAS/blas_impl.h"
#include "instantiate.h"

namespace ddla {
template <DdlaBackend Backend, typename T>
void her2(
    const DdlaHandle_t& handle, char uplo, int n, const T& alpha, const T* x, int incx, const T* y,
    int incy, T* A, int lda)
{
    blas_impl::her2_check<Backend, T>(handle, uplo, n, alpha, x, incx, y, incy, A, lda);
    // The backend owns any scratch required by this operation.
    blas_impl::her2_run<Backend, T>(handle, uplo, n, alpha, x, incx, y, incy, A, lda);
}

#define INSTANTIATE(B, T) \
    template void her2<B, T>(const DdlaHandle_t&, char, int, const T&, const T*, int, const T*, int, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
