#include "BLAS/blas_impl.h"
#include "instantiate.h"

namespace ddla {
template <DdlaBackend Backend, typename T>
void geru(
    const DdlaHandle_t& handle, int m, int n, const T& alpha, const T* x, int incx, const T* y,
    int incy, T* A, int lda)
{
    blas_impl::geru_check<Backend, T>(handle, m, n, alpha, x, incx, y, incy, A, lda);
    // The backend owns any scratch required by this operation.
    blas_impl::geru_run<Backend, T>(handle, m, n, alpha, x, incx, y, incy, A, lda);
}

#define INSTANTIATE(B, T) \
    template void geru<B, T>(const DdlaHandle_t&, int, int, const T&, const T*, int, const T*, int, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
