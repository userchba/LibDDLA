#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"

namespace ddla {
template <DdlaBackend Backend, typename T>
void ger(
    const DdlaHandle_t& handle, int m, int n, const T& alpha, const T* x, int incx, const T* y,
    int incy, T* A, int lda)
{
    blas_impl::ger_check<Backend, T>(handle, m, n, lda, incx, incy);
    // The backend owns any scratch required by this operation.
    blas_impl::ger_run<Backend, T>(handle, m, n, alpha, x, incx, y, incy, A, lda);
}

#define INSTANTIATE(B, T) \
    template void ger<B, T>(const DdlaHandle_t&, int, int, const T&, const T*, int, const T*, int, T*, int)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, float); INSTANTIATE(B, double)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla
