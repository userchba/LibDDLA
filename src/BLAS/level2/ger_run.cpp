#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "blas_enums.h"
#include "BLAS/vendor_scalar.h"
#include "vendor_bind.h"
#include "phases.h"

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void ger_run(
    const DdlaHandle_t& handle, int m, int n, const T& alpha, const T* x, int incx, const T* y,
    int incy, T* A, int lda)
{
    if (!m || !n || alpha == T(0)) return;
    blas_impl::geru_run<Backend, T>(handle, m, n, alpha, x, incx, y, incy, A, lda);
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::ger_run<B, T>(const DdlaHandle_t&, int, int, const T&, const T*, int, const T*, int, T*, int)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, float); INSTANTIATE(B, double)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla
