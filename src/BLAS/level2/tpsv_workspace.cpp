#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"

namespace ddla {
template <DdlaBackend Backend, typename T>
void tpsv(
    const DdlaHandle_t& handle, char uplo, char trans, char diag, int n, const T* AP, T* x, int incx)
{
    blas_impl::tpsv_check<Backend, T>(handle, uplo, trans, diag, n, incx);
    if (!n) return;
    // The backend owns any scratch required by this operation.
    blas_impl::tpsv_run<Backend, T>(handle, uplo, trans, diag, n, AP, x, incx);
}

#define INSTANTIATE(B, T) \
    template void tpsv<B, T>(const DdlaHandle_t&, char, char, char, int, const T*, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
