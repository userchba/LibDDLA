#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"

namespace ddla {
template <DdlaBackend Backend, typename T>
void tbmv(
    const DdlaHandle_t& handle, char uplo, char trans, char diag, int n, int k, const T* A, int lda,
    T* x, int incx)
{
    blas_impl::tbmv_check<Backend, T>(handle, uplo, trans, diag, n, incx, k, lda);
    if (!n) return;
    // The backend owns any scratch required by this operation.
    blas_impl::tbmv_run<Backend, T>(handle, uplo, trans, diag, n, k, A, lda, x, incx);
}

#define INSTANTIATE(B, T) \
    template void tbmv<B, T>(const DdlaHandle_t&, char, char, char, int, int, const T*, int, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
