#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"

namespace ddla {
template <DdlaBackend Backend, typename T>
void syr(
    const DdlaHandle_t& h, char uplo, int n, const T& alpha, const T* x, int incx, T* A, int lda)
{
    blas_impl::syr_check<Backend, T>(h, uplo, n, incx, lda);
    // The backend owns any scratch required by this operation.
    blas_impl::syr_run<Backend, T>(h, uplo, n, alpha, x, incx, A, lda);
}

#define INSTANTIATE(B, T) \
    template void syr<B, T>(const DdlaHandle_t&, char, int, const T&, const T*, int, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
