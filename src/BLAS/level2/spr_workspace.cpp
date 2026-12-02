#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"

namespace ddla {
template <DdlaBackend Backend, typename T>
void spr(
    const DdlaHandle_t& h, char uplo, int n, const T& alpha, const T* x, int incx, T* A)
{
    blas_impl::spr_check<Backend, T>(h, uplo, n, incx);
    // The backend owns any scratch required by this operation.
    blas_impl::spr_run<Backend, T>(h, uplo, n, alpha, x, incx, A);
}

#define INSTANTIATE(B, T) \
    template void spr<B, T>(const DdlaHandle_t&, char, int, const T&, const T*, int, T*)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, float); INSTANTIATE(B, double)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla
