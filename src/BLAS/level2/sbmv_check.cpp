#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"
#include "checks.h"

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void sbmv_check(
    const DdlaHandle_t& h, char& uplo, int n, int incx, int incy, int k, int lda)
{
    uplo = structured_uplo<Backend>(h, "sbmv", uplo, n, incx, incy);
    check_band(k, lda);
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::sbmv_check<B, T>(const DdlaHandle_t&, char&, int, int, int, int, int)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, float); INSTANTIATE(B, double)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla
