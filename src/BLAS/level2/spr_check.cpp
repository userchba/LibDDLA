#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"
#include "checks.h"

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void spr_check(
    const DdlaHandle_t& h, char& uplo, int n, int incx)
{
    uplo = structured_uplo<Backend>(h, "spr", uplo, n, incx);
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::spr_check<B, T>(const DdlaHandle_t&, char&, int, int)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, float); INSTANTIATE(B, double)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla
