#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"
#include "checks.h"

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void ger_check(
    const DdlaHandle_t& handle, int m, int n, int lda, int incx, int incy)
{
    detail::require_backend<Backend>(handle, "ger");
    if (m < 0 || n < 0 || lda < std::max(1, m) || !incx || !incy)
        throw std::invalid_argument("ger: invalid dimensions, lda or increment");
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::ger_check<B, T>(const DdlaHandle_t&, int, int, int, int, int)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, float); INSTANTIATE(B, double)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla
