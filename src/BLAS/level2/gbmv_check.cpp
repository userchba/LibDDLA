#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"
#include "checks.h"

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void gbmv_check(
    const DdlaHandle_t& handle, char& trans, int m, int n, int kl, int ku, int lda, int incx, int incy)
{
    detail::require_backend<Backend>(handle, "gbmv");
    trans = detail::check_trans(trans);
    if (m < 0 || n < 0 || kl < 0 || ku < 0 || lda < 1LL + kl + ku || !incx || !incy)
        throw std::invalid_argument("gbmv: invalid dimensions, bandwidth, lda or increment");
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::gbmv_check<B, T>(const DdlaHandle_t&, char&, int, int, int, int, int, int, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
