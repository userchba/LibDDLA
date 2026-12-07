#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"
#include "checks.h"

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void trsv_check(
    const DdlaHandle_t& handle, char& uplo, char& trans, char& diag, int n, int incx, int lda)
{
    triangular_flags<Backend>(handle, "trsv", uplo, trans, diag, n, incx);
    if (lda < std::max(1, n)) throw std::invalid_argument("trsv: invalid lda");
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::trsv_check<B, T>(const DdlaHandle_t&, char&, char&, char&, int, int, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
