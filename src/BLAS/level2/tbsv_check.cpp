#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"
#include "checks.h"

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void tbsv_check(
    const DdlaHandle_t& handle, char& uplo, char& trans, char& diag, int n, int incx, int k, int lda)
{
    triangular_flags<Backend>(handle, "tbsv", uplo, trans, diag, n, incx);
    if (k < 0 || lda <= k)
        throw std::invalid_argument("tbsv: invalid bandwidth or lda");
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::tbsv_check<B, T>(const DdlaHandle_t&, char&, char&, char&, int, int, int, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
