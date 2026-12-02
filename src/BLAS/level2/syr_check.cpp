#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"
#include "checks.h"

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void syr_check(
    const DdlaHandle_t& h, char& uplo, int n, int incx, int lda)
{
    uplo = structured_uplo<Backend>(h, "syr", uplo, n, incx);
    check_dense(n, lda);
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::syr_check<B, T>(const DdlaHandle_t&, char&, int, int, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
