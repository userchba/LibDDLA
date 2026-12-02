#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"
#include "checks.h"

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void tpsv_check(
    const DdlaHandle_t& handle, char& uplo, char& trans, char& diag, int n, int incx)
{
    triangular_flags<Backend>(handle, "tpsv", uplo, trans, diag, n, incx);
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::tpsv_check<B, T>(const DdlaHandle_t&, char&, char&, char&, int, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
