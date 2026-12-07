#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "blas_enums.h"
#include "require_backend.h"

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void trmv_check(
    const DdlaHandle_t& handle,
    char uplo, char trans, char diag,
    int n,
    const T* A, int lda,
    T* x, int incx)
{
    detail::require_backend<Backend>(handle, "trmv");

    if constexpr (Backend == DdlaBackend::GPU) {
        (void)detail::check_uplo(uplo);
        (void)detail::check_trans(trans);
        (void)detail::check_diag(diag);
    }
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::trmv_check<B, T>(const DdlaHandle_t&, char, char, char, int, const T*, int, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
