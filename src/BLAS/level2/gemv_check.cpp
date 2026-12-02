#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "blas_enums.h"
#include "require_backend.h"

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void gemv_check(
    const DdlaHandle_t& handle,
    char trans, int m, int n,
    const T& alpha,
    const T* A, int lda,
    const T* x, int incx,
    const T& beta,
    T* y, int incy)
{
    detail::require_backend<Backend>(handle, "gemv");

    if constexpr (Backend == DdlaBackend::GPU) {
        (void)detail::check_trans(trans);
    }
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::gemv_check<B, T>(const DdlaHandle_t&, char, int, int, const T&, const T*, int, const T*, int, const T&, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
