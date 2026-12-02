#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "blas_enums.h"
#include "require_backend.h"

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void her2_check(
    const DdlaHandle_t& handle,
    char uplo,
    int n,
    const T& alpha,
    const T* x, int incx,
    const T* y, int incy,
    T* A, int lda)
{
    detail::require_backend<Backend>(handle, "her2");

    if constexpr (Backend == DdlaBackend::GPU) {
        (void)detail::check_uplo(uplo);
    }
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::her2_check<B, T>(const DdlaHandle_t&, char, int, const T&, const T*, int, const T*, int, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
