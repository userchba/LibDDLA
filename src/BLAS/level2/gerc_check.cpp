#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "blas_enums.h"
#include "require_backend.h"

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void gerc_check(const DdlaHandle_t& handle, int m, int n,
          const T& alpha, const T* x, int incx,
          const T* y, int incy, T* A, int lda)
{
    detail::require_backend<Backend>(handle, "gerc");

    if (m <= 0 || n <= 0) return;

    if constexpr (Backend == DdlaBackend::CPU) {
        if (incx == 0 || incy == 0) throw std::runtime_error("gerc: incx and incy must be nonzero");
    }
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::gerc_check<B, T>(const DdlaHandle_t&, int, int, const T&, const T*, int, const T*, int, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
