#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"
#include "checks.h"

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
bool gemvBatched_check(
    const DdlaHandle_t& handle, char& trans, int m, int n, const T& alpha, const T* const Aarray[],
    int lda, const T* const xarray[], int incx, const T& beta, T* const yarray[], int incy,
    int batchCount)
{
    detail::require_backend<Backend>(handle, "gemvBatched");
    trans = detail::check_trans(trans);
    gemv_batch_dimensions(m, n, lda, incx, incy, batchCount);
    if (m == 0 || n == 0 || batchCount == 0 || (alpha == T(0) && beta == T(1))) return false;
    if (!Aarray || !xarray || !yarray) throw std::invalid_argument("gemvBatched: null pointer array");
    return true;
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template bool blas_impl::gemvBatched_check<B, T>(const DdlaHandle_t&, char&, int, int, const T&, const T* const*, int, const T* const*, int, const T&, T* const*, int, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
