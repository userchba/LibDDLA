#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"

namespace ddla {
template <DdlaBackend Backend, typename T>
void her(
    const DdlaHandle_t& h, char uplo, int n, const typename real_type<T>::type& alpha, const T* x,
    int incx, T* A, int lda)
{
    blas_impl::her_check<Backend, T>(h, uplo, n, incx, lda);
    // The backend owns any scratch required by this operation.
    blas_impl::her_run<Backend, T>(h, uplo, n, alpha, x, incx, A, lda);
}

#define INSTANTIATE(B, T) \
    template void her<B, T>(const DdlaHandle_t&, char, int, const typename real_type<T>::type&, const T*, int, T*, int)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, std::complex<float>); INSTANTIATE(B, std::complex<double>)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla
