#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "phases.h"
#include "checks.h"

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void hpr2_check(
    const DdlaHandle_t& h, char& uplo, int n, int incx, int incy)
{
    uplo = structured_uplo<Backend>(h, "hpr2", uplo, n, incx, incy);
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::hpr2_check<B, T>(const DdlaHandle_t&, char&, int, int, int)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, std::complex<float>); INSTANTIATE(B, std::complex<double>)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla
