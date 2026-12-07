#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "blas_enums.h"
#include "BLAS/vendor_scalar.h"
#include "vendor_bind.h"
#include "phases.h"
#include "dense_vendor.h"

namespace ddla {
namespace blas_impl {

namespace {

template <class T> using VendorSignature = void(const char*, const int*, const T*, const T*,
    const int*, const T*, const int*, const T*, T*, const int*);
template <class T> struct Vendor;
DDLA_LEVEL2_BIND(float, ssymv_, Ssymv);
DDLA_LEVEL2_BIND(double, dsymv_, Dsymv);
DDLA_LEVEL2_BIND(std::complex<float>, csymv_, Csymv);
DDLA_LEVEL2_BIND(std::complex<double>, zsymv_, Zsymv);

#if DDLA_HAS_GPU
using blas_impl::vendor_ptr;
#endif

} // namespace

template <DdlaBackend Backend, typename T>
void symv_run(
    const DdlaHandle_t& h, char uplo, int n, const T& alpha, const T* A, int lda, const T* x, int incx,
    const T& beta, T* y, int incy)
{
    if (n == 0 || (alpha == T(0) && beta == T(1))) return;
    dense_mv<Backend, Vendor<T>>(h, uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::symv_run<B, T>(const DdlaHandle_t&, char, int, const T&, const T*, int, const T*, int, const T&, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
