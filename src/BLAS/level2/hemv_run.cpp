#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "blas_enums.h"
#include "BLAS/vendor_scalar.h"
#include "vendor_bind.h"
#include "dense_vendor.h"

namespace ddla {
namespace blas_impl {

namespace {

template <class T> using VendorSignature = void(const char*, const int*, const T*, const T*,
    const int*, const T*, const int*, const T*, T*, const int*);
template <class T> struct Vendor;
DDLA_LEVEL2_BIND(float, ssymv_, Ssymv);
DDLA_LEVEL2_BIND(double, dsymv_, Dsymv);
DDLA_LEVEL2_BIND(std::complex<float>, chemv_, Chemv);
DDLA_LEVEL2_BIND(std::complex<double>, zhemv_, Zhemv);

#if DDLA_HAS_GPU
using blas_impl::vendor_ptr;
#endif

} // namespace

template <DdlaBackend Backend, typename T>
void hemv_run(const DdlaHandle_t& h, char uplo, int n, const T& alpha,
              const T* A, int lda, const T* x, int incx, const T& beta, T* y, int incy)
{
    dense_mv<Backend, Vendor<T>>(h, uplo, n, alpha, A, lda, x, incx, beta, y, incy);
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::hemv_run<B, T>(const DdlaHandle_t&, char, int, const T&, const T*, int, const T*, int, const T&, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
