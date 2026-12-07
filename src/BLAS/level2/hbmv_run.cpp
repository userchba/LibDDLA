#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "blas_enums.h"
#include "BLAS/vendor_scalar.h"
#include "vendor_bind.h"
#include "phases.h"

namespace ddla {
namespace blas_impl {

namespace {

template <class T> using VendorSignature = void(const char*, const int*, const int*, const T*,
    const T*, const int*, const T*, const int*, const T*, T*, const int*);
template <class T> struct Vendor;
DDLA_LEVEL2_BIND(std::complex<float>, chbmv_, Chbmv);
DDLA_LEVEL2_BIND(std::complex<double>, zhbmv_, Zhbmv);

#if DDLA_HAS_GPU
using blas_impl::vendor_ptr;
#endif

} // namespace

template <DdlaBackend Backend, typename T>
void hbmv_run(
    const DdlaHandle_t& h, char uplo, int n, int k, const T& alpha, const T* A, int lda, const T* x,
    int incx, const T& beta, T* y, int incy)
{
    if (n == 0 || (alpha == T(0) && beta == T(1))) return;
    if constexpr (Backend == DdlaBackend::CPU) {
        Vendor<T>::cpu(&uplo, &n, &k, &alpha, A, &lda, x, &incx, &beta, y, &incy);
    } else {
#if DDLA_HAS_GPU
        BLAS_CHECK(Vendor<T>::gpu(static_cast<gpublasHandle_t>(h->blasH),
            blas_impl::fill(uplo), n, k, vendor_ptr(&alpha), vendor_ptr(A), lda, vendor_ptr(x), incx, vendor_ptr(&beta), vendor_ptr(y), incy));
#endif
    }
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::hbmv_run<B, T>(const DdlaHandle_t&, char, int, int, const T&, const T*, int, const T*, int, const T&, T*, int)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, std::complex<float>); INSTANTIATE(B, std::complex<double>)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla
