#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "blas_enums.h"
#include "BLAS/vendor_scalar.h"
#include "vendor_bind.h"
#include "phases.h"

namespace ddla {
namespace blas_impl {

namespace {

template <class T> using VendorSignature = void(const char*, const int*, const int*, const int*, const int*,
    const T*, const T*, const int*, const T*, const int*, const T*, T*, const int*);
template <class T> struct Vendor;
DDLA_LEVEL2_BIND(float, sgbmv_, Sgbmv);
DDLA_LEVEL2_BIND(double, dgbmv_, Dgbmv);
DDLA_LEVEL2_BIND(std::complex<float>, cgbmv_, Cgbmv);
DDLA_LEVEL2_BIND(std::complex<double>, zgbmv_, Zgbmv);

#if DDLA_HAS_GPU
using blas_impl::vendor_ptr;
#endif

} // namespace

template <DdlaBackend Backend, typename T>
void gbmv_run(
    const DdlaHandle_t& handle, char trans, int m, int n, int kl, int ku, const T& alpha, const T* A,
    int lda, const T* x, int incx, const T& beta, T* y, int incy)
{
    if (!m || !n || (alpha == T(0) && beta == T(1))) return;

    if constexpr (Backend == DdlaBackend::CPU) {
        Vendor<T>::cpu(&trans, &m, &n, &kl, &ku, &alpha, A, &lda, x, &incx, &beta, y, &incy);
    } else {
#if DDLA_HAS_GPU
        using blas_impl::vendor_ptr;
        BLAS_CHECK(Vendor<T>::gpu(static_cast<gpublasHandle_t>(handle->blasH), blas_impl::op(trans),
            m, n, kl, ku, vendor_ptr(&alpha), vendor_ptr(A), lda, vendor_ptr(x), incx,
            vendor_ptr(&beta), vendor_ptr(y), incy));
#endif
    }
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::gbmv_run<B, T>(const DdlaHandle_t&, char, int, int, int, int, const T&, const T*, int, const T*, int, const T&, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
