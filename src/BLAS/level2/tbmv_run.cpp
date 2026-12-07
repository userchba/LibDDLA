#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "blas_enums.h"
#include "BLAS/vendor_scalar.h"
#include "vendor_bind.h"
#include "phases.h"

namespace ddla {
namespace blas_impl {

namespace {

template <class T> using VendorSignature = void(const char*, const char*, const char*, const int*, const int*,
    const T*, const int*, T*, const int*);
template <class T> struct Vendor;
DDLA_LEVEL2_BIND(float, stbmv_, Stbmv);
DDLA_LEVEL2_BIND(double, dtbmv_, Dtbmv);
DDLA_LEVEL2_BIND(std::complex<float>, ctbmv_, Ctbmv);
DDLA_LEVEL2_BIND(std::complex<double>, ztbmv_, Ztbmv);

#if DDLA_HAS_GPU
using blas_impl::vendor_ptr;
#endif

} // namespace

template <DdlaBackend Backend, typename T>
void tbmv_run(
    const DdlaHandle_t& handle, char uplo, char trans, char diag, int n, int k, const T* A, int lda,
    T* x, int incx)
{
    if constexpr (Backend == DdlaBackend::CPU) {
        Vendor<T>::cpu(&uplo, &trans, &diag, &n, &k, A, &lda, x, &incx);
    } else {
#if DDLA_HAS_GPU
        BLAS_CHECK(Vendor<T>::gpu(static_cast<gpublasHandle_t>(handle->blasH),
            fill(uplo), op(trans), blas_impl::diag(diag), n, k, vendor_ptr(A), lda, vendor_ptr(x), incx));
#endif
    }
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::tbmv_run<B, T>(const DdlaHandle_t&, char, char, char, int, int, const T*, int, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
