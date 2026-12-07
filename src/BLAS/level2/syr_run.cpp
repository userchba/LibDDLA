#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "blas_enums.h"
#include "BLAS/vendor_scalar.h"
#include "vendor_bind.h"
#include "phases.h"

namespace ddla {
namespace blas_impl {

namespace {

template <class T> using VendorSignature = void(const char*, const int*, const T*,
    const T*, const int*, T*, const int*);
template <class T> struct Vendor;
DDLA_LEVEL2_BIND(float, ssyr_, Ssyr);
DDLA_LEVEL2_BIND(double, dsyr_, Dsyr);
DDLA_LEVEL2_BIND(std::complex<float>, csyr_, Csyr);
DDLA_LEVEL2_BIND(std::complex<double>, zsyr_, Zsyr);

#if DDLA_HAS_GPU
using blas_impl::vendor_ptr;
#endif

} // namespace

template <DdlaBackend Backend, typename T>
void syr_run(
    const DdlaHandle_t& h, char uplo, int n, const T& alpha, const T* x, int incx, T* A, int lda)
{
    if (n == 0 || alpha == T(0)) return;
    if constexpr (Backend == DdlaBackend::CPU) {
        Vendor<T>::cpu(&uplo, &n, &alpha, x, &incx, A, &lda);
    } else {
#if DDLA_HAS_GPU
        BLAS_CHECK(Vendor<T>::gpu(static_cast<gpublasHandle_t>(h->blasH),
            blas_impl::fill(uplo), n, vendor_ptr(&alpha), vendor_ptr(x), incx, vendor_ptr(A), lda));
#endif
    }
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::syr_run<B, T>(const DdlaHandle_t&, char, int, const T&, const T*, int, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
