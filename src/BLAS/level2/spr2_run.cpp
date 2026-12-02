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
    const T*, const int*, const T*, const int*, T*);
template <class T> struct Vendor;
DDLA_LEVEL2_BIND(float, sspr2_, Sspr2);
DDLA_LEVEL2_BIND(double, dspr2_, Dspr2);

#if DDLA_HAS_GPU
using blas_impl::vendor_ptr;
#endif

} // namespace

template <DdlaBackend Backend, typename T>
void spr2_run(
    const DdlaHandle_t& h, char uplo, int n, const T& alpha, const T* x, int incx, const T* y,
    int incy, T* A)
{
    if (n == 0 || alpha == T(0)) return;
    if constexpr (Backend == DdlaBackend::CPU) {
        Vendor<T>::cpu(&uplo, &n, &alpha, x, &incx, y, &incy, A);
    } else {
#if DDLA_HAS_GPU
        BLAS_CHECK(Vendor<T>::gpu(static_cast<gpublasHandle_t>(h->blasH),
            blas_impl::fill(uplo), n, vendor_ptr(&alpha), vendor_ptr(x), incx, vendor_ptr(y), incy, vendor_ptr(A)));
#endif
    }
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::spr2_run<B, T>(const DdlaHandle_t&, char, int, const T&, const T*, int, const T*, int, T*)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, float); INSTANTIATE(B, double)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla
