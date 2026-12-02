#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "blas_enums.h"
#include "BLAS/vendor_scalar.h"
#include "vendor_bind.h"
#include "phases.h"

namespace ddla {
namespace blas_impl {

namespace {

template <class T> using VendorSignature = void(const char*, const int*, const typename real_type<T>::type*,
    const T*, const int*, T*, const int*);
template <class T> struct Vendor;
DDLA_LEVEL2_BIND(std::complex<float>, cher_, Cher);
DDLA_LEVEL2_BIND(std::complex<double>, zher_, Zher);

#if DDLA_HAS_GPU
using blas_impl::vendor_ptr;
#endif

} // namespace

template <DdlaBackend Backend, typename T>
void her_run(
    const DdlaHandle_t& h, char uplo, int n, const typename real_type<T>::type& alpha, const T* x,
    int incx, T* A, int lda)
{
    if (n == 0 || alpha == typename real_type<T>::type(0)) return;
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
    template void blas_impl::her_run<B, T>(const DdlaHandle_t&, char, int, const typename real_type<T>::type&, const T*, int, T*, int)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, std::complex<float>); INSTANTIATE(B, std::complex<double>)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla
