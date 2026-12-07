#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "blas_enums.h"
#include "BLAS/vendor_scalar.h"
#include "vendor_bind.h"
#include "dense_vendor.h"

namespace ddla {
namespace blas_impl {

namespace {

template <class T> using VendorSignature = void(const char*, const int*, const T*,
    const T*, const int*, const T*, const int*, T*, const int*);
template <class T> struct Vendor;
DDLA_LEVEL2_BIND(float, ssyr2_, Ssyr2);
DDLA_LEVEL2_BIND(double, dsyr2_, Dsyr2);
DDLA_LEVEL2_BIND(std::complex<float>, cher2_, Cher2);
DDLA_LEVEL2_BIND(std::complex<double>, zher2_, Zher2);

#if DDLA_HAS_GPU
using blas_impl::vendor_ptr;
#endif

} // namespace

template <DdlaBackend Backend, typename T>
void her2_run(const DdlaHandle_t& h, char uplo, int n, const T& alpha,
              const T* x, int incx, const T* y, int incy, T* A, int lda)
{
    dense_rank2<Backend, Vendor<T>>(h, uplo, n, alpha, x, incx, y, incy, A, lda);
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::her2_run<B, T>(const DdlaHandle_t&, char, int, const T&, const T*, int, const T*, int, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
