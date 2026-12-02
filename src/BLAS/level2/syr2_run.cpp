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

template <class T> using VendorSignature = void(const char*, const int*, const T*,
    const T*, const int*, const T*, const int*, T*, const int*);
template <class T> struct Vendor;
DDLA_LEVEL2_BIND(float, ssyr2_, Ssyr2);
DDLA_LEVEL2_BIND(double, dsyr2_, Dsyr2);
#if DDLA_HAS_GPU
template <> struct Vendor<std::complex<float>> {
    DDLA_LEVEL2_GPU(std::complex<float>, Csyr2);
};
#endif
#if DDLA_HAS_GPU
template <> struct Vendor<std::complex<double>> {
    DDLA_LEVEL2_GPU(std::complex<double>, Zsyr2);
};
#endif

#if DDLA_HAS_GPU
using blas_impl::vendor_ptr;
#endif

} // namespace

namespace {

template <class T>
void cpu_complex_syr2(const DdlaHandle_t& h, char uplo, int n, const T& alpha,
                      const T* x, int incx, const T* y, int incy, T* A, int lda)
{
    // Standard BLAS supplies complex SYR2K. Positive strides describe 1-by-n
    // matrices with ld = stride. Reversed vectors use two AXPYs per stored
    // column, without packing.
    if (incx > 0 && incy > 0) {
        blas_impl::syr2k_run<DdlaBackend::CPU, T>(
            h, uplo, 'T', n, 1, alpha, x, incx, y, incy, T(1), A, lda);
        return;
    }
    const auto offset = [n](int i, int inc) -> std::ptrdiff_t {
        return (inc < 0 ? i - (n - 1) : i) * std::ptrdiff_t(inc);
    };
    for (int j = 0; j < n; ++j) {
        const int first = uplo == 'U' ? 0 : j;
        const int last = uplo == 'U' ? j : n - 1;
        T* column = A + std::ptrdiff_t(j) * lda + first;
        const T* xs = x + offset(incx < 0 ? last : first, incx);
        const T* ys = y + offset(incy < 0 ? last : first, incy);
        blas_impl::axpy_run<DdlaBackend::CPU, T>(
            h, last - first + 1, alpha * y[offset(j, incy)], xs, incx, column, 1);
        blas_impl::axpy_run<DdlaBackend::CPU, T>(
            h, last - first + 1, alpha * x[offset(j, incx)], ys, incy, column, 1);
    }
}

} // namespace

template <DdlaBackend Backend, typename T>
void syr2_run(
    const DdlaHandle_t& h, char uplo, int n, const T& alpha, const T* x, int incx, const T* y,
    int incy, T* A, int lda)
{
    if (n == 0 || alpha == T(0)) return;
    if constexpr (Backend == DdlaBackend::CPU && !std::is_arithmetic_v<T>)
        cpu_complex_syr2(h, uplo, n, alpha, x, incx, y, incy, A, lda);
    else
        dense_rank2<Backend, Vendor<T>>(h, uplo, n, alpha, x, incx, y, incy, A, lda);
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::syr2_run<B, T>(const DdlaHandle_t&, char, int, const T&, const T*, int, const T*, int, T*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
