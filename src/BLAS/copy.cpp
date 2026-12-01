#include "blas_impl.h"
#include <ddla/ddla.h>
#include "blas_pointer_mode.h"
#include "ddla_connector.h"
#include "ddla_stream.h"
#include "instantiate.h"
#include "require_backend.h"

#include <complex>
#include <stdexcept>
#include <type_traits>

extern "C" {
void scopy_(const int*, const float*, const int*, float*, const int*);
void dcopy_(const int*, const double*, const int*, double*, const int*);
void ccopy_(const int*, const std::complex<float>*, const int*, std::complex<float>*, const int*);
void zcopy_(const int*, const std::complex<double>*, const int*, std::complex<double>*, const int*);
}

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void copy_check(const DdlaHandle_t& h, int n, const T* x, int incx, T* y, int incy)
{
    detail::require_backend<Backend>(h, "copy");
    if (n < 0) throw std::invalid_argument("copy: negative length");
    if (n == 0) return;
    if (!x || incx <= 0 || !y || incy <= 0)
        throw std::invalid_argument("copy: invalid vector or stride");
}

template <DdlaBackend Backend, typename T>
void copy_run(const DdlaHandle_t& h, int n, const T* x, int incx, T* y, int incy)
{
    if (n == 0 || (x == y && incx == incy)) return;
    if constexpr (std::is_same_v<T, int>) {
        DDLA_CHECK(ddlaMemcpy2D(h, y, std::size_t(incy) * sizeof(T),
                               x, std::size_t(incx) * sizeof(T), sizeof(T), n));
    } else if constexpr (Backend == DdlaBackend::CPU) {
        if constexpr (std::is_same_v<T, float>) scopy_(&n, x, &incx, y, &incy);
        else if constexpr (std::is_same_v<T, double>) dcopy_(&n, x, &incx, y, &incy);
        else if constexpr (std::is_same_v<T, std::complex<float>>) ccopy_(&n, x, &incx, y, &incy);
        else if constexpr (std::is_same_v<T, std::complex<double>>) zcopy_(&n, x, &incx, y, &incy);
    } else {
#if DDLA_HAS_GPU
        auto bh = static_cast<gpublasHandle_t>(h->blasH);
        if constexpr (std::is_same_v<T, float>)
            BLAS_CHECK(gpublasScopy(bh, n, x, incx, y, incy));
        else if constexpr (std::is_same_v<T, double>)
            BLAS_CHECK(gpublasDcopy(bh, n, x, incx, y, incy));
        else if constexpr (std::is_same_v<T, std::complex<float>>)
            BLAS_CHECK(gpublasCcopy(bh, n, (const gpublasComplex*)x, incx, (gpublasComplex*)y, incy));
        else if constexpr (std::is_same_v<T, std::complex<double>>)
            BLAS_CHECK(gpublasZcopy(bh, n, (const gpublasDoubleComplex*)x, incx, (gpublasDoubleComplex*)y, incy));
#endif
    }
}

} // namespace blas_impl

template <DdlaBackend Backend, typename T>
void copy(const DdlaHandle_t& h, int n, const T* x, int incx, T* y, int incy)
{
    blas_impl::copy_check<Backend, T>(h, n, x, incx, y, incy);
    blas_impl::copy_run<Backend, T>(h, n, x, incx, y, incy);
}

#define INSTANTIATE(B, T) template void copy<B, T>(const DdlaHandle_t& h, int n, const T* x, int incx, T* y, int incy)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#define INSTANTIATE_INT(B) INSTANTIATE(B, int)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_INT)
#undef INSTANTIATE_INT
#undef INSTANTIATE

#define INSTANTIATE(B, T) template void blas_impl::copy_check<B, T>(const DdlaHandle_t& h, int n, const T* x, int incx, T* y, int incy)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#define INSTANTIATE_INT(B) INSTANTIATE(B, int)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_INT)
#undef INSTANTIATE_INT
#undef INSTANTIATE

#define INSTANTIATE(B, T) template void blas_impl::copy_run<B, T>(const DdlaHandle_t& h, int n, const T* x, int incx, T* y, int incy)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#define INSTANTIATE_INT(B) INSTANTIATE(B, int)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_INT)
#undef INSTANTIATE_INT
#undef INSTANTIATE

} // namespace ddla
