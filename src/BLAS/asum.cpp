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
float sasum_(const int*, const float*, const int*);
double dasum_(const int*, const double*, const int*);
float scasum_(const int*, const std::complex<float>*, const int*);
double dzasum_(const int*, const std::complex<double>*, const int*);
}

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void asum_check(const DdlaHandle_t& h, int n, const T* x, int incx, typename real_type<T>::type* result)
{
    detail::require_backend<Backend>(h, "asum");
    if (n < 0) throw std::invalid_argument("asum: negative length");
    if (!result) throw std::invalid_argument("asum: null result");
    if (n == 0) return;
    if (!x || incx <= 0)
        throw std::invalid_argument("asum: invalid vector or stride");
}

template <DdlaBackend Backend, typename T>
void asum_run(const DdlaHandle_t& h, int n, const T* x, int incx, typename real_type<T>::type* result)
{
    if (n == 0) {
        DDLA_CHECK(ddlaMemset(h, result, 0, sizeof(typename real_type<T>::type)));
        return;
    }
    if constexpr (Backend == DdlaBackend::CPU) {
        if constexpr (std::is_same_v<T, float>) *result = sasum_(&n, x, &incx);
        else if constexpr (std::is_same_v<T, double>) *result = dasum_(&n, x, &incx);
        else if constexpr (std::is_same_v<T, std::complex<float>>) *result = scasum_(&n, x, &incx);
        else if constexpr (std::is_same_v<T, std::complex<double>>) *result = dzasum_(&n, x, &incx);
    } else {
#if DDLA_HAS_GPU
        auto bh = static_cast<gpublasHandle_t>(h->blasH);
        detail::blas_device_pointer_mode_scope mode(bh);
        if constexpr (std::is_same_v<T, float>)
            BLAS_CHECK(gpublasSasum(bh, n, x, incx, result));
        else if constexpr (std::is_same_v<T, double>)
            BLAS_CHECK(gpublasDasum(bh, n, x, incx, result));
        else if constexpr (std::is_same_v<T, std::complex<float>>)
            BLAS_CHECK(gpublasScasum(bh, n, (const gpublasComplex*)x, incx, result));
        else if constexpr (std::is_same_v<T, std::complex<double>>)
            BLAS_CHECK(gpublasDzasum(bh, n, (const gpublasDoubleComplex*)x, incx, result));
#endif
    }
}

} // namespace blas_impl

template <DdlaBackend Backend, typename T>
void asum(const DdlaHandle_t& h, int n, const T* x, int incx, typename real_type<T>::type* result)
{
    blas_impl::asum_check<Backend, T>(h, n, x, incx, result);
    blas_impl::asum_run<Backend, T>(h, n, x, incx, result);
}

#define INSTANTIATE(B, T) template void asum<B, T>(const DdlaHandle_t& h, int n, const T* x, int incx, typename real_type<T>::type* result)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

#define INSTANTIATE(B, T) template void blas_impl::asum_check<B, T>(const DdlaHandle_t& h, int n, const T* x, int incx, typename real_type<T>::type* result)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

#define INSTANTIATE(B, T) template void blas_impl::asum_run<B, T>(const DdlaHandle_t& h, int n, const T* x, int incx, typename real_type<T>::type* result)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
