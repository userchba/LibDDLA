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

#if DDLA_CPU_BLAS_IAMIN
extern "C" {
int isamin_(const int*, const float*, const int*);
int idamin_(const int*, const double*, const int*);
int icamin_(const int*, const std::complex<float>*, const int*);
int izamin_(const int*, const std::complex<double>*, const int*);
}
#endif

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void iamin_check(const DdlaHandle_t& h, int n, const T* x, int incx, int& result)
{
    detail::require_backend<Backend>(h, "iamin");
    if (n < 0) throw std::invalid_argument("iamin: negative length");
    if (n == 0) return;
    if (!x || incx <= 0)
        throw std::invalid_argument("iamin: invalid vector or stride");
}

template <DdlaBackend Backend, typename T>
void iamin_run(const DdlaHandle_t& h, int n, const T* x, int incx, int& result)
{
    if (n == 0) { result = 0; return; }
    if constexpr (Backend == DdlaBackend::CPU) {
#if DDLA_CPU_BLAS_IAMIN
        if constexpr (std::is_same_v<T, float>) result = isamin_(&n, x, &incx);
        else if constexpr (std::is_same_v<T, double>) result = idamin_(&n, x, &incx);
        else if constexpr (std::is_same_v<T, std::complex<float>>) result = icamin_(&n, x, &incx);
        else if constexpr (std::is_same_v<T, std::complex<double>>) result = izamin_(&n, x, &incx);
#else
        // Portable BLAS has no IAMIN; only this configuration needs a scan.
        const auto magnitude = [](const T& value) {
            if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
                return std::abs(value);
            else return std::abs(value.real()) + std::abs(value.imag());
        };
        auto minimum = magnitude(x[0]);
        result = 1;
        for (int i = 1; i < n; ++i) {
            const auto current = magnitude(x[std::size_t(i) * incx]);
            if (current < minimum) { minimum = current; result = i + 1; }
        }
#endif
    } else {
#if DDLA_HAS_GPU
        auto bh = static_cast<gpublasHandle_t>(h->blasH);
        detail::blas_host_pointer_mode_scope mode(bh);
        if constexpr (std::is_same_v<T, float>)
            BLAS_CHECK(gpublasIsamin(bh, n, x, incx, &result));
        else if constexpr (std::is_same_v<T, double>)
            BLAS_CHECK(gpublasIdamin(bh, n, x, incx, &result));
        else if constexpr (std::is_same_v<T, std::complex<float>>)
            BLAS_CHECK(gpublasIcamin(bh, n, (const gpublasComplex*)x, incx, &result));
        else if constexpr (std::is_same_v<T, std::complex<double>>)
            BLAS_CHECK(gpublasIzamin(bh, n, (const gpublasDoubleComplex*)x, incx, &result));
#endif
    }
}

} // namespace blas_impl

template <DdlaBackend Backend, typename T>
void iamin(const DdlaHandle_t& h, int n, const T* x, int incx, int& result)
{
    blas_impl::iamin_check<Backend, T>(h, n, x, incx, result);
    blas_impl::iamin_run<Backend, T>(h, n, x, incx, result);
}

#define INSTANTIATE(B, T) template void iamin<B, T>(const DdlaHandle_t& h, int n, const T* x, int incx, int& result)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

#define INSTANTIATE(B, T) template void blas_impl::iamin_check<B, T>(const DdlaHandle_t& h, int n, const T* x, int incx, int& result)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

#define INSTANTIATE(B, T) template void blas_impl::iamin_run<B, T>(const DdlaHandle_t& h, int n, const T* x, int incx, int& result)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
