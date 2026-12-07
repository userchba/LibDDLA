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
void srotm_(const int*, float*, const int*, float*, const int*, const float*);
void drotm_(const int*, double*, const int*, double*, const int*, const double*);
}

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void rotm_check(const DdlaHandle_t& h, int n, T* x, int incx, T* y, int incy, const T* param)
{
    detail::require_backend<Backend>(h, "rotm");
    if (n < 0) throw std::invalid_argument("rotm: negative length");
    if (n == 0) return;
    if (!x || incx <= 0 || !y || incy <= 0)
        throw std::invalid_argument("rotm: invalid vector or stride");
    if (!param) throw std::invalid_argument("rotm: null parameter array");
}

template <DdlaBackend Backend, typename T>
void rotm_run(const DdlaHandle_t& h, int n, T* x, int incx, T* y, int incy, const T* param)
{
    if (n == 0) return;
    if constexpr (Backend == DdlaBackend::CPU) {
        if constexpr (std::is_same_v<T, float>) srotm_(&n, x, &incx, y, &incy, param);
        else drotm_(&n, x, &incx, y, &incy, param);
    } else {
#if DDLA_HAS_GPU
        auto bh = static_cast<gpublasHandle_t>(h->blasH);
        detail::blas_host_pointer_mode_scope mode(bh);
        if constexpr (std::is_same_v<T, float>) BLAS_CHECK(gpublasSrotm(bh, n, x, incx, y, incy, param));
        else BLAS_CHECK(gpublasDrotm(bh, n, x, incx, y, incy, param));
#endif
    }
}

} // namespace blas_impl

template <DdlaBackend Backend, typename T>
void rotm(const DdlaHandle_t& h, int n, T* x, int incx, T* y, int incy, const T* param)
{
    blas_impl::rotm_check<Backend, T>(h, n, x, incx, y, incy, param);
    blas_impl::rotm_run<Backend, T>(h, n, x, incx, y, incy, param);
}

#define INSTANTIATE(B, T) template void rotm<B, T>(const DdlaHandle_t& h, int n, T* x, int incx, T* y, int incy, const T* param)
#define INSTANTIATE_REAL(B) INSTANTIATE(B, float); INSTANTIATE(B, double)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_REAL)
#undef INSTANTIATE_REAL
#undef INSTANTIATE

#define INSTANTIATE(B, T) template void blas_impl::rotm_check<B, T>(const DdlaHandle_t& h, int n, T* x, int incx, T* y, int incy, const T* param)
#define INSTANTIATE_REAL(B) INSTANTIATE(B, float); INSTANTIATE(B, double)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_REAL)
#undef INSTANTIATE_REAL
#undef INSTANTIATE

#define INSTANTIATE(B, T) template void blas_impl::rotm_run<B, T>(const DdlaHandle_t& h, int n, T* x, int incx, T* y, int incy, const T* param)
#define INSTANTIATE_REAL(B) INSTANTIATE(B, float); INSTANTIATE(B, double)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_REAL)
#undef INSTANTIATE_REAL
#undef INSTANTIATE

} // namespace ddla
