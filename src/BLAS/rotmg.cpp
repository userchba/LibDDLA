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
void srotmg_(float*, float*, float*, const float*, float*);
void drotmg_(double*, double*, double*, const double*, double*);
}

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void rotmg_check(const DdlaHandle_t& h, T* d1, T* d2, T* x1, const T* y1, T* param)
{
    detail::require_backend<Backend>(h, "rotmg");
    if (!d1 || !d2 || !x1 || !y1 || !param)
        throw std::invalid_argument("rotmg: null scalar pointer");
}

template <DdlaBackend Backend, typename T>
void rotmg_run(const DdlaHandle_t& h, T* d1, T* d2, T* x1, const T* y1, T* param)
{
    if constexpr (Backend == DdlaBackend::CPU) {
        if constexpr (std::is_same_v<T, float>) srotmg_(d1, d2, x1, y1, param);
        else drotmg_(d1, d2, x1, y1, param);
    } else {
#if DDLA_HAS_GPU
        auto bh = static_cast<gpublasHandle_t>(h->blasH);
        detail::blas_device_pointer_mode_scope mode(bh);
        if constexpr (std::is_same_v<T, float>) BLAS_CHECK(gpublasSrotmg(bh, d1, d2, x1, y1, param));
        else BLAS_CHECK(gpublasDrotmg(bh, d1, d2, x1, y1, param));
#endif
    }
}

} // namespace blas_impl

template <DdlaBackend Backend, typename T>
void rotmg(const DdlaHandle_t& h, T* d1, T* d2, T* x1, const T* y1, T* param)
{
    blas_impl::rotmg_check<Backend, T>(h, d1, d2, x1, y1, param);
    blas_impl::rotmg_run<Backend, T>(h, d1, d2, x1, y1, param);
}

#define INSTANTIATE(B, T) template void rotmg<B, T>(const DdlaHandle_t& h, T* d1, T* d2, T* x1, const T* y1, T* param)
#define INSTANTIATE_REAL(B) INSTANTIATE(B, float); INSTANTIATE(B, double)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_REAL)
#undef INSTANTIATE_REAL
#undef INSTANTIATE

#define INSTANTIATE(B, T) template void blas_impl::rotmg_check<B, T>(const DdlaHandle_t& h, T* d1, T* d2, T* x1, const T* y1, T* param)
#define INSTANTIATE_REAL(B) INSTANTIATE(B, float); INSTANTIATE(B, double)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_REAL)
#undef INSTANTIATE_REAL
#undef INSTANTIATE

#define INSTANTIATE(B, T) template void blas_impl::rotmg_run<B, T>(const DdlaHandle_t& h, T* d1, T* d2, T* x1, const T* y1, T* param)
#define INSTANTIATE_REAL(B) INSTANTIATE(B, float); INSTANTIATE(B, double)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_REAL)
#undef INSTANTIATE_REAL
#undef INSTANTIATE

} // namespace ddla
