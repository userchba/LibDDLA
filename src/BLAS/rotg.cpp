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
void srotg_(float*, float*, float*, float*);
void drotg_(double*, double*, double*, double*);
void crotg_(std::complex<float>*, std::complex<float>*, float*, std::complex<float>*);
void zrotg_(std::complex<double>*, std::complex<double>*, double*, std::complex<double>*);
}

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void rotg_check(const DdlaHandle_t& h, T* a, T* b, typename real_type<T>::type* c, T* s)
{
    detail::require_backend<Backend>(h, "rotg");
    if (!a || !b || !c || !s) throw std::invalid_argument("rotg: null scalar pointer");
}

template <DdlaBackend Backend, typename T>
void rotg_run(const DdlaHandle_t& h, T* a, T* b, typename real_type<T>::type* c, T* s)
{
    if constexpr (Backend == DdlaBackend::CPU) {
        if constexpr (std::is_same_v<T, float>) srotg_(a, b, c, s);
        else if constexpr (std::is_same_v<T, double>) drotg_(a, b, c, s);
        else if constexpr (std::is_same_v<T, std::complex<float>>) crotg_(a, b, c, s);
        else if constexpr (std::is_same_v<T, std::complex<double>>) zrotg_(a, b, c, s);
    } else {
#if DDLA_HAS_GPU
        auto bh = static_cast<gpublasHandle_t>(h->blasH);
        detail::blas_device_pointer_mode_scope mode(bh);
        if constexpr (std::is_same_v<T, float>)
            BLAS_CHECK(gpublasSrotg(bh, a, b, c, s));
        else if constexpr (std::is_same_v<T, double>)
            BLAS_CHECK(gpublasDrotg(bh, a, b, c, s));
        else if constexpr (std::is_same_v<T, std::complex<float>>)
            BLAS_CHECK(gpublasCrotg(bh, (gpublasComplex*)a, (gpublasComplex*)b, c, (gpublasComplex*)s));
        else if constexpr (std::is_same_v<T, std::complex<double>>)
            BLAS_CHECK(gpublasZrotg(bh, (gpublasDoubleComplex*)a, (gpublasDoubleComplex*)b, c, (gpublasDoubleComplex*)s));
#endif
    }
}

} // namespace blas_impl

template <DdlaBackend Backend, typename T>
void rotg(const DdlaHandle_t& h, T* a, T* b, typename real_type<T>::type* c, T* s)
{
    blas_impl::rotg_check<Backend, T>(h, a, b, c, s);
    blas_impl::rotg_run<Backend, T>(h, a, b, c, s);
}

#define INSTANTIATE(B, T) template void rotg<B, T>(const DdlaHandle_t& h, T* a, T* b, typename real_type<T>::type* c, T* s)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

#define INSTANTIATE(B, T) template void blas_impl::rotg_check<B, T>(const DdlaHandle_t& h, T* a, T* b, typename real_type<T>::type* c, T* s)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

#define INSTANTIATE(B, T) template void blas_impl::rotg_run<B, T>(const DdlaHandle_t& h, T* a, T* b, typename real_type<T>::type* c, T* s)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
