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
void srot_(const int*, float*, const int*, float*, const int*, const float*, const float*);
void drot_(const int*, double*, const int*, double*, const int*, const double*, const double*);
void crot_(const int*, std::complex<float>*, const int*, std::complex<float>*, const int*, const float*, const std::complex<float>*);
void zrot_(const int*, std::complex<double>*, const int*, std::complex<double>*, const int*, const double*, const std::complex<double>*);
}

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void rot_check(const DdlaHandle_t& h, int n, T* x, int incx, T* y, int incy, const typename real_type<T>::type& c, const T& s)
{
    detail::require_backend<Backend>(h, "rot");
    if (n < 0) throw std::invalid_argument("rot: negative length");
    if (n == 0) return;
    if (!x || incx <= 0 || !y || incy <= 0)
        throw std::invalid_argument("rot: invalid vector or stride");
}

template <DdlaBackend Backend, typename T>
void rot_run(const DdlaHandle_t& h, int n, T* x, int incx, T* y, int incy, const typename real_type<T>::type& c, const T& s)
{
    if (n == 0) return;
    if constexpr (Backend == DdlaBackend::CPU) {
        if constexpr (std::is_same_v<T, float>) srot_(&n, x, &incx, y, &incy, &c, &s);
        else if constexpr (std::is_same_v<T, double>) drot_(&n, x, &incx, y, &incy, &c, &s);
        else if constexpr (std::is_same_v<T, std::complex<float>>) crot_(&n, x, &incx, y, &incy, &c, &s);
        else if constexpr (std::is_same_v<T, std::complex<double>>) zrot_(&n, x, &incx, y, &incy, &c, &s);
    } else {
#if DDLA_HAS_GPU
        auto bh = static_cast<gpublasHandle_t>(h->blasH);
        detail::blas_host_pointer_mode_scope mode(bh);
        if constexpr (std::is_same_v<T, float>)
            BLAS_CHECK(gpublasSrot(bh, n, x, incx, y, incy, &c, &s));
        else if constexpr (std::is_same_v<T, double>)
            BLAS_CHECK(gpublasDrot(bh, n, x, incx, y, incy, &c, &s));
        else if constexpr (std::is_same_v<T, std::complex<float>>)
            BLAS_CHECK(gpublasCrot(bh, n, (gpublasComplex*)x, incx, (gpublasComplex*)y, incy, &c, (const gpublasComplex*)&s));
        else if constexpr (std::is_same_v<T, std::complex<double>>)
            BLAS_CHECK(gpublasZrot(bh, n, (gpublasDoubleComplex*)x, incx, (gpublasDoubleComplex*)y, incy, &c, (const gpublasDoubleComplex*)&s));
#endif
    }
}

} // namespace blas_impl

template <DdlaBackend Backend, typename T>
void rot(const DdlaHandle_t& h, int n, T* x, int incx, T* y, int incy, const typename real_type<T>::type& c, const T& s)
{
    blas_impl::rot_check<Backend, T>(h, n, x, incx, y, incy, c, s);
    blas_impl::rot_run<Backend, T>(h, n, x, incx, y, incy, c, s);
}

#define INSTANTIATE(B, T) template void rot<B, T>(const DdlaHandle_t& h, int n, T* x, int incx, T* y, int incy, const typename real_type<T>::type& c, const T& s)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

#define INSTANTIATE(B, T) template void blas_impl::rot_check<B, T>(const DdlaHandle_t& h, int n, T* x, int incx, T* y, int incy, const typename real_type<T>::type& c, const T& s)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

#define INSTANTIATE(B, T) template void blas_impl::rot_run<B, T>(const DdlaHandle_t& h, int n, T* x, int incx, T* y, int incy, const typename real_type<T>::type& c, const T& s)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
