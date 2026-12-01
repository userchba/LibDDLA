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
void cblas_cdotu_sub(int, const void*, int, const void*, int, void*);
void cblas_zdotu_sub(int, const void*, int, const void*, int, void*);
}

namespace ddla {
namespace blas_impl {

template <DdlaBackend Backend, typename T>
void dotu_check(const DdlaHandle_t& h, int n, const T* x, int incx, const T* y, int incy, T* result)
{
    detail::require_backend<Backend>(h, "dotu");
    if (n < 0) throw std::invalid_argument("dotu: negative length");
    if (!result) throw std::invalid_argument("dotu: null result");
    if (n == 0) return;
    if (!x || incx <= 0 || !y || incy <= 0)
        throw std::invalid_argument("dotu: invalid vector or stride");
}

template <DdlaBackend Backend, typename T>
void dotu_run(const DdlaHandle_t& h, int n, const T* x, int incx, const T* y, int incy, T* result)
{
    if (n == 0) { DDLA_CHECK(ddlaMemset(h, result, 0, sizeof(T))); return; }
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>) {
        blas_impl::dotc_run<Backend, T>(h, n, x, incx, y, incy, result);
    } else if constexpr (Backend == DdlaBackend::CPU) {
        if constexpr (std::is_same_v<T, std::complex<float>>)
            cblas_cdotu_sub(n, x, incx, y, incy, result);
        else cblas_zdotu_sub(n, x, incx, y, incy, result);
    } else {
#if DDLA_HAS_GPU
        auto bh = static_cast<gpublasHandle_t>(h->blasH);
        detail::blas_device_pointer_mode_scope mode(bh);
        if constexpr (std::is_same_v<T, std::complex<float>>)
            BLAS_CHECK(gpublasCdotu(bh, n, (const gpublasComplex*)x, incx,
                                   (const gpublasComplex*)y, incy, (gpublasComplex*)result));
        else BLAS_CHECK(gpublasZdotu(bh, n, (const gpublasDoubleComplex*)x, incx,
                                    (const gpublasDoubleComplex*)y, incy, (gpublasDoubleComplex*)result));
#endif
    }
}

} // namespace blas_impl

template <DdlaBackend Backend, typename T>
void dotu(const DdlaHandle_t& h, int n, const T* x, int incx, const T* y, int incy, T* result)
{
    blas_impl::dotu_check<Backend, T>(h, n, x, incx, y, incy, result);
    blas_impl::dotu_run<Backend, T>(h, n, x, incx, y, incy, result);
}

#define INSTANTIATE(B, T) template void dotu<B, T>(const DdlaHandle_t& h, int n, const T* x, int incx, const T* y, int incy, T* result)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

#define INSTANTIATE(B, T) template void blas_impl::dotu_check<B, T>(const DdlaHandle_t& h, int n, const T* x, int incx, const T* y, int incy, T* result)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

#define INSTANTIATE(B, T) template void blas_impl::dotu_run<B, T>(const DdlaHandle_t& h, int n, const T* x, int incx, const T* y, int incy, T* result)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
