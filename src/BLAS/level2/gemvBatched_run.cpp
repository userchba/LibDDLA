#include "BLAS/blas_impl.h"
#include "instantiate.h"
#include "blas_enums.h"
#include "BLAS/vendor_scalar.h"
#include "vendor_bind.h"
#include "phases.h"
#include "host_threads.h"

namespace ddla {
namespace blas_impl {

namespace {

#if DDLA_HAS_GPU
template <class T> struct BatchedGemv;
#define GPU_BATCHED_GEMV(T, p) \
    template <> struct BatchedGemv<T> { \
        static constexpr auto pointers = DDLA_GPU_BLAS(p##gemvBatched); \
    };

GPU_BATCHED_GEMV(float, S)
GPU_BATCHED_GEMV(double, D)
GPU_BATCHED_GEMV(std::complex<float>, C)
GPU_BATCHED_GEMV(std::complex<double>, Z)
#undef GPU_BATCHED_GEMV
#endif

} // namespace

template <DdlaBackend Backend, typename T>
void gemvBatched_run(
    const DdlaHandle_t& handle, char trans, int m, int n, const T& alpha, const T* const Aarray[],
    int lda, const T* const xarray[], int incx, const T& beta, T* const yarray[], int incy,
    int batchCount)
{
    if constexpr (Backend == DdlaBackend::CPU) {
        detail::for_each_product(handle->host_threads, batchCount, [&](int i) {
            blas_impl::gemv_run<Backend, T>(handle, trans, m, n, alpha, Aarray[i], lda, xarray[i],
                                      incx, beta, yarray[i], incy);
        });
    } else {
#if DDLA_HAS_GPU
        using D = blas_impl::vendor_scalar_t<T>;
        using blas_impl::vendor_ptr;
        BLAS_CHECK(BatchedGemv<T>::pointers(static_cast<gpublasHandle_t>(handle->blasH),
            blas_impl::op(trans), m, n, vendor_ptr(&alpha),
            reinterpret_cast<const D* const*>(Aarray), lda,
            reinterpret_cast<const D* const*>(xarray), incx, vendor_ptr(&beta),
            reinterpret_cast<D* const*>(yarray), incy, batchCount));
#endif
    }
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::gemvBatched_run<B, T>(const DdlaHandle_t&, char, int, int, const T&, const T* const*, int, const T* const*, int, const T&, T* const*, int, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
