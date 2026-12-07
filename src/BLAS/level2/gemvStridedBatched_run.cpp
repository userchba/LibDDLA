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
        static constexpr auto strided = DDLA_GPU_BLAS(p##gemvStridedBatched); \
    };

GPU_BATCHED_GEMV(float, S)
GPU_BATCHED_GEMV(double, D)
GPU_BATCHED_GEMV(std::complex<float>, C)
GPU_BATCHED_GEMV(std::complex<double>, Z)
#undef GPU_BATCHED_GEMV
#endif

} // namespace

template <DdlaBackend Backend, typename T>
void gemvStridedBatched_run(
    const DdlaHandle_t& handle, char trans, int m, int n, const T& alpha, const T* A, int lda,
    long long strideA, const T* x, int incx, long long stridex, const T& beta, T* y, int incy,
    long long stridey, int batchCount)
{
    if constexpr (Backend == DdlaBackend::CPU) {
        detail::for_each_product(handle->host_threads, batchCount, [&](int i) {
            blas_impl::gemv_run<Backend, T>(handle, trans, m, n, alpha, A + i * strideA, lda,
                                      x + i * stridex, incx, beta, y + i * stridey, incy);
        });
    } else {
#if DDLA_HAS_GPU
        using blas_impl::vendor_ptr;
        BLAS_CHECK(BatchedGemv<T>::strided(static_cast<gpublasHandle_t>(handle->blasH),
            blas_impl::op(trans), m, n, vendor_ptr(&alpha), vendor_ptr(A), lda, strideA,
            vendor_ptr(x), incx, stridex, vendor_ptr(&beta), vendor_ptr(y), incy, stridey, batchCount));
#endif
    }
}

} // namespace blas_impl

#define INSTANTIATE(B, T) \
    template void blas_impl::gemvStridedBatched_run<B, T>(const DdlaHandle_t&, char, int, int, const T&, const T*, int, long long, const T*, int, long long, const T&, T*, int, long long, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
