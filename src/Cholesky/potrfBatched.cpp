#include "lapack_impl.h"
#include "ddla_connector.h"
#include "ddla_stream.h"
#include <ddla/ddla_vector.h>
#include "helpers.h"
#include "host_threads.h"
#include "instantiate.h"
#include "plan_util.h"
#include "require_backend.h"

#include <algorithm>
#include <cctype>
#include <complex>
#include <cstddef>
#include <stdexcept>

namespace ddla {
namespace {

#if DDLA_HAS_GPU

inline gpusolverFillMode_t potrf_fill(char uplo)
{
    return gpusolverFillMode(uplo == 'U' ? GPUBLAS_FILL_MODE_UPPER : GPUBLAS_FILL_MODE_LOWER);
}

#if DDLA_USE_HIP

inline gpusolverStatus_t gpu_potrf_batched_buffer_size(
    gpusolverHandle_t h, gpusolverFillMode_t uplo, int n,
    float* const Aarray[], int lda, int* lwork, int batchCount)
{
    return gpusolverSpotrfBatched_bufferSize(
        h, uplo, n, const_cast<float**>(Aarray), lda, lwork, batchCount);
}

inline gpusolverStatus_t gpu_potrf_batched_buffer_size(
    gpusolverHandle_t h, gpusolverFillMode_t uplo, int n,
    double* const Aarray[], int lda, int* lwork, int batchCount)
{
    return gpusolverDpotrfBatched_bufferSize(
        h, uplo, n, const_cast<double**>(Aarray), lda, lwork, batchCount);
}

inline gpusolverStatus_t gpu_potrf_batched_buffer_size(
    gpusolverHandle_t h, gpusolverFillMode_t uplo, int n,
    std::complex<float>* const Aarray[], int lda, int* lwork, int batchCount)
{
    return gpusolverCpotrfBatched_bufferSize(
        h, uplo, n, reinterpret_cast<gpusolverComplex**>(const_cast<std::complex<float>**>(Aarray)),
        lda, lwork, batchCount);
}

inline gpusolverStatus_t gpu_potrf_batched_buffer_size(
    gpusolverHandle_t h, gpusolverFillMode_t uplo, int n,
    std::complex<double>* const Aarray[], int lda, int* lwork, int batchCount)
{
    return gpusolverZpotrfBatched_bufferSize(
        h, uplo, n, reinterpret_cast<gpusolverDoubleComplex**>(const_cast<std::complex<double>**>(Aarray)),
        lda, lwork, batchCount);
}

inline gpusolverStatus_t gpu_potrf_batched_call(
    gpusolverHandle_t h, gpusolverFillMode_t uplo, int n,
    float* const Aarray[], int lda, float* work, int lwork, int* infoArray, int batchCount)
{
    return gpusolverSpotrfBatched(
        h, uplo, n, const_cast<float**>(Aarray), lda, work, lwork, infoArray, batchCount);
}

inline gpusolverStatus_t gpu_potrf_batched_call(
    gpusolverHandle_t h, gpusolverFillMode_t uplo, int n,
    double* const Aarray[], int lda, double* work, int lwork, int* infoArray, int batchCount)
{
    return gpusolverDpotrfBatched(
        h, uplo, n, const_cast<double**>(Aarray), lda, work, lwork, infoArray, batchCount);
}

inline gpusolverStatus_t gpu_potrf_batched_call(
    gpusolverHandle_t h, gpusolverFillMode_t uplo, int n,
    std::complex<float>* const Aarray[], int lda, std::complex<float>* work, int lwork,
    int* infoArray, int batchCount)
{
    return gpusolverCpotrfBatched(
        h, uplo, n, reinterpret_cast<gpusolverComplex**>(const_cast<std::complex<float>**>(Aarray)),
        lda, reinterpret_cast<gpusolverComplex*>(work), lwork, infoArray, batchCount);
}

inline gpusolverStatus_t gpu_potrf_batched_call(
    gpusolverHandle_t h, gpusolverFillMode_t uplo, int n,
    std::complex<double>* const Aarray[], int lda, std::complex<double>* work, int lwork,
    int* infoArray, int batchCount)
{
    return gpusolverZpotrfBatched(
        h, uplo, n, reinterpret_cast<gpusolverDoubleComplex**>(const_cast<std::complex<double>**>(Aarray)),
        lda, reinterpret_cast<gpusolverDoubleComplex*>(work), lwork, infoArray, batchCount);
}

#else // DDLA_USE_CUDA

inline gpusolverStatus_t gpu_potrf_batched_call(
    gpusolverHandle_t h, gpusolverFillMode_t uplo, int n,
    float* const Aarray[], int lda, float*, int, int* infoArray, int batchCount)
{
    return gpusolverSpotrfBatched(
        h, uplo, n, const_cast<float**>(Aarray), lda, infoArray, batchCount);
}

inline gpusolverStatus_t gpu_potrf_batched_call(
    gpusolverHandle_t h, gpusolverFillMode_t uplo, int n,
    double* const Aarray[], int lda, double*, int, int* infoArray, int batchCount)
{
    return gpusolverDpotrfBatched(
        h, uplo, n, const_cast<double**>(Aarray), lda, infoArray, batchCount);
}

inline gpusolverStatus_t gpu_potrf_batched_call(
    gpusolverHandle_t h, gpusolverFillMode_t uplo, int n,
    std::complex<float>* const Aarray[], int lda, std::complex<float>*, int,
    int* infoArray, int batchCount)
{
    return gpusolverCpotrfBatched(
        h, uplo, n, reinterpret_cast<gpusolverComplex**>(const_cast<std::complex<float>**>(Aarray)),
        lda, infoArray, batchCount);
}

inline gpusolverStatus_t gpu_potrf_batched_call(
    gpusolverHandle_t h, gpusolverFillMode_t uplo, int n,
    std::complex<double>* const Aarray[], int lda, std::complex<double>*, int,
    int* infoArray, int batchCount)
{
    return gpusolverZpotrfBatched(
        h, uplo, n, reinterpret_cast<gpusolverDoubleComplex**>(const_cast<std::complex<double>**>(Aarray)),
        lda, infoArray, batchCount);
}

#endif // DDLA_USE_HIP

#endif // DDLA_HAS_GPU

} // namespace

namespace lapack_impl {

template <DdlaBackend Backend>
char potrfBatched_check(
    const DdlaHandle_t& handle,
    char uplo,
    int n,
    const void* const* Aarray,
    int lda,
    const int* infoArray,
    int batchCount,
    std::size_t elem_bytes)
{
    detail::require_backend<Backend>(handle, "potrfBatched");
    const char u = static_cast<char>(std::toupper(static_cast<unsigned char>(uplo)));
    if (u != 'U' && u != 'L')
        throw std::runtime_error("potrfBatched: invalid uplo");
    if (n < 0 || batchCount < 0)
        throw std::runtime_error("potrfBatched: negative matrix size or batchCount");
    if (lda < std::max(1, n))
        throw std::runtime_error("potrfBatched: lda too small");
    if (batchCount == 0) return u;
    if (infoArray == nullptr)
        throw std::runtime_error("potrfBatched: null infoArray");
    if (n == 0) return u;
    if (Aarray == nullptr)
        throw std::runtime_error("potrfBatched: null Aarray");

    if constexpr (Backend == DdlaBackend::CPU) {
        const std::size_t info_bytes = static_cast<std::size_t>(batchCount) * sizeof(int);
        const std::size_t mat_span = (static_cast<std::size_t>(n) - 1) * static_cast<std::size_t>(lda) + n;
        for (int i = 0; i < batchCount; ++i) {
            if (Aarray[i] == nullptr)
                throw std::runtime_error("potrfBatched: null matrix in Aarray");
            if (detail::memory_overlaps(infoArray, info_bytes, Aarray[i], mat_span * elem_bytes))
                throw std::runtime_error("potrfBatched: infoArray overlaps Aarray element");
        }
    } else {
        (void)elem_bytes;
    }
    return u;
}

template <typename T>
void potrfBatched_workspace_size(
    const DdlaHandle_t& handle,
    char uplo,
    int n,
    T* const Aarray[],
    int lda,
    int batchCount,
    std::size_t* backend_bytes)
{
    if (!backend_bytes)
        throw std::invalid_argument("potrfBatched_workspace_size: null backend_bytes");
    *backend_bytes = 0;
#if DDLA_USE_HIP
    if (handle && handle->backend == DdlaBackend::GPU && n > 0 && batchCount > 0) {
        const char u = static_cast<char>(std::toupper(static_cast<unsigned char>(uplo)));
        int lwork = 0;
        SOLVER_CHECK(gpu_potrf_batched_buffer_size(
            static_cast<gpusolverHandle_t>(handle->solverH),
            potrf_fill(u), n, Aarray, lda, &lwork, batchCount));
        if (lwork > 0)
            *backend_bytes = static_cast<std::size_t>(lwork) * sizeof(T);
    }
#else
    (void)handle; (void)uplo; (void)n; (void)Aarray; (void)lda; (void)batchCount;
#endif
}

template <DdlaBackend Backend, typename T>
void potrfBatched_run(
    const DdlaHandle_t& handle,
    char uplo,
    int n,
    T* const Aarray[],
    int lda,
    int* infoArray,
    int batchCount,
    void* backend_work,
    std::size_t backend_bytes)
{
    if (batchCount == 0) return;

    const char u = static_cast<char>(std::toupper(static_cast<unsigned char>(uplo)));
    if (n == 0) {
        if constexpr (Backend == DdlaBackend::CPU) {
            std::fill_n(infoArray, batchCount, 0);
        } else {
            DDLA_CHECK(ddlaMemset(handle, infoArray, 0, static_cast<std::size_t>(batchCount) * sizeof(int)));
        }
        return;
    }

    if constexpr (Backend == DdlaBackend::CPU) {
        (void)backend_work; (void)backend_bytes;
        detail::for_each_product(handle->host_threads, batchCount, [&](int b) {
            potrf_run<DdlaBackend::CPU, T>(handle, u, n, Aarray[b], lda, &infoArray[b], nullptr, 0);
        });
    } else {
#if DDLA_HAS_GPU
        const int lwork = backend_bytes > 0 ? static_cast<int>(backend_bytes / sizeof(T)) : 0;
        SOLVER_CHECK(gpu_potrf_batched_call(
            static_cast<gpusolverHandle_t>(handle->solverH),
            potrf_fill(u), n, Aarray, lda, static_cast<T*>(backend_work), lwork,
            infoArray, batchCount));
#else
        (void)handle; (void)Aarray; (void)lda; (void)infoArray;
        (void)backend_work; (void)backend_bytes;
#endif
    }
}

} // namespace lapack_impl

template <DdlaBackend Backend, typename T>
void potrfBatched(
    const DdlaHandle_t& handle,
    char uplo,
    int n,
    T* const Aarray[],
    int lda,
    int* infoArray,
    int batchCount)
{
    const char u = lapack_impl::potrfBatched_check<Backend>(
        handle, uplo, n,
        reinterpret_cast<const void* const*>(Aarray), lda, infoArray, batchCount, sizeof(T));
    std::size_t backend_bytes = 0;
    lapack_impl::potrfBatched_workspace_size<T>(handle, u, n, Aarray, lda, batchCount, &backend_bytes);
    vector<char> work(handle);
    if (backend_bytes > 0) work.resize(backend_bytes);
    lapack_impl::potrfBatched_run<Backend, T>(
        handle, u, n, Aarray, lda, infoArray, batchCount, work.data(), backend_bytes);
}

#define INSTANTIATE_POTRF_BATCHED(BACKEND, TYPE)                               \
    template void potrfBatched<BACKEND, TYPE>(                                 \
        const DdlaHandle_t&, char, int, TYPE* const[], int, int*, int);        \
    template void lapack_impl::potrfBatched_run<BACKEND, TYPE>(                \
        const DdlaHandle_t&, char, int, TYPE* const[], int, int*, int,         \
        void*, std::size_t)

#define INSTANTIATE_POTRF_BATCHED_SIZE(TYPE)                                   \
    template void lapack_impl::potrfBatched_workspace_size<TYPE>(              \
        const DdlaHandle_t&, char, int, TYPE* const[], int, int, std::size_t*)

DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_POTRF_BATCHED)
DDLA_FOR_EACH_TYPE(INSTANTIATE_POTRF_BATCHED_SIZE)

template char lapack_impl::potrfBatched_check<DdlaBackend::CPU>(
    const DdlaHandle_t&, char, int, const void* const*, int, const int*, int, std::size_t);
#if DDLA_HAS_GPU
template char lapack_impl::potrfBatched_check<DdlaBackend::GPU>(
    const DdlaHandle_t&, char, int, const void* const*, int, const int*, int, std::size_t);
#endif

#undef INSTANTIATE_POTRF_BATCHED_SIZE
#undef INSTANTIATE_POTRF_BATCHED

} // namespace ddla
