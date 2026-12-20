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
namespace lapack_impl {

#if DDLA_HAS_GPU

std::size_t potrf_batched_gpu_workspace_bytes(int n, int batchCount, std::size_t elem_bytes);

template <typename T>
void potrf_batched_gpu_launch(
    const DdlaHandle_t& handle,
    bool upper,
    int n,
    T* const Aarray[],
    int lda,
    int* infoArray,
    int batchCount,
    void* backend_work,
    std::size_t backend_bytes);

#endif // DDLA_HAS_GPU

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
        if (n >= 1024 && batchCount >= 4)
            const_cast<DdlaHandle_t&>(handle)->ensure_batched_solver_lanes();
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
#if DDLA_HAS_GPU
    if (handle && handle->backend == DdlaBackend::GPU && n > 0 && batchCount > 0) {
        *backend_bytes = potrf_batched_gpu_workspace_bytes(n, batchCount, sizeof(T));
    }
#endif
    (void)uplo; (void)Aarray; (void)lda;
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
        potrf_batched_gpu_launch<T>(
            handle, u == 'U', n, Aarray, lda, infoArray, batchCount,
            backend_work, backend_bytes);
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
