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
#include <cassert>
#include <cctype>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <type_traits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ddla {
namespace {

inline char normalize_eig_job(char jobz, char uplo, char& u_out)
{
    const char j = static_cast<char>(std::toupper(static_cast<unsigned char>(jobz)));
    u_out = static_cast<char>(std::toupper(static_cast<unsigned char>(uplo)));
    if ((j != 'N' && j != 'V') || (u_out != 'U' && u_out != 'L'))
        throw std::invalid_argument("heevdBatched/syevdBatched: invalid jobz or uplo");
    return j;
}

inline int cpu_worker_count(const DdlaHandle_t& handle, int batchCount)
{
#ifdef _OPENMP
    if (handle && handle->backend == DdlaBackend::CPU && batchCount >= 2 && handle->host_threads >= 2)
        return handle->host_threads;
#else
    (void)handle; (void)batchCount;
#endif
    return 1;
}

inline int current_worker_id(int workers)
{
#ifdef _OPENMP
    if (workers > 1) return omp_get_thread_num();
#else
    (void)workers;
#endif
    return 0;
}

template <typename T>
std::size_t cpu_slot_bytes(int lwork, int lrwork, int liwork)
{
    using R = typename real_type<T>::type;
    return detail::padded_bytes<T>(static_cast<std::size_t>(std::max(0, lwork)))
         + detail::padded_bytes<R>(static_cast<std::size_t>(std::max(0, lrwork)))
         + detail::padded_bytes<int>(static_cast<std::size_t>(std::max(0, liwork)));
}

} // namespace

namespace lapack_impl {

template <DdlaBackend Backend, typename T>
void heevdBatched_check(
    const DdlaHandle_t& handle,
    char& jobz,
    char& uplo,
    int n,
    int nev,
    T* const Aarray[],
    int lda,
    typename real_type<T>::type* const Warray[],
    T* const Zarray[],
    int ldz,
    const int* infoArray,
    int batchCount)
{
    using R = typename real_type<T>::type;
    detail::require_backend<Backend>(handle, "heevdBatched/syevdBatched");
    jobz = normalize_eig_job(jobz, uplo, uplo);
    const bool vectors = (jobz == 'V' && nev > 0);
    if (n < 0 || nev < 0 || nev > n || batchCount < 0)
        throw std::invalid_argument("heevdBatched/syevdBatched: invalid dimensions or batchCount");
    if (lda < std::max(1, n) || ldz < (vectors ? std::max(1, n) : 1))
        throw std::invalid_argument("heevdBatched/syevdBatched: invalid leading dimensions");
    if (batchCount == 0) return;
    if (infoArray == nullptr)
        throw std::invalid_argument("heevdBatched/syevdBatched: null infoArray");
    if (n == 0) return;
    if (Aarray == nullptr || Warray == nullptr || (vectors && Zarray == nullptr))
        throw std::invalid_argument("heevdBatched/syevdBatched: null pointer array");
    if (vectors && Zarray == Aarray && ldz != lda)
        throw std::invalid_argument("heevdBatched/syevdBatched: Zarray aliases Aarray with ldz != lda");

    if constexpr (Backend == DdlaBackend::CPU) {
        const std::size_t info_bytes = static_cast<std::size_t>(batchCount) * sizeof(int);
        const std::size_t a_span = (static_cast<std::size_t>(n) - 1) * static_cast<std::size_t>(lda) + n;
        for (int i = 0; i < batchCount; ++i) {
            if (!Aarray[i] || !Warray[i] || (vectors && !Zarray[i]))
                throw std::invalid_argument("heevdBatched/syevdBatched: null buffer in batch");
            if (detail::memory_overlaps(Warray[i], static_cast<std::size_t>(n) * sizeof(R),
                    Aarray[i], a_span * sizeof(T)) ||
                detail::memory_overlaps(infoArray, info_bytes, Aarray[i], a_span * sizeof(T)) ||
                detail::memory_overlaps(infoArray, info_bytes, Warray[i], static_cast<std::size_t>(n) * sizeof(R)))
                throw std::invalid_argument("heevdBatched/syevdBatched: overlapping buffers in batch");
            if (vectors) {
                if (Zarray[i] == Aarray[i]) {
                    if (ldz != lda)
                        throw std::invalid_argument("heevdBatched/syevdBatched: Z[i] aliases A[i] with ldz != lda");
                } else {
                    const std::size_t z_span = (static_cast<std::size_t>(nev) - 1) * static_cast<std::size_t>(ldz) + n;
                    if (detail::matrix_overlaps(Aarray[i], lda, n, n, Zarray[i], ldz, n, nev) ||
                        detail::memory_overlaps(Warray[i], static_cast<std::size_t>(n) * sizeof(R),
                            Zarray[i], z_span * sizeof(T)) ||
                        detail::memory_overlaps(infoArray, info_bytes, Zarray[i], z_span * sizeof(T)))
                        throw std::invalid_argument("heevdBatched/syevdBatched: Z overlaps A, W, or info");
                }
            }
        }
    } else {
        if (batchCount > 1)
            const_cast<DdlaHandle_t&>(handle)->ensure_batched_solver_lanes();
    }
}

template <typename T>
void heevdBatched_workspace_size(
    const DdlaHandle_t& handle,
    char jobz,
    char uplo,
    int n,
    int nev,
    int lda,
    int batchCount,
    std::size_t* backend_bytes,
    std::size_t* host_bytes)
{
    using R = typename real_type<T>::type;
    if (!backend_bytes || !host_bytes)
        throw std::invalid_argument("heevdBatched_workspace_size: null output size pointer");
    *backend_bytes = 0;
    *host_bytes = 0;
    if (n <= 0 || batchCount <= 0) return;

    char u = uplo;
    const char j = normalize_eig_job(jobz, uplo, u);
    const bool vectors = (j == 'V' && nev > 0);
    const char eig_job = vectors ? 'V' : 'N';
    if (lda < std::max(1, n))
        throw std::invalid_argument("heevdBatched_workspace_size: lda too small");

    int lwork = 0, lrwork = 0, liwork = 0;
    std::size_t padding_elements = 0;
    heevd_workspace_size<T>(handle, eig_job, u, n, nullptr, lda, nullptr, lwork, lrwork, liwork, padding_elements);

    if (handle->backend == DdlaBackend::CPU) {
        const int workers = cpu_worker_count(handle, batchCount);
        *host_bytes = static_cast<std::size_t>(workers) * cpu_slot_bytes<T>(lwork, lrwork, liwork);
    } else {
#if DDLA_HAS_GPU
        const int lanes = (batchCount > 1) ? std::min(batchCount, DdlaStream::kBatchedSolverLanes) : 1;
        const std::size_t lane_bytes =
            detail::padded_bytes<T>(static_cast<std::size_t>(std::max(0, lwork))) +
            detail::padded_bytes<T>(padding_elements);
        *backend_bytes = static_cast<std::size_t>(lanes) * lane_bytes;
        *host_bytes =
            detail::padded_bytes<T*>(static_cast<std::size_t>(batchCount)) +
            detail::padded_bytes<R*>(static_cast<std::size_t>(batchCount)) +
            (vectors ? detail::padded_bytes<T*>(static_cast<std::size_t>(batchCount)) : 0);
#endif
    }
}

template <DdlaBackend Backend, typename T>
void heevdBatched_run(
    const DdlaHandle_t& handle,
    char jobz,
    char uplo,
    int n,
    int nev,
    T* const Aarray[],
    int lda,
    typename real_type<T>::type* const Warray[],
    T* const Zarray[],
    int ldz,
    int* infoArray,
    int batchCount,
    void* backend_work,
    std::size_t backend_bytes,
    void* host_work,
    std::size_t host_bytes)
{
    using R = typename real_type<T>::type;
    if (batchCount == 0) return;

    if (n == 0) {
        if constexpr (Backend == DdlaBackend::CPU) {
            std::fill_n(infoArray, batchCount, 0);
        } else {
            DDLA_CHECK(ddlaMemset(handle, infoArray, 0, static_cast<std::size_t>(batchCount) * sizeof(int)));
        }
        return;
    }

    char u = uplo;
    const char j = normalize_eig_job(jobz, uplo, u);
    const bool vectors = (j == 'V' && nev > 0);
    const char eig_job = vectors ? 'V' : 'N';

    int lwork = 0, lrwork = 0, liwork = 0;
    std::size_t padding_elements = 0;
    heevd_workspace_size<T>(handle, eig_job, u, n, nullptr, lda, nullptr, lwork, lrwork, liwork, padding_elements);

    if constexpr (Backend == DdlaBackend::CPU) {
        (void)backend_work; (void)backend_bytes;
        const int workers = cpu_worker_count(handle, batchCount);
        const std::size_t slot_bytes = cpu_slot_bytes<T>(lwork, lrwork, liwork);
        assert(static_cast<std::size_t>(workers) * slot_bytes <= host_bytes);
        (void)host_bytes;

        detail::for_each_product(handle->host_threads, batchCount, [&](int b) {
            const int tid = current_worker_id(workers);
            assert(tid >= 0 && tid < workers);
            char* cur = static_cast<char*>(host_work) + static_cast<std::size_t>(tid) * slot_bytes;
            T* const work = detail::take<T>(cur, static_cast<std::size_t>(std::max(0, lwork)));
            R* const rwork = detail::take<R>(cur, static_cast<std::size_t>(std::max(0, lrwork)));
            int* const iwork = detail::take<int>(cur, static_cast<std::size_t>(std::max(0, liwork)));
            heevd_cpu_exec<T>(eig_job, u, n, Aarray[b], lda, Warray[b], work, lwork, rwork, lrwork, iwork, liwork, &infoArray[b]);
            if (vectors && infoArray[b] == 0 && Zarray[b] != Aarray[b]) {
                for (int col = 0; col < nev; ++col) {
                    std::copy_n(Aarray[b] + static_cast<std::size_t>(col) * lda,
                        static_cast<std::size_t>(n),
                        Zarray[b] + static_cast<std::size_t>(col) * ldz);
                }
            }
        });
    } else {
#if DDLA_HAS_GPU
        char* h_cur = static_cast<char*>(host_work);
        T** const h_A = detail::take<T*>(h_cur, static_cast<std::size_t>(batchCount));
        R** const h_W = detail::take<R*>(h_cur, static_cast<std::size_t>(batchCount));
        T** const h_Z = vectors ? detail::take<T*>(h_cur, static_cast<std::size_t>(batchCount)) : nullptr;
        assert(static_cast<std::size_t>(h_cur - static_cast<char*>(host_work)) <= host_bytes);
        (void)host_bytes;

        auto* const main_stream = static_cast<gpuStream_t>(handle->stream);
        const std::size_t ptr_bytes = static_cast<std::size_t>(batchCount) * sizeof(T*);
        const std::size_t rptr_bytes = static_cast<std::size_t>(batchCount) * sizeof(R*);
        GPU_CHECK(gpuMemcpyAsync(h_A, Aarray, ptr_bytes, gpuMemcpyDeviceToHost, main_stream));
        GPU_CHECK(gpuMemcpyAsync(h_W, Warray, rptr_bytes, gpuMemcpyDeviceToHost, main_stream));
        if (vectors)
            GPU_CHECK(gpuMemcpyAsync(h_Z, Zarray, ptr_bytes, gpuMemcpyDeviceToHost, main_stream));
        GPU_CHECK(gpuStreamSynchronize(main_stream));

        for (int b = 0; b < batchCount; ++b) {
            if (!h_A[b] || !h_W[b] || (vectors && !h_Z[b]))
                throw std::invalid_argument("heevdBatched/syevdBatched: null device pointer in batch");
            if (vectors && h_Z[b] == h_A[b] && ldz != lda)
                throw std::invalid_argument("heevdBatched/syevdBatched: Z[i] aliases A[i] with ldz != lda");
        }

        const bool multi = handle->batched_lanes_ready && batchCount > 1;
        const int active_lanes = multi ? std::min(batchCount, DdlaStream::kBatchedSolverLanes) : 1;
        const std::size_t work_bytes = detail::padded_bytes<T>(static_cast<std::size_t>(std::max(0, lwork)));
        const std::size_t pad_bytes = detail::padded_bytes<T>(padding_elements);
        const std::size_t lane_bytes = work_bytes + pad_bytes;
        assert(static_cast<std::size_t>(active_lanes) * lane_bytes <= backend_bytes);
        (void)backend_bytes;

        if (multi)
            GPU_CHECK(gpuEventRecord(static_cast<gpuEvent_t>(handle->batched_start), main_stream));

        for (int l = 0; l < active_lanes; ++l) {
            void* const st = multi ? handle->batched_streams[l] : handle->stream;
            void* const sol = multi ? handle->batched_solvers[l] : handle->solverH;
            auto* const lane_stream = static_cast<gpuStream_t>(st);
            if (multi)
                GPU_CHECK(gpuStreamWaitEvent(lane_stream, static_cast<gpuEvent_t>(handle->batched_start), 0));

            char* b_cur = static_cast<char*>(backend_work) + static_cast<std::size_t>(l) * lane_bytes;
            T* const lane_work = detail::take<T>(b_cur, static_cast<std::size_t>(std::max(0, lwork)));
            T* const lane_pad = detail::take<T>(b_cur, padding_elements);

            for (int b = l; b < batchCount; b += active_lanes) {
                heevd_gpu_exec<T>(st, sol, eig_job, u, n, h_A[b], lda, h_W[b], lane_work, lwork, infoArray + b, lane_pad);
                if (vectors && h_Z[b] != h_A[b]) {
                    GPU_CHECK(gpuMemcpy2DAsync(
                        h_Z[b], std::size_t(ldz) * sizeof(T),
                        h_A[b], std::size_t(lda) * sizeof(T),
                        std::size_t(n) * sizeof(T), static_cast<std::size_t>(nev),
                        gpuMemcpyDeviceToDevice, lane_stream));
                }
            }
            if (multi)
                GPU_CHECK(gpuEventRecord(static_cast<gpuEvent_t>(handle->batched_done[l]), lane_stream));
        }

        if (multi) {
            for (int l = 0; l < active_lanes; ++l)
                GPU_CHECK(gpuStreamWaitEvent(main_stream, static_cast<gpuEvent_t>(handle->batched_done[l]), 0));
        }
#else
        (void)handle; (void)Aarray; (void)Warray; (void)Zarray; (void)ldz;
        (void)infoArray; (void)backend_work; (void)backend_bytes; (void)host_work; (void)host_bytes;
#endif
    }
}

} // namespace lapack_impl

namespace {

template <DdlaBackend Backend, typename T>
void batched_eig_allocate(
    const DdlaHandle_t& handle,
    char jobz, char uplo, int n, int nev,
    T* const Aarray[], int lda,
    typename real_type<T>::type* const Warray[],
    T* const Zarray[], int ldz,
    int* infoArray, int batchCount)
{
    lapack_impl::heevdBatched_check<Backend, T>(
        handle, jobz, uplo, n, nev, Aarray, lda, Warray, Zarray, ldz, infoArray, batchCount);
    std::size_t backend_bytes = 0, host_bytes = 0;
    lapack_impl::heevdBatched_workspace_size<T>(
        handle, jobz, uplo, n, nev, lda, batchCount, &backend_bytes, &host_bytes);
    vector<char> backend_work(handle);
    if (backend_bytes > 0) backend_work.resize(backend_bytes);
    std::vector<char> host_work(host_bytes);
    lapack_impl::heevdBatched_run<Backend, T>(
        handle, jobz, uplo, n, nev, Aarray, lda, Warray, Zarray, ldz, infoArray, batchCount,
        backend_work.data(), backend_bytes, host_work.data(), host_bytes);
}

} // namespace

template <DdlaBackend Backend, typename T>
void syevdBatched(
    const DdlaHandle_t& handle,
    char jobz, char uplo,
    int n, int nev,
    T* const Aarray[], int lda,
    T* const Warray[],
    T* const Zarray[], int ldz,
    int* infoArray,
    int batchCount)
{
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
        "syevdBatched requires real float or double scalars");
    batched_eig_allocate<Backend, T>(handle, jobz, uplo, n, nev, Aarray, lda, Warray, Zarray, ldz, infoArray, batchCount);
}

template <DdlaBackend Backend, typename T>
void heevdBatched(
    const DdlaHandle_t& handle,
    char jobz, char uplo,
    int n, int nev,
    T* const Aarray[], int lda,
    typename real_type<T>::type* const Warray[],
    T* const Zarray[], int ldz,
    int* infoArray,
    int batchCount)
{
    static_assert(std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>,
        "heevdBatched requires complex float or complex double scalars");
    batched_eig_allocate<Backend, T>(handle, jobz, uplo, n, nev, Aarray, lda, Warray, Zarray, ldz, infoArray, batchCount);
}

#define INSTANTIATE_HEEVD_BATCHED_CHECK_RUN(BACKEND, TYPE)                     \
    template void lapack_impl::heevdBatched_check<BACKEND, TYPE>(              \
        const DdlaHandle_t&, char&, char&, int, int, TYPE* const[], int,       \
        typename real_type<TYPE>::type* const[], TYPE* const[], int, const int*, int); \
    template void lapack_impl::heevdBatched_run<BACKEND, TYPE>(                \
        const DdlaHandle_t&, char, char, int, int, TYPE* const[], int,         \
        typename real_type<TYPE>::type* const[], TYPE* const[], int, int*, int, \
        void*, std::size_t, void*, std::size_t)

#define INSTANTIATE_HEEVD_BATCHED_SIZE(TYPE)                                   \
    template void lapack_impl::heevdBatched_workspace_size<TYPE>(              \
        const DdlaHandle_t&, char, char, int, int, int, int, std::size_t*, std::size_t*)

DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_HEEVD_BATCHED_CHECK_RUN)
DDLA_FOR_EACH_TYPE(INSTANTIATE_HEEVD_BATCHED_SIZE)

#define INSTANTIATE_SYEVD_BATCHED(B)                                           \
    template void syevdBatched<B, float>(                                      \
        const DdlaHandle_t&, char, char, int, int, float* const[], int,        \
        float* const[], float* const[], int, int*, int);                       \
    template void syevdBatched<B, double>(                                     \
        const DdlaHandle_t&, char, char, int, int, double* const[], int,       \
        double* const[], double* const[], int, int*, int);                     \
    template void heevdBatched<B, std::complex<float>>(                        \
        const DdlaHandle_t&, char, char, int, int, std::complex<float>* const[], int, \
        float* const[], std::complex<float>* const[], int, int*, int);         \
    template void heevdBatched<B, std::complex<double>>(                       \
        const DdlaHandle_t&, char, char, int, int, std::complex<double>* const[], int, \
        double* const[], std::complex<double>* const[], int, int*, int)

DDLA_FOR_EACH_BACKEND(INSTANTIATE_SYEVD_BATCHED)

#undef INSTANTIATE_SYEVD_BATCHED
#undef INSTANTIATE_HEEVD_BATCHED_SIZE
#undef INSTANTIATE_HEEVD_BATCHED_CHECK_RUN

} // namespace ddla
