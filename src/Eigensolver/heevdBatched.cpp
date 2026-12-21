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
#include <cstdlib>
#include <limits>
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

#if DDLA_HAS_GPU

enum class EvdBatchedAlgo { OneStage, TwoStage, SingleLoop };

inline bool env_equals_ci(const char* val, const char* target)
{
    if (!val) return false;
    for (; *val && *target; ++val, ++target) {
        if (std::tolower(static_cast<unsigned char>(*val)) != *target) return false;
    }
    return *val == '\0' && *target == '\0';
}

template <typename T>
inline EvdBatchedAlgo select_evd_batched_algo(bool vectors, int n, int nev, int batchCount)
{
    if (const char* env = std::getenv("DDLA_EVD_ALGO")) {
        if (env_equals_ci(env, "1stage")) return EvdBatchedAlgo::OneStage;
        if (env_equals_ci(env, "2stage")) return EvdBatchedAlgo::TwoStage;
        if (env_equals_ci(env, "loop")) return EvdBatchedAlgo::SingleLoop;
    }
    // Keep tiny problems on the register/LDS single-block kernels.
    if (n <= 32) return EvdBatchedAlgo::TwoStage;
#if defined(DDLA_USE_CUDA)
    (void)vectors;
    (void)nev;
    // Tuned on V100 (CUDA 11.8): 4-lane cuSOLVER loop beats batched solvers
    // for large n with small batch.
    if ((n >= 768 && batchCount <= 4) || (n >= 1024 && batchCount <= 8))
        return EvdBatchedAlgo::SingleLoop;
#else
    // Partial-vector batches near the first two-stage crossover spend
    // more time chasing and replaying the band than reducing directly.
    // Keep the middle of the batch range on two-stage for complex
    // matrices: on gfx906 it still wins at n=520, batch=48.
    if (vectors && n > 512 && n <= 544 && nev >= n / 4 && nev <= n / 3) {
        if (std::is_same_v<T, double> && batchCount >= 32 && batchCount <= 64)
            return EvdBatchedAlgo::OneStage;
        if (std::is_same_v<T, std::complex<double>> && (batchCount == 32 || batchCount == 64))
            return EvdBatchedAlgo::OneStage;
    }
    // Tuned on Hygon DCU (DTK 25.04): rocSOLVER loop beats batched 1-stage/2-stage
    // only at very small batch for n >= 1536 (1-stage coop now beats rocSOLVER at 1024x2).
    if ((n >= 768 && batchCount == 1) || (n >= 1536 && batchCount <= 2))
        return EvdBatchedAlgo::SingleLoop;
#endif
    // Cooperative 1-stage avoids S2 bulge-chase overhead across small/medium n,
    // n <= 768 with b <= 8, and n <= 1024 with b <= 4.
    if (n <= 512 || (n <= 768 && batchCount <= 8) || (n <= 1024 && batchCount <= 4))
        return EvdBatchedAlgo::OneStage;
    return EvdBatchedAlgo::TwoStage;
}

inline int evd_loop_lanes(int n, int batchCount)
{
    if (batchCount < 2) return 1;
#if defined(DDLA_USE_HIP)
    // DTK 25.04 hipSOLVER retains large internal buffers per handle for n >= 1024
    // (even 2 lanes reached 15.88 GiB and OOM'd at Z 2048x4 on 16 GiB Vega 20).
    if (n >= 1024) return 1;
#else
    (void)n;
#endif
    return std::min(batchCount, DdlaStream::kBatchedSolverLanes);
}

#endif // DDLA_HAS_GPU

} // namespace

namespace lapack_impl {

#if DDLA_HAS_GPU

template <typename T>
std::size_t heevd_batched_gpu_workspace_bytes(bool vectors, int n, int nev, int batchCount);

template <typename T>
void heevd_batched_gpu_launch(
    const DdlaHandle_t& handle,
    bool vectors,
    bool upper,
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
    std::size_t backend_bytes);

template <typename T>
std::size_t heevd_batched_1stage_gpu_workspace_bytes(bool vectors, int n, int nev, int batchCount);

template <typename T>
void heevd_batched_1stage_gpu_launch(
    const DdlaHandle_t& handle,
    bool vectors,
    bool upper,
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
    std::size_t backend_bytes);

template <typename T>
void heevd_batched_gpu_loop_workspace_size(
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
    const bool vectors = (jobz == 'V' && nev > 0);
    const char eig_job = vectors ? 'V' : 'N';
    int lwork = 0, lrwork = 0, liwork = 0;
    std::size_t padding_elements = 0;
    heevd_workspace_size<T>(handle, eig_job, uplo, n, nullptr, lda, nullptr, lwork, lrwork, liwork, padding_elements);
    const std::size_t nbatch = static_cast<std::size_t>(batchCount);
    const int lanes = evd_loop_lanes(n, batchCount);
    const std::size_t slot_bytes = detail::padded_bytes<T>(padding_elements)
                                 + detail::padded_bytes<T>(static_cast<std::size_t>(std::max(0, lwork)));
    *backend_bytes = static_cast<std::size_t>(lanes) * slot_bytes;
    *host_bytes = detail::padded_bytes<T*>(nbatch)
                + detail::padded_bytes<R*>(nbatch)
                + (vectors ? detail::padded_bytes<T*>(nbatch) : 0);
}

template <typename T>
void heevd_batched_gpu_mixed_workspace_max(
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
    const bool vectors = (jobz == 'V' && nev > 0);
    std::size_t loop_backend = 0, loop_host = 0;
    heevd_batched_gpu_loop_workspace_size<T>(
        handle, jobz, uplo, n, nev, lda, batchCount, &loop_backend, &loop_host);
    const std::size_t one_stage_backend =
        heevd_batched_1stage_gpu_workspace_bytes<T>(vectors, n, nev, batchCount);
    const std::size_t two_stage_backend =
        heevd_batched_gpu_workspace_bytes<T>(vectors, n, nev, batchCount);
    *backend_bytes = std::max({*backend_bytes, loop_backend, one_stage_backend, two_stage_backend});
    *host_bytes = std::max(*host_bytes, loop_host);
}

#endif // DDLA_HAS_GPU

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

    if (handle->backend == DdlaBackend::CPU) {
        int lwork = 0, lrwork = 0, liwork = 0;
        std::size_t padding_elements = 0;
        heevd_workspace_size<T>(handle, eig_job, u, n, nullptr, lda, nullptr, lwork, lrwork, liwork, padding_elements);
        const int workers = cpu_worker_count(handle, batchCount);
        *host_bytes = static_cast<std::size_t>(workers) * cpu_slot_bytes<T>(lwork, lrwork, liwork);
    } else {
#if DDLA_HAS_GPU
        const EvdBatchedAlgo algo = select_evd_batched_algo<T>(vectors, n, nev, batchCount);
        if (algo == EvdBatchedAlgo::SingleLoop) {
            heevd_batched_gpu_loop_workspace_size<T>(
                handle, eig_job, u, n, nev, lda, batchCount, backend_bytes, host_bytes);
        } else if (algo == EvdBatchedAlgo::OneStage) {
            *backend_bytes = heevd_batched_1stage_gpu_workspace_bytes<T>(vectors, n, nev, batchCount);
            *host_bytes = 0;
        } else {
            *backend_bytes = heevd_batched_gpu_workspace_bytes<T>(vectors, n, nev, batchCount);
            *host_bytes = 0;
        }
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

    if constexpr (Backend == DdlaBackend::CPU) {
        (void)backend_work; (void)backend_bytes;
        int lwork = 0, lrwork = 0, liwork = 0;
        std::size_t padding_elements = 0;
        heevd_workspace_size<T>(handle, eig_job, u, n, nullptr, lda, nullptr, lwork, lrwork, liwork, padding_elements);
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
        const EvdBatchedAlgo algo = select_evd_batched_algo<T>(vectors, n, nev, batchCount);
        if (algo == EvdBatchedAlgo::SingleLoop) {
            const std::size_t nbatch = static_cast<std::size_t>(batchCount);
            const int lanes = evd_loop_lanes(n, batchCount);
            const std::size_t padding_elements = static_cast<std::size_t>(lda - n) * static_cast<std::size_t>(n);
            const std::size_t pad_bytes = detail::padded_bytes<T>(padding_elements);
            const std::size_t slot_bytes = (backend_bytes / static_cast<std::size_t>(lanes)) & ~std::size_t(255);
            assert(slot_bytes >= pad_bytes);
            const std::size_t work_bytes = slot_bytes - pad_bytes;
            const std::size_t work_elems = std::min<std::size_t>(
                work_bytes / sizeof(T), static_cast<std::size_t>(std::numeric_limits<int>::max()));
            const int lwork = static_cast<int>(work_elems);

            char* h_cur = static_cast<char*>(host_work);
            T** const h_A = detail::take<T*>(h_cur, nbatch);
            R** const h_W = detail::take<R*>(h_cur, nbatch);
            T** const h_Z = vectors ? detail::take<T*>(h_cur, nbatch) : nullptr;
            assert(static_cast<std::size_t>(h_cur - static_cast<char*>(host_work)) <= host_bytes);
            (void)host_bytes;

            auto* const main_stream = static_cast<gpuStream_t>(handle->stream);
            const std::size_t ptr_bytes = nbatch * sizeof(T*);
            const std::size_t rptr_bytes = nbatch * sizeof(R*);
            GPU_CHECK(gpuMemcpyAsync(h_A, Aarray, ptr_bytes, gpuMemcpyDeviceToHost, main_stream));
            GPU_CHECK(gpuMemcpyAsync(h_W, Warray, rptr_bytes, gpuMemcpyDeviceToHost, main_stream));
            if (vectors)
                GPU_CHECK(gpuMemcpyAsync(h_Z, Zarray, ptr_bytes, gpuMemcpyDeviceToHost, main_stream));
            GPU_CHECK(gpuStreamSynchronize(main_stream));

            if (lanes == 1) {
                char* b_cur = static_cast<char*>(backend_work);
                T* const padding = padding_elements > 0 ? detail::take<T>(b_cur, padding_elements) : nullptr;
                T* const work = lwork > 0 ? reinterpret_cast<T*>(b_cur) : nullptr;
                for (int b = 0; b < batchCount; ++b) {
                    heevd_gpu_exec<T>(handle->stream, handle->solverH, eig_job, u, n,
                        h_A[b], lda, h_W[b], work, lwork, infoArray + b, padding);
                    if (vectors && h_Z[b] != h_A[b]) {
                        GPU_CHECK(gpuMemcpy2DAsync(
                            h_Z[b], static_cast<std::size_t>(ldz) * sizeof(T),
                            h_A[b], static_cast<std::size_t>(lda) * sizeof(T),
                            static_cast<std::size_t>(n) * sizeof(T),
                            static_cast<std::size_t>(nev),
                            gpuMemcpyDeviceToDevice, main_stream));
                    }
                }
            } else {
                auto* const start_ev = static_cast<gpuEvent_t>(handle->batched_start);
                GPU_CHECK(gpuEventRecord(start_ev, main_stream));
                for (int l = 0; l < lanes; ++l) {
                    GPU_CHECK(gpuStreamWaitEvent(static_cast<gpuStream_t>(handle->batched_streams[l]), start_ev, 0));
                }
                for (int b = 0; b < batchCount; ++b) {
                    const int l = b % lanes;
                    char* b_cur = static_cast<char*>(backend_work) + static_cast<std::size_t>(l) * slot_bytes;
                    T* const padding = padding_elements > 0 ? detail::take<T>(b_cur, padding_elements) : nullptr;
                    T* const work = lwork > 0 ? reinterpret_cast<T*>(b_cur) : nullptr;
                    auto* const ls = static_cast<gpuStream_t>(handle->batched_streams[l]);
                    heevd_gpu_exec<T>(handle->batched_streams[l], handle->batched_solvers[l], eig_job, u, n,
                        h_A[b], lda, h_W[b], work, lwork, infoArray + b, padding);
                    if (vectors && h_Z[b] != h_A[b]) {
                        GPU_CHECK(gpuMemcpy2DAsync(
                            h_Z[b], static_cast<std::size_t>(ldz) * sizeof(T),
                            h_A[b], static_cast<std::size_t>(lda) * sizeof(T),
                            static_cast<std::size_t>(n) * sizeof(T),
                            static_cast<std::size_t>(nev),
                            gpuMemcpyDeviceToDevice, ls));
                    }
                }
                for (int l = 0; l < lanes; ++l) {
                    auto* const done_ev = static_cast<gpuEvent_t>(handle->batched_done[l]);
                    GPU_CHECK(gpuEventRecord(done_ev, static_cast<gpuStream_t>(handle->batched_streams[l])));
                    GPU_CHECK(gpuStreamWaitEvent(main_stream, done_ev, 0));
                }
            }
        } else if (algo == EvdBatchedAlgo::OneStage) {
            (void)host_work; (void)host_bytes;
            heevd_batched_1stage_gpu_launch<T>(
                handle, vectors, u == 'U', n, nev, Aarray, lda, Warray, Zarray, ldz,
                infoArray, batchCount, backend_work, backend_bytes);
        } else {
            (void)host_work; (void)host_bytes;
            heevd_batched_gpu_launch<T>(
                handle, vectors, u == 'U', n, nev, Aarray, lda, Warray, Zarray, ldz,
                infoArray, batchCount, backend_work, backend_bytes);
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
        const DdlaHandle_t&, char, char, int, int, int, int, std::size_t*, std::size_t*); \
    DDLA_HEEVD_LOOP_SIZE_INST(TYPE)

#if DDLA_HAS_GPU
#define DDLA_HEEVD_LOOP_SIZE_INST(TYPE)                                        \
    template void lapack_impl::heevd_batched_gpu_mixed_workspace_max<TYPE>(    \
        const DdlaHandle_t&, char, char, int, int, int, int, std::size_t*, std::size_t*)
#else
#define DDLA_HEEVD_LOOP_SIZE_INST(TYPE)
#endif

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
#undef DDLA_HEEVD_LOOP_SIZE_INST
#undef INSTANTIATE_HEEVD_BATCHED_CHECK_RUN

} // namespace ddla
