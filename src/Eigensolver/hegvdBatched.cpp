#include "lapack_impl.h"
#include "BLAS/blas_impl.h"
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
        throw std::invalid_argument("hegvdBatched/sygvdBatched: invalid jobz or uplo");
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

#if DDLA_HAS_GPU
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
    std::size_t* host_bytes);
#endif

template <DdlaBackend Backend, typename T>
void hegvdBatched_check(
    const DdlaHandle_t& handle,
    char& jobz,
    char& uplo,
    int n,
    int nev,
    T* const Aarray[],
    int lda,
    T* const Barray[],
    int ldb,
    typename real_type<T>::type* const Warray[],
    T* const Zarray[],
    int ldz,
    const int* infoArray,
    int batchCount)
{
    using R = typename real_type<T>::type;
    detail::require_backend<Backend>(handle, "hegvdBatched/sygvdBatched");
    jobz = normalize_eig_job(jobz, uplo, uplo);
    const bool vectors = (jobz == 'V' && nev > 0);
    if (n < 0 || nev < 0 || nev > n || batchCount < 0)
        throw std::invalid_argument("hegvdBatched/sygvdBatched: invalid dimensions or batchCount");
    if (lda < std::max(1, n) || ldb < std::max(1, n) || ldz < (vectors ? std::max(1, n) : 1))
        throw std::invalid_argument("hegvdBatched/sygvdBatched: invalid leading dimensions");
    if (batchCount == 0) return;
    if (infoArray == nullptr)
        throw std::invalid_argument("hegvdBatched/sygvdBatched: null infoArray");
    if (n == 0) return;
    if (Aarray == nullptr || Barray == nullptr || Warray == nullptr || (vectors && Zarray == nullptr))
        throw std::invalid_argument("hegvdBatched/sygvdBatched: null pointer array");
    if (Aarray == Barray)
        throw std::invalid_argument("hegvdBatched/sygvdBatched: Aarray and Barray must not alias");
    if (vectors && Zarray == Barray)
        throw std::invalid_argument("hegvdBatched/sygvdBatched: Zarray and Barray must not alias");
    if (vectors && Zarray == Aarray && ldz != lda)
        throw std::invalid_argument("hegvdBatched/sygvdBatched: Zarray aliases Aarray with ldz != lda");

    if constexpr (Backend == DdlaBackend::CPU) {
        const std::size_t info_bytes = static_cast<std::size_t>(batchCount) * sizeof(int);
        const std::size_t a_span = (static_cast<std::size_t>(n) - 1) * static_cast<std::size_t>(lda) + n;
        const std::size_t b_span = (static_cast<std::size_t>(n) - 1) * static_cast<std::size_t>(ldb) + n;
        for (int i = 0; i < batchCount; ++i) {
            if (!Aarray[i] || !Barray[i] || !Warray[i] || (vectors && !Zarray[i]))
                throw std::invalid_argument("hegvdBatched/sygvdBatched: null buffer in batch");
            if (detail::matrix_overlaps(Aarray[i], lda, n, n, Barray[i], ldb, n, n))
                throw std::invalid_argument("hegvdBatched/sygvdBatched: A and B must not overlap");
            if (detail::memory_overlaps(Warray[i], static_cast<std::size_t>(n) * sizeof(R), Aarray[i], a_span * sizeof(T)) ||
                detail::memory_overlaps(Warray[i], static_cast<std::size_t>(n) * sizeof(R), Barray[i], b_span * sizeof(T)) ||
                detail::memory_overlaps(infoArray, info_bytes, Aarray[i], a_span * sizeof(T)) ||
                detail::memory_overlaps(infoArray, info_bytes, Barray[i], b_span * sizeof(T)) ||
                detail::memory_overlaps(infoArray, info_bytes, Warray[i], static_cast<std::size_t>(n) * sizeof(R)))
                throw std::invalid_argument("hegvdBatched/sygvdBatched: overlapping buffers in batch");
            if (vectors) {
                if (detail::matrix_overlaps(Barray[i], ldb, n, n, Zarray[i], ldz, n, nev))
                    throw std::invalid_argument("hegvdBatched/sygvdBatched: Z and B must not overlap");
                if (Zarray[i] == Aarray[i]) {
                    if (ldz != lda)
                        throw std::invalid_argument("hegvdBatched/sygvdBatched: Z[i] aliases A[i] with ldz != lda");
                } else {
                    const std::size_t z_span = (static_cast<std::size_t>(nev) - 1) * static_cast<std::size_t>(ldz) + n;
                    if (detail::matrix_overlaps(Aarray[i], lda, n, n, Zarray[i], ldz, n, nev) ||
                        detail::memory_overlaps(Warray[i], static_cast<std::size_t>(n) * sizeof(R),
                            Zarray[i], z_span * sizeof(T)) ||
                        detail::memory_overlaps(infoArray, info_bytes, Zarray[i], z_span * sizeof(T)))
                        throw std::invalid_argument("hegvdBatched/sygvdBatched: Z overlaps A, W, or info");
                }
            }
        }
    } else {
        if (batchCount > 1)
            const_cast<DdlaHandle_t&>(handle)->ensure_batched_solver_lanes();
    }
}

template <typename T>
void hegvdBatched_workspace_size(
    const DdlaHandle_t& handle,
    char jobz,
    char uplo,
    int n,
    int nev,
    int lda,
    T* const Barray[],
    int ldb,
    int batchCount,
    std::size_t* backend_bytes,
    std::size_t* host_bytes)
{
    using R = typename real_type<T>::type;
    if (!backend_bytes || !host_bytes)
        throw std::invalid_argument("hegvdBatched_workspace_size: null output size pointer");
    *backend_bytes = 0;
    *host_bytes = 0;
    if (n <= 0 || batchCount <= 0) return;

    char u = uplo;
    const char j = normalize_eig_job(jobz, uplo, u);
    const bool vectors = (j == 'V' && nev > 0);
    const char eig_job = vectors ? 'V' : 'N';
    if (lda < std::max(1, n) || ldb < std::max(1, n))
        throw std::invalid_argument("hegvdBatched_workspace_size: lda/ldb too small");

    if (handle->backend == DdlaBackend::CPU) {
        int lwork = 0, lrwork = 0, liwork = 0;
        hegvd_cpu_workspace_size<T>(eig_job, u, n, lwork, lrwork, liwork);
        const int workers = cpu_worker_count(handle, batchCount);
        *host_bytes = static_cast<std::size_t>(workers) * cpu_slot_bytes<T>(lwork, lrwork, liwork);
    } else {
#if DDLA_HAS_GPU
        std::size_t potrf_bytes = 0, heevd_backend = 0, heevd_host = 0;
        potrfBatched_workspace_size<T>(handle, u, n, Barray, ldb, batchCount, &potrf_bytes);
        heevdBatched_workspace_size<T>(handle, eig_job, u, n, nev, lda, batchCount, &heevd_backend, &heevd_host);
        // Reserve 2-stage and single-loop scratch when valid < batchCount in mixed batches could flip routing.
        if (batchCount > 1 && n > 32) {
            heevd_batched_gpu_mixed_workspace_max<T>(
                handle, eig_job, u, n, nev, lda, batchCount, &heevd_backend, &heevd_host);
        }

        const std::size_t nbatch = static_cast<std::size_t>(batchCount);
        const std::size_t d_ptr = detail::padded_bytes<T*>(nbatch);
        const std::size_t d_rptr = detail::padded_bytes<R*>(nbatch);
        const std::size_t d_int = detail::padded_bytes<int>(nbatch);
        const std::size_t sub_work = detail::padded_bytes<char>(std::max(potrf_bytes, heevd_backend));

        *backend_bytes = d_ptr + d_ptr + d_rptr + (vectors ? d_ptr : 0) + d_int + sub_work;
        *host_bytes =
            3 * d_int
            + 2 * d_ptr
            + 2 * d_ptr
            + 2 * d_rptr
            + (vectors ? 2 * d_ptr : 0)
            + detail::padded_bytes<char>(heevd_host);
#else
        (void)Barray; (void)ldb; (void)eig_job;
#endif
    }
}

template <DdlaBackend Backend, typename T>
void hegvdBatched_run(
    const DdlaHandle_t& handle,
    char jobz,
    char uplo,
    int n,
    int nev,
    T* const Aarray[],
    int lda,
    T* const Barray[],
    int ldb,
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
        hegvd_cpu_workspace_size<T>(eig_job, u, n, lwork, lrwork, liwork);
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
            hegvd_cpu_exec<T>(eig_job, u, n, Aarray[b], lda, Barray[b], ldb, Warray[b],
                work, lwork, rwork, lrwork, iwork, liwork, &infoArray[b]);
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
        const std::size_t nbatch = static_cast<std::size_t>(batchCount);
        const std::size_t d_ptr = detail::padded_bytes<T*>(nbatch);
        const std::size_t d_rptr = detail::padded_bytes<R*>(nbatch);
        const std::size_t d_int = detail::padded_bytes<int>(nbatch);
        const std::size_t b_header = d_ptr + d_ptr + d_rptr + (vectors ? d_ptr : 0) + d_int;
        const std::size_t h_header =
            3 * d_int + 4 * d_ptr + 2 * d_rptr + (vectors ? 2 * d_ptr : 0);
        assert(backend_bytes >= b_header && host_bytes >= h_header);
        const std::size_t sub_bytes = backend_bytes - b_header;
        const std::size_t heevd_host = host_bytes - h_header;

        char* b_cur = static_cast<char*>(backend_work);
        T** const d_A_act = detail::take<T*>(b_cur, nbatch);
        T** const d_B_act = detail::take<T*>(b_cur, nbatch);
        R** const d_W_act = detail::take<R*>(b_cur, nbatch);
        T** const d_Z_act = vectors ? detail::take<T*>(b_cur, nbatch) : nullptr;
        int* const d_info_act = detail::take<int>(b_cur, nbatch);
        char* const sub_work = detail::take<char>(b_cur, sub_bytes);
        assert(static_cast<std::size_t>(b_cur - static_cast<char*>(backend_work)) <= backend_bytes);
        (void)backend_bytes;

        char* h_cur = static_cast<char*>(host_work);
        int* const h_info = detail::take<int>(h_cur, nbatch);
        int* const h_orig_idx = detail::take<int>(h_cur, nbatch);
        int* const h_info_act = detail::take<int>(h_cur, nbatch);
        T** const h_A = detail::take<T*>(h_cur, nbatch);
        T** const h_A_act = detail::take<T*>(h_cur, nbatch);
        T** const h_B = detail::take<T*>(h_cur, nbatch);
        T** const h_B_act = detail::take<T*>(h_cur, nbatch);
        R** const h_W = detail::take<R*>(h_cur, nbatch);
        R** const h_W_act = detail::take<R*>(h_cur, nbatch);
        T** const h_Z = vectors ? detail::take<T*>(h_cur, nbatch) : nullptr;
        T** const h_Z_act = vectors ? detail::take<T*>(h_cur, nbatch) : nullptr;
        char* const heevd_host_ptr = detail::take<char>(h_cur, heevd_host);
        assert(static_cast<std::size_t>(h_cur - static_cast<char*>(host_work)) <= host_bytes);
        (void)host_bytes;

        auto* const main_stream = static_cast<gpuStream_t>(handle->stream);

        // 1. Cholesky factorize B[i] in-place.
        potrfBatched_run<DdlaBackend::GPU, T>(
            handle, u, n, Barray, ldb, infoArray, batchCount, sub_work, sub_bytes);

        GPU_CHECK(gpuMemcpyAsync(h_info, infoArray, nbatch * sizeof(int), gpuMemcpyDeviceToHost, main_stream));
        GPU_CHECK(gpuStreamSynchronize(main_stream));

        int valid = 0;
        for (int i = 0; i < batchCount; ++i) {
            if (h_info[i] == 0) {
                h_orig_idx[valid++] = i;
            } else {
                h_info[i] = n + h_info[i];
            }
        }

        if (valid == 0) {
            GPU_CHECK(gpuMemcpyAsync(infoArray, h_info, nbatch * sizeof(int), gpuMemcpyHostToDevice, main_stream));
            return;
        }

        auto run_active_batch = [&](int act_count, T* const A_act[], T* const B_act[],
                                    R* const W_act[], T* const Z_act[], int* info_act) {
            // 2. Complete A[i] from the uplo triangle, then reduce C = U^-H A U^-1 or L^-1 A L^-H.
            hermBatched_run<DdlaBackend::GPU, T>(handle, u, n, A_act, lda, act_count, true);
            if (u == 'U') {
                blas_impl::trsmBatched_run<DdlaBackend::GPU, T>(
                    handle, 'L', 'U', 'C', 'N', n, n, T(1), B_act, ldb, A_act, lda, act_count);
                blas_impl::trsmBatched_run<DdlaBackend::GPU, T>(
                    handle, 'R', 'U', 'N', 'N', n, n, T(1), B_act, ldb, A_act, lda, act_count);
            } else {
                blas_impl::trsmBatched_run<DdlaBackend::GPU, T>(
                    handle, 'L', 'L', 'N', 'N', n, n, T(1), B_act, ldb, A_act, lda, act_count);
                blas_impl::trsmBatched_run<DdlaBackend::GPU, T>(
                    handle, 'R', 'L', 'C', 'N', n, n, T(1), B_act, ldb, A_act, lda, act_count);
            }

            // 3. Standard Hermitian eigensolve on reduced C, writing nev vectors to Z_act.
            heevdBatched_run<DdlaBackend::GPU, T>(
                handle, eig_job, u, n, nev, A_act, lda, W_act, Z_act, ldz, info_act, act_count,
                sub_work, sub_bytes, heevd_host_ptr, heevd_host);

            // 4. Back-transform X = U^-1 Z or L^-H Z for the nev selected eigenvectors.
            if (vectors) {
                blas_impl::trsmBatched_run<DdlaBackend::GPU, T>(
                    handle, 'L', u, u == 'U' ? 'N' : 'C', 'N', n, nev, T(1),
                    B_act, ldb, Z_act, ldz, act_count);
            }
        };

        if (valid == batchCount) {
            run_active_batch(batchCount, Aarray, Barray, Warray, vectors ? Zarray : nullptr, infoArray);
            return;
        }

        // Mixed batch: filter out failed B[i] so A[i], W[i], and separate Z[i] remain unchanged.
        const std::size_t ptr_bytes = nbatch * sizeof(T*);
        const std::size_t rptr_bytes = nbatch * sizeof(R*);
        GPU_CHECK(gpuMemcpyAsync(h_A, Aarray, ptr_bytes, gpuMemcpyDeviceToHost, main_stream));
        GPU_CHECK(gpuMemcpyAsync(h_B, Barray, ptr_bytes, gpuMemcpyDeviceToHost, main_stream));
        GPU_CHECK(gpuMemcpyAsync(h_W, Warray, rptr_bytes, gpuMemcpyDeviceToHost, main_stream));
        if (vectors)
            GPU_CHECK(gpuMemcpyAsync(h_Z, Zarray, ptr_bytes, gpuMemcpyDeviceToHost, main_stream));
        GPU_CHECK(gpuStreamSynchronize(main_stream));

        for (int jdx = 0; jdx < valid; ++jdx) {
            const int src = h_orig_idx[jdx];
            h_A_act[jdx] = h_A[src];
            h_B_act[jdx] = h_B[src];
            h_W_act[jdx] = h_W[src];
            if (vectors) h_Z_act[jdx] = h_Z[src];
        }

        const std::size_t act_ptr_bytes = static_cast<std::size_t>(valid) * sizeof(T*);
        const std::size_t act_rptr_bytes = static_cast<std::size_t>(valid) * sizeof(R*);
        GPU_CHECK(gpuMemcpyAsync(d_A_act, h_A_act, act_ptr_bytes, gpuMemcpyHostToDevice, main_stream));
        GPU_CHECK(gpuMemcpyAsync(d_B_act, h_B_act, act_ptr_bytes, gpuMemcpyHostToDevice, main_stream));
        GPU_CHECK(gpuMemcpyAsync(d_W_act, h_W_act, act_rptr_bytes, gpuMemcpyHostToDevice, main_stream));
        if (vectors)
            GPU_CHECK(gpuMemcpyAsync(d_Z_act, h_Z_act, act_ptr_bytes, gpuMemcpyHostToDevice, main_stream));
        GPU_CHECK(gpuMemsetAsync(d_info_act, 0, static_cast<std::size_t>(valid) * sizeof(int), main_stream));

        run_active_batch(valid, d_A_act, d_B_act, d_W_act, vectors ? d_Z_act : nullptr, d_info_act);

        GPU_CHECK(gpuMemcpyAsync(h_info_act, d_info_act, static_cast<std::size_t>(valid) * sizeof(int),
            gpuMemcpyDeviceToHost, main_stream));
        GPU_CHECK(gpuStreamSynchronize(main_stream));
        for (int jdx = 0; jdx < valid; ++jdx)
            h_info[h_orig_idx[jdx]] = h_info_act[jdx];
        GPU_CHECK(gpuMemcpyAsync(infoArray, h_info, nbatch * sizeof(int), gpuMemcpyHostToDevice, main_stream));
#else
        (void)handle; (void)Aarray; (void)Barray; (void)ldb; (void)Warray; (void)Zarray; (void)ldz;
        (void)infoArray; (void)backend_work; (void)backend_bytes; (void)host_work; (void)host_bytes;
#endif
    }
}

} // namespace lapack_impl

namespace {

template <DdlaBackend Backend, typename T>
void batched_geig_allocate(
    const DdlaHandle_t& handle,
    char jobz, char uplo, int n, int nev,
    T* const Aarray[], int lda,
    T* const Barray[], int ldb,
    typename real_type<T>::type* const Warray[],
    T* const Zarray[], int ldz,
    int* infoArray, int batchCount)
{
    lapack_impl::hegvdBatched_check<Backend, T>(
        handle, jobz, uplo, n, nev, Aarray, lda, Barray, ldb, Warray, Zarray, ldz, infoArray, batchCount);
    std::size_t backend_bytes = 0, host_bytes = 0;
    lapack_impl::hegvdBatched_workspace_size<T>(
        handle, jobz, uplo, n, nev, lda, Barray, ldb, batchCount, &backend_bytes, &host_bytes);
    vector<char> backend_work(handle);
    if (backend_bytes > 0) backend_work.resize(backend_bytes);
    std::vector<char> host_work(host_bytes);
    lapack_impl::hegvdBatched_run<Backend, T>(
        handle, jobz, uplo, n, nev, Aarray, lda, Barray, ldb, Warray, Zarray, ldz, infoArray, batchCount,
        backend_work.data(), backend_bytes, host_work.data(), host_bytes);
}

} // namespace

template <DdlaBackend Backend, typename T>
void sygvdBatched(
    const DdlaHandle_t& handle,
    char jobz, char uplo,
    int n, int nev,
    T* const Aarray[], int lda,
    T* const Barray[], int ldb,
    T* const Warray[],
    T* const Zarray[], int ldz,
    int* infoArray,
    int batchCount)
{
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
        "sygvdBatched requires real float or double scalars");
    batched_geig_allocate<Backend, T>(
        handle, jobz, uplo, n, nev, Aarray, lda, Barray, ldb, Warray, Zarray, ldz, infoArray, batchCount);
}

template <DdlaBackend Backend, typename T>
void hegvdBatched(
    const DdlaHandle_t& handle,
    char jobz, char uplo,
    int n, int nev,
    T* const Aarray[], int lda,
    T* const Barray[], int ldb,
    typename real_type<T>::type* const Warray[],
    T* const Zarray[], int ldz,
    int* infoArray,
    int batchCount)
{
    static_assert(std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>>,
        "hegvdBatched requires complex float or complex double scalars");
    batched_geig_allocate<Backend, T>(
        handle, jobz, uplo, n, nev, Aarray, lda, Barray, ldb, Warray, Zarray, ldz, infoArray, batchCount);
}

#define INSTANTIATE_HEGVD_BATCHED_CHECK_RUN(BACKEND, TYPE)                     \
    template void lapack_impl::hegvdBatched_check<BACKEND, TYPE>(              \
        const DdlaHandle_t&, char&, char&, int, int, TYPE* const[], int,       \
        TYPE* const[], int, typename real_type<TYPE>::type* const[],           \
        TYPE* const[], int, const int*, int);                                  \
    template void lapack_impl::hegvdBatched_run<BACKEND, TYPE>(                \
        const DdlaHandle_t&, char, char, int, int, TYPE* const[], int,         \
        TYPE* const[], int, typename real_type<TYPE>::type* const[],           \
        TYPE* const[], int, int*, int, void*, std::size_t, void*, std::size_t)

#define INSTANTIATE_HEGVD_BATCHED_SIZE(TYPE)                                   \
    template void lapack_impl::hegvdBatched_workspace_size<TYPE>(              \
        const DdlaHandle_t&, char, char, int, int, int, TYPE* const[], int, int, \
        std::size_t*, std::size_t*)

DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_HEGVD_BATCHED_CHECK_RUN)
DDLA_FOR_EACH_TYPE(INSTANTIATE_HEGVD_BATCHED_SIZE)

#define INSTANTIATE_SYGVD_BATCHED(B)                                           \
    template void sygvdBatched<B, float>(                                      \
        const DdlaHandle_t&, char, char, int, int, float* const[], int,        \
        float* const[], int, float* const[], float* const[], int, int*, int);  \
    template void sygvdBatched<B, double>(                                     \
        const DdlaHandle_t&, char, char, int, int, double* const[], int,       \
        double* const[], int, double* const[], double* const[], int, int*, int); \
    template void hegvdBatched<B, std::complex<float>>(                        \
        const DdlaHandle_t&, char, char, int, int, std::complex<float>* const[], int, \
        std::complex<float>* const[], int, float* const[], std::complex<float>* const[], int, int*, int); \
    template void hegvdBatched<B, std::complex<double>>(                       \
        const DdlaHandle_t&, char, char, int, int, std::complex<double>* const[], int, \
        std::complex<double>* const[], int, double* const[], std::complex<double>* const[], int, int*, int)

DDLA_FOR_EACH_BACKEND(INSTANTIATE_SYGVD_BATCHED)

#undef INSTANTIATE_SYGVD_BATCHED
#undef INSTANTIATE_HEGVD_BATCHED_SIZE
#undef INSTANTIATE_HEGVD_BATCHED_CHECK_RUN

} // namespace ddla
