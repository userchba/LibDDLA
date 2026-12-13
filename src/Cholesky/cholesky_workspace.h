#ifndef DDLA_CHOLESKY_WORKSPACE_H
#define DDLA_CHOLESKY_WORKSPACE_H

// The distributed Cholesky routines split into the three components of plan_util.h: <r>_check (collective
// validation), <r>_workspace_size (backend and host bytes; no allocation, no communication) and <r>_run on the
// caller's scratch (no validation, no allocation).  pposv runs ppotrf, then ppotrs, on one scratch.

#include <ddla/ddla.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <exception>
#include <initializer_list>
#include <limits>
#include <stdexcept>

#include "ddla_desc.h"
#include "ddla_stream.h"
#include "lapack_impl.h"
#include "plan_util.h"
#include "PBLAS/ptrtrs_impl.h"
#include "PBLAS/pblas_workspace.h"

namespace ddla { namespace cholesky_impl {

// Every update is followed by another diagonal block. Save local failures
// until its control collective, before any rank starts the next panel.
template <class Update>
std::exception_ptr try_update(const DdlaHandle_t& h, Update update)
{
    try {
        update();
        DDLA_CHECK(ddlaSynchronize(h));
        return nullptr;
    } catch (...) {
        return std::current_exception();
    }
}

template <class Factor>
int agree_diagonal_info(const DdlaHandle_t& h, int owner, bool first,
                        std::exception_ptr failure, Factor factor)
{
    // Only the owner contributes INFO. Its diagonal depends solely on its
    // own local update, so it can factor while other ranks finish theirs.
    int status[3] = {0, 0, failure ? 1 : 0}; // INFO, factor failure, update failures
    if (h->myid == owner && !failure) {
        try {
            factor(status[0]);
        } catch (...) {
            failure = std::current_exception();
            status[1] = 1;
        }
    }
    if (first)
        MPI_CHECK(MPI_Bcast(status, 2, MPI_INT, owner, h->comm));
    else
        MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, status, 3, MPI_INT, MPI_SUM, h->comm));
    if (failure) std::rethrow_exception(failure);
    if (status[2]) throw std::runtime_error("Cholesky update failed on another rank");
    if (status[1]) throw std::runtime_error("Cholesky diagonal block failed on the owning rank");
    return status[0];
}

// Element counts of the panels of ppotrf (bottom = false) and ppotrf_bottom_right (bottom = true): count[0] the
// diagonal block (nb x nb), count[1] the panel copied out of A after the TRSM by the diagonal block (the row panel
// for uplo 'U', the column panel for 'L'), count[2] the other panel.  The row panel spans the local columns of the
// leading n x n block in ppotrf and its local rows in ppotrf_bottom_right; the column panel the opposite.
inline void panel_counts(const DdlaHandle_t& h, char uplo, int n, const int* d, bool bottom, std::size_t (&count)[3])
{
    const int nb = d[DDLA_MB_];
    const int ml = num_loc(n, nb, h->myprow_, d[DDLA_RSRC_], h->nprows_);
    const int nl = num_loc(n, nb, h->mypcol_, d[DDLA_CSRC_], h->npcols_);
    const std::size_t row = std::size_t(nb) * (bottom ? ml : nl), col = std::size_t(nb) * (bottom ? nl : ml);
    count[0] = std::size_t(nb) * nb;
    count[1] = uplo == 'U' ? row : col;
    count[2] = uplo == 'U' ? col : row;
}

// Length of each pointer list of the batched trailing update: one entry per pair of full local nb x nb tiles.
inline std::size_t batch_capacity(const DdlaHandle_t& h, int n, const int* d)
{
    const int nb = d[DDLA_MB_];
    const std::size_t batches = std::size_t(num_loc(n, nb, h->myprow_, d[DDLA_RSRC_], h->nprows_) / nb)
                              * std::size_t(num_loc(n, nb, h->mypcol_, d[DDLA_CSRC_], h->npcols_) / nb);
    if (batches > std::size_t(std::numeric_limits<int>::max())) throw std::length_error("Cholesky: batch count overflow");
    return batches;
}

// The ?potrf scratch of the diagonal blocks this rank factors: the largest vendor workspace over their orders
// (nothing on a CPU handle). ppotrf factors a block in place (lda = LLD);
// ppotrf_bottom_right uses a reverse-packed copy on the opposite triangle (lda = the order).
template <class T>
std::size_t potrf_block_bytes(const DdlaHandle_t& h, char uplo, int n, T* A, const int* d, bool bottom)
{
    const int nb = d[DDLA_MB_];
    std::size_t bytes = 0;
    int previous = 0;
    for (int k = 0; k < n; k += nb) {
        const int width = std::min(nb, n - k), order = width;
        if (order <= 0 || order == previous || indxg2p(k, nb, d[DDLA_RSRC_], h->nprows_) != h->myprow_
            || indxg2p(k, nb, d[DDLA_CSRC_], h->npcols_) != h->mypcol_) continue;
        std::size_t block = 0;
        lapack_impl::potrf_workspace_size<T>(h, bottom ? (uplo == 'U' ? 'L' : 'U') : uplo, order, A,
                                             bottom ? order : d[DDLA_LLD_], &block);
        bytes = std::max(bytes, block);
        previous = order;
    }
    return bytes;
}

// ===========================================================================
// ppotrf
// ===========================================================================

template <DdlaBackend Backend>
void ppotrf_check(const DdlaHandle_t&, char, int, const void*, int, int, const int*);

// On a square grid the two axes own the same sequence of global blocks
// when (row - RSRC) == (col - CSRC) modulo the grid dimension.
struct PanelRelay {
    int root; // coordinate in the second broadcast, or -1 for rectangular grids
    bool is_root;
};

inline PanelRelay panel_relay(const DdlaHandle_t& h, const int* d, bool column_panel)
{
    if (h->nprows_ != h->npcols_) return {-1, false};
    const int q = h->nprows_;
    const int shift = d[DDLA_RSRC_] - d[DDLA_CSRC_];
    const int root = column_panel ? (h->mypcol_ + shift + q) % q : (h->myprow_ - shift + q) % q;
    return {root, root == (column_panel ? h->myprow_ : h->mypcol_)};
}

template <class T>
void ppotrf_mirror_workspace_size(const DdlaHandle_t& h, char uplo, int n,
                                  const int* d, std::size_t* backend, std::size_t* host)
{
    *backend = *host = 0;
    if (h->nprows_ == h->npcols_) return;
    const bool lower = uplo == 'L';
    const int width = std::min(n, d[DDLA_MB_]);
    pblas::panel_workspace_size<T>(h, !lower, 'C', lower ? n : width,
        lower ? width : n, d, d, backend, host);
}

// Successful-factorization two-slot high waters. A non-positive diagonal can
// return early and use less. The query reads geometry only, including rectangular
// panel redistribution; it does not factor B or call a vendor workspace query.
// Component 2.  Backend, in carving order: [ the left / right / target pointer lists of the batched update | the
// ?potrf info word | the diagonal block and the first panel (panel_counts), which share one region because the
// diagonal block is not read once that panel is written | the second panel ].  The ?potrf scratch (the rest of the
// buffer) overlays the panels, which are written only after the diagonal block is factored. Host: the
// left / right / target lists, filled on the host and uploaded. Rectangular grids
// append PGEADD panel-redistribution scratch in both domains. n <= 0 needs nothing.
template <class T>
void ppotrf_workspace_size(const DdlaHandle_t& handle, char uplo, int n, T* A, const int* descA,
                           std::size_t* backend_bytes, std::size_t* host_bytes)
{
    *backend_bytes = *host_bytes = 0;
    if (n <= 0) return;
    if (handle->nprocs==1) {
        lapack_impl::potrf_workspace_size<T>(handle,uplo,n,A,descA[DDLA_LLD_],backend_bytes);
        if (handle->backend==DdlaBackend::GPU) *backend_bytes+=detail::padded_bytes<int>(1);
        return;
    }
    std::size_t count[3];
    panel_counts(handle, uplo, n, descA, false, count);
    const std::size_t lists = 3 * detail::padded_bytes<T*>(batch_capacity(handle, n, descA));
    const std::size_t panels = std::max(detail::padded_bytes<T>(count[0]), detail::padded_bytes<T>(count[1]))
                             + detail::padded_bytes<T>(count[2]);
    std::size_t mirror_backend = 0, mirror_host = 0;
    ppotrf_mirror_workspace_size<T>(handle, uplo, n, descA, &mirror_backend, &mirror_host);
    *backend_bytes = lists + detail::padded_bytes<int>(1)
                   + std::max(panels + mirror_backend, potrf_block_bytes<T>(handle, uplo, n, A, descA, false));
    *host_bytes = lists + mirror_host;
}

// Component 3. No validation, no allocation.
template <DdlaBackend Backend, class T>
void ppotrf_run(const DdlaHandle_t& handle, char uplo, int n, T* A, int ia, int ja, const int* descA,
                int& info,
                void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes);

// ===========================================================================
// ppotrf_bottom_right
// ===========================================================================

template <DdlaBackend Backend>
void ppotrf_bottom_right_check(const DdlaHandle_t&, char, int, const void*, const int*);

// Component 2.  Backend, in carving order: [ the left / right / target pointer lists | the ?potrf info word | the
// diagonal block (also the reverse-packed copy that is factored) and the first panel, sharing one region | the
// second panel ].  The ?potrf scratch (the rest of the buffer) overlays the second panel, which is written only
// after the diagonal block is factored.  Host: the left / right / target lists.  n <= 0 needs nothing.
template <class T>
void ppotrf_bottom_right_workspace_size(const DdlaHandle_t& handle, char uplo, int n, T* A, const int* descA,
                                        std::size_t* backend_bytes, std::size_t* host_bytes)
{
    *backend_bytes = *host_bytes = 0;
    if (n <= 0) return;
    if (handle->nprocs==1) {
        lapack_impl::potrf_bottom_right_workspace_size<T>(handle,uplo,n,A,backend_bytes);
        return;
    }
    std::size_t count[3];
    panel_counts(handle, uplo, n, descA, true, count);
    const std::size_t lists = 3 * detail::padded_bytes<T*>(batch_capacity(handle, n, descA));
    *backend_bytes = lists + detail::padded_bytes<int>(1)
                   + std::max(detail::padded_bytes<T>(count[0]), detail::padded_bytes<T>(count[1]))
                   + std::max(detail::padded_bytes<T>(count[2]),
                              potrf_block_bytes<T>(handle, uplo, n, A, descA, true));
    *host_bytes = lists;
}

// Component 3.  No validation, no allocation.
template <DdlaBackend Backend, class T>
void ppotrf_bottom_right_run(const DdlaHandle_t& handle, char uplo, int n, T* A, const int* descA, int& info,
                             void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes);

// ===========================================================================
// ppotrs
// ===========================================================================

template <DdlaBackend Backend>
void ppotrs_check(const DdlaHandle_t&, char, char, char, int, int, const void*, const int*, const void*, const int*);

// Component 2. The two triangular solves reuse the larger scratch, by domain.
// n == 0 or nrhs == 0 needs nothing.
template <class T>
void ppotrs_workspace_size(const DdlaHandle_t& handle, char side, int n, int nrhs,
                           const int* descA, const int* descB,
                           std::size_t* backend_bytes, std::size_t* host_bytes)
{
    *backend_bytes = *host_bytes = 0;
    if (n == 0 || nrhs == 0) return;
    const bool left = side == 'L';
    for (const char trans : {'N', 'C'}) {
        std::size_t solve_backend = 0, solve_host = 0;
        ptrtrs_impl::ptrtrs_workspace_size<T>(handle, side, trans, left ? n : nrhs, left ? nrhs : n, descA, descB,
                                              &solve_backend, &solve_host);
        *backend_bytes = std::max(*backend_bytes, solve_backend);
        *host_bytes = std::max(*host_bytes, solve_host);
    }
}

// Component 3.  No validation, no allocation.
template <DdlaBackend Backend, class T>
void ppotrs_run(const DdlaHandle_t& handle, char side, char uplo, char trans, int n, int nrhs,
                const T* A, const int* descA, T* B, const int* descB,
                void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes);

// ===========================================================================
// pposv
// ===========================================================================

template <DdlaBackend Backend>
void pposv_check(const DdlaHandle_t&, char, char, char, int, int, const void*, int, int, const int*, const void*,
                 int, int, const int*);

// Component 2: ppotrf and then ppotrs on the same scratch, so the larger of their scratches, kind by kind.
template <class T>
void pposv_workspace_size(const DdlaHandle_t& handle, char side, char uplo, int n, int nrhs, T* A,
                          const int* descA, const int* descB,
                          std::size_t* backend_bytes, std::size_t* host_bytes)
{
    std::size_t solve_backend = 0, solve_host = 0;
    ppotrf_workspace_size<T>(handle, uplo, n, A, descA, backend_bytes, host_bytes);
    ppotrs_workspace_size<T>(handle, side, n, nrhs, descA, descB, &solve_backend, &solve_host);
    *backend_bytes = std::max(*backend_bytes, solve_backend);
    *host_bytes = std::max(*host_bytes, solve_host);
}

// Component 3.  No validation, no allocation.
template <DdlaBackend Backend, class T>
void pposv_run(const DdlaHandle_t& handle, char side, char uplo, char trans, int n, int nrhs,
               T* A, int ia, int ja, const int* descA, T* B, int ib, int jb, const int* descB,
               int& info,
               void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes);

}} // namespace ddla::cholesky_impl

#endif // DDLA_CHOLESKY_WORKSPACE_H
