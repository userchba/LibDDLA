#include "BLAS/blas_impl.h"
#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include "ddla_connector.h"
#include "ddla_desc.h"
#include <algorithm>
#include <cassert>
#include <cstddef>
#include <vector>
#include <complex>
#include "ddla_stream.h"
#include "require_backend.h"
#include "check_agree.h"
#include "plan_util.h"
#include "lu_panel.h"
#include "pgetrs_impl.h"
#include "instantiate.h"

namespace ddla {

namespace lu_impl {

// Component 1.
template <DdlaBackend Backend>
void pgetrs_bpiv_check(const DdlaHandle_t& handle, char side, char trans, int n, int nrhs,
                       const int* array_descA, const int* array_descB)
{
    detail::agree_check(handle, "pgetrs_bpiv", [&](detail::Agree&) {
        check_desc(array_descB, handle);
        check_desc(array_descA, handle);
        detail::require_backend<Backend>(handle, "pgetrs_bpiv");
        check_solve("pgetrs_bpiv", side, trans, n, nrhs, array_descA, array_descB);
    });
}

// Component 2: host bytes of [ the host copy of the local block pivots (local rows of A's leading n x n block) | the
// pivots of one block (nb) | the triangular solves' ]; backend bytes of the triangular solves'.  One size serves
// both solves (both use `trans`).
template <typename T>
void pgetrs_bpiv_workspace_size(const DdlaHandle_t& handle, char side, char trans, int n, int nrhs,
                                const int* array_descA, const int* array_descB,
                                std::size_t* backend_bytes, std::size_t* host_bytes)
{
    *backend_bytes = *host_bytes = 0;
    if (n == 0 || nrhs == 0) return;
    const int m_loc_A = num_loc(n, array_descA[DDLA_MB_], handle->myprow_, array_descA[DDLA_RSRC_], handle->nprows_);
    std::size_t solve_host = 0;
    pgetrs_nopiv_workspace_size<T>(handle, side, trans, n, nrhs, array_descA, array_descB,
        backend_bytes, &solve_host);
    *host_bytes = detail::padded_bytes<int>(std::size_t(m_loc_A)) + detail::padded_bytes<int>(array_descA[DDLA_MB_])
                + solve_host;
}

namespace {

template <DdlaBackend Backend, typename T>
class BlockPivotPermutation {
    const DdlaHandle_t& h_;
    const int* const desc_;
    const int n_;
    const int nb_;
    int* const local_pivots_;
    int* const block_pivots_;

    void broadcast_block_pivots(int k, int width, int owner_row, int owner_col)
    {
        if (h_->myprow_ == owner_row && h_->mypcol_ == owner_col) {
            const int first = indxg2l(k, nb_, h_->nprows_);
            std::copy_n(local_pivots_ + first, width, block_pivots_);
        }
        // The diagonal owner supplies the same pivots for either solve orientation.
        MPI_CHECK(MPI_Bcast(block_pivots_, width, MPI_INT, h_->rc_to_rank(owner_row, owner_col), h_->comm));
    }

public:
    BlockPivotPermutation(const DdlaHandle_t& h, int n, const int* desc, int* local_pivots, int* block_pivots)
        : h_(h), desc_(desc), n_(n), nb_(desc[DDLA_MB_]), local_pivots_(local_pivots), block_pivots_(block_pivots)
    {}

    void stage(const int* pivots, int count)
    {
        DDLA_CHECK(ddlaMemcpy(h_, local_pivots_, pivots, std::size_t(count) * sizeof(int)));
        DDLA_CHECK(ddlaSynchronize(h_));
    }

    void apply_to_rhs(char side, bool forward, int nrhs, T* rhs, const int* desc_rhs)
    {
        const bool columns = side == 'R';
        const int ld = desc_rhs[DDLA_LLD_];
        const int vector_size = columns
            ? num_loc(nrhs, desc_rhs[DDLA_MB_], h_->myprow_, desc_rhs[DDLA_RSRC_], h_->nprows_)
            : num_loc(nrhs, desc_rhs[DDLA_NB_], h_->mypcol_, desc_rhs[DDLA_CSRC_], h_->npcols_);
        const int pivot_procs = columns ? h_->npcols_ : h_->nprows_;
        const std::size_t pivot_stride = columns ? ld : 1;
        const int vector_increment = columns ? 1 : ld;
        const int step = forward ? 1 : -1;

        for (int k = 0; k < n_; ) {
            const int width = std::min(nb_, n_ - k);
            const int owner_row = indxg2p(k, nb_, desc_[DDLA_RSRC_], h_->nprows_);
            const int owner_col = indxg2p(k, nb_, desc_[DDLA_CSRC_], h_->npcols_);
            broadcast_block_pivots(k, width, owner_row, owner_col);

            const bool owns_rhs = columns ? h_->mypcol_ == owner_col : h_->myprow_ == owner_row;
            if (owns_rhs && vector_size > 0) {
                // check_solve aligns the pivoted dimension of B with A.
                const int first = indxg2l(k, nb_, pivot_procs);
                T* const block = rhs + std::size_t(first) * pivot_stride;
                const int begin = forward ? 0 : width - 1;
                const int end = forward ? width : -1;
                for (int i = begin; i != end; i += step) {
                    const int target = block_pivots_[i] - 1;
                    if (target != i)
                        blas_impl::swap_run<Backend, T>(h_, vector_size,
                            block + std::size_t(i) * pivot_stride, vector_increment,
                            block + std::size_t(target) * pivot_stride, vector_increment);
                }
            }
            k += width;
        }
    }
};

} // namespace

// Component 3.
template<DdlaBackend Backend,class T>
void pgetrs_bpiv_run(const DdlaHandle_t& handle, char side, char trans, int n, int nrhs,
                     T* A, const int* array_descA,
                     int* pivots, // host for CPU, device for GPU
                     T* B, const int* array_descB,
                     void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes)
{
    try {
        if (n == 0 || nrhs == 0) return;

        const int nb = array_descA[DDLA_MB_];
        const int pivot_count = num_loc(n, nb, handle->myprow_, array_descA[DDLA_RSRC_], handle->nprows_);
        char* work = static_cast<char*>(host_work);
        int* const local_pivots = detail::take<int>(work, std::size_t(pivot_count));
        int* const block_pivots = detail::take<int>(work, std::size_t(nb));
        const std::size_t host_used = std::size_t(work - static_cast<char*>(host_work));
        assert(host_used <= host_bytes);

        BlockPivotPermutation<Backend, T> permutation(handle, n, array_descA, local_pivots, block_pivots);
        permutation.stage(pivots, pivot_count);

        // For P*A = L*U, P is the row permutation from the forward swaps.
        // Forward swaps apply P*B for a left non-transposed solve, or B*P^T
        // for a right transposed or conjugate-transposed solve.
        const bool pivot_before_solve = (side == 'L') == (trans == 'N');
        if (pivot_before_solve) permutation.apply_to_rhs(side, /*forward=*/true, nrhs, B, array_descB);
        pgetrs_nopiv_run<Backend, T>(handle, side, trans, n, nrhs, A, array_descA, B, array_descB,
            backend_work, backend_bytes, work, host_bytes - host_used);
        if (!pivot_before_solve) permutation.apply_to_rhs(side, /*forward=*/false, nrhs, B, array_descB);
    } catch (...) {
        // Retire queued host reads before the caller reuses or releases scratch.
        if (ddlaGetBackend(handle) == DdlaBackend::GPU)
            try { (void)ddlaSynchronize(handle); } catch (...) {}
        throw;
    }
}

} // namespace lu_impl

/**
 * @brief Distributed solve using the block LU factors from pgetrf_bpiv.
 *
 * The factors satisfy P*A = L*U, where P applies the recorded row swaps in
 * forward order. The pivot entries are 1-based within each block. The solve
 * broadcasts those pivots from the diagonal owner and applies each block's
 * swaps to one process row (side='L') or process column (side='R').
 *
 * Forward swaps precede the triangular solves for left non-transposed and
 * right transposed or conjugate-transposed solves. The other combinations
 * apply the swaps in reverse order within each block after solving.
 *
 * @tparam T   Scalar type.
 * @param side    'L' -- solve op(A)*X = B (B is n x nrhs);
 *                'R' -- solve X*op(A) = B (B is nrhs x n).
 * @param trans   'N', 'T' or 'C' -- operation applied to A.
 * @param n       Order of matrix A.
 * @param nrhs    Number of right-hand sides.
 * @param A     Pointer in the selected backend to LU factors (from pgetrf_bpiv).
 * @param array_descA  ScaLAPACK int[9] descriptor for A.
 * @param pivots  Pivot array in the selected backend from pgetrf_bpiv (block-local, 1-based).
 * @param B     Pointer in the selected backend to RHS / solution B (input/output).
 * @param array_descB  ScaLAPACK int[9] descriptor for B.
 */
template <DdlaBackend Backend, typename T>
void pgetrs_bpiv(
    const DdlaHandle_t& handle, char side, char trans, int n, int nrhs,
    T* A, const int* array_descA,
    int* pivots, // host for CPU, device for GPU
    T* B, const int* array_descB
)
{
    // 1. parameter check (collective).
    lu_impl::pgetrs_bpiv_check<Backend>(handle, side, trans, n, nrhs, array_descA, array_descB);
    // No-op: nothing to solve for (B is left as it is).
    if (n == 0 || nrhs == 0) return;
    // 2. the host pivots and the scratch of the triangular solves.
    std::size_t backend_bytes = 0, host_bytes = 0;
    vector<char> backend_work(handle);
    std::vector<char> host_work;
    auto prepare = [&] {
        lu_impl::pgetrs_bpiv_workspace_size<T>(handle, side, trans, n, nrhs, array_descA, array_descB,
                                               &backend_bytes, &host_bytes);
        backend_work.resize(backend_bytes);
        host_work.resize(host_bytes);
    };
    if (handle->nprocs > 1)
        detail::agree_local(handle, "pgetrs_bpiv workspace preparation", prepare);
    else
        prepare();
    // 3. the solve.
    lu_impl::pgetrs_bpiv_run<Backend, T>(handle, side, trans, n, nrhs, A, array_descA, pivots, B, array_descB,
                                         backend_work.data(), backend_bytes, host_work.data(), host_bytes);
}

#define INSTANTIATE_PGETRS_BPIV(BACKEND, TYPE)                                   \
    template void pgetrs_bpiv<BACKEND, TYPE>(const DdlaHandle_t&, char side, char trans, int n, int nrhs, \
    TYPE* A, const int* array_descA, \
    int* pivots, \
    TYPE* B, const int* array_descB); \
    template void lu_impl::pgetrs_bpiv_run<BACKEND, TYPE>(const DdlaHandle_t&, char, char, int, int, TYPE*, \
    const int*, int*, TYPE*, const int*, void*, std::size_t, void*, std::size_t)

#define INSTANTIATE_PGETRS_BPIV_SIZE(TYPE) \
    template void lu_impl::pgetrs_bpiv_workspace_size<TYPE>(const DdlaHandle_t&, char, char, int, int, const int*, \
    const int*, std::size_t*, std::size_t*)

#define INSTANTIATE_PGETRS_BPIV_CHECK(BACKEND) \
    template void lu_impl::pgetrs_bpiv_check<BACKEND>(const DdlaHandle_t&, char, char, int, int, const int*, \
    const int*)


DDLA_FOR_EACH_BACKEND(INSTANTIATE_PGETRS_BPIV_CHECK)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_PGETRS_BPIV)
DDLA_FOR_EACH_TYPE(INSTANTIATE_PGETRS_BPIV_SIZE)

#undef INSTANTIATE_PGETRS_BPIV_SIZE
#undef INSTANTIATE_PGETRS_BPIV_CHECK
#undef INSTANTIATE_PGETRS_BPIV

} // namespace ddla
