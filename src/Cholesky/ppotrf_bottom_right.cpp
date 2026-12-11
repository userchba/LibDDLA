#include "cholesky_workspace.h"
#include "BLAS/blas_impl.h"
#include "check_agree.h"
#include "potrf_bottom_right_internal.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <complex>
#include <type_traits>

#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include "ddla_desc.h"
#include "ddla_connector.h"
#include "ddla_stream.h"
#include "plan_util.h"
#include "require_backend.h"
#include "comm_traits.h"
#include "instantiate.h"

namespace ddla {

namespace cholesky_impl {

namespace {

struct BottomRightGeometry {
    const DdlaHandle_t h;
    const char uplo;
    const bool upper;
    const int n, nb, ld;
    const int nprocs_dim, myprow, mypcol;
    const int row_source, col_source;
    const int relay_row, relay_col;
    const int local_rows, local_cols;
    const int* const desc;

    BottomRightGeometry(const DdlaHandle_t& handle, char triangle, int order, const int* descA)
        : h(handle), uplo(triangle), upper(triangle == 'U'),
          n(order), nb(descA[DDLA_NB_]), ld(descA[DDLA_LLD_]),
          nprocs_dim(handle->nprows_), myprow(handle->myprow_), mypcol(handle->mypcol_),
          row_source(descA[DDLA_RSRC_]), col_source(descA[DDLA_CSRC_]),
          // A row tile owned by relay_row under rsrc matches this column's prefix under csrc.
          relay_row((mypcol + row_source - col_source + nprocs_dim) % nprocs_dim),
          // A column tile owned by relay_col under csrc matches this row's prefix under rsrc.
          relay_col((myprow + col_source - row_source + nprocs_dim) % nprocs_dim),
          local_rows(row_count(order)), local_cols(col_count(order)),
          desc(descA)
    {}

    int row_count(int end) const { return num_loc(end, nb, myprow, row_source, nprocs_dim); }
    int col_count(int end) const { return num_loc(end, nb, mypcol, col_source, nprocs_dim); }
    int global_row(int row) const { return indx_l2g_r(desc, h, row); }
    int global_col(int col) const { return indx_l2g_c(desc, h, col); }
};

struct BottomRightStep {
    int offset, width;
    int owner_row, owner_col;
    int row_prefix, col_prefix;
    int panel_length, mirror_length;
};

template <DdlaBackend Backend, typename T>
class DistributedBottomRightCholesky {
    using Real = typename real_type<T>::type;
    static constexpr char op_conj = std::is_arithmetic_v<T> ? 'T' : 'C';

    const BottomRightGeometry g_;
    T* const a_;
    T** left_array_;
    T** right_array_;
    T** target_array_;
    T** h_left_array_;
    T** h_right_array_;
    T** h_target_array_;
    int* info_buffer_;
    T* diag_;
    T* first_;
    T* second_;
    T* row_panel_;
    T* col_panel_;
    void* solver_;
    std::size_t solver_bytes_;
    std::size_t max_batch_count_;

    void launch_gemm_batch(int width, int ld_left, int ld_right, int batch_count)
    {
        if (batch_count <= 0) return;
        const std::size_t ptr_bytes = static_cast<std::size_t>(batch_count) * sizeof(T*);
        DDLA_CHECK(ddlaMemcpy(g_.h, left_array_, h_left_array_, ptr_bytes));
        DDLA_CHECK(ddlaMemcpy(g_.h, right_array_, h_right_array_, ptr_bytes));
        DDLA_CHECK(ddlaMemcpy(g_.h, target_array_, h_target_array_, ptr_bytes));
        blas_impl::gemmBatched_run<Backend, T>(
            g_.h,
            g_.upper ? 'N' : op_conj,
            g_.upper ? op_conj : 'N',
            g_.nb, g_.nb, width,
            T(-1),
            left_array_, ld_left,
            right_array_, ld_right,
            T(1),
            target_array_, g_.ld,
            batch_count
        );
    }

public:
    DistributedBottomRightCholesky(
        const DdlaHandle_t& handle, char uplo, int n, T* a, const int* desc,
        void* backend_work, std::size_t backend_bytes,
        void* host_work, [[maybe_unused]] std::size_t host_bytes
    )
        : g_(handle, uplo, n, desc), a_(a)
    {
        assert(a_ != nullptr || g_.local_rows == 0 || g_.local_cols == 0);

        // Carve in the exact order ppotrf_bottom_right_workspace_size counts (cholesky_workspace.h).
        // The diagonal block shares its start with first_; solver_ overlays second_.
        max_batch_count_ = batch_capacity(handle, n, desc);
        std::size_t count[3];
        panel_counts(handle, uplo, n, desc, true, count);
        char* const base = static_cast<char*>(backend_work);
        char* w = base;
        left_array_ = detail::take<T*>(w, max_batch_count_);
        right_array_ = detail::take<T*>(w, max_batch_count_);
        target_array_ = detail::take<T*>(w, max_batch_count_);
        info_buffer_ = detail::take<int>(w, 1);
        char* front = w;
        diag_ = detail::take<T>(front, count[0]);
        first_ = detail::take<T>(w, count[1]);
        w = std::max(w, front);
        solver_ = w;
        solver_bytes_ = backend_bytes - static_cast<std::size_t>(w - base);
        second_ = detail::take<T>(w, count[2]);
        assert(static_cast<std::size_t>(w - base) <= backend_bytes);
        row_panel_ = g_.upper ? first_ : second_;
        col_panel_ = g_.upper ? second_ : first_;

        char* hw = static_cast<char*>(host_work);
        h_left_array_ = detail::take<T*>(hw, max_batch_count_);
        h_right_array_ = detail::take<T*>(hw, max_batch_count_);
        h_target_array_ = detail::take<T*>(hw, max_batch_count_);
        assert(static_cast<std::size_t>(hw - static_cast<char*>(host_work)) <= host_bytes);
    }

    BottomRightStep step_at(int offset) const
    {
        const int width = std::min(g_.nb, g_.n - offset);
        const int row_prefix = g_.row_count(offset);
        const int col_prefix = g_.col_count(offset);
        assert(row_prefix % g_.nb == 0);
        assert(col_prefix % g_.nb == 0);
        return {
            offset, width,
            indxg2p(offset, g_.nb, g_.row_source, g_.nprocs_dim),
            indxg2p(offset, g_.nb, g_.col_source, g_.nprocs_dim),
            row_prefix, col_prefix,
            g_.upper ? row_prefix : col_prefix,
            g_.upper ? col_prefix : row_prefix
        };
    }

    bool factor_diagonal(const BottomRightStep& step, int& info)
    {
        int block_info = 0;
        if (g_.myprow == step.owner_row && g_.mypcol == step.owner_col) {
            T* const local_diag = a_ + step.row_prefix + std::size_t(step.col_prefix) * g_.ld;
            detail::potrf_bottom_right_block<Backend>(
                g_.uplo, step.width, local_diag, g_.ld,
                step.offset, diag_, info_buffer_, block_info, g_.h, solver_, solver_bytes_
            );
        }
        MPI_CHECK(MPI_Bcast(&block_info, 1, MPI_INT,
            g_.h->rc_to_rank(step.owner_row, step.owner_col), g_.h->comm));
        info = block_info;
        if (info != 0) {
            DDLA_CHECK(ddlaSynchronize(g_.h));
            return false;
        }
        if (step.offset == 0) return true;
        if (g_.myprow == step.owner_row && g_.mypcol == step.owner_col) {
            const T* const local_diag = a_ + step.row_prefix + std::size_t(step.col_prefix) * g_.ld;
            DDLA_CHECK(ddlaMemcpy2D(g_.h, diag_, std::size_t(step.width) * sizeof(T),
                local_diag, std::size_t(g_.ld) * sizeof(T),
                std::size_t(step.width) * sizeof(T), step.width));
        }
        return true;
    }

    void solve_panel(const BottomRightStep& step)
    {
        // Upper (A = U * U^H): U01 * U11^H = A01 along the owning process column.
        // Lower (A = L^H * L): L11^H * L10 = A10 along the owning process row.
        if (step.offset == 0) return;
        const bool holds_panel = g_.upper ? (g_.mypcol == step.owner_col) : (g_.myprow == step.owner_row);
        if (!holds_panel) return;
        const CommScope along = g_.upper ? CommScope::Col : CommScope::Row;
        const int diag_root = g_.upper ? step.owner_row : step.owner_col;
        commBcast<Backend>(g_.h, along, diag_, std::size_t(step.width) * step.width, diag_root);
        if (step.panel_length <= 0) return;
        const int panel_rows = g_.upper ? step.panel_length : step.width;
        const int panel_cols = g_.upper ? step.width : step.panel_length;
        T* const local_panel = g_.upper
            ? a_ + std::size_t(step.col_prefix) * g_.ld
            : a_ + step.row_prefix;
        blas_impl::trsm_run<Backend, T>(
            g_.h, g_.upper ? 'R' : 'L', g_.uplo, op_conj, 'N',
            panel_rows, panel_cols, T(1), diag_, step.width, local_panel, g_.ld
        );
        DDLA_CHECK(ddlaMemcpy2D(g_.h, first_, std::size_t(panel_rows) * sizeof(T),
            local_panel, std::size_t(g_.ld) * sizeof(T),
            std::size_t(panel_rows) * sizeof(T), panel_cols));
    }

    void broadcast_and_mirror_panel(const BottomRightStep& step)
    {
        if (step.offset == 0) return;
        const CommScope across = g_.upper ? CommScope::Row : CommScope::Col;
        const CommScope along = g_.upper ? CommScope::Col : CommScope::Row;
        const int panel_root = g_.upper ? step.owner_col : step.owner_row;
        if (step.panel_length > 0) {
            commBcast<Backend>(g_.h, across, first_,
                std::size_t(step.panel_length) * step.width, panel_root);
        }
        // Square grids map the solved panel directly through relay ranks onto the orthogonal axis.
        if (step.mirror_length <= 0) return;
        const bool is_relay = g_.upper ? (g_.myprow == g_.relay_row) : (g_.mypcol == g_.relay_col);
        const int mirror_root = g_.upper ? g_.relay_row : g_.relay_col;
        if (is_relay) {
            assert((g_.upper ? g_.row_count(step.offset) : g_.col_count(step.offset)) == step.mirror_length);
            DDLA_CHECK(ddlaMemcpy(g_.h, second_, first_,
                std::size_t(step.mirror_length) * step.width * sizeof(T)));
        }
        commBcast<Backend>(g_.h, along, second_,
            std::size_t(step.mirror_length) * step.width, mirror_root);
    }

    void update_leading_matrix(const BottomRightStep& step)
    {
        if (step.offset == 0 || step.row_prefix <= 0 || step.col_prefix <= 0) return;
        // step.offset is always a multiple of nb, so every leading block tile is full nb-by-nb.
        const int ld_left = g_.upper ? step.row_prefix : step.width;
        const int ld_right = g_.upper ? step.col_prefix : step.width;
        int batch_count = 0;
        for (int local_col = 0; local_col < step.col_prefix; local_col += g_.nb) {
            const int global_col = g_.global_col(local_col);
            for (int local_row = 0; local_row < step.row_prefix; local_row += g_.nb) {
                const int global_row = g_.global_row(local_row);
                if (g_.upper ? global_row > global_col : global_row < global_col) continue;

                T* const target = a_ + local_row + std::size_t(local_col) * g_.ld;
                T* const left = g_.upper
                    ? row_panel_ + local_row
                    : row_panel_ + std::size_t(local_row) * step.width;
                T* const right = g_.upper
                    ? col_panel_ + local_col
                    : col_panel_ + std::size_t(local_col) * step.width;
                if (global_row == global_col) {
                    blas_impl::herk_run<Backend, T>(
                        g_.h, g_.uplo, g_.upper ? 'N' : 'C',
                        g_.nb, step.width, Real(-1), left, ld_left, Real(1), target, g_.ld
                    );
                    continue;
                }

                assert(static_cast<std::size_t>(batch_count) < max_batch_count_);
                h_left_array_[batch_count] = left;
                h_right_array_[batch_count] = right;
                h_target_array_[batch_count] = target;
                ++batch_count;
            }
        }
        launch_gemm_batch(step.width, ld_left, ld_right, batch_count);
    }
};

} // namespace

template <DdlaBackend Backend>
void ppotrf_bottom_right_check(const DdlaHandle_t& h, char uplo, int n, const void* A, const int* d)
{
    detail::agree_check(h, "ppotrf_bottom_right", [&](detail::Agree&) {
        check_desc(d, h);
        detail::require_backend<Backend>(h, "ppotrf_bottom_right");
        if ((uplo != 'L' && uplo != 'U') || n < 0 || n > d[DDLA_M_] || n > d[DDLA_N_]
            || d[DDLA_MB_] != d[DDLA_NB_] || h->nprows_ != h->npcols_)
            throw std::invalid_argument("ppotrf_bottom_right: invalid triangle, dimensions, blocks or grid");
        const int ml = num_loc(n, d[DDLA_MB_], h->myprow_, d[DDLA_RSRC_], h->nprows_);
        const int nl = num_loc(n, d[DDLA_NB_], h->mypcol_, d[DDLA_CSRC_], h->npcols_);
        if (n && ml && nl && !A) throw std::invalid_argument("ppotrf_bottom_right: null local matrix");
    });
}

template <DdlaBackend Backend, class T>
void ppotrf_bottom_right_run(
    const DdlaHandle_t& handle, char uplo, int n,
    T* A, const int* descA, int& info,
    void* backend_work, std::size_t backend_bytes, void* host_work, [[maybe_unused]] std::size_t host_bytes
)
{
    if (handle->nprocs == 1) {
        lapack_impl::potrf_bottom_right_run<Backend, T>(handle, uplo, n, A, descA[DDLA_LLD_], info,
            backend_work, backend_bytes);
        return;
    }

    info = 0;
    if (n == 0) return;

    try {
        DistributedBottomRightCholesky<Backend, T> cholesky(handle, uplo, n, A, descA,
            backend_work, backend_bytes, host_work, host_bytes);
        const int nb = descA[DDLA_NB_];
        for (int block_start = ((n - 1) / nb) * nb; block_start >= 0; block_start -= nb) {
            const BottomRightStep step = cholesky.step_at(block_start);
            if (!cholesky.factor_diagonal(step, info)) return;
            cholesky.solve_panel(step);
            cholesky.broadcast_and_mirror_panel(step);
            cholesky.update_leading_matrix(step);
            DDLA_CHECK(ddlaSynchronize(handle));
        }
        DDLA_CHECK(ddlaSynchronize(handle));
    } catch (...) {
        (void)ddlaSynchronize(handle);
        throw;
    }
}

} // namespace cholesky_impl

template <DdlaBackend Backend, typename T>
void ppotrf_bottom_right(
    const DdlaHandle_t& handle, char uplo, int n,
    T* A, const int* descA, int& info
)
{
    cholesky_impl::ppotrf_bottom_right_check<Backend>(handle, uplo, n, A, descA);
    info = 0;
    if (n == 0) return;
    std::size_t backend_bytes = 0, host_bytes = 0;
    vector<char> backend_work(handle);
    std::vector<char> host_work;
    auto prepare = [&] {
        cholesky_impl::ppotrf_bottom_right_workspace_size<T>(handle, uplo, n, A, descA,
            &backend_bytes, &host_bytes);
        backend_work.resize(backend_bytes);
        host_work.resize(host_bytes);
    };
    if (handle->nprocs > 1)
        detail::agree_local(handle, "ppotrf_bottom_right workspace preparation", prepare);
    else
        prepare();
    cholesky_impl::ppotrf_bottom_right_run<Backend, T>(handle, uplo, n, A, descA, info,
        backend_work.data(), backend_bytes, host_work.data(), host_bytes);
}

#define INSTANTIATE_PPOTRF_BOTTOM_RIGHT(BACKEND, TYPE)                                   \
    template void ppotrf_bottom_right<BACKEND, TYPE>(const DdlaHandle_t&, char, int, TYPE*, const int*, int&)

DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_PPOTRF_BOTTOM_RIGHT)

#undef INSTANTIATE_PPOTRF_BOTTOM_RIGHT

#define DDLA_CHOLESKY_RUN(BACKEND, TYPE) \
    template void cholesky_impl::ppotrf_bottom_right_run<BACKEND, TYPE>( \
        const DdlaHandle_t& handle, char uplo, int n, TYPE* A, const int* descA, int& info, \
        void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes);

template void cholesky_impl::ppotrf_bottom_right_check<DdlaBackend::CPU>(const DdlaHandle_t&, char, int, const void*, const int*);
DDLA_CHOLESKY_RUN(DdlaBackend::CPU, float)
DDLA_CHOLESKY_RUN(DdlaBackend::CPU, double)
DDLA_CHOLESKY_RUN(DdlaBackend::CPU, std::complex<float>)
DDLA_CHOLESKY_RUN(DdlaBackend::CPU, std::complex<double>)
#if DDLA_HAS_GPU
template void cholesky_impl::ppotrf_bottom_right_check<DdlaBackend::GPU>(const DdlaHandle_t&, char, int, const void*, const int*);
DDLA_CHOLESKY_RUN(DdlaBackend::GPU, float)
DDLA_CHOLESKY_RUN(DdlaBackend::GPU, double)
DDLA_CHOLESKY_RUN(DdlaBackend::GPU, std::complex<float>)
DDLA_CHOLESKY_RUN(DdlaBackend::GPU, std::complex<double>)
#endif
#undef DDLA_CHOLESKY_RUN

} // namespace ddla
