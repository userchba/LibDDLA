#include "cholesky_workspace.h"
#include "cholesky_driver_workspace.h"
#include "BLAS/blas_impl.h"
#include "check_agree.h"
#include <ddla/ddla.h>
#include "ddla_desc.h"
#include <cassert>
#include <cstddef>
#include <cstdint>
#include "ddla_connector.h"
#include "ddla_stream.h"
#include "plan_util.h"
#include "require_backend.h"
#include <algorithm>
#include <numeric>
#include "comm_traits.h"
#include "instantiate.h"

namespace ddla {

namespace cholesky_impl {

namespace {

struct CholeskyGeometry {
    const DdlaHandle_t h;
    const char uplo;
    const bool lower;
    const int n, nb, ld;
    const int nprows, npcols, myprow, mypcol;
    const int row_source, col_source;
    const int local_rows, local_cols;
    const PanelRelay relay;
    const int panel_groups, mirror_groups;
    const int* const desc;

    CholeskyGeometry(const DdlaHandle_t& handle, char triangle, int order, const int* descA)
        : h(handle), uplo(triangle), lower(triangle == 'L'),
          n(order), nb(descA[DDLA_MB_]), ld(descA[DDLA_LLD_]),
          nprows(handle->nprows_), npcols(handle->npcols_),
          myprow(handle->myprow_), mypcol(handle->mypcol_),
          row_source(descA[DDLA_RSRC_]), col_source(descA[DDLA_CSRC_]),
          local_rows(row_count(order)), local_cols(col_count(order)),
          relay(panel_relay(handle, descA, lower)),
          panel_groups((lower ? npcols : nprows) / std::gcd(nprows, npcols)),
          mirror_groups((lower ? nprows : npcols) / std::gcd(nprows, npcols)), desc(descA)
    {}

    int row_count(int end) const { return num_loc(end, nb, myprow, row_source, nprows); }
    int col_count(int end) const { return num_loc(end, nb, mypcol, col_source, npcols); }
    int global_row(int row) const { return indx_l2g_r(desc, h, row); }
    int global_col(int col) const { return indx_l2g_c(desc, h, col); }
};

struct CholeskyStep {
    int offset, width;
    int owner_row, owner_col;
    int diag_row, diag_col;
    int row_after, col_after;
    int trailing_rows, trailing_cols;
    int panel_length, mirror_length;
};

template <DdlaBackend Backend, typename T>
class DistributedCholesky {
    using Real = typename real_type<T>::type;

    const CholeskyGeometry g_;
    T* const a_;
    T** A_array_;
    T** B_array_;
    T** C_array_;
    T** h_A_array_;
    T** h_B_array_;
    T** h_C_array_;
    int* info_buffer_;
    void* solver_;
    std::size_t solver_bytes_;
    T* block_diag_;
    T* first_;
    T* second_;
    T* block_row_;
    T* block_col_;
    T** panel_tiles_ = nullptr;
    T** mirror_tiles_ = nullptr;

    // Local blocks advance by the size of their process axis. Their owner
    // on the other axis repeats after other / gcd(rows, cols) blocks.
    // Store each such group contiguously so it takes one broadcast.
    template <class Buffer>
    void map_groups(int length, int groups, T** tiles, Buffer buffer)
    {
        const int blocks = panel_tiles(length, g_.nb);
        int offset = 0;
        for (int i = 0; i < std::min(groups, blocks); ++i) {
            const int size = num_loc(length, g_.nb, i, 0, groups);
            T* const start = buffer(i, offset, size);
            for (std::int64_t t = i; t < blocks; t += groups)
                tiles[t] = start + std::size_t(t / groups) * g_.nb * g_.nb;
            offset += size;
        }
        assert(offset == length);
    }

    void launch_gemm_batch(char op_rows, char op_cols, int ld_rows, int ld_cols, int width, int batches)
    {
        if (batches <= 0) return;
        const std::size_t ptr_bytes = static_cast<std::size_t>(batches) * sizeof(T*);
        DDLA_CHECK(ddlaMemcpy(g_.h, A_array_, h_A_array_, ptr_bytes));
        DDLA_CHECK(ddlaMemcpy(g_.h, B_array_, h_B_array_, ptr_bytes));
        DDLA_CHECK(ddlaMemcpy(g_.h, C_array_, h_C_array_, ptr_bytes));
        blas_impl::gemmBatched_run<Backend, T>(g_.h, op_rows, op_cols,
            g_.nb, g_.nb, width, T(-1),
            A_array_, ld_rows, B_array_, ld_cols,
            T(1), C_array_, g_.ld, batches);
    }

    void update_general_trailing(const CholeskyStep& step)
    {
        if (step.trailing_rows <= 0 || step.trailing_cols <= 0) return;
        // Global diagonal tiles need HERK even when their process row and column differ.
        // Strictly selected tiles use GEMM; never touch the opposite triangle or parent entries.
        int batches = 0;
        // Both panels are stored as width-by-length, L^H or U.
        T** const row_tiles = g_.lower ? panel_tiles_ : mirror_tiles_;
        T** const col_tiles = g_.lower ? mirror_tiles_ : panel_tiles_;
        for (int col = 0; col < step.trailing_cols; col += g_.nb) {
            const int gc = g_.global_col(step.col_after + col);
            const int cols = std::min(g_.nb, step.trailing_cols - col);
            for (int row = 0; row < step.trailing_rows; row += g_.nb) {
                const int gr = g_.global_row(step.row_after + row);
                const int rows = std::min(g_.nb, step.trailing_rows - row);
                if (g_.lower ? gr < gc : gr > gc) continue;
                T* const target = a_ + step.row_after + row + std::size_t(step.col_after + col) * g_.ld;
                T* const left = row_tiles[row / g_.nb];
                T* const right = col_tiles[col / g_.nb];
                if (gr == gc) {
                    blas_impl::herk_run<Backend, T>(g_.h, g_.uplo, 'C', rows, step.width,
                        Real(-1), left, step.width, Real(1), target, g_.ld);
                } else if (rows == g_.nb && cols == g_.nb) {
                    h_A_array_[batches] = left;
                    h_B_array_[batches] = right;
                    h_C_array_[batches++] = target;
                } else {
                    blas_impl::gemm_run<Backend, T>(g_.h, 'C', 'N', rows, cols, step.width,
                        T(-1), left, step.width, right, step.width, T(1), target, g_.ld);
                }
            }
        }
        launch_gemm_batch('C', 'N', step.width, step.width, step.width, batches);
    }

    void update_relay_diagonal_trailing(const CholeskyStep& step)
    {
        if (step.panel_length <= 0) return;
        blas_impl::herk_run<Backend, T>(g_.h, g_.uplo, g_.lower ? 'N' : 'C',
            step.panel_length, step.width, Real(-1),
            first_, g_.lower ? step.panel_length : step.width, Real(1),
            a_ + step.row_after + std::size_t(step.col_after) * g_.ld, g_.ld);
    }

    void update_relay_offdiagonal_trailing(const CholeskyStep& step)
    {
        if (step.trailing_rows <= 0 || step.trailing_cols <= 0) return;
        // C(rows, cols) -= X(rows) * X(cols)^H ('L') or X(rows)^H * X(cols) ('U');
        // second_ holds an untransposed panel copy in relay mode.
        const char op_rows = g_.lower ? 'N' : 'C';
        const char op_cols = g_.lower ? 'C' : 'N';
        const int ld_rows = g_.lower ? step.trailing_rows : step.width;
        const int ld_cols = g_.lower ? step.trailing_cols : step.width;
        auto rows_at = [&](int offset) {
            return block_col_ + (g_.lower ? std::size_t(offset) : std::size_t(offset) * step.width);
        };
        auto cols_at = [&](int offset) {
            return block_row_ + (g_.lower ? std::size_t(offset) : std::size_t(offset) * step.width);
        };
        auto tile_at = [&](int row_offset, int col_offset) {
            return a_ + step.row_after + row_offset + std::size_t(step.col_after + col_offset) * g_.ld;
        };
        auto global_row = [&](int offset) { return g_.global_row(step.row_after + offset); };
        auto global_col = [&](int offset) { return g_.global_col(step.col_after + offset); };
        auto stored = [&](int g_row, int g_col) { return g_.lower ? g_row > g_col : g_row < g_col; };

        const int row_full = step.trailing_rows / g_.nb * g_.nb;
        const int row_remain = step.trailing_rows - row_full;
        const int col_full = step.trailing_cols / g_.nb * g_.nb;
        const int col_remain = step.trailing_cols - col_full;

        if (row_remain != 0) {
            const int g_row = global_row(row_full);
            int split = 0;
            while (split < step.trailing_cols && global_col(split) < g_row) split += g_.nb;
            split = std::min(split, step.trailing_cols);
            const int col_offset = g_.lower ? 0 : split;
            const int cols = g_.lower ? split : step.trailing_cols - split;
            if (cols > 0)
                blas_impl::gemm_run<Backend, T>(g_.h, op_rows, op_cols,
                    row_remain, cols, step.width, T(-1),
                    rows_at(row_full), ld_rows, cols_at(col_offset), ld_cols,
                    T(1), tile_at(row_full, col_offset), g_.ld);
        }
        if (col_remain != 0) {
            const int g_col = global_col(col_full);
            int split = 0;
            while (split < row_full && global_row(split) < g_col) split += g_.nb;
            const int row_offset = g_.lower ? split : 0;
            const int rows = g_.lower ? row_full - split : split;
            if (rows > 0)
                blas_impl::gemm_run<Backend, T>(g_.h, op_rows, op_cols,
                    rows, col_remain, step.width, T(-1),
                    rows_at(row_offset), ld_rows, cols_at(col_full), ld_cols,
                    T(1), tile_at(row_offset, col_full), g_.ld);
        }

        int batches = 0;
        for (int row_offset = 0; row_offset < row_full; row_offset += g_.nb) {
            const int g_row = global_row(row_offset);
            for (int col_offset = 0; col_offset < col_full; col_offset += g_.nb) {
                if (!stored(g_row, global_col(col_offset))) continue;
                h_A_array_[batches] = rows_at(row_offset);
                h_B_array_[batches] = cols_at(col_offset);
                h_C_array_[batches++] = tile_at(row_offset, col_offset);
            }
        }
        launch_gemm_batch(op_rows, op_cols, ld_rows, ld_cols, step.width, batches);
    }

public:
    DistributedCholesky(const DdlaHandle_t& handle, char uplo, int n, T* a, const int* desc,
                        void* backend_work, std::size_t backend_bytes,
                        void* host_work, [[maybe_unused]] std::size_t host_bytes)
        : g_(handle, uplo, n, desc), a_(a)
    {
        // Match ppotrf_workspace_size (cholesky_workspace.h): batched pointer lists,
        // ?potrf info word, then the shared solver / panel arena.
        const std::size_t batch_cap = batch_capacity(g_.h, g_.n, g_.desc);
        std::size_t count[3];
        panel_counts(g_.h, g_.uplo, g_.n, g_.desc, false, count);
        char* const base = static_cast<char*>(backend_work);
        char* w = base;
        A_array_ = detail::take<T*>(w, batch_cap);
        B_array_ = detail::take<T*>(w, batch_cap);
        C_array_ = detail::take<T*>(w, batch_cap);
        info_buffer_ = detail::take<int>(w, 1);
        solver_ = w;
        solver_bytes_ = backend_bytes - static_cast<std::size_t>(w - base);
        char* front = w;
        block_diag_ = detail::take<T>(front, count[0]);
        first_ = detail::take<T>(w, count[1]);
        w = std::max(w, front);
        second_ = detail::take<T>(w, count[2]);
        assert(static_cast<std::size_t>(w - base) <= backend_bytes);
        block_row_ = g_.lower ? second_ : first_;
        block_col_ = g_.lower ? first_ : second_;

        char* hw = static_cast<char*>(host_work);
        h_A_array_ = detail::take<T*>(hw, batch_cap);
        h_B_array_ = detail::take<T*>(hw, batch_cap);
        h_C_array_ = detail::take<T*>(hw, batch_cap);
        if (g_.relay.root < 0) {
            panel_tiles_ = detail::take<T*>(hw, panel_tiles(g_.lower ? g_.local_rows : g_.local_cols, g_.nb));
            mirror_tiles_ = detail::take<T*>(hw, panel_tiles(g_.lower ? g_.local_cols : g_.local_rows, g_.nb));
        }
        assert(static_cast<std::size_t>(hw - static_cast<char*>(host_work)) <= host_bytes);
    }

    CholeskyStep step_at(int offset) const
    {
        const int width = std::min(g_.nb, g_.n - offset);
        const int row_after = g_.row_count(offset + width);
        const int col_after = g_.col_count(offset + width);
        const int trailing_rows = g_.local_rows - row_after;
        const int trailing_cols = g_.local_cols - col_after;
        return {
            offset, width,
            indxg2p(offset, g_.nb, g_.row_source, g_.nprows),
            indxg2p(offset, g_.nb, g_.col_source, g_.npcols),
            g_.row_count(offset),
            g_.col_count(offset),
            row_after, col_after,
            trailing_rows, trailing_cols,
            g_.lower ? trailing_rows : trailing_cols,
            g_.lower ? trailing_cols : trailing_rows
        };
    }

    bool factor_diagonal(const CholeskyStep& step, int& info, const std::exception_ptr& update_failure)
    {
        const int owner = g_.h->rc_to_rank(step.owner_row, step.owner_col);
        const bool first = step.offset == 0;
        info = agree_diagonal_info(g_.h, owner, first, update_failure, [&](int& block_info) {
            T* const diag = a_ + step.diag_row + std::size_t(step.diag_col) * g_.ld;
            lapack_impl::potrf_run<Backend, T>(g_.h, g_.uplo, step.width, diag, g_.ld,
                info_buffer_, solver_, solver_bytes_);
            // Pack only into scratch. A failed factorization never broadcasts it.
            // POTRF, packing and the INFO copy share one stream and one check.
            if (step.offset + step.width < g_.n) {
                DDLA_CHECK(ddlaMemcpy2D(g_.h, block_diag_, std::size_t(step.width) * sizeof(T),
                    diag, std::size_t(g_.ld) * sizeof(T),
                    std::size_t(step.width) * sizeof(T), step.width));
            }
            DDLA_CHECK(ddlaMemcpy(g_.h, &block_info, info_buffer_, sizeof(int)));
            DDLA_CHECK(ddlaSynchronize(g_.h));
        });
        if (info != 0) {
            if (info > 0) info += step.offset;
            return false;
        }
        return true;
    }

    void solve_panel(const CholeskyStep& step)
    {
        // Lower: L21 * L11^H = A21 along the owning process column.
        // Upper: U11^H * U12 = A12 along the owning process row.
        const bool holds_panel = g_.lower ? g_.mypcol == step.owner_col : g_.myprow == step.owner_row;
        if (g_.relay.root < 0)
            map_groups(step.panel_length, g_.panel_groups, panel_tiles_, [&](int, int offset, int) {
                return first_ + std::size_t(offset) * step.width;
            });
        if (!holds_panel) return;
        const CommScope along = g_.lower ? CommScope::Col : CommScope::Row;
        const int diag_root = g_.lower ? step.owner_row : step.owner_col;
        commBcast<Backend>(g_.h, along, block_diag_, std::size_t(step.width) * step.width, diag_root);
        if (step.panel_length <= 0) return;
        const int panel_rows = g_.lower ? step.panel_length : step.width;
        const int panel_cols = g_.lower ? step.width : step.panel_length;
        const int panel_row0 = g_.lower ? step.row_after : step.diag_row;
        const int panel_col0 = g_.lower ? step.diag_col : step.col_after;
        T* const panel = a_ + panel_row0 + std::size_t(panel_col0) * g_.ld;
        blas_impl::trsm_run<Backend, T>(g_.h, g_.lower ? 'R' : 'L', g_.uplo, 'C', 'N',
            panel_rows, panel_cols, T(1), block_diag_, step.width, panel, g_.ld);
        if (g_.relay.root < 0) {
            // Pack inside the existing panel failure agreement, before either broadcast.
            const int chunk = g_.panel_groups == 1 ? step.panel_length : g_.nb;
            for (int i = 0; i < step.panel_length; i += chunk) {
                const T* src = panel + (g_.lower ? std::size_t(i) : std::size_t(i) * g_.ld);
                blas_impl::geam_run<Backend, T>(g_.h, g_.lower ? 'C' : 'N', 'N',
                    step.width, std::min(chunk, step.panel_length - i), T(1), src, g_.ld,
                    T(0), nullptr, 1, panel_tiles_[i / g_.nb], step.width, g_.h->stream);
            }
        } else {
            DDLA_CHECK(ddlaMemcpy2D(g_.h, first_, std::size_t(panel_rows) * sizeof(T),
                panel, std::size_t(g_.ld) * sizeof(T),
                std::size_t(panel_rows) * sizeof(T), panel_cols));
        }
        // Catch deferred TRSM and packing errors inside the panel agreement.
        if constexpr (Backend == DdlaBackend::GPU) DDLA_CHECK(ddlaSynchronize(g_.h));
    }

    void broadcast_and_mirror_panel(const CholeskyStep& step)
    {
        const CommScope along = g_.lower ? CommScope::Col : CommScope::Row;
        const CommScope across = g_.lower ? CommScope::Row : CommScope::Col;
        const int panel_root = g_.lower ? step.owner_col : step.owner_row;
        if (step.panel_length > 0)
            commBcast<Backend>(g_.h, across, first_, std::size_t(step.panel_length) * step.width, panel_root);
        if (g_.relay.root >= 0) {
            // The relay forwards its first panel and uses it directly in HERK.
            assert(!g_.relay.is_root || step.panel_length == step.mirror_length);
            T* const mirror = g_.relay.is_root ? first_ : second_;
            if (step.mirror_length > 0)
                commBcast<Backend>(g_.h, along, mirror,
                    std::size_t(step.width) * step.mirror_length, g_.relay.root);
            return;
        }
        // The first block of each mirror group identifies its source on
        // the other axis. The root reads the group in place from first_.
        const int procs = g_.lower ? g_.nprows : g_.npcols;
        const int source = g_.lower ? g_.row_source : g_.col_source;
        const int coord = g_.lower ? g_.myprow : g_.mypcol;
        const int start = g_.lower ? step.row_after : step.col_after;
        map_groups(step.mirror_length, g_.mirror_groups, mirror_tiles_,
            [&](int i, int offset, int size) {
                const int global = g_.lower ? g_.global_col(step.col_after + i * g_.nb)
                                            : g_.global_row(step.row_after + i * g_.nb);
                const int root = indxg2p(global, g_.nb, source, procs);
                T* const data = coord == root
                    ? panel_tiles_[(indxg2l(global, g_.nb, procs) - start) / g_.nb]
                    : second_ + std::size_t(offset) * step.width;
                if (procs > 1)
                    commBcast<Backend>(g_.h, along, data, std::size_t(size) * step.width, root);
                return data;
            });
    }

    void update_trailing_matrix(const CholeskyStep& step)
    {
        if (g_.relay.root < 0) {
            update_general_trailing(step);
        } else if (g_.relay.is_root) {
            update_relay_diagonal_trailing(step);
        } else {
            update_relay_offdiagonal_trailing(step);
        }
    }
};

} // namespace

template <DdlaBackend Backend>
void ppotrf_check(const DdlaHandle_t& h, char uplo, int n, const void* A, int ia, int ja, const int* d)
{
    detail::agree_check(h, "ppotrf", [&](detail::Agree&) {
        check_desc(d, h);
        detail::require_backend<Backend>(h, "ppotrf");
        if ((uplo != 'L' && uplo != 'U') || n < 0 || n > d[DDLA_M_] || n > d[DDLA_N_]
            || d[DDLA_MB_] != d[DDLA_NB_] || ia != 1 || ja != 1)
            throw std::invalid_argument("ppotrf: invalid triangle, dimensions, blocks or offsets");
        const int ml = num_loc(n, d[DDLA_MB_], h->myprow_, d[DDLA_RSRC_], h->nprows_);
        const int nl = num_loc(n, d[DDLA_NB_], h->mypcol_, d[DDLA_CSRC_], h->npcols_);
        if (n && ml && nl && !A) throw std::invalid_argument("ppotrf: null local matrix");
    });
    int signature[10] = {int(Backend), uplo, n};
    detail::descriptor_signature(signature + 3, d);
    detail::agree_signature(h, "ppotrf", signature);
}

template <DdlaBackend Backend, class T>
void ppotrf_run(
    const DdlaHandle_t& handle, char uplo, int n,
    T* A, int ia, int ja, const int* array_descA,
    int& info, // host pointer
    void* backend_work, std::size_t backend_bytes, void* host_work, [[maybe_unused]] std::size_t host_bytes
)
{
    (void)ia;
    (void)ja;
    if (n == 0) { info = 0; return; }
    if (handle->nprocs == 1) {
        char* work = static_cast<char*>(backend_work);
        int* status = &info;
        std::size_t used = 0;
        if constexpr (Backend == DdlaBackend::GPU) {
            status = detail::take<int>(work, 1);
            used = detail::padded_bytes<int>(1);
        }
        lapack_impl::potrf_run<Backend, T>(handle, uplo, n, A, array_descA[DDLA_LLD_], status,
            work, backend_bytes - used);
        if constexpr (Backend == DdlaBackend::GPU) {
            DDLA_CHECK(ddlaMemcpy(handle, &info, status, sizeof(int)));
            DDLA_CHECK(ddlaSynchronize(handle));
        }
        return;
    }

    try {
        DistributedCholesky<Backend, T> cholesky(handle, uplo, n, A, array_descA,
            backend_work, backend_bytes, host_work, host_bytes);
        const int nb = array_descA[DDLA_MB_];
        std::exception_ptr update_failure;
        for (int n_s = 0; n_s < n; n_s += nb) {
            const CholeskyStep step = cholesky.step_at(n_s);
            if (!cholesky.factor_diagonal(step, info, update_failure) || step.offset + step.width == n) break;
            // All ranks, including empty owners, must agree before the panel broadcasts.
            detail::agree_local(handle, "ppotrf panel", [&] { cholesky.solve_panel(step); });
            cholesky.broadcast_and_mirror_panel(step);
            update_failure = try_update(handle, [&] { cholesky.update_trailing_matrix(step); });
        }
    } catch (...) {
        (void)ddlaSynchronize(handle);
        throw;
    }
}

} // namespace cholesky_impl

template <DdlaBackend Backend, typename T>
void ppotrf(
    const DdlaHandle_t& handle, char uplo, int n,
    T* A, int ia, int ja, const int* array_descA,
    int& info // host pointer
)
{
    cholesky_impl::ppotrf_check<Backend>(handle, uplo, n, A, ia, ja, array_descA);
    info = 0;
    if (n == 0) return;
    cholesky_impl::CholeskyDriverWorkspace workspace(handle, "ppotrf workspace preparation",
        [&](std::size_t* backend_bytes, std::size_t* host_bytes) {
            cholesky_impl::ppotrf_workspace_size<T>(handle, uplo, n, A, array_descA,
                backend_bytes, host_bytes);
        });
    cholesky_impl::ppotrf_run<Backend, T>(handle, uplo, n, A, ia, ja, array_descA, info,
        workspace.backend.data(), workspace.backend.size(),
        workspace.host.data(), workspace.host.size());
}

#define INSTANTIATE_PPOTRF(BACKEND, TYPE)                                   \
    template void ppotrf<BACKEND, TYPE>(const DdlaHandle_t&, char uplo, int n, \
    TYPE* A, int ia, int ja, const int* array_descA, \
    int& info)

DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_PPOTRF)

#undef INSTANTIATE_PPOTRF

#define DDLA_CHOLESKY_RUN(BACKEND, TYPE) \
    template void cholesky_impl::ppotrf_run<BACKEND, TYPE>( \
        const DdlaHandle_t& handle, char uplo, int n, TYPE* A, int ia, int ja, const int* array_descA, \
        int& info, void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes);

template void cholesky_impl::ppotrf_check<DdlaBackend::CPU>(const DdlaHandle_t&, char, int, const void*, int, int, const int*);
DDLA_CHOLESKY_RUN(DdlaBackend::CPU, float)
DDLA_CHOLESKY_RUN(DdlaBackend::CPU, double)
DDLA_CHOLESKY_RUN(DdlaBackend::CPU, std::complex<float>)
DDLA_CHOLESKY_RUN(DdlaBackend::CPU, std::complex<double>)
#if DDLA_HAS_GPU
template void cholesky_impl::ppotrf_check<DdlaBackend::GPU>(const DdlaHandle_t&, char, int, const void*, int, int, const int*);
DDLA_CHOLESKY_RUN(DdlaBackend::GPU, float)
DDLA_CHOLESKY_RUN(DdlaBackend::GPU, double)
DDLA_CHOLESKY_RUN(DdlaBackend::GPU, std::complex<float>)
DDLA_CHOLESKY_RUN(DdlaBackend::GPU, std::complex<double>)
#endif
#undef DDLA_CHOLESKY_RUN

} // namespace ddla
