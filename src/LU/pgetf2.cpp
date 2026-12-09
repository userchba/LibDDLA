#include "BLAS/blas_impl.h"
#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include "ddla_desc.h"
#include <cassert>
#include <algorithm>
#include <complex>
#include <cstddef>
#include <vector>
#include <array>
#include <cstring>
#include "ddla_connector.h"
#include "ddla_stream.h"
#include "require_backend.h"
#include "comm_traits.h"
#include "lu_panel.h"
#include "pgetrf_impl.h"
#include "row_swap.h"
#include "check_agree.h"
#include "plan_util.h"

#include "pgetf2_kernels.h"
#include "instantiate.h"

namespace ddla{

namespace {

struct MaxLoc {
    double value;
    int index;
};

// The pivot metric of ?amax: |x| for real types, |re| + |im| for complex ones (what the vendor ?amax compares).
inline double pivot_metric(float v) { return std::abs(v); }
inline double pivot_metric(double v) { return std::abs(v); }
inline double pivot_metric(const std::complex<float>& v) { return std::abs(v.real()) + std::abs(v.imag()); }
inline double pivot_metric(const std::complex<double>& v) { return std::abs(v.real()) + std::abs(v.imag()); }

// Local pivot of one column: metric (|x| or |re|+|im|), zero-based index into the column, and the element.
template <DdlaBackend Backend, typename T>
void find_local_pivot(const DdlaHandle_t& handle, const T* column, int length, void* d_workspace,
                      double& metric, int& index, T& value)
{
    if constexpr (Backend == DdlaBackend::GPU) {
        detail::pgetf2_find_local_pivot(handle, column, length, d_workspace, metric, index, value);
    } else {
        (void)d_workspace;
        int one_based = 0;
        blas_impl::iamax_run<Backend, T>(handle, length, column, 1, one_based);
        index = one_based - 1;
        DDLA_CHECK(ddlaMemcpy(handle, &value, column + index, sizeof(T)));
        DDLA_CHECK(ddlaSynchronize(handle));
        metric = pivot_metric(value);
    }
}

// Divide the panel column by its pivot, then update the trailing columns.
template <DdlaBackend Backend, typename T>
void divide_update(const DdlaHandle_t& handle, int length_row, int length_col, const T& pivot,
                  T* column, const T* pivot_row, T* trailing, int lld)
{
    if constexpr (Backend == DdlaBackend::GPU) {
        // For a short trailing update, one launch outweighs GERU's wider parallelism.
        constexpr int max_fused_columns = 8;
        if (length_col > 0 && length_col <= max_fused_columns) {
            detail::pgetf2_rscl_update(handle, length_row, length_col, pivot,
                                       column, pivot_row, trailing, lld);
            return;
        }
    }
    blas_impl::rscl_run<Backend, T>(handle, length_row, pivot, column, 1);
    if (length_col > 0)
        blas_impl::geru_run<Backend, T>(handle, length_row, length_col, T(-1), column, 1,
                                        pivot_row, 1, trailing, lld);
}

} // namespace

// Size of the in-place method (lu_panel.h): [ temp | peer ], then the pivot search's result slot on a GPU handle.
template <typename T>
void lu_impl::inplace_workspace_size(const DdlaHandle_t& h, int swap_count, std::size_t* backend_bytes)
{
    *backend_bytes = 2*detail::padded_bytes<T>(std::size_t(std::max(1,swap_count)));
#if DDLA_HAS_GPU
    if (h->backend == DdlaBackend::GPU) *backend_bytes += detail::pgetf2_pivot_workspace_size<T>();
#else
    (void)h;
#endif
}

namespace {

struct PivotColumn {
    int global_row, local_row, local_col, owner_row, trailing_cols;
};

template <typename T>
struct SelectedPivot {
    int global_row = 0;
    T value{};
};

template <DdlaBackend Backend, typename T>
class InplaceLuPanel {
    const DdlaHandle_t h_;
    T* const a_;
    const int* const desc_;
    const int width_, nb_, ld_, row0_, row_end_, swap_begin_, swap_count_, local_col_, owner_col_;
    T* temp_;
    T* peer_;
    void* pivot_workspace_;

    int local_row_count(int end) const
    {
        return num_loc(end, nb_, h_->myprow_, desc_[DDLA_RSRC_], h_->nprows_);
    }

    int local_col_count(int end) const
    {
        return num_loc(end, nb_, h_->mypcol_, desc_[DDLA_CSRC_], h_->npcols_);
    }

    int row_owner(int row) const
    {
        return indxg2p(row, nb_, desc_[DDLA_RSRC_], h_->nprows_);
    }

public:
    InplaceLuPanel(const DdlaHandle_t& h, int m, int n, int width, T* a, int ia, int ja, const int* desc,
        int swap_ja, void* backend_work, [[maybe_unused]] std::size_t backend_bytes)
        : h_(h), a_(a), desc_(desc), width_(width), nb_(desc[DDLA_MB_]), ld_(desc[DDLA_LLD_]), row0_(ia - 1),
          row_end_(local_row_count(row0_ + m)), swap_begin_(local_col_count(swap_ja - 1)),
          swap_count_(local_col_count(ja - 1 + n) - swap_begin_),
          local_col_(indx_g2l_c(desc_, h_, ja - 1)),
          owner_col_(indxg2p(ja - 1, nb_, desc_[DDLA_CSRC_], h_->npcols_))
    {
        assert(width_ <= std::min({m, n, nb_ - (ja - 1) % nb_}));
        assert(width_ <= detail::kLuPivotBatch);
        // Match inplace_workspace_size: swap buffers, then the pivot search result.
        char* work = static_cast<char*>(backend_work);
        const std::size_t swap_elements = std::max(1, swap_count_);
        temp_ = detail::take<T>(work, swap_elements);
        peer_ = detail::take<T>(work, swap_elements);
        pivot_workspace_ = work;
        assert(std::size_t(work - static_cast<char*>(backend_work)) <= backend_bytes);
        assert(!owns_panel_column() || std::size_t(width_) <= swap_elements);
    }

    bool owns_panel_column() const { return local_col_ >= 0; }

    PivotColumn column_at(int offset) const
    {
        const int row = row0_ + offset;
        return {row, local_row_count(row), local_col_ + offset, row_owner(row), width_ - offset - 1};
    }

    SelectedPivot<T> select_pivot(const PivotColumn& column)
    {
        SelectedPivot<T> pivot;
        std::array<unsigned char, sizeof(int) + sizeof(T)> message{};
        if (owns_panel_column()) {
            MaxLoc local{-1.0, -1}, global{-1.0, -1};
            T local_value{};
            if (column.local_row < row_end_) {
                int index = 0;
                find_local_pivot<Backend, T>(h_, a_ + column.local_row + std::size_t(column.local_col) * ld_,
                    row_end_ - column.local_row, pivot_workspace_, local.value, index, local_value);
                local.index = indx_l2g_r(desc_, h_, column.local_row + index);
            }
            MPI_CHECK(MPI_Allreduce(&local, &global, 1, MPI_DOUBLE_INT, MPI_MAXLOC, h_->col_comm));
            pivot.global_row = global.index;
            const int winner = row_owner(global.index);
            if (h_->myprow_ == winner) pivot.value = local_value;
            MPI_CHECK(MPI_Bcast(&pivot.value, static_cast<int>(sizeof(T)), MPI_BYTE, winner, h_->col_comm));
            std::memcpy(message.data(), &pivot.global_row, sizeof(int));
            std::memcpy(message.data() + sizeof(int), &pivot.value, sizeof(T));
        }
        // Share the selected row and value across every process row.
        MPI_CHECK(MPI_Bcast(message.data(), static_cast<int>(message.size()), MPI_BYTE, owner_col_, h_->row_comm));
        std::memcpy(&pivot.global_row, message.data(), sizeof(int));
        std::memcpy(&pivot.value, message.data() + sizeof(int), sizeof(T));
        return pivot;
    }

    void swap_pivot_row(const PivotColumn& column, int pivot_row)
    {
        if (swap_count_ > 0)
            detail::swap_rows<Backend, T>(h_, a_, desc_, column.global_row, swap_begin_,
                a_, desc_, pivot_row, swap_begin_, swap_count_, temp_, peer_);
    }

    void broadcast_pivot_row(const PivotColumn& column)
    {
        if (column.trailing_cols == 0) return;
        // The pivot row reuses the swap buffer after the exchange.
        if (h_->myprow_ == column.owner_row)
            DDLA_CHECK(ddlaMemcpy2D(h_, temp_, sizeof(T),
                a_ + column.local_row + std::size_t(column.local_col + 1) * ld_,
                std::size_t(ld_) * sizeof(T), sizeof(T), column.trailing_cols));
        commBcast<Backend>(h_, CommScope::Col, temp_, std::size_t(column.trailing_cols), column.owner_row);
    }

    void rscl_update(const PivotColumn& column, const T& pivot)
    {
        const int row_after = column.local_row + (h_->myprow_ == column.owner_row);
        if (row_after < row_end_) {
            T* const multipliers = a_ + row_after + std::size_t(column.local_col) * ld_;
            divide_update<Backend, T>(h_, row_end_ - row_after, column.trailing_cols, pivot,
                multipliers, temp_, column.trailing_cols > 0 ? multipliers + ld_ : multipliers, ld_);
        }
    }
};

} // namespace

template <DdlaBackend Backend, typename T>
void lu_impl::factor_inplace(const DdlaHandle_t& h, int m, int n, int width, T* A,
                             int ia, int ja, const int* desc, int* ipiv, int& info, int swap_ja,
                             void* backend_work, std::size_t backend_bytes)
{
    info = 0;
    if (width == 0) return;
    InplaceLuPanel<Backend, T> panel(h, m, n, width, A, ia, ja, desc, swap_ja, backend_work, backend_bytes);

    std::array<int, detail::kLuPivotBatch> selected{};
    for (int k = 0; k < width; ++k) {
        const PivotColumn column = panel.column_at(k);
        const auto pivot = panel.select_pivot(column);
        selected[k] = pivot.global_row + 1;
        panel.swap_pivot_row(column, pivot.global_row);
        if (std::abs(pivot.value) == 0.0) {
            info = k + 1;
            break;
        }
        if (panel.owns_panel_column()) {
            panel.broadcast_pivot_row(column);
            panel.rscl_update(column, pivot.value);
        }
    }
    const int first = indx_g2l_r(desc, h, ia - 1);
    if (first >= 0)
        store_pivots<Backend>(h, info > 0 ? info : width, selected.data(), ipiv + first);
    if (info != 0) DDLA_CHECK(ddlaSynchronize(h));
}

namespace lu_impl {

// Component 1: the checks of the public entry.  Collective (detail::agree_check): a failure on any rank throws on
// every rank, and the DDLA_LU_PANEL selector must be the same on every rank.  Returns the agreed selector.
template <DdlaBackend Backend>
bool pgetf2_check(const DdlaHandle_t& handle, int m, int n, int width, const void* A, int ia, int ja,
                  const int* desc, const int* ipiv)
{
    return detail::agree_check(handle, "pgetf2", [&](detail::Agree& agree) -> bool {
        detail::require_backend<Backend>(handle, "pgetf2");
        check_desc(desc, handle);
        check_region("pgetf2", handle, m, n, A, ia, ja, desc, ipiv, width < 0 ? -2 : width, true);
        const bool gather = gather_mode(handle);
        agree.mode("DDLA_LU_PANEL", gather ? 1 : 0);
        return gather;
    });
}

// Component 2: backend bytes of one region that the row of U broadcast between the inner subpanels (width x
// inner_width entries) and the subpanels' method -- the in-place method, or the gathered one of every subpanel --
// use in turn: a subpanel's method returns before the row of U is copied out, and the update that reads it is
// enqueued before the next method starts.  Host bytes of the gathered method.
template <typename T>
void pgetf2_workspace_size(const DdlaHandle_t& handle, bool gather, int m, int n, int width, T* A, int ia, int ja,
                           const int* desc, int swap_ja, std::size_t* backend_bytes, std::size_t* host_bytes)
{
    *backend_bytes = *host_bytes = 0;
    if (width <= 0) return;
    const int nb = desc[DDLA_MB_];
    std::size_t method = 0;
    if (!gather) inplace_workspace_size<T>(handle, swap_columns(handle, desc, ja, n, swap_ja), &method);
    for (int k = 0; gather && k < width; ) {
        const int b = subpanel_width(nb, ia-1, width, k);
        std::size_t backend = 0, host = 0;
        gather_workspace_size<T>(handle, m-k, n-k, b, A, ia+k, ja+k, desc, swap_ja, &backend, &host);
        method = std::max(method, backend);
        *host_bytes = std::max(*host_bytes, host);
        k += b;
    }
    *backend_bytes = std::max(detail::padded_bytes<T>(std::size_t(width)*inner_width(nb)), method);
}

namespace {

struct SubpanelUpdate {
    int width;
    int diagonal_row, diagonal_col, row_root;
    int row_after, col_after, remaining_rows, remaining_cols;
};

template <DdlaBackend Backend, typename T>
class BlockedLuPanel {
    const DdlaHandle_t h_;
    const bool gather_;
    const int m_, n_, width_, ia_, ja_, nb_, ld_;
    T* const a_;
    const int* const desc_;
    int* const pivots_;
    const int swap_ja_, row_end_, local_panel_col_;
    T* const work_;
    const std::size_t backend_bytes_;
    void* const host_work_;
    const std::size_t host_bytes_;

    int row_count(int end) const
    {
        return num_loc(end, nb_, h_->myprow_, desc_[DDLA_RSRC_], h_->nprows_);
    }

public:
    BlockedLuPanel(const DdlaHandle_t& handle, bool gather, int m, int n, int width, T* a,
        int ia, int ja, const int* desc, int* pivots, int swap_ja,
        void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes)
        : h_(handle), gather_(gather), m_(m), n_(n), width_(width), ia_(ia), ja_(ja),
          nb_(desc[DDLA_MB_]), ld_(desc[DDLA_LLD_]), a_(a), desc_(desc), pivots_(pivots),
          swap_ja_(swap_ja), row_end_(row_count(ia_ - 1 + m_)),
          local_panel_col_(indx_g2l_c(desc_, h_, ja_ - 1)), work_(static_cast<T*>(backend_work)),
          backend_bytes_(backend_bytes), host_work_(host_work), host_bytes_(host_bytes)
    {
        assert(std::size_t(width_) * inner_width(nb_) * sizeof(T) <= backend_bytes_);
    }

    int width_at(int offset) const { return subpanel_width(nb_, ia_ - 1, width_, offset); }

    void factor_subpanel(int offset, int width, int& info)
    {
        // Swaps still apply from the first column of the enclosing factorization.
        if (gather_)
            factor_subpanel_via_gather<Backend, T>(h_, m_ - offset, n_ - offset, width, a_, ia_ + offset,
                ja_ + offset, desc_, pivots_, info, swap_ja_, work_, backend_bytes_, host_work_, host_bytes_);
        else
            factor_inplace<Backend, T>(h_, m_ - offset, n_ - offset, width, a_, ia_ + offset,
                ja_ + offset, desc_, pivots_, info, swap_ja_, work_, backend_bytes_);
    }

    bool has_remaining_columns(int next) const { return local_panel_col_ >= 0 && next < width_; }

    SubpanelUpdate update_geometry(int offset, int width) const
    {
        const int row = ia_ - 1 + offset;
        const int row_after = row_count(row + width);
        // The entire panel fits within one descriptor column block.
        const int local_col = local_panel_col_ + offset;
        return {width, indx_g2l_r(desc_, h_, row), local_col,
            indxg2p(row, nb_, desc_[DDLA_RSRC_], h_->nprows_),
            row_after, local_col + width, row_end_ - row_after, width_ - offset - width};
    }

    void solve_upper_rows(const SubpanelUpdate& step)
    {
        if (step.diagonal_row < 0) return;
        T* const upper = a_ + step.diagonal_row + std::size_t(step.col_after) * ld_;
        blas_impl::trsm_run<Backend, T>(h_, 'L', 'L', 'N', 'U', step.width, step.remaining_cols, T(1),
            a_ + step.diagonal_row + std::size_t(step.diagonal_col) * ld_, ld_, upper, ld_);
        // U reuses the factorization's scratch at the start of the same arena.
        DDLA_CHECK(ddlaMemcpy2D(h_, work_, std::size_t(step.width) * sizeof(T),
            upper, std::size_t(ld_) * sizeof(T), std::size_t(step.width) * sizeof(T), step.remaining_cols));
    }

    void broadcast_upper_rows(const SubpanelUpdate& step)
    {
        commBcast<Backend>(h_, CommScope::Col, work_,
            std::size_t(step.width) * step.remaining_cols, step.row_root);
    }

    void update_remaining_columns(const SubpanelUpdate& step)
    {
        if (step.remaining_rows <= 0) return;
        blas_impl::gemm_run<Backend, T>(h_, 'N', 'N', step.remaining_rows, step.remaining_cols, step.width,
            -1.0, a_ + step.row_after + std::size_t(step.diagonal_col) * ld_, ld_, work_, step.width,
            1.0, a_ + step.row_after + std::size_t(step.col_after) * ld_, ld_);
    }
};

} // namespace

// Component 3: factor each subpanel, then update the remaining panel columns with BLAS-3.
template <DdlaBackend Backend, typename T>
void pgetf2_run(const DdlaHandle_t& handle, bool gather, int m, int n, int width, T* A, int ia, int ja,
                const int* desc, int* ipiv, int& info, int swap_ja,
                void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes)
{
    try {
        info = 0;
        if (width == 0) return;
        BlockedLuPanel<Backend, T> panel(handle, gather, m, n, width, A, ia, ja, desc, ipiv, swap_ja,
            backend_work, backend_bytes, host_work, host_bytes);
        for (int k = 0; k < width; ) {
            const int b = panel.width_at(k);
            panel.factor_subpanel(k, b, info);
            if (info != 0) {
                if (info > 0) info += k;
                return;
            }
            if (panel.has_remaining_columns(k + b)) {
                const SubpanelUpdate step = panel.update_geometry(k, b);
                panel.solve_upper_rows(step);
                panel.broadcast_upper_rows(step);
                panel.update_remaining_columns(step);
            }
            k += b;
        }
    } catch (...) {
        // Retire queued host reads before the caller reuses or releases scratch.
        if (ddlaGetBackend(handle) == DdlaBackend::GPU)
            try { (void)ddlaSynchronize(handle); } catch (...) {}
        throw;
    }
}

} // namespace lu_impl

// The public (private-header) entry: check -> (empty return) -> workspace size -> allocate -> run.
template <DdlaBackend Backend, typename T>
void pgetf2(const DdlaHandle_t& handle, int m, int n, int width, T* A, int ia, int ja,
            const int* desc, int* ipiv, int& info)
{
    // 1. parameter check (collective; returns the agreed DDLA_LU_PANEL selector).
    const bool gather = lu_impl::pgetf2_check<Backend>(handle, m, n, width, A, ia, ja, desc, ipiv);
    // No-op: an empty panel accesses no data.
    info = 0;
    if (width == 0) return;
    // 2. the scratch of this panel call.
    std::size_t backend_bytes = 0, host_bytes = 0;
    vector<char> backend_work(handle);
    std::vector<char> host_work;
    auto prepare = [&] {
        lu_impl::pgetf2_workspace_size<T>(handle, gather, m, n, width, A, ia, ja, desc, ja, &backend_bytes, &host_bytes);
        backend_work.resize(backend_bytes);
        host_work.resize(host_bytes);
    };
    if (handle->nprocs > 1)
        detail::agree_local(handle, "pgetf2 workspace preparation", prepare);
    else
        prepare();
    // 3. the factorization.
    lu_impl::pgetf2_run<Backend,T>(handle, gather, m, n, width, A, ia, ja, desc, ipiv, info, ja,
                                   backend_work.data(), backend_bytes, host_work.data(), host_bytes);
}

#define INSTANTIATE_PGETF2(BACKEND, TYPE) \
    template void pgetf2<BACKEND,TYPE>(const DdlaHandle_t&, int, int, int, TYPE*, int, int, const int*, int*, int&); \
    template void lu_impl::pgetf2_run<BACKEND,TYPE>(const DdlaHandle_t&, bool, int, int, int, TYPE*, int, int, \
        const int*, int*, int&, int, void*, std::size_t, void*, std::size_t); \
    template void lu_impl::factor_inplace<BACKEND,TYPE>(const DdlaHandle_t&, int, int, int, TYPE*, int, int, \
        const int*, int*, int&, int, void*, std::size_t)

#define INSTANTIATE_PGETF2_SIZE(TYPE) \
    template void lu_impl::pgetf2_workspace_size<TYPE>(const DdlaHandle_t&, bool, int, int, int, TYPE*, int, int, \
        const int*, int, std::size_t*, std::size_t*); \
    template void lu_impl::inplace_workspace_size<TYPE>(const DdlaHandle_t&, int, std::size_t*)

#define INSTANTIATE_PGETF2_CHECK(BACKEND) \
    template bool lu_impl::pgetf2_check<BACKEND>(const DdlaHandle_t&, int, int, int, const void*, int, int, \
        const int*, const int*)

DDLA_FOR_EACH_BACKEND(INSTANTIATE_PGETF2_CHECK)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_PGETF2)
DDLA_FOR_EACH_TYPE(INSTANTIATE_PGETF2_SIZE)

#undef INSTANTIATE_PGETF2_SIZE
#undef INSTANTIATE_PGETF2_CHECK
#undef INSTANTIATE_PGETF2

} // namespace ddla
