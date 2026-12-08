#include "lu_panel.h"
#include "ddla_connector.h"
#include "ddla_desc.h"
#include "ddla_stream.h"
#include "lapack_impl.h"
#include "row_swap.h"
#include "matrix_transfer.h"
#include "plan_util.h"
#include "instantiate.h"

#include <algorithm>
#include <cassert>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace ddla::lu_impl {

// ---------------------------------------------------------------------------
// Component 1 helpers: local argument checks.
// ---------------------------------------------------------------------------

bool gather_mode(const DdlaHandle_t& h)
{
    const char* value = std::getenv("DDLA_LU_PANEL");
    if (value && *value && std::strcmp(value, "gather") && std::strcmp(value, "inplace")) {
        if (h->myid == 0)
            std::fprintf(stderr, "LU: ignoring DDLA_LU_PANEL=%s (need 'gather' or 'inplace')\n", value);
    }
    return value && std::strcmp(value, "gather") == 0;
}

void check_region(const char* name, const DdlaHandle_t& h, int m, int n, const void* A, int ia, int ja,
                  const int* desc, const int* ipiv, int width, bool require_ipiv)
{
    int nprows,npcols,myprow,mypcol;
    ddlaGetGridDims(h,nprows,npcols);
    ddlaGetGridCoords(h,myprow,mypcol);
    int bad = m < 0 || n < 0 || ia < 1 || ja < 1;
    if (ia > 0 && ja > 0) {
        ia--;
        ja--;
        bad |= ia > desc[DDLA_M_] || ja > desc[DDLA_N_] ||
               static_cast<long long>(ia)+m > desc[DDLA_M_] ||
               static_cast<long long>(ja)+n > desc[DDLA_N_];
    }
    bad |= desc[DDLA_MB_] != desc[DDLA_NB_];
    const int steps = width < 0 ? std::min(m,n) : width;
    bad |= width < -1 || steps < 0 || steps > std::min(m,n);
    if (!bad && width >= 0)
        bad |= width > desc[DDLA_NB_]-ja%desc[DDLA_NB_];
    if (!bad && steps > 0) {
        const int nr = num_loc(ia+m,desc[DDLA_MB_],myprow,desc[DDLA_RSRC_],nprows)
                     -num_loc(ia,desc[DDLA_MB_],myprow,desc[DDLA_RSRC_],nprows);
        const int nc = num_loc(ja+n,desc[DDLA_NB_],mypcol,desc[DDLA_CSRC_],npcols)
                     -num_loc(ja,desc[DDLA_NB_],mypcol,desc[DDLA_CSRC_],npcols);
        const int npiv = num_loc(ia+steps,desc[DDLA_MB_],myprow,desc[DDLA_RSRC_],nprows)
                       -num_loc(ia,desc[DDLA_MB_],myprow,desc[DDLA_RSRC_],nprows);
        bad |= (nr > 0 && nc > 0 && A == nullptr) || (require_ipiv && npiv > 0 && ipiv == nullptr);
    }
    if (bad)
        throw std::invalid_argument(std::string(name) +
                                    ": invalid submatrix offsets, dimensions, panel width, or local storage");
}

void check_solve(const char* name, char side, char trans, int n, int nrhs, const int* descA, const int* descB)
{
    const std::string who(name);
    if (side != 'L' && side != 'R')
        throw std::invalid_argument(who + ": side must be 'L' or 'R'");
    if (trans != 'N' && trans != 'T' && trans != 'C')
        throw std::invalid_argument(who + ": trans must be 'N', 'T' or 'C'");
    if (n < 0 || nrhs < 0)
        throw std::invalid_argument(who + ": negative dimension");
    // side='L': B is n x nrhs, solves op(A)*X = B; side='R': B is nrhs x n, solves X*op(A) = B.  The descriptors
    // may describe matrices larger than the logical sub-matrix (leading block); only the leading n columns of A
    // and the corresponding leading block of B are referenced.
    const int b_rows = side == 'L' ? n : nrhs;
    const int b_cols = side == 'L' ? nrhs : n;
    if (n > descA[DDLA_M_] || n > descA[DDLA_N_] || b_rows > descB[DDLA_M_] || b_cols > descB[DDLA_N_])
        throw std::invalid_argument(who + ": n x nrhs exceeds the descriptors");
    if (descA[DDLA_MB_] != descA[DDLA_NB_])
        throw std::invalid_argument(who + ": A needs square blocks");
    if (descA[DDLA_MB_] != descB[DDLA_MB_])
        throw std::invalid_argument(who + ": A and B need the same row block size");
    // Pivots and triangular solves take the owner from A's descriptor and the
    // local index from B's, so the solved dimension of B must be distributed
    // exactly like A's (otherwise the owner computes a -1 local index).
    if (side == 'L' && descA[DDLA_RSRC_] != descB[DDLA_RSRC_])
        throw std::invalid_argument(who + ": side 'L' needs B's rows distributed like A's (RSRC)");
    if (side == 'R' && (descA[DDLA_NB_] != descB[DDLA_NB_] || descA[DDLA_CSRC_] != descB[DDLA_CSRC_]))
        throw std::invalid_argument(who + ": side 'R' needs B's columns distributed like A's (NB, CSRC)");
}

// ---------------------------------------------------------------------------
// Component 2: the gathered method's scratch for one subpanel.
// ---------------------------------------------------------------------------
namespace {

struct GatheredPanelGeometry {
    const int m, width, ia, ja;
    const int row_owner, col_owner, root_rank;
    const bool owns_panel, is_root;
    const int swap_begin, swap_end;

    GatheredPanelGeometry(const DdlaHandle_t& h, int rows, int cols, int panel_width,
        int first_row, int first_col, const int* desc, int swap_first_col)
        : m(rows), width(panel_width), ia(first_row), ja(first_col),
          row_owner(indxg2p(ia - 1, desc[DDLA_MB_], desc[DDLA_RSRC_], h->nprows_)),
          col_owner(indxg2p(ja - 1, desc[DDLA_MB_], desc[DDLA_CSRC_], h->npcols_)),
          root_rank(h->rc_to_rank(row_owner, col_owner)),
          owns_panel(h->mypcol_ == col_owner), is_root(owns_panel && h->myprow_ == row_owner),
          swap_begin(local_col_count(h, desc, swap_first_col - 1)),
          swap_end(local_col_count(h, desc, ja - 1 + cols))
    {}

    static int local_col_count(const DdlaHandle_t& h, const int* desc, int end)
    {
        return num_loc(end, desc[DDLA_MB_], h->mypcol_, desc[DDLA_CSRC_], h->npcols_);
    }

    int swap_count() const { return swap_end - swap_begin; }
    std::size_t swap_buffer_elements() const { return std::max(1, swap_count()); }
    std::size_t window_elements() const { return is_root ? std::size_t(m) * width : 0; }
    std::size_t metadata_elements() const { return std::size_t(width) + 1; }
    std::size_t backend_metadata_elements() const { return is_root ? metadata_elements() : 0; }
};

} // namespace

template <typename T>
void gather_workspace_size(const DdlaHandle_t& h, int m, int n, int width, T* A, int ia, int ja,
                           const int* desc, int swap_ja, std::size_t* backend_bytes, std::size_t* host_bytes)
{
    const GatheredPanelGeometry panel(h, m, n, width, ia, ja, desc, swap_ja);
    // The pool: the packing of the gather / scatter (and the root's peer list, host), the two swap row segments,
    // and the vendor workspace of the root's local getrf of the window (m x width, leading dimension m; a CPU
    // handle's LAPACK needs none).
    std::size_t packed = 0, peers = 0, solver = 0;
    matrix_impl::transfer_workspace_size<T>(h, m, width, ia, ja, desc, panel.root_rank, &packed, &peers);
    if (panel.is_root) lapack_impl::getrf_workspace_size<T>(h, m, width, A, m, &solver);
    const std::size_t rows = 2 * panel.swap_buffer_elements() * sizeof(T);
    *backend_bytes = detail::padded_bytes<T>(panel.window_elements())
        + detail::padded_bytes<int>(panel.backend_metadata_elements()) + std::max({packed, rows, solver});
    *host_bytes = detail::padded_bytes<int>(panel.metadata_elements()) + peers;
}

// ---------------------------------------------------------------------------
// Component 3: the gathered subpanel.
// ---------------------------------------------------------------------------
namespace {

template <DdlaBackend Backend, typename T>
class GatheredLuPanel {
    const DdlaHandle_t h_;
    const GatheredPanelGeometry& g_;
    T* const a_;
    const int* const desc_;
    T* window_;
    int* backend_meta_;
    int* host_meta_;
    char* pool_;
    char* peers_;
    std::size_t pool_bytes_, peer_bytes_;

public:
    GatheredLuPanel(const DdlaHandle_t& h, const GatheredPanelGeometry& geometry, T* a, const int* desc,
        void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes)
        : h_(h), g_(geometry), a_(a), desc_(desc), pool_(static_cast<char*>(backend_work)),
          peers_(static_cast<char*>(host_work))
    {
        window_ = detail::take<T>(pool_, g_.window_elements());
        backend_meta_ = detail::take<int>(pool_, g_.backend_metadata_elements());
        host_meta_ = detail::take<int>(peers_, g_.metadata_elements());
        const std::size_t backend_used = pool_ - static_cast<char*>(backend_work);
        const std::size_t host_used = peers_ - static_cast<char*>(host_work);
        assert(backend_used <= backend_bytes);
        assert(host_used <= host_bytes);
        pool_bytes_ = backend_bytes - backend_used;
        peer_bytes_ = host_bytes - host_used;
    }

    void gather_panel()
    {
        matrix_impl::gather_run<Backend, T>(h_, g_.m, g_.width, a_, g_.ia, g_.ja, desc_, g_.root_rank,
            window_, g_.m, pool_, pool_bytes_, peers_, peer_bytes_);
    }

    void factor_on_root()
    {
        if (!g_.is_root) return;
        lapack_impl::getrf_run<Backend, T>(h_, g_.m, g_.width, window_, g_.m,
            backend_meta_ + 1, backend_meta_, pool_, pool_bytes_);
        DDLA_CHECK(ddlaMemcpy(h_, host_meta_, backend_meta_, g_.metadata_elements() * sizeof(int)));
        DDLA_CHECK(ddlaSynchronize(h_));
        if (host_meta_[0] == 0)
            for (int k = 1; k <= g_.width; ++k) host_meta_[k] += g_.ia - 1;
    }

    int broadcast_info_and_pivot_indices()
    {
        MPI_CHECK(MPI_Bcast(host_meta_, g_.width + 1, MPI_INT, g_.root_rank, h_->comm));
        return host_meta_[0];
    }

    void apply_pivots(int* pivots)
    {
        const int panel_col = g_.owns_panel ? g_.local_col_count(h_, desc_, g_.ja - 1) : g_.swap_begin;
        const int left = g_.owns_panel ? panel_col - g_.swap_begin : g_.swap_count();
        const int right = g_.owns_panel ? panel_col + g_.width : g_.swap_end;
        const std::size_t row_elements = g_.swap_buffer_elements();
        assert(2 * row_elements * sizeof(T) <= pool_bytes_);
        T* const rows = reinterpret_cast<T*>(pool_);
        T* const recv = rows + row_elements;

        const int first = indx_g2l_r(desc_, h_, g_.ia - 1);
        if (first >= 0)
            store_pivots<Backend>(h_, g_.width, host_meta_ + 1, pivots + first);
        // The factored columns are written by scatter. Apply the swaps to the rest.
        for (int k = 0; k < g_.width; ++k) {
            const int row = g_.ia - 1 + k, pivot = host_meta_[k + 1] - 1;
            detail::swap_rows<Backend, T>(h_, a_, desc_, row, g_.swap_begin,
                a_, desc_, pivot, g_.swap_begin, left, rows, recv);
            detail::swap_rows<Backend, T>(h_, a_, desc_, row, right,
                a_, desc_, pivot, right, g_.swap_end - right, rows, recv);
        }
    }

    void scatter_panel()
    {
        matrix_impl::scatter_run<Backend, T>(h_, g_.m, g_.width, a_, g_.ia, g_.ja, desc_, g_.root_rank,
            window_, g_.m, true, pool_, pool_bytes_, peers_, peer_bytes_);
    }
};

} // namespace

template <DdlaBackend Backend, typename T>
void factor_subpanel_via_gather(const DdlaHandle_t& h, int m, int n, int width, T* A, int ia, int ja,
                                const int* desc, int* ipiv, int& info, int swap_ja,
                                void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes)
{
    info = 0;
    if (width == 0) return;
    assert(width <= std::min({m, n, desc[DDLA_MB_] - (ja - 1) % desc[DDLA_MB_]}));
    const GatheredPanelGeometry geometry(h, m, n, width, ia, ja, desc, swap_ja);
    GatheredLuPanel<Backend, T> panel(h, geometry, A, desc, backend_work, backend_bytes, host_work, host_bytes);
    panel.gather_panel();
    panel.factor_on_root();
    const int root_info = panel.broadcast_info_and_pivot_indices();
    if (root_info < 0) throw std::runtime_error("LU gathered panel: local getrf rejected its arguments");
    if (root_info > 0) {
        info = root_info;
        // Finish device transfers before the caller reuses the gather workspace.
        if constexpr (Backend == DdlaBackend::GPU)
            DDLA_CHECK(ddlaSynchronize(h));
        return;
    }
    panel.apply_pivots(ipiv);
    panel.scatter_panel();
}

#define INST(B,T) template void factor_subpanel_via_gather<B,T>(const DdlaHandle_t&, int, int, int, T*, int, int, const int*, \
    int*, int&, int, void*, std::size_t, void*, std::size_t)
DDLA_FOR_EACH_BACKEND_TYPE(INST)
#define INST_SIZE(T) template void gather_workspace_size<T>(const DdlaHandle_t&, int, int, int, T*, int, int, \
    const int*, int, std::size_t*, std::size_t*)
DDLA_FOR_EACH_TYPE(INST_SIZE)
#undef INST_SIZE
#undef INST
} // namespace ddla::lu_impl
