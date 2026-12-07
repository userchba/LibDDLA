#ifndef DDLA_INVERSION_HELPERS_H
#define DDLA_INVERSION_HELPERS_H

#include "PBLAS/pblas_workspace.h"
#include "check_agree.h"
#include "ddla_desc.h"
#include "ddla_stream.h"
#include <algorithm>
#include <climits>
#include <cstddef>
#include <ddla/ddla.h>
#include <limits>
#include <stdexcept>

namespace ddla::inverse_impl
{
constexpr int block_width = 128;
constexpr int cpu_short_tile_limit = 8;

inline void check_descriptor(const DdlaHandle_t &h, const int *d)
{
    if (d && d[DDLA_MB_] > 0 && d[DDLA_NB_] > 0 && h->nprows_ > 0 && h->npcols_ > 0) {
        if (1LL * d[DDLA_MB_] * h->nprows_ > INT_MAX || 1LL * d[DDLA_NB_] * h->npcols_ > INT_MAX)
            throw std::overflow_error("inverse: descriptor block cycle exceeds int capacity");
    }
    check_desc(d, h);
    if (d[DDLA_MB_] != d[DDLA_NB_])
        throw std::invalid_argument("inverse: square descriptor blocks are required");
}

// A compact view is exact when its shifted axes start on descriptor blocks.
inline void aligned_view(const DdlaHandle_t &h, const int *d, int row, int col, int m, int n,
                         int *out)
{
    const int nb = d[DDLA_MB_];
    if (row % nb || col % nb)
        throw std::invalid_argument("inverse: compact view origin is not block aligned");
    pblas::describe(out, h, m, n, nb, nb, indxg2p(row, nb, d[DDLA_RSRC_], h->nprows_),
                    indxg2p(col, nb, d[DDLA_CSRC_], h->npcols_), d[DDLA_LLD_]);
}

template <class T> T *pointer(const DdlaHandle_t &h, T *a, const int *d, int row, int col)
{
    if (!a)
        return nullptr;
    return a + num_loc(row, d[DDLA_MB_], h->myprow_, d[DDLA_RSRC_], h->nprows_) +
           std::size_t(num_loc(col, d[DDLA_NB_], h->mypcol_, d[DDLA_CSRC_], h->npcols_)) *
               d[DDLA_LLD_];
}

inline int width(int start, int n, int nb)
{
    return std::min({block_width, n - start, nb - start % nb});
}

inline bool within_tile_limit(int begin, int end, int nb, int max_tiles = 3)
{
    int tiles = 0;
    for (int q = begin; q < end; q += width(q, end, nb))
        if (++tiles > max_tiles)
            return false;
    return true;
}

// All inverse families use the same whole-matrix CPU policy. Count actual
// bounded tiles, including partial descriptor blocks, independently of rank.
inline bool short_cpu_matrix(const DdlaHandle_t &h, int n, int nb)
{
    return h->backend == DdlaBackend::CPU && h->nprocs > 1 &&
           within_tile_limit(0, n, nb, cpu_short_tile_limit);
}

inline int backward_start(int end, int nb)
{
    const int block_start = ((end - 1) / nb) * nb;
    return end - std::min(block_width, end - block_start);
}

inline bool owns_diagonal(const DdlaHandle_t &h, const int *d, int k)
{
    return h->myprow_ == indxg2p(k, d[DDLA_MB_], d[DDLA_RSRC_], h->nprows_) &&
           h->mypcol_ == indxg2p(k, d[DDLA_NB_], d[DDLA_CSRC_], h->npcols_);
}

inline int diagonal_root(const DdlaHandle_t &h, const int *d, int row, int col)
{
    return h->rc_to_rank(indxg2p(row, d[DDLA_MB_], d[DDLA_RSRC_], h->nprows_),
                         indxg2p(col, d[DDLA_NB_], d[DDLA_CSRC_], h->npcols_));
}

template <DdlaBackend B, class F> void local(const DdlaHandle_t &h, const char *name, F &&f)
{
    try {
        detail::agree_local(h, name, [&] {
            f();
            DDLA_CHECK(ddlaSynchronize(h));
        });
    } catch (...) {
        if constexpr (B == DdlaBackend::GPU)
            (void)ddlaSynchronize(h);
        throw;
    }
}

// Only diagonal entries reach HOST. All ranks return the same first exact
// zero, with no factor or pivot access after a singular prefix is detected.
template <DdlaBackend B, class T>
int first_zero_diagonal(const DdlaHandle_t &h, int n, const T *a, const int *d, T *saved)
{
    int first = std::numeric_limits<int>::max(), found = 0;
    local<B>(h, "inverse singularity scan", [&] {
        for (int k = 0; k < n;) {
            const int w = width(k, n, d[DDLA_MB_]);
            if (owns_diagonal(h, d, k))
                DDLA_CHECK(ddlaMemcpy2D(h, saved + k, sizeof(T), pointer(h, a, d, k, k),
                                        (std::size_t(d[DDLA_LLD_]) + 1) * sizeof(T), sizeof(T), w));
            k += w;
        }
        DDLA_CHECK(ddlaSynchronize(h));
        for (int k = 0; k < n;) {
            const int w = width(k, n, d[DDLA_MB_]);
            if (owns_diagonal(h, d, k))
                for (int j = 0; j < w; ++j)
                    if (saved[k + j] == T(0)) {
                        first = std::min(first, k + j + 1);
                        found = 1;
                        break;
                    }
            k += w;
        }
    });
    MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &first, 1, MPI_INT, MPI_MIN, h->comm));
    MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &found, 1, MPI_INT, MPI_MAX, h->comm));
    return found ? first : 0;
}

template <class T>
void pack_tile(const DdlaHandle_t &h, const T *a, const int *d, int row, int col, int m, int n,
               T *out)
{
    if (h->myid == diagonal_root(h, d, row, col))
        DDLA_CHECK(ddlaMemcpy2D(h, out, std::size_t(m) * sizeof(T), pointer(h, a, d, row, col),
                                std::size_t(d[DDLA_LLD_]) * sizeof(T), std::size_t(m) * sizeof(T),
                                n));
}

template <DdlaBackend B, class T>
void broadcast_tile(const DdlaHandle_t &h, const T *a, const int *d, int row, int col, int m, int n,
                    T *out)
{
    local<B>(h, "inverse tile packing", [&] { pack_tile(h, a, d, row, col, m, n, out); });
    commBcast<B>(h, CommScope::Grid, out, std::size_t(m) * n, diagonal_root(h, d, row, col));
}

// Both operands are packed before any communication, so a rank-local copy
// failure is agreed without stranding peers in the panel broadcast. The
// existing tile-packing agreement also covers the long row/column panel.
template <DdlaBackend B, class T>
void broadcast_operands(const DdlaHandle_t &h, const T *a, const int *d, bool column_panel, int m,
                        int n, int row, int col, T *panel, int tile_row, int tile_col, int tile_m,
                        int tile_n, T *tile)
{
    const auto region = pblas::panel_region(h, m, n, row, col, d);
    const int packed_rows = column_panel ? region.rows : m;
    const int packed_cols = column_panel ? n : region.cols;
    const int root = column_panel ? indxg2p(col, d[DDLA_NB_], d[DDLA_CSRC_], h->npcols_)
                                  : indxg2p(row, d[DDLA_MB_], d[DDLA_RSRC_], h->nprows_);
    const int coordinate = column_panel ? h->mypcol_ : h->myprow_;
    local<B>(h, "inverse operand packing", [&] {
        if (packed_rows && packed_cols && coordinate == root)
            DDLA_CHECK(ddlaMemcpy2D(h, panel, std::size_t(packed_rows) * sizeof(T),
                                    pointer(h, a, d, row, col),
                                    std::size_t(d[DDLA_LLD_]) * sizeof(T),
                                    std::size_t(packed_rows) * sizeof(T), packed_cols));
        pack_tile(h, a, d, tile_row, tile_col, tile_m, tile_n, tile);
    });
    if (packed_rows && packed_cols)
        commBcast<B>(h, column_panel ? CommScope::Row : CommScope::Col, panel,
                     std::size_t(packed_rows) * packed_cols, root);
    commBcast<B>(h, CommScope::Grid, tile, std::size_t(tile_m) * tile_n,
                 diagonal_root(h, d, tile_row, tile_col));
}

} // namespace ddla::inverse_impl
#endif
