#pragma once

#include "matrix_vector.h"

namespace ddla::pblas_level2 {

struct UpdateTile {
    int row, col, rows, cols;
};

template <DdlaBackend B, typename T>
bool combine_update_vectors(const DdlaHandle_t& h, int m, int n)
{
    if (h->node_ranks != h->nprocs) return false;
    // On-node host MPI can switch protocols at 4 KiB. Preserve two short
    // messages when only their concatenation would cross that boundary.
    constexpr int small = 4096 / sizeof(T);
    if constexpr (B == DdlaBackend::CPU)
        return std::size_t(m) + n < small || std::max(m, n) >= small;
    // Small CCL messages benefit from a single launch. Keep the two existing
    // calls for larger payloads and the per-vector buffer bound for host staging.
    return h->communication() == DdlaCommunication::CCL && std::max(m, n) < small;
}

template <DdlaBackend B, bool SameInput = false, typename T, typename Tile>
void run_update(const DdlaHandle_t& h, const Update<T>& call, T* work, char triangle, Tile apply)
{
    const auto& [uplo, m, n, alpha, X, x, Y, y, A, a] = call;
    if (!m || !n || alpha == T(0)) return;
    const int lda = a.d[DDLA_LLD_];
    if (h->nprocs == 1) {
        apply(UpdateTile{0, 0, m, n}, X + x.offset(h), x.stride(),
              Y + y.offset(h), y.stride(), A + a.offset(h), lda);
        return;
    }
    T* xp = work;
    T* yp = SameInput ? xp : xp + m;
    pack(h, x, m, X, xp);
    if constexpr (SameInput) {
        sum_vector<B>(h, xp, m);
    } else {
        const bool combine = combine_update_vectors<B, T>(h, m, n);
        if (!combine) sum_vector<B>(h, xp, m);
        pack(h, y, n, Y, yp);
        if (combine) sum_vector<B>(h, xp, std::size_t(m) + n);
        else sum_vector<B>(h, yp, n);
    }
    tiles(h, a, m, n, triangle, [&](int r, int c, int mr, int nc, std::size_t offset) {
        apply(UpdateTile{r, c, mr, nc}, xp, 1, yp, 1, A + offset, lda);
    });
}

template <DdlaBackend B, bool Conjugate = false, typename T>
void outer_product(const DdlaHandle_t& h, UpdateTile tile, const T& alpha,
                   const T* x, int incx, const T* y, int incy, T* A, int lda)
{
    const T* left = x + std::size_t(tile.row) * incx;
    const T* right = y + std::size_t(tile.col) * incy;
    if constexpr (Conjugate)
        gerc<B, T>(h, tile.rows, tile.cols, alpha, left, incx, right, incy, A, lda);
    else
        geru<B, T>(h, tile.rows, tile.cols, alpha, left, incx, right, incy, A, lda);
}

} // namespace ddla::pblas_level2
