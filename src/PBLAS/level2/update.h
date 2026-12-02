#pragma once

#include "matrix_vector.h"

namespace ddla::pblas_level2 {

struct UpdateTile {
    int row, col, rows, cols;
};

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
    sum_vector<B>(h, xp, m);
    if constexpr (!SameInput) {
        pack(h, y, n, Y, yp);
        sum_vector<B>(h, yp, n);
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
