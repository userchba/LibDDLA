#pragma once

#include "types.h"
#include "comm_traits.h"
#include "instantiate.h"

namespace ddla::pblas_level2 {

template <typename T>
void copy_vector(const DdlaHandle_t& h, int n, const T* src, int incs, T* dst, int incd)
{
    if (incs == 1 && incd == 1) DDLA_CHECK(ddlaMemcpy(h, dst, src, std::size_t(n) * sizeof(T)));
    else DDLA_CHECK(ddlaMemcpy2D(h, dst, std::size_t(incd) * sizeof(T), src,
                                 std::size_t(incs) * sizeof(T), sizeof(T), n));
}

template <typename T>
void pack(const DdlaHandle_t& h, View x, int n, const T* X, T* buf)
{
    DDLA_CHECK(ddlaMemset(h, buf, 0, std::size_t(n) * sizeof(T)));
    x.vector_segments(h, n, [&](int k, int w, std::size_t offset) {
        copy_vector(h, w, X + offset, x.stride(), buf + k, 1);
    });
}

template <typename T>
void unpack(const DdlaHandle_t& h, View x, int n, T* X, const T* buf)
{
    x.vector_segments(h, n, [&](int k, int w, std::size_t offset) {
        copy_vector(h, w, buf + k, 1, X + offset, x.stride());
    });
}

template <DdlaBackend B, typename T>
void sum_vector(const DdlaHandle_t& h, T* buf, int n)
{
    for (int k = 0; k < n; ) {
        const int w = std::min(n - k, INT_MAX / 2);
        commAllReduce<B>(h, CommScope::Grid, buf + k, buf + k, w, cclSum);
        k += w;
    }
}

template <typename F>
void tiles(const DdlaHandle_t& h, View a, int m, int n, char uplo, F visit)
{
    // Split diagonal tiles on both descriptor boundaries so that each diagonal
    // block is square and wholly owned even when IA, JA, MB and NB differ.
    for (int c = 0; c < n; ) {
        const int nc = std::min(n - c, uplo == 'G' ? a.col_width(c) : a.diag_width(c));
        const int end = uplo == 'U' ? c + nc : m;
        for (int r = uplo == 'L' ? c : 0; r < end; ) {
            const int mr = std::min(end - r, uplo == 'G' ? a.row_width(r) : a.diag_width(r));
            if (a.owner(h, r, c) == h->myid) visit(r, c, mr, nc, a.offset(h, r, c));
            r += mr;
        }
        c += nc;
    }
}

template <DdlaBackend B, typename T>
void scale_vector(const DdlaHandle_t& h, View y, int n, const T& beta, T* Y)
{
    if (beta == T(1)) return;
    y.vector_segments(h, n, [&](int, int count, std::size_t off) {
        // The matrix overload explicitly zeros active elements when beta is zero.
        const bool row = y.row_vector();
        scal<B,T>(h, row ? 1 : count, row ? count : 1, beta, Y + off, row ? y.stride() : count);
    });
}

} // namespace ddla::pblas_level2
