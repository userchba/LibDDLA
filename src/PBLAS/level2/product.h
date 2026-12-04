#pragma once

#include "matrix_vector.h"
#include "BLAS/blas_impl.h"

namespace ddla::pblas_level2 {

template <DdlaBackend B, typename T, typename Local, typename Tile>
void run_product(const DdlaHandle_t& h, const Product<T>& call, T* work,
                 char triangle, Local local, Tile apply)
{
    const int m = call.m, n = call.n;
    const T& beta = call.beta;
    const View a = call.a, x = call.x, y = call.y;
    const T* A = call.matrix;
    const T* X = call.input;
    T* Y = call.output;
    if (!m || !n) return;
    const int nx = call.input_size(), ny = call.output_size();
    if (call.alpha == T(0)) {
        scale_vector<B>(h, y, ny, beta, Y);
        return;
    }
    const int lda = a.d[DDLA_LLD_];
    if (h->nprocs == 1) {
        local(A + a.offset(h), lda, X + x.offset(h), x.stride(), Y + y.offset(h), y.stride());
        return;
    }
    T* input = work;
    T* partial = input + nx;
    pack(h, x, nx, X, input);
    sum_vector<B>(h, input, nx);
    if (beta == T(0)) DDLA_CHECK(ddlaMemset(h, partial, 0, std::size_t(ny) * sizeof(T)));
    else {
        pack(h, y, ny, Y, partial);
        // Scale only owned data. Missing entries must remain exactly zero.
        if (beta != T(1))
            y.vector_segments(h, ny, [&](int k, int w, std::size_t) { scal<B,T>(h, w, beta, partial + k, 1); });
    }
    tiles(h, a, m, n, triangle, [&](int r, int c, int mr, int nc, std::size_t off) {
        apply(r, c, mr, nc, A + off, lda, input, partial, partial + ny);
    });
    sum_vector<B>(h, partial, ny);
    unpack(h, y, ny, Y, partial);
}

// For real scalars HEMV and SYMV have the same arithmetic.
template <DdlaBackend B, typename T>
void run_self_adjoint(const DdlaHandle_t& h, const Product<T>& call, T* work)
{
    const char uplo = call.uplo;
    const T& alpha = call.alpha;
    run_product<B>(h, call, work, uplo,
        [&](const T* A, int lda, const T* x, int incx, T* y, int incy) {
            blas_impl::hemv_run<B, T>(h, uplo, call.n, alpha, A, lda, x, incx, call.beta, y, incy);
        },
        [&](int r, int c, int mr, int nc, const T* A, int lda,
            const T* input, T* partial, T*) {
            if (r == c) {
                blas_impl::hemv_run<B, T>(h, uplo, mr, alpha, A, lda, input + r, 1, T(1), partial + r, 1);
            } else {
                blas_impl::gemv_run<B, T>(h, 'C', mr, nc, alpha, A, lda, input + r, 1, T(1), partial + c, 1);
                blas_impl::gemv_run<B, T>(h, 'N', mr, nc, alpha, A, lda, input + c, 1, T(1), partial + r, 1);
            }
        });
}

} // namespace ddla::pblas_level2
