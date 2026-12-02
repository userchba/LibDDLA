#include "phases.h"
#include "matrix_vector.h"

namespace ddla::pblas_level2 {

template <DdlaBackend B, typename T>
void ptrsv_run(const DdlaHandle_t& h, const Product<T>& call, T* work)
{
    const char uplo = call.uplo, trans = call.trans, diag = call.diag;
    const int n = call.n;
    const T* A = call.matrix;
    const T* X = call.input;
    T* Y = call.output;
    const View a = call.a, x = call.x, y = call.y;
    if (n == 0) return;
    const int lda = a.d[DDLA_LLD_];
    if (h->nprocs == 1) {
        trsv<B,T>(h, uplo, trans, diag, n, A + a.offset(h), lda, Y + y.offset(h), y.stride());
        return;
    }
    T* input = work;
    T* partial = input + n;
    // Keep each rank's local contributions to the residual. Reduce only
    // the next diagonal panel, apply its solve on the owner, then broadcast
    // the solution. The total reduced and broadcast length is O(n).
    pack(h, x, n, X, partial);
    const bool forward = (uplo == 'L') == (trans == 'N');
    int edge = forward ? 0 : n;
    while (forward ? edge < n : edge > 0) {
        const int w = forward ? std::min(n - edge, a.diag_width(edge)) :
            std::min({edge, 1 + (a.i - 1 + edge - 1) % a.d[DDLA_MB_],
                            1 + (a.j - 1 + edge - 1) % a.d[DDLA_NB_]});
        const int k = forward ? edge : edge - w;
        const int owner = a.owner(h, k, k);
        commReduceSum<B>(h, CommScope::Grid, partial + k, input + k, w, owner);
        if (h->myid == owner)
            trsv<B,T>(h, uplo, trans, diag, w, A + a.offset(h, k, k), lda, input + k, 1);
        commBcast<B>(h, CommScope::Grid, input + k, std::size_t(w), owner);
        const int end = forward ? n : k;
        for (int p = forward ? k + w : 0; p < end; ) {
            const bool normal = trans == 'N';
            const int span = std::min(end - p, normal ? a.row_width(p) : a.col_width(p));
            const int r = normal ? p : k, c = normal ? k : p;
            if (a.owner(h, r, c) == h->myid)
                gemv<B,T>(h, trans, normal ? span : w, normal ? w : span, T(-1),
                          A + a.offset(h, r, c), lda, input + k, 1, T(1), partial + p, 1);
            p += span;
        }
        edge = forward ? k + w : k;
    }
    unpack(h, y, n, Y, input);
}

#define INSTANTIATE(B, T) \
    template void ptrsv_run<B, T>(const DdlaHandle_t&, const Product<T>&, T*)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla::pblas_level2
