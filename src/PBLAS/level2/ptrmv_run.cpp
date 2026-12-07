#include "phases.h"
#include "product.h"

namespace ddla::pblas_level2 {

template <DdlaBackend B, typename T>
void ptrmv_run(const DdlaHandle_t& h, const Product<T>& call, T* work)
{
    const char uplo = call.uplo, trans = call.trans, diag = call.diag;
    run_product<B>(h, call, work, uplo,
        [&](const T* A, int lda, const T*, int, T* x, int incx) {
            trmv<B, T>(h, uplo, trans, diag, call.n, A, lda, x, incx);
        },
        [&](int r, int c, int mr, int nc, const T* A, int lda,
            const T* input, T* partial, T* diagonal) {
            if (r == c) {
                copy_vector(h, mr, input + r, 1, diagonal, 1);
                trmv<B, T>(h, uplo, trans, diag, mr, A, lda, diagonal, 1);
                axpy<B, T>(h, mr, T(1), diagonal, 1, partial + r, 1);
            } else {
                gemv<B, T>(h, trans, mr, nc, T(1), A, lda, input + (trans == 'N' ? c : r), 1,
                           T(1), partial + (trans == 'N' ? r : c), 1);
            }
        });
}

#define INSTANTIATE(B, T) \
    template void ptrmv_run<B, T>(const DdlaHandle_t&, const Product<T>&, T*)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla::pblas_level2
