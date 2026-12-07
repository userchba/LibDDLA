#include "phases.h"
#include "product.h"

namespace ddla::pblas_level2 {

template <DdlaBackend B, typename T>
void pgemv_run(const DdlaHandle_t& h, const Product<T>& call, T* work)
{
    const char trans = call.trans;
    const T& alpha = call.alpha;
    run_product<B>(h, call, work, 'G',
        [&](const T* A, int lda, const T* x, int incx, T* y, int incy) {
            blas_impl::gemv_run<B, T>(h, trans, call.m, call.n, alpha, A, lda, x, incx, call.beta, y, incy);
        },
        [&](int r, int c, int mr, int nc, const T* A, int lda,
            const T* input, T* partial, T*) {
            blas_impl::gemv_run<B, T>(h, trans, mr, nc, alpha, A, lda, input + (trans == 'N' ? c : r), 1,
                       T(1), partial + (trans == 'N' ? r : c), 1);
        });
}

#define INSTANTIATE(B, T) \
    template void pgemv_run<B, T>(const DdlaHandle_t&, const Product<T>&, T*)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla::pblas_level2
