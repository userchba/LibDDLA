#include "phases.h"
#include "update.h"

namespace ddla::pblas_level2 {

template <DdlaBackend B, typename T>
void pgerc_run(const DdlaHandle_t& h, const Update<T>& call, T* work)
{
    run_update<B>(h, call, work, 'G',
        [&](UpdateTile tile, const T* x, int incx, const T* y, int incy, T* A, int lda) {
            outer_product<B, true>(h, tile, call.alpha, x, incx, y, incy, A, lda);
        });
}

#define INSTANTIATE(B, T) \
    template void pgerc_run<B, T>(const DdlaHandle_t&, const Update<T>&, T*)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, std::complex<float>); INSTANTIATE(B, std::complex<double>)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla::pblas_level2
