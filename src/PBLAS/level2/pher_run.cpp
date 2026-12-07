#include "phases.h"
#include "update.h"

namespace ddla::pblas_level2 {

template <DdlaBackend B, typename T>
void pher_run(const DdlaHandle_t& h, const Update<T>& call, T* work)
{
    run_update<B, true>(h, call, work, call.uplo,
        [&](UpdateTile tile, const T* x, int incx, const T*, int, T* A, int lda) {
            if (tile.row == tile.col) {
                her<B, T>(h, call.uplo, tile.rows, std::real(call.alpha),
                    x + std::size_t(tile.row) * incx, incx, A, lda);
                return;
            }
            outer_product<B, true>(h, tile, call.alpha, x, incx, x, incx, A, lda);
        });
}

#define INSTANTIATE(B, T) \
    template void pher_run<B, T>(const DdlaHandle_t&, const Update<T>&, T*)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, std::complex<float>); INSTANTIATE(B, std::complex<double>)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla::pblas_level2
