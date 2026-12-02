#include "phases.h"
#include "update.h"

namespace ddla::pblas_level2 {

template <DdlaBackend B, typename T>
void psyr_run(const DdlaHandle_t& h, const Update<T>& call, T* work)
{
    run_update<B, true>(h, call, work, call.uplo,
        [&](UpdateTile tile, const T* x, int incx, const T*, int, T* A, int lda) {
            if (tile.row == tile.col) {
                syr<B, T>(h, call.uplo, tile.rows, call.alpha,
                    x + std::size_t(tile.row) * incx, incx, A, lda);
                return;
            }
            outer_product<B>(h, tile, call.alpha, x, incx, x, incx, A, lda);
        });
}

#define INSTANTIATE(B, T) \
    template void psyr_run<B, T>(const DdlaHandle_t&, const Update<T>&, T*)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, float); INSTANTIATE(B, double)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla::pblas_level2
