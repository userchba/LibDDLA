#include "phases.h"
#include "update.h"

namespace ddla::pblas_level2 {

template <DdlaBackend B, typename T>
void pher2_run(const DdlaHandle_t& h, const Update<T>& call, T* work)
{
    run_update<B>(h, call, work, call.uplo,
        [&](UpdateTile tile, const T* x, int incx, const T* y, int incy, T* A, int lda) {
            if (tile.row == tile.col) {
                her2<B, T>(h, call.uplo, tile.rows, call.alpha,
                    x + std::size_t(tile.row) * incx, incx, y + std::size_t(tile.row) * incy, incy, A, lda);
                return;
            }
            outer_product<B, true>(h, tile, call.alpha, x, incx, y, incy, A, lda);
            outer_product<B, true>(h, tile, detail::host_conj(call.alpha), y, incy, x, incx, A, lda);
        });
}

#define INSTANTIATE(B, T) \
    template void pher2_run<B, T>(const DdlaHandle_t&, const Update<T>&, T*)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, std::complex<float>); INSTANTIATE(B, std::complex<double>)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla::pblas_level2
