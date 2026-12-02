#include "pblas_level1_impl.h"
#include "instantiate.h"
namespace ddla
{
template <DdlaBackend B, class T>
void pcopy(const DdlaHandle_t& h, int n, const T* x, int ix, int jx, const int* dx, int incx, T* y,
           int iy, int jy, const int* dy, int incy)
{
    const auto p = level1_impl::check<B, T>(h, level1_impl::Copy, n, x, ix, jx, dx, incx, y, iy, jy,
                                            dy, incy, true);
    if (!n)
        return;
    if (level1_impl::colocated(h, n, p[0], p[1])) {
        level1_impl::local_update<B>(h, x, p[0], y, p[1],
                                     [&](const T* source, int sx, T* target, int sy, int count) {
                                         copy<B, T>(h, count, source, sx, target, sy);
                                     });
        return;
    }
    level1_impl::Exchange<B, T> aligned(h, n, p[0], p[1]);
    aligned.execute(h, x);
    level1_impl::run<B>(h, "pcopy local update", [&] {
        if (p[1].count)
            copy<B, T>(h, p[1].count, aligned.aligned.data(), 1, level1_impl::data(y, p[1]),
                       p[1].stride);
    });
}
#define INSTANTIATE(B, T)                                                                          \
    template void pcopy<B, T>(const DdlaHandle_t&, int, const T*, int, int, const int*, int, T*,   \
                              int, int, const int*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
INSTANTIATE(DdlaBackend::CPU, int);
#if DDLA_HAS_GPU
INSTANTIATE(DdlaBackend::GPU, int);
#endif
#undef INSTANTIATE
} // namespace ddla
