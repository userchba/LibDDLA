#include "pblas_level1_impl.h"
#include "instantiate.h"
namespace ddla
{
template <DdlaBackend B, class T>
void protm(const DdlaHandle_t& h, int n, T* x, int ix, int jx, const int* dx, int incx, T* y,
           int iy, int jy, const int* dy, int incy, const T* param)
{
    const auto p = level1_impl::check<B, T>(h, level1_impl::Rotm, n, x, ix, jx, dx, incx, y, iy, jy,
                                            dy, incy, true, true);
    detail::agree_check(h, "protm parameters", [&](detail::Agree&) {
        if (n && !param)
            throw std::invalid_argument("protm: null HOST parameters");
    });
    if (!n)
        return;
    if (level1_impl::colocated(h, n, p[0], p[1])) {
        level1_impl::run<B>(h, "protm colocated rotation", [&] {
            if (p[1].count)
                level1_impl::local_blas<B>(h, [&] {
                    rotm<B, T>(h, p[1].count, level1_impl::data(x, p[0]), p[0].stride,
                               level1_impl::data(y, p[1]), p[1].stride, param);
                });
        });
        return;
    }
    level1_impl::Exchange<B, T> forward(h, n, p[0], p[1]), backward(h, n, p[1], p[0]);
    forward.execute(h, x);
    level1_impl::run<B>(h, "protm local rotation", [&] {
        if (p[1].count)
            level1_impl::local_blas<B>(h, [&] {
                rotm<B, T>(h, p[1].count, forward.aligned.data(), 1, level1_impl::data(y, p[1]),
                           p[1].stride, param);
            });
    });
    backward.execute(h, forward.aligned.data(), true);
    level1_impl::run<B>(h, "protm X update",
                        [&] { level1_impl::store<B>(h, backward.aligned.data(), x, p[0]); });
}
#define INSTANTIATE(B, T)                                                                          \
    template void protm<B, T>(const DdlaHandle_t&, int, T*, int, int, const int*, int, T*, int,    \
                              int, const int*, int, const T*)
INSTANTIATE(DdlaBackend::CPU, float);
INSTANTIATE(DdlaBackend::CPU, double);
#if DDLA_HAS_GPU
INSTANTIATE(DdlaBackend::GPU, float);
INSTANTIATE(DdlaBackend::GPU, double);
#endif
#undef INSTANTIATE
} // namespace ddla
