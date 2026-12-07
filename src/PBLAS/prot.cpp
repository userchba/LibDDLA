#include "pblas_level1_impl.h"
#include "instantiate.h"
namespace ddla
{
template <DdlaBackend B, class T>
void prot(const DdlaHandle_t& h, int n, T* x, int ix, int jx, const int* dx, int incx, T* y, int iy,
          int jy, const int* dy, int incy, const typename real_type<T>::type& c, const T& s)
{
    const auto p = level1_impl::check<B, T>(h, level1_impl::Rot, n, x, ix, jx, dx, incx, y, iy, jy,
                                            dy, incy, true, true);
    if (!n)
        return;
    if (level1_impl::colocated(h, n, p[0], p[1])) {
        level1_impl::run<B>(h, "prot colocated rotation", [&] {
            if (p[1].count)
                level1_impl::local_blas<B>(h, [&] {
                    rot<B, T>(h, p[1].count, level1_impl::data(x, p[0]), p[0].stride,
                              level1_impl::data(y, p[1]), p[1].stride, c, s);
                });
        });
        return;
    }
    level1_impl::Exchange<B, T> forward(h, n, p[0], p[1]), backward(h, n, p[1], p[0]);
    forward.execute(h, x);
    level1_impl::run<B>(h, "prot local rotation", [&] {
        if (p[1].count)
            level1_impl::local_blas<B>(h, [&] {
                rot<B, T>(h, p[1].count, forward.aligned.data(), 1, level1_impl::data(y, p[1]),
                          p[1].stride, c, s);
            });
    });
    backward.execute(h, forward.aligned.data(), true);
    level1_impl::run<B>(h, "prot X update",
                        [&] { level1_impl::store<B>(h, backward.aligned.data(), x, p[0]); });
}
#define INSTANTIATE(B, T)                                                                          \
    template void prot<B, T>(const DdlaHandle_t&, int, T*, int, int, const int*, int, T*, int,     \
                             int, const int*, int, const typename real_type<T>::type&, const T&)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE
} // namespace ddla
