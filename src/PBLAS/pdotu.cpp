#include "pblas_level1_impl.h"
#include "instantiate.h"
namespace ddla
{
template <DdlaBackend B, class T>
void pdotu(const DdlaHandle_t& h, int n, const T* x, int ix, int jx, const int* dx, int incx,
           const T* y, int iy, int jy, const int* dy, int incy, T& result)
{
    level1_impl::distributed_dot<level1_impl::Dotu, B>(h, n, x, ix, jx, dx, incx,
                                                       y, iy, jy, dy, incy, result);
}
#define INSTANTIATE(B, T)                                                                          \
    template void pdotu<B, T>(const DdlaHandle_t&, int, const T*, int, int, const int*, int,       \
                              const T*, int, int, const int*, int, T&)
INSTANTIATE(DdlaBackend::CPU, std::complex<float>);
INSTANTIATE(DdlaBackend::CPU, std::complex<double>);
#if DDLA_HAS_GPU
INSTANTIATE(DdlaBackend::GPU, std::complex<float>);
INSTANTIATE(DdlaBackend::GPU, std::complex<double>);
#endif
#undef INSTANTIATE
} // namespace ddla
