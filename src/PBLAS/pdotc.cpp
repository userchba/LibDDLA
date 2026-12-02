#include "pblas_level1_impl.h"
#include "instantiate.h"
namespace ddla
{
template <DdlaBackend B, class T>
void pdotc(const DdlaHandle_t& h, int n, const T* x, int ix, int jx, const int* dx, int incx,
           const T* y, int iy, int jy, const int* dy, int incy, T& result)
{
    const auto p = level1_impl::check<B, T>(h, level1_impl::Dotc, n, x, ix, jx, dx, incx, y, iy, jy,
                                            dy, incy, true);
    if (!n) {
        result = T(0);
        return;
    }
    if (level1_impl::colocated(h, n, p[0], p[1])) {
        const T local = level1_impl::scalar_reduction<B, T, T>(
            h, p[1], y, [&](int count, const T* input, int stride, T* out) {
                dotc<B, T>(h, count, level1_impl::data(x, p[0]), p[0].stride, input, stride, out);
            });
        T total{};
        MPI_CHECK(MPI_Allreduce(&local, &total, 1, detail::mpi_datatype<T>(), MPI_SUM, h->comm));
        result = total;
        return;
    }
    level1_impl::Exchange<B, T> aligned(h, n, p[0], p[1]);
    aligned.execute(h, x);
    const T local = level1_impl::scalar_reduction<B, T, T>(
        h, p[1], y, [&](int count, const T* input, int stride, T* out) {
            dotc<B, T>(h, count, aligned.aligned.data(), 1, input, stride, out);
        });
    T total{};
    MPI_CHECK(MPI_Allreduce(&local, &total, 1, detail::mpi_datatype<T>(), MPI_SUM, h->comm));
    result = total;
}
#define INSTANTIATE(B, T)                                                                          \
    template void pdotc<B, T>(const DdlaHandle_t&, int, const T*, int, int, const int*, int,       \
                              const T*, int, int, const int*, int, T&)
INSTANTIATE(DdlaBackend::CPU, std::complex<float>);
INSTANTIATE(DdlaBackend::CPU, std::complex<double>);
#if DDLA_HAS_GPU
INSTANTIATE(DdlaBackend::GPU, std::complex<float>);
INSTANTIATE(DdlaBackend::GPU, std::complex<double>);
#endif
#undef INSTANTIATE
} // namespace ddla
