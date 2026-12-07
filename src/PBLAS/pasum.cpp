#include "pblas_level1_impl.h"
#include "instantiate.h"
namespace ddla
{
template <DdlaBackend B, class T>
void pasum(const DdlaHandle_t& h, int n, const T* x, int ix, int jx, const int* dx, int incx,
           typename real_type<T>::type& result)
{
    const auto v = level1_impl::check<B, T>(h, level1_impl::Asum, n, x, ix, jx, dx, incx)[0];
    using R = typename real_type<T>::type;
    if (!n) {
        result = R(0);
        return;
    }
    const R local = level1_impl::scalar_reduction<B, T, R>(
        h, v, x, [&](int count, const T* input, int stride, R* out) {
            asum<B, T>(h, count, input, stride, out);
        });
    R total{};
    MPI_CHECK(MPI_Allreduce(&local, &total, 1, detail::mpi_datatype<R>(), MPI_SUM, h->comm));
    result = total;
}
#define INSTANTIATE(B, T)                                                                          \
    template void pasum<B, T>(const DdlaHandle_t&, int, const T*, int, int, const int*, int,       \
                              typename real_type<T>::type&)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE
} // namespace ddla
