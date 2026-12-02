#include "pblas_level1_impl.h"
#include "instantiate.h"
namespace ddla
{
template <DdlaBackend B, class T>
void pamin(const DdlaHandle_t& h, int n, const T* x, int ix, int jx, const int* dx, int incx,
           T& value, int& index)
{
    level1_impl::extreme<B, T>(h, false, n, x, ix, jx, dx, incx, value, index);
}
#define INSTANTIATE(B, T)                                                                          \
    template void pamin<B, T>(const DdlaHandle_t&, int, const T*, int, int, const int*, int, T&,   \
                              int&)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE
} // namespace ddla
