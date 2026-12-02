#include "instantiate.h"
#include "pgetri_impl.h"

namespace ddla
{

template <DdlaBackend Backend, class T>
void pgetri_bpiv(const DdlaHandle_t &h, int n, T *a, const int *descriptor, const int *pivots,
                 int &info)
{
    getri_impl::invert<Backend, T>(h, getri_impl::Pivoting::Block, n, a, descriptor, pivots, info);
}

#define INSTANTIATE(B, T)                                                                          \
    template void pgetri_bpiv<B, T>(const DdlaHandle_t &, int, T *, const int *, const int *, int &)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
