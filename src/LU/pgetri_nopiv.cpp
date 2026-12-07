#include "instantiate.h"
#include "pgetri_impl.h"

namespace ddla
{

template <DdlaBackend Backend, class T>
void pgetri_nopiv(const DdlaHandle_t &h, int n, T *a, const int *descriptor, int &info)
{
    getri_impl::invert<Backend, T>(h, getri_impl::Pivoting::None, n, a, descriptor, nullptr, info);
}

#define INSTANTIATE(B, T)                                                                          \
    template void pgetri_nopiv<B, T>(const DdlaHandle_t &, int, T *, const int *, int &)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
