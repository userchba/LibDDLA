#ifndef DDLA_PGETRI_IMPL_H
#define DDLA_PGETRI_IMPL_H

#include <ddla/ddla.h>

namespace ddla::getri_impl
{

enum class Pivoting
{
    None,
    Partial,
    Block
};

// Shared checked, allocating driver. Each public variant supplies its factor's
// pivot convention; the inverse arithmetic and distributed storage are shared.
template <DdlaBackend Backend, class T>
void invert(const DdlaHandle_t &h, Pivoting pivoting, int n, T *a, const int *descriptor,
            const int *pivots, int &info);

} // namespace ddla::getri_impl
#endif
