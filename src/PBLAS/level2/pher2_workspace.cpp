#include "phases.h"
#include "workspace.h"
#include "instantiate.h"

namespace ddla {

template <DdlaBackend B, typename T>
void pher2(const DdlaHandle_t& handle, char uplo, int n, const T& alpha,
    const T* x, int ix, int jx, const int* descx, int incx,
    const T* y, int iy, int jy, const int* descy, int incy,
    T* A, int ia, int ja, const int* desca)
{
    using namespace pblas_level2;
    Update<T> call{uplo, n, n, alpha,
        x, {ix, jx, descx, incx},
        y, {iy, jy, descy, incy},
        A, {ia, ja, desca}};
    pher2_check<B>(handle, call);
    vector<T> work(handle);
    if (call.m && call.n && call.alpha != T(0) && handle->nprocs > 1) {
        allocate_workspace(handle, work, std::size_t(call.m) + call.n, std::max(call.m, call.n));
    }
    pher2_run<B>(handle, call, work.data());
}

#define INSTANTIATE(B, T) \
    template void pher2<B, T>(const DdlaHandle_t&, char, int, const T&, const T*, int, int, const int*, int, const T*, int, int, const int*, int, T*, int, int, const int*)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, std::complex<float>); INSTANTIATE(B, std::complex<double>)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla
