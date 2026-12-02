#include "phases.h"
#include "workspace.h"
#include "instantiate.h"

namespace ddla {

template <DdlaBackend B, typename T>
void psyr(const DdlaHandle_t& handle, char uplo, int n, const T& alpha,
    const T* x, int ix, int jx, const int* descx, int incx,
    T* A, int ia, int ja, const int* desca)
{
    using namespace pblas_level2;
    Update<T> call{uplo, n, n, T(alpha),
        x, {ix, jx, descx, incx},
        x, {ix, jx, descx, incx},
        A, {ia, ja, desca}};
    psyr_check<B>(handle, call);
    vector<T> work(handle);
    if (call.m && call.n && call.alpha != T(0) && handle->nprocs > 1) {
        allocate_workspace(handle, work, std::size_t(call.m), std::max(call.m, call.n));
    }
    psyr_run<B>(handle, call, work.data());
}

#define INSTANTIATE(B, T) \
    template void psyr<B, T>(const DdlaHandle_t&, char, int, const T&, const T*, int, int, const int*, int, T*, int, int, const int*)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, float); INSTANTIATE(B, double)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla
