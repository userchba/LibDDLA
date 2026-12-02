#include "phases.h"
#include "workspace.h"
#include "instantiate.h"

namespace ddla {

template <DdlaBackend B, typename T>
void ptrsv(const DdlaHandle_t& handle, char uplo, char trans, char diag, int n,
    const T* A, int ia, int ja, const int* desca,
    T* x, int ix, int jx, const int* descx, int incx)
{
    using namespace pblas_level2;
    Product<T> call{uplo, trans, diag, n, n, T(1),
        A, {ia, ja, desca},
        x, {ix, jx, descx, incx},
        T(0), x, {ix, jx, descx, incx}};
    ptrsv_check<B>(handle, call);
    vector<T> work(handle);
    if (call.m && call.n && call.alpha != T(0) && handle->nprocs > 1) {
        const int nx = call.input_size(), ny = call.output_size();
        allocate_workspace(handle, work, std::size_t(nx) + ny, std::max(nx, ny));
    }
    ptrsv_run<B>(handle, call, work.data());
}

#define INSTANTIATE(B, T) \
    template void ptrsv<B, T>(const DdlaHandle_t&, char, char, char, int, const T*, int, int, const int*, T*, int, int, const int*, int)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
