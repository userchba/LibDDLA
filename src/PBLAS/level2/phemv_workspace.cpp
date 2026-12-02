#include "phases.h"
#include "workspace.h"
#include "instantiate.h"

namespace ddla {

template <DdlaBackend B, typename T>
void phemv(const DdlaHandle_t& handle, char uplo, int n, const T& alpha,
    const T* A, int ia, int ja, const int* desca,
    const T* x, int ix, int jx, const int* descx, int incx,
    const T& beta,
    T* y, int iy, int jy, const int* descy, int incy)
{
    using namespace pblas_level2;
    Product<T> call{uplo, 'N', 'N', n, n, alpha,
        A, {ia, ja, desca},
        x, {ix, jx, descx, incx},
        beta, y, {iy, jy, descy, incy}};
    phemv_check<B>(handle, call);
    vector<T> work(handle);
    if (call.m && call.n && call.alpha != T(0) && handle->nprocs > 1) {
        const int nx = call.input_size(), ny = call.output_size();
        allocate_workspace(handle, work, std::size_t(nx) + ny, std::max(nx, ny));
    }
    phemv_run<B>(handle, call, work.data());
}

#define INSTANTIATE(B, T) \
    template void phemv<B, T>(const DdlaHandle_t&, char, int, const T&, const T*, int, int, const int*, const T*, int, int, const int*, int, const T&, T*, int, int, const int*, int)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, std::complex<float>); INSTANTIATE(B, std::complex<double>)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla
