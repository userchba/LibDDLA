#include "phases.h"
#include "product.h"

namespace ddla::pblas_level2 {

template <DdlaBackend B, typename T>
void phemv_run(const DdlaHandle_t& h, const Product<T>& call, T* work)
{
    run_self_adjoint<B>(h, call, work);
}

#define INSTANTIATE(B, T) \
    template void phemv_run<B, T>(const DdlaHandle_t&, const Product<T>&, T*)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, std::complex<float>); INSTANTIATE(B, std::complex<double>)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla::pblas_level2
