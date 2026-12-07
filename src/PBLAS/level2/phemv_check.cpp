#include "phases.h"
#include "checks.h"
#include "instantiate.h"

namespace ddla::pblas_level2 {

template <DdlaBackend B, typename T>
void phemv_check(const DdlaHandle_t& h, Product<T>& call)
{
    check<B>(h, Op::SelfAdjoint, call.uplo, call.trans, call.diag, call.m, call.n,
             call.alpha, call.beta, call.a, call.matrix, call.x, call.input, call.y, call.output);
}

#define INSTANTIATE(B, T) \
    template void phemv_check<B, T>(const DdlaHandle_t&, Product<T>&)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, std::complex<float>); INSTANTIATE(B, std::complex<double>)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla::pblas_level2
