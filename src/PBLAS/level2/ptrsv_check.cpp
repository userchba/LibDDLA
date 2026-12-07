#include "phases.h"
#include "checks.h"
#include "instantiate.h"

namespace ddla::pblas_level2 {

template <DdlaBackend B, typename T>
void ptrsv_check(const DdlaHandle_t& h, Product<T>& call)
{
    check<B>(h, Op::Trsv, call.uplo, call.trans, call.diag, call.m, call.n,
             call.alpha, call.beta, call.a, call.matrix, call.x, call.input, call.y, call.output);
}

#define INSTANTIATE(B, T) \
    template void ptrsv_check<B, T>(const DdlaHandle_t&, Product<T>&)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla::pblas_level2
