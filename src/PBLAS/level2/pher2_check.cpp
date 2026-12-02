#include "phases.h"
#include "checks.h"
#include "instantiate.h"

namespace ddla::pblas_level2 {

template <DdlaBackend B, typename T>
void pher2_check(const DdlaHandle_t& h, Update<T>& call)
{
    char trans = 'N', diag = 'N';
    check<B>(h, Op::Rank2, call.uplo, trans, diag, call.m, call.n,
             call.alpha, T(0), call.a, call.matrix, call.x, call.input_x, call.y, call.input_y);
}

#define INSTANTIATE(B, T) \
    template void pher2_check<B, T>(const DdlaHandle_t&, Update<T>&)
#define INSTANTIATE_BACKEND(B) INSTANTIATE(B, std::complex<float>); INSTANTIATE(B, std::complex<double>)
DDLA_FOR_EACH_BACKEND(INSTANTIATE_BACKEND)
#undef INSTANTIATE_BACKEND
#undef INSTANTIATE

} // namespace ddla::pblas_level2
