#include "BLAS/blas_impl.h"
#include "check_agree.h"
#include "comm_traits.h"
#include "ddla_stream.h"
#include "instantiate.h"
#include "pblas_level1_impl.h"
#include "require_backend.h"
#include <ddla/ddla_vector.h>

namespace ddla
{

template <DdlaBackend Backend, typename T>
void protmg(const DdlaHandle_t &h, T &d1, T &d2, T &x1, const T &y1, T *param)
{
    detail::agree_check(h, "protmg",
                        [&](detail::Agree &agreement)
                        {
                            agreement.mode("Level1 operation", int(level1_impl::Rotmg));
                            agreement.mode("Level1 scalar", level1_impl::scalar_id<T>());
                            agreement.mode("Level1 branch", 0);
                            detail::require_backend<Backend>(h, "protmg");
                            if (!h->initialized || h->nprocs <= 0 || h->comm == MPI_COMM_NULL ||
                                h->communication_group_depth)
                                throw std::invalid_argument(
                                    "protmg: unconfigured handle or active communication group");
                            if (!param)
                                throw std::invalid_argument("protmg: null host parameter array");
                        });
    const int signature[] = {int(sizeof(T)), int(Backend)};
    detail::agree_signature(h, "protmg", signature);

    vector<T> scalars(h);
    T outputs[8] = {};
    try
    {
        detail::agree_local(
            h, "protmg scalar generation",
            [&]
            {
                if (h->myid != 0)
                    return;
                outputs[0] = d1;
                outputs[1] = d2;
                outputs[2] = x1;
                if constexpr (Backend == DdlaBackend::CPU)
                {
                    blas_impl::rotmg_run<Backend, T>(h, outputs, outputs + 1, outputs + 2, &y1,
                                                     outputs + 3);
                }
                else
                {
                    // Preserve defined/unused parameter slots deterministically.
                    T input[9] = {d1, d2, x1, y1};
                    scalars.resize(9);
                    DDLA_CHECK(ddlaMemcpy(h, scalars.data(), input, sizeof(input)));
                    blas_impl::rotmg_run<Backend, T>(h, scalars.data(), scalars.data() + 1,
                                                     scalars.data() + 2, scalars.data() + 3,
                                                     scalars.data() + 4);
                    DDLA_CHECK(ddlaMemcpy(h, outputs, scalars.data(), 3 * sizeof(T)));
                    DDLA_CHECK(ddlaMemcpy(h, outputs + 3, scalars.data() + 4, 5 * sizeof(T)));
                    DDLA_CHECK(ddlaSynchronize(h));
                }
            });
    }
    catch (...)
    {
        (void)ddlaSynchronize(h);
        throw;
    }
    commBcast<DdlaBackend::CPU>(h, CommScope::Grid, outputs, 8, 0);
    d1 = outputs[0];
    d2 = outputs[1];
    x1 = outputs[2];
    for (int i = 0; i < 5; ++i)
        param[i] = outputs[i + 3];
}

#define INSTANTIATE(B, T)                                                                          \
    template void protmg<B, T>(const DdlaHandle_t &, T &, T &, T &, const T &, T *)
#define REAL_TYPES(B)                                                                              \
    INSTANTIATE(B, float);                                                                         \
    INSTANTIATE(B, double)
DDLA_FOR_EACH_BACKEND(REAL_TYPES)
#undef REAL_TYPES
#undef INSTANTIATE

} // namespace ddla
