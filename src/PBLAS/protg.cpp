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

// Scalar generators do not partition a vector. Rank zero supplies the inputs;
// the generated rotation is replicated for subsequent distributed PROT calls.
template <DdlaBackend Backend, typename T>
void protg(const DdlaHandle_t &h, T &a, T &b, typename real_type<T>::type &c, T &s)
{
    using R = typename real_type<T>::type;
    detail::agree_check(h, "protg",
                        [&](detail::Agree &agreement)
                        {
                            agreement.mode("Level1 operation", int(level1_impl::Rotg));
                            agreement.mode("Level1 scalar", level1_impl::scalar_id<T>());
                            agreement.mode("Level1 branch", 0);
                            detail::require_backend<Backend>(h, "protg");
                            if (!h->initialized || h->nprocs <= 0 || h->comm == MPI_COMM_NULL ||
                                h->communication_group_depth)
                                throw std::invalid_argument(
                                    "protg: unconfigured handle or active communication group");
                        });
    const int signature[] = {int(sizeof(T)), int(sizeof(R)), int(Backend)};
    detail::agree_signature(h, "protg", signature);

    vector<T> scalars(h);
    vector<R> cosine(h);
    try
    {
        detail::agree_local(h, "protg scalar generation",
                            [&]
                            {
                                if (h->myid != 0)
                                    return;
                                if constexpr (Backend == DdlaBackend::CPU)
                                {
                                    blas_impl::rotg_run<Backend, T>(h, &a, &b, &c, &s);
                                }
                                else
                                {
                                    scalars.resize(3);
                                    cosine.resize(1);
                                    DDLA_CHECK(ddlaMemcpy(h, scalars.data(), &a, sizeof(T)));
                                    DDLA_CHECK(ddlaMemcpy(h, scalars.data() + 1, &b, sizeof(T)));
                                    blas_impl::rotg_run<Backend, T>(
                                        h, scalars.data(), scalars.data() + 1, cosine.data(),
                                        scalars.data() + 2);
                                    DDLA_CHECK(ddlaMemcpy(h, &a, scalars.data(), sizeof(T)));
                                    DDLA_CHECK(ddlaMemcpy(h, &b, scalars.data() + 1, sizeof(T)));
                                    DDLA_CHECK(ddlaMemcpy(h, &s, scalars.data() + 2, sizeof(T)));
                                    DDLA_CHECK(ddlaMemcpy(h, &c, cosine.data(), sizeof(R)));
                                    DDLA_CHECK(ddlaSynchronize(h));
                                }
                            });
    }
    catch (...)
    {
        // Drain outstanding scalar copies before their storage is released.
        (void)ddlaSynchronize(h);
        throw;
    }
    T outputs[3] = {};
    if (h->myid == 0)
    {
        outputs[0] = a;
        outputs[1] = b;
        outputs[2] = s;
    }
    commBcast<DdlaBackend::CPU>(h, CommScope::Grid, outputs, 3, 0);
    commBcast<DdlaBackend::CPU>(h, CommScope::Grid, &c, 1, 0);
    a = outputs[0];
    b = outputs[1];
    s = outputs[2];
}

#define INSTANTIATE(B, T)                                                                          \
    template void protg<B, T>(const DdlaHandle_t &, T &, T &, typename real_type<T>::type &, T &)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
