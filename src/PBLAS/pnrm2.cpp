#include "pblas_level1_impl.h"
#include "instantiate.h"

#if defined(DDLA_USE_HIP)
#include <thrust/iterator/counting_iterator.h>
#include <thrust/system/hip/execution_policy.h>
#include <thrust/transform_reduce.h>
#endif

namespace ddla
{
#if defined(DDLA_USE_HIP)
namespace
{
template <class R> struct NormState {
    R scale;
    R sumsq;
};

template <class R> struct NormJoin {
    __host__ __device__ NormState<R> operator()(NormState<R> a, NormState<R> b) const
    {
        constexpr R inf = std::numeric_limits<R>::infinity();
        if (a.scale == inf || b.scale == inf) return {inf, R(1)};
        if (a.scale != a.scale) return a;
        if (b.scale != b.scale) return b;
        if (a.scale < b.scale) {
            const auto tmp = a;
            a = b;
            b = tmp;
        }
        if (b.scale == R(0)) return a;
        const R ratio = b.scale / a.scale;
        return {a.scale, a.sumsq + b.sumsq * ratio * ratio};
    }
};

template <class T> struct NormTerm {
    using R = typename real_type<T>::type;

    const T* x;
    int stride;

    __host__ __device__ NormState<R> operator()(int i) const
    {
        const auto index = std::size_t(i) * stride;
        if constexpr (std::is_arithmetic_v<T>) {
            return {R(::fabs(x[index])), R(1)};
        } else {
            // std::complex arrays expose interleaved real and imaginary components.
            const auto* components = reinterpret_cast<const R*>(x) + 2 * index;
            return NormJoin<R>{}({R(::fabs(components[0])), R(1)},
                                 {R(::fabs(components[1])), R(1)});
        }
    }
};

template <class T>
typename real_type<T>::type hip_local_norm(const DdlaHandle_t& h, const level1_impl::View& v,
                                           const T* x)
{
    using R = typename real_type<T>::type;
    vector<R> device(h);
    detail::agree_local(h, "pnrm2 HIP workspace", [&] {
        if (v.count) device.resize(1);
    });
    R local = 0;
    try {
        detail::agree_local(h, "pnrm2 HIP local norm", [&] {
            if (!v.count) return;
            const T* input = level1_impl::data(x, v);
            nrm2<DdlaBackend::GPU, T>(h, v.count, input, v.stride, device.data());
            DDLA_CHECK(ddlaMemcpy(h, &local, device.data(), sizeof(R)));
            DDLA_CHECK(ddlaSynchronize(h));

            // Use the vendor result where discarded subnormal squares cannot
            // sum to more than one epsilon of the squared norm.
            constexpr int components = std::is_arithmetic_v<T> ? 1 : 2;
            const R lower = std::sqrt(std::numeric_limits<R>::min() *
                                      (R(components) * R(v.count) / std::numeric_limits<R>::epsilon()));
            const R upper = std::sqrt(std::numeric_limits<R>::max());
            if (local >= lower && local <= upper) return;

            const auto first = thrust::make_counting_iterator(0);
            const auto state = thrust::transform_reduce(
                thrust::hip::par.on(static_cast<gpuStream_t>(h->stream)), first, first + v.count,
                NormTerm<T>{input, v.stride}, NormState<R>{R(0), R(0)}, NormJoin<R>{});
            local = state.scale * std::sqrt(state.sumsq);
        });
    } catch (...) {
        try {
            (void)ddlaSynchronize(h);
        } catch (...) {
        }
        throw;
    }
    return local;
}
} // namespace
#endif

template <DdlaBackend B, class T>
void pnrm2(const DdlaHandle_t& h, int n, const T* x, int ix, int jx, const int* dx, int incx,
           typename real_type<T>::type& result)
{
    const auto v = level1_impl::check<B, T>(h, level1_impl::Nrm2, n, x, ix, jx, dx, incx)[0];
    using R = typename real_type<T>::type;
    if (!n) {
        result = R(0);
        return;
    }
    std::vector<R> norms;
    detail::agree_local(h, "pnrm2 combine workspace", [&] { norms.resize(h->nprocs); });
    R local;
#if defined(DDLA_USE_HIP)
    if constexpr (B == DdlaBackend::GPU)
        local = hip_local_norm(h, v, x);
    else
#endif
        local = level1_impl::scalar_reduction<B, T, R>(
            h, v, x, [&](int count, const T* input, int stride, R* out) {
                nrm2<B, T>(h, count, input, stride, out);
            });
    MPI_CHECK(MPI_Allgather(&local, 1, detail::mpi_datatype<R>(), norms.data(), 1,
                            detail::mpi_datatype<R>(), h->comm));
    R total = 0;
    for (const auto norm : norms)
        total = std::hypot(total, norm);
    result = total;
}
#define INSTANTIATE(B, T)                                                                          \
    template void pnrm2<B, T>(const DdlaHandle_t&, int, const T*, int, int, const int*, int,          \
                              typename real_type<T>::type&)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE
} // namespace ddla
