#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include "ddla_desc.h"
#include <algorithm>
#include <cassert>
#include <complex>
#include <cstddef>
#include <vector>
#include "ddla_stream.h"
#include "require_backend.h"
#include "check_agree.h"
#include "lu_panel.h"
#include "pgetrs_impl.h"
#include "PBLAS/plapiv_impl.h"
#include "instantiate.h"

namespace ddla{

namespace lu_impl {

// Component 1.
template <DdlaBackend Backend>
void pgetrs_check(const DdlaHandle_t& handle, char side, char trans, int n, int nrhs,
                  const int* array_descA, const int* array_descB)
{
    detail::agree_check(handle, "pgetrs", [&](detail::Agree&) {
        check_desc(array_descB, handle);
        check_desc(array_descA, handle);
        detail::require_backend<Backend>(handle, "pgetrs");
        check_solve("pgetrs", side, trans, n, nrhs, array_descA, array_descB);
    });
}

// Component 2.  side='L': B is n x nrhs, solves op(A)*X = B; side='R': B is nrhs x n, solves X*op(A) = B.  The
// two triangular solves use `trans`, so one ptrtrs size serves both; plapiv's exchange buffer covers the nrhs-long
// segments of B.  The pivoting and the solves run one after the other on the same bytes.
template <typename T>
void pgetrs_workspace_size(const DdlaHandle_t& handle, char side, char trans, int n, int nrhs,
                           const int* array_descA, const int* array_descB,
                           std::size_t* backend_bytes, std::size_t* host_bytes)
{
    *backend_bytes = *host_bytes = 0;
    if (n == 0 || nrhs == 0) return;
    std::size_t solve_bytes = 0, pivot_bytes = 0;
    pgetrs_nopiv_workspace_size<T>(handle, side, trans, n, nrhs,
        array_descA, array_descB, &solve_bytes, host_bytes);
    plapiv_impl::plapiv_workspace_size<T>(handle, nrhs, array_descB, &pivot_bytes);
    *backend_bytes = std::max(solve_bytes, pivot_bytes);
    *host_bytes += plapiv_impl::pivot_host_bytes(handle, n, array_descA);
}

// Component 3.
template<DdlaBackend Backend,class T>
void pgetrs_run(const DdlaHandle_t& handle, char side, char trans, int n, int nrhs,
                T* A, const int* array_descA,
                const int* ipiv, // selected backend
                T* B, const int* array_descB,
                void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes)
{
    try {
        if (n == 0 || nrhs == 0) return;
        const std::size_t pivot_bytes = plapiv_impl::pivot_host_bytes(handle, n, array_descA);
        assert(pivot_bytes <= host_bytes);
        ipiv = plapiv_impl::stage_pivots(handle, n, array_descA, ipiv, host_work, pivot_bytes);
        if (pivot_bytes != 0) host_work = static_cast<char*>(host_work) + pivot_bytes;
        host_bytes -= pivot_bytes;

        // For A = P*L*U, forward swaps apply P^T to rows before a left
        // non-transposed solve, or P to columns before a right transposed solve.
        const char pivot_axis = side == 'L' ? 'R' : 'C';
        const bool pivot_before_solve = (side == 'L') == (trans == 'N');
        const auto apply_pivots = [&](char direction) {
            plapiv_impl::plapiv_run<Backend, T>(handle, direction, pivot_axis, n, nrhs, B, array_descB, ipiv,
                array_descA, backend_work, backend_bytes);
        };

        if (pivot_before_solve) apply_pivots('F');
        pgetrs_nopiv_run<Backend, T>(handle, side, trans, n, nrhs, A, array_descA, B, array_descB,
            backend_work, backend_bytes, host_work, host_bytes);
        if (!pivot_before_solve) apply_pivots('B');
    } catch (...) {
        // Retire queued host reads before the caller reuses or releases scratch.
        if (ddlaGetBackend(handle) == DdlaBackend::GPU)
            try { (void)ddlaSynchronize(handle); } catch (...) {}
        throw;
    }
}

} // namespace lu_impl

template <DdlaBackend Backend, typename T>
void pgetrs(
    const DdlaHandle_t& handle, char side, char trans, int n, int nrhs,
    T* A, const int* array_descA,
    const int* ipiv, // selected backend
    T* B, const int* array_descB
)
{
    // 1. parameter check (collective).
    lu_impl::pgetrs_check<Backend>(handle, side, trans, n, nrhs, array_descA, array_descB);
    // No-op: nothing to solve for (B is left as it is).
    if (n == 0 || nrhs == 0) return;
    // 2. the scratch of the pivoting and the triangular solves.
    std::size_t backend_bytes = 0, host_bytes = 0;
    vector<char> backend_work(handle);
    std::vector<char> host_work;
    auto prepare = [&] {
        lu_impl::pgetrs_workspace_size<T>(handle, side, trans, n, nrhs, array_descA, array_descB,
                                          &backend_bytes, &host_bytes);
        backend_work.resize(backend_bytes);
        host_work.resize(host_bytes);
    };
    if (handle->nprocs > 1)
        detail::agree_local(handle, "pgetrs workspace preparation", prepare);
    else
        prepare();
    // 3. the solve.
    lu_impl::pgetrs_run<Backend, T>(handle, side, trans, n, nrhs, A, array_descA, ipiv, B, array_descB,
                                    backend_work.data(), backend_bytes, host_work.data(), host_bytes);
}

#define INSTANTIATE_PGETRS(BACKEND, TYPE)                                   \
    template void pgetrs<BACKEND, TYPE>(const DdlaHandle_t&, char side, char trans, int n, int nrhs, \
    TYPE* A, const int* array_descA, \
    const int* ipiv, \
    TYPE* B, const int* array_descB); \
    template void lu_impl::pgetrs_run<BACKEND, TYPE>(const DdlaHandle_t&, char, char, int, int, TYPE*, const int*, \
    const int*, TYPE*, const int*, void*, std::size_t, void*, std::size_t)

#define INSTANTIATE_PGETRS_SIZE(TYPE) \
    template void lu_impl::pgetrs_workspace_size<TYPE>(const DdlaHandle_t&, char, char, int, int, const int*, \
    const int*, std::size_t*, std::size_t*)

#define INSTANTIATE_PGETRS_CHECK(BACKEND) \
    template void lu_impl::pgetrs_check<BACKEND>(const DdlaHandle_t&, char, char, int, int, const int*, const int*)


DDLA_FOR_EACH_BACKEND(INSTANTIATE_PGETRS_CHECK)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_PGETRS)
DDLA_FOR_EACH_TYPE(INSTANTIATE_PGETRS_SIZE)

#undef INSTANTIATE_PGETRS_SIZE
#undef INSTANTIATE_PGETRS_CHECK
#undef INSTANTIATE_PGETRS

} // namespace ddla
