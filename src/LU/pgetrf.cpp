#include "BLAS/blas_impl.h"
#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include "ddla_desc.h"
#include <cassert>
#include <algorithm>
#include <complex>
#include <cstddef>
#include <vector>
#include "ddla_connector.h"
#include "ddla_stream.h"
#include "require_backend.h"
#include "comm_traits.h"
#include "check_agree.h"
#include "plan_util.h"
#include "lu_panel.h"
#include "lapack_impl.h"
#include "pgetrf_impl.h"
#include "instantiate.h"

namespace ddla{

namespace lu_impl {

namespace {

struct LuGeometry {
    const int m, n, ia, ja, nb;
    const int nprows, npcols, myprow, mypcol, row_source, col_source;
    const int row_end, col_end, local_rows, local_cols;

    LuGeometry(const DdlaHandle_t& h, int rows, int cols, int first_row, int first_col, const int* desc)
        : m(rows), n(cols), ia(first_row), ja(first_col), nb(desc[DDLA_MB_]),
          nprows(h->nprows_), npcols(h->npcols_), myprow(h->myprow_), mypcol(h->mypcol_),
          row_source(desc[DDLA_RSRC_]), col_source(desc[DDLA_CSRC_]),
          row_end(row_count(ia - 1 + m)), col_end(col_count(ja - 1 + n)),
          local_rows(row_end - row_count(ia - 1)), local_cols(col_end - col_count(ja - 1))
    {}

    int row_count(int end) const { return num_loc(end, nb, myprow, row_source, nprows); }
    int col_count(int end) const { return num_loc(end, nb, mypcol, col_source, npcols); }
    int diagonal_length() const { return std::min(m, n); }
    int width_at(int offset) const { return panel_width(nb, ia - 1, ja - 1, m, n, offset); }
    std::size_t lower_elements() const { return std::size_t(local_rows) * nb; }
    std::size_t diagonal_or_upper_elements() const { return std::size_t(nb) * std::max(nb, local_cols); }
};

struct LuUpdate {
    int width;
    int diagonal_row, diagonal_col, row_root, col_root;
    int row_after, col_after, trailing_rows, trailing_cols;
};

template <DdlaBackend Backend, typename T>
class DistributedLu {
    const DdlaHandle_t h_;
    const LuGeometry& g_;
    T* const a_;
    const int* const desc_;
    const int ld_;
    void* const backend_work_;
    const std::size_t backend_bytes_;
    void* const host_work_;
    const std::size_t host_bytes_;
    T* lower_;
    T* diagonal_or_upper_;

public:
    DistributedLu(const DdlaHandle_t& h, const LuGeometry& geometry, T* a, const int* desc,
        void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes)
        : h_(h), g_(geometry), a_(a), desc_(desc), ld_(desc[DDLA_LLD_]),
          backend_work_(backend_work), backend_bytes_(backend_bytes),
          host_work_(host_work), host_bytes_(host_bytes)
    {
        char* work = static_cast<char*>(backend_work_);
        lower_ = detail::take<T>(work, g_.lower_elements());
        diagonal_or_upper_ = detail::take<T>(work, g_.diagonal_or_upper_elements());
        assert(std::size_t(work - static_cast<char*>(backend_work_)) <= backend_bytes_);
    }

    void factor_panel(bool gather, int offset, int width, int* pivots, int& info)
    {
        // PGETF2 uses the entire arena before the L and U views are populated.
        pgetf2_run<Backend, T>(h_, gather, g_.m - offset, g_.n - offset, width,
            a_, g_.ia + offset, g_.ja + offset, desc_, pivots, info, g_.ja,
            backend_work_, backend_bytes_, host_work_, host_bytes_);
    }

    LuUpdate update_geometry(int offset, int width) const
    {
        const int row = g_.ia - 1 + offset, col = g_.ja - 1 + offset;
        const int row_after = g_.row_count(row + width), col_after = g_.col_count(col + width);
        return {width, indx_g2l_r(desc_, h_, row), indx_g2l_c(desc_, h_, col),
            indxg2p(row, g_.nb, g_.row_source, g_.nprows),
            indxg2p(col, g_.nb, g_.col_source, g_.npcols),
            row_after, col_after, g_.row_end - row_after, g_.col_end - col_after};
    }

    void broadcast_lower_panel(const LuUpdate& p)
    {
        if (p.diagonal_col >= 0) {
            if (p.diagonal_row >= 0)
                DDLA_CHECK(ddlaMemcpy2D(h_, diagonal_or_upper_, std::size_t(p.width) * sizeof(T),
                    a_ + p.diagonal_row + std::size_t(p.diagonal_col) * ld_, std::size_t(ld_) * sizeof(T),
                    std::size_t(p.width) * sizeof(T), p.width));
            if (p.trailing_rows > 0)
                DDLA_CHECK(ddlaMemcpy2D(h_, lower_, std::size_t(p.trailing_rows) * sizeof(T),
                    a_ + p.row_after + std::size_t(p.diagonal_col) * ld_, std::size_t(ld_) * sizeof(T),
                    std::size_t(p.trailing_rows) * sizeof(T), p.width));
        }
        if (p.trailing_rows > 0)
            commBcast<Backend>(h_, CommScope::Row, lower_, std::size_t(p.trailing_rows) * p.width, p.col_root);
        if (p.diagonal_row >= 0)
            commBcast<Backend>(h_, CommScope::Row, diagonal_or_upper_, std::size_t(p.width) * p.width, p.col_root);
    }

    void solve_upper_panel(const LuUpdate& p)
    {
        if (p.diagonal_row < 0 || p.trailing_cols <= 0) return;
        T* const upper = a_ + p.diagonal_row + std::size_t(p.col_after) * ld_;
        blas_impl::trsm_run<Backend, T>(h_, 'L', 'L', 'N', 'U', p.width, p.trailing_cols, T(1),
            diagonal_or_upper_, p.width, upper, ld_);
        // The upper panel reuses the diagonal block's buffer after TRSM.
        DDLA_CHECK(ddlaMemcpy2D(h_, diagonal_or_upper_, std::size_t(p.width) * sizeof(T),
            upper, std::size_t(ld_) * sizeof(T), std::size_t(p.width) * sizeof(T), p.trailing_cols));
    }

    void broadcast_upper_panel(const LuUpdate& p)
    {
        if (p.trailing_cols > 0)
            commBcast<Backend>(h_, CommScope::Col, diagonal_or_upper_,
                std::size_t(p.width) * p.trailing_cols, p.row_root);
    }

    void update_trailing_matrix(const LuUpdate& p)
    {
        if (p.trailing_rows > 0 && p.trailing_cols > 0)
            blas_impl::gemm_run<Backend, T>(h_, 'N', 'N', p.trailing_rows, p.trailing_cols, p.width,
                -1.0, lower_, p.trailing_rows, diagonal_or_upper_, p.width, 1.0,
                a_ + p.row_after + std::size_t(p.col_after) * ld_, ld_);
    }
};

} // namespace

// Component 1.
template <DdlaBackend Backend>
bool pgetrf_check(const DdlaHandle_t& handle, int m, int n, const void* A, int ia, int ja,
                  const int* desc, const int* ipiv)
{
    return detail::agree_check(handle, "pgetrf", [&](detail::Agree& agree) -> bool {
        detail::require_backend<Backend>(handle, "pgetrf");
        check_desc(desc, handle);
        check_region("pgetrf", handle, m, n, A, ia, ja, desc, ipiv, -1, true);
        const bool gather = gather_mode(handle);
        agree.mode("DDLA_LU_PANEL", gather ? 1 : 0);
        return gather;
    });
}

// Component 2.  The panel calls of the schedule are the ones pgetrf_run makes (same panel_width), sized once here: no
// panel allocates.  Backend: [ the L panel (local rows x nb) | the diagonal block (nb x nb), which the U panel
// (nb x local columns) reuses after the step's trsm ], a region that every panel call also uses from its start:
// the call returns before the step copies the factored panel out, and the previous step's update is enqueued before
// it.  Host: the panel calls'.
template <typename T>
void pgetrf_workspace_size(const DdlaHandle_t& handle, bool gather, int m, int n, T* A, int ia, int ja,
                           const int* desc, std::size_t* backend_bytes, std::size_t* host_bytes)
{
    *backend_bytes = *host_bytes = 0;
    if (m == 0 || n == 0) return;
    if (handle->nprocs == 1) {
        lapack_impl::getrf_workspace_size<T>(handle,m,n,A+(ia-1)+std::size_t(ja-1)*desc[DDLA_LLD_],
            desc[DDLA_LLD_],backend_bytes);
        *backend_bytes += detail::padded_bytes<int>(std::min(m,n));
        if (handle->backend == DdlaBackend::GPU)
            *backend_bytes += detail::padded_bytes<int>(1);
        return;
    }
    const LuGeometry geometry(handle, m, n, ia, ja, desc);
    std::size_t backend = detail::padded_bytes<T>(geometry.lower_elements())
                        + detail::padded_bytes<T>(geometry.diagonal_or_upper_elements());
    for (int k = 0; k < geometry.diagonal_length(); ) {
        const int b = geometry.width_at(k);
        std::size_t panel_backend = 0, panel_host = 0;
        pgetf2_workspace_size<T>(handle, gather, m-k, n-k, b, A, ia+k, ja+k, desc, ja, &panel_backend, &panel_host);
        backend = std::max(backend, panel_backend);
        *host_bytes = std::max(*host_bytes, panel_host);
        k += b;
    }
    *backend_bytes = backend;
}

// Component 3.
template <DdlaBackend Backend, typename T>
void pgetrf_run(const DdlaHandle_t& handle, bool gather, int m, int n, T* A, int ia, int ja,
                const int* desc, int* ipiv, int& info,
                void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes)
{
    try {
        info = 0;
        if (m == 0 || n == 0) return;

        if (handle->nprocs == 1) {
            const int k=std::min(m,n);
            char* work=static_cast<char*>(backend_work);
            int* piv=detail::take<int>(work,k);
            int* status=&info;
            std::size_t used=detail::padded_bytes<int>(k);
            if constexpr (Backend == DdlaBackend::GPU) {
                status=detail::take<int>(work,1);
                used+=detail::padded_bytes<int>(1);
            }
            lapack_impl::getrf_run<Backend,T>(handle,m,n,A+(ia-1)+std::size_t(ja-1)*desc[DDLA_LLD_],
                desc[DDLA_LLD_],piv,status,work,backend_bytes-used);
            if constexpr (Backend == DdlaBackend::GPU) {
                DDLA_CHECK(ddlaMemcpy(handle,&info,status,sizeof(int)));
                DDLA_CHECK(ddlaSynchronize(handle));
            }
            // Preserve the distributed interface's untouched pivot suffix on
            // singular input, although the local vendor continues factoring.
            const int count=info>0?std::min(k,info):(info==0?k:0);
            if constexpr (Backend == DdlaBackend::CPU) {
                for (int i = 0; i < count; ++i) ipiv[ia - 1 + i] = piv[i] + ia - 1;
            } else {
#if DDLA_HAS_GPU
                detail::pgetf2_copy_pivots(handle, count, piv, ipiv + ia - 1, ia - 1);
                DDLA_CHECK(ddlaSynchronize(handle));
#endif
            }
            return;
        }
        const LuGeometry geometry(handle, m, n, ia, ja, desc);
        DistributedLu<Backend, T> lu(handle, geometry, A, desc,
            backend_work, backend_bytes, host_work, host_bytes);
        for (int k = 0; k < geometry.diagonal_length(); ) {
            const int width = geometry.width_at(k);
            lu.factor_panel(gather, k, width, ipiv, info);
            if (info != 0) {
                if (info > 0) info += k;
                break;
            }

            const auto panel = lu.update_geometry(k, width);
            lu.broadcast_lower_panel(panel);
            lu.solve_upper_panel(panel);
            lu.broadcast_upper_panel(panel);
            lu.update_trailing_matrix(panel);
            k += width;
        }
        DDLA_CHECK(ddlaSynchronize(handle));
    } catch (...) {
        // Retire queued host reads before the caller reuses or releases scratch.
        if (ddlaGetBackend(handle) == DdlaBackend::GPU)
            try { (void)ddlaSynchronize(handle); } catch (...) {}
        throw;
    }
}

} // namespace lu_impl

template <DdlaBackend Backend, typename T>
void pgetrf(const DdlaHandle_t& handle, int m, int n, T* A, int ia, int ja,
             const int* desc, int* ipiv, int& info)
{
    // 1. parameter check (collective; returns the agreed DDLA_LU_PANEL selector).
    const bool gather = lu_impl::pgetrf_check<Backend>(handle, m, n, A, ia, ja, desc, ipiv);
    // No-op: an empty region accesses no data.
    info = 0;
    if (m == 0 || n == 0) return;
    // 2. the scratch of the whole factorization, panel calls included.
    std::size_t backend_bytes = 0, host_bytes = 0;
    vector<char> backend_work(handle);
    std::vector<char> host_work;
    auto prepare = [&] {
        lu_impl::pgetrf_workspace_size<T>(handle, gather, m, n, A, ia, ja, desc, &backend_bytes, &host_bytes);
        backend_work.resize(backend_bytes);
        host_work.resize(host_bytes);
    };
    if (handle->nprocs > 1)
        detail::agree_local(handle, "pgetrf workspace preparation", prepare);
    else
        prepare();
    // 3. the factorization.
    lu_impl::pgetrf_run<Backend,T>(handle, gather, m, n, A, ia, ja, desc, ipiv, info,
                                   backend_work.data(), backend_bytes, host_work.data(), host_bytes);
}

#define INSTANTIATE_PGETRF(BACKEND, TYPE)                                   \
    template void pgetrf<BACKEND, TYPE>(const DdlaHandle_t&, int m, int n, \
    TYPE* A, int ia, int ja, const int* array_descA, \
    int* ipiv, \
    int& info); \
    template void lu_impl::pgetrf_run<BACKEND, TYPE>(const DdlaHandle_t&, bool, int, int, TYPE*, int, int, \
    const int*, int*, int&, void*, std::size_t, void*, std::size_t)

#define INSTANTIATE_PGETRF_SIZE(TYPE) \
    template void lu_impl::pgetrf_workspace_size<TYPE>(const DdlaHandle_t&, bool, int, int, TYPE*, int, int, \
    const int*, std::size_t*, std::size_t*)

#define INSTANTIATE_PGETRF_CHECK(BACKEND) \
    template bool lu_impl::pgetrf_check<BACKEND>(const DdlaHandle_t&, int, int, const void*, int, int, \
    const int*, const int*)


DDLA_FOR_EACH_BACKEND(INSTANTIATE_PGETRF_CHECK)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_PGETRF)
DDLA_FOR_EACH_TYPE(INSTANTIATE_PGETRF_SIZE)

#undef INSTANTIATE_PGETRF_SIZE
#undef INSTANTIATE_PGETRF_CHECK
#undef INSTANTIATE_PGETRF

} // namespace ddla
