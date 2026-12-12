#include "BLAS/blas_impl.h"
#include "PBLAS/ptrtri_impl.h"
#include "blas_pointer_mode.h"
#include "check_agree.h"
#include "comm_traits.h"
#include "ddla_desc.h"
#include "ddla_stream.h"
#include "instantiate.h"
#include "inverse_local.h"
#include "inversion_helpers.h"
#include "plan_util.h"
#include "require_backend.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ddla::potri_impl
{
namespace
{

struct PotriWorkspace
{
    std::size_t tri_bytes = 0, tri_host = 0;
    std::size_t native_bytes = 0, native_host = 0;
    std::size_t panel_elems = 0, tile_elems = 0;
    std::size_t work_bytes = 0, host_bytes = 0;
    bool short_product = false;
};

struct PotriGeometry
{
    const DdlaHandle_t h;
    const char uplo;
    const bool upper;
    const int n, nb, ld;
    const int nprows, npcols, myprow, mypcol;
    const int rsrc, csrc;
    const int rows, cols;
    const int peers, coord, tail_src;
    const bool short_product;
    const int *const desc;

    PotriGeometry(const DdlaHandle_t &handle, char triangle, int order, const int *descA,
                  bool is_short_product)
        : h(handle), uplo(triangle), upper(triangle == 'U'), n(order), nb(descA[DDLA_MB_]),
          ld(descA[DDLA_LLD_]), nprows(handle->nprows_), npcols(handle->npcols_),
          myprow(handle->myprow_), mypcol(handle->mypcol_), rsrc(descA[DDLA_RSRC_]),
          csrc(descA[DDLA_CSRC_]),
          rows(num_loc(order, descA[DDLA_MB_], handle->myprow_, descA[DDLA_RSRC_], handle->nprows_)),
          cols(num_loc(order, descA[DDLA_NB_], handle->mypcol_, descA[DDLA_CSRC_], handle->npcols_)),
          peers(upper ? handle->npcols_ : handle->nprows_),
          coord(upper ? handle->mypcol_ : handle->myprow_),
          tail_src(upper ? descA[DDLA_CSRC_] : descA[DDLA_RSRC_]),
          short_product(is_short_product), desc(descA)
    {
    }

    int prefix_count(int k) const
    {
        return upper ? num_loc(k, nb, myprow, rsrc, nprows) : num_loc(k, nb, mypcol, csrc, npcols);
    }

    int tail_count_for(int next_k, int peer) const
    {
        return num_loc(n, nb, peer, tail_src, peers) - num_loc(next_k, nb, peer, tail_src, peers);
    }
};

struct PotriStep
{
    int k = 0;
    int w = 0;
    int row_owner = 0;
    int col_owner = 0;
    int prefix = 0;
    int panel_owner = 0;
    int slice_owner = 0;
    bool owns_panel_owner = false;
    bool owns_slice_axis = false;
    bool owns_diag = false;
    int tail_start = 0;
    int local_tail = 0;
    int longest_tail = 0;
};

template <DdlaBackend B, class T>
void check(const DdlaHandle_t &h, char u, int n, const T *a, const int *d)
{
    detail::agree_check(
        h, "ppotri",
        [&](detail::Agree &agree)
        {
            detail::require_backend<B>(h, "ppotri");
            agree.mode("inverse operation", 2);
            agree.mode("inverse scalar bytes", sizeof(T));
            agree.mode("inverse component bytes", sizeof(typename real_type<T>::type));
            inverse_impl::check_descriptor(h, d);
            if ((u != 'U' && u != 'L') || n < 0 || n > d[DDLA_M_] || n > d[DDLA_N_])
                throw std::invalid_argument("ppotri: invalid triangle or matrix order");
            if (h->communication_group_depth)
                throw std::invalid_argument("ppotri: active communication group");
            const int m = num_loc(n, d[DDLA_MB_], h->myprow_, d[DDLA_RSRC_], h->nprows_);
            const int cols = num_loc(n, d[DDLA_NB_], h->mypcol_, d[DDLA_CSRC_], h->npcols_);
            if (m && cols && !a)
                throw std::invalid_argument("ppotri: null local matrix");
            if (m && cols &&
                std::size_t(cols - 1) * d[DDLA_LLD_] + m >
                    std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(T))
                throw std::overflow_error("ppotri: matrix address range exceeds capacity");
        });
    int sig[10] = {int(B), n, u};
    detail::descriptor_signature(sig + 3, d);
    detail::agree_signature(h, "ppotri", sig);
}

template <DdlaBackend B, class T>
PotriWorkspace workspace_size(const DdlaHandle_t &h, char u, int n, T *a, const int *d)
{
    const int nb = d[DDLA_MB_];
    const int ib = std::min(n, inverse_impl::block_width);
    const int rows = num_loc(n, nb, h->myprow_, d[DDLA_RSRC_], h->nprows_);
    const int cols = num_loc(n, nb, h->mypcol_, d[DDLA_CSRC_], h->npcols_);

    PotriWorkspace w;
    ptrtri_impl::ptrtri_workspace_size<T>(h, u, 'N', n, a, d, &w.tri_bytes, &w.tri_host);
    for (int k = 0; k < n;)
    {
        const int strip = inverse_impl::width(k, n, nb);
        if (inverse_impl::owns_diagonal(h, d, k))
        {
            std::size_t b = 0, hw = 0;
            inverse_impl::lauum_workspace_size<T>(
                h, u, strip, inverse_impl::pointer(h, a, d, k, k), d[DDLA_LLD_], &b, &hw);
            w.native_bytes = std::max(w.native_bytes, b);
            w.native_host = std::max(w.native_host, hw);
        }
        k += strip;
    }
    w.panel_elems = std::size_t(std::max(rows, cols)) * ib;
    w.tile_elems = std::size_t(ib) * ib;
    const std::size_t own = detail::padded_bytes<int>(1) + detail::padded_bytes<T>(w.panel_elems) +
                            2 * detail::padded_bytes<T>(w.tile_elems) +
                            detail::padded_bytes<char>(w.native_bytes);
    w.work_bytes = std::max(w.tri_bytes, own);
    w.host_bytes = std::max(w.tri_host, w.native_host);
    w.short_product = (B == DdlaBackend::CPU) && inverse_impl::short_cpu_matrix(h, n, nb);
    return w;
}

template <DdlaBackend B, class T>
class CholeskyInverse
{
    using Real = typename real_type<T>::type;

    const PotriGeometry g_;
    T *const a_;
    int *device_info_ = nullptr;
    T *panel_ = nullptr;
    T *diagonal_ = nullptr;
    T *tile_ = nullptr;
    void *scratch_ = nullptr;
    void *work_ = nullptr;
    void *host_ = nullptr;
    std::size_t work_bytes_ = 0;
    std::size_t host_bytes_ = 0;
    std::size_t native_bytes_ = 0;
    std::size_t native_host_ = 0;
    std::size_t tail_offset_ = 0;
    int contraction_ = 0;

    void multiply_prefix_by_diagonal(const PotriStep &s)
    {
        if (!s.owns_panel_owner || !s.prefix)
            return;
        T *target = g_.upper ? inverse_impl::pointer(g_.h, a_, g_.desc, 0, s.k)
                             : inverse_impl::pointer(g_.h, a_, g_.desc, s.k, 0);
        const int m = g_.upper ? s.prefix : s.w;
        const int n = g_.upper ? s.w : s.prefix;
        if (!g_.short_product)
            DDLA_CHECK(ddlaMemcpy2D(g_.h, panel_, std::size_t(m) * sizeof(T), target,
                                    std::size_t(g_.ld) * sizeof(T), std::size_t(m) * sizeof(T), n));
        T *out = g_.short_product ? target : panel_;
        const int ld_out = g_.short_product ? g_.ld : m;
        blas_impl::trmm_run<B, T>(g_.h, g_.upper ? 'R' : 'L', g_.uplo, 'C', 'N', m, n, T(1),
                                  diagonal_, s.w, out, ld_out);
    }

    void initialize_diagonal_partial(const PotriStep &s)
    {
        inverse_impl::local<B>(
            g_.h, "ppotri diagonal partial initialization",
            [&]
            {
                DDLA_CHECK(ddlaMemset(g_.h, diagonal_, 0, std::size_t(s.w) * s.w * sizeof(T)));
                if (s.owns_diag)
                    DDLA_CHECK(ddlaMemcpyTri(g_.h, g_.uplo, s.w, s.w, diagonal_, s.w,
                                             inverse_impl::pointer(g_.h, a_, g_.desc, s.k, s.k),
                                             g_.ld));
            });
    }

    void pack_contraction_slice(const PotriStep &s, int strip_offset, int t)
    {
        inverse_impl::local<B>(
            g_.h, "ppotri contraction packing",
            [&]
            {
                if (!s.owns_slice_axis || !t)
                    return;
                const int tile_rows = g_.upper ? s.w : t;
                const int tile_cols = g_.upper ? t : s.w;
                const T *src =
                    g_.upper
                        ? inverse_impl::pointer(g_.h, a_, g_.desc, s.k, 0) +
                              std::size_t(strip_offset) * g_.ld
                        : inverse_impl::pointer(g_.h, a_, g_.desc, 0, s.k) + strip_offset;
                DDLA_CHECK(ddlaMemcpy2D(g_.h, tile_, std::size_t(tile_rows) * sizeof(T), src,
                                        std::size_t(g_.ld) * sizeof(T),
                                        std::size_t(tile_rows) * sizeof(T), tile_cols));
            });
    }

    void accumulate_contraction_updates(const PotriStep &s, int strip_offset, int t)
    {
        inverse_impl::local<B>(
            g_.h, "ppotri local rank updates",
            [&]
            {
                if (s.prefix && t)
                {
                    if (g_.upper)
                        blas_impl::gemm_run<B, T>(g_.h, 'N', 'C', s.prefix, s.w, t, T(1),
                                                  a_ + std::size_t(strip_offset) * g_.ld, g_.ld,
                                                  tile_, s.w, T(1), panel_, s.prefix);
                    else
                        blas_impl::gemm_run<B, T>(g_.h, 'C', 'N', s.w, s.prefix, t, T(1), tile_, t,
                                                  a_ + strip_offset, g_.ld, T(1), panel_, s.w);
                }
                if (t && s.owns_slice_axis)
                    blas_impl::herk_run<B, T>(g_.h, g_.uplo, g_.upper ? 'N' : 'C', s.w, t, Real(1),
                                              tile_, g_.upper ? s.w : t, Real(1), diagonal_, s.w);
            });
    }

    void reduce_and_store_step(const PotriStep &s)
    {
        const CommScope reduce_scope = g_.upper ? CommScope::Row : CommScope::Col;
        commReduceSum<B>(g_.h, reduce_scope, panel_, panel_, std::size_t(s.prefix) * s.w,
                         s.panel_owner);
        if (s.owns_slice_axis)
            commReduceSum<B>(g_.h, reduce_scope, diagonal_, diagonal_, std::size_t(s.w) * s.w,
                             s.panel_owner);
        inverse_impl::local<B>(
            g_.h, "ppotri output copy",
            [&]
            {
                if (s.owns_panel_owner && s.prefix)
                {
                    const int panel_rows = g_.upper ? s.prefix : s.w;
                    const int panel_cols = g_.upper ? s.w : s.prefix;
                    T *dst = g_.upper ? inverse_impl::pointer(g_.h, a_, g_.desc, 0, s.k)
                                      : inverse_impl::pointer(g_.h, a_, g_.desc, s.k, 0);
                    DDLA_CHECK(ddlaMemcpy2D(g_.h, dst, std::size_t(g_.ld) * sizeof(T), panel_,
                                            std::size_t(panel_rows) * sizeof(T),
                                            std::size_t(panel_rows) * sizeof(T), panel_cols));
                }
                if (s.owns_diag)
                    DDLA_CHECK(ddlaMemcpyTri(g_.h, g_.uplo, s.w, s.w,
                                             inverse_impl::pointer(g_.h, a_, g_.desc, s.k, s.k),
                                             g_.ld, diagonal_, s.w));
            });
    }

public:
    CholeskyInverse(const PotriGeometry &g, T *a, const PotriWorkspace &layout, void *work_ptr,
                    std::size_t work_bytes, void *host_ptr, std::size_t host_bytes)
        : g_(g), a_(a), work_(work_ptr), host_(host_ptr), work_bytes_(work_bytes),
          host_bytes_(host_bytes), native_bytes_(layout.native_bytes),
          native_host_(layout.native_host)
    {
        char *bw = static_cast<char *>(work_ptr);
        device_info_ = detail::take<int>(bw, 1);
        panel_ = detail::take<T>(bw, layout.panel_elems);
        diagonal_ = detail::take<T>(bw, layout.tile_elems);
        // The diagonal factorization and contraction panel share the trailing scratch
        // after panel_ and diagonal_; reusing PTRTRI's larger workspace keeps peak memory fixed.
        scratch_ = bw;
        tile_ = reinterpret_cast<T *>(bw);
        tail_offset_ = static_cast<std::size_t>(bw - static_cast<char *>(work_ptr));
        assert(tail_offset_ <= work_bytes_);
    }

    void invert_triangular_factor(int &info)
    {
        ptrtri_impl::ptrtri_run<B, T>(g_.h, g_.uplo, 'N', g_.n, a_, g_.desc, info, work_,
                                      work_bytes_, host_, host_bytes_);
    }

    void prepare_contraction()
    {
        const std::size_t available = work_bytes_ - tail_offset_;
        const int ib = std::min(g_.n, inverse_impl::block_width);
        contraction_ = int(std::min<std::size_t>(1024, available / sizeof(T) / ib));
        if (!g_.short_product)
            MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &contraction_, 1, MPI_INT, MPI_MIN, g_.h->comm));
    }

    PotriStep step_at(int k) const
    {
        PotriStep s{};
        s.k = k;
        s.w = inverse_impl::width(k, g_.n, g_.nb);
        s.row_owner = indxg2p(k, g_.nb, g_.rsrc, g_.nprows);
        s.col_owner = indxg2p(k, g_.nb, g_.csrc, g_.npcols);
        s.prefix = g_.prefix_count(k);
        s.panel_owner = g_.upper ? s.col_owner : s.row_owner;
        s.slice_owner = g_.upper ? s.row_owner : s.col_owner;
        s.owns_panel_owner = (g_.coord == s.panel_owner);
        s.owns_slice_axis = g_.upper ? (g_.myprow == s.row_owner) : (g_.mypcol == s.col_owner);
        s.owns_diag = (g_.myprow == s.row_owner && g_.mypcol == s.col_owner);
        if (!g_.short_product)
        {
            s.tail_start = num_loc(k + s.w, g_.nb, g_.coord, g_.tail_src, g_.peers);
            s.local_tail = (g_.upper ? g_.cols : g_.rows) - s.tail_start;
            for (int p = 0; p < g_.peers; ++p)
                s.longest_tail = std::max(s.longest_tail, g_.tail_count_for(k + s.w, p));
        }
        return s;
    }

    bool factor_diagonal_and_prefix(const PotriStep &s, int &info)
    {
        // Broadcast T_KK before LAUUM overwrites it with T_KK*T_KK^H (or T_KK^H*T_KK).
        inverse_impl::broadcast_tile<B, T>(g_.h, a_, g_.desc, s.k, s.k, s.w, s.w, diagonal_);
        inverse_impl::local<B>(
            g_.h, "ppotri local triangular product",
            [&]
            {
                if (!g_.short_product)
                    DDLA_CHECK(ddlaMemset(g_.h, panel_, 0, std::size_t(s.prefix) * s.w * sizeof(T)));
                multiply_prefix_by_diagonal(s);
                if (s.owns_diag)
                    inverse_impl::lauum_run<B, T>(
                        g_.h, g_.uplo, s.w, inverse_impl::pointer(g_.h, a_, g_.desc, s.k, s.k),
                        g_.ld, device_info_, scratch_, native_bytes_, host_, native_host_);
            });
        int status = 0;
        inverse_impl::local<B>(
            g_.h, "ppotri diagonal status",
            [&]
            {
                if (s.owns_diag)
                    DDLA_CHECK(ddlaMemcpy(g_.h, &status, device_info_, sizeof(int)));
            });
        MPI_CHECK(MPI_Bcast(&status, 1, MPI_INT,
                            inverse_impl::diagonal_root(g_.h, g_.desc, s.k, s.k), g_.h->comm));
        if (status)
        {
            info = status > 0 ? s.k + status : status;
            return false;
        }
        return true;
    }

    void update_trailing_short(const PotriStep &s)
    {
        for (int q = s.k + s.w; q < g_.n;)
        {
            const int t = inverse_impl::width(q, g_.n, g_.nb);
            if (g_.upper)
                inverse_impl::broadcast_operands<B, T>(g_.h, a_, g_.desc, true, s.k, t, 0, q,
                                                       panel_, s.k, q, s.w, t, tile_);
            else
                inverse_impl::broadcast_operands<B, T>(g_.h, a_, g_.desc, false, t, s.k, q, 0,
                                                       panel_, q, s.k, t, s.w, tile_);
            inverse_impl::local<B>(
                g_.h, "ppotri short rank updates",
                [&]
                {
                    if (s.owns_panel_owner && s.prefix)
                    {
                        if (g_.upper)
                            blas_impl::gemm_run<B, T>(
                                g_.h, 'N', 'C', s.prefix, s.w, t, T(1), panel_, s.prefix, tile_,
                                s.w, T(1), inverse_impl::pointer(g_.h, a_, g_.desc, 0, s.k), g_.ld);
                        else
                            blas_impl::gemm_run<B, T>(
                                g_.h, 'C', 'N', s.w, s.prefix, t, T(1), tile_, t, panel_, t, T(1),
                                inverse_impl::pointer(g_.h, a_, g_.desc, s.k, 0), g_.ld);
                    }
                    if (s.owns_diag)
                        blas_impl::herk_run<B, T>(
                            g_.h, g_.uplo, g_.upper ? 'N' : 'C', s.w, t, Real(1), tile_,
                            g_.upper ? s.w : t, Real(1),
                            inverse_impl::pointer(g_.h, a_, g_.desc, s.k, s.k), g_.ld);
                });
            q += t;
        }
    }

    void update_trailing_stationary(const PotriStep &s)
    {
        initialize_diagonal_partial(s);
        // Different process columns/rows own different contraction terms. Broadcast only
        // their short factor slice, then reduce the completed output panel and diagonal once.
        for (int offset = 0; offset < s.longest_tail; offset += contraction_)
        {
            const int t = std::max(0, std::min(contraction_, s.local_tail - offset));
            const int strip_offset = s.tail_start + offset;
            pack_contraction_slice(s, strip_offset, t);
            if (t)
                commBcast<B>(g_.h, g_.upper ? CommScope::Col : CommScope::Row, tile_,
                             std::size_t(t) * s.w, s.slice_owner);
            accumulate_contraction_updates(s, strip_offset, t);
        }
        reduce_and_store_step(s);
    }
};

template <DdlaBackend B, class T>
void execute(const PotriGeometry &g, T *a, int &info, const PotriWorkspace &layout, void *work_ptr,
             std::size_t work_bytes, void *host_ptr, std::size_t host_bytes)
{
    CholeskyInverse<B, T> inverse(g, a, layout, work_ptr, work_bytes, host_ptr, host_bytes);
    inverse.invert_triangular_factor(info);
    if (info != 0)
        return;
    inverse.prepare_contraction();
    for (int k = 0; k < g.n;)
    {
        const PotriStep step = inverse.step_at(k);
        if (!inverse.factor_diagonal_and_prefix(step, info))
            return;
        if (g.short_product)
            inverse.update_trailing_short(step);
        else
            inverse.update_trailing_stationary(step);
        k += step.w;
    }
}

template <DdlaBackend B, class T>
void invert(const DdlaHandle_t &h, char u, int n, T *a, const int *d, int &info)
{
    u = blas_impl::upper(u);
    check<B, T>(h, u, n, a, d);
    info = 0;
    if (!n)
        return;
    if (h->nprocs == 1)
    {
        vector<int> status(h, 1);
        potri<B, T>(h, u, n, a, d[DDLA_LLD_], status.data());
        DDLA_CHECK(ddlaMemcpy(h, &info, status.data(), sizeof(int)));
        DDLA_CHECK(ddlaSynchronize(h));
        return;
    }

    PotriWorkspace layout;
    vector<char> work(h);
    std::vector<char> host;
    try
    {
        detail::agree_local(
            h, "ppotri workspace preparation",
            [&]
            {
                layout = workspace_size<B, T>(h, u, n, a, d);
                work.resize(layout.work_bytes);
                host.resize(layout.host_bytes);
            });
        const PotriGeometry g(h, u, n, d, layout.short_product);
        if constexpr (B == DdlaBackend::GPU)
        {
#if DDLA_HAS_GPU
            detail::blas_host_pointer_mode_scope pointer_mode(
                static_cast<gpublasHandle_t>(h->blasH));
            execute<B, T>(g, a, info, layout, work.data(), work.size(), host.data(), host.size());
#endif
        }
        else
        {
            execute<B, T>(g, a, info, layout, work.data(), work.size(), host.data(), host.size());
        }
    }
    catch (...)
    {
        if constexpr (B == DdlaBackend::GPU)
            (void)ddlaSynchronize(h);
        throw;
    }
}

} // namespace
} // namespace ddla::potri_impl

namespace ddla
{

template <DdlaBackend B, class T>
void ppotri(const DdlaHandle_t &h, char u, int n, T *a, const int *d, int &info)
{
    potri_impl::invert<B, T>(h, u, n, a, d, info);
}

#define INST(B, T)                                                                                 \
    template void ppotri<B, T>(const DdlaHandle_t &, char, int, T *, const int *, int &)
DDLA_FOR_EACH_BACKEND_TYPE(INST)
#undef INST

} // namespace ddla
