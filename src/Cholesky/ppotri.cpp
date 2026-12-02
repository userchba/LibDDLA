#include "BLAS/blas_impl.h"
#include "PBLAS/ptrtri_impl.h"
#include "blas_pointer_mode.h"
#include "check_agree.h"
#include "comm_traits.h"
#include "ddla_stream.h"
#include "instantiate.h"
#include "inverse_local.h"
#include "inversion_helpers.h"
#include "plan_util.h"
#include "require_backend.h"
#include <algorithm>
#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include <limits>
#include <vector>

namespace ddla
{
namespace
{
template <DdlaBackend B, class T>
void potri_check(const DdlaHandle_t &h, char u, int n, T *a, const int *d, int &info)
{
    detail::agree_check(h, "ppotri", [&](detail::Agree &agree) {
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
    info = 0;
}

template <DdlaBackend B, class F> void host_blas(const DdlaHandle_t &h, F &&f)
{
#if DDLA_HAS_GPU
    if constexpr (B == DdlaBackend::GPU) {
        detail::blas_host_pointer_mode_scope mode(static_cast<gpublasHandle_t>(h->blasH));
        f();
    } else
#endif
        f();
}
} // namespace

template <DdlaBackend B, class T>
void ppotri(const DdlaHandle_t &h, char u, int n, T *a, const int *d, int &info)
{
    u = blas_impl::upper(u);
    potri_check<B, T>(h, u, n, a, d, info);
    if (!n)
        return;
    if (h->nprocs == 1) {
        vector<int> status(h, 1);
        potri<B, T>(h, u, n, a, d[DDLA_LLD_], status.data());
        DDLA_CHECK(ddlaMemcpy(h, &info, status.data(), sizeof(int)));
        DDLA_CHECK(ddlaSynchronize(h));
        return;
    }
    const int nb = d[DDLA_MB_], ib = std::min(n, inverse_impl::block_width), lda = d[DDLA_LLD_];
    const int rows = num_loc(n, nb, h->myprow_, d[DDLA_RSRC_], h->nprows_);
    const int cols = num_loc(n, nb, h->mypcol_, d[DDLA_CSRC_], h->npcols_);
    std::size_t tri_bytes = 0, tri_host = 0, native = 0, native_host = 0, own = 0;
    vector<char> work(h);
    std::vector<char> host;
    detail::agree_local(h, "ppotri workspace preparation", [&] {
        ptrtri_impl::ptrtri_workspace_size<T>(h, u, 'N', n, a, d, &tri_bytes, &tri_host);
        for (int k = 0; k < n;) {
            const int w = inverse_impl::width(k, n, nb);
            if (inverse_impl::owns_diagonal(h, d, k)) {
                std::size_t b = 0, hw = 0;
                inverse_impl::lauum_workspace_size<T>(h, u, w, inverse_impl::pointer(h, a, d, k, k),
                                                      lda, &b, &hw);
                native = std::max(native, b);
                native_host = std::max(native_host, hw);
            }
            k += w;
        }
        own = detail::padded_bytes<int>(1) +
              detail::padded_bytes<T>(std::size_t(std::max(rows, cols)) * ib) +
              2 * detail::padded_bytes<T>(std::size_t(ib) * ib) +
              detail::padded_bytes<char>(native);
        work.resize(std::max(tri_bytes, own));
        host.resize(std::max(tri_host, native_host));
        if constexpr (B == DdlaBackend::GPU) {
            if (h->communication() == DdlaCommunication::HostStagedMPI) {
                auto staging = ptrtri_impl::ptrtri_staging_bytes(h, u, 'N', n, d, sizeof(T));
                staging[0] = std::max(staging[0], std::max(std::size_t(std::max(rows, cols)) * ib,
                                                           std::size_t(ib) * ib) *
                                                      sizeof(T));
                h->host_buffers<std::byte>(staging[0], staging[1]);
            }
        }
    });
    ptrtri_impl::ptrtri_run<B, T>(h, u, 'N', n, a, d, info, work.data(), work.size(), host.data(),
                                  host.size());
    if (info)
        return;
    char *bw = work.data();
    int *device_info = detail::take<int>(bw, 1);
    T *panel = detail::take<T>(bw, std::size_t(std::max(rows, cols)) * ib);
    T *diagonal = detail::take<T>(bw, std::size_t(ib) * ib);
    T *tile = reinterpret_cast<T *>(bw);
    // The diagonal factorization and the contraction panel use this storage
    // at different times. Reuse PTRTRI's larger allocation when available;
    // neither the peak allocation nor the fixed 128-column output grows.
    // Whole-matrix CPU owner updates follow the shared inverse policy.
    const bool short_product =
        B == DdlaBackend::CPU && inverse_impl::short_cpu_matrix(h, n, nb);
    const std::size_t available = work.size() - std::size_t(bw - work.data());
    int contraction = int(std::min<std::size_t>(1024, available / sizeof(T) / ib));
    if (!short_product)
        MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &contraction, 1, MPI_INT, MPI_MIN, h->comm));
    try {
        for (int k = 0; k < n;) {
            const int w = inverse_impl::width(k, n, nb);
            const int row_owner = indxg2p(k, nb, d[DDLA_RSRC_], h->nprows_);
            const int col_owner = indxg2p(k, nb, d[DDLA_CSRC_], h->npcols_);
            const int prefix = u == 'U' ? num_loc(k, nb, h->myprow_, d[DDLA_RSRC_], h->nprows_)
                                        : num_loc(k, nb, h->mypcol_, d[DDLA_CSRC_], h->npcols_);
            inverse_impl::broadcast_tile<B, T>(h, a, d, k, k, w, w, diagonal);
            inverse_impl::local<B>(h, "ppotri local triangular product", [&] {
                if (!short_product)
                    DDLA_CHECK(ddlaMemset(h, panel, 0, std::size_t(prefix) * w * sizeof(T)));
                host_blas<B>(h, [&] {
                    if (u == 'U' && h->mypcol_ == col_owner && prefix) {
                        T *target = inverse_impl::pointer(h, a, d, 0, k);
                        if (!short_product)
                            DDLA_CHECK(ddlaMemcpy2D(h, panel, std::size_t(prefix) * sizeof(T),
                                                    target, std::size_t(lda) * sizeof(T),
                                                    std::size_t(prefix) * sizeof(T), w));
                        blas_impl::trmm_run<B, T>(h, 'R', 'U', 'C', 'N', prefix, w, T(1), diagonal,
                                                  w, short_product ? target : panel,
                                                  short_product ? lda : prefix);
                    }
                    if (u == 'L' && h->myprow_ == row_owner && prefix) {
                        T *target = inverse_impl::pointer(h, a, d, k, 0);
                        if (!short_product)
                            DDLA_CHECK(ddlaMemcpy2D(h, panel, std::size_t(w) * sizeof(T), target,
                                                    std::size_t(lda) * sizeof(T),
                                                    std::size_t(w) * sizeof(T), prefix));
                        blas_impl::trmm_run<B, T>(h, 'L', 'L', 'C', 'N', w, prefix, T(1), diagonal,
                                                  w, short_product ? target : panel,
                                                  short_product ? lda : w);
                    }
                });
                if (inverse_impl::owns_diagonal(h, d, k))
                    inverse_impl::lauum_run<B, T>(h, u, w, inverse_impl::pointer(h, a, d, k, k),
                                                  lda, device_info, bw, native, host.data(),
                                                  native_host);
            });
            int status = 0;
            inverse_impl::local<B>(h, "ppotri diagonal status", [&] {
                if (inverse_impl::owns_diagonal(h, d, k))
                    DDLA_CHECK(ddlaMemcpy(h, &status, device_info, sizeof(int)));
            });
            MPI_CHECK(
                MPI_Bcast(&status, 1, MPI_INT, inverse_impl::diagonal_root(h, d, k, k), h->comm));
            if (status) {
                info = status > 0 ? k + status : status;
                return;
            }
            if (short_product) {
                for (int q = k + w; q < n;) {
                    const int t = inverse_impl::width(q, n, nb);
                    if (u == 'U')
                        inverse_impl::broadcast_operands<B, T>(h, a, d, true, k, t, 0, q, panel,
                                                               k, q, w, t, tile);
                    else
                        inverse_impl::broadcast_operands<B, T>(h, a, d, false, t, k, q, 0, panel,
                                                               q, k, t, w, tile);
                    inverse_impl::local<B>(h, "ppotri short rank updates", [&] {
                        host_blas<B>(h, [&] {
                            if (u == 'U' && h->mypcol_ == col_owner && prefix)
                                blas_impl::gemm_run<B, T>(h, 'N', 'C', prefix, w, t, T(1), panel,
                                                          prefix, tile, w, T(1),
                                                          inverse_impl::pointer(h, a, d, 0, k), lda);
                            if (u == 'L' && h->myprow_ == row_owner && prefix)
                                blas_impl::gemm_run<B, T>(h, 'C', 'N', w, prefix, t, T(1), tile, t,
                                                          panel, t, T(1),
                                                          inverse_impl::pointer(h, a, d, k, 0), lda);
                            if (inverse_impl::owns_diagonal(h, d, k)) {
                                using R = typename real_type<T>::type;
                                blas_impl::herk_run<B, T>(h, u, u == 'U' ? 'N' : 'C', w, t, R(1),
                                                          tile, u == 'U' ? w : t, R(1),
                                                          inverse_impl::pointer(h, a, d, k, k), lda);
                            }
                        });
                    });
                    q += t;
                }
                k += w;
                continue;
            }
            inverse_impl::local<B>(h, "ppotri diagonal partial initialization", [&] {
                DDLA_CHECK(ddlaMemset(h, diagonal, 0, std::size_t(w) * w * sizeof(T)));
                if (inverse_impl::owns_diagonal(h, d, k))
                    DDLA_CHECK(ddlaMemcpyTri(h, u, w, w, diagonal, w,
                                             inverse_impl::pointer(h, a, d, k, k), lda));
            });
            const int peers = u == 'U' ? h->npcols_ : h->nprows_;
            const int coordinate = u == 'U' ? h->mypcol_ : h->myprow_;
            const int source = u == 'U' ? d[DDLA_CSRC_] : d[DDLA_RSRC_];
            const int tail = num_loc(k + w, nb, coordinate, source, peers);
            const int local_tail = (u == 'U' ? cols : rows) - tail;
            int longest_tail = 0;
            for (int p = 0; p < peers; ++p)
                longest_tail = std::max(longest_tail, num_loc(n, nb, p, source, peers) -
                                                         num_loc(k + w, nb, p, source, peers));
            // Different process columns/rows own different contraction terms.
            // Broadcast only their short factor panel, then sum the completed
            // output panel once instead of moving every long matrix panel.
            for (int offset = 0; offset < longest_tail; offset += contraction) {
                const int t = std::max(0, std::min(contraction, local_tail - offset));
                inverse_impl::local<B>(h, "ppotri contraction packing", [&] {
                    if (u == 'U' && h->myprow_ == row_owner && t)
                        DDLA_CHECK(ddlaMemcpy2D(
                            h, tile, std::size_t(w) * sizeof(T),
                            a + num_loc(k, nb, h->myprow_, d[DDLA_RSRC_], h->nprows_) +
                                std::size_t(tail + offset) * lda,
                            std::size_t(lda) * sizeof(T), std::size_t(w) * sizeof(T), t));
                    if (u == 'L' && h->mypcol_ == col_owner && t)
                        DDLA_CHECK(ddlaMemcpy2D(
                            h, tile, std::size_t(t) * sizeof(T),
                            a + tail + offset +
                                std::size_t(num_loc(k, nb, h->mypcol_, d[DDLA_CSRC_],
                                                    h->npcols_)) * lda,
                            std::size_t(lda) * sizeof(T), std::size_t(t) * sizeof(T), w));
                });
                if (t) {
                    commBcast<B>(h, u == 'U' ? CommScope::Col : CommScope::Row, tile,
                                 std::size_t(t) * w, u == 'U' ? row_owner : col_owner);
                }
                inverse_impl::local<B>(h, "ppotri local rank updates", [&] {
                    host_blas<B>(h, [&] {
                        if (u == 'U' && prefix && t)
                            blas_impl::gemm_run<B, T>(h, 'N', 'C', prefix, w, t, T(1),
                                                      a + std::size_t(tail + offset) * lda, lda,
                                                      tile, w, T(1), panel, prefix);
                        if (u == 'L' && prefix && t)
                            blas_impl::gemm_run<B, T>(h, 'C', 'N', w, prefix, t, T(1), tile, t,
                                                      a + tail + offset, lda, T(1), panel, w);
                        if (t && ((u == 'U' && h->myprow_ == row_owner) ||
                                  (u == 'L' && h->mypcol_ == col_owner))) {
                            using R = typename real_type<T>::type;
                            blas_impl::herk_run<B, T>(h, u, u == 'U' ? 'N' : 'C', w, t, R(1), tile,
                                                      u == 'U' ? w : t, R(1), diagonal, w);
                        }
                    });
                });
            }
            const auto scope = u == 'U' ? CommScope::Row : CommScope::Col;
            const int owner = u == 'U' ? col_owner : row_owner;
            commReduceSum<B>(h, scope, panel, panel, std::size_t(prefix) * w, owner);
            if ((u == 'U' && h->myprow_ == row_owner) ||
                (u == 'L' && h->mypcol_ == col_owner))
                commReduceSum<B>(h, scope, diagonal, diagonal, std::size_t(w) * w, owner);
            inverse_impl::local<B>(h, "ppotri output copy", [&] {
                if (coordinate == owner && prefix)
                    DDLA_CHECK(ddlaMemcpy2D(
                        h, inverse_impl::pointer(h, a, d, u == 'U' ? 0 : k, u == 'U' ? k : 0),
                        std::size_t(lda) * sizeof(T), panel,
                        std::size_t(u == 'U' ? prefix : w) * sizeof(T),
                        std::size_t(u == 'U' ? prefix : w) * sizeof(T), u == 'U' ? w : prefix));
                if (inverse_impl::owns_diagonal(h, d, k))
                    DDLA_CHECK(ddlaMemcpyTri(h, u, w, w,
                                             inverse_impl::pointer(h, a, d, k, k), lda, diagonal,
                                             w));
            });
            k += w;
        }
    } catch (...) {
        (void)ddlaSynchronize(h);
        throw;
    }
}
#define INST(B, T)                                                                                 \
    template void ppotri<B, T>(const DdlaHandle_t &, char, int, T *, const int *, int &)
DDLA_FOR_EACH_BACKEND_TYPE(INST)
#undef INST
} // namespace ddla
