#include "BLAS/blas_impl.h"
#include "blas_pointer_mode.h"
#include "check_agree.h"
#include "comm_traits.h"
#include "ddla_stream.h"
#include "instantiate.h"
#include "inverse_local.h"
#include "inversion_helpers.h"
#include "plan_util.h"
#include "ptrtri_impl.h"
#include "require_backend.h"
#include <algorithm>
#include <complex>
#include <ddla/ddla_vector.h>
#include <limits>
#include <type_traits>
#include <vector>

namespace ddla::ptrtri_impl
{
namespace
{
int column_group_width(const DdlaHandle_t &h, int n, const int *desc)
{
    const int ib = std::min(n, inverse_impl::block_width);
    int width = 1024;
    for (int row = 0; row < h->nprows_; ++row)
        width = std::min(width, std::max(ib, num_loc(n, desc[DDLA_MB_], row,
                                                   desc[DDLA_RSRC_], h->nprows_)));
    return width;
}

// The input is packed only on the current column owner. Entries belonging to
// that same process column go straight to the final panel; the other entries
// occupy a disjoint tail until they are broadcast to their target columns.
int input_panel_offset(const DdlaHandle_t &h, const int *desc, int first, int q,
                       int column_owner, int row_owner)
{
    int offset = 0;
    for (int p = first; p < q;) {
        const int width = inverse_impl::width(p, q, desc[DDLA_MB_]);
        if (indxg2p(p, desc[DDLA_NB_], desc[DDLA_CSRC_], h->npcols_) != column_owner &&
            indxg2p(p, desc[DDLA_MB_], desc[DDLA_RSRC_], h->nprows_) == row_owner)
            offset += width;
        p += width;
    }
    return offset;
}

template <DdlaBackend B, class F> void host_blas_scalars(const DdlaHandle_t &h, F &&f)
{
    (void)h;
#if DDLA_HAS_GPU
    if constexpr (B == DdlaBackend::GPU) {
        detail::blas_host_pointer_mode_scope mode(static_cast<gpublasHandle_t>(h->blasH));
        f();
    } else
#endif
        f();
}

// Short CPU products do not amortize the row reduction. A one-column GPU
// grid also gains no column parallelism from the grouped schedule.
template <DdlaBackend B, class T>
void short_column_product(const DdlaHandle_t &h, char u, char d, int begin, int end, int k,
                          int width, const T *a, const int *desc, T *column, int ldc,
                          T *panel, T *tile, const T *ones)
{
    const int nb = desc[DDLA_MB_];
    const int row_begin = num_loc(begin, nb, h->myprow_, desc[DDLA_RSRC_], h->nprows_);
    const bool owns_column =
        h->mypcol_ == indxg2p(k, nb, desc[DDLA_CSRC_], h->npcols_);
    for (int q = begin; q < end;) {
        const int t = inverse_impl::width(q, end, nb);
        const int first = u == 'U' ? begin : q, last = u == 'U' ? q + t : end;
        const int local_first =
            num_loc(first, nb, h->myprow_, desc[DDLA_RSRC_], h->nprows_);
        const int height =
            num_loc(last, nb, h->myprow_, desc[DDLA_RSRC_], h->nprows_) - local_first;
        inverse_impl::broadcast_operands<B, T>(h, a, desc, true, last - first, t, first, q,
                                               panel, q, k, t, width, tile);
        inverse_impl::local<B>(h, "ptrtri short owner-column product", [&] {
            if (height && h->myprow_ == indxg2p(q, nb, desc[DDLA_RSRC_], h->nprows_)) {
                const int local_q =
                    num_loc(q, nb, h->myprow_, desc[DDLA_RSRC_], h->nprows_) - local_first;
                DDLA_CHECK(ddlaMemsetTri(h, u == 'U' ? 'L' : 'U', t, t, panel + local_q,
                                         height, 0, false));
                if (d == 'U')
                    DDLA_CHECK(ddlaMemcpy2D(h, panel + local_q,
                                            (std::size_t(height) + 1) * sizeof(T), ones,
                                            sizeof(T), sizeof(T), t));
            }
            host_blas_scalars<B>(h, [&] {
                if (owns_column && height)
                    blas_impl::gemm_run<B, T>(h, 'N', 'N', height, width, t, T(-1), panel, height,
                                               tile, t, T(1), column + local_first - row_begin,
                                               ldc);
            });
        });
        q += t;
    }
}

template <DdlaBackend B, class T>
void column_product(const DdlaHandle_t &h, char u, char d, int begin, int end, int k, int width,
                    const T *a, const int *desc, T *column, int ldc, int rows, int ib,
                    int group_width, T *panel, T *tile, T *diagonal)
{
    const int nb = desc[DDLA_MB_], lda = desc[DDLA_LLD_];
    const int owner = indxg2p(k, nb, desc[DDLA_CSRC_], h->npcols_);
    const int row_begin = num_loc(begin, nb, h->myprow_, desc[DDLA_RSRC_], h->nprows_);
    // Tiny/empty local row partitions already own a 128-square buffer. The
    // diagonal product uses the other buffer, only when this rank owns rows.
    T *packed = rows >= ib ? panel : diagonal;
    T *local_diagonal = rows >= ib ? diagonal : panel;
    for (int first = begin; first < end;) {
        const int last = first + std::min(group_width, end - first);
        const int local_first = num_loc(first, nb, h->mypcol_, desc[DDLA_CSRC_], h->npcols_);
        const int local_last = num_loc(last, nb, h->mypcol_, desc[DDLA_CSRC_], h->npcols_);
        T *input = packed + std::size_t(local_last - local_first) * width;
        inverse_impl::local<B>(h, "ptrtri contraction panel packing", [&] {
            for (int q = first; q < last;) {
                const int t = inverse_impl::width(q, last, nb);
                if (h->myid == inverse_impl::diagonal_root(h, desc, q, k)) {
                    const int target = indxg2p(q, nb, desc[DDLA_CSRC_], h->npcols_);
                    const int offset = target == owner
                        ? num_loc(q, nb, h->mypcol_, desc[DDLA_CSRC_], h->npcols_) - local_first
                        : input_panel_offset(h, desc, first, q, owner, h->myprow_);
                    T *output = (target == owner ? packed : input) + std::size_t(offset) * width;
                    blas_impl::geam_run<B, T>(h, 'T', 'N', width, t, T(1),
                                               inverse_impl::pointer(h, a, desc, q, k), lda,
                                               T(0), nullptr, 1, output, width, h->stream);
                }
                q += t;
            }
        });
        for (int q = first; q < last;) {
            const int t = inverse_impl::width(q, last, nb);
            const int target = indxg2p(q, nb, desc[DDLA_CSRC_], h->npcols_);
            const int root = inverse_impl::diagonal_root(h, desc, q, k);
            T *buffer = tile;
            if (h->mypcol_ == target) {
                const int offset =
                    num_loc(q, nb, h->mypcol_, desc[DDLA_CSRC_], h->npcols_) - local_first;
                buffer = packed + std::size_t(offset) * width;
            } else if (h->myid == root) {
                const int offset = input_panel_offset(
                    h, desc, first, q, owner, indxg2p(q, nb, desc[DDLA_RSRC_], h->nprows_));
                buffer = input + std::size_t(offset) * width;
            }
            commBcast<B>(h, CommScope::Grid, buffer, std::size_t(t) * width, root);
            q += t;
        }
        inverse_impl::local<B>(h, "ptrtri stationary triangular product", [&] {
            host_blas_scalars<B>(h, [&] {
                auto rectangle = [&](int row, int height, int q_begin, int q_end) {
                    const int q_local =
                        num_loc(q_begin, nb, h->mypcol_, desc[DDLA_CSRC_], h->npcols_);
                    const int count =
                        num_loc(q_end, nb, h->mypcol_, desc[DDLA_CSRC_], h->npcols_) - q_local;
                    if (height && count) {
                        const int row_local =
                            num_loc(row, nb, h->myprow_, desc[DDLA_RSRC_], h->nprows_) - row_begin;
                        blas_impl::gemm_run<B, T>(
                            h, 'N', 'T', height, width, count, T(-1),
                            inverse_impl::pointer(h, a, desc, row, q_begin), lda,
                            packed + std::size_t(q_local - local_first) * width, width,
                            T(1), column + row_local, ldc);
                    }
                };
                const int far_begin = u == 'U' ? begin : last;
                const int far_end = u == 'U' ? first : end;
                const int far_rows =
                    num_loc(far_end, nb, h->myprow_, desc[DDLA_RSRC_], h->nprows_) -
                    num_loc(far_begin, nb, h->myprow_, desc[DDLA_RSRC_], h->nprows_);
                rectangle(far_begin, far_rows, first, last);
                for (int q = first; q < last;) {
                    const int t = inverse_impl::width(q, last, nb);
                    const int height =
                        num_loc(q + t, nb, h->myprow_, desc[DDLA_RSRC_], h->nprows_) -
                        num_loc(q, nb, h->myprow_, desc[DDLA_RSRC_], h->nprows_);
                    rectangle(q, height, u == 'U' ? q + t : first, u == 'U' ? last : q);
                    if (inverse_impl::owns_diagonal(h, desc, q)) {
                        const int q_local =
                            num_loc(q, nb, h->mypcol_, desc[DDLA_CSRC_], h->npcols_) - local_first;
                        const int row_local =
                            num_loc(q, nb, h->myprow_, desc[DDLA_RSRC_], h->nprows_) - row_begin;
                        blas_impl::geam_run<B, T>(h, 'T', 'N', t, width, T(1),
                                                   packed + std::size_t(q_local) * width, width,
                                                   T(0), nullptr, 1, local_diagonal, t, h->stream);
                        blas_impl::trmm_run<B, T>(h, 'L', u, 'N', d, t, width, T(-1),
                                                   inverse_impl::pointer(h, a, desc, q, q), lda,
                                                   local_diagonal, t);
                        blas_impl::geam_run<B, T>(h, 'N', 'N', t, width, T(1), local_diagonal, t,
                                                   T(1), column + row_local, ldc,
                                                   column + row_local, ldc);
                    }
                    q += t;
                }
            });
        });
        first = last;
    }
    if (h->npcols_ > 1) {
        const int count = num_loc(end, nb, h->myprow_, desc[DDLA_RSRC_], h->nprows_) - row_begin;
        commReduceSum<B>(h, CommScope::Row, column, column, std::size_t(count) * width, owner);
    }
}

template <class T>
void local_workspace(const DdlaHandle_t &h, char u, char d, int n, T *a, const int *desc,
                     std::size_t &bytes, std::size_t &host)
{
    bytes = host = 0;
    if (h->nprocs == 1) {
        inverse_impl::trtri_local_workspace_size<T>(h, u, d, n, a, desc[DDLA_LLD_], &bytes, &host);
        return;
    }
    for (int k = 0; k < n;) {
        const int w = inverse_impl::width(k, n, desc[DDLA_MB_]);
        if (inverse_impl::owns_diagonal(h, desc, k)) {
            std::size_t b = 0, hw = 0;
            inverse_impl::trtri_local_workspace_size<T>(
                h, u, d, w, inverse_impl::pointer(h, a, desc, k, k), desc[DDLA_LLD_], &b, &hw);
            bytes = std::max(bytes, b);
            host = std::max(host, hw);
        }
        k += w;
    }
}
} // namespace

template <DdlaBackend B, class T>
void ptrtri_check(const DdlaHandle_t &h, char u, char d, int n, T *a, const int *desc, int &info)
{
    detail::agree_check(h, "ptrtri", [&](detail::Agree &agree) {
        detail::require_backend<B>(h, "ptrtri");
        agree.mode("inverse operation", 1);
        agree.mode("inverse scalar bytes", sizeof(T));
        agree.mode("inverse component bytes", sizeof(typename real_type<T>::type));
        inverse_impl::check_descriptor(h, desc);
        u = blas_impl::upper(u);
        d = blas_impl::upper(d);
        if ((u != 'U' && u != 'L') || (d != 'N' && d != 'U') || n < 0 || n > desc[DDLA_M_] ||
            n > desc[DDLA_N_])
            throw std::invalid_argument("ptrtri: invalid flags or matrix order");
        if (h->communication_group_depth)
            throw std::invalid_argument("ptrtri: active communication group");
        const int rows = num_loc(n, desc[DDLA_MB_], h->myprow_, desc[DDLA_RSRC_], h->nprows_);
        const int cols = num_loc(n, desc[DDLA_NB_], h->mypcol_, desc[DDLA_CSRC_], h->npcols_);
        if (rows && cols && !a)
            throw std::invalid_argument("ptrtri: null local matrix");
        if (rows && cols &&
            std::size_t(cols - 1) * desc[DDLA_LLD_] + rows >
                std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(T))
            throw std::overflow_error("ptrtri: matrix address range exceeds capacity");
    });
    int sig[11] = {int(B), n, blas_impl::upper(u), blas_impl::upper(d)};
    detail::descriptor_signature(sig + 4, desc);
    detail::agree_signature(h, "ptrtri", sig);
    info = 0;
}

template <class T>
void ptrtri_workspace_size(const DdlaHandle_t &h, char u, char d, int n, T *a, const int *desc,
                           std::size_t *bytes, std::size_t *host)
{
    *bytes = *host = 0;
    if (!n)
        return;
    std::size_t native = 0, native_host = 0;
    local_workspace(h, u, d, n, a, desc, native, native_host);
    *bytes = detail::padded_bytes<int>(1) + detail::padded_bytes<char>(native);
    *host = detail::padded_bytes<char>(native_host);
    if (h->nprocs == 1)
        return;
    const int ib = std::min(n, inverse_impl::block_width);
    const int rows = num_loc(n, desc[DDLA_MB_], h->myprow_, desc[DDLA_RSRC_], h->nprows_);
    *bytes += 2 * detail::padded_bytes<T>(std::size_t(rows) * ib) +
              2 * detail::padded_bytes<T>(std::size_t(ib) * ib);
    *host += detail::padded_bytes<T>(n);
}

std::array<std::size_t, 2> ptrtri_staging_bytes(const DdlaHandle_t &h, char, char, int n,
                                                const int *desc, std::size_t size)
{
    if (h->backend != DdlaBackend::GPU || h->communication() != DdlaCommunication::HostStagedMPI ||
        !n || h->nprocs == 1)
        return {};
    const int ib = std::min(n, inverse_impl::block_width);
    const int rows = num_loc(n, desc[DDLA_MB_], h->myprow_, desc[DDLA_RSRC_], h->nprows_);
    return {std::max(std::size_t(rows) * ib, std::size_t(ib) * ib) * size, 0};
}

template <DdlaBackend B, class T>
void ptrtri_run(const DdlaHandle_t &h, char u, char d, int n, T *a, const int *desc, int &info,
                void *work, std::size_t bytes, void *host, std::size_t host_bytes,
                bool nonsingular_checked)
{
    info = 0;
    if (!n)
        return;
    char *bw = static_cast<char *>(work);
    int *device_info = detail::take<int>(bw, 1);
    if (h->nprocs == 1) {
        inverse_impl::trtri_local_run<B, T>(h, u, d, n, a, desc[DDLA_LLD_], device_info, bw,
                                            bytes - std::size_t(bw - static_cast<char *>(work)),
                                            host, host_bytes);
        DDLA_CHECK(ddlaMemcpy(h, &info, device_info, sizeof(int)));
        DDLA_CHECK(ddlaSynchronize(h));
        return;
    }
    const int ib = std::min(n, inverse_impl::block_width), nb = desc[DDLA_MB_],
              lda = desc[DDLA_LLD_];
    const int rows = num_loc(n, nb, h->myprow_, desc[DDLA_RSRC_], h->nprows_);
    T *column = detail::take<T>(bw, std::size_t(rows) * ib);
    T *panel = detail::take<T>(bw, std::size_t(rows) * ib);
    T *tile = detail::take<T>(bw, std::size_t(ib) * ib);
    T *diagonal = detail::take<T>(bw, std::size_t(ib) * ib);
    const std::size_t native_bytes = bytes - std::size_t(bw - static_cast<char *>(work));
    char *hw = static_cast<char *>(host);
    T *saved_diagonal = detail::take<T>(hw, n);
    const std::size_t native_host = host_bytes - std::size_t(hw - static_cast<char *>(host));
    const int group_width = column_group_width(h, n, desc);
    [[maybe_unused]] bool short_cpu_matrix = false;
    if constexpr (B == DdlaBackend::CPU)
        short_cpu_matrix = inverse_impl::short_cpu_matrix(h, n, nb);
    [[maybe_unused]] bool short_gpu_matrix = false;
    if constexpr (B == DdlaBackend::GPU) {
        // Short one-column grids use the owner schedule before grouped
        // contraction amortizes its overhead. More process rows keep grouping.
        constexpr int max_tiles = std::is_same_v<T, std::complex<double>> ? 24 : 16;
        short_gpu_matrix = h->npcols_ == 1 && h->nprows_ <= 2 &&
                           inverse_impl::within_tile_limit(0, n, nb, max_tiles);
    }
    try {
        if (d == 'N' && !nonsingular_checked) {
            info = inverse_impl::first_zero_diagonal<B, T>(h, n, a, desc, saved_diagonal);
            if (info)
                return;
        }
        if constexpr (B == DdlaBackend::CPU)
            if (d == 'U')
                std::fill(saved_diagonal, saved_diagonal + ib, T(1));
        if constexpr (B == DdlaBackend::GPU)
            if (d == 'U' && h->npcols_ == 1)
                std::fill(saved_diagonal, saved_diagonal + ib, T(1));
        int next = u == 'U' ? 0 : n;
        while (u == 'U' ? next < n : next > 0) {
            const int k = u == 'U' ? next : inverse_impl::backward_start(next, nb);
            const int w = u == 'U' ? inverse_impl::width(k, n, nb) : next - k;
            const int begin = u == 'U' ? 0 : k + w, end = u == 'U' ? k : n;
            const int row_begin = num_loc(begin, nb, h->myprow_, desc[DDLA_RSRC_], h->nprows_);
            const int row_end = num_loc(end, nb, h->myprow_, desc[DDLA_RSRC_], h->nprows_);
            const int count = row_end - row_begin;
            const int ldc = std::max(1, count);
            const bool owns_column = h->mypcol_ == indxg2p(k, nb, desc[DDLA_CSRC_], h->npcols_);
            inverse_impl::local<B>(h, "ptrtri inverse column reset", [&] {
                if (count)
                    DDLA_CHECK(ddlaMemset(h, column, 0, std::size_t(ldc) * w * sizeof(T)));
            });
            auto grouped_product = [&] {
                column_product<B, T>(h, u, d, begin, end, k, w, a, desc, column, ldc, rows, ib,
                                       group_width, panel, tile, diagonal);
            };
            if constexpr (B == DdlaBackend::CPU) {
                if (short_cpu_matrix || inverse_impl::within_tile_limit(begin, end, nb))
                    short_column_product<B, T>(h, u, d, begin, end, k, w, a, desc, column, ldc,
                                                 panel, tile, saved_diagonal);
                else
                    grouped_product();
            } else {
                if (h->npcols_ == 1 &&
                    (short_gpu_matrix || inverse_impl::within_tile_limit(begin, end, nb)))
                    short_column_product<B, T>(h, u, d, begin, end, k, w, a, desc, column, ldc,
                                                 panel, tile, saved_diagonal);
                else
                    grouped_product();
            }
            inverse_impl::broadcast_tile<B, T>(h, a, desc, k, k, w, w, diagonal);
            inverse_impl::local<B>(h, "ptrtri diagonal solve and inverse", [&] {
                auto apply = [&] {
                    if (owns_column && count)
                        blas_impl::trsm_run<B, T>(h, 'R', u, 'N', d, count, w, T(1), diagonal, w,
                                                  column, ldc);
                };
#if DDLA_HAS_GPU
                if constexpr (B == DdlaBackend::GPU) {
                    detail::blas_host_pointer_mode_scope mode(
                        static_cast<gpublasHandle_t>(h->blasH));
                    apply();
                } else
#endif
                    apply();
                if (owns_column && count)
                    DDLA_CHECK(ddlaMemcpy2D(h, inverse_impl::pointer(h, a, desc, begin, k),
                                            std::size_t(lda) * sizeof(T), column,
                                            std::size_t(ldc) * sizeof(T),
                                            std::size_t(count) * sizeof(T), w));
                if (inverse_impl::owns_diagonal(h, desc, k))
                    inverse_impl::trtri_local_run<B, T>(
                        h, u, d, w, inverse_impl::pointer(h, a, desc, k, k), lda, device_info, bw,
                        native_bytes, hw, native_host);
            });
            int diagonal_info = 0;
            inverse_impl::local<B>(h, "ptrtri diagonal status", [&] {
                if (inverse_impl::owns_diagonal(h, desc, k))
                    DDLA_CHECK(ddlaMemcpy(h, &diagonal_info, device_info, sizeof(int)));
            });
            MPI_CHECK(MPI_Bcast(&diagonal_info, 1, MPI_INT,
                                inverse_impl::diagonal_root(h, desc, k, k), h->comm));
            if (diagonal_info) {
                info = diagonal_info > 0 ? k + diagonal_info : diagonal_info;
                return;
            }
            next = u == 'U' ? k + w : k;
        }
    } catch (...) {
        (void)ddlaSynchronize(h);
        throw;
    }
}
} // namespace ddla::ptrtri_impl

namespace ddla
{
template <DdlaBackend B, class T>
void ptrtri(const DdlaHandle_t &h, char u, char d, int n, T *a, const int *desc, int &info)
{
    u = blas_impl::upper(u);
    d = blas_impl::upper(d);
    ptrtri_impl::ptrtri_check<B, T>(h, u, d, n, a, desc, info);
    if (!n)
        return;
    std::size_t bytes = 0, host_bytes = 0;
    vector<char> work(h);
    std::vector<char> host;
    detail::agree_local(h, "ptrtri workspace preparation", [&] {
        ptrtri_impl::ptrtri_workspace_size<T>(h, u, d, n, a, desc, &bytes, &host_bytes);
        work.resize(bytes);
        host.resize(host_bytes);
        const auto staging = ptrtri_impl::ptrtri_staging_bytes(h, u, d, n, desc, sizeof(T));
        if constexpr (B == DdlaBackend::GPU)
            h->host_buffers<std::byte>(staging[0], staging[1]);
    });
    ptrtri_impl::ptrtri_run<B, T>(h, u, d, n, a, desc, info, work.data(), bytes, host.data(),
                                  host_bytes);
}
#define INST(B, T)                                                                                 \
    template void ptrtri<B, T>(const DdlaHandle_t &, char, char, int, T *, const int *, int &);    \
    template void ptrtri_impl::ptrtri_check<B, T>(const DdlaHandle_t &, char, char, int, T *,      \
                                                  const int *, int &);                             \
    template void ptrtri_impl::ptrtri_run<B, T>(const DdlaHandle_t &, char, char, int, T *,        \
                                                const int *, int &, void *, std::size_t, void *,   \
                                                std::size_t, bool)
DDLA_FOR_EACH_BACKEND_TYPE(INST)
#undef INST
#define QUERY(T)                                                                                   \
    template void ptrtri_impl::ptrtri_workspace_size<T>(                                           \
        const DdlaHandle_t &, char, char, int, T *, const int *, std::size_t *, std::size_t *)
DDLA_FOR_EACH_TYPE(QUERY)
#undef QUERY
} // namespace ddla
