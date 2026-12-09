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
#include <ddla/ddla_vector.h>
#include <limits>
#include <vector>

namespace ddla::ptrtri_impl
{
namespace
{
struct Block
{
    int first, last;

    int width() const { return last - first; }
};

Block next_block(char uplo, int next, int n, int nb)
{
    if (uplo == 'U')
        return {next, next + inverse_impl::width(next, n, nb)};
    return {inverse_impl::backward_start(next, nb), next};
}

struct Distribution
{
    const DdlaHandle_t &h;
    const int *desc;
    const int n, nb, ld, rows, cols;

    Distribution(const DdlaHandle_t &handle, int order, const int *d)
        : h(handle), desc(d), n(order), nb(d[DDLA_MB_]), ld(d[DDLA_LLD_]),
          rows(row_prefix(n)), cols(col_prefix(n, h->mypcol_))
    {
    }

    int row_prefix(int end) const
    {
        return num_loc(end, nb, h->myprow_, desc[DDLA_RSRC_], h->nprows_);
    }

    int col_prefix(int end, int col) const
    {
        return num_loc(end, nb, col, desc[DDLA_CSRC_], h->npcols_);
    }

    int pending_width(int first, int last) const
    {
        int width = 0;
        for (int col = 0; col < h->npcols_; ++col)
            width = std::max(width, col_prefix(last, col) - col_prefix(first, col));
        return width;
    }
};

struct Panels
{
    const int width, row_batch;
    const std::size_t solved_count, pending_count;

    explicit Panels(const Distribution &dist)
        : width(std::min({dist.n, dist.nb, inverse_impl::block_width})),
          row_batch(batch_width(dist, width)),
          solved_count(dist.h->npcols_ == 1 ? 0 : std::size_t(dist.rows) * width),
          pending_count(std::size_t(std::min(dist.cols, row_batch)) * width)
    {
    }

private:
    static int batch_width(const Distribution &dist, int width)
    {
        // The last process row in block-cyclic order has the fewest rows.
        // Use one batch size across the grid so all ranks agree on each update.
        const int source = dist.desc[DDLA_RSRC_];
        const int last = source == 0 ? dist.h->nprows_ - 1 : source - 1;
        const int rows = num_loc(dist.n, dist.nb, last, source, dist.h->nprows_);
        // A one-column grid reads the solved column directly from the matrix.
        if (dist.h->npcols_ == 1)
            return int(std::min<long long>(dist.n, 2LL * rows + width));
        return std::max(rows, width);
    }
};

template <DdlaBackend B, class F> void host_blas(const DdlaHandle_t &h, F &&f)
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

template <class T>
void local_workspace(const DdlaHandle_t &h, char u, char d, int n, T *a, const int *desc,
                     std::size_t &bytes, std::size_t &host)
{
    bytes = host = 0;
    if (h->nprocs == 1) {
        inverse_impl::trtri_local_workspace_size<T>(h, u, d, n, a, desc[DDLA_LLD_], &bytes, &host);
        return;
    }

    for (int next = u == 'U' ? 0 : n; u == 'U' ? next < n : next > 0;) {
        const auto block = next_block(u, next, n, desc[DDLA_MB_]);
        if (inverse_impl::owns_diagonal(h, desc, block.first)) {
            std::size_t b = 0, hw = 0;
            inverse_impl::trtri_local_workspace_size<T>(
                h, u, d, block.width(), inverse_impl::pointer(h, a, desc, block.first, block.first),
                desc[DDLA_LLD_], &b, &hw);
            bytes = std::max(bytes, b);
            host = std::max(host, hw);
        }
        next = u == 'U' ? block.last : block.first;
    }
}

template <DdlaBackend B, class T> class TriangularInverse
{
public:
    TriangularInverse(const Distribution &dist, const Panels &panels, char u, char d, T *a,
                      int *info, char *work, std::size_t bytes, void *host, std::size_t host_bytes)
        : dist_(dist), panels_(panels), uplo_(u), diag_(d), a_(a), device_info_(info),
          native_host_(host), native_host_bytes_(host_bytes)
    {
        char *cursor = work;
        diagonal_ = detail::take<T>(cursor, std::size_t(panels_.width) * panels_.width);
        solved_ = detail::take<T>(cursor, panels_.solved_count);
        pending_ = detail::take<T>(cursor, panels_.pending_count);
        native_ = cursor;
        native_bytes_ = bytes - std::size_t(cursor - work);
    }

    int run(bool nonsingular_checked)
    {
        if (diag_ == 'N') {
            auto *scan = static_cast<T *>(native_host_);
            const auto scan_bytes = detail::padded_bytes<T>(dist_.n);
            native_host_ = static_cast<char *>(native_host_) + scan_bytes;
            native_host_bytes_ -= scan_bytes;
            if (!nonsingular_checked) {
                const int status = inverse_impl::first_zero_diagonal<B>(
                    dist_.h, dist_.n, a_, dist_.desc, scan);
                if (status)
                    return status;
            }
        }

        const bool upper = uplo_ == 'U';
        for (int next = upper ? 0 : dist_.n; upper ? next < dist_.n : next > 0;) {
            const auto block = next_block(uplo_, next, dist_.n, dist_.nb);
            const auto column = describe_column(block);
            const int status = finish_column(column);
            if (status)
                return status > 0 ? block.first + status : status;
            if (column.pending_max)
                update_pending_columns(column);
            next = upper ? block.last : block.first;
        }
        return 0;
    }

private:
    struct Column
    {
        int width, owner_row, owner_col;
        bool on_row, on_col, has_previous;
        int local_row, local_col, first_row, solved_rows, previous_offset, previous_rows;
        int pending_col, pending_cols, pending_max;
    };

    Column describe_column(Block block) const
    {
        const auto &h = dist_.h;
        const bool upper = uplo_ == 'U';
        const int owner_row = indxg2p(block.first, dist_.nb, dist_.desc[DDLA_RSRC_], h->nprows_);
        const int owner_col = indxg2p(block.first, dist_.nb, dist_.desc[DDLA_CSRC_], h->npcols_);
        const int local_row = dist_.row_prefix(block.first);
        const int local_end = dist_.row_prefix(block.last);
        const int pending_begin = upper ? block.last : 0;
        const int pending_end = upper ? dist_.n : block.first;
        const int pending_col = dist_.col_prefix(pending_begin, h->mypcol_);
        return {block.width(), owner_row, owner_col, h->myprow_ == owner_row && local_end > local_row,
                h->mypcol_ == owner_col, upper ? block.first != 0 : block.last != dist_.n,
                local_row, dist_.col_prefix(block.first, h->mypcol_), upper ? 0 : local_row,
                upper ? local_end : dist_.rows - local_row, upper ? 0 : local_end - local_row,
                upper ? local_row : dist_.rows - local_end, pending_col,
                dist_.col_prefix(pending_end, h->mypcol_) - pending_col,
                dist_.pending_width(pending_begin, pending_end)};
    }

    T *entry(int row, int col) const
    {
        return a_ + row + std::size_t(col) * dist_.ld;
    }

    void copy_panel(T *dst, int ldd, const T *src, int lds, int rows, int cols) const
    {
        DDLA_CHECK(ddlaMemcpy2D(dist_.h, dst, std::size_t(ldd) * sizeof(T), src,
                                std::size_t(lds) * sizeof(T), std::size_t(rows) * sizeof(T), cols));
    }

    void pack_triangle(T *dst, int ldd, const T *src, int w) const
    {
        // The opposite triangle and an implicit unit diagonal may be uninitialized.
        DDLA_CHECK(ddlaMemsetTri(dist_.h, uplo_ == 'U' ? 'L' : 'U', w, w, dst, ldd, 0));
        DDLA_CHECK(ddlaMemcpyTri(dist_.h, uplo_, w, w, dst, ldd, src, dist_.ld, diag_ == 'N'));
    }

    int batch(const Column &c, int offset) const
    {
        return std::max(0, std::min(panels_.row_batch, c.pending_cols - offset));
    }

    void pack_pending_row(const Column &c, int offset) const
    {
        const int cols = batch(c, offset);
        if (c.on_row && cols)
            copy_panel(pending_, c.width, entry(c.local_row, c.pending_col + offset),
                       dist_.ld, c.width, cols);
    }

    int finish_column(const Column &c) const
    {
        const auto &h = dist_.h;
        inverse_impl::local<B>(h, "ptrtri pack diagonal and pending row", [&] {
            if (c.has_previous && c.on_row && c.on_col)
                pack_triangle(diagonal_, c.width, entry(c.local_row, c.local_col), c.width);
            pack_pending_row(c, 0);
        });
        if (c.has_previous && c.on_col)
            commBcast<B>(h, CommScope::Col, diagonal_, std::size_t(c.width) * c.width, c.owner_row);

        int status = 0;
        inverse_impl::local<B>(h, "ptrtri finish inverse column", [&] {
            if (c.on_col && c.previous_rows) {
                host_blas<B>(h, [&] {
                    blas_impl::trsm_run<B, T>(
                        h, 'R', uplo_, 'N', diag_, c.previous_rows, c.width, T(1), diagonal_,
                        c.width, entry(c.first_row + c.previous_offset, c.local_col), dist_.ld);
                });
            }
            if (c.on_row && c.on_col) {
                inverse_impl::trtri_local_run<B, T>(
                    h, uplo_, diag_, c.width, entry(c.local_row, c.local_col), dist_.ld,
                    device_info_, native_, native_bytes_, native_host_, native_host_bytes_);
                DDLA_CHECK(ddlaMemcpy(h, &status, device_info_, sizeof(status)));
            }
            if (h->npcols_ > 1 && c.on_col && c.pending_max) {
                if (c.previous_rows)
                    copy_panel(solved_ + c.previous_offset, c.solved_rows,
                               entry(c.first_row + c.previous_offset, c.local_col), dist_.ld,
                               c.previous_rows, c.width);
                if (c.on_row)
                    pack_triangle(solved_ + (c.local_row - c.first_row), c.solved_rows,
                                  entry(c.local_row, c.local_col), c.width);
            }
        });
        MPI_CHECK(MPI_Bcast(&status, 1, MPI_INT, h->rc_to_rank(c.owner_row, c.owner_col), h->comm));
        return status;
    }

    void update_pending_columns(const Column &c) const
    {
        const auto &h = dist_.h;
        const bool local_column = h->npcols_ == 1;
        if (!local_column && c.solved_rows)
            commBcast<B>(h, CommScope::Row, solved_, std::size_t(c.solved_rows) * c.width,
                         c.owner_col);
        for (int offset = 0; offset < c.pending_max;) {
            const int cols = batch(c, offset);
            const int next = offset + std::min(panels_.row_batch, c.pending_max - offset);
            if (cols)
                commBcast<B>(h, CommScope::Col, pending_, std::size_t(c.width) * cols, c.owner_row);
            inverse_impl::local<B>(h, "ptrtri update pending columns", [&] {
                if (cols && c.solved_rows) {
                    const T *column = local_column ? entry(c.first_row, c.local_col) : solved_;
                    const int ldc = local_column ? dist_.ld : c.solved_rows;
                    const int j = c.pending_col + offset;
                    host_blas<B>(h, [&] {
                        // Accumulate into existing right-hand sides. The current
                        // block row still holds its original entries until now.
                        if (c.previous_rows)
                            blas_impl::gemm_run<B, T>(
                                h, 'N', 'N', c.previous_rows, cols, c.width, T(-1),
                                column + c.previous_offset, ldc, pending_, c.width, T(1),
                                entry(c.first_row + c.previous_offset, j), dist_.ld);
                        if (c.on_row) {
                            blas_impl::trmm_run<B, T>(
                                h, 'L', uplo_, 'N', diag_, c.width, cols, T(-1),
                                column + (c.local_row - c.first_row), ldc, pending_, c.width);
                            copy_panel(entry(c.local_row, j), dist_.ld, pending_, c.width,
                                       c.width, cols);
                        }
                    });
                }
                if (next < c.pending_max)
                    pack_pending_row(c, next);
            });
            offset = next;
        }
    }

    const Distribution &dist_;
    const Panels &panels_;
    const char uplo_, diag_;
    T *const a_;
    int *const device_info_;
    void *native_host_;
    std::size_t native_host_bytes_;
    T *diagonal_, *solved_, *pending_;
    void *native_;
    std::size_t native_bytes_;
};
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
    const Distribution dist(h, n, desc);
    const Panels panels(dist);
    *bytes += detail::padded_bytes<T>(std::size_t(panels.width) * panels.width) +
              detail::padded_bytes<T>(panels.solved_count) +
              detail::padded_bytes<T>(panels.pending_count);
    if (d == 'N')
        *host += detail::padded_bytes<T>(n);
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
    const Distribution dist(h, n, desc);
    const Panels panels(dist);
    try {
        TriangularInverse<B, T> inverse(
            dist, panels, u, d, a, device_info, bw,
            bytes - std::size_t(bw - static_cast<char *>(work)), host, host_bytes);
        info = inverse.run(nonsingular_checked);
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
