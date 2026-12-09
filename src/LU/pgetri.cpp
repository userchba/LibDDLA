#include "PBLAS/pgeadd_impl.h"
#include "PBLAS/pgemm_impl.h"
#include "PBLAS/plapiv_impl.h"
#include "PBLAS/ptrtri_impl.h"
#include "blas_pointer_mode.h"
#include "instantiate.h"
#include "inversion_helpers.h"
#include "pgetri_impl.h"
#include "plan_util.h"
#include "require_backend.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <complex>
#include <cstddef>
#include <ddla/ddla_vector.h>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace ddla::getri_impl
{
namespace
{

const char *routine(Pivoting pivoting)
{
    return pivoting == Pivoting::None    ? "pgetri_nopiv"
           : pivoting == Pivoting::Block ? "pgetri_bpiv"
                                         : "pgetri";
}

// Match PGEMM's CPU policy: serial panel copies must not wake another
// OpenMP team while the threaded BLAS team is waiting for its next GEMM.
template <DdlaBackend B> class SerialPanelCopies
{
    DdlaHandle_t handle_;
    int saved_;
public:
    explicit SerialPanelCopies(const DdlaHandle_t &h) : handle_(h), saved_(h->host_threads)
    {
        if constexpr (B == DdlaBackend::CPU)
            handle_->host_threads = 1;
    }
    ~SerialPanelCopies()
    {
        if constexpr (B == DdlaBackend::CPU)
            handle_->host_threads = saved_;
    }
    SerialPanelCopies(const SerialPanelCopies &) = delete;
    SerialPanelCopies &operator=(const SerialPanelCopies &) = delete;
};

struct Strip
{
    int first, width, block_end, owner_row, owner_col;
    int saved[DDLA_DLEN_], lower[DDLA_DLEN_], transposed[DDLA_DLEN_];
    std::size_t partial_count = 0, panel_count = 0;
    std::size_t add_bytes = 0, add_host = 0;
};

Strip describe_strip(const DdlaHandle_t &h, int n, const int *d, int end)
{
    Strip s{};
    const int nb = d[DDLA_MB_];
    s.first = inverse_impl::backward_start(end, nb);
    s.width = end - s.first;
    s.block_end = int(std::min<long long>(n, (1LL + s.first / nb) * nb));
    s.owner_row = indxg2p(s.first, nb, d[DDLA_RSRC_], h->nprows_);
    s.owner_col = indxg2p(s.first, nb, d[DDLA_CSRC_], h->npcols_);
    const int rows = num_loc(n, nb, h->myprow_, d[DDLA_RSRC_], h->nprows_);
    pblas::describe(s.saved, h, n, s.width, nb, nb, d[DDLA_RSRC_], s.owner_col, std::max(1, rows));
    if (s.block_end < n)
    {
        inverse_impl::aligned_view(h, s.saved, s.block_end, 0, n - s.block_end, s.width, s.lower);
        const int far_column = indxg2p(s.block_end, nb, d[DDLA_CSRC_], h->npcols_);
        pblas::describe(s.transposed, h, s.width, n - s.block_end, nb, nb,
                        s.owner_row, far_column, s.width);
        s.partial_count = std::size_t(rows) * s.width;
        s.panel_count = std::size_t(num_loc(n - s.block_end, nb, h->mypcol_, far_column,
                                           h->npcols_)) * s.width;
    }
    return s;
}

struct Workspace
{
    std::size_t saved_count = 0, kernel_bytes = 0, kernel_host = 0;
    std::size_t pivot_count = 0, pivot_block = 0;
    std::vector<Strip> strips;
    bool short_update = false;
};

void update_descriptors(const DdlaHandle_t &h, int n, const int *d, const Strip &s,
                        int *right, int *current)
{
    inverse_impl::aligned_view(h, d, 0, s.block_end, n, n - s.block_end, right);
    pblas::describe(current, h, n, s.width, d[DDLA_MB_], d[DDLA_NB_], d[DDLA_RSRC_],
                    s.owner_col, d[DDLA_LLD_]);
}

template <class T>
Workspace workspace_size(const DdlaHandle_t &h, Pivoting pivoting, int n, T *a, const int *d)
{
    Workspace work;
    std::size_t triangular_bytes = 0, triangular_host = 0;
    ptrtri_impl::ptrtri_workspace_size<T>(h, 'U', 'N', n, a, d, &triangular_bytes,
                                          &triangular_host);
    work.kernel_bytes = triangular_bytes;
    work.kernel_host = triangular_host;
    if (n == 0)
        return work;
    const int nb = d[DDLA_MB_];
    // Use the same whole-matrix CPU policy as PTRTRI and PPOTRI.
    work.short_update = inverse_impl::short_cpu_matrix(h, n, nb);
    const int rows = num_loc(n, nb, h->myprow_, d[DDLA_RSRC_], h->nprows_);
    if (pivoting != Pivoting::None)
        work.kernel_host = std::max(work.kernel_host, detail::padded_bytes<T>(n));
    for (int end = n; end > 0;)
    {
        auto s = describe_strip(h, n, d, end);
        const auto partial_bytes = s.block_end < n && h->nprocs > 1 && !work.short_update
            ? detail::padded_bytes<T>(s.partial_count) : 0;
        if (h->mypcol_ == s.owner_col)
        {
            work.saved_count = std::max(work.saved_count, std::size_t(rows) * s.width);
            const auto finish_bytes = partial_bytes +
                detail::padded_bytes<T>(std::size_t(s.width) * s.width) +
                detail::padded_bytes<T>(std::size_t(s.block_end - end) * s.width);
            work.kernel_bytes = std::max(work.kernel_bytes, finish_bytes);
            if (h->backend == DdlaBackend::GPU && h->myprow_ != s.owner_row)
            {
                const int first = num_loc(s.first, nb, h->myprow_, d[DDLA_RSRC_], h->nprows_);
                work.kernel_bytes = std::max(work.kernel_bytes,
                    detail::padded_bytes<T>(std::size_t(rows - first) * s.width));
            }
        }
        if (s.block_end < n && h->nprocs > 1)
        {
            if (work.short_update)
            {
                int right[DDLA_DLEN_], current[DDLA_DLEN_];
                update_descriptors(h, n, d, s, right, current);
                std::size_t bytes = 0, host = 0;
                pgemm_impl::pgemm_workspace_size<T>(
                    h, pgemm_impl::Algorithm::BC, inverse_impl::block_width, false,
                    'N', 'N', n, s.width, n - s.block_end, true, right, s.lower, current,
                    &bytes, &host);
                work.kernel_bytes = std::max(work.kernel_bytes, bytes);
                work.kernel_host = std::max(work.kernel_host, host);
            }
            else
            {
                pgeadd_impl::pgeadd_workspace_size<T>(h, 'T', 'N', true, false, s.width,
                    n - s.block_end, s.transposed, &s.add_bytes, &s.add_host,
                    s.lower, s.transposed);
                const auto bytes = partial_bytes +
                                   detail::padded_bytes<T>(s.panel_count) + s.add_bytes;
                work.kernel_bytes = std::max(work.kernel_bytes, bytes);
                work.kernel_host = std::max(work.kernel_host, s.add_host);
            }
        }
        work.strips.push_back(s);
        end = s.first;
    }
    if (pivoting != Pivoting::None && n > 1)
    {
        work.pivot_count = h->npcols_ == 1 ? std::size_t(n - 1)
            : std::size_t(num_loc(n - 1, nb, h->myprow_, d[DDLA_RSRC_], h->nprows_));
        work.pivot_block = std::min(n - 1, nb);
        work.kernel_host = std::max(work.kernel_host, detail::padded_bytes<int>(work.pivot_block));
        std::size_t swaps = 0;
        plapiv_impl::plapiv_workspace_size<T>(h, n, d, &swaps);
        work.kernel_bytes = std::max(work.kernel_bytes, swaps);
    }
    return work;
}

template <DdlaBackend B, class T>
void check(const DdlaHandle_t &h, Pivoting pivoting, int n, const T *a, const int *d,
           const int *pivots)
{
    using R = typename real_type<T>::type;
    const char *name = routine(pivoting);
    detail::agree_check(
        h, name,
        [&](detail::Agree &agree)
        {
            agree.mode("inverse operation", 3 + int(pivoting));
            agree.mode("inverse scalar bytes", int(sizeof(T)));
            agree.mode("inverse component bytes", int(sizeof(R)));
            detail::require_backend<B>(h, name);
            if (!h->initialized || h->comm == MPI_COMM_NULL || h->nprocs < 1 ||
                h->communication_group_depth)
                throw std::invalid_argument(
                    "pgetri: unconfigured handle or active communication group");
            inverse_impl::check_descriptor(h, d);
            if (n < 0 || n > d[DDLA_M_] || n > d[DDLA_N_])
                throw std::invalid_argument("pgetri: order exceeds the factor descriptor");
            const int nb = d[DDLA_MB_];
            const int rows = num_loc(n, nb, h->myprow_, d[DDLA_RSRC_], h->nprows_);
            const int columns = num_loc(n, nb, h->mypcol_, d[DDLA_CSRC_], h->npcols_);
            if (rows && columns && !a)
                throw std::invalid_argument("pgetri: null locally owned factor");
            if (rows && columns)
            {
                const auto last = std::size_t(columns - 1) * d[DDLA_LLD_] + rows;
                if (last > std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(T))
                    throw std::overflow_error(
                        "pgetri: local factor range exceeds pointer capacity");
            }
            if (pivoting != Pivoting::None && n > 1)
            {
                bool needs_pivots = false;
                if (pivoting == Pivoting::Partial)
                    needs_pivots = num_loc(n - 1, nb, h->myprow_, d[DDLA_RSRC_], h->nprows_) > 0;
                else
                {
                    for (int start = 0; start < n - 1;)
                    {
                        if (inverse_impl::owns_diagonal(h, d, start))
                            needs_pivots = true;
                        start += std::min(nb, n - 1 - start);
                    }
                }
                if (needs_pivots && !pivots)
                    throw std::invalid_argument("pgetri: null locally owned pivot vector");
            }
        });
    int signature[11] = {int(B), int(pivoting), n, int(sizeof(T))};
    detail::descriptor_signature(signature + 4, d);
    detail::agree_signature(h, name, signature);
}

template <DdlaBackend B>
void collect_pivots(const DdlaHandle_t &h, Pivoting pivoting, int n, const int *d, const int *input,
                    int *local, int *block)
{
    if (pivoting == Pivoting::None || n <= 1)
        return;
    const int nb = d[DDLA_MB_];
    // Read the authoritative diagonal-block owner for either pivot layout.
    for (int first = 0; first < n - 1;)
    {
        const int count = std::min(nb, n - 1 - first);
        const int root = inverse_impl::diagonal_root(h, d, first, first);
        inverse_impl::local<B>(h, "pgetri pivot metadata copy",
                               [&]
                               {
                                   if (h->myid == root)
                                   {
                                       const int offset = num_loc(first, nb, h->myprow_,
                                                                  d[DDLA_RSRC_], h->nprows_);
                                       DDLA_CHECK(ddlaMemcpy(h, block, input + offset,
                                                             std::size_t(count) * sizeof(int)));
                                   }
                               });
        commBcast<DdlaBackend::CPU>(h, CommScope::Grid, block, std::size_t(count), root);
        for (int i = 0; i < count; ++i)
        {
            const long long target =
                pivoting == Pivoting::Block ? 1LL * first + block[i] : block[i];
            const int limit = pivoting == Pivoting::Block ? first + std::min(nb, n - first) : n;
            if (target < first + i + 1 || target > limit)
                throw std::invalid_argument("pgetri: pivot outside its factorization range");
            const int global = first + i;
            if (h->npcols_ == 1)
                local[global] = static_cast<int>(target);
            else if (indxg2p(global, nb, d[DDLA_RSRC_], h->nprows_) == h->myprow_)
            {
                const int offset = indxg2l(global, nb, h->nprows_);
                local[offset] = static_cast<int>(target);
            }
        }
        first += count;
    }
}

template <DdlaBackend B, class T>
void save_lower_strip(const DdlaHandle_t &h, int n, T *a, const int *d, const Strip &s, T *saved,
                      T *zero)
{
    const int nb = d[DDLA_MB_];
    const int rows = num_loc(n, nb, h->myprow_, d[DDLA_RSRC_], h->nprows_);
    inverse_impl::local<B>(
        h, "pgetri lower factor snapshot",
        [&]
        {
            if (h->mypcol_ != s.owner_col || rows == 0)
                return;
            const int column = num_loc(s.first, nb, h->mypcol_, d[DDLA_CSRC_], h->npcols_);
            DDLA_CHECK(ddlaMemcpy2D(
                h, saved, std::size_t(rows) * sizeof(T), a + std::size_t(column) * d[DDLA_LLD_],
                std::size_t(d[DDLA_LLD_]) * sizeof(T), std::size_t(rows) * sizeof(T), s.width));
            if constexpr (B == DdlaBackend::GPU)
            {
                const int first = num_loc(s.first, nb, h->myprow_, d[DDLA_RSRC_], h->nprows_);
                const int below = rows - first;
                if (!below)
                    return;
                T *output = a + first + std::size_t(column) * d[DDLA_LLD_];
                if (h->myprow_ == s.owner_row)
                    DDLA_CHECK(ddlaMemsetTri(h, 'L', below, s.width, output, d[DDLA_LLD_],
                                             0, false));
                else
                {
                    // This process row owns none of the diagonal block: the
                    // selected suffix is a full rectangle, not a staircase.
                    DDLA_CHECK(ddlaMemset(h, zero, 0, std::size_t(below) * s.width * sizeof(T)));
                    DDLA_CHECK(ddlaMemcpy2D(h, output, std::size_t(d[DDLA_LLD_]) * sizeof(T),
                        zero, std::size_t(below) * sizeof(T), std::size_t(below) * sizeof(T),
                        s.width));
                }
            }
            else
            {
                for (int j = 0; j < s.width; ++j)
                {
                    const int first = num_loc(s.first + j + 1, nb, h->myprow_,
                                               d[DDLA_RSRC_], h->nprows_);
                    if (first == rows)
                        continue;
                    T *source = a + first + std::size_t(column + j) * d[DDLA_LLD_];
                    DDLA_CHECK(ddlaMemset(h, source, 0, std::size_t(rows - first) * sizeof(T)));
                }
            }
        });
}

template <DdlaBackend B, class T>
T *compute_far_update(const DdlaHandle_t &h, int n, T *a, const int *d, const Strip &s,
                      bool short_update, const T *saved, void *kernel, std::size_t kernel_bytes,
                      void *host, std::size_t host_bytes)
{
    if (s.block_end == n)
        return nullptr;
    const int rows = num_loc(n, d[DDLA_MB_], h->myprow_, d[DDLA_RSRC_], h->nprows_);
    const T *right = inverse_impl::pointer(h, a, d, 0, s.block_end);
    const T *lower = inverse_impl::pointer(h, saved, s.saved, s.block_end, 0);
    if (h->nprocs == 1)
    {
        blas_impl::gemm_run<B, T>(h, 'N', 'N', n, s.width, n - s.block_end, T(-1),
            right, d[DDLA_LLD_], lower, s.saved[DDLA_LLD_], T(1),
            inverse_impl::pointer(h, a, d, 0, s.first), d[DDLA_LLD_]);
        return nullptr;
    }
    SerialPanelCopies<B> serial_copies(h);
    if constexpr (B == DdlaBackend::CPU)
    {
        if (short_update)
        {
            int right_descriptor[DDLA_DLEN_], current_descriptor[DDLA_DLEN_];
            update_descriptors(h, n, d, s, right_descriptor, current_descriptor);
            pgemm_impl::pgemm_run<B, T>(
                h, pgemm_impl::Algorithm::BC, inverse_impl::block_width, 'N', 'N',
                n, s.width, n - s.block_end, T(-1), right, right_descriptor, lower,
                s.lower, T(1), inverse_impl::pointer(h, a, d, 0, s.first),
                current_descriptor, kernel, kernel_bytes, host, host_bytes);
            return nullptr;
        }
    }
    char *temporary = static_cast<char *>(kernel);
    T *partial = detail::take<T>(temporary, s.partial_count);
    T *panel = detail::take<T>(temporary, s.panel_count);
    assert(std::size_t(temporary - static_cast<char *>(kernel)) + s.add_bytes <= kernel_bytes);
    assert(s.add_host <= host_bytes);
    // Redistribute only the bounded L strip. Its transpose follows A's local
    // contraction columns; the large matrix remains stationary on its ranks.
    pgeadd_impl::pgeadd_run<B, T>(h, 'T', 'N', s.width, n - s.block_end,
        T(1), lower, 1, 1, s.lower, T(0), static_cast<const T *>(nullptr), 1, 1,
        s.transposed, panel, 1, 1, s.transposed, temporary, s.add_bytes, host, s.add_host);
    if (s.panel_count)
        commBcast<B>(h, CommScope::Col, panel, s.panel_count, s.owner_row);
    const int contraction = int(s.panel_count / s.width);
    if (rows && contraction)
        blas_impl::gemm_run<B, T>(h, 'N', 'T', rows, s.width, contraction, T(-1), right,
            d[DDLA_LLD_], panel, s.width, T(0), partial, rows);
    else if (s.partial_count)
        DDLA_CHECK(ddlaMemset(h, partial, 0, s.partial_count * sizeof(T)));
    return partial;
}

template <DdlaBackend B, class T>
void finish_strip(const DdlaHandle_t &h, int n, T *a, const int *d, const Strip &s, const T *saved,
                  T *diagonal, T *near, T *partial, bool reduce_update)
{
    SerialPanelCopies<B> serial_copies(h);
    const int nb = d[DDLA_MB_];
    const int rows = num_loc(n, nb, h->myprow_, d[DDLA_RSRC_], h->nprows_);
    const int remainder = s.block_end - s.first - s.width;
    inverse_impl::local<B>(
        h, "pgetri diagonal factor packing",
        [&]
        {
            if (h->mypcol_ != s.owner_col || h->myprow_ != s.owner_row)
                return;
            const int first = num_loc(s.first, nb, h->myprow_, d[DDLA_RSRC_], h->nprows_);
            DDLA_CHECK(ddlaMemcpy2D(h, diagonal, std::size_t(s.width) * sizeof(T), saved + first,
                                    std::size_t(rows) * sizeof(T), std::size_t(s.width) * sizeof(T),
                                    s.width));
            if (remainder)
                DDLA_CHECK(ddlaMemcpy2D(h, near, std::size_t(remainder) * sizeof(T),
                                        saved + first + s.width, std::size_t(rows) * sizeof(T),
                                        std::size_t(remainder) * sizeof(T), s.width));
        });
    if (s.block_end < n && reduce_update)
        commReduceSum<B>(h, CommScope::Row, partial, partial, s.partial_count, s.owner_col);
    if (h->mypcol_ == s.owner_col)
    {
        commBcast<B>(h, CommScope::Col, diagonal, std::size_t(s.width) * s.width, s.owner_row);
        if (remainder)
            commBcast<B>(h, CommScope::Col, near, std::size_t(remainder) * s.width, s.owner_row);
    }
    inverse_impl::local<B>(h, "pgetri block column solve",
                           [&]
                           {
                               if (h->mypcol_ != s.owner_col || rows == 0)
                                   return;
                               T *current = inverse_impl::pointer(h, a, d, 0, s.first);
                               if (s.block_end < n && reduce_update)
                                   blas_impl::geam_run<B, T>(h, 'N', 'N', rows, s.width,
                                       T(1), partial, rows, T(1), current, d[DDLA_LLD_],
                                       current, d[DDLA_LLD_]);
                               if (remainder)
                               {
                                   const T *right =
                                       inverse_impl::pointer(h, a, d, 0, s.first + s.width);
                                   blas_impl::gemm_run<B, T>(
                                       h, 'N', 'N', rows, s.width, remainder, T(-1), right,
                                       d[DDLA_LLD_], near, remainder, T(1), current, d[DDLA_LLD_]);
                               }
                               blas_impl::trsm_run<B, T>(h, 'R', 'L', 'N', 'U', rows, s.width, T(1),
                                                         diagonal, s.width, current, d[DDLA_LLD_]);
                           });
}

template <DdlaBackend B, class T>
void local_column_pivots(const DdlaHandle_t &h, int n, T *a, const int *d, const int *pivots)
{
    const int rows = num_loc(n, d[DDLA_MB_], h->myprow_, d[DDLA_RSRC_], h->nprows_);
    inverse_impl::local<B>(h, "pgetri local column pivots", [&] {
        if (!rows)
            return;
        for (int i = n - 2; i >= 0; --i)
        {
            const int target = pivots[i] - 1;
            if (target != i)
                blas_impl::swap_run<B, T>(h, rows, a + std::size_t(i) * d[DDLA_LLD_], 1,
                                           a + std::size_t(target) * d[DDLA_LLD_], 1);
        }
    });
}

template <DdlaBackend B, class T>
class LuInverse
{
    const DdlaHandle_t &h_;
    const int n_;
    T *const a_;
    const int *const d_;
    const Workspace &work_;
    T *saved_;
    void *kernel_;
    std::size_t kernel_bytes_;
    int *pivots_;
    void *kernel_host_;
    std::size_t kernel_host_bytes_;

public:
    LuInverse(const DdlaHandle_t &h, int n, T *a, const int *d, const Workspace &work,
              void *backend_work, std::size_t backend_bytes, void *host_work,
              std::size_t host_bytes)
        : h_(h), n_(n), a_(a), d_(d), work_(work)
    {
        const std::size_t saved_bytes = detail::padded_bytes<T>(work_.saved_count);
        assert(saved_bytes <= backend_bytes);
        saved_ = work_.saved_count ? static_cast<T *>(backend_work) : nullptr;
        kernel_ = saved_bytes ? static_cast<char *>(backend_work) + saved_bytes : backend_work;
        kernel_bytes_ = backend_bytes - saved_bytes;

        const std::size_t pivot_bytes = detail::padded_bytes<int>(work_.pivot_count);
        assert(pivot_bytes <= host_bytes);
        pivots_ = work_.pivot_count ? static_cast<int *>(host_work) : nullptr;
        kernel_host_ = pivot_bytes ? static_cast<char *>(host_work) + pivot_bytes : host_work;
        kernel_host_bytes_ = host_bytes - pivot_bytes;
    }

    void invert_upper_factor(Pivoting pivoting, const int *input_pivots, int &info)
    {
        const bool checked_nonsingular = pivoting != Pivoting::None;
        if (checked_nonsingular)
        {
            // GETRF may leave a singular factor's pivot suffix unwritten.
            // Check the diagonal before reading any of the recorded swaps.
            info = inverse_impl::first_zero_diagonal<B, T>(
                h_, n_, a_, d_, static_cast<T *>(kernel_host_));
            if (info != 0)
                return;
            collect_pivots<B>(h_, pivoting, n_, d_, input_pivots, pivots_,
                              static_cast<int *>(kernel_host_));
        }
        ptrtri_impl::ptrtri_run<B, T>(h_, 'U', 'N', n_, a_, d_, info, kernel_, kernel_bytes_,
                                     kernel_host_, kernel_host_bytes_, checked_nonsingular);
    }

    void solve_with_lower_factor()
    {
        // Solve X*L = U^{-1} in reverse column order. Each step saves
        // the part of L that is about to be overwritten by X.
        const bool reduce_update = h_->nprocs > 1 && !work_.short_update;
        for (const auto &strip : work_.strips)
        {
            save_lower_strip<B>(h_, n_, a_, d_, strip, saved_, static_cast<T *>(kernel_));
            T *partial = compute_far_update<B>(h_, n_, a_, d_, strip, work_.short_update, saved_,
                                               kernel_, kernel_bytes_, kernel_host_, kernel_host_bytes_);
            solve_strip(strip, partial, reduce_update);
        }
    }

    void apply_backward_column_swaps(Pivoting pivoting)
    {
        if (pivoting == Pivoting::None || n_ <= 1)
            return;
        if (h_->npcols_ == 1)
        {
            // All columns are local and the pivots are already available.
            local_column_pivots<B>(h_, n_, a_, d_, pivots_);
            return;
        }

        int swap_descriptor[DDLA_DLEN_];
        std::copy(d_, d_ + DDLA_DLEN_, swap_descriptor);
        T *swap_a = a_;
        const int rows = num_loc(n_, d_[DDLA_MB_], h_->myprow_, d_[DDLA_RSRC_], h_->nprows_);
        if (rows == 0)
        {
            // PLAPIV still forms column pointers for zero-length swaps.
            // Use a compact scratch view for ranks with no local rows.
            swap_descriptor[DDLA_LLD_] = 1;
            swap_a = static_cast<T *>(kernel_);
        }
        plapiv_impl::plapiv_run<B, T>(h_, 'B', 'C', n_, n_, swap_a, swap_descriptor, pivots_, d_,
                                     kernel_, kernel_bytes_);
    }

private:
    void solve_strip(const Strip &strip, T *partial, bool reduce_update)
    {
        T *diagonal = nullptr;
        T *near = nullptr;
        if (h_->mypcol_ == strip.owner_col)
        {
            char *temporary = static_cast<char *>(kernel_);
            // The partial update must survive packing until its row reduction.
            if (strip.block_end < n_ && reduce_update)
                temporary += detail::padded_bytes<T>(strip.partial_count);
            diagonal = detail::take<T>(temporary, std::size_t(strip.width) * strip.width);
            near = detail::take<T>(temporary,
                std::size_t(strip.block_end - strip.first - strip.width) * strip.width);
            assert(std::size_t(temporary - static_cast<char *>(kernel_)) <= kernel_bytes_);
        }
        finish_strip<B>(h_, n_, a_, d_, strip, saved_, diagonal, near, partial, reduce_update);
    }
};

template <DdlaBackend B, class T>
void execute(const DdlaHandle_t &h, Pivoting pivoting, int n, T *a, const int *d, const int *pivots,
             int &info, const Workspace &work, void *backend_work, std::size_t backend_bytes,
             void *host_work, std::size_t host_bytes)
{
    LuInverse<B, T> inverse(h, n, a, d, work, backend_work, backend_bytes, host_work, host_bytes);
    inverse.invert_upper_factor(pivoting, pivots, info);
    if (info != 0)
        return;

    inverse.solve_with_lower_factor();
    // P*A = L*U, so the final inverse is (U^{-1}*L^{-1})*P.
    inverse.apply_backward_column_swaps(pivoting);
    inverse_impl::local<B>(h, "pgetri completion", [] {});
}

} // namespace

template <DdlaBackend B, class T>
void invert(const DdlaHandle_t &h, Pivoting pivoting, int n, T *a, const int *d, const int *pivots,
            int &info)
{
    check<B>(h, pivoting, n, a, d, pivots);
    info = 0;
    if (n == 0)
        return;
    Workspace layout;
    vector<char> backend(h);
    std::vector<char> host;
    std::size_t backend_bytes = 0, host_bytes = 0;
    try
    {
        detail::agree_local(
            h, "pgetri workspace preparation",
            [&]
            {
                layout = workspace_size<T>(h, pivoting, n, a, d);
                backend_bytes = detail::padded_bytes<T>(layout.saved_count) + layout.kernel_bytes;
                host_bytes = detail::padded_bytes<int>(layout.pivot_count) + layout.kernel_host;
                backend.resize(backend_bytes);
                host.resize(host_bytes);
            });
        if constexpr (B == DdlaBackend::GPU)
        {
#if DDLA_HAS_GPU
            detail::blas_host_pointer_mode_scope pointer_mode(
                static_cast<gpublasHandle_t>(h->blasH));
            execute<B>(h, pivoting, n, a, d, pivots, info, layout, backend.data(), backend_bytes,
                       host.data(), host_bytes);
#endif
        }
        else
        {
            execute<B>(h, pivoting, n, a, d, pivots, info, layout, backend.data(), backend_bytes,
                       host.data(), host_bytes);
        }
    }
    catch (...)
    {
        if constexpr (B == DdlaBackend::GPU)
        {
            (void)ddlaSynchronize(h);
            (void)detail::synchronize_on(h, h->stream_data);
        }
        throw;
    }
}

#define INSTANTIATE(B, T)                                                                          \
    template void invert<B, T>(const DdlaHandle_t &, Pivoting, int, T *, const int *, const int *, \
                               int &)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla::getri_impl

namespace ddla
{

template <DdlaBackend B, class T>
void pgetri(const DdlaHandle_t &h, int n, T *a, const int *d, const int *pivots, int &info)
{
    getri_impl::invert<B, T>(h, getri_impl::Pivoting::Partial, n, a, d, pivots, info);
}

#define INSTANTIATE(B, T)                                                                          \
    template void pgetri<B, T>(const DdlaHandle_t &, int, T *, const int *, const int *, int &)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
