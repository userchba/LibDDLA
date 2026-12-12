#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>

#include "BLAS/blas_impl.h"
#include "check_agree.h"
#include "ddla_desc.h"
#include "instantiate.h"
#include "mpi_datatype.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <optional>
#include <type_traits>
#include <vector>

namespace ddla
{
namespace
{

struct Slabs
{
    int size, extra;

    int start(int rank) const { return rank * size + std::min(rank, extra); }
    int owner(int index) const
    {
        if (index < extra * (size + 1LL))
            return index / (size + 1LL);
        return (index - extra) / size;
    }
};

struct Axis
{
    int block, coord, source, procs;

    int owner(int i) const { return indxg2p(i, block, source, procs); }
    int local(int i) const { return indxg2l(i, block, procs); }
    int global(int i) const { return indxl2g(i, block, coord, source, procs); }
    int count(int end) const { return num_loc(end, block, coord, source, procs); }
};

template <class T>
T conjugate(T x)
{
    if constexpr (std::is_arithmetic_v<T>)
        return x;
    else
        return std::conj(x);
}

// The stored triangle supplies a pivot column in two pieces. Rows before
// and after the pivot come from either one process row or one process
// column. Route them directly to the owners of the corresponding L rows.
template <DdlaBackend Backend, class T>
class PivotColumn
{
public:
    PivotColumn(const DdlaHandle_t &h, int n, const T *a, const int *desc, char uplo, Slabs slabs,
                int first, int rows)
        : h_(h), n_(n), a_(a), lda_(desc[DDLA_LLD_]), lower_(uplo == 'L'),
          rows_{desc[DDLA_MB_], h->myprow_, desc[DDLA_RSRC_], h->nprows_},
          cols_{desc[DDLA_NB_], h->mypcol_, desc[DDLA_CSRC_], h->npcols_}, slabs_(slabs),
          first_(first), rows_l_(rows),
          send_(static_cast<std::size_t>(rows_.count(n)) + cols_.count(n)), receive_(rows),
          packed_(h, Backend == DdlaBackend::GPU ? cols_.count(n) : 0), send_counts_(h->nprocs),
          recv_counts_(h->nprocs), send_offsets_(h->nprocs), recv_offsets_(h->nprocs)
    {
    }

    // pivot < 0 fetches the initial diagonal, otherwise fetch A(:,pivot).
    void fetch(int pivot, T *out)
    {
        if (h_->nprocs > 1)
            std::fill(send_counts_.begin(), send_counts_.end(), 0);

        int used = 0;
        if (pivot < 0)
            pack_diagonal(used);
        else
        {
            [[maybe_unused]] const int first_len = pack_half(0, pivot, pivot, lower_, used);
            pack_half(pivot, n_, pivot, !lower_, used);
            if constexpr (Backend == DdlaBackend::GPU)
            {
                if (used)
                    DDLA_CHECK(ddlaSynchronize(h_));
                if constexpr (!std::is_arithmetic_v<T>)
                {
                    const int row_begin = lower_ ? 0 : first_len;
                    const int row_end = lower_ ? first_len : used;
                    for (int i = row_begin; i < row_end; ++i)
                        send_[i] = conjugate(send_[i]);
                }
            }
        }
        if (h_->nprocs == 1)
        {
            std::copy_n(send_.data(), rows_l_, out);
            return;
        }

        std::fill(recv_counts_.begin(), recv_counts_.end(), 0);
        for_each_source(pivot, [&](int, int len, int source) { recv_counts_[source] += len; });
        int send_offset = 0, recv_offset = 0;
        for (int p = 0; p < h_->nprocs; ++p)
        {
            // MPI ignores displacements at zero count. Avoid forming a
            // pointer past the buffer on implementations that check them.
            send_offsets_[p] = send_counts_[p] ? send_offset : 0;
            recv_offsets_[p] = recv_counts_[p] ? recv_offset : 0;
            send_offset += send_counts_[p];
            recv_offset += recv_counts_[p];
        }
        T unused{};
        MPI_CHECK(MPI_Alltoallv(
            send_.empty() ? &unused : send_.data(), send_counts_.data(), send_offsets_.data(),
            detail::mpi_datatype<T>(), receive_.empty() ? &unused : receive_.data(),
            recv_counts_.data(), recv_offsets_.data(), detail::mpi_datatype<T>(), h_->comm));
        for_each_source(pivot,
                        [&](int i, int len, int source)
                        {
                            std::copy_n(receive_.data() + recv_offsets_[source], len, out + i);
                            recv_offsets_[source] += len;
                        });
    }

private:
    template <class Visit>
    void for_each_source(int pivot, Visit visit) const
    {
        const int prow = pivot < 0 ? 0 : rows_.owner(pivot);
        const int pcol = pivot < 0 ? 0 : cols_.owner(pivot);
        for (int g = first_, end = first_ + rows_l_; g < end;)
        {
            int len = end - g, r, c;
            if (pivot < 0)
            {
                len = std::min(
                    {len, rows_.block - g % rows_.block, cols_.block - g % cols_.block});
                r = rows_.owner(g);
                c = cols_.owner(g);
            }
            else
            {
                const bool from_row = lower_ == (g < pivot);
                if (g < pivot)
                    len = std::min(len, pivot - g);
                const Axis &axis = from_row ? cols_ : rows_;
                len = std::min(len, axis.block - g % axis.block);
                r = from_row ? prow : axis.owner(g);
                c = from_row ? axis.owner(g) : pcol;
            }
            visit(g - first_, len, h_->rc_to_rank(r, c));
            g += len;
        }
    }

    void count_range(int g, int len)
    {
        if (h_->nprocs == 1)
            return;
        const int end = g + len;
        while (g < end)
        {
            const int dest = slabs_.owner(g);
            const int count = std::min(end, slabs_.start(dest + 1)) - g;
            send_counts_[dest] += count;
            g += count;
        }
    }

    void pack_diagonal(int &used)
    {
        // Contiguous diagonal segments within a local tile share one stride.
        // Skip all segments owned by other grid coordinates.
        for (int g = 0; g < n_;)
        {
            const int len =
                std::min({n_ - g, rows_.block - g % rows_.block, cols_.block - g % cols_.block});
            if (rows_.owner(g) == rows_.coord && cols_.owner(g) == cols_.coord)
            {
                const T *start = a_ + rows_.local(g) + std::size_t(cols_.local(g)) * lda_;
                if constexpr (Backend == DdlaBackend::GPU)
                {
                    T *dest = packed_.data() + used;
                    if (len == 1)
                    {
                        DDLA_CHECK(ddlaMemcpy(h_, dest, start, sizeof(T)));
                    }
                    else if (lda_ < std::numeric_limits<int>::max())
                    {
                        blas_impl::copy_run<Backend, T>(h_, len, start, lda_ + 1, dest, 1);
                    }
                    else
                    {
                        DDLA_CHECK(ddlaMemcpy2D(h_, dest, sizeof(T), start,
                                                (std::size_t(lda_) + 1) * sizeof(T), sizeof(T), len));
                    }
                }
                else
                {
                    DDLA_CHECK(ddlaMemcpy2D(h_, send_.data() + used, sizeof(T), start,
                                            (std::size_t(lda_) + 1) * sizeof(T), sizeof(T), len));
                }
                used += len;
                count_range(g, len);
            }
            g += len;
        }
        if constexpr (Backend == DdlaBackend::GPU)
        {
            if (used)
            {
                DDLA_CHECK(ddlaMemcpy(h_, send_.data(), packed_.data(),
                                      std::size_t(used) * sizeof(T)));
                DDLA_CHECK(ddlaSynchronize(h_));
            }
        }
    }

    int pack_half(int begin, int end, int p, bool from_row, int &used)
    {
        const Axis &fixed = from_row ? rows_ : cols_;
        if (fixed.owner(p) != fixed.coord)
            return 0;
        const Axis &varying = from_row ? cols_ : rows_;
        const int first = varying.count(begin);
        const int len = varying.count(end) - first;
        if (!len)
            return 0;
        const T *src = from_row ? a_ + fixed.local(p) + std::size_t(first) * lda_
                                : a_ + first + std::size_t(fixed.local(p)) * lda_;
        T *dest = send_.data() + used;
        if constexpr (Backend == DdlaBackend::GPU)
        {
            // Pack a strided row on the device before transfer. Narrow
            // device-to-host 2D copies can issue one copy per element.
            if (from_row && len > 1)
            {
                blas_impl::copy_run<Backend, T>(h_, len, src, lda_, packed_.data(), 1);
                src = packed_.data();
            }
            DDLA_CHECK(ddlaMemcpy(h_, dest, src, std::size_t(len) * sizeof(T)));
        }
        else if (from_row)
        {
            for (int i = 0; i < len; ++i)
                dest[i] = conjugate(src[std::size_t(i) * lda_]);
        }
        else
        {
            std::copy_n(src, len, dest);
        }
        used += len;

        // Local axis order is also global index order. Only routing metadata
        // needs to be split at tile boundaries.
        if (h_->nprocs > 1)
        {
            for (int i = 0; i < len;)
            {
                const int g = varying.global(first + i);
                const int count = std::min(len - i, varying.block - g % varying.block);
                count_range(g, count);
                i += count;
            }
        }
        return len;
    }

    const DdlaHandle_t &h_;
    int n_;
    const T *a_;
    int lda_;
    bool lower_;
    Axis rows_, cols_;
    Slabs slabs_;
    int first_, rows_l_;
    std::vector<T> send_, receive_;
    vector<T> packed_;
    std::vector<int> send_counts_, recv_counts_, send_offsets_, recv_offsets_;
};

template <class T>
double subtract_norm(double d, T value)
{
    const double x = std::real(value);
    if constexpr (!std::is_arithmetic_v<T>)
    {
        const double y = std::imag(value);
        d = std::fma(-y, y, d);
    }
    return std::fma(-x, x, d);
}

struct TracePivot
{
    bool stop = false;
    int info = 0;
    int pivot = 0;
    double largest = 0.0;
    double trace = 0.0;
};

template <DdlaBackend Backend, class T>
class PivotedCholesky
{
    using Real = decltype(std::real(T{}));

    const DdlaHandle_t &h_;
    const int n_;
    const int limit_;
    T *const l_;
    const int ldl_;
    const double tol_;
    int *const piv_;
    const Slabs slabs_;
    const int first_;
    const int rows_;
    std::vector<double> diagonal_, initial_, all_;
    std::vector<T> column_, coefficients_;
    std::vector<unsigned char> selected_;
    std::optional<PivotColumn<Backend, T>> input_;
    vector<T> device_coefficients_;

    void initialize_diagonals()
    {
        input_->fetch(-1, column_.data());
        for (int i = 0; i < rows_; ++i)
            initial_[i] = diagonal_[i] = std::real(column_[i]);
    }

    TracePivot select_pivot(int rank)
    {
        // Re-sum the current diagonals. Subtracting the pivot contribution
        // from a running trace would lose small residuals at large scales.
        double local[3] = {0, double(n_), 0};
        for (int i = 0; i < rows_; ++i)
        {
            const double d = diagonal_[i];
            if (!(d >= 0) || !std::isfinite(d))
            {
                local[0] = std::numeric_limits<double>::infinity();
                break;
            }
            local[2] += d;
            if (d > local[0])
            {
                local[0] = d;
                local[1] = first_ + i;
            }
        }
        if (h_->nprocs > 1)
            MPI_CHECK(MPI_Allgather(local, 3, MPI_DOUBLE, all_.data(), 3, MPI_DOUBLE, h_->comm));
        else
            std::copy_n(local, 3, all_.data());

        TracePivot result{};
        result.pivot = n_;
        // Slabs follow communicator rank, so the first maximum wins ties.
        for (int p = 0; p < h_->nprocs; ++p)
        {
            const double *candidate = all_.data() + std::size_t(3) * p;
            if (!std::isfinite(candidate[0]))
            {
                result.stop = true;
                result.info = rank + 1;
                result.trace = std::numeric_limits<double>::quiet_NaN();
                return result;
            }
            result.trace += candidate[2];
            if (candidate[0] > result.largest)
            {
                result.largest = candidate[0];
                result.pivot = static_cast<int>(candidate[1]);
            }
        }
        if (result.trace <= tol_ || rank == limit_)
            result.stop = true;
        return result;
    }

    T *fetch_pivot_step(int rank, int pivot)
    {
        const int owner = slabs_.owner(pivot);
        MPI_Request row_ready = MPI_REQUEST_NULL;
        if (rank)
        {
            if (h_->myid == owner)
            {
                const T *row = l_ + (pivot - first_);
                if constexpr (Backend == DdlaBackend::GPU)
                {
                    blas_impl::copy_run<Backend, T>(h_, rank, row, ldl_, device_coefficients_.data(),
                                                    1);
                    DDLA_CHECK(ddlaMemcpy(h_, coefficients_.data(), device_coefficients_.data(),
                                          std::size_t(rank) * sizeof(T)));
                    DDLA_CHECK(ddlaSynchronize(h_));
                }
                else
                {
                    DDLA_CHECK(ddlaMemcpy2D(h_, coefficients_.data(), sizeof(T), row,
                                            std::size_t(ldl_) * sizeof(T), sizeof(T), rank));
                }
                for (int j = 0; j < rank; ++j)
                    coefficients_[j] = conjugate(coefficients_[j]);
            }
            if (h_->nprocs > 1)
                MPI_CHECK(MPI_Ibcast(coefficients_.data(), rank, detail::mpi_datatype<T>(), owner,
                                     h_->comm, &row_ready));
        }
        T *const next = rows_ ? l_ + std::size_t(rank) * ldl_ : nullptr;
        T *const host_column = Backend == DdlaBackend::CPU ? next : column_.data();
        input_->fetch(pivot, host_column);
        if (row_ready != MPI_REQUEST_NULL)
            MPI_CHECK(MPI_Wait(&row_ready, MPI_STATUS_IGNORE));
        return host_column;
    }

    void subtract_existing_factors(int rank, T *host_column)
    {
        if (!rows_ || !rank)
            return;
        T *const next = l_ + std::size_t(rank) * ldl_;
        T *y = host_column;
        const T *x = coefficients_.data();
        if constexpr (Backend == DdlaBackend::GPU)
        {
            DDLA_CHECK(ddlaMemcpy(h_, next, y, std::size_t(rows_) * sizeof(T)));
            DDLA_CHECK(ddlaMemcpy(h_, device_coefficients_.data(), x,
                                  std::size_t(rank) * sizeof(T)));
            y = next;
            x = device_coefficients_.data();
        }
        blas_impl::gemv_run<Backend, T>(h_, 'N', rows_, rank, T(-1), l_, ldl_, x, 1, T(1), y, 1);
        if constexpr (Backend == DdlaBackend::GPU)
        {
            DDLA_CHECK(ddlaMemcpy(h_, column_.data(), next, std::size_t(rows_) * sizeof(T)));
            DDLA_CHECK(ddlaSynchronize(h_));
        }
    }

    void finalize_pivot_column(int rank, int pivot, double largest, T *host_column)
    {
        if (!rows_)
            return;
        const Real root = static_cast<Real>(std::sqrt(largest));
        const Real inverse = Real(1) / root;
        for (int i = 0; i < rows_; ++i)
        {
            if (selected_[i])
            {
                host_column[i] = T(0);
            }
            else if (i + first_ == pivot)
            {
                host_column[i] = T(root);
                diagonal_[i] = 0;
                selected_[i] = true;
            }
            else
            {
                host_column[i] *= inverse;
                double d = subtract_norm(diagonal_[i], host_column[i]);
                // Deflate small negative residuals from roundoff only.
                const double roundoff =
                    (8.0 * (rank + 1) * std::numeric_limits<Real>::epsilon()) * initial_[i];
                if (d < 0 && std::isfinite(d) && d >= -roundoff)
                    d = 0;
                diagonal_[i] = d;
            }
        }
        if constexpr (Backend == DdlaBackend::GPU)
        {
            T *const next = l_ + std::size_t(rank) * ldl_;
            DDLA_CHECK(ddlaMemcpy(h_, next, host_column, std::size_t(rows_) * sizeof(T)));
            DDLA_CHECK(ddlaSynchronize(h_));
        }
    }

public:
    PivotedCholesky(const DdlaHandle_t &h, char uplo, int n, const T *a, const int *desc, int limit,
                    T *l, int ldl, double tol, int *piv, Slabs slabs)
        : h_(h), n_(n), limit_(limit), l_(l), ldl_(ldl),
          tol_(tol), piv_(piv), slabs_(slabs), first_(slabs.start(h->myid)),
          rows_(slabs.start(h->myid + 1) - first_), device_coefficients_(h)
    {
        detail::agree_local(
            h_, "ppstrf workspace allocation",
            [&]
            {
                diagonal_.resize(rows_);
                initial_.resize(rows_);
                selected_.resize(rows_);
                all_.resize(std::size_t(3) * h_->nprocs);
                column_.resize(rows_);
                coefficients_.resize(limit_);
                input_.emplace(h_, n_, a, desc, uplo, slabs_, first_, rows_);
                if constexpr (Backend == DdlaBackend::GPU)
                {
                    if (rows_)
                        device_coefficients_.resize(limit_);
                }
            });
    }

    void run(int &rank, double &trace, int &info)
    {
        initialize_diagonals();
        for (;;)
        {
            const TracePivot step = select_pivot(rank);
            trace = step.trace;
            if (step.stop)
            {
                info = step.info;
                return;
            }
            T *const host_column = fetch_pivot_step(rank, step.pivot);
            subtract_existing_factors(rank, host_column);
            finalize_pivot_column(rank, step.pivot, step.largest, host_column);
            piv_[rank++] = step.pivot + 1;
        }
    }
};

template <class T>
Slabs check(const DdlaHandle_t &h, char uplo, int n, const T *a, const int *desc, int limit,
            const T *l, int ldl, double tol, const int *piv)
{
    if (!h || h->comm == MPI_COMM_NULL)
        throw std::invalid_argument("ppstrf: an initialized process grid is required");

    const Slabs slabs{n < 0 ? 0 : n / h->nprocs, n < 0 ? 0 : n % h->nprocs};
    detail::agree_check(
        h, "ppstrf",
        [&](detail::Agree &)
        {
            if (!desc || (uplo != 'L' && uplo != 'U') || n < 0 || limit < 0 || limit > n ||
                !std::isfinite(tol) || tol < 0)
                throw std::invalid_argument("ppstrf: invalid triangle, dimensions or tolerance");
            if (desc[DDLA_MB_] > std::numeric_limits<int>::max() / h->nprows_ ||
                desc[DDLA_NB_] > std::numeric_limits<int>::max() / h->npcols_)
                throw std::invalid_argument(
                    "ppstrf: block cycle exceeds the descriptor index range");
            check_desc(desc, h);
            if (n > desc[DDLA_M_] || n > desc[DDLA_N_])
                throw std::invalid_argument("ppstrf: matrix is smaller than n");
            const int m = num_loc(n, desc[DDLA_MB_], h->myprow_, desc[DDLA_RSRC_], h->nprows_);
            const int cols = num_loc(n, desc[DDLA_NB_], h->mypcol_, desc[DDLA_CSRC_], h->npcols_);
            const int rows = slabs.start(h->myid + 1) - slabs.start(h->myid);
            if (ldl < std::max(1, rows) || (m && cols && !a) ||
                (limit && (!piv || (rows && !l))))
                throw std::invalid_argument("ppstrf: invalid local storage");
        });
    int signature[10] = {uplo, n, limit};
    detail::descriptor_signature(signature + 3, desc);
    detail::agree_signature(h, "ppstrf", signature);
    if (h->nprocs > 1)
    {
        double bounds[] = {tol, -tol};
        MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, bounds, 2, MPI_DOUBLE, MPI_MAX, h->comm));
        if (bounds[0] != -bounds[1])
            throw std::invalid_argument("ppstrf: trace tolerance differs between ranks");
    }
    return slabs;
}

template <DdlaBackend Backend, class T>
void factor(const DdlaHandle_t &h, char uplo, int n, const T *a, const int *desc, int limit, T *l,
            int ldl, double tol, int *piv, int &rank, double &trace, int &info, Slabs slabs)
{
    PivotedCholesky<Backend, T> solver(h, uplo, n, a, desc, limit, l, ldl, tol, piv, slabs);
    solver.run(rank, trace, info);
}

} // namespace

template <class T>
void ppstrf(const DdlaHandle_t &h, char uplo, int n, const T *a, const int *desc, int limit, T *l,
            int ldl, double tol, int *piv, int &rank, double &trace, int &info)
{
    const Slabs slabs = check(h, uplo, n, a, desc, limit, l, ldl, tol, piv);

    rank = 0;
    trace = 0;
    info = 0;
    if (!n)
        return;

#if DDLA_HAS_GPU
    if (h->backend == DdlaBackend::GPU)
    {
        factor<DdlaBackend::GPU>(h, uplo, n, a, desc, limit, l, ldl, tol, piv, rank, trace, info,
                                 slabs);
        return;
    }
#endif
    factor<DdlaBackend::CPU>(h, uplo, n, a, desc, limit, l, ldl, tol, piv, rank, trace, info,
                             slabs);
}

#define INSTANTIATE(T)                                                                             \
    template void ppstrf<T>(const DdlaHandle_t &, char, int, const T *, const int *, int, T *,     \
                            int, double, int *, int &, double &, int &)
DDLA_FOR_EACH_TYPE(INSTANTIATE)
#undef INSTANTIATE

} // namespace ddla
