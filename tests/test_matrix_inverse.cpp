#include "api_grid_test_common.h"
#include <array>
#include <cstring>
#include <ddla/ddla_vector.h>
#include <stdexcept>
#include <type_traits>

using namespace ddla;
using namespace api_grid_test;

namespace
{

double maximum_residual = 0;
int cases_run = 0;

template <class T> using Real = typename real_type<T>::type;

template <class T> T scalar(double real, double imag = 0)
{
    if constexpr (std::is_arithmetic_v<T>)
        return T(real);
    else
        return T(Real<T>(real), Real<T>(imag));
}

template <class T> T conjugate(T value)
{
    if constexpr (std::is_arithmetic_v<T>)
        return value;
    else
        return std::conj(value);
}

template <class T> double tolerance()
{
    return sizeof(Real<T>) == sizeof(float) ? 8e-5 : 3e-12;
}

void check(DdlaHandle_t handle, const std::string &label, double local_error, double allowed,
           bool residual = false)
{
    if (!std::isfinite(local_error))
        local_error = std::numeric_limits<double>::infinity();
    double error = 0;
    MPI_Allreduce(&local_error, &error, 1, MPI_DOUBLE, MPI_MAX, ddlaGetCommunicator(handle));
    if (residual)
        maximum_residual = std::max(maximum_residual, error);
    if (!(error <= allowed))
    {
        std::ostringstream message;
        message << label << " error=" << error << " limit=" << allowed;
        throw std::runtime_error(message.str());
    }
}

template <class F> void reject(DdlaHandle_t handle, const std::string &label, F call)
{
    bool caught = false;
    try
    {
        call();
    }
    catch (const std::invalid_argument &)
    {
        caught = true;
    }
    check(handle, label, caught ? 0 : 1, 0);
}

template <class T> struct Matrix
{
    DdlaHandle_t handle;
    int desc[9];
    int order;
    std::vector<T> original;
    ddla::vector<T> data;

    template <class F>
    Matrix(DdlaHandle_t h, int n, int block, F value) : handle(h), order(n), data(h)
    {
        int rows, cols, myrow, mycol;
        ddlaGetGridDims(h, rows, cols);
        ddlaGetGridCoords(h, myrow, mycol);
        DDLA_CHECK(ddlaDescInit(desc, h, n + 3, n + 5, block, block, rows - 1, cols - 1));
        desc[DDLA_LLD_] += 2 + ddlaGetRank(h) % 3;
        original = make_local<T>(
            h, desc, [&](int i, int j)
            { return i < n && j < n ? value(i, j) : scalar<T>(301 + i + 7 * j, -41); });
        const int local_rows = ddla_test::m_loc(h, desc);
        const int local_cols = ddla_test::n_loc(h, desc);
        for (int j = 0; j < local_cols; ++j)
            for (int i = local_rows; i < desc[DDLA_LLD_]; ++i)
                original[i + std::size_t(j) * desc[DDLA_LLD_]] = scalar<T>(-701 - i - 3 * j, 19);
        data.resize(original.size());
        restore();
    }

    void restore()
    {
        upload(handle, data.data(), original);
    }

    template <class F> void for_each(F f) const
    {
        const int local_rows = ddla_test::m_loc(handle, desc);
        const int local_cols = ddla_test::n_loc(handle, desc);
        for (int j = 0; j < local_cols; ++j)
            for (int i = 0; i < desc[DDLA_LLD_]; ++i)
                f(i < local_rows ? indx_l2g_r(desc, handle, i) : -1, indx_l2g_c(desc, handle, j),
                  i + std::size_t(j) * desc[DDLA_LLD_]);
    }

    template <class F>
    void preserved(const std::vector<T> &before, F selected, const std::string &label) const
    {
        auto after = download(handle, data.data(), original.size());
        double changed = 0;
        for_each(
            [&](int i, int j, std::size_t position)
            {
                if (i < 0 || i >= order || j >= order || !selected(i, j))
                    if (std::memcmp(&after[position], &before[position], sizeof(T)))
                        changed = 1;
            });
        check(handle, label, changed, 0);
    }
};

template <class T> T dominant(int i, int j)
{
    if (i == j)
        return scalar<T>(4 + .03 * i);
    return scalar<T>(.003 * ((2 * i + j) % 7 - 3), .002 * ((i + 3 * j) % 5 - 2));
}

template <class T> T hpd(int i, int j, int n)
{
    if (i == j)
        return scalar<T>(4 + .05 * n + .02 * i);
    const int lo = std::min(i, j), hi = std::max(i, j);
    T entry = scalar<T>(.004 * ((lo + 2 * hi) % 5 - 2), .003 * ((2 * lo + hi) % 7 - 3));
    return i < j ? entry : conjugate(entry);
}

template <class T> T triangular(int i, int j, char uplo, bool unit)
{
    if (i == j)
        return unit ? T(1) : scalar<T>(2 + .02 * i);
    if ((uplo == 'L' && i < j) || (uplo == 'U' && i > j))
        return T{};
    return scalar<T>(.005 * ((i + 2 * j) % 5 - 2), .003 * ((2 * i + j) % 7 - 3));
}

// All operands, originals and products remain distributed. No dense reference
// or root gather participates in either inverse residual.
template <class T>
void inverse_residual(Matrix<T> &matrix, const T *inverse, const std::vector<T> &original,
                      const std::string &label)
{
    const auto h = matrix.handle;
    ddla::vector<T> source(h, original.size()), product(h, original.size());
    upload(h, source.data(), original);
    for (bool left : {false, true})
    {
        pgemm<T>(h, 'N', 'N', matrix.order, matrix.order, matrix.order, T(1),
                 left ? inverse : source.data(), matrix.desc, left ? source.data() : inverse,
                 matrix.desc, T(0), product.data(), matrix.desc);
        auto local = download(h, product.data(), original.size());
        double error = 0;
        matrix.for_each(
            [&](int i, int j, std::size_t position)
            {
                if (i >= 0 && i < matrix.order && j < matrix.order)
                {
                    const double entry_error = std::abs(local[position] - T(i == j));
                    error = std::isfinite(entry_error) ? std::max(error, entry_error)
                                                       : std::numeric_limits<double>::infinity();
                }
            });
        check(h, label + (left ? " inverse*A" : " A*inverse"), error, tolerance<T>(), true);
    }
}

template <class T> void lu_case(DdlaHandle_t h, int n, int block, int variant)
{
    const std::string label = variant == 0   ? "pgetri"
                              : variant == 1 ? "pgetri_nopiv"
                                             : "pgetri_bpiv";
    Matrix<T> matrix(h, n, block,
                     [&](int i, int j)
                     {
                         if (variant == 0 && n > 1)
                             i = (i + 1) % n;
                         else if (variant == 2)
                         {
                             const int start = (i / block) * block;
                             const int width = std::min(block, n - start);
                             i = start + (i - start + 1) % width;
                         }
                         return dominant<T>(i, j);
                     });
    const int pivot_count = ddla_test::m_loc(h, matrix.desc);
    ddla::vector<int> pivots(h, pivot_count);
    std::vector<int> initial_pivots(pivot_count, -817);
    upload(h, pivots.data(), initial_pivots);
    int info = -1;
    if (n > 0)
    {
        if (variant == 0)
            pgetrf<T>(h, n, n, matrix.data.data(), 1, 1, matrix.desc, pivots.data(), info);
        else if (variant == 1)
            pgetrf_nopiv<T>(h, n, n, matrix.data.data(), matrix.desc, info);
        else
            pgetrf_bpiv<T>(h, n, n, matrix.data.data(), matrix.desc, pivots.data(), info);
        check(h, label + " factor INFO", info == 0 ? 0 : 1, 0);
    }
    auto factors = download(h, matrix.data.data(), matrix.original.size());
    auto saved_pivots = download(h, pivots.data(), pivot_count);
    if (variant != 1 && n > 1)
    {
        int prow, pcol, rows, cols;
        ddlaGetGridDims(h, rows, cols);
        ddlaGetGridCoords(h, prow, pcol);
        int changed = 0;
        for (int local = 0; local < pivot_count; ++local)
        {
            const int global = indx_l2g_r(matrix.desc, h, local);
            if (global >= n)
                continue;
            const int owner_col = indxg2p(global, block, matrix.desc[DDLA_CSRC_], cols);
            if (variant == 0 || pcol == owner_col)
            {
                const int identity = variant == 0 ? global + 1 : global % block + 1;
                changed |= saved_pivots[local] != identity;
            }
        }
        int any_changed = 0;
        MPI_Allreduce(&changed, &any_changed, 1, MPI_INT, MPI_MAX, ddlaGetCommunicator(h));
        check(h, label + " forced actual pivots", any_changed ? 0 : 1, 0);
    }
    if (variant == 0)
        pgetri<T>(h, n, n ? matrix.data.data() : nullptr, matrix.desc, n ? pivots.data() : nullptr,
                  info);
    else if (variant == 1)
        pgetri_nopiv<T>(h, n, n ? matrix.data.data() : nullptr, matrix.desc, info);
    else
        pgetri_bpiv<T>(h, n, n ? matrix.data.data() : nullptr, matrix.desc,
                       n ? pivots.data() : nullptr, info);
    check(h, label + " inverse INFO", info == 0 ? 0 : 1, 0);
    matrix.preserved(factors, [](int, int) { return true; }, label + " parent/padding");
    auto after_pivots = download(h, pivots.data(), pivot_count);
    check(h, label + " preserves backend pivots", saved_pivots == after_pivots ? 0 : 1, 0);
    if (n)
        inverse_residual(matrix, matrix.data.data(), matrix.original, label);
    ++cases_run;
}

template <class T> void triangular_case(DdlaHandle_t h, int n, int block, char uplo, bool unit)
{
    Matrix<T> matrix(h, n, block,
                     [&](int i, int j)
                     {
                         if (unit && i == j)
                         {
                             const auto nan = std::numeric_limits<Real<T>>::quiet_NaN();
                             return scalar<T>(nan, nan);
                         }
                         const bool selected = uplo == 'L' ? i >= j : i <= j;
                         return selected ? triangular<T>(i, j, uplo, unit)
                                         : scalar<T>(-413 - i - 7 * j, 33);
                     });
    int info = -1;
    ptrtri<T>(h, uplo, unit ? 'U' : 'N', n, n ? matrix.data.data() : nullptr, matrix.desc, info);
    check(h, "ptrtri INFO", info == 0 ? 0 : 1, 0);
    matrix.preserved(
        matrix.original,
        [&](int i, int j) { return (uplo == 'L' ? i >= j : i <= j) && (!unit || i != j); },
        "ptrtri opposite/implicit diagonal/parent/padding");
    if (n)
    {
        auto inverse = download(h, matrix.data.data(), matrix.original.size());
        auto source = matrix.original;
        matrix.for_each(
            [&](int i, int j, std::size_t position)
            {
                if (i >= 0 && i < n && j < n)
                {
                    source[position] = triangular<T>(i, j, uplo, unit);
                    if (i == j && unit)
                        inverse[position] = T(1);
                    else if ((uplo == 'L' && i < j) || (uplo == 'U' && i > j))
                        inverse[position] = T{};
                }
            });
        ddla::vector<T> full_inverse(h, inverse.size());
        upload(h, full_inverse.data(), inverse);
        inverse_residual(matrix, full_inverse.data(), source, "ptrtri");
    }
    ++cases_run;
}

template <class T> void cholesky_case(DdlaHandle_t h, int n, int block, char uplo)
{
    Matrix<T> matrix(h, n, block, [&](int i, int j) { return hpd<T>(i, j, n); });
    int info = -1;
    if (n)
    {
        ppotrf<T>(h, uplo, n, matrix.data.data(), 1, 1, matrix.desc, info);
        check(h, "ppotri factor INFO", info == 0 ? 0 : 1, 0);
    }
    // Some vendor POTRF implementations write unused storage. The inverse's
    // preservation contract begins with the actual factor supplied to it.
    auto factors = download(h, matrix.data.data(), matrix.original.size());
    ppotri<T>(h, uplo, n, n ? matrix.data.data() : nullptr, matrix.desc, info);
    check(h, "ppotri inverse INFO", info == 0 ? 0 : 1, 0);
    matrix.preserved(
        factors, [&](int i, int j) { return uplo == 'L' ? i >= j : i <= j; },
        "ppotri opposite/parent/padding");
    if (n)
    {
        auto triangle = download(h, matrix.data.data(), matrix.original.size());
        matrix.for_each(
            [&](int i, int j, std::size_t position)
            {
                if (i >= 0 && i < n && j < n)
                {
                    if ((uplo == 'L' && i < j) || (uplo == 'U' && i > j))
                        triangle[position] = T{};
                    else if (i == j)
                        triangle[position] *= Real<T>(.5);
                }
            });
        ddla::vector<T> half(h, triangle.size()), full(h, triangle.size());
        upload(h, half.data(), triangle);
        pgeadd<T>(h, 'N', 'C', n, n, T(1), half.data(), 1, 1, matrix.desc, T(1), half.data(), 1, 1,
                  matrix.desc, full.data(), 1, 1, matrix.desc);
        inverse_residual(matrix, full.data(), matrix.original, "ppotri");
    }
    ++cases_run;
}

template <class T> void exceptional_cases(DdlaHandle_t h)
{
    const int n = 19, block = 8, zero = 11;
    Matrix<T> matrix(h, n, block, [](int i, int j)
                     { return i == j ? T(i == zero || i == n - 1 ? 0 : 1) : T{}; });
    const int count = ddla_test::m_loc(h, matrix.desc);
    std::vector<int> host_pivots(count);
    ddla::vector<int> pivots(h, count);
    for (int variant = 0; variant != 3; ++variant)
    {
        matrix.restore();
        for (int i = 0; i < count; ++i)
        {
            const int global = indx_l2g_r(matrix.desc, h, i);
            host_pivots[i] = variant == 2 ? global % block + 1 : global + 1;
        }
        upload(h, pivots.data(), host_pivots);
        int info = -1;
        if (variant == 0)
            pgetri<T>(h, n, matrix.data.data(), matrix.desc, pivots.data(), info);
        else if (variant == 1)
            pgetri_nopiv<T>(h, n, matrix.data.data(), matrix.desc, info);
        else
            pgetri_bpiv<T>(h, n, matrix.data.data(), matrix.desc, pivots.data(), info);
        check(h, "LU inverse first singular U diagonal", info == zero + 1 ? 0 : 1, 0);
    }
    for (char uplo : {'L', 'U'})
    {
        matrix.restore();
        int info = -1;
        ptrtri<T>(h, uplo, 'N', n, matrix.data.data(), matrix.desc, info);
        check(h, "ptrtri first singular diagonal", info == zero + 1 ? 0 : 1, 0);
        matrix.restore();
        ppotri<T>(h, uplo, n, matrix.data.data(), matrix.desc, info);
        check(h, "ppotri first singular factor diagonal", info == zero + 1 ? 0 : 1, 0);
    }
    Matrix<T> identity(h, 7, block, [](int i, int j) { return T(i == j); });
    const bool last = ddlaGetRank(h) == ddlaGetSize(h) - 1;
    int info = -1;
    reject(h, "pgetri one-rank metadata disagreement",
           [&]
           {
               pgetri_nopiv<T>(h, last ? identity.desc[DDLA_M_] + 1 : 7, identity.data.data(),
                               identity.desc, info);
           });
    reject(h, "ptrtri one-rank invalid uplo", [&]
           { ptrtri<T>(h, last ? 'X' : 'L', 'N', 7, identity.data.data(), identity.desc, info); });
    reject(h, "ppotri one-rank rectangular blocks",
           [&]
           {
               int desc[9];
               std::copy(identity.desc, identity.desc + 9, desc);
               if (last)
                   desc[DDLA_NB_] = block + 1;
               ppotri<T>(h, 'L', 7, identity.data.data(), desc, info);
           });
    identity.preserved(
        identity.original, [](int, int) { return false; },
        "collective rejection preserves all entries");
    pgetri_nopiv<T>(h, 7, identity.data.data(), identity.desc, info);
    check(h, "inverse recovery INFO", info == 0 ? 0 : 1, 0);
    inverse_residual(identity, identity.data.data(), identity.original, "recovery");
}

template <class T> void singular_factor_and_inverse(DdlaHandle_t h)
{
    constexpr int n = 35, block = 8;
    Matrix<T> a(h, n, block, [](int i, int j) { return T(i == j && i != 11 ? 3 : 0); });
    const int count = ddla_test::m_loc(h, a.desc);
    ddla::vector<int> piv(h, count);
    std::vector<int> poison(count, -919);
    for (int variant : {0, 2})
    {
        a.restore();
        upload(h, piv.data(), poison);
        int info = 0;
        if (variant == 0)
            pgetrf<T>(h, n, n, a.data.data(), 1, 1, a.desc, piv.data(), info);
        else
            pgetrf_bpiv<T>(h, n, n, a.data.data(), a.desc, piv.data(), info);
        check(h, "early singular factor INFO", info == 12 ? 0 : 1, 0);
        // Supply a separate singular diagonal factor to test the inverse's
        // own check without consuming a failed factorization's outputs.
        a.restore();
        upload(h, piv.data(), poison);
        info = -1;
        if (variant == 0)
            pgetri<T>(h, n, a.data.data(), a.desc, piv.data(), info);
        else
            pgetri_bpiv<T>(h, n, a.data.data(), a.desc, piv.data(), info);
        check(h, "singular inverse reports its zero diagonal", info == 12 ? 0 : 1, 0);
        a.preserved(
            a.original, [](int, int) { return false; },
            "singular inverse preserves its input factors");
        ++cases_run;
    }
}

} // namespace

int main(int argc, char **argv)
{
    ddla_test_mpi_init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    try
    {
        std::vector<std::pair<int, int>> grids{{1, size}};
        if (size > 1)
            grids.push_back({size, 1});
        for (int rows = 2; rows * rows <= size; ++rows)
            if (size % rows == 0)
            {
                grids.push_back({rows, size / rows});
                break;
            }
        for (char major : {'R', 'C'})
            for (auto [rows, cols] : grids)
            {
                DdlaHandle_t h = nullptr;
                DDLA_CHECK(ddlaInit(h, ddla_test::execution_backend));
                if (DDLA_HAS_GPU && std::getenv("DDLA_INVERSE_GPU_AWARE_MPI"))
                    DDLA_CHECK(ddlaSetCommunication(h, DdlaCommunication::MPI));
                DDLA_CHECK(ddlaSet(h, MPI_COMM_WORLD, rows, cols, major));
                if (!rank)
                    std::cout << "INVERSE_GRID " << rows << 'x' << cols << " major=" << major
                              << std::endl;
                auto type = [&](auto value)
                {
                    using T = decltype(value);
                    for (int n : {0, 1, 7, 35, 65})
                        for (int block : {8, 16})
                        {
                            for (int variant = 0; variant != 3; ++variant)
                                lu_case<T>(h, n, block, variant);
                            for (char uplo : {'L', 'U'})
                            {
                                for (bool unit : {false, true})
                                    triangular_case<T>(h, n, block, uplo, unit);
                                cholesky_case<T>(h, n, block, uplo);
                            }
                        }
                    // A descriptor block wider than the bounded inverse strip
                    // exercises multiple strips inside one diagonal block.
                    if (major == 'R' && rows == grids.back().first && cols == grids.back().second)
                    {
                        constexpr int n = 257, block = 192;
                        for (int variant = 0; variant != 3; ++variant)
                            lu_case<T>(h, n, block, variant);
                        for (char uplo : {'L', 'U'})
                        {
                            for (bool unit : {false, true})
                                triangular_case<T>(h, n, block, uplo, unit);
                            cholesky_case<T>(h, n, block, uplo);
                        }
                    }
                    // A tall grid bounds the pending row buffer and splits updates
                    // across batches, including when some process rows own no data.
                    if (major == 'R' && cols == 1 && rows > 2 && grids.back().second != 1)
                        for (char uplo : {'L', 'U'})
                            for (bool unit : {false, true})
                                triangular_case<T>(h, 257, 192, uplo, unit);
                    exceptional_cases<T>(h);
                    singular_factor_and_inverse<T>(h);
                };
                type(float{});
                type(double{});
                type(std::complex<float>{});
                type(std::complex<double>{});
                DDLA_CHECK(ddlaDestroy(h));
            }
        if (!rank)
            std::cout << "MATRIX_INVERSE_PASS ranks=" << size << " cases=" << cases_run
                      << " max_absolute_residual=" << maximum_residual << std::endl;
        MPI_Finalize();
        return 0;
    }
    catch (const std::exception &error)
    {
        std::cerr << "rank=" << rank << ' ' << error.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
