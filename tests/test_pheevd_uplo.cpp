#include "api_grid_test_common.h"
#include "mpi_datatype.h"

#include <complex>
#include <cstring>
#include <limits>
#include <type_traits>

using namespace api_grid_test;

namespace {
constexpr int n = 11;
constexpr int nb = 4;

template<class T>
T adjoint(T x)
{
    if constexpr (std::is_arithmetic_v<T>) return x;
    else return std::conj(x);
}

template<class T>
T phase(int i)
{
    if constexpr (std::is_arithmetic_v<T>) return T(i % 2 ? -1 : 1);
    else {
        const T phases[] = {T(1), T(0, 1), T(-1), T(0, -1)};
        return phases[i % 4];
    }
}

// A = Q diag(1,...,n) Q^H, Q = I - 2 p p^H / n, |p_i|=1.
template<class T>
T entry(int i, int j)
{
    return T(i == j ? i + 1 : 0) + T(2.0 * (n - 1 - i - j) / n) * phase<T>(i) * adjoint(phase<T>(j));
}

void accumulate_error(double& worst, double error)
{
    worst = std::isfinite(error) ? std::max(worst, error) : std::numeric_limits<double>::infinity();
}

template<class T, class Solve>
void run_case(const DdlaHandle_t& h, Solve solve, char uplo, char job, int nev, bool test_alias)
{
    using R = typename ddla::real_type<T>::type;
    int da[DDLA_DLEN_], dz[DDLA_DLEN_];
    DDLA_CHECK(ddlaDescInit(da, h, n+2, n+1, nb, nb, 0, 0));
    DDLA_CHECK(ddlaDescInit(dz, h, n+2, n+1, nb, nb, 0, 0));
    da[DDLA_LLD_] += 3;
    dz[DDLA_LLD_] += 2;
    const int ald = da[DDLA_LLD_], zld = dz[DDLA_LLD_];
    const int cols = ddla_test::n_loc(h, da);
    const R nan = std::numeric_limits<R>::quiet_NaN();
    auto stored = [uplo](int i, int j) {
        return i < n && j < n && (uplo == 'U' ? i <= j : i >= j);
    };
    std::vector<T> input(local_size(h, da));
    for (int c = 0; c < cols; ++c) {
        const int j = indx_l2g_c(da, h, c);
        for (int r = 0; r < ald; ++r) {
            const int i = indx_l2g_r(da, h, r);
            auto& value = input[r + std::size_t(c)*ald];
            value = T(321 + i + 31*j);
            if (stored(i, j)) value = entry<T>(i, j);
            else if (i < n && j < n && (i+j)%2) value = T(nan);
        }
    }
    DeviceBuffer<T> a(h, input.size()), z(h, local_size(h, dz));
    std::vector<T> before_z(z.count, T(-3456));
    upload(h, a.ptr, input);
    upload(h, z.ptr, before_z);
    std::vector<R> w(n);
    int info = -1;
    if (test_alias) {
        // Only rank zero overlaps. Every rank must reject before A is changed.
        expect_invalid(h, "A/Z overlap", [&] {
            solve(h, 'V', uplo, n, n, a.ptr, da, w.data(),
                  ddlaGetRank(h) == 0 ? a.ptr + 1 : z.ptr, dz, info);
        });
        const auto after = download(h, a.ptr, input.size());
        require_close(h, "A unchanged on overlap", after.empty() ||
                      std::memcmp(input.data(), after.data(), after.size()*sizeof(T)) == 0 ? 0 : 1, 0);
    }
    const int vectors = job == 'V' ? nev : 0;
    solve(h, job, uplo, n, nev, a.ptr, da, w.data(), vectors ? z.ptr : nullptr, vectors ? dz : nullptr, info);
    require_close(h, "strict UPLO info", info == 0 ? 0 : 1, 0);
    const auto after = download(h, a.ptr, input.size());
    bool changed = false;
    for (int c = 0; c < cols; ++c) {
        for (int r = 0; r < ald; ++r) {
            if (stored(indx_l2g_r(da, h, r), indx_l2g_c(da, h, c))) continue;
            const auto at = r + std::size_t(c)*ald;
            changed |= std::memcmp(&after[at], &input[at], sizeof(T)) != 0;
        }
    }
    require_close(h, "opposite triangle, parent and LLD padding", changed ? 1 : 0, 0);
    double err = 0;
    for (int j = 0; j < n; ++j) accumulate_error(err, std::abs(double(w[j])-double(j+1)));
    const double tol = 100 * n * std::numeric_limits<R>::epsilon();
    require_close(h, "known eigenvalues", err, tol);

    const auto local = download(h, z.ptr, before_z.size());
    std::vector<T> q(n*vectors);
    changed = false;
    for (int c = 0; c < cols; ++c) {
        const int j = indx_l2g_c(dz, h, c);
        for (int r = 0; r < zld; ++r) {
            const int i = indx_l2g_r(dz, h, r);
            const auto at = r + std::size_t(c)*zld;
            if (i < n && j < vectors) q[i+j*n] = local[at];
            else changed |= std::memcmp(&local[at], &before_z[at], sizeof(T)) != 0;
        }
    }
    require_close(h, "Z parent, unrequested columns and padding", changed ? 1 : 0, 0);
    if (!vectors) return;
    MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, q.data(), n*vectors, ddla::detail::mpi_datatype<T>(),
                            MPI_SUM, ddlaGetCommunicator(h)));
    double residual = 0, orthogonality = 0;
    for (int j = 0; j < vectors; ++j) {
        for (int i = 0; i < n; ++i) {
            T r = -w[j]*q[i+j*n];
            for (int k = 0; k < n; ++k) r += entry<T>(i,k)*q[k+j*n];
            accumulate_error(residual, std::abs(r));
        }
        for (int k = 0; k <= j; ++k) {
            T dot = T(k == j ? -1 : 0);
            for (int i = 0; i < n; ++i) dot += adjoint(q[i+k*n])*q[i+j*n];
            accumulate_error(orthogonality, std::abs(dot));
        }
    }
    require_close(h, "A Z - Z Lambda", residual, n*tol);
    require_close(h, "Z^H Z - I", orthogonality, tol);
}

template<class T>
void check_type(const DdlaHandle_t& h)
{
    using R = typename ddla::real_type<T>::type;
    using Solve = void (*)(const DdlaHandle_t&, char, char, int, int, T*, const int*, R*, T*, const int*, int&);
    const Solve methods[] = {ddla::pheevd_uplo<T>, ddla::pheevd_one_stage_uplo<T>, ddla::pheevd_two_stage_uplo<T>};
    for (auto solve : methods) {
        for (char uplo : {'L','U'}) {
            run_case<T>(h, solve, uplo, 'N', n, uplo == 'L');
            run_case<T>(h, solve, uplo, 'V', 3, false);
            run_case<T>(h, solve, uplo, 'V', n, false);
        }
    }
}
} // namespace

int main(int argc, char** argv)
{
    return run_grid_test(argc, argv, "test_pheevd_uplo", [](const DdlaHandle_t& h, const Shape&) {
        check_type<float>(h);
        check_type<double>(h);
        check_type<std::complex<float>>(h);
        check_type<std::complex<double>>(h);
    });
}
