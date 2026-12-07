#include "api_grid_test_common.h"
#include "blas_pointer_mode.h"
#include "ddla_stream.h"
#include <cstring>
#include <ddla/ddla_vector.h>
#include <limits>
using namespace ddla;
using namespace api_grid_test;
namespace
{
template <class T> T val(double r, double i = 0)
{
    if constexpr (std::is_arithmetic_v<T>)
        return T(r);
    else
        return T(r, i);
}
template <class T> T conjugate(T x)
{
    if constexpr (std::is_arithmetic_v<T>)
        return x;
    else
        return std::conj(x);
}
template <class T> void one(DdlaHandle_t h, char u, bool unit, bool positive)
{
    constexpr int n = 19, ld = 24;
    using R = typename real_type<T>::type;
    std::vector<T> a(std::size_t(ld) * n), factor(std::size_t(n) * n, T(0));
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < ld; ++i) {
            const bool selected = i < n && (u == 'U' ? i <= j : i >= j);
            a[i + std::size_t(j) * ld] = val<T>(-100 - i - 31 * j, -9);
            if (selected) {
                T x = i == j ? val<T>(2 + i * .015625)
                             : val<T>(.00390625 * (i + j + 1), .001953125 * (i - j));
                if (unit && i == j)
                    x = val<T>(std::numeric_limits<R>::quiet_NaN(),
                               std::numeric_limits<R>::quiet_NaN());
                a[i + std::size_t(j) * ld] = x;
                factor[i + std::size_t(j) * n] = unit && i == j ? T(1) : x;
            }
        }
    auto before = a;
    ddla::vector<T> data(h, a.size());
    ddla::vector<int> status(h, 1);
    upload(h, data.data(), a);
    if (positive)
        potri<T>(h, u, n, data.data(), ld, status.data());
    else
        trtri<T>(h, u, unit ? 'U' : 'N', n, data.data(), ld, status.data());
    int info = -1;
    DDLA_CHECK(ddlaMemcpy(h, &info, status.data(), sizeof(int)));
    DDLA_CHECK(ddlaSynchronize(h));
    require_close(h, "local inverse INFO backend pointer", info ? 1 : 0, 0);
    auto out = download(h, data.data(), a.size());
    std::vector<T> inverse(std::size_t(n) * n, T(0)), original = factor;
    double guards = 0;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < ld; ++i) {
            const bool changed = i < n && (u == 'U' ? i <= j : i >= j) && !(unit && i == j);
            if (!changed && std::memcmp(&out[i + std::size_t(j) * ld],
                                        &before[i + std::size_t(j) * ld], sizeof(T)))
                guards = 1;
            if (i < n && (u == 'U' ? i <= j : i >= j))
                inverse[i + std::size_t(j) * n] =
                    unit && i == j ? T(1) : out[i + std::size_t(j) * ld];
        }
    require_close(h, "local inverse ignored triangle/unit/padding bits", guards, 0);
    if (positive) {
        std::fill(original.begin(), original.end(), T(0));
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i) {
                if (u == 'U' ? i > j : i < j)
                    inverse[i + std::size_t(j) * n] = conjugate(inverse[j + std::size_t(i) * n]);
                for (int k = 0; k < n; ++k)
                    original[i + std::size_t(j) * n] +=
                        u == 'U' ? conjugate(factor[k + std::size_t(i) * n]) *
                                       factor[k + std::size_t(j) * n]
                                 : factor[i + std::size_t(k) * n] *
                                       conjugate(factor[j + std::size_t(k) * n]);
            }
    }
    double error = 0;
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            T sum{};
            for (int k = 0; k < n; ++k)
                sum += original[i + std::size_t(k) * n] * inverse[k + std::size_t(j) * n];
            const double entry = double(std::abs(sum - T(i == j)));
            error = std::isfinite(entry) ? std::max(error, entry)
                                         : std::numeric_limits<double>::infinity();
        }
    require_close(h, positive ? "local POTRI residual" : "local TRTRI residual", error,
                  sizeof(R) == 4 ? 3e-5 : 3e-12);
    // This call uses a nonunit diagonal, including after the unit-NaN case.
    for (int i = 0; i < n; ++i)
        before[i + std::size_t(i) * ld] = val<T>(2 + i * .015625);
    before[7 + std::size_t(7) * ld] = T(0);
    upload(h, data.data(), before);
    if (positive)
        potri<T>(h, u, n, data.data(), ld, status.data());
    else
        trtri<T>(h, u, 'N', n, data.data(), ld, status.data());
    DDLA_CHECK(ddlaMemcpy(h, &info, status.data(), sizeof(int)));
    DDLA_CHECK(ddlaSynchronize(h));
    require_close(h, "local inverse singular INFO", info == 8 ? 0 : 1, 0);
    trtri<T>(h, u, 'N', 0, nullptr, 0, status.data());
    DDLA_CHECK(ddlaMemcpy(h, &info, status.data(), sizeof(int)));
    DDLA_CHECK(ddlaSynchronize(h));
    require_close(h, "local inverse empty INFO", info == 0 ? 0 : 1, 0);
    bool rejected = false;
    try {
        trtri<T>(h, 'X', 'N', n, data.data(), ld, status.data());
    } catch (const std::exception &) {
        rejected = true;
    }
    require_close(h, "local inverse invalid flag", rejected ? 0 : 1, 0);
}
template <class T> void type(DdlaHandle_t h)
{
    for (char u : {'U', 'L'}) {
        one<T>(h, u, false, false);
        one<T>(h, u, true, false);
        one<T>(h, u, false, true);
    }
}
} // namespace
int main(int argc, char **argv)
{
    ddla_test_mpi_init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    try {
        for (auto backend : {DdlaBackend::CPU, DdlaBackend::GPU}) {
            if (!ddlaBackendAvailable(backend))
                continue;
            DdlaHandle_t h = nullptr;
            DDLA_CHECK(ddlaInit(h, backend));
            DDLA_CHECK(ddlaSet(h, MPI_COMM_WORLD));
#if DDLA_HAS_GPU
            detail::blas_pointer_mode_t mode{};
            if (backend == DdlaBackend::GPU) {
                detail::blas_get_pointer_mode(static_cast<gpublasHandle_t>(h->blasH), mode);
                detail::blas_set_pointer_mode(static_cast<gpublasHandle_t>(h->blasH),
                                              detail::blas_pointer_mode_device());
            }
#endif
            type<float>(h);
            type<double>(h);
            type<std::complex<float>>(h);
            type<std::complex<double>>(h);
#if DDLA_HAS_GPU
            if (backend == DdlaBackend::GPU) {
                detail::blas_pointer_mode_t current{};
                detail::blas_get_pointer_mode(static_cast<gpublasHandle_t>(h->blasH), current);
                require_close(h, "local inverse preserves incoming DEVICE pointer mode",
                              current == detail::blas_pointer_mode_device() ? 0 : 1, 0);
                detail::blas_set_pointer_mode(static_cast<gpublasHandle_t>(h->blasH), mode);
            }
#endif
            DDLA_CHECK(ddlaDestroy(h));
        }
        if (!rank)
            std::cout << "TRIANGULAR_INVERSE_PASS" << std::endl;
        MPI_Finalize();
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
