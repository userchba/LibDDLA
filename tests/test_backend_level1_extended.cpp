#include "mpi_test_init.h"
#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include "ddla_connector.h"
#include "ddla_stream.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
using namespace ddla;

void require(bool good, const char* message)
{
    if (!good) throw std::runtime_error(message);
}

template <typename T>
T value(double real, double imaginary = 0)
{
    if constexpr (std::is_same_v<T, std::complex<float>> ||
                  std::is_same_v<T, std::complex<double>>)
        return T(real, imaginary);
    else return T(real);
}

template <typename T>
T conjugate(T x)
{
    if constexpr (std::is_same_v<T, std::complex<float>> ||
                  std::is_same_v<T, std::complex<double>>) return std::conj(x);
    else return x;
}

template <typename T>
double abs1(T x)
{
    if constexpr (std::is_same_v<T, std::complex<float>> ||
                  std::is_same_v<T, std::complex<double>>)
        return std::abs(x.real()) + std::abs(x.imag());
    else return std::abs(x);
}

template <typename T>
void near(T actual, T expected, const char* label)
{
    using R = typename real_type<T>::type;
    const double bound = 128 * std::numeric_limits<R>::epsilon() *
                         std::max(1.0, double(std::abs(expected)));
    require(std::isfinite(double(std::abs(actual))) && std::abs(actual - expected) <= bound, label);
}

template <typename T>
void upload(DdlaHandle_t h, ddla::vector<T>& dst, const std::vector<T>& src)
{
    dst.resize(src.size());
    DDLA_CHECK(ddlaMemcpy(h, dst.data(), src.data(), src.size() * sizeof(T)));
}

template <typename T>
std::vector<T> download(DdlaHandle_t h, const ddla::vector<T>& src)
{
    std::vector<T> result(src.size());
    DDLA_CHECK(ddlaMemcpy(h, result.data(), src.data(), src.size() * sizeof(T)));
    DDLA_CHECK(ddlaSynchronize(h));
    return result;
}

template <typename T>
void same_bytes(const std::vector<T>& actual, const std::vector<T>& expected, const char* label)
{
    require(actual.size() == expected.size() &&
            std::memcmp(actual.data(), expected.data(), actual.size() * sizeof(T)) == 0, label);
}

// New host-coefficient/index interfaces must restore an incoming DEVICE mode;
// result-pointer operations must use DEVICE irrespective of that incoming mode.
struct PointerMode {
    DdlaHandle_t h;
#if DDLA_HAS_GPU
    gpublasPointerMode_t saved = GPUBLAS_POINTER_MODE_HOST;
#endif
    explicit PointerMode(DdlaHandle_t handle) : h(handle)
    {
#if DDLA_HAS_GPU
        if (h->backend == DdlaBackend::GPU) {
            auto bh = static_cast<gpublasHandle_t>(h->blasH);
            BLAS_CHECK(gpublasGetPointerMode(bh, &saved));
            BLAS_CHECK(gpublasSetPointerMode(bh, GPUBLAS_POINTER_MODE_DEVICE));
        }
#endif
    }
    void check() const
    {
#if DDLA_HAS_GPU
        if (h->backend == DdlaBackend::GPU) {
            gpublasPointerMode_t current;
            BLAS_CHECK(gpublasGetPointerMode(static_cast<gpublasHandle_t>(h->blasH), &current));
            require(current == GPUBLAS_POINTER_MODE_DEVICE, "local primitive changed incoming pointer mode");
        }
#endif
    }
    ~PointerMode()
    {
#if DDLA_HAS_GPU
        if (h->backend == DdlaBackend::GPU)
            (void)gpublasSetPointerMode(static_cast<gpublasHandle_t>(h->blasH), saved);
#endif
    }
};

template <typename T>
void check_copy(DdlaHandle_t h)
{
    constexpr int n = 6, incx = 2, incy = 3;
    std::vector<T> x(2 * n + 3, T(-83)), y(3 * n + 3, T(91));
    for (int i = 0; i < n; ++i) x[1 + i * incx] = T(i - 3);
    if constexpr (!std::is_same_v<T, int>) {
        x[1] = T(-0.0);
        x[3] = value<T>(std::numeric_limits<typename real_type<T>::type>::quiet_NaN(), 2);
    }
    auto expected = y;
    for (int i = 0; i < n; ++i) expected[1 + i * incy] = x[1 + i * incx];
    ddla::vector<T> dx(h), dy(h);
    upload(h, dx, x);
    upload(h, dy, y);
    PointerMode mode(h);
    copy<T>(h, n, dx.data() + 1, incx, dy.data() + 1, incy);
    mode.check();
    same_bytes(download(h, dy), expected, "strided COPY changed payload or parent guards");
    same_bytes(download(h, dx), x, "COPY changed its source");
    copy<T>(h, 0, nullptr, 0, nullptr, 0);
    mode.check();
    bool rejected = false;
    try { copy<T>(h, 1, dx.data(), 0, dy.data(), 1); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "COPY accepted a zero nonempty stride");
    mode.check();
}

template <typename T>
void check_arithmetic(DdlaHandle_t h)
{
    using R = typename real_type<T>::type;
    constexpr int n = 6, incx = 2, incy = 3;
    std::vector<T> x(2 * n + 3, value<T>(-83, 7)), y(3 * n + 3, value<T>(91, -9));
    for (int i = 0; i < n; ++i) {
        x[1 + i * incx] = value<T>((i - 2) * .75, (i % 3 - 1) * .25);
        y[1 + i * incy] = value<T>((i + 1) * -.5, (i % 2 + 1) * .125);
    }
    ddla::vector<T> dx(h), dy(h), dot_result(h, 1);
    ddla::vector<R> sum_result(h, 1);
    upload(h, dx, x);
    upload(h, dy, y);
    PointerMode mode(h);
    T dot_reference = 0;
    R sum_reference = 0;
    int minimum = 0;
    for (int i = 0; i < n; ++i) {
        dot_reference += x[1 + i * incx] * y[1 + i * incy];
        sum_reference += R(abs1(x[1 + i * incx]));
        if (abs1(x[1 + i * incx]) < abs1(x[1 + minimum * incx])) minimum = i;
    }
    dotu<T>(h, n, dx.data() + 1, incx, dy.data() + 1, incy, dot_result.data());
    mode.check();
    near(download(h, dot_result)[0], dot_reference, "DOTU result or backend pointer domain");
    asum<T>(h, n, dx.data() + 1, incx, sum_result.data());
    mode.check();
    near(download(h, sum_result)[0], sum_reference, "ASUM result or backend pointer domain");
    int index = -1;
    iamin<T>(h, n, dx.data() + 1, incx, index);
    mode.check();
    require(index == minimum + 1, "IAMIN did not return the one-based local HOST index");
    same_bytes(download(h, dx), x, "reductions changed source X");
    same_bytes(download(h, dy), y, "DOTU changed source Y");

    const R c = R(.8);
    const T s = value<T>(.3, .2);
    auto rx = x, ry = y;
    for (int i = 0; i < n; ++i) {
        rx[1 + i * incx] = c * x[1 + i * incx] + s * y[1 + i * incy];
        ry[1 + i * incy] = c * y[1 + i * incy] - conjugate(s) * x[1 + i * incx];
    }
    rot<T>(h, n, dx.data() + 1, incx, dy.data() + 1, incy, c, s);
    mode.check();
    const auto ax = download(h, dx), ay = download(h, dy);
    for (std::size_t i = 0; i < x.size(); ++i) near(ax[i], rx[i], "ROT X or parent guards");
    for (std::size_t i = 0; i < y.size(); ++i) near(ay[i], ry[i], "ROT Y or parent guards");

    if constexpr (std::is_same_v<T, std::complex<R>>) {
        upload(h, dx, x);
        scal<T, R>(h, n, R(-.75), dx.data() + 1, incx);
        mode.check();
        const auto scaled = download(h, dx);
        auto reference = x;
        for (int i = 0; i < n; ++i) reference[1 + i * incx] *= R(-.75);
        for (std::size_t i = 0; i < x.size(); ++i) near(scaled[i], reference[i], "mixed real SCAL or guards");
        scal<T, R>(h, 0, R(2), nullptr, 0);
        mode.check();
    }

    asum<T>(h, 0, nullptr, 0, sum_result.data());
    mode.check();
    require(download(h, sum_result)[0] == R(0), "empty ASUM did not write backend zero");
    dotu<T>(h, 0, nullptr, 0, nullptr, 0, dot_result.data());
    mode.check();
    require(download(h, dot_result)[0] == T(0), "empty DOTU did not write backend zero");
    iamin<T>(h, 0, nullptr, 0, index);
    mode.check();
    require(index == 0, "empty IAMIN did not return zero");
    rot<T>(h, 0, nullptr, 0, nullptr, 0, c, s);
    mode.check();
    bool rejected = false;
    try { asum<T>(h, 1, nullptr, 1, sum_result.data()); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "ASUM accepted null nonempty source");
    rejected = false;
    try { dotu<T>(h, -1, nullptr, 0, nullptr, 0, dot_result.data()); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "DOTU accepted negative length");
    mode.check();
}

template <typename T>
void check_rotg(DdlaHandle_t h)
{
    using R = typename real_type<T>::type;
    const T a = value<T>(3, .75), b = value<T>(-4, .5);
    ddla::vector<T> input(h);
    ddla::vector<R> cosine(h, 1);
    upload(h, input, std::vector<T>{a, b, T(0)});
    PointerMode mode(h);
    rotg<T>(h, input.data(), input.data() + 1, cosine.data(), input.data() + 2);
    mode.check();
    const auto result = download(h, input);
    const R c = download(h, cosine)[0];
    const T s = result[2];
    near(c * a + s * b, result[0], "ROTG generated incorrect first component");
    near(c * b - conjugate(s) * a, T(0), "ROTG did not eliminate second component");
    near(c * c + R(std::norm(s)), R(1), "ROTG rotation is not normalized");
    bool rejected = false;
    try { rotg<T>(h, nullptr, input.data(), cosine.data(), input.data() + 2); }
    catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "ROTG accepted null scalar pointer");
    mode.check();
}

template <typename R>
void check_modified_rotations(DdlaHandle_t h)
{
    constexpr int n = 4, incx = 2, incy = 3;
    std::vector<R> x(2 * n + 3, R(-83)), y(3 * n + 3, R(91));
    for (int i = 0; i < n; ++i) { x[1 + i * incx] = R(i + 1); y[1 + i * incy] = R(2 - i); }
    ddla::vector<R> dx(h), dy(h);
    PointerMode mode(h);
    for (R flag : {R(-2), R(-1), R(0), R(1)}) {
        const R p[5] = {flag, R(.7), R(-.2), R(.3), R(.6)};
        R h11 = p[1], h21 = p[2], h12 = p[3], h22 = p[4];
        if (flag == R(-2)) { h11 = h22 = R(1); h12 = h21 = R(0); }
        if (flag == R(0)) h11 = h22 = R(1);
        if (flag == R(1)) { h12 = R(1); h21 = R(-1); }
        auto rx = x, ry = y;
        for (int i = 0; i < n; ++i) {
            rx[1 + i * incx] = h11 * x[1 + i * incx] + h12 * y[1 + i * incy];
            ry[1 + i * incy] = h21 * x[1 + i * incx] + h22 * y[1 + i * incy];
        }
        upload(h, dx, x);
        upload(h, dy, y);
        rotm<R>(h, n, dx.data() + 1, incx, dy.data() + 1, incy, p);
        mode.check();
        const auto ax = download(h, dx), ay = download(h, dy);
        for (std::size_t i = 0; i < x.size(); ++i) near(ax[i], rx[i], "ROTM X/flag/guard");
        for (std::size_t i = 0; i < y.size(); ++i) near(ay[i], ry[i], "ROTM Y/flag/guard");
    }
    rotm<R>(h, 0, nullptr, 0, nullptr, 0, nullptr);
    mode.check();

    // Exact flag-zero reference: H21=-1/2,H12=1/2,U=5/4.
    ddla::vector<R> scalars(h);
    upload(h, scalars, std::vector<R>{R(1), R(1), R(2), R(1), R(0), R(0), R(0), R(0), R(0)});
    rotmg<R>(h, scalars.data(), scalars.data() + 1, scalars.data() + 2,
             scalars.data() + 3, scalars.data() + 4);
    mode.check();
    const auto result = download(h, scalars);
    near(result[0], R(.8), "ROTMG D1");
    near(result[1], R(.8), "ROTMG D2");
    near(result[2], R(2.5), "ROTMG X1");
    near(result[3], R(1), "ROTMG changed Y1 input");
    near(result[4], R(0), "ROTMG flag");
    near(result[6], R(-.5), "ROTMG H21");
    near(result[7], R(.5), "ROTMG H12");
}

void check_backend(DdlaHandle_t h)
{
    check_copy<int>(h);
    check_copy<float>(h);
    check_copy<double>(h);
    check_copy<std::complex<float>>(h);
    check_copy<std::complex<double>>(h);
    check_arithmetic<float>(h);
    check_arithmetic<double>(h);
    check_arithmetic<std::complex<float>>(h);
    check_arithmetic<std::complex<double>>(h);
    check_rotg<float>(h);
    check_rotg<double>(h);
    check_rotg<std::complex<float>>(h);
    check_rotg<std::complex<double>>(h);
    check_modified_rotations<float>(h);
    check_modified_rotations<double>(h);
}
} // namespace

int main(int argc, char** argv)
{
    ddla_test_mpi_init(&argc, &argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    int failures = 0;
    for (auto backend : {ddla::DdlaBackend::CPU, ddla::DdlaBackend::GPU}) {
        if (!ddla::ddlaBackendAvailable(backend)) continue;
        ddla::DdlaHandle_t h = nullptr;
        try {
            ddla::DDLA_CHECK(ddla::ddlaInit(h, backend));
            ddla::DDLA_CHECK(ddla::ddlaSet(h, MPI_COMM_WORLD));
            check_backend(h);
        } catch (const std::exception& error) {
            std::cerr << "rank " << rank << " backend " << int(backend) << ": " << error.what() << '\n';
            failures = 1;
        }
        if (h) (void)ddla::ddlaDestroy(h);
    }
    int total = 0;
    MPI_Allreduce(&failures, &total, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (rank == 0) std::cout << "test_backend_level1_extended " << (total ? "failed" : "passed") << '\n';
    MPI_Finalize();
    return total ? 1 : 0;
}
