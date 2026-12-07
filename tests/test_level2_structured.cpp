#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include "mpi_test_init.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using ddla::DdlaHandle_t;
constexpr int n = 5;
constexpr int k = 2;
enum class Storage { Dense, Band, Packed };

template <class T> using Real = typename ddla::real_type<T>::type;

template <class T>
T value(double a, double b)
{
    if constexpr (std::is_arithmetic_v<T>) return T(a);
    else return T(Real<T>(a), Real<T>(b));
}

template <class T>
T conjugate(T v)
{
    if constexpr (std::is_arithmetic_v<T>) return v;
    else return std::conj(v);
}

int index(int i, int inc)
{
    return inc < 0 ? (i - (n - 1)) * inc : i * inc;
}

template <class T>
ddla::vector<T> upload(DdlaHandle_t h, const std::vector<T>& v)
{
    ddla::vector<T> d(h, v.size());
    DDLA_CHECK(ddla::ddlaMemcpy(h, d.data(), v.data(), v.size() * sizeof(T)));
    return d;
}

template <class T>
void compare(const char* name, char uplo, const ddla::vector<T>& d, const std::vector<T>& expected)
{
    std::vector<T> actual(expected.size());
    DDLA_CHECK(ddla::ddlaMemcpy(d.handle(), actual.data(), d.data(), d.size() * sizeof(T)));
    DDLA_CHECK(ddla::ddlaSynchronize(d.handle()));
    for (std::size_t at = 0; at < actual.size(); ++at) {
        if (std::memcmp(&actual[at], &expected[at], sizeof(T)) == 0) continue;
        const auto tol = 100 * std::numeric_limits<Real<T>>::epsilon();
        if (!(std::abs(actual[at] - expected[at]) <= tol * (1 + std::abs(expected[at])))) {
            std::cerr << name << ' ' << uplo << " element " << at << ": expected "
                      << expected[at] << ", got " << actual[at] << '\n';
            throw std::runtime_error("structured Level 2 numerical mismatch");
        }
    }
}

template <class T>
struct Fixture {
    char uplo;
    bool hermitian;
    int lda;
    int incx, incy;
    T alpha = value<T>(0.75, -0.5);
    T beta = value<T>(-0.5, 0.25);
    std::vector<T> stored, logical, x, y;
    std::vector<int> location;

    Fixture(char triangle, Storage storage, bool herm, int ix, int iy)
        : uplo(triangle), hermitian(herm),
          lda(storage == Storage::Band ? k + 3 : n + 2), incx(ix), incy(iy),
          stored(storage == Storage::Packed ? n*(n+1)/2 + 3 : lda*n + 3),
          logical(n*n), x(1 + (n-1)*std::abs(ix) + 2), y(1 + (n-1)*std::abs(iy) + 2),
          location(n*n, -1)
    {
        const T poison = value<T>(std::numeric_limits<Real<T>>::quiet_NaN(), 77);
        std::fill(stored.begin(), stored.end(), poison);
        std::fill(x.begin(), x.end(), poison);
        std::fill(y.begin(), y.end(), poison);
        int packed = 0;
        for (int j = 0; j < n; ++j) {
            x[index(j, incx)] = value<T>(1.5 - 2*j, 0.5 + j);
            y[index(j, incy)] = value<T>(0.25 + j, 2 - j);
            for (int i = 0; i < n; ++i) {
                if (uplo == 'U' ? i > j : i < j) continue;
                int slot = j*lda + i;
                if (storage == Storage::Band) {
                    if (std::abs(i-j) > k) continue;
                    slot = j*lda + i-j + (uplo == 'U' ? k : 0);
                } else if (storage == Storage::Packed) {
                    slot = packed++;
                }
                location[i+j*n] = slot;
                const T a = value<T>(2*i-j+1, 0.75+i+j);
                stored[slot] = a;
                logical[i+j*n] = herm && i == j ? T(std::real(a)) : a;
                if (i != j) logical[j+i*n] = herm ? conjugate(a) : a;
            }
        }
    }
};

template <class T, class Run>
void matvec(DdlaHandle_t h, const char* name, const Fixture<T>& f, Run run)
{
    auto a = upload(h, f.stored);
    auto x = upload(h, f.x);
    auto y = upload(h, f.y);
    run(a.data(), x.data(), y.data());
    auto expected = f.y;
    for (int i = 0; i < n; ++i) {
        T sum = 0;
        for (int j = 0; j < n; ++j)
            sum += f.logical[i+j*n] * f.x[index(j, f.incx)];
        expected[index(i, f.incy)] = f.alpha * sum + f.beta * f.y[index(i, f.incy)];
    }
    compare(name, f.uplo, y, expected);
    compare(name, f.uplo, a, f.stored);
}

template <class T, class Run>
void update(DdlaHandle_t h, const char* name, const Fixture<T>& f, int rank, Run run)
{
    auto a = upload(h, f.stored);
    auto x = upload(h, f.x);
    auto y = upload(h, f.y);
    run(a.data(), x.data(), y.data());
    auto expected = f.stored;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            int at = f.location[i+j*n];
            if (at < 0) continue;
            T xi = f.x[index(i, f.incx)], xj = f.x[index(j, f.incx)];
            T yi = f.y[index(i, f.incy)], yj = f.y[index(j, f.incy)];
            T v = f.logical[i+j*n];
            if (rank == 1)
                v += f.hermitian ? std::real(f.alpha)*xi*conjugate(xj) : f.alpha*xi*xj;
            else if (f.hermitian)
                v += f.alpha*xi*conjugate(yj) + conjugate(f.alpha)*yi*conjugate(xj);
            else
                v += f.alpha*(xi*yj + yi*xj);
            expected[at] = f.hermitian && i == j ? T(std::real(v)) : v;
        }
    }
    compare(name, f.uplo, a, expected);
}

template <class T>
void run(DdlaHandle_t h, char u, int ix, int iy)
{
    constexpr bool complex = !std::is_arithmetic_v<T>;
    Fixture<T> dense(u, Storage::Dense, false, ix, iy);
    Fixture<T> packed(u, Storage::Packed, complex, ix, iy);
    Fixture<T> band(u, Storage::Band, complex, ix, iy);
    const T alpha = dense.alpha, beta = dense.beta;
    matvec(h, "symv", dense, [&](T* a, T* x, T* y) {
        ddla::symv(h, u, n, alpha, a, dense.lda, x, ix, beta, y, iy);
    });
    update(h, "syr", dense, 1, [&](T* a, T* x, T*) {
        ddla::syr(h, u, n, alpha, x, ix, a, dense.lda);
    });
    update(h, "syr2", dense, 2, [&](T* a, T* x, T* y) {
        ddla::syr2(h, u, n, alpha, x, ix, y, iy, a, dense.lda);
    });
    if constexpr (complex) {
        Fixture<T> herm(u, Storage::Dense, true, ix, iy);
        matvec(h, "hbmv", band, [&](T* a, T* x, T* y) {
            ddla::hbmv(h, u, n, k, alpha, a, band.lda, x, ix, beta, y, iy);
        });
        matvec(h, "hpmv", packed, [&](T* a, T* x, T* y) {
            ddla::hpmv(h, u, n, alpha, a, x, ix, beta, y, iy);
        });
        update(h, "her", herm, 1, [&](T* a, T* x, T*) {
            ddla::her(h, u, n, std::real(alpha), x, ix, a, herm.lda);
        });
        update(h, "hpr", packed, 1, [&](T* a, T* x, T*) {
            ddla::hpr(h, u, n, std::real(alpha), x, ix, a);
        });
        update(h, "hpr2", packed, 2, [&](T* a, T* x, T* y) {
            ddla::hpr2(h, u, n, alpha, x, ix, y, iy, a);
        });
    } else {
        matvec(h, "sbmv", band, [&](T* a, T* x, T* y) {
            ddla::sbmv(h, u, n, k, alpha, a, band.lda, x, ix, beta, y, iy);
        });
        matvec(h, "spmv", packed, [&](T* a, T* x, T* y) {
            ddla::spmv(h, u, n, alpha, a, x, ix, beta, y, iy);
        });
        update(h, "spr", packed, 1, [&](T* a, T* x, T*) {
            ddla::spr(h, u, n, alpha, x, ix, a);
        });
        update(h, "spr2", packed, 2, [&](T* a, T* x, T* y) {
            ddla::spr2(h, u, n, alpha, x, ix, y, iy, a);
        });
    }
}
} // namespace

int main(int argc, char** argv)
{
    ddla_test_mpi_init(&argc, &argv);
    int status = 0;
    ddla::DdlaHandle_t h = nullptr;
    try {
        const auto backend = argc > 1 && std::string(argv[1]) == "--gpu"
                           ? ddla::DdlaBackend::GPU : ddla::DdlaBackend::CPU;
        DDLA_CHECK(ddla::ddlaInit(h, backend));
        DDLA_CHECK(ddla::ddlaSet(h, MPI_COMM_SELF, 1, 1));
        for (char u : {'U', 'L'}) {
            for (int ix : {-2, 2}) {
                for (int iy : {-3, 3}) {
                    run<float>(h, u, ix, iy);
                    run<double>(h, u, ix, iy);
                    run<std::complex<float>>(h, u, ix, iy);
                    run<std::complex<double>>(h, u, ix, iy);
                }
            }
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        status = 1;
    }
    if (h) DDLA_CHECK(ddla::ddlaDestroy(h));
    MPI_Finalize();
    return status;
}
