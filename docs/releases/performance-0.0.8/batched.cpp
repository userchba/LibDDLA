// Single-rank, single-device reproduction driver for the 0.0.8 report.
// Build and run instructions are in README.md. Results go to stdout as CSV.
#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include <mpi.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <type_traits>
#include <vector>

using Complex = std::complex<double>;

static void require(bool ok, const char* message)
{
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        MPI_Abort(MPI_COMM_WORLD, 1);
        std::abort();
    }
}

template<class T>
void copy(ddla::DdlaHandle_t h, T* dst, const T* src, size_t count)
{
    ddla::DDLA_CHECK(ddla::ddlaMemcpy(h, dst, src, count * sizeof(T)));
    ddla::DDLA_CHECK(ddla::ddlaSynchronize(h));
}

template<class T>
struct Batch {
    ddla::vector<T> data;
    ddla::vector<T*> ptr;

    Batch(ddla::DdlaHandle_t h, int batch, size_t stride) : data(h, batch * stride), ptr(h, batch)
    {
        std::vector<T*> addresses(batch);
        for (int i = 0; i < batch; ++i) addresses[i] = data.data() + i * stride;
        copy(h, ptr.data(), addresses.data(), batch);
    }

    std::vector<T> download(ddla::DdlaHandle_t h)
    {
        std::vector<T> out(data.size());
        copy(h, out.data(), data.data(), out.size());
        return out;
    }
};

static void record(double& maximum, double value)
{
    require(std::isfinite(value), "Nonfinite error");
    maximum = std::max(maximum, value);
}

template<class T>
void measure(ddla::DdlaHandle_t gpu, ddla::DdlaHandle_t cpu, int n, int batch, int nev)
{
    constexpr bool complex = std::is_same_v<T, Complex>;
    const size_t nn = size_t(n) * n;
    std::mt19937 rng(n);
    auto sample = [&] { return std::ldexp(double(rng()), -31) - 1.0; };
    std::vector<T> input(nn);
    for (int j = 0; j < n; ++j) {
        for (int i = j; i < n; ++i) {
            const double re = sample();
            if constexpr (complex) {
                input[i+j*n] = T(re, i == j ? 0.0 : sample());
                input[j+i*n] = std::conj(input[i+j*n]);
            } else {
                input[i+j*n] = input[j+i*n] = re;
            }
        }
    }

    // A shift changes eigenvalues by a known amount and preserves the eigenvectors.
    const auto original = input;
    std::vector<double> lambda(n);
    int status = 0;
    if constexpr (complex)
        ddla::heevd<T>(cpu, 'N', 'L', n, input.data(), n, lambda.data(), &status);
    else
        ddla::syevd<T>(cpu, 'N', 'L', n, input.data(), n, lambda.data(), &status);
    require(status == 0, "CPU reference failed");

    input = original;
    Batch<T> saved(gpu, batch, nn), a(gpu, batch, nn), z(gpu, batch, n * nev);
    Batch<double> w(gpu, batch, n);
    ddla::vector<int> info(gpu, batch);
    std::vector<int> codes(batch);
    auto shift = [](int i) { return 0.01 * (i + 1); };
    for (int i = 0; i < batch; ++i) {
        for (int j = 0; j < n; ++j) input[j+j*n] = original[j+j*n] + T(shift(i));
        copy(gpu, saved.data.data() + i * nn, input.data(), nn);
    }

    double ms[5];
    for (int r = -1; r < 5; ++r) {
        copy(gpu, a.data.data(), saved.data.data(), batch * nn);
        const double start = MPI_Wtime();
        if constexpr (complex)
            ddla::heevdBatched<T>(gpu, 'V', 'L', n, nev, a.ptr.data(), n, w.ptr.data(),
                                  z.ptr.data(), n, info.data(), batch);
        else
            ddla::syevdBatched<T>(gpu, 'V', 'L', n, nev, a.ptr.data(), n, w.ptr.data(),
                                  z.ptr.data(), n, info.data(), batch);
        ddla::DDLA_CHECK(ddla::ddlaSynchronize(gpu));
        if (r >= 0) ms[r] = 1000.0 * (MPI_Wtime() - start);
        copy(gpu, codes.data(), info.data(), batch);
        for (int code : codes) require(code == 0, "Batch entry failed");
    }

    // Validate the last solve. Form AZ and Z^H Z outside the timed region.
    Batch<T> az(gpu, batch, n * nev), gram(gpu, batch, nev * nev);
    ddla::gemmBatched<T>(gpu, 'N', 'N', n, nev, n, T(1), saved.ptr.data(), n, z.ptr.data(),
                         n, T(0), az.ptr.data(), n, batch);
    ddla::gemmBatched<T>(gpu, 'C', 'N', nev, nev, n, T(1), z.ptr.data(), n, z.ptr.data(),
                         n, T(0), gram.ptr.data(), nev, batch);
    const auto eig = w.download(gpu);
    const auto vec = z.download(gpu), prod = az.download(gpu), g = gram.download(gpu);
    const double scale = std::max(std::abs(lambda.front()), std::abs(lambda.back())) + shift(batch - 1);
    double err = 0, residual = 0, orth = 0;
    for (int i = 0; i < batch; ++i) {
        const double* wi = eig.data() + i * n;
        require(std::is_sorted(wi, wi + n), "Unsorted eigenvalues");
        for (int j = 0; j < n; ++j)
            record(err, std::abs(wi[j] - (lambda[j] + shift(i))) / scale);
        for (int j = 0; j < nev; ++j) {
            const size_t col = size_t(i) * nev + j;
            double sum = 0;
            for (int r = 0; r < n; ++r) {
                const size_t p = col * n + r;
                sum += std::norm(prod[p] - vec[p] * wi[j]);
            }
            record(residual, std::sqrt(sum) / scale);
            for (int r = 0; r < nev; ++r)
                record(orth, std::abs(g[col * nev + r] - T(r == j)));
        }
    }
    require(std::max({err, residual, orth}) < 1e-10, "Accuracy check failed");
    std::printf("%c,%d,%d,%d", complex ? 'Z' : 'D', n, batch, nev);
    for (double t : ms) std::printf(",%.6f", t);
    std::printf(",%.8e,%.8e,%.8e\n", err, residual, orth);
    std::fflush(stdout);
}

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    int ranks;
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    require(ranks == 1, "Run with one MPI process");
    ddla::DdlaHandle_t gpu = nullptr, cpu = nullptr;
    ddla::DDLA_CHECK(ddla::ddlaInit(gpu, ddla::DdlaBackend::GPU));
    ddla::DDLA_CHECK(ddla::ddlaSet(gpu, MPI_COMM_WORLD));
    ddla::DDLA_CHECK(ddla::ddlaInit(cpu, ddla::DdlaBackend::CPU));
    ddla::DDLA_CHECK(ddla::ddlaSet(cpu, MPI_COMM_WORLD));
    require(ddla::ddlaGetCommunication(gpu) == ddla::DdlaCommunication::CCL, "Expected CCL");
    auto pair = [&](int n, int batch, int nev) {
        measure<double>(gpu, cpu, n, batch, nev);
        measure<Complex>(gpu, cpu, n, batch, nev);
    };
    for (int n = 128; n <= 1024; n += 128) pair(n, 32, n / 4);
    for (int batch : {32, 64}) pair(536, batch, 154);
    ddla::DDLA_CHECK(ddla::ddlaDestroy(cpu));
    ddla::DDLA_CHECK(ddla::ddlaDestroy(gpu));
    MPI_Finalize();
}
