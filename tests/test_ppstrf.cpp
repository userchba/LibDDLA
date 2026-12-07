#include "api_grid_test_common.h"

#include <array>
#include <cstring>
#include <iomanip>
#include <stdexcept>
#include <type_traits>

using namespace ddla;
using api_grid_test::DeviceBuffer;
using api_grid_test::check_ddla_sync;
using api_grid_test::download;
using api_grid_test::upload;

namespace {

struct Slab {
    int rows;
    int first;

    Slab(int n, int rank, int size)
        : rows(n / size + (rank < n % size)),
          first(rank * (n / size) + std::min(rank, n % size))
    {}
};

template <typename T>
T scalar(double re, double im = 0)
{
    if constexpr (std::is_arithmetic_v<T>) return T(re);
    else return T(re, im);
}

template <typename T>
T conj_value(T x)
{
    if constexpr (std::is_arithmetic_v<T>) return x;
    else return std::conj(x);
}

void verify(const DdlaHandle_t& handle, bool ok, const char* label)
{
    int errors = ok ? 0 : 1;
    MPI_Allreduce(MPI_IN_PLACE, &errors, 1, MPI_INT, MPI_SUM,
                  ddlaGetCommunicator(handle));
    if (errors != 0) {
        if (ddlaGetRank(handle) == 0)
            std::cerr << "FAIL ppstrf " << label << " on " << errors << " rank(s)\n";
        MPI_Abort(ddlaGetCommunicator(handle), 1);
    }
}

template <typename T>
T gram_factor(int i, int k)
{
    if (i < k) return {};
    if (i == k) return T(4 - k);
    return scalar<T>((1 + (i + k) % 3) / 16.0, (i - k) % 2 ? 0.125 : -0.125);
}

template <typename T>
T gram(int i, int j, int first = 0)
{
    T value{};
    for (int k = first; k < 4; ++k)
        value += gram_factor<T>(i, k) * conj_value(gram_factor<T>(j, k));
    return value;
}

template <typename T, typename Input, typename Residual>
void check_case(const DdlaHandle_t& handle, char uplo, const char* label,
                int n, int cap, double tolerance, const std::vector<int>& pivots,
                Input input, Residual expected_residual, bool expect_breakdown = false)
{
    int pr = 0, pc = 0;
    ddlaGetGridDims(handle, pr, pc);
    const int me = ddlaGetRank(handle);
    const int ranks = pr * pc;
    const Slab slab(n, me, ranks);
    const int ldl = std::max(1, slab.rows) + 2;
    const int expected_rank = static_cast<int>(pivots.size());
    const T sentinel = scalar<T>(-73, 13);
    const T poison = scalar<T>(std::numeric_limits<double>::quiet_NaN(), 37);

    // Shift the source coordinates and use unequal blocks, parent extents,
    // and leading-dimension padding to exercise all element mappings.
    int desc[DDLA_DLEN_];
    DDLA_CHECK(ddlaDescInit(desc, handle, n + 3, n + 4, 3, 2, pr - 1, pc - 1));
    desc[DDLA_LLD_] += 2;
    const int rows = ddla_test::m_loc(handle, desc);
    const int cols = ddla_test::n_loc(handle, desc);
    const int lda = desc[DDLA_LLD_];
    std::vector<T> host_a(std::size_t(lda) * cols, sentinel);
    for (int j = 0; j < cols; ++j) {
        const int gj = indx_l2g_c(desc, handle, j);
        for (int i = 0; i < rows; ++i) {
            const int gi = indx_l2g_r(desc, handle, i);
            if (gi < n && gj < n) {
                const bool stored = uplo == 'L' ? gi >= gj : gi <= gj;
                host_a[i + std::size_t(j) * lda] = stored ? input(gi, gj) : poison;
            }
        }
    }
    const std::vector<T> initial_l(std::size_t(ldl) * (cap + 1), sentinel);
    DeviceBuffer<T> a(handle, host_a.size());
    DeviceBuffer<T> l(handle, initial_l.size());
    upload(handle, a.ptr, host_a);
    upload(handle, l.ptr, initial_l);
    check_ddla_sync(handle);

    std::vector<int> piv(cap + 1, -73);
    double trace = -1;
    int rank = -1, info = -1;
    ppstrf(handle, uplo, n, n == 0 ? nullptr : a.ptr, desc,
           cap, cap == 0 || slab.rows == 0 ? nullptr : l.ptr, ldl, tolerance,
           cap == 0 ? nullptr : piv.data(), rank, trace, info);

    if (rank != expected_rank || (expect_breakdown ? info <= 0 : info != 0)) {
        std::cerr << label << " rank=" << rank << " expected_rank=" << expected_rank
                  << " info=" << info << " trace=" << trace << '\n';
    }
    verify(handle, rank == expected_rank && (expect_breakdown ? info > 0 : info == 0),
           label);
    verify(handle, std::equal(pivots.begin(), pivots.end(), piv.begin()) &&
                   std::all_of(piv.begin() + rank, piv.end(), [](int i) { return i == -73; }),
           "pivot indices and untouched suffix");

    const auto final_a = download(handle, a.ptr, host_a.size());
    const auto final_l = download(handle, l.ptr, initial_l.size());
    verify(handle, host_a.empty() ||
        std::memcmp(final_a.data(), host_a.data(), host_a.size() * sizeof(T)) == 0,
        "input preserved, including inactive triangle and padding");
    bool guards_intact = true;
    for (int k = 0; k <= cap; ++k) {
        const int first_guard = k < rank ? slab.rows : 0;
        for (int i = first_guard; i < ldl; ++i)
            guards_intact &= final_l[i + std::size_t(k) * ldl] == sentinel;
    }
    verify(handle, guards_intact, "output padding and unused columns");
    if (expect_breakdown) return;

    // Gather only the tiny fixture factor to compare with an independently
    // constructed residual matrix. The benchmark never gathers either matrix.
    std::vector<int> offsets(ranks), counts(ranks);
    for (int r = 0; r < ranks; ++r) {
        const Slab owned(n, r, ranks);
        offsets[r] = owned.first * sizeof(T);
        counts[r] = owned.rows * sizeof(T);
    }
    std::vector<T> factor(std::size_t(n) * rank);
    for (int k = 0; k < rank; ++k) {
        MPI_Allgatherv(final_l.data() + std::size_t(k) * ldl, counts[me], MPI_BYTE,
                       factor.data() + std::size_t(k) * n, counts.data(), offsets.data(),
                       MPI_BYTE, ddlaGetCommunicator(handle));
    }
    double want_trace = 0;
    double worst = 0;
    for (int j = 0; j < n; ++j) {
        want_trace += std::real(expected_residual(j, j));
        for (int i = 0; i < n; ++i) {
            T product{};
            for (int k = 0; k < rank; ++k)
                product += factor[i + std::size_t(k) * n] *
                           conj_value(factor[j + std::size_t(k) * n]);
            const T want = input(i, j) - expected_residual(i, j);
            const double error = std::abs(product - want) / (1.0 + std::abs(want));
            worst = std::isfinite(error) ? std::max(worst, error)
                                         : std::numeric_limits<double>::infinity();
        }
    }
    const bool single = std::is_same_v<T, float> || std::is_same_v<T, std::complex<float>>;
    const double error_limit = single ? 4e-6 : 3e-13;
    if (!(worst <= error_limit) || !(std::abs(trace - want_trace) <= error_limit * (1 + want_trace)))
        std::cerr << label << " reconstruction error=" << worst
                  << " trace=" << trace << " expected_trace=" << want_trace << '\n';
    verify(handle, worst <= error_limit, "factor reconstruction");
    verify(handle, std::abs(trace - want_trace) <= error_limit * (1 + want_trace),
           "residual trace");
}

template <typename T>
void all_types_case(const DdlaHandle_t& handle, char uplo)
{
    const auto zero = [](int, int) { return T{}; };
    const auto full = [](int i, int j) { return gram<T>(i, j); };
    const auto tail = [](int i, int j) { return gram<T>(i, j, 2); };
    const bool single = std::is_same_v<T, float> || std::is_same_v<T, std::complex<float>>;
    check_case<T>(handle, uplo, "rank-four Gram matrix", 17, 9, single ? 1e-5 : 1e-13,
                  {1, 2, 3, 4},
                  full, zero);
    check_case<T>(handle, uplo, "capacity reached", 17, 2, 0, {1, 2}, full, tail);
    check_case<T>(handle, uplo, "capacity zero", 17, 0, 0, {}, full, full);
    const auto one = [](int, int) { return T(4); };
    check_case<T>(handle, uplo, "one row with empty slabs", 1, 1, 0, {1}, one, zero);
    check_case<T>(handle, uplo, "stop before selecting", 1, 1, 4, {}, one, one);
    check_case<T>(handle, uplo, "zero-size matrix", 0, 0, 0, {}, zero, zero);
    check_case<T>(handle, uplo, "zero matrix", 5, 5, 0, {}, zero, zero);
    const auto negative = [](int i, int j) { return i == j ? T(-1) : T{}; };
    check_case<T>(handle, uplo, "negative diagonal", 3, 3, 0, {}, negative, zero, true);
}

void special_cases(const DdlaHandle_t& handle, char uplo)
{
    const auto diagonal = [](int i, int j) { return i != j ? 0 : (i == 0 ? 4 : .5); };
    const auto tail = [](int i, int j) { return i == j && i >= 2 ? .5 : 0.; };
    // After the first pivot all diagonals individually fall below .75, but
    // their sum is 1.0. A pivot cutoff would return rank 1.
    check_case<double>(handle, uplo, "trace cutoff", 3, 3, .75, {1, 2}, diagonal, tail);

    const auto scale_gap = [](int i, int j) {
        return i != j ? 0.0 : (i == 0 ? std::ldexp(1.0, 54) : 1.0);
    };
    const auto last = [](int i, int j) { return i == 2 && j == 2 ? 1.0 : 0.0; };
    // Subtracting a large pivot from the rounded initial trace loses both
    // surviving unit diagonals. Summing the current residual retains them.
    check_case<double>(handle, uplo, "trace with large scale gap", 3, 3, 1,
                       {1, 2}, scale_gap, last);
    const auto nan = [](int i, int j) {
        return i == j ? std::numeric_limits<double>::quiet_NaN() : 0.;
    };
    check_case<double>(handle, uplo, "nonfinite diagonal", 3, 3, 0, {}, nan, last, true);
}

struct Options {
    DdlaBackend backend = ddla_test::execution_backend;
    bool device_mpi = false;
    int n = 0;
    int cap = 0;
    int block = 64;
    int repeats = 5;
    int pr = 0;
    int pc = 0;
};

Options parse(int argc, char** argv, int size)
{
    Options opts;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto positive = [&]() {
            int value = 0;
            if (++i >= argc || !api_grid_test::parse_positive_int(argv[i], value))
                throw std::invalid_argument("Expected positive integer after " + arg);
            return value;
        };
        if (arg == "--bench") {
            opts.n = positive();
            opts.cap = positive();
            if (opts.cap > opts.n) throw std::invalid_argument("MAX_RANK exceeds N");
        } else if (arg == "--block") {
            opts.block = positive();
        } else if (arg == "--repeats") {
            opts.repeats = positive();
        } else if (arg == "--grid") {
            if (++i >= argc || !api_grid_test::parse_grid_spec(argv[i], opts.pr, opts.pc) ||
                static_cast<long long>(opts.pr) * opts.pc != size)
                throw std::invalid_argument("Grid must match MPI size");
        } else if (arg == "--cpu") {
            opts.backend = DdlaBackend::CPU;
        } else if (arg == "--gpu" || arg == "--gpu-aware-mpi") {
            if (!DDLA_HAS_GPU) throw std::invalid_argument("This is a CPU-only build");
            opts.backend = DdlaBackend::GPU;
            opts.device_mpi |= arg == "--gpu-aware-mpi";
        } else {
            throw std::invalid_argument("Unknown option " + arg);
        }
    }
    return opts;
}

void benchmark(const DdlaHandle_t& handle, const Options& opts, int size)
{
    const int n = opts.n;
    const int cap = opts.cap;
    const int me = ddlaGetRank(handle);
    const Slab slab(n, me, size);
    const int ldl = std::max(1, slab.rows);
    int desc[DDLA_DLEN_];
    DDLA_CHECK(ddlaDescInit(desc, handle, n, n, opts.block, opts.block, 0, 0));
    const int lda = desc[DDLA_LLD_];
    const int rows = ddla_test::m_loc(handle, desc);
    const int cols = ddla_test::n_loc(handle, desc);
    const std::size_t a_count = std::size_t(lda) * cols;
    const std::size_t l_count = std::size_t(ldl) * cap;
    DeviceBuffer<double> a(handle, a_count);
    DeviceBuffer<double> l(handle, l_count);
    {
        std::vector<double> host(a_count);
        auto v = [n](int i) { return ((i % 17) - 8) / (8.0 * std::sqrt(n)); };
        for (int j = 0; j < cols; ++j) {
            const int gj = indx_l2g_c(desc, handle, j);
            for (int i = 0; i < rows; ++i) {
                const int gi = indx_l2g_r(desc, handle, i);
                if (gi >= gj)
                    host[i + std::size_t(j) * lda] = v(gi) * v(gj) +
                        (gi == gj ? 1.0 + (gi % 31) / 64.0 : 0.);
            }
        }
        upload(handle, a.ptr, host);
        check_ddla_sync(handle);
    }
    int rank = 0, info = 0;
    double trace = 0;
    std::vector<int> piv(cap);
    std::vector<double> elapsed;
    const auto comm = ddlaGetCommunicator(handle);
    for (int i = 0; i <= opts.repeats; ++i) {
        MPI_Barrier(comm);
        const double start = MPI_Wtime();
        ppstrf(handle, 'L', n, a.ptr, desc, cap, l.ptr, ldl, 0.,
               piv.data(), rank, trace, info);
        check_ddla_sync(handle);
        double seconds = MPI_Wtime() - start;
        MPI_Allreduce(MPI_IN_PLACE, &seconds, 1, MPI_DOUBLE, MPI_MAX, comm);
        verify(handle, info == 0 && rank == cap && std::isfinite(trace),
               "benchmark completed all requested pivots");
        if (i > 0) elapsed.push_back(seconds);
    }
    std::sort(elapsed.begin(), elapsed.end());
    const double median = (elapsed[(elapsed.size() - 1) / 2] +
                           elapsed[elapsed.size() / 2]) / 2;
    const std::array<unsigned long long, 2> local_bytes{
        a.count * sizeof(double), l.count * sizeof(double)
    };
    auto min_bytes = local_bytes;
    auto max_bytes = local_bytes;
    MPI_Allreduce(MPI_IN_PLACE, min_bytes.data(), 2, MPI_UNSIGNED_LONG_LONG, MPI_MIN, comm);
    MPI_Allreduce(MPI_IN_PLACE, max_bytes.data(), 2, MPI_UNSIGNED_LONG_LONG, MPI_MAX, comm);
    if (me == 0) {
        std::cout << std::setprecision(9) << "PPSTRF_BENCH"
                  << " backend=" << (opts.backend == DdlaBackend::CPU ? "CPU" : "GPU")
                  << " n=" << n << " rank=" << rank
                  << " grid=" << api_grid_test::grid_name(handle) << " block=" << opts.block
                  << " repeats=" << opts.repeats << " median_s=" << median
                  << " min_s=" << elapsed.front() << " max_s=" << elapsed.back()
                  << " trace=" << trace
                  << " input_min_bytes=" << min_bytes[0] << " input_max_bytes=" << max_bytes[0]
                  << " factor_min_bytes=" << min_bytes[1] << " factor_max_bytes=" << max_bytes[1]
                  << '\n';
    }
}

void run(MPI_Comm comm, int pr, int pc, char major, const Options& opts)
{
    DdlaHandle_t handle = nullptr;
    DDLA_CHECK(ddlaInit(handle, opts.backend));
    if (opts.device_mpi && opts.backend == DdlaBackend::GPU) DDLA_CHECK(ddlaSetCommunication(handle, DdlaCommunication::MPI));
    DDLA_CHECK(ddlaSet(handle, comm, pr, pc, major));
    if (opts.n > 0) {
        benchmark(handle, opts, pr * pc);
    } else {
        for (char uplo : {'L', 'U'}) {
            all_types_case<float>(handle, uplo);
            all_types_case<double>(handle, uplo);
            all_types_case<std::complex<float>>(handle, uplo);
            all_types_case<std::complex<double>>(handle, uplo);
            special_cases(handle, uplo);
        }
        if (ddlaGetRank(handle) == 0)
            std::cout << "PPSTRF_PASS grid=" << pr << 'x' << pc << " major=" << major
                      << " backend=" << (opts.backend == DdlaBackend::CPU ? "CPU" : "GPU") << '\n';
    }
    DDLA_CHECK(ddlaDestroy(handle));
}

} // namespace

int main(int argc, char** argv)
{
    ddla_test_mpi_init(&argc, &argv);
    int size = 0, me = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Comm_rank(MPI_COMM_WORLD, &me);
    try {
        auto opts = parse(argc, argv, size);
        if (opts.n > 0) {
            if (opts.pr == 0) {
                int dims[2] = {};
                MPI_Dims_create(size, 2, dims);
                opts.pr = dims[0];
                opts.pc = dims[1];
            }
            run(MPI_COMM_WORLD, opts.pr, opts.pc, 'R', opts);
        } else {
            // Reverse the ranks to ensure factor rows follow the handle
            // communicator rather than ranks in MPI_COMM_WORLD.
            MPI_Comm comm = MPI_COMM_NULL;
            MPI_Comm_split(MPI_COMM_WORLD, 0, size - 1 - me, &comm);
            for (int pr = 1; pr <= size; ++pr) {
                if (size % pr != 0 || (opts.pr > 0 && opts.pr != pr)) continue;
                for (char major : {'R', 'C'})
                    run(comm, pr, size / pr, major, opts);
            }
            MPI_Comm_free(&comm);
        }
    } catch (const std::exception& e) {
        std::cerr << "FAIL ppstrf: " << e.what()
                  << "\nusage: test_ppstrf [--cpu|--gpu|--gpu-aware-mpi] [--grid RxC]"
                     " [--bench N MAX_RANK [--block N] [--repeats N]]\n";
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
}
