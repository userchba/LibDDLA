#include <ddla/ddla.h>
#include "backend_api.h"
#include "ddla_stream.h"
#include "host_threads.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <mpi.h>
#include <string>
#include <type_traits>
#include <vector>

using namespace ddla;

namespace {

int g_rank = 0;

template <typename T>
struct Tr {
    using R = typename ddla::real_type<T>::type;
    static constexpr bool is_complex = !std::is_same_v<T, R>;
    static T make(double re, double im = 0.0)
    {
        if constexpr (is_complex) return T(static_cast<R>(re), static_cast<R>(im));
        else { (void)im; return static_cast<T>(re); }
    }
    static T conj(const T& v)
    {
        if constexpr (is_complex) return std::conj(v);
        else return v;
    }
    static double abs(const T& v) { return static_cast<double>(std::abs(v)); }
    static std::complex<double> wide(const T& v)
    {
        if constexpr (is_complex) return {double(v.real()), double(v.imag())};
        else return {double(v), 0.0};
    }
};

template <typename T>
T guard_sentinel()
{
    return Tr<T>::make(777.0, -555.0);
}

template <typename T>
T nan_sentinel()
{
    using R = typename ddla::real_type<T>::type;
    const double qnan = static_cast<double>(std::numeric_limits<R>::quiet_NaN());
    return Tr<T>::make(qnan, qnan);
}

template <typename T>
bool same_bits(const T& a, const T& b)
{
    return std::memcmp(&a, &b, sizeof(T)) == 0;
}

template <typename T>
double tol()
{
    using R = typename ddla::real_type<T>::type;
    return std::is_same_v<R, float> ? 3e-3 : 5e-11;
}

template <typename T>
double rel_tol()
{
    using R = typename ddla::real_type<T>::type;
    return std::is_same_v<R, float> ? 5e-4 : 2e-11;
}

template <typename T>
struct Buf {
    DdlaHandle_t h = nullptr;
    T* p = nullptr;
    std::size_t n = 0;

    Buf(const DdlaHandle_t& handle, std::size_t count) : h(handle), n(count)
    {
        const std::size_t alloc = std::max<std::size_t>(1, n) * sizeof(T);
        if (ddlaMalloc(h, reinterpret_cast<void**>(&p), alloc) != ddlaStatus_t::DDLA_STATUS_SUCCESS)
            throw std::runtime_error("ddlaMalloc failed in test");
    }
    ~Buf()
    {
        if (p) (void)ddlaFree(h, p);
    }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    Buf(Buf&& o) noexcept : h(o.h), p(o.p), n(o.n) { o.p = nullptr; o.n = 0; }

    void up(const std::vector<T>& v)
    {
        if (!v.empty()) {
            if (ddlaMemcpy(h, p, v.data(), v.size() * sizeof(T)) != ddlaStatus_t::DDLA_STATUS_SUCCESS)
                throw std::runtime_error("ddlaMemcpy H2D failed");
            ddlaSynchronize(h);
        }
    }
    std::vector<T> down() const
    {
        std::vector<T> out(n);
        if (n > 0) {
            if (ddlaMemcpy(h, out.data(), p, n * sizeof(T)) != ddlaStatus_t::DDLA_STATUS_SUCCESS)
                throw std::runtime_error("ddlaMemcpy D2H failed");
            ddlaSynchronize(h);
        }
        return out;
    }
};

template <typename T>
struct BatchBufs {
    std::vector<Buf<T>> mats;
    std::vector<T*> host_ptrs;
    Buf<T*> dev_ptrs;

    BatchBufs(const DdlaHandle_t& h, int batch, std::size_t elems_per_item)
        : host_ptrs(static_cast<std::size_t>(batch), nullptr),
          dev_ptrs(h, static_cast<std::size_t>(batch))
    {
        mats.reserve(static_cast<std::size_t>(batch));
        for (int b = 0; b < batch; ++b) {
            mats.emplace_back(h, elems_per_item);
            host_ptrs[static_cast<std::size_t>(b)] = mats.back().p;
        }
        if (batch > 0) dev_ptrs.up(host_ptrs);
    }
    T* const* array() const
    {
        return (dev_ptrs.h->backend == ddla::DdlaBackend::CPU) ? host_ptrs.data() : dev_ptrs.p;
    }
};

void report(const char* what, const std::string& detail)
{
    if (g_rank == 0)
        std::cerr << "  FAIL " << what << ": " << detail << std::endl;
}

template <typename T>
std::vector<T> make_general_matrix(int m, int n, int ld, int seed_offset, bool poison_pad = true)
{
    std::vector<T> out(static_cast<std::size_t>(ld) * static_cast<std::size_t>(n),
                       poison_pad ? guard_sentinel<T>() : Tr<T>::make(0.0, 0.0));
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            const double re = 0.37 * std::sin(0.71 * (i + 1) + 1.13 * (j + 1) + 0.53 * seed_offset);
            const double im = 0.29 * std::cos(0.41 * (i + 1) - 0.89 * (j + 1) + 0.31 * seed_offset);
            out[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * ld] = Tr<T>::make(re, im);
        }
    }
    return out;
}

template <typename T>
std::vector<T> make_triangular_source(int n, int ld, char uplo, char diag, int seed_offset)
{
    std::vector<T> out = make_general_matrix<T>(n, n, ld, seed_offset);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * ld;
            if ((uplo == 'U' && i > j) || (uplo == 'L' && i < j)) {
                out[idx] = nan_sentinel<T>();
            } else if (i == j) {
                out[idx] = (diag == 'U')
                    ? nan_sentinel<T>()
                    : Tr<T>::make(2.2 + 0.3 * ((i + seed_offset) % 5), 0.4 * ((i % 3) - 1));
            }
        }
    }
    return out;
}

template <typename T>
T op_entry(const std::vector<T>& A, int ld, char uplo, char trans, char diag, int i, int j)
{
    if (i == j && diag == 'U') return Tr<T>::make(1.0, 0.0);
    const int r = (trans == 'N') ? i : j;
    const int c = (trans == 'N') ? j : i;
    if ((uplo == 'U' && r > c) || (uplo == 'L' && r < c)) return Tr<T>::make(0.0, 0.0);
    const T v = A[static_cast<std::size_t>(r) + static_cast<std::size_t>(c) * ld];
    return (trans == 'C') ? Tr<T>::conj(v) : v;
}

// ---------------------------------------------------------------------------
// 1. hermBatched / syrmBatched
// ---------------------------------------------------------------------------
template <typename T>
int check_herm_syrm(const ddla::DdlaHandle_t& h, bool hermitian, char uplo, int n, int pad, int batch)
{
    int failures = 0;
    const int lda = std::max(1, n + pad);
    BatchBufs<T> bufs(h, batch, static_cast<std::size_t>(lda) * std::max(1, n));
    std::vector<std::vector<T>> orig(static_cast<std::size_t>(batch));
    for (int b = 0; b < batch; ++b) {
        orig[static_cast<std::size_t>(b)] = make_general_matrix<T>(n, n, lda, b + 17);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * lda;
                if (uplo == 'U' ? (i > j) : (i < j))
                    orig[static_cast<std::size_t>(b)][idx] = nan_sentinel<T>();
            }
        }
        bufs.mats[static_cast<std::size_t>(b)].up(orig[static_cast<std::size_t>(b)]);
    }

    if (hermitian) ddla::hermBatched<T>(h, uplo, n, bufs.array(), lda, batch);
    else ddla::syrmBatched<T>(h, uplo, n, bufs.array(), lda, batch);
    ddlaSynchronize(h);

    for (int b = 0; b < batch; ++b) {
        const auto out = bufs.mats[static_cast<std::size_t>(b)].down();
        const auto& ref = orig[static_cast<std::size_t>(b)];
        for (int j = 0; j < n; ++j) {
            for (int i = n; i < lda; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * lda;
                if (!same_bits(out[idx], guard_sentinel<T>())) {
                    report(hermitian ? "hermBatched" : "syrmBatched", "padding modified");
                    return failures + 1;
                }
            }
            for (int i = 0; i < n; ++i) {
                const std::size_t ij = static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * lda;
                const std::size_t ji = static_cast<std::size_t>(j) + static_cast<std::size_t>(i) * lda;
                T want = ref[ij];
                if (i == j) {
                    if (hermitian) want = Tr<T>::make(static_cast<double>(std::real(ref[ij])), 0.0);
                } else if (uplo == 'U' ? (i > j) : (i < j)) {
                    want = hermitian ? Tr<T>::conj(ref[ji]) : ref[ji];
                }
                if (!same_bits(out[ij], want)) {
                    report(hermitian ? "hermBatched" : "syrmBatched",
                           "mismatch uplo=" + std::string(1, uplo) + " n=" + std::to_string(n));
                    return failures + 1;
                }
            }
        }
    }
    return failures;
}

// ---------------------------------------------------------------------------
// 2. trsmBatched
// ---------------------------------------------------------------------------
template <typename T>
int check_trsm_batched(const ddla::DdlaHandle_t& h, char side, char uplo, char trans, char diag,
                       int m, int n, int pad_a, int pad_b, int batch, const T& alpha)
{
    int failures = 0;
    const int ka = (side == 'L') ? m : n;
    const int lda = std::max(1, ka + pad_a);
    const int ldb = std::max(1, m + pad_b);
    BatchBufs<T> A_buf(h, batch, static_cast<std::size_t>(lda) * std::max(1, ka));
    BatchBufs<T> B_buf(h, batch, static_cast<std::size_t>(ldb) * std::max(1, n));
    std::vector<std::vector<T>> A0(static_cast<std::size_t>(batch));
    std::vector<std::vector<T>> B0(static_cast<std::size_t>(batch));

    for (int b = 0; b < batch; ++b) {
        A0[static_cast<std::size_t>(b)] = make_triangular_source<T>(ka, lda, uplo, diag, b + 5);
        B0[static_cast<std::size_t>(b)] = make_general_matrix<T>(m, n, ldb, b + 29);
        A_buf.mats[static_cast<std::size_t>(b)].up(A0[static_cast<std::size_t>(b)]);
        B_buf.mats[static_cast<std::size_t>(b)].up(B0[static_cast<std::size_t>(b)]);
    }

    ddla::trsmBatched<T>(h, side, uplo, trans, diag, m, n, alpha,
                         A_buf.array(), lda, B_buf.array(), ldb, batch);
    ddlaSynchronize(h);

    for (int b = 0; b < batch; ++b) {
        const auto X = B_buf.mats[static_cast<std::size_t>(b)].down();
        for (int j = 0; j < n; ++j) {
            for (int i = m; i < ldb; ++i) {
                if (!same_bits(X[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * ldb], guard_sentinel<T>())) {
                    report("trsmBatched", "B padding overwritten");
                    return failures + 1;
                }
            }
        }
        double err = 0.0;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < m; ++i) {
                std::complex<double> prod(0.0, 0.0);
                if (side == 'L') {
                    for (int k = 0; k < m; ++k) {
                        prod += Tr<T>::wide(op_entry(A0[static_cast<std::size_t>(b)], lda, uplo, trans, diag, i, k))
                              * Tr<T>::wide(X[static_cast<std::size_t>(k) + static_cast<std::size_t>(j) * ldb]);
                    }
                } else {
                    for (int k = 0; k < n; ++k) {
                        prod += Tr<T>::wide(X[static_cast<std::size_t>(i) + static_cast<std::size_t>(k) * ldb])
                              * Tr<T>::wide(op_entry(A0[static_cast<std::size_t>(b)], lda, uplo, trans, diag, k, j));
                    }
                }
                const std::complex<double> rhs = Tr<T>::wide(alpha)
                    * Tr<T>::wide(B0[static_cast<std::size_t>(b)][static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * ldb]);
                const double diff = std::abs(prod - rhs);
                err = std::max(err, diff / std::max(1.0, std::abs(rhs)));
            }
        }
        if (!(err <= tol<T>())) {
            report("trsmBatched", "residual=" + std::to_string(err) + " side=" + std::string(1, side));
            ++failures;
        }
    }
    return failures;
}

// ---------------------------------------------------------------------------
// 3. potrfBatched (SPD + mixed non-PD batch)
// ---------------------------------------------------------------------------
template <typename T>
std::vector<T> make_spd_matrix(int n, int ld, char uplo, int seed_offset, double scale, bool poison_unused = true)
{
    std::vector<T> mat(static_cast<std::size_t>(ld) * static_cast<std::size_t>(n), guard_sentinel<T>());
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * ld;
            if (i == j) {
                mat[idx] = Tr<T>::make(scale * (n + 2.0 + 0.3 * ((i + seed_offset) % 4)), 0.0);
            } else if ((uplo == 'U' && i < j) || (uplo == 'L' && i > j)) {
                const int lo = std::min(i, j), hi = std::max(i, j);
                const double re = scale * 0.12 * std::cos(0.7 * (lo + 1) + 1.1 * (hi + 1) + seed_offset);
                const double im = scale * 0.09 * std::sin(0.5 * (hi - lo) + 0.3 * seed_offset);
                const double signed_im = (uplo == 'U') ? (i < j ? im : -im) : (i > j ? -im : im);
                mat[idx] = Tr<T>::make(re, signed_im);
            } else {
                mat[idx] = poison_unused ? nan_sentinel<T>() : Tr<T>::make(0.0, 0.0);
            }
        }
    }
    return mat;
}

template <typename T>
int check_potrf_batched(const ddla::DdlaHandle_t& h, char uplo, int n, int pad, int batch, int fail_idx, int fail_minor)
{
    int failures = 0;
    const int lda = std::max(1, n + pad);
    BatchBufs<T> bufs(h, batch, static_cast<std::size_t>(lda) * std::max(1, n));
    Buf<int> info_buf(h, static_cast<std::size_t>(batch));
    std::vector<std::vector<T>> A0(static_cast<std::size_t>(batch));

    for (int b = 0; b < batch; ++b) {
        A0[static_cast<std::size_t>(b)] = make_spd_matrix<T>(n, lda, uplo, b + 11, 1.0 + 0.25 * b);
        if (b == fail_idx && fail_minor > 0 && fail_minor <= n) {
            const int km1 = fail_minor - 1;
            A0[static_cast<std::size_t>(b)][static_cast<std::size_t>(km1) + static_cast<std::size_t>(km1) * lda] =
                Tr<T>::make(-0.5, 0.0);
        }
        bufs.mats[static_cast<std::size_t>(b)].up(A0[static_cast<std::size_t>(b)]);
    }
    info_buf.up(std::vector<int>(static_cast<std::size_t>(batch), -77));

    ddla::potrfBatched<T>(h, uplo, n, bufs.array(), lda, info_buf.p, batch);
    ddlaSynchronize(h);

    const auto infos = info_buf.down();
    for (int b = 0; b < batch; ++b) {
        const int want = (b == fail_idx && fail_minor > 0 && fail_minor <= n) ? fail_minor : 0;
        if (infos[static_cast<std::size_t>(b)] != want) {
            report("potrfBatched", "info[" + std::to_string(b) + "]=" +
                   std::to_string(infos[static_cast<std::size_t>(b)]) + " want=" + std::to_string(want));
            ++failures;
        }
        const auto F = bufs.mats[static_cast<std::size_t>(b)].down();
        for (int j = 0; j < n; ++j) {
            for (int i = n; i < lda; ++i) {
                if (!same_bits(F[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * lda], guard_sentinel<T>())) {
                    report("potrfBatched", "padding overwritten");
                    return failures + 1;
                }
            }
        }
        if (want != 0) continue;

        double err = 0.0;
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                if (uplo == 'U' ? (i > j) : (i < j)) continue;
                std::complex<double> recon(0.0, 0.0);
                if (uplo == 'U') {
                    for (int k = 0; k <= std::min(i, j); ++k) {
                        recon += std::conj(Tr<T>::wide(F[static_cast<std::size_t>(k) + static_cast<std::size_t>(i) * lda]))
                               * Tr<T>::wide(F[static_cast<std::size_t>(k) + static_cast<std::size_t>(j) * lda]);
                    }
                } else {
                    for (int k = 0; k <= std::min(i, j); ++k) {
                        recon += Tr<T>::wide(F[static_cast<std::size_t>(i) + static_cast<std::size_t>(k) * lda])
                               * std::conj(Tr<T>::wide(F[static_cast<std::size_t>(j) + static_cast<std::size_t>(k) * lda]));
                    }
                }
                const auto exact = Tr<T>::wide(A0[static_cast<std::size_t>(b)][static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * lda]);
                err = std::max(err, std::abs(recon - exact) / std::max(1.0, std::abs(exact)));
            }
        }
        if (!(err <= tol<T>())) {
            report("potrfBatched", "residual=" + std::to_string(err));
            ++failures;
        }
    }
    return failures;
}

template <ddla::DdlaBackend Backend, typename T>
int run_type(const ddla::DdlaHandle_t& h)
{
    int failures = 0;
    for (char uplo : {'U', 'L'}) {
        failures += check_herm_syrm<T>(h, true, uplo, 9, 3, 5);
        failures += check_herm_syrm<T>(h, false, uplo, 9, 3, 5);
        failures += check_herm_syrm<T>(h, true, uplo, 0, 2, 4);
        failures += check_herm_syrm<T>(h, true, uplo, 5, 0, 0);
    }

    for (char side : {'L', 'R'})
        for (char uplo : {'U', 'L'})
            for (char trans : {'N', 'T', 'C'})
                for (char diag : {'U', 'N'})
                    failures += check_trsm_batched<T>(h, side, uplo, trans, diag,
                        side == 'L' ? 6 : 4, side == 'L' ? 4 : 6, 2, 3, 5, Tr<T>::make(1.25, -0.5));
    failures += check_trsm_batched<T>(h, 'L', 'U', 'N', 'N', 4, 3, 0, 0, 3, Tr<T>::make(0.0, 0.0));
    failures += check_trsm_batched<T>(h, 'L', 'U', 'N', 'N', 0, 3, 0, 0, 2, Tr<T>::make(1.0, 0.0));
    failures += check_trsm_batched<T>(h, 'L', 'U', 'N', 'N', 3, 3, 0, 0, 0, Tr<T>::make(1.0, 0.0));

    for (char uplo : {'U', 'L'}) {
        failures += check_potrf_batched<T>(h, uplo, 1, 2, 4, -1, 0);
        failures += check_potrf_batched<T>(h, uplo, 11, 3, 6, 3, 7);
        failures += check_potrf_batched<T>(h, uplo, 0, 0, 4, -1, 0);
        failures += check_potrf_batched<T>(h, uplo, 5, 0, 0, -1, 0);
    }
    return failures;
}

template <ddla::DdlaBackend Backend>
int check_rejections(const ddla::DdlaHandle_t& h, const ddla::DdlaHandle_t& other)
{
    int failures = 0;
    double a[32] = {}, b[32] = {};
    double* aa[2] = {a, a + 16};
    double* ba[2] = {b, b + 16};
    int infos[2] = {};

    auto expect_throw = [&](const std::function<void()>& fn, const char* what) {
        bool threw = false;
        try { fn(); }
        catch (const std::exception&) { threw = true; }
        if (!threw) {
            report("rejection", what);
            ++failures;
        }
    };

    expect_throw([&] { ddla::hermBatched<double>(nullptr, 'U', 2, aa, 2, 1); }, "herm null h");
    expect_throw([&] { ddla::hermBatched<double>(h, 'X', 2, aa, 2, 1); }, "herm bad uplo");
    expect_throw([&] { ddla::hermBatched<double>(h, 'U', 3, aa, 2, 1); }, "herm lda");
    expect_throw([&] { ddla::syrmBatched<double>(h, 'L', 2, nullptr, 2, 1); }, "syrm null Aarray");

    expect_throw([&] { ddla::trsmBatched<double>(nullptr, 'L', 'U', 'N', 'N', 2, 2, 1.0, aa, 2, ba, 2, 1); }, "trsm null h");
    expect_throw([&] { ddla::trsmBatched<double>(h, 'X', 'U', 'N', 'N', 2, 2, 1.0, aa, 2, ba, 2, 1); }, "trsm bad side");
    expect_throw([&] { ddla::trsmBatched<double>(h, 'L', 'U', 'N', 'N', 2, 3, 1.0, aa, 2, ba, 1, 1); }, "trsm ldb");
    expect_throw([&] { ddla::trsmBatched<double>(h, 'L', 'U', 'N', 'N', 2, 2, 1.0, nullptr, 2, ba, 2, 1); }, "trsm null A");

    expect_throw([&] { ddla::potrfBatched<double>(nullptr, 'U', 2, aa, 2, infos, 1); }, "potrf null h");
    expect_throw([&] { ddla::potrfBatched<double>(h, 'X', 2, aa, 2, infos, 1); }, "potrf bad uplo");
    expect_throw([&] { ddla::potrfBatched<double>(h, 'U', 2, aa, 2, nullptr, 1); }, "potrf null info");
    expect_throw([&] { ddla::potrfBatched<double>(h, 'U', 3, aa, 2, infos, 1); }, "potrf lda");

    if constexpr (Backend == ddla::DdlaBackend::CPU) {
        double* overlap_ab[1] = {a};
        expect_throw([&] { ddla::trsmBatched<double>(h, 'L', 'U', 'N', 'N', 2, 2, 1.0, overlap_ab, 2, overlap_ab, 2, 1); }, "trsm CPU overlap");
    }

    if (other) {
        expect_throw([&] { ddla::hermBatched<Backend, double>(other, 'U', 2, aa, 2, 1); }, "backend mismatch herm");
        expect_throw([&] { ddla::trsmBatched<Backend, double>(other, 'L', 'U', 'N', 'N', 2, 2, 1.0, aa, 2, ba, 2, 1); }, "backend mismatch trsm");
        expect_throw([&] { ddla::potrfBatched<Backend, double>(other, 'U', 2, aa, 2, infos, 1); }, "backend mismatch potrf");
    }
    return failures;
}

int check_cpu_openmp_and_blas_restore()
{
    int failures = 0;
    ddla::DdlaHandle_t h = nullptr;
    ddla::ddlaInit(h, ddla::DdlaBackend::CPU);
    ddla::ddlaSet(h, MPI_COMM_WORLD);
    h->host_threads = 4;

    const int blas_before = ddla::detail::ScopedBlasThreads::current();
    failures += check_potrf_batched<double>(h, 'L', 11, 3, 9, 3, 7);
    if (ddla::detail::ScopedBlasThreads::current() != blas_before) {
        report("omp blas restore", "thread count mutated after potrfBatched");
        ++failures;
    }
    failures += check_trsm_batched<std::complex<double>>(
        h, 'L', 'U', 'C', 'N', 9, 7, 2, 2, 9, Tr<std::complex<double>>::make(1.25, -0.5));
    if (ddla::detail::ScopedBlasThreads::current() != blas_before) {
        report("omp blas restore", "thread count mutated after trsmBatched");
        ++failures;
    }
    failures += check_herm_syrm<std::complex<double>>(h, true, 'U', 9, 3, 9);
    if (ddla::detail::ScopedBlasThreads::current() != blas_before) {
        report("omp blas restore", "thread count mutated after hermBatched");
        ++failures;
    }
    ddla::ddlaDestroy(h);
    return failures;
}

template <ddla::DdlaBackend Backend>
int run_backend(const ddla::DdlaHandle_t& other)
{
    ddla::DdlaHandle_t h = nullptr;
    ddla::ddlaInit(h, Backend);
    ddla::ddlaSet(h, MPI_COMM_WORLD);
    int failures = 0;
    failures += run_type<Backend, float>(h);
    failures += run_type<Backend, double>(h);
    failures += run_type<Backend, std::complex<float>>(h);
    failures += run_type<Backend, std::complex<double>>(h);
    failures += check_rejections<Backend>(h, other);
    ddla::ddlaDestroy(h);
    return failures;
}

} // namespace

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);

    int failures = 0;
#if DDLA_HAS_GPU
    ddla::DdlaHandle_t gpu_other = nullptr, cpu_other = nullptr;
    ddla::ddlaInit(gpu_other, ddla::DdlaBackend::GPU);
    ddla::ddlaSet(gpu_other, MPI_COMM_WORLD);
    ddla::ddlaInit(cpu_other, ddla::DdlaBackend::CPU);
    ddla::ddlaSet(cpu_other, MPI_COMM_WORLD);

    failures += run_backend<ddla::DdlaBackend::CPU>(gpu_other);
    failures += run_backend<ddla::DdlaBackend::GPU>(cpu_other);

    ddla::ddlaDestroy(gpu_other);
    ddla::ddlaDestroy(cpu_other);
#else
    failures += run_backend<ddla::DdlaBackend::CPU>(nullptr);
#endif
    failures += check_cpu_openmp_and_blas_restore();

    if (g_rank == 0) {
        std::cout << "test_backend_batched_solvers: "
                  << (failures == 0 ? "PASSED" : "FAILED (" + std::to_string(failures) + ")")
                  << std::endl;
    }
    MPI_Finalize();
    return failures == 0 ? 0 : 1;
}
