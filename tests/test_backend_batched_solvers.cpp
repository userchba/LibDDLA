#include <ddla/ddla.h>
#include "backend_api.h"
#include "Eigensolver/hegvd_cpu_workspace.h"
#include "ddla_stream.h"
#include "generalized_eigen_test_common.h"
#include "host_threads.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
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

int check_hegvd_workspace()
{
    using lapack_impl::hegvd_min_workspace;
    using lapack_impl::hegvd_work_size;
    // Model a successful DSYGVD query reporting zero for n=11.
    const auto real = hegvd_min_workspace(11, true, false);
    const auto complex_sizes = hegvd_min_workspace(11, true, true);
    const auto values = hegvd_min_workspace(11, false, true);
    if (hegvd_work_size(0, real.work) != 309 || real.iwork != 58 ||
        hegvd_work_size(512, real.work) != 512 ||
        hegvd_min_workspace(11, false, false).work != 23 ||
        complex_sizes.work != 143 || complex_sizes.rwork != 298 ||
        values.work != 12 || values.rwork != 11 || values.iwork != 1 ||
        hegvd_min_workspace(1, true, false).work != 1) {
        std::cerr << "FAIL: generalized eigenproblem workspace bounds\n";
        return 1;
    }
    try {
        (void)hegvd_min_workspace(32768, true, false);
    } catch (const std::overflow_error&) {
        return 0;
    }
    std::cerr << "FAIL: unrepresentable SYGVD workspace accepted\n";
    return 1;
}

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

// ---------------------------------------------------------------------------
// 4. syevdBatched / heevdBatched
// ---------------------------------------------------------------------------
template <typename T>
std::vector<T> make_known_std_matrix(int n, int ld, char uplo, int batch_idx, bool repeated, bool poison_unused = true)
{
    std::vector<T> mat(static_cast<std::size_t>(ld) * static_cast<std::size_t>(n), guard_sentinel<T>());
    const double shift = 0.5 * batch_idx;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            const std::size_t idx = static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * ld;
            if ((uplo == 'U' && i <= j) || (uplo == 'L' && i >= j)) {
                T val = generalized_test::standard<T>(i, j, n, repeated);
                if (i == j) {
                    if constexpr (Tr<T>::is_complex)
                        val = T(val.real() + static_cast<typename ddla::real_type<T>::type>(shift),
                                static_cast<typename ddla::real_type<T>::type>(0.7 + 0.1 * i));
                    else
                        val = static_cast<T>(val + shift);
                }
                mat[idx] = val;
            } else {
                mat[idx] = poison_unused ? nan_sentinel<T>() : Tr<T>::make(0.0, 0.0);
            }
        }
    }
    return mat;
}

template <typename T>
void call_eig_batched(const ddla::DdlaHandle_t& h, char jobz, char uplo, int n, int nev,
                      T* const A[], int lda, typename ddla::real_type<T>::type* const W[],
                      T* const Z[], int ldz, int* info, int batch)
{
    if constexpr (Tr<T>::is_complex)
        ddla::heevdBatched<T>(h, jobz, uplo, n, nev, A, lda, W, Z, ldz, info, batch);
    else
        ddla::syevdBatched<T>(h, jobz, uplo, n, nev, A, lda, W, Z, ldz, info, batch);
}

template <typename T>
int check_eig_batched(const ddla::DdlaHandle_t& h, char jobz, char uplo, int n, int nev,
                      int pad_a, int pad_z, int batch, bool alias_z, bool repeated)
{
    using R = typename ddla::real_type<T>::type;
    int failures = 0;
    const bool vectors = (jobz == 'V' && nev > 0);
    const int lda = std::max(1, n + pad_a);
    const int ldz = alias_z ? lda : std::max(1, n + pad_z);
    const int zcols = alias_z ? n : std::max(1, nev + 2);

    BatchBufs<T> A_buf(h, batch, static_cast<std::size_t>(lda) * std::max(1, n));
    BatchBufs<T> Z_buf(h, alias_z ? 0 : batch, static_cast<std::size_t>(ldz) * static_cast<std::size_t>(zcols));
    BatchBufs<R> W_buf(h, batch, static_cast<std::size_t>(n + 4));
    Buf<int> info_buf(h, static_cast<std::size_t>(batch));

    // Warray points inside [2 .. n+1] leaving 2-element guards before & after.
    std::vector<R*> w_host_ptrs(static_cast<std::size_t>(batch));
    for (int b = 0; b < batch; ++b)
        w_host_ptrs[static_cast<std::size_t>(b)] = W_buf.host_ptrs[static_cast<std::size_t>(b)] + 2;
    Buf<R*> w_dev_ptrs(h, static_cast<std::size_t>(batch));
    if (batch > 0) w_dev_ptrs.up(w_host_ptrs);
    R* const* Warray = (h->backend == ddla::DdlaBackend::CPU) ? w_host_ptrs.data() : w_dev_ptrs.p;

    std::vector<std::vector<T>> A_full(static_cast<std::size_t>(batch));
    const R w_guard = static_cast<R>(-9876.0);
    for (int b = 0; b < batch; ++b) {
        const auto A_src = make_known_std_matrix<T>(n, lda, uplo, b, repeated, true);
        A_full[static_cast<std::size_t>(b)] = make_known_std_matrix<T>(n, n, uplo, b, repeated, false);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                if ((uplo == 'U' && i > j) || (uplo == 'L' && i < j)) {
                    const T v = A_full[static_cast<std::size_t>(b)][static_cast<std::size_t>(j) + static_cast<std::size_t>(i) * n];
                    A_full[static_cast<std::size_t>(b)][static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * n] = Tr<T>::conj(v);
                } else if (i == j) {
                    const T v = A_full[static_cast<std::size_t>(b)][static_cast<std::size_t>(i) + static_cast<std::size_t>(i) * n];
                    A_full[static_cast<std::size_t>(b)][static_cast<std::size_t>(i) + static_cast<std::size_t>(i) * n] =
                        Tr<T>::make(static_cast<double>(std::real(v)), 0.0);
                }
            }
        }
        A_buf.mats[static_cast<std::size_t>(b)].up(A_src);
        W_buf.mats[static_cast<std::size_t>(b)].up(std::vector<R>(static_cast<std::size_t>(n + 4), w_guard));
        if (!alias_z && batch > 0)
            Z_buf.mats[static_cast<std::size_t>(b)].up(std::vector<T>(static_cast<std::size_t>(ldz) * zcols, guard_sentinel<T>()));
    }
    info_buf.up(std::vector<int>(static_cast<std::size_t>(batch), -77));

    T* const* Zarray = !vectors ? nullptr : (alias_z ? A_buf.array() : Z_buf.array());
    call_eig_batched<T>(h, jobz, uplo, n, nev, A_buf.array(), lda, Warray, Zarray, ldz, info_buf.p, batch);
    ddlaSynchronize(h);

    const auto infos = info_buf.down();
    const double eps = static_cast<double>(std::numeric_limits<R>::epsilon());
    for (int b = 0; b < batch; ++b) {
        if (infos[static_cast<std::size_t>(b)] != 0) {
            report("heevdBatched", "info=" + std::to_string(infos[static_cast<std::size_t>(b)]));
            ++failures;
        }
        const auto w_all = W_buf.mats[static_cast<std::size_t>(b)].down();
        if (w_all[0] != w_guard || w_all[1] != w_guard ||
            w_all[static_cast<std::size_t>(n + 2)] != w_guard ||
            w_all[static_cast<std::size_t>(n + 3)] != w_guard) {
            report("heevdBatched", "eigenvalue guards overwritten");
            return failures + 1;
        }
        const double shift = 0.5 * b;
        double ev_err = 0.0;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(w_all[static_cast<std::size_t>(2 + i)])) {
                report("heevdBatched", "nonfinite eigenvalue");
                return failures + 1;
            }
            const double want = generalized_test::eigenvalue(i, repeated) + shift;
            const double diff = std::abs(double(w_all[static_cast<std::size_t>(2 + i)]) - want);
            ev_err = std::max(ev_err, diff / (eps * std::max(1, n) * std::max(1.0, std::abs(want))));
        }
        if (!(ev_err <= 200.0)) {
            report("heevdBatched", "eigenvalue scaled err=" + std::to_string(ev_err));
            ++failures;
        }
        const auto a_out = A_buf.mats[static_cast<std::size_t>(b)].down();
        for (int j = 0; j < n; ++j) {
            for (int i = n; i < lda; ++i) {
                if (!same_bits(a_out[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * lda], guard_sentinel<T>())) {
                    report("heevdBatched", "A padding overwritten");
                    return failures + 1;
                }
            }
        }
        if (vectors) {
            const auto z_out = alias_z ? a_out : Z_buf.mats[static_cast<std::size_t>(b)].down();
            if (!alias_z) {
                for (int j = 0; j < zcols; ++j) {
                    for (int i = 0; i < ldz; ++i) {
                        if (j >= nev || i >= n) {
                            if (!same_bits(z_out[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * ldz],
                                           guard_sentinel<T>())) {
                                report("heevdBatched", "Z padding or extra cols overwritten");
                                return failures + 1;
                            }
                        }
                    }
                }
            }
            const auto& Af = A_full[static_cast<std::size_t>(b)];
            double norma = 0.0;
            for (int i = 0; i < n; ++i) {
                double rowsum = 0.0;
                for (int j = 0; j < n; ++j) rowsum += std::abs(Tr<T>::wide(Af[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * n]));
                norma = std::max(norma, rowsum);
            }
            double res_err = 0.0, orth_err = 0.0;
            for (int j = 0; j < nev; ++j) {
                double rnorm = 0.0, znorm = 0.0;
                for (int i = 0; i < n; ++i) {
                    std::complex<double> az(0.0, 0.0);
                    for (int k = 0; k < n; ++k) {
                        az += Tr<T>::wide(Af[static_cast<std::size_t>(i) + static_cast<std::size_t>(k) * n])
                            * Tr<T>::wide(z_out[static_cast<std::size_t>(k) + static_cast<std::size_t>(j) * ldz]);
                    }
                    const auto zij = Tr<T>::wide(z_out[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * ldz]);
                    if (!std::isfinite(std::abs(zij))) {
                        report("heevdBatched", "nonfinite eigenvector component");
                        return failures + 1;
                    }
                    const double r = std::abs(az - double(w_all[static_cast<std::size_t>(2 + j)]) * zij);
                    rnorm = std::max(rnorm, r);
                    znorm = std::max(znorm, std::abs(zij));
                }
                res_err = std::max(res_err, rnorm / (eps * std::max(1, n) * std::max(norma, 1.0) * std::max(znorm, 1e-30)));
                for (int i = 0; i < nev; ++i) {
                    std::complex<double> dot(0.0, 0.0);
                    for (int k = 0; k < n; ++k) {
                        dot += std::conj(Tr<T>::wide(z_out[static_cast<std::size_t>(k) + static_cast<std::size_t>(i) * ldz]))
                             * Tr<T>::wide(z_out[static_cast<std::size_t>(k) + static_cast<std::size_t>(j) * ldz]);
                    }
                    orth_err = std::max(orth_err, std::abs(dot - (i == j ? 1.0 : 0.0)) / (eps * std::max(1, n)));
                }
            }
            if (!(res_err <= 200.0) || !(orth_err <= 200.0)) {
                report("heevdBatched", "res=" + std::to_string(res_err) + " orth=" + std::to_string(orth_err));
                ++failures;
            }
        }
    }
    return failures;
}

// ---------------------------------------------------------------------------
// 5. sygvdBatched / hegvdBatched (including partial/full non-PD failures)
// ---------------------------------------------------------------------------
template <typename T>
void call_geig_batched(const ddla::DdlaHandle_t& h, char jobz, char uplo, int n, int nev,
                       T* const A[], int lda, T* const B[], int ldb,
                       typename ddla::real_type<T>::type* const W[],
                       T* const Z[], int ldz, int* info, int batch)
{
    if constexpr (Tr<T>::is_complex)
        ddla::hegvdBatched<T>(h, jobz, uplo, n, nev, A, lda, B, ldb, W, Z, ldz, info, batch);
    else
        ddla::sygvdBatched<T>(h, jobz, uplo, n, nev, A, lda, B, ldb, W, Z, ldz, info, batch);
}

template <typename T>
int check_geig_batched(const ddla::DdlaHandle_t& h, char jobz, char uplo, int n, int nev,
                       int pad_a, int pad_b, int pad_z, int batch, bool alias_z, bool repeated,
                       int fail_idx = -1, int fail_minor = 0)
{
    using R = typename ddla::real_type<T>::type;
    int failures = 0;
    const bool vectors = (jobz == 'V' && nev > 0);
    const int lda = std::max(1, n + pad_a);
    const int ldb = std::max(1, n + pad_b);
    const int ldz = alias_z ? lda : std::max(1, n + pad_z);
    const int zcols = alias_z ? n : std::max(1, nev + 2);

    BatchBufs<T> A_buf(h, batch, static_cast<std::size_t>(lda) * std::max(1, n));
    BatchBufs<T> B_buf(h, batch, static_cast<std::size_t>(ldb) * std::max(1, n));
    BatchBufs<T> Z_buf(h, alias_z ? 0 : batch, static_cast<std::size_t>(ldz) * static_cast<std::size_t>(zcols));
    BatchBufs<R> W_buf(h, batch, static_cast<std::size_t>(n + 4));
    Buf<int> info_buf(h, static_cast<std::size_t>(batch));

    std::vector<R*> w_host_ptrs(static_cast<std::size_t>(batch));
    for (int b = 0; b < batch; ++b)
        w_host_ptrs[static_cast<std::size_t>(b)] = W_buf.host_ptrs[static_cast<std::size_t>(b)] + 2;
    Buf<R*> w_dev_ptrs(h, static_cast<std::size_t>(batch));
    if (batch > 0) w_dev_ptrs.up(w_host_ptrs);
    R* const* Warray = (h->backend == ddla::DdlaBackend::CPU) ? w_host_ptrs.data() : w_dev_ptrs.p;

    const R w_guard = static_cast<R>(-9876.0);
    std::vector<std::vector<T>> A_orig(static_cast<std::size_t>(batch));
    std::vector<std::vector<T>> Z_orig(static_cast<std::size_t>(batch));
    for (int b = 0; b < batch; ++b) {
        std::vector<T> aa(static_cast<std::size_t>(lda) * std::max(1, n), guard_sentinel<T>());
        std::vector<T> bb(static_cast<std::size_t>(ldb) * std::max(1, n), guard_sentinel<T>());
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                const bool stored = (uplo == 'U') ? (i <= j) : (i >= j);
                aa[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * lda] =
                    stored ? generalized_test::a<T>(i, j, n, repeated) : nan_sentinel<T>();
                bb[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * ldb] =
                    stored ? generalized_test::b<T>(i, j, n) : nan_sentinel<T>();
            }
        }
        if (b == fail_idx && fail_minor > 0 && fail_minor <= n) {
            const int km1 = fail_minor - 1;
            bb[static_cast<std::size_t>(km1) + static_cast<std::size_t>(km1) * ldb] = Tr<T>::make(-1.0, 0.0);
        }
        A_orig[static_cast<std::size_t>(b)] = aa;
        A_buf.mats[static_cast<std::size_t>(b)].up(aa);
        B_buf.mats[static_cast<std::size_t>(b)].up(bb);
        W_buf.mats[static_cast<std::size_t>(b)].up(std::vector<R>(static_cast<std::size_t>(n + 4), w_guard));
        if (!alias_z && batch > 0) {
            Z_orig[static_cast<std::size_t>(b)].assign(static_cast<std::size_t>(ldz) * zcols, guard_sentinel<T>());
            Z_buf.mats[static_cast<std::size_t>(b)].up(Z_orig[static_cast<std::size_t>(b)]);
        }
    }
    info_buf.up(std::vector<int>(static_cast<std::size_t>(batch), -77));

    T* const* Zarray = !vectors ? nullptr : (alias_z ? A_buf.array() : Z_buf.array());
    call_geig_batched<T>(h, jobz, uplo, n, nev,
                         A_buf.array(), lda, B_buf.array(), ldb,
                         Warray, Zarray, ldz, info_buf.p, batch);
    ddlaSynchronize(h);

    const auto infos = info_buf.down();
    for (int b = 0; b < batch; ++b) {
        const auto a_out = A_buf.mats[static_cast<std::size_t>(b)].down();
        const auto b_out = B_buf.mats[static_cast<std::size_t>(b)].down();
        const auto w_all = W_buf.mats[static_cast<std::size_t>(b)].down();
        const bool is_fail = (b == fail_idx && fail_minor > 0 && fail_minor <= n);
        const int want_info = is_fail ? (n + fail_minor) : 0;
        if (infos[static_cast<std::size_t>(b)] != want_info) {
            report("hegvdBatched", "info[" + std::to_string(b) + "]=" +
                   std::to_string(infos[static_cast<std::size_t>(b)]) + " want=" + std::to_string(want_info));
            ++failures;
        }
        if (w_all[0] != w_guard || w_all[1] != w_guard ||
            w_all[static_cast<std::size_t>(n + 2)] != w_guard ||
            w_all[static_cast<std::size_t>(n + 3)] != w_guard) {
            report("hegvdBatched", "W guards overwritten");
            return failures + 1;
        }
        for (int j = 0; j < n; ++j) {
            for (int i = n; i < lda; ++i)
                if (!same_bits(a_out[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * lda], guard_sentinel<T>()))
                    return failures + 1;
            for (int i = n; i < ldb; ++i)
                if (!same_bits(b_out[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * ldb], guard_sentinel<T>()))
                    return failures + 1;
        }
        if (is_fail) {
            if (std::memcmp(a_out.data(), A_orig[static_cast<std::size_t>(b)].data(), a_out.size() * sizeof(T)) != 0 ||
                w_all != std::vector<R>(static_cast<std::size_t>(n + 4), w_guard)) {
                report("hegvdBatched", "failed slot modified A or W");
                ++failures;
            }
            if (vectors && !alias_z) {
                const auto z_out = Z_buf.mats[static_cast<std::size_t>(b)].down();
                if (std::memcmp(z_out.data(), Z_orig[static_cast<std::size_t>(b)].data(), z_out.size() * sizeof(T)) != 0) {
                    report("hegvdBatched", "failed slot modified separate Z");
                    ++failures;
                }
            }
            continue;
        }
        std::vector<T> z_compact(static_cast<std::size_t>(n) * (vectors ? nev : 0));
        if (vectors) {
            const auto z_out = alias_z ? a_out : Z_buf.mats[static_cast<std::size_t>(b)].down();
            if (!alias_z) {
                for (int j = 0; j < zcols; ++j)
                    for (int i = 0; i < ldz; ++i)
                        if ((j >= nev || i >= n) &&
                            !same_bits(z_out[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * ldz],
                                       guard_sentinel<T>())) {
                            report("hegvdBatched", "Z padding or extra cols overwritten");
                            return failures + 1;
                        }
            }
            for (int j = 0; j < nev; ++j)
                for (int i = 0; i < n; ++i)
                    z_compact[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * n] =
                        z_out[static_cast<std::size_t>(i) + static_cast<std::size_t>(j) * ldz];
        }
        generalized_test::verify<T>(h, n, vectors ? nev : 0, w_all.data() + 2, z_compact, repeated);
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
        failures += check_potrf_batched<T>(h, uplo, 67, 5, 4, 1, 41);
        failures += check_potrf_batched<T>(h, uplo, 163, 3, 3, 2, 135);
        failures += check_potrf_batched<T>(h, uplo, 263, 5, 3, 1, 130);
        failures += check_potrf_batched<T>(h, uplo, 523, 3, 2, 1, 300);
        failures += check_potrf_batched<T>(h, uplo, 0, 0, 4, -1, 0);
        failures += check_potrf_batched<T>(h, uplo, 5, 0, 0, -1, 0);
    }

    for (char uplo : {'U', 'L'}) {
        failures += check_eig_batched<T>(h, 'V', uplo, 1, 1, 2, 3, 5, false, false);
        failures += check_eig_batched<T>(h, 'V', uplo, 9, 4, 3, 2, 6, false, true);
        failures += check_eig_batched<T>(h, 'V', uplo, 9, 5, 2, 0, 6, true, false);
        failures += check_eig_batched<T>(h, 'V', uplo, 33, 17, 3, 2, 3, false, false);
        failures += check_eig_batched<T>(h, 'V', uplo, 67, 29, 5, 3, 3, false, false);
        failures += check_eig_batched<T>(h, 'V', uplo, 67, 67, 2, 0, 2, true, false);
        failures += check_eig_batched<T>(h, 'V', uplo, 130, 47, 5, 3, 2, false, false);
        failures += check_eig_batched<T>(h, 'N', uplo, 67, 15, 3, 1, 2, false, false);
        failures += check_eig_batched<T>(h, 'V', uplo, 7, 0, 2, 1, 4, false, false);
        failures += check_eig_batched<T>(h, 'N', uplo, 7, 3, 1, 1, 4, false, false);
        failures += check_eig_batched<T>(h, 'V', uplo, 0, 0, 0, 0, 3, false, false);
        failures += check_eig_batched<T>(h, 'V', uplo, 5, 2, 0, 0, 0, false, false);
    }

    for (char uplo : {'U', 'L'}) {
        failures += check_geig_batched<T>(h, 'V', uplo, 1, 1, 2, 3, 2, 5, false, false);
        failures += check_geig_batched<T>(h, 'V', uplo, 11, 5, 3, 2, 4, 6, false, true);
        failures += check_geig_batched<T>(h, 'V', uplo, 67, 29, 3, 2, 4, 2, false, false);
        failures += check_geig_batched<T>(h, 'V', uplo, 130, 47, 5, 3, 2, 2, false, false);
        failures += check_geig_batched<T>(h, 'V', uplo, 9, 4, 2, 2, 0, 6, true, false);
        failures += check_geig_batched<T>(h, 'V', uplo, 7, 0, 2, 1, 1, 4, false, false);
        failures += check_geig_batched<T>(h, 'N', uplo, 7, 4, 1, 1, 1, 4, false, false);
        failures += check_geig_batched<T>(h, 'V', uplo, 7, 4, 2, 2, 2, 5, false, false, 2, 3);
        failures += check_geig_batched<T>(h, 'V', uplo, 7, 4, 2, 2, 2, 1, false, false, 0, 4);
        failures += check_geig_batched<T>(h, 'V', uplo, 0, 0, 0, 0, 0, 3, false, false);
        failures += check_geig_batched<T>(h, 'V', uplo, 5, 2, 0, 0, 0, 0, false, false);
    }
    return failures;
}

template <ddla::DdlaBackend Backend>
int check_rejections(const ddla::DdlaHandle_t& h, const ddla::DdlaHandle_t& other)
{
    int failures = 0;
    double a[32] = {}, b[32] = {}, w[16] = {}, z[32] = {};
    double* aa[2] = {a, a + 16};
    double* ba[2] = {b, b + 16};
    double* wa[2] = {w, w + 8};
    double* za[2] = {z, z + 16};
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

    expect_throw([&] { ddla::syevdBatched<double>(h, 'X', 'U', 2, 2, aa, 2, wa, za, 2, infos, 1); }, "syevd bad jobz");
    expect_throw([&] { ddla::syevdBatched<double>(h, 'V', 'U', 2, 3, aa, 2, wa, za, 2, infos, 1); }, "syevd nev > n");
    expect_throw([&] { ddla::syevdBatched<double>(h, 'V', 'U', 2, 2, aa, 2, wa, aa, 3, infos, 1); }, "syevd Z==A bad ldz");
    expect_throw([&] { ddla::syevdBatched<double>(h, 'V', 'U', 2, 2, aa, 2, wa, nullptr, 2, infos, 1); }, "syevd null Zarray");

    expect_throw([&] { ddla::sygvdBatched<double>(h, 'V', 'U', 2, 2, aa, 2, aa, 2, wa, za, 2, infos, 1); }, "sygvd A==B");
    expect_throw([&] { ddla::sygvdBatched<double>(h, 'V', 'U', 2, 2, aa, 2, ba, 2, wa, ba, 2, infos, 1); }, "sygvd Z==B");
    expect_throw([&] { ddla::sygvdBatched<double>(h, 'V', 'U', 2, 2, aa, 2, ba, 1, wa, za, 2, infos, 1); }, "sygvd bad ldb");

    if constexpr (Backend == ddla::DdlaBackend::CPU) {
        double* overlap_ab[1] = {a};
        expect_throw([&] { ddla::trsmBatched<double>(h, 'L', 'U', 'N', 'N', 2, 2, 1.0, overlap_ab, 2, overlap_ab, 2, 1); }, "trsm CPU overlap");
        expect_throw([&] { ddla::sygvdBatched<double>(h, 'V', 'U', 2, 2, aa, 2, overlap_ab, 2, wa, za, 2, infos, 1); }, "sygvd CPU overlap");
    }

    if (other) {
        expect_throw([&] { ddla::hermBatched<Backend, double>(other, 'U', 2, aa, 2, 1); }, "backend mismatch herm");
        expect_throw([&] { ddla::trsmBatched<Backend, double>(other, 'L', 'U', 'N', 'N', 2, 2, 1.0, aa, 2, ba, 2, 1); }, "backend mismatch trsm");
        expect_throw([&] { ddla::potrfBatched<Backend, double>(other, 'U', 2, aa, 2, infos, 1); }, "backend mismatch potrf");
        expect_throw([&] { ddla::syevdBatched<Backend, double>(other, 'V', 'U', 2, 2, aa, 2, wa, za, 2, infos, 1); }, "backend mismatch syevd");
        expect_throw([&] { ddla::sygvdBatched<Backend, double>(other, 'V', 'U', 2, 2, aa, 2, ba, 2, wa, za, 2, infos, 1); }, "backend mismatch sygvd");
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
    failures += check_geig_batched<double>(h, 'V', 'L', 9, 4, 2, 2, 2, 9, false, true);
    if (ddla::detail::ScopedBlasThreads::current() != blas_before) {
        report("omp blas restore", "thread count mutated after hegvdBatched");
        ++failures;
    }
    failures += check_eig_batched<std::complex<double>>(h, 'V', 'U', 9, 5, 2, 2, 9, false, false);
    if (ddla::detail::ScopedBlasThreads::current() != blas_before) {
        report("omp blas restore", "thread count mutated after heevdBatched");
        ++failures;
    }
    ddla::ddlaDestroy(h);
    return failures;
}

#if DDLA_HAS_GPU
struct ScopedEnv {
    const char* name;
    bool had;
    std::string prev;
    ScopedEnv(const char* n, const char* val) : name(n), had(false)
    {
        if (const char* old = std::getenv(name)) {
            had = true;
            prev = old;
        }
        setenv(name, val, 1);
    }
    ~ScopedEnv()
    {
        if (had) setenv(name, prev.c_str(), 1);
        else unsetenv(name);
    }
};

int check_gpu_evd_algo_modes(const ddla::DdlaHandle_t& h)
{
    int failures = 0;
    for (const char* algo : {"1stage", "2stage", "loop"}) {
        ScopedEnv env("DDLA_EVD_ALGO", algo);
        // Exercise n > 32, partial nev, complex Z, and b = 2 (multi-worker S2 on 2stage).
        failures += check_eig_batched<double>(h, 'V', 'L', 67, 29, 3, 2, 3, false, false);
        failures += check_eig_batched<std::complex<double>>(h, 'V', 'U', 67, 29, 3, 2, 3, false, false);
        failures += check_eig_batched<std::complex<double>>(h, 'V', 'L', 130, 47, 5, 3, 2, false, false);
        failures += check_geig_batched<std::complex<double>>(h, 'V', 'L', 67, 29, 3, 2, 4, 3, false, false, 1, 3);
    }
    // Non-power-of-two merges, deflated columns on both sides of the
    // selected prefix, and a wave with a full tile plus a clipped tile.
    for (const char* algo : {"1stage", "2stage"}) {
        ScopedEnv env("DDLA_EVD_ALGO", algo);
        failures += check_eig_batched<double>(h, 'V', 'U', 129, 65, 3, 2, 2, false, true);
        failures += check_eig_batched<std::complex<double>>(h, 'V', 'L', 193, 97, 2, 0, 2, true, true);
        failures += check_eig_batched<float>(h, 'V', 'L', 128, 128, 3, 2, 2, false, false);
        failures += check_eig_batched<std::complex<float>>(h, 'V', 'U', 131, 31, 3, 2, 2, false, true);
    }
    {
        ScopedEnv env("DDLA_EVD_ALGO", "auto");
        failures += check_geig_batched<std::complex<double>>(h, 'V', 'L', 67, 29, 3, 2, 4, 3, false, false, 1, 3);
    }
    return failures;
}
#endif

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
#if DDLA_HAS_GPU
    if constexpr (Backend == ddla::DdlaBackend::GPU) {
        failures += check_gpu_evd_algo_modes(h);
    }
#endif
    failures += check_rejections<Backend>(h, other);
    ddla::ddlaDestroy(h);
    return failures;
}

} // namespace

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &g_rank);

    int failures = check_hegvd_workspace();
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
