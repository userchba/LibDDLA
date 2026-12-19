// ---------------------------------------------------------------------------
// Local (single-process) Householder reflector application (ormqr / unmqr) and
// orthogonal Q generation (orgqr / ungqr) backed by LAPACK on CPU and
// cuSOLVER / hipSOLVER on GPU.
//
// Three components (plan_util.h): check -> workspace_size -> run.
// ---------------------------------------------------------------------------
#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>

#include "BLAS/blas_impl.h"
#include "ddla_connector.h"
#include "ddla_stream.h"
#include "helpers.h"
#include "instantiate.h"
#include "require_backend.h"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <complex>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

extern "C" {
void sormqr_(const char*, const char*, const int*, const int*, const int*, const float*,
             const int*, const float*, float*, const int*, float*, const int*, int*);
void dormqr_(const char*, const char*, const int*, const int*, const int*, const double*,
             const int*, const double*, double*, const int*, double*, const int*, int*);
void cunmqr_(const char*, const char*, const int*, const int*, const int*,
             const std::complex<float>*, const int*, const std::complex<float>*,
             std::complex<float>*, const int*, std::complex<float>*, const int*, int*);
void zunmqr_(const char*, const char*, const int*, const int*, const int*,
             const std::complex<double>*, const int*, const std::complex<double>*,
             std::complex<double>*, const int*, std::complex<double>*, const int*, int*);

void sorgqr_(const int*, const int*, const int*, float*, const int*, const float*,
             float*, const int*, int*);
void dorgqr_(const int*, const int*, const int*, double*, const int*, const double*,
             double*, const int*, int*);
void cungqr_(const int*, const int*, const int*, std::complex<float>*, const int*,
             const std::complex<float>*, std::complex<float>*, const int*, int*);
void zungqr_(const int*, const int*, const int*, std::complex<double>*, const int*,
             const std::complex<double>*, std::complex<double>*, const int*, int*);
}

namespace ddla {
namespace {

inline void lapack_ormqr(char side, char trans, int m, int n, int k, const float* a, int lda,
                         const float* tau, float* c, int ldc, float* work, int lwork, int* info)
{
    sormqr_(&side, &trans, &m, &n, &k, a, &lda, tau, c, &ldc, work, &lwork, info);
}
inline void lapack_ormqr(char side, char trans, int m, int n, int k, const double* a, int lda,
                         const double* tau, double* c, int ldc, double* work, int lwork, int* info)
{
    dormqr_(&side, &trans, &m, &n, &k, a, &lda, tau, c, &ldc, work, &lwork, info);
}
inline void lapack_ormqr(char side, char trans, int m, int n, int k,
                         const std::complex<float>* a, int lda, const std::complex<float>* tau,
                         std::complex<float>* c, int ldc, std::complex<float>* work, int lwork,
                         int* info)
{
    cunmqr_(&side, &trans, &m, &n, &k, a, &lda, tau, c, &ldc, work, &lwork, info);
}
inline void lapack_ormqr(char side, char trans, int m, int n, int k,
                         const std::complex<double>* a, int lda, const std::complex<double>* tau,
                         std::complex<double>* c, int ldc, std::complex<double>* work, int lwork,
                         int* info)
{
    zunmqr_(&side, &trans, &m, &n, &k, a, &lda, tau, c, &ldc, work, &lwork, info);
}

inline void lapack_orgqr(int m, int n, int k, float* a, int lda, const float* tau,
                         float* work, int lwork, int* info)
{
    sorgqr_(&m, &n, &k, a, &lda, tau, work, &lwork, info);
}
inline void lapack_orgqr(int m, int n, int k, double* a, int lda, const double* tau,
                         double* work, int lwork, int* info)
{
    dorgqr_(&m, &n, &k, a, &lda, tau, work, &lwork, info);
}
inline void lapack_orgqr(int m, int n, int k, std::complex<float>* a, int lda,
                         const std::complex<float>* tau, std::complex<float>* work, int lwork,
                         int* info)
{
    cungqr_(&m, &n, &k, a, &lda, tau, work, &lwork, info);
}
inline void lapack_orgqr(int m, int n, int k, std::complex<double>* a, int lda,
                         const std::complex<double>* tau, std::complex<double>* work, int lwork,
                         int* info)
{
    zungqr_(&m, &n, &k, a, &lda, tau, work, &lwork, info);
}

template <typename T>
int validate_lapack_lwork(T opt, const char* who)
{
    const auto optimal = std::real(opt);
    if (!std::isfinite(optimal) || optimal < 0
        || static_cast<long double>(optimal) > std::numeric_limits<int>::max())
        throw std::length_error(std::string(who) + ": LAPACK workspace length overflow");
    return std::max(1, static_cast<int>(optimal));
}

template <typename T>
int cpu_ormqr_lwork(char side, char trans, int m, int n, int k, const T* a, int lda,
                    const T* tau, T* c, int ldc)
{
    int info = 0;
    T opt{};
    lapack_ormqr(side, trans, m, n, k, a, lda, tau, c, ldc, &opt, -1, &info);
    if (info != 0) throw std::runtime_error("ormqr: LAPACK workspace query failed");
    return validate_lapack_lwork(opt, "ormqr");
}

template <typename T>
int cpu_orgqr_lwork(int m, int n, int k, T* a, int lda, const T* tau)
{
    int info = 0;
    T opt{};
    lapack_orgqr(m, n, k, a, lda, tau, &opt, -1, &info);
    if (info != 0) throw std::runtime_error("orgqr: LAPACK workspace query failed");
    return validate_lapack_lwork(opt, "orgqr");
}

#if DDLA_HAS_GPU

inline gpusolverStatus_t ormqr_buffer_size(gpusolverHandle_t h, gpusolverSideMode_t side,
                                           gpusolverOperation_t trans, int m, int n, int k,
                                           const float* a, int lda, const float* tau, float* c,
                                           int ldc, int* lwork)
{
    return gpusolverSormqr_bufferSize(h, side, trans, m, n, k, const_cast<float*>(a), lda,
                                      const_cast<float*>(tau), c, ldc, lwork);
}
inline gpusolverStatus_t ormqr_buffer_size(gpusolverHandle_t h, gpusolverSideMode_t side,
                                           gpusolverOperation_t trans, int m, int n, int k,
                                           const double* a, int lda, const double* tau, double* c,
                                           int ldc, int* lwork)
{
    return gpusolverDormqr_bufferSize(h, side, trans, m, n, k, const_cast<double*>(a), lda,
                                      const_cast<double*>(tau), c, ldc, lwork);
}
inline gpusolverStatus_t ormqr_buffer_size(gpusolverHandle_t h, gpusolverSideMode_t side,
                                           gpusolverOperation_t trans, int m, int n, int k,
                                           const std::complex<float>* a, int lda,
                                           const std::complex<float>* tau, std::complex<float>* c,
                                           int ldc, int* lwork)
{
    return gpusolverCunmqr_bufferSize(h, side, trans, m, n, k,
                                      reinterpret_cast<gpusolverComplex*>(const_cast<std::complex<float>*>(a)),
                                      lda,
                                      reinterpret_cast<gpusolverComplex*>(const_cast<std::complex<float>*>(tau)),
                                      reinterpret_cast<gpusolverComplex*>(c), ldc, lwork);
}
inline gpusolverStatus_t ormqr_buffer_size(gpusolverHandle_t h, gpusolverSideMode_t side,
                                           gpusolverOperation_t trans, int m, int n, int k,
                                           const std::complex<double>* a, int lda,
                                           const std::complex<double>* tau, std::complex<double>* c,
                                           int ldc, int* lwork)
{
    return gpusolverZunmqr_bufferSize(h, side, trans, m, n, k,
                                      reinterpret_cast<gpusolverDoubleComplex*>(const_cast<std::complex<double>*>(a)),
                                      lda,
                                      reinterpret_cast<gpusolverDoubleComplex*>(const_cast<std::complex<double>*>(tau)),
                                      reinterpret_cast<gpusolverDoubleComplex*>(c), ldc, lwork);
}

inline gpusolverStatus_t ormqr_call(gpusolverHandle_t h, gpusolverSideMode_t side,
                                    gpusolverOperation_t trans, int m, int n, int k,
                                    const float* a, int lda, const float* tau, float* c, int ldc,
                                    float* work, int lwork, int* info)
{
    return gpusolverSormqr(h, side, trans, m, n, k, const_cast<float*>(a), lda,
                           const_cast<float*>(tau), c, ldc, work, lwork, info);
}
inline gpusolverStatus_t ormqr_call(gpusolverHandle_t h, gpusolverSideMode_t side,
                                    gpusolverOperation_t trans, int m, int n, int k,
                                    const double* a, int lda, const double* tau, double* c, int ldc,
                                    double* work, int lwork, int* info)
{
    return gpusolverDormqr(h, side, trans, m, n, k, const_cast<double*>(a), lda,
                           const_cast<double*>(tau), c, ldc, work, lwork, info);
}
inline gpusolverStatus_t ormqr_call(gpusolverHandle_t h, gpusolverSideMode_t side,
                                    gpusolverOperation_t trans, int m, int n, int k,
                                    const std::complex<float>* a, int lda,
                                    const std::complex<float>* tau, std::complex<float>* c,
                                    int ldc, std::complex<float>* work, int lwork, int* info)
{
    return gpusolverCunmqr(h, side, trans, m, n, k,
                           reinterpret_cast<gpusolverComplex*>(const_cast<std::complex<float>*>(a)),
                           lda,
                           reinterpret_cast<gpusolverComplex*>(const_cast<std::complex<float>*>(tau)),
                           reinterpret_cast<gpusolverComplex*>(c), ldc,
                           reinterpret_cast<gpusolverComplex*>(work), lwork, info);
}
inline gpusolverStatus_t ormqr_call(gpusolverHandle_t h, gpusolverSideMode_t side,
                                    gpusolverOperation_t trans, int m, int n, int k,
                                    const std::complex<double>* a, int lda,
                                    const std::complex<double>* tau, std::complex<double>* c,
                                    int ldc, std::complex<double>* work, int lwork, int* info)
{
    return gpusolverZunmqr(h, side, trans, m, n, k,
                           reinterpret_cast<gpusolverDoubleComplex*>(const_cast<std::complex<double>*>(a)),
                           lda,
                           reinterpret_cast<gpusolverDoubleComplex*>(const_cast<std::complex<double>*>(tau)),
                           reinterpret_cast<gpusolverDoubleComplex*>(c), ldc,
                           reinterpret_cast<gpusolverDoubleComplex*>(work), lwork, info);
}

inline gpusolverStatus_t orgqr_buffer_size(gpusolverHandle_t h, int m, int n, int k, float* a,
                                           int lda, const float* tau, int* lwork)
{
    return gpusolverSorgqr_bufferSize(h, m, n, k, a, lda, const_cast<float*>(tau), lwork);
}
inline gpusolverStatus_t orgqr_buffer_size(gpusolverHandle_t h, int m, int n, int k, double* a,
                                           int lda, const double* tau, int* lwork)
{
    return gpusolverDorgqr_bufferSize(h, m, n, k, a, lda, const_cast<double*>(tau), lwork);
}
inline gpusolverStatus_t orgqr_buffer_size(gpusolverHandle_t h, int m, int n, int k,
                                           std::complex<float>* a, int lda,
                                           const std::complex<float>* tau, int* lwork)
{
    return gpusolverCungqr_bufferSize(h, m, n, k, reinterpret_cast<gpusolverComplex*>(a), lda,
                                      reinterpret_cast<gpusolverComplex*>(const_cast<std::complex<float>*>(tau)),
                                      lwork);
}
inline gpusolverStatus_t orgqr_buffer_size(gpusolverHandle_t h, int m, int n, int k,
                                           std::complex<double>* a, int lda,
                                           const std::complex<double>* tau, int* lwork)
{
    return gpusolverZungqr_bufferSize(h, m, n, k, reinterpret_cast<gpusolverDoubleComplex*>(a), lda,
                                      reinterpret_cast<gpusolverDoubleComplex*>(const_cast<std::complex<double>*>(tau)),
                                      lwork);
}

inline gpusolverStatus_t orgqr_call(gpusolverHandle_t h, int m, int n, int k, float* a, int lda,
                                    const float* tau, float* work, int lwork, int* info)
{
    return gpusolverSorgqr(h, m, n, k, a, lda, const_cast<float*>(tau), work, lwork, info);
}
inline gpusolverStatus_t orgqr_call(gpusolverHandle_t h, int m, int n, int k, double* a, int lda,
                                    const double* tau, double* work, int lwork, int* info)
{
    return gpusolverDorgqr(h, m, n, k, a, lda, const_cast<double*>(tau), work, lwork, info);
}
inline gpusolverStatus_t orgqr_call(gpusolverHandle_t h, int m, int n, int k,
                                    std::complex<float>* a, int lda,
                                    const std::complex<float>* tau, std::complex<float>* work,
                                    int lwork, int* info)
{
    return gpusolverCungqr(h, m, n, k, reinterpret_cast<gpusolverComplex*>(a), lda,
                           reinterpret_cast<gpusolverComplex*>(const_cast<std::complex<float>*>(tau)),
                           reinterpret_cast<gpusolverComplex*>(work), lwork, info);
}
inline gpusolverStatus_t orgqr_call(gpusolverHandle_t h, int m, int n, int k,
                                    std::complex<double>* a, int lda,
                                    const std::complex<double>* tau, std::complex<double>* work,
                                    int lwork, int* info)
{
    return gpusolverZungqr(h, m, n, k, reinterpret_cast<gpusolverDoubleComplex*>(a), lda,
                           reinterpret_cast<gpusolverDoubleComplex*>(const_cast<std::complex<double>*>(tau)),
                           reinterpret_cast<gpusolverDoubleComplex*>(work), lwork, info);
}

#endif // DDLA_HAS_GPU

struct LocalApplyGeometry {
    char side = 'L';
    char trans = 'N';
    int m = 0, n = 0, k = 0, nq = 0, lda = 1, ldc = 1;
};

template <DdlaBackend Backend, bool Generate, typename T>
LocalApplyGeometry check_local(const DdlaHandle_t& h, char side, char trans, int m, int n, int k,
                               const T* a, int lda, const T* tau, T* c, int ldc)
{
    detail::require_backend<Backend>(h, "qr application");
    LocalApplyGeometry g;
    g.side = blas_impl::upper(side);
    g.trans = blas_impl::upper(trans);
    constexpr bool real = std::is_arithmetic_v<T>;
    if ((g.side != 'L' && g.side != 'R') ||
        (g.trans != 'N' && g.trans != 'C' && !(real && g.trans == 'T')))
        throw std::invalid_argument("qr application invalid side or transpose");
    // Standard LAPACK / vendor ORMQR expects 'T' rather than 'C' for real scalars.
    if (real && g.trans == 'C')
        g.trans = 'T';
    g.m = m;
    g.n = n;
    g.k = k;
    g.nq = g.side == 'L' ? m : n;
    g.lda = lda;
    g.ldc = ldc;
    if (m < 0 || n < 0 || k < 0 || k > g.nq || (Generate && (n > m || k > n)))
        throw std::invalid_argument("qr application invalid dimensions");
    if (lda < std::max(1, g.nq) || ldc < std::max(1, m))
        throw std::invalid_argument("qr application invalid leading dimension");
    const int cap = std::min(k, 32);
    if (cap && (g.nq > INT_MAX / 2 / cap || std::max(1, g.side == 'L' ? n : m) > INT_MAX / 2 / cap))
        throw std::overflow_error("qr application product collective exceeds int");
    if (!m || !n)
        return g;
    if ((Generate || k) && !c)
        throw std::invalid_argument("qr application missing output");
    if (!k)
        return g;
    if (!a || !tau)
        throw std::invalid_argument("qr application missing reflector data");
    const std::size_t out_bytes = (std::size_t(n - 1) * ldc + m) * sizeof(T);
    if constexpr (!Generate) {
        if (detail::matrix_overlaps(a, lda, g.nq, k, c, ldc, m, n) ||
            detail::memory_overlaps(tau, std::size_t(k) * sizeof(T), c, out_bytes))
            throw std::invalid_argument("qr application output overlaps factors or tau");
    } else if (detail::memory_overlaps(tau, std::size_t(k) * sizeof(T), c, out_bytes)) {
        throw std::invalid_argument("orgqr output overlaps tau");
    }
    return g;
}

template <typename T>
void identity_local(const DdlaHandle_t& h, int m, int n, T* a, int lda)
{
    const T one = T(1);
    for (int j = 0; j < n; ++j) {
        DDLA_CHECK(ddlaMemset(h, a + std::size_t(j) * lda, 0, std::size_t(m) * sizeof(T)));
        if (j < m)
            DDLA_CHECK(ddlaMemcpy(h, a + j + std::size_t(j) * lda, &one, sizeof(T)));
    }
    DDLA_CHECK(ddlaSynchronize(h));
}

template <typename T>
std::size_t ormqr_workspace_size(const DdlaHandle_t& h, const LocalApplyGeometry& g,
                                 const T* a, const T* tau, T* c)
{
    if (!g.m || !g.n || !g.k) return 0;
    if (h->backend == DdlaBackend::CPU) {
        return static_cast<std::size_t>(
            cpu_ormqr_lwork(g.side, g.trans, g.m, g.n, g.k, a, g.lda, tau, c, g.ldc)) * sizeof(T);
    }
#if DDLA_HAS_GPU
    int lwork = 0;
    SOLVER_CHECK(ormqr_buffer_size(
        static_cast<gpusolverHandle_t>(h->solverH),
        gpusolverSideMode(blas_impl::side(g.side)),
        gpusolverOperation(blas_impl::op(g.trans)),
        g.m, g.n, g.k, a, g.lda, tau, c, g.ldc, &lwork));
    return detail::padded_bytes<int>(1) + static_cast<std::size_t>(std::max(1, lwork)) * sizeof(T);
#else
    return 0;
#endif
}

template <typename T>
std::size_t orgqr_workspace_size(const DdlaHandle_t& h, const LocalApplyGeometry& g,
                                 T* a, const T* tau)
{
    if (!g.m || !g.n || !g.k) return 0;
    if (h->backend == DdlaBackend::CPU) {
        return static_cast<std::size_t>(
            cpu_orgqr_lwork(g.m, g.n, g.k, a, g.lda, tau)) * sizeof(T);
    }
#if DDLA_HAS_GPU
    int lwork = 0;
    SOLVER_CHECK(orgqr_buffer_size(
        static_cast<gpusolverHandle_t>(h->solverH),
        g.m, g.n, g.k, a, g.lda, tau, &lwork));
    return detail::padded_bytes<int>(1) + static_cast<std::size_t>(std::max(1, lwork)) * sizeof(T);
#else
    return 0;
#endif
}

template <DdlaBackend Backend, typename T>
void ormqr_run(const DdlaHandle_t& h, const LocalApplyGeometry& g, const T* a, const T* tau, T* c,
               void* backend_work, std::size_t backend_bytes)
{
    if (!g.m || !g.n || !g.k) return;
    if constexpr (Backend == DdlaBackend::CPU) {
        const int lwork = static_cast<int>(
            std::min<std::size_t>(backend_bytes / sizeof(T), std::numeric_limits<int>::max()));
        int info = 0;
        lapack_ormqr(g.side, g.trans, g.m, g.n, g.k, a, g.lda, tau, c, g.ldc,
                     static_cast<T*>(backend_work), lwork, &info);
        if (info != 0) throw std::runtime_error("ormqr: LAPACK call failed");
    } else {
#if DDLA_HAS_GPU
        char* const base = static_cast<char*>(backend_work);
        char* w = base;
        int* const d_info = detail::take<int>(w, 1);
        T* const work = reinterpret_cast<T*>(w);
        assert(static_cast<std::size_t>(w - base) <= backend_bytes);
        const std::size_t rest = backend_bytes - static_cast<std::size_t>(w - base);
        const int lwork = static_cast<int>(
            std::min<std::size_t>(rest / sizeof(T), std::numeric_limits<int>::max()));
        try {
            SOLVER_CHECK(ormqr_call(
                static_cast<gpusolverHandle_t>(h->solverH),
                gpusolverSideMode(blas_impl::side(g.side)),
                gpusolverOperation(blas_impl::op(g.trans)),
                g.m, g.n, g.k, a, g.lda, tau, c, g.ldc, work, lwork, d_info));
            DDLA_CHECK(ddlaSynchronize(h));
        } catch (...) {
            try { (void)ddlaSynchronize(h); } catch (...) {}
            throw;
        }
#endif
    }
}

template <DdlaBackend Backend, typename T>
void orgqr_run(const DdlaHandle_t& h, const LocalApplyGeometry& g, T* a, const T* tau,
               void* backend_work, std::size_t backend_bytes)
{
    if (!g.m || !g.n) return;
    if (!g.k) {
        identity_local(h, g.m, g.n, a, g.lda);
        return;
    }
    if constexpr (Backend == DdlaBackend::CPU) {
        const int lwork = static_cast<int>(
            std::min<std::size_t>(backend_bytes / sizeof(T), std::numeric_limits<int>::max()));
        int info = 0;
        lapack_orgqr(g.m, g.n, g.k, a, g.lda, tau, static_cast<T*>(backend_work), lwork, &info);
        if (info != 0) throw std::runtime_error("orgqr: LAPACK call failed");
    } else {
#if DDLA_HAS_GPU
        char* const base = static_cast<char*>(backend_work);
        char* w = base;
        int* const d_info = detail::take<int>(w, 1);
        T* const work = reinterpret_cast<T*>(w);
        assert(static_cast<std::size_t>(w - base) <= backend_bytes);
        const std::size_t rest = backend_bytes - static_cast<std::size_t>(w - base);
        const int lwork = static_cast<int>(
            std::min<std::size_t>(rest / sizeof(T), std::numeric_limits<int>::max()));
        try {
            SOLVER_CHECK(orgqr_call(
                static_cast<gpusolverHandle_t>(h->solverH),
                g.m, g.n, g.k, a, g.lda, tau, work, lwork, d_info));
            DDLA_CHECK(ddlaSynchronize(h));
        } catch (...) {
            try { (void)ddlaSynchronize(h); } catch (...) {}
            throw;
        }
#endif
    }
}

} // namespace

template <DdlaBackend B, class T>
void ormqr(const DdlaHandle_t& h, char side, char trans, int m, int n, int k,
           const T* a, int lda, const T* tau, T* c, int ldc, int& info)
{
    const auto g = check_local<B, false>(h, side, trans, m, n, k, a, lda, tau, c, ldc);
    info = 0;
    if (!m || !n || !k) return;
    const std::size_t bytes = ormqr_workspace_size(h, g, a, tau, c);
    vector<char> work(h, bytes);
    ormqr_run<B>(h, g, a, tau, c, work.data(), bytes);
}

template <DdlaBackend B, class T>
void orgqr(const DdlaHandle_t& h, int m, int n, int k, T* a, int lda, const T* tau, int& info)
{
    const auto g = check_local<B, true>(h, 'L', 'N', m, n, k, a, lda, tau, a, lda);
    info = 0;
    if (!m || !n) return;
    if (!k) {
        identity_local(h, m, n, a, lda);
        return;
    }
    const std::size_t bytes = orgqr_workspace_size(h, g, a, tau);
    vector<char> work(h, bytes);
    orgqr_run<B>(h, g, a, tau, work.data(), bytes);
}

#define DDLA_LOCAL_QR_APPLY(B, T)                                                                  \
    template void ormqr<B, T>(const DdlaHandle_t&, char, char, int, int, int, const T*, int,       \
                              const T*, T*, int, int&);                                            \
    template void orgqr<B, T>(const DdlaHandle_t&, int, int, int, T*, int, const T*, int&)
DDLA_FOR_EACH_BACKEND_TYPE(DDLA_LOCAL_QR_APPLY)
#undef DDLA_LOCAL_QR_APPLY

} // namespace ddla
