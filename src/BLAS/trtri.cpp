#include "BLAS/blas_impl.h"
#include "blas_enums.h"
#include "blas_pointer_mode.h"
#include "ddla_connector.h"
#include "ddla_stream.h"
#include "instantiate.h"
#include "inverse_local.h"
#include "plan_util.h"
#include "require_backend.h"
#include <complex>
#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include <limits>
#include <stdexcept>
#include <vector>

extern "C" {
void strtri_(const char *, const char *, const int *, float *, const int *, int *);
void dtrtri_(const char *, const char *, const int *, double *, const int *, int *);
void ctrtri_(const char *, const char *, const int *, std::complex<float> *, const int *, int *);
void ztrtri_(const char *, const char *, const int *, std::complex<double> *, const int *, int *);
}

namespace ddla::inverse_impl
{
#if DDLA_HAS_GPU && GPU_HAS_SOLVER_TRTRI
template <class T> gpuDataType_t inverse_data_type()
{
    if constexpr (std::is_same_v<T, float>)
        return GPU_R_32F;
    else if constexpr (std::is_same_v<T, double>)
        return GPU_R_64F;
    else if constexpr (std::is_same_v<T, std::complex<float>>)
        return GPU_C_32F;
    else
        return GPU_C_64F;
}
#endif

template <class T>
void trtri_local_workspace_size(const DdlaHandle_t &h, char u, char d, int n, T *a, int lda,
                                std::size_t *bytes, std::size_t *host)
{
    *bytes = *host = 0;
    if (n <= 0 || h->backend == DdlaBackend::CPU)
        return;
#if DDLA_HAS_GPU && GPU_HAS_SOLVER_TRTRI
    SOLVER_CHECK(gpusolverXtrtri_bufferSize(static_cast<gpusolverHandle_t>(h->solverH),
                                            blas_impl::fill(u), blas_impl::diag(d), n,
                                            inverse_data_type<T>(), a, lda, bytes, host));
#if GPU_NEEDS_TRTRI_WORKSPACE_BYTE_FIX
    if (*bytes > std::numeric_limits<std::size_t>::max() / sizeof(T))
        throw std::overflow_error("trtri: native workspace byte correction exceeds capacity");
    *bytes *= sizeof(T);
#endif
    if (d == 'U')
        *bytes += detail::padded_bytes<T>(n);
#else
    *bytes = detail::padded_bytes<T>(std::size_t(n) * n);
    *host = 2 * detail::padded_bytes<T>(n);
#endif
}

template <DdlaBackend B, class T>
void trtri_local_run(const DdlaHandle_t &h, char u, char d, int n, T *a, int lda, int *info,
                     void *work, std::size_t bytes, void *host, std::size_t host_bytes)
{
    if (!n) {
        DDLA_CHECK(ddlaMemset(h, info, 0, sizeof(int)));
        return;
    }
    if constexpr (B == DdlaBackend::CPU) {
        if constexpr (std::is_same_v<T, float>)
            strtri_(&u, &d, &n, a, &lda, info);
        else if constexpr (std::is_same_v<T, double>)
            dtrtri_(&u, &d, &n, a, &lda, info);
        else if constexpr (std::is_same_v<T, std::complex<float>>)
            ctrtri_(&u, &d, &n, a, &lda, info);
        else
            ztrtri_(&u, &d, &n, a, &lda, info);
    } else {
#if DDLA_HAS_GPU && GPU_HAS_SOLVER_TRTRI
        // cuSOLVER materializes ones on a unit diagonal. Preserve its stored
        // bytes, as LAPACK does, with a linear device buffer.
        char *bw = static_cast<char *>(work);
        T *diagonal = nullptr;
        if (d == 'U') {
            diagonal = detail::take<T>(bw, n);
            DDLA_CHECK(ddlaMemcpy2D(h, diagonal, sizeof(T), a,
                                    (std::size_t(lda) + 1) * sizeof(T), sizeof(T), n));
        }
        SOLVER_CHECK(gpusolverXtrtri(static_cast<gpusolverHandle_t>(h->solverH), blas_impl::fill(u),
                                     blas_impl::diag(d), n, inverse_data_type<T>(), a, lda, bw,
                                     bytes - std::size_t(bw - static_cast<char *>(work)), host,
                                     host_bytes, info));
        if (d == 'U')
            DDLA_CHECK(ddlaMemcpy2D(h, a, (std::size_t(lda) + 1) * sizeof(T), diagonal,
                                    sizeof(T), sizeof(T), n));
#elif DDLA_HAS_GPU
        // No portable hipSOLVER TRTRI. Device TRSM computes the inverse of
        // the local matrix; only linear diagonal/control data reaches HOST.
        char *hw = static_cast<char *>(host);
        T *diagonal = detail::take<T>(hw, n);
        T *ones = detail::take<T>(hw, n);
        int status = 0;
        if (d == 'N') {
            DDLA_CHECK(ddlaMemcpy2D(h, diagonal, sizeof(T), a, (std::size_t(lda) + 1) * sizeof(T),
                                    sizeof(T), n));
            DDLA_CHECK(ddlaSynchronize(h));
            for (int i = 0; i < n; ++i)
                if (diagonal[i] == T(0)) {
                    status = i + 1;
                    break;
                }
        }
        if (!status) {
            T *inverse = static_cast<T *>(work);
            DDLA_CHECK(ddlaMemset(h, inverse, 0, std::size_t(n) * n * sizeof(T)));
            std::fill(ones, ones + n, T(1));
            DDLA_CHECK(ddlaMemcpy2D(h, inverse, (std::size_t(n) + 1) * sizeof(T), ones, sizeof(T),
                                    sizeof(T), n));
            detail::blas_host_pointer_mode_scope pointer_mode(
                static_cast<gpublasHandle_t>(h->blasH));
            blas_impl::trsm_run<B, T>(h, 'L', u, 'N', d, n, n, T(1), a, lda, inverse, n);
            DDLA_CHECK(ddlaMemcpyTri(h, u, n, n, a, lda, inverse, n, d == 'N'));
        }
        DDLA_CHECK(ddlaMemcpy(h, info, &status, sizeof(int)));
        DDLA_CHECK(ddlaSynchronize(h));
#endif
    }
}
} // namespace ddla::inverse_impl

namespace ddla
{
template <DdlaBackend B, class T>
void trtri(const DdlaHandle_t &h, char u, char d, int n, T *a, int lda, int *info)
{
    detail::require_backend<B>(h, "trtri");
    u = detail::check_uplo(u);
    d = detail::check_diag(d);
    if (n < 0 || !info || (n && (!a || lda < std::max(1, n))))
        throw std::invalid_argument("trtri: invalid matrix, dimensions or INFO pointer");
    if (n && std::size_t(n - 1) * std::size_t(lda) + n >
                 std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(T))
        throw std::overflow_error("trtri: matrix address range exceeds capacity");
    std::size_t bytes = 0, host_bytes = 0;
    inverse_impl::trtri_local_workspace_size<T>(h, u, d, n, a, lda, &bytes, &host_bytes);
    vector<char> work(h, bytes);
    std::vector<char> host(host_bytes);
    try {
        inverse_impl::trtri_local_run<B, T>(h, u, d, n, a, lda, info, work.data(), bytes,
                                            host.data(), host_bytes);
        DDLA_CHECK(ddlaSynchronize(h));
    } catch (...) {
        (void)ddlaSynchronize(h);
        throw;
    }
}
#define INSTANTIATE(B, T)                                                                          \
    template void trtri<B, T>(const DdlaHandle_t &, char, char, int, T *, int, int *);             \
    template void inverse_impl::trtri_local_run<B, T>(const DdlaHandle_t &, char, char, int, T *,  \
                                                      int, int *, void *, std::size_t, void *,     \
                                                      std::size_t)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE)
#undef INSTANTIATE
#define QUERY(T)                                                                                   \
    template void inverse_impl::trtri_local_workspace_size<T>(                                     \
        const DdlaHandle_t &, char, char, int, T *, int, std::size_t *, std::size_t *)
DDLA_FOR_EACH_TYPE(QUERY)
#undef QUERY
} // namespace ddla
