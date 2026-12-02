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
#include <vector>

extern "C" {
void spotri_(const char *, const int *, float *, const int *, int *);
void dpotri_(const char *, const int *, double *, const int *, int *);
void cpotri_(const char *, const int *, std::complex<float> *, const int *, int *);
void zpotri_(const char *, const int *, std::complex<double> *, const int *, int *);
void slauum_(const char *, const int *, float *, const int *, int *);
void dlauum_(const char *, const int *, double *, const int *, int *);
void clauum_(const char *, const int *, std::complex<float> *, const int *, int *);
void zlauum_(const char *, const int *, std::complex<double> *, const int *, int *);
}

namespace ddla::inverse_impl
{
namespace
{
#if DDLA_HAS_GPU && GPU_HAS_SOLVER_POTRI
template <bool Product, class T>
int solver_query(const DdlaHandle_t &h, char u, int n, T *a, int lda)
{
    int count = 0;
    auto sh = static_cast<gpusolverHandle_t>(h->solverH);
    auto fill = blas_impl::fill(u);
    if constexpr (std::is_same_v<T, float>) {
        if constexpr (Product)
            SOLVER_CHECK(gpusolverSlauum_bufferSize(sh, fill, n, a, lda, &count));
        else
            SOLVER_CHECK(gpusolverSpotri_bufferSize(sh, fill, n, a, lda, &count));
    } else if constexpr (std::is_same_v<T, double>) {
        if constexpr (Product)
            SOLVER_CHECK(gpusolverDlauum_bufferSize(sh, fill, n, a, lda, &count));
        else
            SOLVER_CHECK(gpusolverDpotri_bufferSize(sh, fill, n, a, lda, &count));
    } else if constexpr (std::is_same_v<T, std::complex<float>>) {
        if constexpr (Product)
            SOLVER_CHECK(
                gpusolverClauum_bufferSize(sh, fill, n, (gpusolverComplex *)a, lda, &count));
        else
            SOLVER_CHECK(
                gpusolverCpotri_bufferSize(sh, fill, n, (gpusolverComplex *)a, lda, &count));
    } else {
        if constexpr (Product)
            SOLVER_CHECK(
                gpusolverZlauum_bufferSize(sh, fill, n, (gpusolverDoubleComplex *)a, lda, &count));
        else
            SOLVER_CHECK(
                gpusolverZpotri_bufferSize(sh, fill, n, (gpusolverDoubleComplex *)a, lda, &count));
    }
    return count;
}
template <bool Product, class T>
void solver_run(const DdlaHandle_t &h, char u, int n, T *a, int lda, T *work, int count, int *info)
{
    auto sh = static_cast<gpusolverHandle_t>(h->solverH);
    auto fill = blas_impl::fill(u);
    if constexpr (std::is_same_v<T, float>) {
        if constexpr (Product)
            SOLVER_CHECK(gpusolverSlauum(sh, fill, n, a, lda, work, count, info));
        else
            SOLVER_CHECK(gpusolverSpotri(sh, fill, n, a, lda, work, count, info));
    } else if constexpr (std::is_same_v<T, double>) {
        if constexpr (Product)
            SOLVER_CHECK(gpusolverDlauum(sh, fill, n, a, lda, work, count, info));
        else
            SOLVER_CHECK(gpusolverDpotri(sh, fill, n, a, lda, work, count, info));
    } else if constexpr (std::is_same_v<T, std::complex<float>>) {
        if constexpr (Product)
            SOLVER_CHECK(gpusolverClauum(sh, fill, n, (gpusolverComplex *)a, lda,
                                         (gpusolverComplex *)work, count, info));
        else
            SOLVER_CHECK(gpusolverCpotri(sh, fill, n, (gpusolverComplex *)a, lda,
                                         (gpusolverComplex *)work, count, info));
    } else {
        if constexpr (Product)
            SOLVER_CHECK(gpusolverZlauum(sh, fill, n, (gpusolverDoubleComplex *)a, lda,
                                         (gpusolverDoubleComplex *)work, count, info));
        else
            SOLVER_CHECK(gpusolverZpotri(sh, fill, n, (gpusolverDoubleComplex *)a, lda,
                                         (gpusolverDoubleComplex *)work, count, info));
    }
}
#endif
} // namespace

template <class T>
void lauum_workspace_size(const DdlaHandle_t &h, char u, int n, T *a, int lda, std::size_t *bytes,
                          std::size_t *host)
{
    *bytes = *host = 0;
    if (!n || h->backend == DdlaBackend::CPU)
        return;
#if DDLA_HAS_GPU && GPU_HAS_SOLVER_LAUUM
    *bytes = std::size_t(solver_query<true>(h, u, n, a, lda)) * sizeof(T);
#else
    std::size_t product = 0;
    blas_impl::trtrm_workspace_size<T>(h, n, &product);
    *bytes = detail::padded_bytes<T>(std::size_t(n) * n) + product;
#endif
}

template <DdlaBackend B, class T>
void lauum_run(const DdlaHandle_t &h, char u, int n, T *a, int lda, int *info, void *work,
               std::size_t bytes, void *, std::size_t)
{
    if (!n) {
        DDLA_CHECK(ddlaMemset(h, info, 0, sizeof(int)));
        return;
    }
    if constexpr (B == DdlaBackend::CPU) {
        if constexpr (std::is_same_v<T, float>)
            slauum_(&u, &n, a, &lda, info);
        else if constexpr (std::is_same_v<T, double>)
            dlauum_(&u, &n, a, &lda, info);
        else if constexpr (std::is_same_v<T, std::complex<float>>)
            clauum_(&u, &n, a, &lda, info);
        else
            zlauum_(&u, &n, a, &lda, info);
    } else {
#if DDLA_HAS_GPU && GPU_HAS_SOLVER_LAUUM
        solver_run<true>(h, u, n, a, lda, static_cast<T *>(work), int(bytes / sizeof(T)), info);
#elif DDLA_HAS_GPU
        char *bw = static_cast<char *>(work);
        T *product = detail::take<T>(bw, std::size_t(n) * n);
        detail::blas_host_pointer_mode_scope mode(static_cast<gpublasHandle_t>(h->blasH));
        blas_impl::trtrm_run<B, T>(h, u, u == 'U' ? 'N' : 'C', u, u == 'U' ? 'C' : 'N', n, T(1), a,
                                   lda, a, lda, T(0), product, n, bw,
                                   bytes - std::size_t(bw - static_cast<char *>(work)));
        DDLA_CHECK(ddlaMemcpyTri(h, u, n, n, a, lda, product, n, true));
        DDLA_CHECK(ddlaMemset(h, info, 0, sizeof(int)));
#endif
    }
}
} // namespace ddla::inverse_impl

namespace ddla
{
template <DdlaBackend B, class T>
void potri(const DdlaHandle_t &h, char u, int n, T *a, int lda, int *info)
{
    detail::require_backend<B>(h, "potri");
    u = detail::check_uplo(u);
    if (n < 0 || !info || (n && (!a || lda < std::max(1, n))))
        throw std::invalid_argument("potri: invalid matrix, dimensions or INFO pointer");
    if (n && std::size_t(n - 1) * std::size_t(lda) + n >
                 std::size_t(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(T))
        throw std::overflow_error("potri: matrix address range exceeds capacity");
    if (!n) {
        DDLA_CHECK(ddlaMemset(h, info, 0, sizeof(int)));
        return;
    }
    if constexpr (B == DdlaBackend::CPU) {
        if constexpr (std::is_same_v<T, float>)
            spotri_(&u, &n, a, &lda, info);
        else if constexpr (std::is_same_v<T, double>)
            dpotri_(&u, &n, a, &lda, info);
        else if constexpr (std::is_same_v<T, std::complex<float>>)
            cpotri_(&u, &n, a, &lda, info);
        else
            zpotri_(&u, &n, a, &lda, info);
    } else {
        std::size_t bytes = 0, host_bytes = 0;
        std::size_t inverse = 0, inverse_host = 0, product = 0, product_host = 0;
        inverse_impl::trtri_local_workspace_size<T>(h, u, 'N', n, a, lda, &inverse, &inverse_host);
        inverse_impl::lauum_workspace_size<T>(h, u, n, a, lda, &product, &product_host);
        bytes = std::max(inverse, product);
        host_bytes = std::max(inverse_host, product_host);
        vector<char> work(h, bytes);
        std::vector<char> host(host_bytes);
        try {
            // CUDA11.8 POTRI reports success even for a singular factor. Keep
            // TRTRI's first-zero status and form the product only on success.
            inverse_impl::trtri_local_run<B, T>(h, u, 'N', n, a, lda, info, work.data(), bytes,
                                                host.data(), host_bytes);
            int status = 0;
            DDLA_CHECK(ddlaMemcpy(h, &status, info, sizeof(int)));
            DDLA_CHECK(ddlaSynchronize(h));
            if (!status)
                inverse_impl::lauum_run<B, T>(h, u, n, a, lda, info, work.data(), bytes,
                                              host.data(), host_bytes);
            DDLA_CHECK(ddlaSynchronize(h));
        } catch (...) {
            (void)ddlaSynchronize(h);
            throw;
        }
    }
}
#define INST(B, T)                                                                                 \
    template void potri<B, T>(const DdlaHandle_t &, char, int, T *, int, int *);                   \
    template void inverse_impl::lauum_run<B, T>(const DdlaHandle_t &, char, int, T *, int, int *,  \
                                                void *, std::size_t, void *, std::size_t)
DDLA_FOR_EACH_BACKEND_TYPE(INST)
#undef INST
#define QUERY(T)                                                                                   \
    template void inverse_impl::lauum_workspace_size<T>(const DdlaHandle_t &, char, int, T *, int, \
                                                        std::size_t *, std::size_t *)
DDLA_FOR_EACH_TYPE(QUERY)
#undef QUERY
} // namespace ddla
