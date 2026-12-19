#include "blas_impl.h"
#include "blas_pointer_mode.h"
#include "ddla_stream.h"
#include "helpers.h"
#include "host_threads.h"
#include "instantiate.h"
#include "require_backend.h"

#include <algorithm>
#include <cctype>
#include <complex>
#include <stdexcept>

namespace ddla {
namespace {

#if DDLA_HAS_GPU

inline gpublasStatus_t gpublasTrsmBatchedCall(
    gpublasHandle_t handle,
    gpublasSideMode_t side,
    gpublasFillMode_t uplo,
    gpublasOperation_t trans,
    gpublasDiagType_t diag,
    int m,
    int n,
    const float& alpha,
    const float* const Aarray[],
    int lda,
    float* const Barray[],
    int ldb,
    int batchCount)
{
    return gpublasStrsmBatched(
        handle,
        side,
        uplo,
        trans,
        diag,
        m,
        n,
        &alpha,
        Aarray,
        lda,
        Barray,
        ldb,
        batchCount);
}

inline gpublasStatus_t gpublasTrsmBatchedCall(
    gpublasHandle_t handle,
    gpublasSideMode_t side,
    gpublasFillMode_t uplo,
    gpublasOperation_t trans,
    gpublasDiagType_t diag,
    int m,
    int n,
    const double& alpha,
    const double* const Aarray[],
    int lda,
    double* const Barray[],
    int ldb,
    int batchCount)
{
    return gpublasDtrsmBatched(
        handle,
        side,
        uplo,
        trans,
        diag,
        m,
        n,
        &alpha,
        Aarray,
        lda,
        Barray,
        ldb,
        batchCount);
}

inline gpublasStatus_t gpublasTrsmBatchedCall(
    gpublasHandle_t handle,
    gpublasSideMode_t side,
    gpublasFillMode_t uplo,
    gpublasOperation_t trans,
    gpublasDiagType_t diag,
    int m,
    int n,
    const std::complex<float>& alpha,
    const std::complex<float>* const Aarray[],
    int lda,
    std::complex<float>* const Barray[],
    int ldb,
    int batchCount)
{
    return gpublasCtrsmBatched(
        handle,
        side,
        uplo,
        trans,
        diag,
        m,
        n,
        reinterpret_cast<const gpublasComplex*>(&alpha),
        reinterpret_cast<const gpublasComplex* const*>(Aarray),
        lda,
        reinterpret_cast<gpublasComplex* const*>(Barray),
        ldb,
        batchCount);
}

inline gpublasStatus_t gpublasTrsmBatchedCall(
    gpublasHandle_t handle,
    gpublasSideMode_t side,
    gpublasFillMode_t uplo,
    gpublasOperation_t trans,
    gpublasDiagType_t diag,
    int m,
    int n,
    const std::complex<double>& alpha,
    const std::complex<double>* const Aarray[],
    int lda,
    std::complex<double>* const Barray[],
    int ldb,
    int batchCount)
{
    return gpublasZtrsmBatched(
        handle,
        side,
        uplo,
        trans,
        diag,
        m,
        n,
        reinterpret_cast<const gpublasDoubleComplex*>(&alpha),
        reinterpret_cast<const gpublasDoubleComplex* const*>(Aarray),
        lda,
        reinterpret_cast<gpublasDoubleComplex* const*>(Barray),
        ldb,
        batchCount);
}

#endif // DDLA_HAS_GPU

} // namespace

namespace blas_impl {

template <DdlaBackend Backend, typename T>
void trsmBatched_check(
    const DdlaHandle_t& handle,
    char side, char uplo, char trans, char diag,
    int m, int n,
    const T&,
    const T* const Aarray[], int lda,
    T* const Barray[], int ldb,
    int batchCount)
{
    detail::require_backend<Backend>(handle, "trsmBatched");

    const char s = upper(side);
    const char u = upper(uplo);
    const char t = upper(trans);
    const char d = upper(diag);
    if (s != 'L' && s != 'R')
        throw std::invalid_argument("trsmBatched: invalid side");
    if (u != 'U' && u != 'L')
        throw std::invalid_argument("trsmBatched: invalid uplo");
    if (t != 'N' && t != 'T' && t != 'C')
        throw std::invalid_argument("trsmBatched: invalid trans");
    if (d != 'U' && d != 'N')
        throw std::invalid_argument("trsmBatched: invalid diag");
    if (m < 0 || n < 0 || batchCount < 0)
        throw std::invalid_argument("trsmBatched: negative dimension or batchCount");

    const int ka = (s == 'L') ? m : n;
    if (lda < std::max(1, ka) || ldb < std::max(1, m))
        throw std::invalid_argument("trsmBatched: leading dimension too small");

    if (m == 0 || n == 0 || batchCount == 0) return;

    if (Aarray == nullptr || Barray == nullptr)
        throw std::invalid_argument("trsmBatched: null pointer array");

    if constexpr (Backend == DdlaBackend::CPU) {
        for (int i = 0; i < batchCount; ++i) {
            if (Aarray[i] == nullptr || Barray[i] == nullptr)
                throw std::invalid_argument("trsmBatched: null matrix in batch");
            if (detail::matrix_overlaps(Aarray[i], lda, ka, ka, Barray[i], ldb, m, n))
                throw std::invalid_argument("trsmBatched: output overlaps input");
        }
    }
}

template <DdlaBackend Backend, typename T>
void trsmBatched_run(
    const DdlaHandle_t& handle,
    char side, char uplo, char trans, char diag,
    int m, int n,
    const T& alpha,
    const T* const Aarray[], int lda,
    T* const Barray[], int ldb,
    int batchCount)
{
    if (m == 0 || n == 0 || batchCount == 0) return;

    const char s = upper(side);
    const char u = upper(uplo);
    const char t = upper(trans);
    const char d = upper(diag);

    if constexpr (Backend == DdlaBackend::CPU) {
        detail::for_each_product(handle->host_threads, batchCount, [&](int b) {
            trsm_run<DdlaBackend::CPU, T>(
                handle, s, u, t, d, m, n, alpha,
                const_cast<T*>(Aarray[b]), lda, Barray[b], ldb);
        });
    } else {
#if DDLA_HAS_GPU
        auto* const blas = static_cast<gpublasHandle_t>(handle->blasH);
        detail::blas_host_pointer_mode_scope mode(blas);
        BLAS_CHECK(gpublasTrsmBatchedCall(
            blas,
            blas_impl::side(s),
            blas_impl::fill(u),
            blas_impl::op(t),
            blas_impl::diag(d),
            m,
            n,
            alpha,
            Aarray,
            lda,
            Barray,
            ldb,
            batchCount));
#else
        (void)handle; (void)alpha; (void)Aarray; (void)lda; (void)Barray; (void)ldb;
#endif
    }
}

} // namespace blas_impl

template <DdlaBackend Backend, typename T>
void trsmBatched(
    const DdlaHandle_t& handle,
    char side, char uplo, char trans, char diag,
    int m, int n,
    const T& alpha,
    const T* const Aarray[], int lda,
    T* const Barray[], int ldb,
    int batchCount)
{
    blas_impl::trsmBatched_check<Backend, T>(
        handle, side, uplo, trans, diag, m, n, alpha, Aarray, lda, Barray, ldb, batchCount);
    blas_impl::trsmBatched_run<Backend, T>(
        handle, side, uplo, trans, diag, m, n, alpha, Aarray, lda, Barray, ldb, batchCount);
}

#define INSTANTIATE_TRSM_BATCHED(BACKEND, TYPE)                                \
    template void trsmBatched<BACKEND, TYPE>(                                  \
        const DdlaHandle_t&, char, char, char, char, int, int,                 \
        const TYPE&, const TYPE* const[], int, TYPE* const[], int, int);       \
    template void blas_impl::trsmBatched_check<BACKEND, TYPE>(                 \
        const DdlaHandle_t&, char, char, char, char, int, int,                 \
        const TYPE&, const TYPE* const[], int, TYPE* const[], int, int);       \
    template void blas_impl::trsmBatched_run<BACKEND, TYPE>(                   \
        const DdlaHandle_t&, char, char, char, char, int, int,                 \
        const TYPE&, const TYPE* const[], int, TYPE* const[], int, int)

DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_TRSM_BATCHED)

#undef INSTANTIATE_TRSM_BATCHED

} // namespace ddla
