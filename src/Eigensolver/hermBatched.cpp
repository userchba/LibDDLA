#include "lapack_impl.h"
#include "ddla_stream.h"
#include "helpers.h"
#include "host_threads.h"
#include "instantiate.h"
#include "plan_util.h"
#include "require_backend.h"

#include <algorithm>
#include <cctype>
#include <complex>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace ddla {
namespace lapack_impl {

#if DDLA_HAS_GPU
template <typename T>
void herm_batched_gpu_launch(
    const DdlaHandle_t& handle, bool upper, int n,
    T* const Aarray[], int lda, int batchCount, bool hermitian);
#endif

} // namespace lapack_impl

namespace {

template <typename U>
inline void herm_make_real(U&) {}

template <typename R>
inline void herm_make_real(std::complex<R>& v)
{
    v = std::complex<R>(v.real(), R(0));
}

template <typename T>
void cpu_complete_matrix(T* a, int n, int lda, bool upper, bool hermitian)
{
    const long long ld = lda;
    for (int c = 0; c < n; ++c) {
        if (hermitian) herm_make_real(a[c + c * ld]);
        for (int r = upper ? c + 1 : 0; r < (upper ? n : c); ++r)
            a[r + c * ld] = detail::host_conj(a[c + r * ld], hermitian);
    }
}

} // namespace

namespace lapack_impl {

template <DdlaBackend Backend, typename T>
char hermBatched_check(
    const DdlaHandle_t& handle,
    char uplo,
    int n,
    T* const Aarray[],
    int lda,
    int batchCount,
    bool hermitian)
{
    const char* name = hermitian ? "hermBatched" : "syrmBatched";
    detail::require_backend<Backend>(handle, name);

    const char u = static_cast<char>(std::toupper(static_cast<unsigned char>(uplo)));
    if (u != 'U' && u != 'L')
        throw std::invalid_argument(std::string(name) + ": uplo must be 'U' or 'L'");
    if (n < 0 || batchCount < 0)
        throw std::invalid_argument(std::string(name) + ": negative n or batchCount");
    if (lda < std::max(1, n))
        throw std::invalid_argument(std::string(name) + ": lda too small");
    if (n == 0 || batchCount == 0) return u;
    if (Aarray == nullptr)
        throw std::invalid_argument(std::string(name) + ": null Aarray");

    if constexpr (Backend == DdlaBackend::CPU) {
        for (int i = 0; i < batchCount; ++i) {
            if (Aarray[i] == nullptr)
                throw std::invalid_argument(std::string(name) + ": null matrix in Aarray");
        }
    }
    return u;
}

template <DdlaBackend Backend, typename T>
void hermBatched_run(
    const DdlaHandle_t& handle,
    char uplo,
    int n,
    T* const Aarray[],
    int lda,
    int batchCount,
    bool hermitian)
{
    if (n == 0 || batchCount == 0) return;

    const bool upper = static_cast<char>(std::toupper(static_cast<unsigned char>(uplo))) == 'U';
    if constexpr (Backend == DdlaBackend::CPU) {
        detail::for_each_product(handle->host_threads, batchCount, [&](int b) {
            cpu_complete_matrix(Aarray[b], n, lda, upper, hermitian);
        });
    } else {
#if DDLA_HAS_GPU
        herm_batched_gpu_launch<T>(handle, upper, n, Aarray, lda, batchCount, hermitian);
#else
        (void)handle; (void)Aarray; (void)lda; (void)hermitian; (void)upper;
#endif
    }
}

} // namespace lapack_impl

template <DdlaBackend Backend, typename T>
void hermBatched(
    const DdlaHandle_t& handle,
    char uplo,
    int n,
    T* const Aarray[],
    int lda,
    int batchCount)
{
    const char u = lapack_impl::hermBatched_check<Backend, T>(
        handle, uplo, n, Aarray, lda, batchCount, true);
    lapack_impl::hermBatched_run<Backend, T>(
        handle, u, n, Aarray, lda, batchCount, true);
}

template <DdlaBackend Backend, typename T>
void syrmBatched(
    const DdlaHandle_t& handle,
    char uplo,
    int n,
    T* const Aarray[],
    int lda,
    int batchCount)
{
    const char u = lapack_impl::hermBatched_check<Backend, T>(
        handle, uplo, n, Aarray, lda, batchCount, false);
    lapack_impl::hermBatched_run<Backend, T>(
        handle, u, n, Aarray, lda, batchCount, false);
}

#define INSTANTIATE_HERM_BATCHED(BACKEND, TYPE)                                \
    template void hermBatched<BACKEND, TYPE>(                                  \
        const DdlaHandle_t&, char, int, TYPE* const[], int, int);              \
    template void syrmBatched<BACKEND, TYPE>(                                  \
        const DdlaHandle_t&, char, int, TYPE* const[], int, int);              \
    template char lapack_impl::hermBatched_check<BACKEND, TYPE>(               \
        const DdlaHandle_t&, char, int, TYPE* const[], int, int, bool);        \
    template void lapack_impl::hermBatched_run<BACKEND, TYPE>(                 \
        const DdlaHandle_t&, char, int, TYPE* const[], int, int, bool)

DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_HERM_BATCHED)

#undef INSTANTIATE_HERM_BATCHED

} // namespace ddla
