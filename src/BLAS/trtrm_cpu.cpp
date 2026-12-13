#include "trtrm_cpu.h"
#include "blas_impl.h"
#include "ddla_stream.h"
#include "host_threads.h"

#include <algorithm>
#include <cassert>
#include <complex>
#include <cstddef>
#include <type_traits>

namespace ddla { namespace blas_impl {

// Only a diagonal block can intersect the unstored half. Pack all of these
// once, applying op() to each. A short final block uses its own pitch.
template <typename T>
static void pack_diagonal(char uplo, char trans, int size, const T* src, int ld, T* dst)
{
    for (int j = 0; j < size; ++j) {
        for (int i = 0; i < size; ++i) {
            T value = (uplo == 'U' ? i <= j : i >= j)
                ? src[i + std::size_t(j)*ld] : T(0);
            if constexpr (!std::is_arithmetic_v<T>)
                if (trans == 'C') value = std::conj(value);
            dst[trans == 'N' ? i+j*size : j+i*size] = value;
        }
    }
}

// Independent tiles of C use at most two masked boundary products and
// one long GEMM through the dense interior of the active k interval.
template <typename T>
bool try_trtrm_cpu_tiles(const DdlaHandle_t& h, char ua, char xa, char ub, char xb,
    int n, const T& alpha, const T* a, int lda, const T* b, int ldb,
    const T& beta, T* c, int ldc, T* work)
{
#ifndef _OPENMP
    return false;
#else
    if (n < 512 || h->host_threads < 2) return false;
    constexpr auto cpu = DdlaBackend::CPU;
    const bool ta = xa != 'N', tb = xb != 'N';
    const bool upper_a = (ua == 'U') != ta, upper_b = (ub == 'U') != tb;
    const bool same = upper_a == upper_b;
    const int threads = h->host_threads;
    // Matching triangles have only half the output tiles. Split them
    // further at small orders so even a short team has work to share.
    const bool small_tiles = (same && n < 1024) || (threads > 8 && n < 2048);
    const int block = small_tiles ? 64 : 128;
    assert(2*block <= trtrm_panel_width);
    const int count = 1 + (n-1)/block;
    auto size = [&](int i) { return std::min(block,n-i); };
    auto diag_a = [&](int i) { return work + std::size_t(i)*block; };
    auto diag_b = [&](int j) { return work + (std::size_t(n)+j)*block; };
    detail::ScopedBlasThreads serial_blas(1);
    #pragma omp parallel num_threads(threads)
    {
        #pragma omp for schedule(static)
        for (int t = 0; t < count; ++t) {
            const int i = t*block;
            pack_diagonal(ua,xa,size(i),a+i+std::size_t(i)*lda,lda,diag_a(i));
            pack_diagonal(ub,xb,size(i),b+i+std::size_t(i)*ldb,ldb,diag_b(i));
        }
        // Visit the longest contractions first to limit the tail of the
        // dynamic schedule. No worker shares an output with another.
        #pragma omp for schedule(dynamic)
        for (long long t = 0; t < static_cast<long long>(count)*count; ++t) {
            const int i = (upper_a ? t%count : count-1-t%count)*block;
            const int j = (upper_b ? count-1-t/count : t/count)*block;
            if (same && (upper_a ? i >= j : i <= j)) continue;
            const int first = std::max(upper_a ? i : 0,upper_b ? 0 : j);
            const int end = std::min(upper_a ? n : i+size(i),upper_b ? j+size(j) : n);
            T* const out = c+i+std::size_t(j)*ldc;
            int k = first;
            while (k < end) {
                const T* ap = k == i ? diag_a(i) :
                    a + (ta ? k+std::size_t(i)*lda : i+std::size_t(k)*lda);
                const T* bp = k == j ? diag_b(j) :
                    b + (tb ? j+std::size_t(k)*ldb : k+std::size_t(j)*ldb);
                int next = end;
                if (k == i || k == j) next = k+size(k);
                else {
                    if (i > k) next = std::min(next,i);
                    if (j > k) next = std::min(next,j);
                }
                gemm_run<cpu,T>(h,k == i ? 'N' : xa,k == j ? 'N' : xb,
                    size(i),size(j),next-k,alpha,
                    ap,k == i ? size(i) : lda,bp,k == j ? size(j) : ldb,
                    k == first ? beta : T(1),out,ldc);
                k = next;
            }
        }
        // The previous loop's barrier retires every reader of the packed
        // blocks. Reuse Bii in place and scatter only the selected triangle.
        if (same) {
            #pragma omp for schedule(static)
            for (int t = 0; t < count; ++t) {
                const int i = t*block, w = size(i);
                T* const tile = diag_b(i);
                trmm_run<cpu,T>(h,'L',upper_a ? 'U' : 'L','N','N',w,w,
                    alpha,diag_a(i),w,tile,w);
                for (int j = 0; j < w; ++j) {
                    T* const out = c+i+std::size_t(i+j)*ldc;
                    for (int r = upper_a ? 0 : j; r < (upper_a ? j+1 : w); ++r)
                        out[r] = beta == T(0) ? tile[r+j*w] : tile[r+j*w]+beta*out[r];
                }
            }
        }
    }
    return true;
#endif
}

#define INSTANTIATE(T) template bool try_trtrm_cpu_tiles<T>(const DdlaHandle_t&,char,char,char,char, \
    int,const T&,const T*,int,const T*,int,const T&,T*,int,T*)
INSTANTIATE(float);
INSTANTIATE(double);
INSTANTIATE(std::complex<float>);
INSTANTIATE(std::complex<double>);
#undef INSTANTIATE
}} // namespace ddla::blas_impl
