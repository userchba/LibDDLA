#include "blas_impl.h"
#include "plan_util.h"
#include "gemm_mixed_cpu.h"
#include "ddla_stream.h"
#include "host_threads.h"

#include <algorithm>
#include <cassert>
#include <complex>
#include <cstddef>
#include <limits>
#include <memory>
#include <type_traits>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace ddla { namespace detail {
// RC: A [Br | Bi] = [Cr | Ci]. The two real planes are adjacent column panels,
// so one real GEMM reuses A for both components.
template <typename R>
void mixed_pack_right(char trans, int kk, int nn, const std::complex<R>* B, int ldb,
                R* packed)
{
    const bool conjugate = trans == 'C';
    for (int j = 0; j < nn; ++j) {
        R* re = packed + std::size_t(j)*kk;
        R* im = re + std::size_t(nn)*kk;
        for (int l = 0; l < kk; ++l) {
            const auto z = trans == 'N' ? B[l + std::size_t(j)*ldb]
                                       : B[j + std::size_t(l)*ldb];
            re[l] = z.real();
            im[l] = conjugate ? -z.imag() : z.imag();
        }
    }
}

// CR uses interleaved real/imaginary row pairs: op(A) B = C becomes a
// 2m-by-k real GEMM. For N, std::complex already has this scalar layout;
// transpose/conjugate cases normalize into the same layout here.
template <typename R>
void mixed_pack_left(char trans, int mm, int kk, const std::complex<R>* A, int lda,
               R* packed)
{
    const bool conjugate = trans == 'C';
    for (int l = 0; l < kk; ++l) {
        R* column = packed + std::size_t(l)*(2*mm);
        for (int i = 0; i < mm; ++i) {
            const auto z = trans == 'N' ? A[i + std::size_t(l)*lda]
                                       : A[l + std::size_t(i)*lda];
            column[2*i] = z.real();
            column[2*i+1] = conjugate ? -z.imag() : z.imag();
        }
    }
}

template <typename R, bool CR>
void mixed_combine(int mm, int nn, const R* result, std::complex<R> alpha,
             std::complex<R> beta, std::complex<R>* C, int ldc)
{
    const int ldr = CR ? 2*mm : mm;
    const int step = CR ? 2 : 1;
    const std::size_t imaginary = CR ? 1 : std::size_t(mm)*nn;
    const bool unit_alpha = alpha == R(1), zero_beta = beta == R(0);
    for (int j = 0; j < nn; ++j) {
        const R* re = result + std::size_t(j)*ldr;
        const R* im = re + imaginary;
        auto* out = C + std::size_t(j)*ldc;
        if (unit_alpha && zero_beta) {
            for (int i = 0; i < mm; ++i)
                out[i] = {re[step*i], im[step*i]};
        } else {
            for (int i = 0; i < mm; ++i) {
                const auto z = alpha * std::complex<R>(re[step*i], im[step*i]);
                // In particular, beta=0 must not read NaN-poisoned C.
                out[i] = zero_beta ? z : z + beta*out[i];
            }
        }
    }
}


namespace {

// Each worker owns complete output tiles, including conversion and the final
// alpha/beta update. Real BLAS supplies its tuned microkernel and packing; its
// internal team is held at one while the outer OpenMP team supplies parallelism.
// Scratch is bounded per worker, independent of the full matrix dimensions.
// The longer tile dimension reduces duplication of the complex-operand pack.
constexpr int mixed_short = 128, mixed_long = 512, mixed_kb = 512;

// The tiling of one product, derived identically by the size and the run: the
// worker team, mb x nb output tiles over an nr x nc grid, kb-deep panels, and
// each worker's slot [ packed operand (pack_size) | real result (result_size) ].
void mixed_tiles(const DdlaHandle_t& h, int m, int n, int k, bool cr,
                 int& threads, int& mb, int& nb, int& kb, int& nr, int& nc,
                 std::size_t& pack_size, std::size_t& result_size, bool rebalance)
{
    threads = 1;
    const int budget = std::max(1, h->host_threads);
#ifdef _OPENMP
    if (double(m)*n*k >= double(1 << 18)) threads = budget;
#else
    (void)budget;
#endif
    mb = std::min(m, cr ? mixed_short : mixed_long);
    nb = std::min(n, cr ? mixed_long : mixed_short);
    auto rows = [&] { return 1 + (m-1)/mb; };
    auto cols = [&] { return 1 + (n-1)/nb; };
    // Small matrices still need enough independent tiles for the entire team.
    // Count after each split; do not clamp a thread-grid dimension and silently
    // discard half the available workers. Rebalance the edge tiles afterwards.
    while (static_cast<long long>(rows())*cols() < threads && (mb > 1 || nb > 1)) {
        if ((mb >= nb && mb > 1) || nb <= 1) mb = (mb+1)/2;
        else nb = (nb+1)/2;
    }
    mb = 1 + (m-1)/rows();
    nb = 1 + (n-1)/cols();
    nr = rows(); nc = cols();
    threads = static_cast<int>(std::min<long long>(threads, static_cast<long long>(nr)*nc));
    // A single worker can use a deeper panel without multiplying the shared-cache footprint.
    kb = std::min(k, threads == 1 ? 2*mixed_kb : mixed_kb);
    pack_size = std::size_t(2)*kb*(cr ? mb : nb);
    result_size = std::size_t(2)*mb*nb;
    // The workspace query keeps the original bound for all tail panels.
    // When the last wave would leave many workers idle, try an evenly
    // divided grid. Prefer fewer copies of the complex panel, subject to
    // a useful BLAS tile and the original per-worker scratch bound.
    const long long tiles = static_cast<long long>(nr)*nc;
    // Matching the tile count to a wide team can force shorter k panels
    // and more BLAS calls. Keep the original grid for large teams and
    // require a longer contraction above four workers.
    const int min_depth = threads == 4 ? mixed_kb : 4*mixed_kb;
    if (rebalance && threads >= 4 && threads <= 8 && k >= min_depth &&
        tiles > threads && tiles < 2*threads) {
        for (int parts = 1; parts <= threads; ++parts) {
            if (threads % parts != 0) continue;
            const int row_parts = cr ? threads/parts : parts;
            const int col_parts = cr ? parts : threads/parts;
            const int rows_per_tile = 1 + (m-1)/row_parts;
            const int cols_per_tile = 1 + (n-1)/col_parts;
            if (rows_per_tile > mixed_long || cols_per_tile > mixed_long ||
                rows_per_tile < 16 || cols_per_tile < 16) continue;
            // Guard against narrow strips that waste the BLAS microkernel.
            if (std::max(rows_per_tile,cols_per_tile) > 16*std::min(rows_per_tile,cols_per_tile)) continue;
            const int packed = cr ? rows_per_tile : cols_per_tile;
            const auto result = std::size_t(2)*rows_per_tile*cols_per_tile;
            const auto capacity = pack_size+result_size;
            if (result + std::size_t(2)*packed*256 > capacity) continue;
            mb = rows_per_tile;
            nb = cols_per_tile;
            nr = rows();
            nc = cols();
            if (result + std::size_t(2)*packed*kb > capacity) kb = 256;
            pack_size = std::size_t(2)*packed*kb;
            result_size = result;
            break;
        }
    }
}

template <typename R, bool CR>
void mixed_gemm(const DdlaHandle_t& h, char ta, char tb, int m, int n, int k,
                std::complex<R> alpha,
                const std::conditional_t<CR, std::complex<R>, R>* A, int lda,
                const std::conditional_t<CR, R, std::complex<R>>* B, int ldb,
                std::complex<R> beta, std::complex<R>* C, int ldc, bool product,
                void* work, [[maybe_unused]] std::size_t bytes)
{
    const int budget = std::max(1, h->host_threads);
    if (!product) {
        if (beta == R(1)) return;
        const bool zero = beta == R(0);
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(budget)
#endif
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < m; ++i) {
                auto& c = C[i + std::size_t(j)*ldc];
                c = zero ? std::complex<R>(0) : beta*c;
            }
        return;
    }

    int threads, mb, nb, kb, nr, nc;
    std::size_t pack_size, result_size;
    mixed_tiles(h, m, n, k, CR, threads, mb, nb, kb, nr, nc, pack_size, result_size, true);
    const long long tiles = static_cast<long long>(nr) * nc;
    // The complex array's guaranteed real scalar view avoids a duplicate pack
    // before BLAS. Keep the packed route if doubling a padded lda cannot fit
    // the BLAS integer type; the query remains conservative for either route.
    const bool direct_left = CR && ta == 'N' && lda <= std::numeric_limits<int>::max()/2;
    // [ worker slots: threads x (packed operand | real result) ]
    char* w = static_cast<char*>(work);
    R* const scratch = take<R>(w, static_cast<std::size_t>(threads) * (pack_size + result_size));
    assert(static_cast<std::size_t>(w - static_cast<char*>(work)) <= bytes);
    ScopedBlasThreads serial_blas(1);
#ifdef _OPENMP
    // Always enter the requested team, even for a one-worker tail. With
    // LLVM OpenMP, a false parallel-if can leave num_threads(1) pending
    // for the next parallel region, stranding a threaded BLAS call.
    #pragma omp parallel num_threads(threads)
#endif
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        R* const packed = scratch + static_cast<std::size_t>(tid) * (pack_size + result_size);
        R* const result = packed + pack_size;
        // A work-sharing loop remains correct with dynamic or serialized nested
        // teams: all logical tiles execute even if fewer workers are granted.
#ifdef _OPENMP
        #pragma omp for schedule(static)
#endif
        for (long long tile = 0; tile < tiles; ++tile) {
            const int i0 = static_cast<int>(tile%nr)*mb;
            const int j0 = static_cast<int>(tile/nr)*nb;
            const int mm = std::min(mb, m-i0), nn = std::min(nb, n-j0);
            if constexpr (CR) {
                if (tiles <= threads && direct_left && ldc <= std::numeric_limits<int>::max()/2 &&
                    alpha.imag() == R(0) && beta.imag() == R(0)) {
                    const auto* bp = B + (tb == 'N' ? std::size_t(j0)*ldb : j0);
                    blas_impl::gemm_run<DdlaBackend::CPU,R>(h,'N',tb,2*mm,nn,k,alpha.real(),
                        reinterpret_cast<const R*>(A+i0),2*lda,bp,ldb,beta.real(),
                        reinterpret_cast<R*>(C+i0+std::size_t(j0)*ldc),2*ldc);
                    continue;
                }
            }
            for (int l0 = 0; l0 < k;) {
                const int kk = std::min(kb, k-l0);
                const R accumulate = l0 == 0 ? R(0) : R(1);
                const auto* ap = A + (ta == 'N' ? std::size_t(i0) + std::size_t(l0)*lda
                                               : std::size_t(l0) + std::size_t(i0)*lda);
                const auto* bp = B + (tb == 'N' ? std::size_t(l0) + std::size_t(j0)*ldb
                                               : std::size_t(j0) + std::size_t(l0)*ldb);
                if constexpr (CR) {
                    const R* real_a;
                    int real_lda;
                    if (direct_left) {
                        real_a = reinterpret_cast<const R*>(ap);
                        real_lda = 2*lda;
                    } else {
                        mixed_pack_left(ta, mm, kk, ap, lda, packed);
                        real_a = packed;
                        real_lda = 2*mm;
                    }
                    blas_impl::gemm_run<DdlaBackend::CPU, R>(h, 'N', tb, 2*mm, nn, kk,
                        R(1), real_a, real_lda, bp, ldb, accumulate, result, 2*mm);
                } else {
                    mixed_pack_right(tb, kk, nn, bp, ldb, packed);
                    blas_impl::gemm_run<DdlaBackend::CPU, R>(h, ta, 'N', mm, 2*nn, kk,
                        R(1), ap, lda, packed, kk, accumulate, result, mm);
                }
                l0 += kk;
            }
            mixed_combine<R, CR>(mm, nn, result, alpha, beta,
                           C + i0 + std::size_t(j0)*ldc, ldc);
        }
    }
}

} // namespace

char* mixed_gemm_cpu_cached_workspace(std::size_t bytes)
{
    // No handle or asynchronous GPU use is retained in TLS.
    struct HostScratch { std::unique_ptr<char[]> data; std::size_t capacity=0; };
    thread_local HostScratch scratch;
    if (bytes>scratch.capacity) {
        std::unique_ptr<char[]> next(new char[bytes]);
        scratch.data=std::move(next);scratch.capacity=bytes;
    }
    return bytes ? scratch.data.get() : nullptr;
}

// [ worker slots: threads x (packed operand | real result) ], one region.
template <typename R>
void mixed_gemm_cpu_workspace_size(const DdlaHandle_t& h, int m, int n, int k, bool cr, std::size_t* backend_bytes)
{
    *backend_bytes = 0;
    if (m <= 0 || n <= 0 || k <= 0) return;
    int threads, mb, nb, kb, nr, nc;
    std::size_t pack_size, result_size;
    mixed_tiles(h, m, n, k, cr, threads, mb, nb, kb, nr, nc, pack_size, result_size, false);
    *backend_bytes = padded_bytes<R>(static_cast<std::size_t>(threads) * (pack_size + result_size));
}

template <typename R>
void mixed_gemm_cpu(const DdlaHandle_t& h, char ta, char tb, int m, int n, int k,
                    std::complex<R> alpha, const R* A, int lda,
                    const std::complex<R>* B, int ldb, std::complex<R> beta,
                    std::complex<R>* C, int ldc, bool product, void* work, std::size_t bytes)
{
    mixed_gemm<R, false>(h,ta,tb,m,n,k,alpha,A,lda,B,ldb,beta,C,ldc,product,work,bytes);
}
template <typename R>
void mixed_gemm_cpu(const DdlaHandle_t& h, char ta, char tb, int m, int n, int k,
                    std::complex<R> alpha, const std::complex<R>* A, int lda,
                    const R* B, int ldb, std::complex<R> beta,
                    std::complex<R>* C, int ldc, bool product, void* work, std::size_t bytes)
{
    mixed_gemm<R, true>(h,ta,tb,m,n,k,alpha,A,lda,B,ldb,beta,C,ldc,product,work,bytes);
}
template void mixed_pack_left<float>(char,int,int,const std::complex<float>*,int,float*);
template void mixed_pack_right<float>(char,int,int,const std::complex<float>*,int,float*);
template void mixed_combine<float,true>(int,int,const float*,std::complex<float>,std::complex<float>,std::complex<float>*,int);
template void mixed_combine<float,false>(int,int,const float*,std::complex<float>,std::complex<float>,std::complex<float>*,int);
template void mixed_pack_left<double>(char,int,int,const std::complex<double>*,int,double*);
template void mixed_pack_right<double>(char,int,int,const std::complex<double>*,int,double*);
template void mixed_combine<double,true>(int,int,const double*,std::complex<double>,std::complex<double>,std::complex<double>*,int);
template void mixed_combine<double,false>(int,int,const double*,std::complex<double>,std::complex<double>,std::complex<double>*,int);
#define INSTANTIATE_MIXED_CPU(R) \
    template void mixed_gemm_cpu<R>(const DdlaHandle_t&, char,char,int,int,int, \
        std::complex<R>,const R*,int,const std::complex<R>*,int,std::complex<R>,std::complex<R>*,int,bool,void*,std::size_t); \
    template void mixed_gemm_cpu<R>(const DdlaHandle_t&, char,char,int,int,int, \
        std::complex<R>,const std::complex<R>*,int,const R*,int,std::complex<R>,std::complex<R>*,int,bool,void*,std::size_t); \
    template void mixed_gemm_cpu_workspace_size<R>(const DdlaHandle_t&,int,int,int,bool,std::size_t*)
INSTANTIATE_MIXED_CPU(float);
INSTANTIATE_MIXED_CPU(double);
#undef INSTANTIATE_MIXED_CPU
}} // namespace ddla::detail
