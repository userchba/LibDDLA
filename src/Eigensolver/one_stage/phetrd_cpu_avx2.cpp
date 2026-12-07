#include "phetrd_cpu_avx2.h"
#include "BLAS/blas_impl.h"
#include "Eigensolver/two_stage/hb2st_householder_simd.h"
#include "helpers.h"
#include <algorithm>

#if defined(_OPENMP) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#include <omp.h>
#define DDLA_CPU_TRIANGLE_AVX2 1
#endif

namespace ddla {
namespace detail {
bool upper_triangle_avx2_available() noexcept {
#if defined(DDLA_CPU_TRIANGLE_AVX2)
    return hh_avx2_supported();
#else
    return false;
#endif
}

#if defined(DDLA_CPU_TRIANGLE_AVX2)
// Each off-diagonal column contributes to A*v and A^T*v from the same load.
// Process four columns together so the row input and output stay in registers.
__attribute__((target("avx2,fma"))) static void fused_rectangle(int m, int n, const double* a, int lda,
                                                                const double* x, const double* v, double* y,
                                                                double* w) {
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        const double* c0 = a + std::size_t(j) * lda;
        const double* c1 = c0 + lda;
        const double* c2 = c1 + lda;
        const double* c3 = c2 + lda;
        const __m256d v0 = _mm256_set1_pd(v[j]), v1 = _mm256_set1_pd(v[j + 1]), v2 = _mm256_set1_pd(v[j + 2]),
                      v3 = _mm256_set1_pd(v[j + 3]);
        __m256d d0 = _mm256_setzero_pd(), d1 = d0, d2 = d0, d3 = d0;
        int i = 0;
        for (; i + 4 <= m; i += 4) {
            const auto r = _mm256_loadu_pd(x + i);
            const auto a0 = _mm256_loadu_pd(c0 + i), a1 = _mm256_loadu_pd(c1 + i),
                       a2 = _mm256_loadu_pd(c2 + i), a3 = _mm256_loadu_pd(c3 + i);
            auto t = _mm256_loadu_pd(y + i);
            t = _mm256_fmadd_pd(v0, a0, t);
            t = _mm256_fmadd_pd(v1, a1, t);
            t = _mm256_fmadd_pd(v2, a2, t);
            t = _mm256_fmadd_pd(v3, a3, t);
            _mm256_storeu_pd(y + i, t);
            d0 = _mm256_fmadd_pd(r, a0, d0);
            d1 = _mm256_fmadd_pd(r, a1, d1);
            d2 = _mm256_fmadd_pd(r, a2, d2);
            d3 = _mm256_fmadd_pd(r, a3, d3);
        }
        // Horizontal sums of four independent dot products.
        const auto x01 = _mm256_hadd_pd(d0, d1), x23 = _mm256_hadd_pd(d2, d3);
        const auto low = _mm256_permute2f128_pd(x01, x23, 0x20);
        const auto high = _mm256_permute2f128_pd(x01, x23, 0x31);
        _mm256_storeu_pd(w + j, _mm256_add_pd(_mm256_loadu_pd(w + j), _mm256_add_pd(low, high)));
        for (; i < m; ++i) {
            y[i] += c0[i] * v[j] + c1[i] * v[j + 1] + c2[i] * v[j + 2] + c3[i] * v[j + 3];
            w[j] += c0[i] * x[i];
            w[j + 1] += c1[i] * x[i];
            w[j + 2] += c2[i] * x[i];
            w[j + 3] += c3[i] * x[i];
        }
    }
    for (; j < n; ++j) {
        const double* col = a + std::size_t(j) * lda;
        double d = 0;
#pragma omp simd reduction(+ : d)
        for (int i = 0; i < m; ++i) {
            y[i] += col[i] * v[j];
            d += col[i] * x[i];
        }
        w[j] += d;
    }
}
#endif

void upper_triangle_avx2(const DdlaHandle_t& h, int n, int nb, const double* a, int ld, int pr, int pc,
                         int mr, int mc, int rows, int cols, const double* vr, const double* vc, double* yr,
                         double* yc, double* second_rows) {
#if defined(DDLA_CPU_TRIANGLE_AVX2)
    // Avoid starting a second worker for the small remaining rectangles.
    const bool parallel = static_cast<long long>(rows) * cols >= 65536;
#pragma omp parallel if (parallel) num_threads(2)
    {
        const int worker = omp_get_thread_num(), workers = omp_get_num_threads();
        double* row_output = worker ? second_rows : yr;
        if (worker)
            std::fill_n(row_output, rows, 0.);
        int panel = 0;
        for (int first = mc * nb; first < n; first += pc * nb, ++panel) {
            const int width = std::min(nb, n - first);
            const int r = num_loc(first, nb, mr, 0, pr), c = indxg2l(first, nb, pc);
            // Equal pieces in each column block balance the triangular work.
            const int half = workers == 1 ? width : std::min(width, ((width + 7) / 8) * 4);
            const int off = worker ? half : 0, count = worker ? width - half : half;
            if (r && count)
                fused_rectangle(r, count, a + std::size_t(c + off) * ld, ld, vr, vc + c + off, row_output,
                                yc + c + off);
            if (first / nb % pr == mr && panel % workers == worker)
                blas_impl::hemv_run<DdlaBackend::CPU, double>(h, 'U', width, 1., a + r + std::size_t(c) * ld,
                                                              ld, vr + r, 1, 1., row_output + r, 1);
        }
#pragma omp barrier
        if (worker)
            for (int i = 0; i < rows; ++i)
                yr[i] += second_rows[i];
    }
#endif
}
}
}
