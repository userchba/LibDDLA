#ifndef DDLA_STORED_TRIANGLE_H
#define DDLA_STORED_TRIANGLE_H

#include "BLAS/blas_impl.h"
#include "ddla_desc.h"
#include "ddla_stream.h"
#include "LDLT/hetrf_native.h"

namespace ddla::detail
{
// Copy or subtract locally owned entries of a distributed triangle.
// Hermitian updates ignore the imaginary part of the input diagonal.
template <DdlaBackend B, bool H, class T>
void update_stored_triangle(const DdlaHandle_t& h, char u, int n, const int* d, const T* src, int lds,
                   T* dst, int ldd, int row0 = 0, int col0 = 0, int rows = -1, int cols = -1,
                   bool subtract = false)
{
    if constexpr (B == DdlaBackend::CPU)
    {
        if (rows < 0)
            rows = num_loc(n, d[DDLA_MB_], h->myprow_, d[DDLA_RSRC_], h->nprows_);
        if (cols < 0)
            cols = num_loc(n, d[DDLA_NB_], h->mypcol_, d[DDLA_CSRC_], h->npcols_);
        for (int j = 0; j < cols; ++j)
        {
            const int gj = indx_l2g_c(d, h, col0 + j);
            if (gj >= n)
                continue;
            const int begin = u == 'L' ? std::max(row0, num_loc(gj, d[DDLA_MB_], h->myprow_,
                                                                d[DDLA_RSRC_], h->nprows_))
                                       : row0;
            const int end = u == 'U'
                                ? std::min(row0 + rows, num_loc(gj + 1, d[DDLA_MB_], h->myprow_,
                                                                d[DDLA_RSRC_], h->nprows_))
                                : row0 + rows;
            if (end <= begin)
                continue;
            const T* source = src + begin - row0 + std::size_t(j) * lds;
            T* target = dst + begin + std::size_t(col0 + j) * ldd;
            if (subtract)
                blas_impl::axpy_run<B, T>(h, end - begin, T(-1), source, 1, target, 1);
            else
                DDLA_CHECK(ddlaMemcpy(h, target, source, std::size_t(end - begin) * sizeof(T)));
            const int diagonal = indx_g2l_r(d, h, gj);
            if (H && diagonal >= begin && diagonal < end)
                dst[diagonal + std::size_t(col0 + j) * ldd] =
                    T(std::real(dst[diagonal + std::size_t(col0 + j) * ldd]));
        }
    }
    else
        ldlt_impl::copy_stored(h, u, n, d, src, lds, dst, ldd, row0, col0, rows, cols, subtract, H);
}
} // namespace ddla::detail
#endif
