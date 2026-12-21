#ifndef DDLA_KRYLOV_OPERATOR_H
#define DDLA_KRYLOV_OPERATOR_H

#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include "BLAS/blas_impl.h"
#include "LU/pgetrs_impl.h"
#include "check_agree.h"
#include "ddla_desc.h"
#include "ddla_stream.h"
#include "mpi_datatype.h"
#include "row_share.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <vector>

namespace ddla::spectral_impl::krylov {

using Desc = std::array<int, DDLA_DLEN_>;
enum class Which { LA, SA, LM, TM };

struct Plan {
    Which which{};
    char uplo = 'L';
    // n is the matrix order, k the requested count, q the subspace size.
    static constexpr int max_block = 8;
    int n = 0, k = 0, q = 0, block = 0, limit = 0;
    int rows = 0, cols = 0, first = 0, local = 0, ld = 1;
    double tolerance = 0, target = 0;
    Desc a{}, z{};
};

template<class T> void sum(const DdlaHandle_t& h, T* x, int n) {
    MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, x, n, detail::mpi_datatype<T>(), MPI_SUM, h->comm));
}

// The basis is distributed by contiguous row shares. Only a bounded panel
// travels through host MPI. The large matrix stays in its original 2D layout.
// A local GEMM uses every process column even for a one-vector expansion.
template<DdlaBackend B, class T>
class Operator {
    const DdlaHandle_t h;
    const Plan& p;
    T* a;
    std::vector<int> counts, offsets, row, col;
    std::vector<T> panel, packed, x, y;
    ddla::vector<T> dx, dy, lu;
    ddla::vector<int> piv;
    Desc factors{}, rhs{};
    ddla::vector<char> work;
    std::vector<char> host;

    void gather(const T* v, int width) {
        const detail::RowShare share(p.n, h->nprocs);
        for (int r = 0; r < h->nprocs; ++r) {
            counts[r] = share.count(r)*width;
            offsets[r] = share.lo(r)*width;
        }
        for (int j = 0; j < width; ++j)
            for (int i = 0; i < p.local; ++i)
                packed[i*width+j] = v[i+std::size_t(j)*p.ld];
        MPI_CHECK(MPI_Allgatherv(packed.data(), p.local*width, detail::mpi_datatype<T>(),
            panel.data(), counts.data(), offsets.data(), detail::mpi_datatype<T>(), h->comm));
    }

    void multiply(int width) {
        for (int j = 0; j < width; ++j)
            for (int i = 0; i < p.cols; ++i)
                x[i+std::size_t(j)*p.cols] = panel[col[i]*width+j];
        std::fill_n(panel.data(), p.n*width, T(0));
        if (!p.rows || !p.cols) return;
        T* in = x.data();
        T* out = y.data();
        if constexpr (B == DdlaBackend::GPU) {
            in = dx.data();
            out = dy.data();
            DDLA_CHECK(ddlaMemcpy(h, in, x.data(), sizeof(T)*p.cols*width));
        }
        blas_impl::gemm_run<B,T>(h, 'N', 'N', p.rows, width, p.cols, T(1), a,
            p.a[DDLA_LLD_], in, p.cols, T(0), out, p.rows);
        if constexpr (B == DdlaBackend::GPU) {
            DDLA_CHECK(ddlaMemcpy(h, y.data(), out, sizeof(T)*p.rows*width));
            DDLA_CHECK(ddlaSynchronize(h));
        }
        for (int j = 0; j < width; ++j)
            for (int i = 0; i < p.rows; ++i)
                panel[row[i]*width+j] = y[i+std::size_t(j)*p.rows];
    }

    void solve(int width) {
        const int pc = h->npcols_, c = h->mypcol_;
        const int nc = num_loc(width, 1, c, 0, pc);
        detail::agree_local(h, "krylov RHS upload", [&] {
            for (int j = 0; j < nc; ++j)
                for (int i = 0; i < p.rows; ++i)
                    y[i+std::size_t(j)*p.rows] = panel[row[i]*width+c+j*pc];
            if (p.rows && nc)
                DDLA_CHECK(ddlaMemcpy(h, dy.data(), y.data(), sizeof(T)*p.rows*nc));
        });
        lu_impl::pgetrs_run<B,T>(h, 'L', 'N', p.n, width, lu.data(), factors.data(),
            piv.data(), dy.data(), rhs.data(), work.data(), work.size(), host.data(), host.size());
        detail::agree_local(h, "krylov RHS download", [&] {
            if (p.rows && nc)
                DDLA_CHECK(ddlaMemcpy(h, y.data(), dy.data(), sizeof(T)*p.rows*nc));
            DDLA_CHECK(ddlaSynchronize(h));
        });
        std::fill_n(panel.data(), p.n*width, T(0));
        for (int j = 0; j < nc; ++j)
            for (int i = 0; i < p.rows; ++i)
                panel[row[i]*width+c+j*pc] = y[i+std::size_t(j)*p.rows];
    }

public:
    Operator(const DdlaHandle_t& handle, const Plan& plan, T* matrix)
        : h(handle), p(plan), a(matrix), counts(h->nprocs), offsets(h->nprocs),
          row(p.rows), col(p.cols), panel(std::size_t(p.n)*p.block),
          packed(std::size_t(p.ld)*p.block), x(std::size_t(std::max(p.cols,1))*p.block),
          y(std::size_t(std::max(p.rows,1))*p.block), dx(h), dy(h), lu(h), piv(h), work(h) {
        const int nb = p.a[DDLA_MB_];
        for (int i = 0; i < p.rows; ++i) row[i] = indxl2g(i, nb, h->myprow_, 0, h->nprows_);
        for (int i = 0; i < p.cols; ++i) col[i] = indxl2g(i, nb, h->mypcol_, 0, h->npcols_);
        if constexpr (B == DdlaBackend::GPU) dx.resize(x.size());
        if (B == DdlaBackend::GPU || p.which == Which::TM) dy.resize(y.size());
        if (p.which == Which::TM) {
            DDLA_CHECK(ddlaDescInit(factors.data(), h, p.n, p.n, nb, nb, 0, 0));
            DDLA_CHECK(ddlaDescInit(rhs.data(), h, p.n, p.block, nb, 1, 0, 0));
            lu.resize(std::size_t(factors[DDLA_LLD_])*std::max(1,p.cols));
            piv.resize(std::max(1,p.rows));
        }
    }

    int factor(int exponent) {
        if (p.which != Which::TM) return 0;
        using R = typename real_type<T>::type;
        const R sigma = std::scalbn(R(p.target), -exponent);
        if (!std::isfinite(sigma) || std::scalbn(sigma, exponent) != p.target) return 6;
        const int nb = p.a[DDLA_MB_], ld = factors[DDLA_LLD_];
        const bool gather_lu = lu_impl::pgetrf_check<B>(h, p.n, p.n, lu.data(), 1, 1,
                                                        factors.data(), piv.data());
        lu_impl::pgetrs_check<B>(h, 'L', 'N', p.n, p.block, factors.data(), rhs.data());
        detail::agree_local(h, "krylov shifted factor setup", [&] {
            std::size_t bb = 0, hb = 0;
            lu_impl::pgetrf_workspace_size<T>(h, gather_lu, p.n, p.n, lu.data(), 1, 1,
                                               factors.data(), &bb, &hb);
            for (int width = 1; width <= p.block; ++width) {
                std::size_t b = 0, s = 0;
                lu_impl::pgetrs_workspace_size<T>(h, 'L', 'N', p.n, width, factors.data(),
                                                  rhs.data(), &b, &s);
                bb = std::max(bb,b);
                hb = std::max(hb,s);
            }
            work.resize(bb);
            host.resize(hb);
            if (p.rows && p.cols)
                DDLA_CHECK(ddlaMemcpy2D(h, lu.data(), sizeof(T)*ld, a, sizeof(T)*p.a[DDLA_LLD_],
                                        sizeof(T)*p.rows, p.cols));
            // Shift only owned diagonal blocks. Reuse the RHS as a ones vector.
            std::fill(y.begin(), y.end(), T(1));
            DDLA_CHECK(ddlaMemcpy(h, dy.data(), y.data(), sizeof(T)*y.size()));
            for (int start = 0; start < p.n; start += std::min(nb,p.n-start)) {
                if ((start/nb)%h->nprows_ != h->myprow_ || (start/nb)%h->npcols_ != h->mypcol_)
                    continue;
                const auto i = num_loc(start,nb,h->myprow_,0,h->nprows_);
                const auto j = num_loc(start,nb,h->mypcol_,0,h->npcols_);
                blas_impl::axpy_run<B,T>(h, std::min(nb,p.n-start), T(-sigma), dy.data(), 1,
                                         lu.data()+i+std::size_t(j)*ld, ld+1);
            }
            DDLA_CHECK(ddlaSynchronize(h));
        });
        int info = 0;
        lu_impl::pgetrf_run<B,T>(h, gather_lu, p.n, p.n, lu.data(), 1, 1, factors.data(),
            piv.data(), info, work.data(), work.size(), host.data(), host.size());
        MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE, &info, 1, MPI_INT, MPI_MAX, h->comm));
        return info ? 4 : 0;
    }

    void apply(const T* v, T* result, int width, bool original = false) {
        assert(width > 0 && width <= p.block);
        gather(v, width);
        if (!original && p.which == Which::TM) solve(width);
        else detail::agree_local(h, "krylov local product", [&] { multiply(width); });
        MPI_CHECK(MPI_Reduce_scatter(panel.data(), packed.data(), counts.data(),
            detail::mpi_datatype<T>(), MPI_SUM, h->comm));
        for (int j = 0; j < width; ++j)
            for (int i = 0; i < p.local; ++i)
                result[i+std::size_t(j)*p.ld] = packed[i*width+j];
    }

    void publish(const T* v, T* z, const int* indices) {
        const int* dz = p.z.data();
        const int nr = num_loc(p.n,dz[DDLA_MB_],h->myprow_,dz[DDLA_RSRC_],h->nprows_);
        for (int j = 0; j < p.k; ++j) {
            gather(v+std::size_t(indices[j])*p.ld,1);
            detail::agree_local(h, "krylov output column", [&] {
                const int jc = indx_g2l_c(dz,h,j);
                if (!nr || jc < 0) return;
                // Local row i comes from global row >= i, so the gathered
                // column can be compacted in place before the next gather.
                for (int i = 0; i < nr; ++i)
                    panel[i] = panel[indx_l2g_r(dz,h,i)];
                DDLA_CHECK(ddlaMemcpy(h, z+std::size_t(jc)*dz[DDLA_LLD_], panel.data(), sizeof(T)*nr));
                if constexpr (B == DdlaBackend::GPU) DDLA_CHECK(ddlaSynchronize(h));
            });
        }
    }
};
}
#endif
