#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include "BLAS/blas_impl.h"
#include "check_agree.h"
#include "ddla_desc.h"
#include "ddla_stream.h"
#include "instantiate.h"
#include "pgeqrf_impl.h"
#include "qr_driver_workspace.h"
#include "require_backend.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ddla {
namespace {

// The adjoint of each local block belongs to (old column, old row) on the
// transposed grid, with opposite rank ordering. Borrow the same MPI/CCL
// communicators with row/column roles swapped; no resource is created/freed.
// A handle is already exclusive to its calling application thread. QR ends
// its queued work before returning, and this guard restores topology on throw.
class TransposedGrid {
    DdlaHandle_t h_;
    void transpose() noexcept
    {
        std::swap(h_->nprows_, h_->npcols_);
        std::swap(h_->myprow_, h_->mypcol_);
        std::swap(h_->row_comm, h_->col_comm);
        std::swap(h_->nccl_row_comm, h_->nccl_col_comm);
        h_->major = h_->major == 'R' ? 'C' : 'R';
    }
public:
    explicit TransposedGrid(const DdlaHandle_t& h) noexcept : h_(h) { transpose(); }
    ~TransposedGrid() noexcept { transpose(); }
    TransposedGrid(const TransposedGrid&) = delete;
    TransposedGrid& operator=(const TransposedGrid&) = delete;
};

struct RowFactorGeometry {
    bool rq = false;
    bool inplace = false;
    int m = 0, n = 0, ml = 0, nl = 0, ld = 1;
    int dt[DDLA_DLEN_]{};
    const char* name = "pgelqf";
};

template <DdlaBackend Backend, class T>
RowFactorGeometry row_factor_check(const DdlaHandle_t& h, bool rq, int m, int n,
                                   const T* a, const int* da, const T* tau)
{
    RowFactorGeometry g;
    g.rq = rq;
    g.name = rq ? "pgerqf" : "pgelqf";
    g.m = m;
    g.n = n;
    g.inplace = detail::agree_check(h, g.name, [&](detail::Agree& agree) {
        detail::require_backend<Backend>(h, g.name);
        check_desc(da, h);
        agree.mode("LQ/RQ factorization", rq ? 1 : 0);
        if (h->communication_group_depth)
            throw std::invalid_argument(std::string(g.name) + ": active communication group");
        if (m < 0 || n < 0 || m > da[DDLA_M_] || n > da[DDLA_N_])
            throw std::invalid_argument(std::string(g.name) + ": dimensions outside descriptor");
        g.ml = num_loc(m, da[DDLA_MB_], h->myprow_, da[DDLA_RSRC_], h->nprows_);
        g.nl = num_loc(n, da[DDLA_NB_], h->mypcol_, da[DDLA_CSRC_], h->npcols_);
        if (g.ml > 0 && g.nl > 0 && !a)
            throw std::invalid_argument(std::string(g.name) + ": null local matrix");
        const int first = rq ? m - std::min(m, n) : 0;
        const int last = first + std::min(m, n);
        if (!tau && num_loc(last, da[DDLA_MB_], h->myprow_, da[DDLA_RSRC_], h->nprows_) >
                    num_loc(first, da[DDLA_MB_], h->myprow_, da[DDLA_RSRC_], h->nprows_))
            throw std::invalid_argument(std::string(g.name) + ": null local tau");
        const bool panel = std::min(m, n) > 0 && qr_impl::qr_panel_inplace_env();
        agree.mode("DDLA_QR_PANEL", panel ? 1 : 0);
        return panel;
    });
    int signature[9] = {m, n};
    detail::descriptor_signature(signature + 2, da);
    detail::agree_signature(h, g.name, signature);

    // Transpose A descriptor: A = LQ <-> A^H = Q_hat R_hat, A = RQ <-> A^H = Q_hat L_hat.
    g.ld = std::max(1, g.nl);
    std::copy(da, da + DDLA_DLEN_, g.dt);
    g.dt[DDLA_M_] = n;
    g.dt[DDLA_N_] = m;
    std::swap(g.dt[DDLA_MB_], g.dt[DDLA_NB_]);
    std::swap(g.dt[DDLA_RSRC_], g.dt[DDLA_CSRC_]);
    g.dt[DDLA_LLD_] = g.ld;
    return g;
}

template <DdlaBackend Backend, class T>
void run_single_process_row_factor(const DdlaHandle_t& h, const RowFactorGeometry& g,
                                   T* a, const int* da, T* tau)
{
    const int k = std::min(g.m, g.n), first = g.rq ? g.m - k : 0;
    vector<T> device_tau(h);
    T* factors = tau + first;
    if constexpr (Backend == DdlaBackend::GPU) {
        device_tau.resize(k);
        factors = device_tau.data();
    }
    if (g.rq) gerqf(h, g.m, g.n, a, da[DDLA_LLD_], factors);
    else gelqf(h, g.m, g.n, a, da[DDLA_LLD_], factors);
    if constexpr (Backend == DdlaBackend::GPU) {
        DDLA_CHECK(ddlaMemcpy(h, tau + first, factors, std::size_t(k) * sizeof(T)));
        DDLA_CHECK(ddlaSynchronize(h));
    }
}

// Distributed LQ/RQ via conjugate-transposed duality on the swapped processor grid:
//   1. adjoint_input:              A_adj <- A^H
//   2. factor_transposed_qr_or_ql: pgeqrf(uplo='U' for LQ, 'L' for RQ) on (A_adj, transposed grid)
//   3. adjoint_output:             A <- (A_adj)^H
template <DdlaBackend Backend, class T>
class DistributedRowFactorization {
    const DdlaHandle_t& h_;
    const RowFactorGeometry& g_;
    T* const a_;
    const int* const da_;
    T* const tau_;
    vector<T> adjoint_;

public:
    DistributedRowFactorization(const DdlaHandle_t& h, const RowFactorGeometry& g,
                                T* a, const int* da, T* tau)
        : h_(h), g_(g), a_(a), da_(da), tau_(tau), adjoint_(h)
    {}

    void adjoint_input()
    {
        detail::agree_local(h_, "LQ/RQ local adjoint storage", [&] {
            adjoint_.resize(std::size_t(g_.ld) * g_.ml);
        });
        if (g_.ml > 0 && g_.nl > 0) {
            blas_impl::geam_run<Backend, T>(h_, 'C', 'N', g_.nl, g_.ml, T(1), a_, da_[DDLA_LLD_],
                T(0), static_cast<const T*>(nullptr), g_.nl, adjoint_.data(), g_.ld, h_->stream);
        }
    }

    void factor_transposed_qr_or_ql()
    {
        TransposedGrid grid(h_);
        const auto plan = qr_impl::qr_geometry(h_, g_.dt, g_.rq ? 'L' : 'U', g_.n, g_.m, 0,
                                               /*panel_width_limit=*/64);
        qr_impl::QrDriverWorkspace ws(h_, "LQ/RQ factorization workspace",
            [&](std::size_t* backend_bytes, std::size_t* host_bytes) {
                qr_impl::qr_block_workspace_size<T>(h_, plan, false, false, g_.inplace,
                    adjoint_.data(), g_.ld, tau_, backend_bytes, host_bytes);
            });
        try {
            const T* factors = qr_impl::qr_block_run<Backend, T>(h_, adjoint_.data(), g_.dt, plan,
                false, false, g_.inplace, nullptr, 0, nullptr, 0,
                ws.backend.data(), ws.backend.size(), ws.host.data(), ws.host.size());
            // Transposed local columns are the original local rows.
            const int lo = num_loc(plan.jr_lo, plan.nb, plan.mypcol, plan.csrc, plan.npcols);
            const int hi = num_loc(plan.jr_hi, plan.nb, plan.mypcol, plan.csrc, plan.npcols);
            if (hi > lo)
                DDLA_CHECK(ddlaMemcpy(h_, tau_ + lo, factors + lo, std::size_t(hi - lo) * sizeof(T)));
            DDLA_CHECK(ddlaSynchronize(h_));
        } catch (...) {
            // Retire queued host reads before the metadata scratch is freed.
            if constexpr (Backend == DdlaBackend::GPU)
                try { (void)ddlaSynchronize(h_); } catch (...) {}
            throw;
        }
    }

    void adjoint_output()
    {
        if (g_.ml > 0 && g_.nl > 0) {
            blas_impl::geam_run<Backend, T>(h_, 'C', 'N', g_.ml, g_.nl, T(1), adjoint_.data(), g_.ld,
                T(0), static_cast<const T*>(nullptr), g_.ml, a_, da_[DDLA_LLD_], h_->stream);
        }
        DDLA_CHECK(ddlaSynchronize(h_));
    }
};

template<DdlaBackend Backend, class T>
void factorize(const DdlaHandle_t& h, bool rq, int m, int n, T* a, const int* da, T* tau, int& info)
{
    info = 0;
    const RowFactorGeometry g = row_factor_check<Backend>(h, rq, m, n, a, da, tau);
    if (m == 0 || n == 0) return;

    if (h->nprocs == 1 && !g.inplace) {
        run_single_process_row_factor<Backend>(h, g, a, da, tau);
        return;
    }

    DistributedRowFactorization<Backend, T> factor(h, g, a, da, tau);
    try {
        factor.adjoint_input();
        factor.factor_transposed_qr_or_ql();
        factor.adjoint_output();
    } catch (...) {
        if constexpr (Backend == DdlaBackend::GPU)
            try { (void)ddlaSynchronize(h); } catch (...) {}
        throw;
    }
}

} // namespace

template<DdlaBackend Backend, class T>
void pgelqf(const DdlaHandle_t& h, int m, int n, T* a, const int* da, T* tau, int& info)
{
    factorize<Backend, T>(h, false, m, n, a, da, tau, info);
}

template<DdlaBackend Backend, class T>
void pgerqf(const DdlaHandle_t& h, int m, int n, T* a, const int* da, T* tau, int& info)
{
    factorize<Backend, T>(h, true, m, n, a, da, tau, info);
}

#define INSTANTIATE_ROW_FACTORS(B, T) \
    template void pgelqf<B, T>(const DdlaHandle_t&, int, int, T*, const int*, T*, int&); \
    template void pgerqf<B, T>(const DdlaHandle_t&, int, int, T*, const int*, T*, int&)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_ROW_FACTORS)
#undef INSTANTIATE_ROW_FACTORS
} // namespace ddla
