// ---------------------------------------------------------------------------
// Panel step of pgeqrf and of the stage-1 panel (spectral_impl::phe2hb_panel_run) for QR (uplo 'U')
// AND QL (uplo 'L'): qr_panel_gathered (the default: gather, the single-process
// ddla::geqrf, T, scatter), qr_panel_distributed (the opt-in in-place variant).
// See pgeqrf_impl.h.  The file is named after LAPACK's column
// algorithm (xGEQR2); there is no public one-panel routine.  (Moved out of pgeqrf.cpp
// 2026-10-11; the QL panel step was folded in 2026-10-17; the gathered root became a
// call of the library QR / QL, geqrf.cpp, 2026-10-21; its T became a call of the library larft,
// larft.cpp, 2026-10-22.)
// ---------------------------------------------------------------------------
#include <ddla/ddla.h>

#include "ddla_connector.h"
#include "comm_traits.h"
#include "ddla_stream.h"
#include "ddla_desc.h"
#include "BLAS/blas_impl.h"
#include "lapack_impl.h"
#include "pgeqrf_kernels.h"
#include "pgeqrf_impl.h"
#include "reflector_build_T.h"
#include "matrix_transfer.h"
#include "instantiate.h"

#include <algorithm>
#include <cstddef>
#include <cassert>
#include <cmath>
#include <complex>
#include <type_traits>

namespace ddla {
namespace qr_impl {

// ---------------------------------------------------------------------------
// qr_tau_from_T: native taus out of diag(T) -- one memcpy2D with width sizeof(T), height jb and
// source pitch (jb+1) elements.  Used by every peer of the owner column (the root's taus come
// straight out of geqrf; T's diagonal is tau for the forward and the backward T alike).
// ---------------------------------------------------------------------------
namespace {
template <typename T>
void qr_tau_from_T(const DdlaHandle_t& handle, T* taup, const T* T_panel, int jb)
{
    if (jb <= 0) return;
    DDLA_CHECK(ddlaMemcpy2D(handle, taup, sizeof(T), T_panel, static_cast<std::size_t>(jb + 1) * sizeof(T),
                            sizeof(T), jb));
}

// Geometry and buffers of the gathered panel on the owning process column:
//   gather_window -> factor_window_on_root -> scatter_rows_and_broadcast_T -> build_explicit_V_and_tau.
template <typename T>
struct GatheredPanelGeometry {
    const char uplo;
    const bool ql;
    const int g0, m_w, jb, j0, lc0, lr0, lrp, ldv;
    const int mb, rsrc, lld, nprows, myprow;
    const int root_row, col_owner, root_rank;
    const bool is_root;
    T* const W;
    const int ldw;
    T* const packed;
    const std::size_t packed_bytes;

    GatheredPanelGeometry(const DdlaHandle_t& handle, T* A, const int* descA, QrWorkspace<T>& ws,
                          char uplo_in, int g0_in, int m_w_in, int jb_in, int j0_in,
                          int lc0_in, int lr0_in, int lrp_in, int ldv_in, T* V)
        : uplo(uplo_in), ql(uplo_in == 'L'),
          g0(g0_in), m_w(m_w_in), jb(jb_in), j0(j0_in),
          lc0(lc0_in), lr0(lr0_in), lrp(lrp_in), ldv(ldv_in),
          mb(descA[DDLA_MB_]), rsrc(descA[DDLA_RSRC_]), lld(descA[DDLA_LLD_]),
          nprows(handle->nprows_), myprow(handle->myprow_),
          root_row(indxg2p(ql ? g0 + m_w - 1 : g0, mb, rsrc, nprows)),
          col_owner(indxg2p(j0, descA[DDLA_NB_], descA[DDLA_CSRC_], handle->npcols_)),
          root_rank(handle->rc_to_rank(root_row, col_owner)),
          is_root(myprow == root_row),
          // Single process row factors A in place; multi-row gathers into ws.Wg.
          W(nprows == 1 ? A + static_cast<std::size_t>(lr0) + static_cast<std::size_t>(lc0) * lld : ws.Wg),
          ldw(nprows == 1 ? lld : m_w),
          // Root stages peers' blocks in S; peers pack into their V slot.
          packed(is_root ? ws.S : V),
          packed_bytes((is_root ? (nprows > 1 ? std::size_t(m_w) * jb : 0) : std::size_t(ldv) * jb) * sizeof(T))
    {
        assert(uplo == 'U' || uplo == 'L');
        assert(!ql || g0 == 0);
    }
};

template <DdlaBackend Backend, typename T>
class GatheredQrPanel {
    const DdlaHandle_t& handle_;
    T* const A_;
    const int* const descA_;
    QrWorkspace<T>& ws_;
    const GatheredPanelGeometry<T> g_;
    T* const V_;
    T* const T_panel_;
    T* const taup_;
    const bool need_T_;

public:
    GatheredQrPanel(const DdlaHandle_t& handle, T* A, const int* descA, QrWorkspace<T>& ws,
                    char uplo, int g0, int m_w, int jb, int j0, int lc0, int lr0, int lrp, int ldv,
                    T* V, T* T_panel, T* taup, bool need_T)
        : handle_(handle), A_(A), descA_(descA), ws_(ws),
          g_(handle, A, descA, ws, uplo, g0, m_w, jb, j0, lc0, lr0, lrp, ldv, V),
          V_(V), T_panel_(T_panel), taup_(taup), need_T_(need_T)
    {}

    void gather_window()
    {
        matrix_impl::gather_run<Backend, T>(handle_, g_.m_w, g_.jb, A_, g_.g0 + 1, g_.j0 + 1, descA_,
                                            g_.root_rank, g_.W, g_.ldw,
                                            g_.packed, g_.packed_bytes, ws_.blocks, ws_.blocks_bytes);
    }

    void factor_window_on_root()
    {
        if (!g_.is_root) return;
        lapack_impl::geqrf_run<Backend, T>(handle_, g_.uplo, g_.m_w, g_.jb, g_.W, g_.ldw,
                                           taup_, ws_.lib, ws_.lib_bytes);
        if (need_T_) {
            lapack_impl::larft_run<Backend, T>(handle_, g_.ql ? 'B' : 'F', g_.m_w, g_.jb, g_.W, g_.ldw,
                                               taup_, T_panel_, g_.jb, ws_.lib, ws_.lib_bytes);
        }
    }

    void scatter_rows_and_broadcast_T()
    {
        if (g_.nprows <= 1) return;
        if (g_.is_root) commGroupStart<Backend>(handle_);
        matrix_impl::scatter_run<Backend, T>(handle_, g_.m_w, g_.jb, A_, g_.g0 + 1, g_.j0 + 1, descA_,
                                             g_.root_rank, g_.W, g_.ldw, false,
                                             g_.packed, g_.packed_bytes, ws_.blocks, ws_.blocks_bytes);
        if (g_.is_root) commGroupEnd<Backend>(handle_);
        commBcast<Backend>(handle_, CommScope::Col, T_panel_, std::size_t(g_.jb) * g_.jb, g_.root_row);
        if (!g_.is_root && g_.lrp == 0)
            DDLA_CHECK(ddlaMemset(handle_, V_, 0, std::size_t(g_.jb) * sizeof(T)));
    }

    void build_explicit_V_and_tau()
    {
        const bool from_window = g_.is_root;   // nprows == 1: the only rank is the root
        detail::qr_build_v<Backend, T>(handle_, !from_window, g_.ql ? 1 : 0, V_, g_.ldv,
            from_window ? g_.W : V_, from_window ? g_.ldw : g_.ldv, g_.lrp, g_.jb, g_.g0, g_.m_w,
            g_.lr0, g_.mb, g_.myprow, g_.rsrc, g_.nprows);
        // Non-root owner-column peers read tau from diag(T); root already has tau from geqrf.
        if (!from_window) qr_tau_from_T<T>(handle_, taup_, T_panel_, g_.jb);
    }
};

} // namespace

template <DdlaBackend Backend, typename T>
void qr_panel_gathered(const DdlaHandle_t& handle, T* A, const int* descA, QrWorkspace<T>& ws, char uplo,
                       int g0, int m_w, int jb, int j0, int lc0, int lr0_, int lrp_, int ldv,
                       T* V, T* T_panel, T* taup, bool need_T)
{
    GatheredQrPanel<Backend, T> panel(handle, A, descA, ws, uplo, g0, m_w, jb, j0,
                                      lc0, lr0_, lrp_, ldv, V, T_panel, taup, need_T);
    panel.gather_window();
    panel.factor_window_on_root();
    panel.scatter_rows_and_broadcast_T();
    panel.build_explicit_V_and_tau();
}

// ---------------------------------------------------------------------------
// qr_panel_distributed: the IN-PLACE panel step, the opt-in alternative to qr_panel_gathered
// (DDLA_QR_PANEL=inplace; see pgeqrf_impl.h).  Same arguments, same outputs.
//
// The panel columns are factored IN PLACE on the distributed A, one column at a time, on the
// owner process column's Col communicator (nprows ranks; on a single-process-row grid the
// collectives are skipped, nothing else differs).  Per column (QR; QL is the mirror image, see
// below), anchor = the unit entry's row, x = the rows below it:
//
//   1. every rank: its local x^H x with the vendor dot into its own slot of the record
//      [ar, ai, slot_0 .. slot_{P-1}]; the anchor owner copies alpha into the head of the record.
//      The record is -0.0 padded, so ONE Col SUM allreduce is an exact allgather (v + (-0.0) == v
//      for every v, signed zeros included: alpha = -0.0 keeps its sign);
//   2. the record goes to the host (the one sync per column) and every rank folds it the same
//      way: ||x|| = sqrt of the sum of the slots -- or, when that sum could have under- or
//      overflowed (outside [safmin, 1/safmin], NaN), a second round with the scale-safe vendor
//      nrm2 and a lapy2 chain over its slots -- then the exact xLARFG scalar path
//      (qr_larfg_from_norms: beta = -copysign(lapy3(alpha, ||x||), Re alpha), tau, 1 / (alpha -
//      beta)); tau and beta are therefore bitwise identical on every rank.  The rescale loop of
//      xLARFG (|beta| < safmin: only for norms within 2^53 of the subnormal range) is the
//      distributed one of PxLARFG: scale x by safmin^-1 (an exact power of two), one more norm
//      round for ||safmin^-1 x||, redo the scalars;
//   3. scal: v = x * (1 / (alpha - beta)) on the local rows of x;
//   4. the other panel columns: unit entry planted at the anchor, w = A_rest^H v (gemv on the
//      local rows), ONE Col allreduce of w, A_rest -= conj(tau) v w^H (gerc on the local rows).
//      Nothing is gathered: every rank touches only the rows of A it owns;
//   5. beta replaces the anchor entry (LAPACK ?GEQRF storage: R on and above the diagonal, V
//      below with the unit entry implicit).
//
// After the columns: the explicit native V of the panel's local window rows (qr_build_v, 1 on the
// unit row, 0 beyond it), V^H V by herk on the local V and ONE Col allreduce, and T (LARFT) by the
// textbook recurrence on the host from that jb x jb matrix and the taus -- the same bits on every
// rank of the owner column; T and the taus are copied back to the device.  The Row broadcast of
// [V | T] to the other process columns and the trailing update are the driver's and the shared punmtr_run's.
//
// QL (A = Q L, ?GEQLF): the column jj of the panel has its unit entry at window row m_w - jb + jj,
// x ABOVE it, and the columns are processed from jb - 1 down to 0, each updating the panel
// columns to its LEFT; V is unit-upper-trapezoidal and T lower triangular (LARFT DIRECT = 'B').
// No reversal of the window is needed: the local row ranges are simply the mirror images.
// ---------------------------------------------------------------------------



// ---------------------------------------------------------------------------
// qr_panel_distributed: see the header comment of this file and pgeqrf_impl.h.
// ---------------------------------------------------------------------------
namespace {

template <typename T>
struct InplaceColumnGeometry {
    int jj, anchor_row;
    bool owns_anchor;
    int local_anchor;
    int s_lo, s_hi, x_lo, x_hi, ns, nx, nx_global;
    T* Acol;
    T* x;
};

// In-place Householder panel factorization on the owner process column:
//   for each column jj:
//     stage_anchor -> compute_reflector (Col norm record) -> scale_reflector_tail ->
//     update_remaining_columns (gemv + Col allreduce + gerc) -> store_diagonal_beta
//   then build_explicit_V_and_tau -> build_triangular_factor (herk V^H V + Col allreduce + T).
template <DdlaBackend Backend, typename T>
class InplaceQrPanel {
    using rt = typename real_type<T>::type;
    static constexpr bool CPLX = !std::is_same<rt, T>::value;
    static constexpr int NR = CPLX ? 2 : 1;

    const DdlaHandle_t& handle_;
    T* const A_;
    QrWorkspace<T>& ws_;
    const bool ql_;
    const char adj_;
    const int g0_, m_w_, g_end_, jb_, lc0_, lr0_, lrp_, ldv_;
    const int mb_, rsrc_, lld_, nprows_, myprow_, nrec_;
    T* const V_;
    T* const T_panel_;
    T* const taup_;
    const bool need_T_;
    const rt safmin_r_;

    int loc(int g) const { return num_loc(g, mb_, myprow_, rsrc_, nprows_); }

    void norm_round(const T* x, int nx, bool use_dot) const
    {
        const rt zero2[2] = {rt(0), rt(0)};
        rt* const slot = ws_.rec + 2 + NR * myprow_;
        if (nx > 0) {
            if (use_dot) blas_impl::dotc_run<Backend, T>(handle_, nx, x, 1, x, 1, reinterpret_cast<T*>(slot));
            else blas_impl::nrm2_run<Backend, T>(handle_, nx, x, 1, slot);
        } else {
            DDLA_CHECK(ddlaMemcpy(handle_, slot, zero2, static_cast<std::size_t>(NR) * sizeof(rt)));
        }
        const rt* red = ws_.rec;
        if (nprows_ > 1) {
            commAllReduce<Backend>(handle_, CommScope::Col, ws_.rec, ws_.recr,
                                   static_cast<std::size_t>(nrec_), cclSum);
            red = ws_.recr;
        }
        DDLA_CHECK(ddlaMemcpy(handle_, ws_.rec_h, red, static_cast<std::size_t>(nrec_) * sizeof(rt)));
        DDLA_CHECK(ddlaSynchronize(handle_));
    }

    rt column_norm(const T* x, int nx, int nx_global) const
    {
        norm_round(x, nx, true);
        rt sumsq = rt(0);
        for (int p = nprows_ - 1; p >= 0; --p) sumsq += ws_.rec_h[2 + NR * p];
        if (sumsq >= safmin_r_ && sumsq <= rt(1) / safmin_r_) return std::sqrt(sumsq);
        if (nx_global <= 0) return rt(0);
        norm_round(x, nx, false);
        rt xn = rt(0);
        for (int p = nprows_ - 1; p >= 0; --p) xn = detail::qr_lapy2<rt>(xn, ws_.rec_h[2 + NR * p]);
        return xn;
    }

public:
    InplaceQrPanel(const DdlaHandle_t& handle, T* A, const int* descA, QrWorkspace<T>& ws,
                   char uplo, int g0, int m_w, int jb, int lc0, int lr0, int lrp, int ldv,
                   T* V, T* T_panel, T* taup, bool need_T)
        : handle_(handle), A_(A), ws_(ws), ql_(uplo == 'L'),
          adj_(CPLX ? 'C' : 'T'),
          g0_(g0), m_w_(m_w), g_end_(g0 + m_w), jb_(jb), lc0_(lc0), lr0_(lr0), lrp_(lrp), ldv_(ldv),
          mb_(descA[DDLA_MB_]), rsrc_(descA[DDLA_RSRC_]), lld_(descA[DDLA_LLD_]),
          nprows_(handle->nprows_), myprow_(handle->myprow_), nrec_(2 + nprows_ * NR),
          V_(V), T_panel_(T_panel), taup_(taup), need_T_(need_T),
          safmin_r_(detail::qr_safmin<rt>())
    {
        assert(uplo == 'U' || uplo == 'L');
        assert(!ql_ || g0_ == 0);
        std::fill(ws_.tau_h, ws_.tau_h + jb_, T(0));
        // Pad every record slot with -0.0 (exact additive identity under IEEE SUM allreduce).
        std::fill(ws_.rec_h, ws_.rec_h + nrec_, -rt(0));
        DDLA_CHECK(ddlaMemcpy(handle_, ws_.rec, ws_.rec_h, static_cast<std::size_t>(nrec_) * sizeof(rt)));
    }

    InplaceColumnGeometry<T> column_at(int step) const
    {
        const int jj = ql_ ? jb_ - 1 - step : step;
        const int ga = ql_ ? g_end_ - jb_ + jj : g0_ + jj;
        const bool mine = (indxg2p(ga, mb_, rsrc_, nprows_) == myprow_);
        const int la = indxg2l(ga, mb_, nprows_);
        const int s_lo = ql_ ? loc(g0_) : loc(ga);
        const int s_hi = ql_ ? loc(ga + 1) : loc(g_end_);
        const int x_lo = ql_ ? loc(g0_) : loc(ga + 1);
        const int x_hi = ql_ ? loc(ga) : loc(g_end_);
        T* const Acol = A_ + static_cast<std::size_t>(lc0_ + jj) * lld_;
        return {jj, ga, mine, la, s_lo, s_hi, x_lo, x_hi,
                s_hi - s_lo, x_hi - x_lo,
                ql_ ? ga - g0_ : std::max(0, g_end_ - (ga + 1)),
                Acol, Acol + x_lo};
    }

    void stage_anchor(const InplaceColumnGeometry<T>& c) const
    {
        const rt negz[2] = {-rt(0), -rt(0)};
        if (c.owns_anchor) DDLA_CHECK(ddlaMemcpy(handle_, ws_.rec, c.Acol + c.local_anchor, sizeof(T)));
        else DDLA_CHECK(ddlaMemcpy(handle_, ws_.rec, negz, static_cast<std::size_t>(NR) * sizeof(rt)));
    }

    detail::QrLarfg<rt, CPLX> compute_reflector(const InplaceColumnGeometry<T>& c, T& tau_v) const
    {
        rt xn = column_norm(c.x, c.nx, c.nx_global);
        const rt ar = ws_.rec_h[0];
        const rt ai = CPLX ? ws_.rec_h[1] : rt(0);
        detail::QrLarfg<rt, CPLX> s;
        detail::qr_larfg_from_norms<rt, CPLX>(ar, ai, xn, xn, s);
        // Subnormal guard: rescale tiny x by power-of-two rsafmn so vendor norms do not flush to 0.
        if ((!s.trivial && s.knt > 0)
            || (s.trivial && std::max(std::fabs(ar), std::fabs(ai)) < s.safmin)) {
            if (c.nx > 0) blas_impl::scal_run<Backend, T>(handle_, c.nx, T(s.rsafmn), c.x, 1);
            const rt xns = column_norm(c.x, c.nx, c.nx_global);
            xn = xns * s.safmin;
            detail::qr_larfg_from_norms<rt, CPLX>(ar, ai, xn, xns, s);
            if (!s.trivial && s.knt == 0 && c.nx > 0)
                blas_impl::scal_run<Backend, T>(handle_, c.nx, T(s.safmin), c.x, 1);
            assert(s.knt <= 1);
        }
        if constexpr (CPLX) tau_v = T(s.tau_r, s.tau_i);
        else tau_v = T(s.tau_r);
        ws_.tau_h[c.jj] = tau_v;
        return s;
    }

    void scale_reflector_tail(const InplaceColumnGeometry<T>& c, const detail::QrLarfg<rt, CPLX>& s) const
    {
        if (c.nx <= 0) return;
        T vfac;
        if constexpr (CPLX) vfac = T(s.vfac_r, s.vfac_i);
        else vfac = T(s.vfac_r);
        blas_impl::scal_run<Backend, T>(handle_, c.nx, vfac, c.x, 1);
    }

    void update_remaining_columns(const InplaceColumnGeometry<T>& c, T tau_v) const
    {
        const int ncr = ql_ ? c.jj : jb_ - c.jj - 1;
        if (ncr <= 0) return;
        const T one = T(1);
        T* const A_rest = A_ + static_cast<std::size_t>(c.s_lo)
                        + static_cast<std::size_t>(ql_ ? lc0_ : lc0_ + c.jj + 1) * lld_;
        if (c.owns_anchor) DDLA_CHECK(ddlaMemcpy(handle_, c.Acol + c.local_anchor, &one, sizeof(T)));
        if (c.ns > 0) {
            blas_impl::gemv_run<Backend, T>(handle_, adj_, c.ns, ncr, T(1), A_rest, lld_,
                                            c.Acol + c.s_lo, 1, T(0), ws_.w, 1);
        } else {
            DDLA_CHECK(ddlaMemset(handle_, ws_.w, 0, static_cast<std::size_t>(ncr) * sizeof(T)));
        }
        const T* w = ws_.w;
        if (nprows_ > 1) {
            commAllReduce<Backend>(handle_, CommScope::Col, ws_.w, ws_.wr,
                                   static_cast<std::size_t>(ncr), cclSum);
            w = ws_.wr;
        }
        if (c.ns > 0) {
            blas_impl::gerc_run<Backend, T>(handle_, c.ns, ncr, T(-1) * detail::host_conj(tau_v),
                                            c.Acol + c.s_lo, 1, w, 1, A_rest, lld_);
        }
    }

    void store_diagonal_beta(const InplaceColumnGeometry<T>& c, const detail::QrLarfg<rt, CPLX>& s) const
    {
        if (!c.owns_anchor) return;
        const T beta_t = T(s.beta);
        DDLA_CHECK(ddlaMemcpy(handle_, c.Acol + c.local_anchor, &beta_t, sizeof(T)));
    }

    void build_explicit_V_and_tau() const
    {
        // Ranks without window rows keep a zeroed 1 x jb V slot for Row broadcasts.
        T* const Apan = A_ + static_cast<std::size_t>(lr0_) + static_cast<std::size_t>(lc0_) * lld_;
        if (lrp_ > 0) {
            detail::qr_build_v<Backend, T>(handle_, true, ql_ ? 1 : 0, V_, ldv_, Apan, lld_,
                                           lrp_, jb_, g0_, m_w_, lr0_, mb_, myprow_, rsrc_, nprows_);
        } else {
            DDLA_CHECK(ddlaMemset(handle_, V_, 0, static_cast<std::size_t>(ldv_) * jb_ * sizeof(T)));
        }
        DDLA_CHECK(ddlaMemcpy(handle_, taup_, ws_.tau_h, static_cast<std::size_t>(jb_) * sizeof(T)));
    }

    void build_triangular_factor() const
    {
        if (!need_T_) return;
        // VV = V^H V over the window; zero fill keeps the unused lower triangle defined.
        DDLA_CHECK(ddlaMemset(handle_, ws_.VV, 0, static_cast<std::size_t>(jb_) * jb_ * sizeof(T)));
        if (lrp_ > 0)
            blas_impl::herk_run<Backend, T>(handle_, 'U', 'C', jb_, lrp_, rt(1), V_, ldv_, rt(0), ws_.VV, jb_);
        const T* vv = ws_.VV;
        if (nprows_ > 1) {
            commAllReduce<Backend>(handle_, CommScope::Col, ws_.VV, ws_.VVr,
                                   static_cast<std::size_t>(jb_) * jb_, cclSum);
            vv = ws_.VVr;
        }
        DDLA_CHECK(ddlaMemcpy(handle_, ws_.vv_h, vv, static_cast<std::size_t>(jb_) * jb_ * sizeof(T)));
        DDLA_CHECK(ddlaSynchronize(handle_));
        detail::reflector_build_T<DdlaBackend::CPU, T>(handle_, jb_, ws_.vv_h, ws_.tau_h, ws_.t_h, jb_, ql_);
        DDLA_CHECK(ddlaMemcpy(handle_, T_panel_, ws_.t_h, static_cast<std::size_t>(jb_) * jb_ * sizeof(T)));
    }
};

} // namespace

template <DdlaBackend Backend, typename T>
void qr_panel_distributed(const DdlaHandle_t& handle, T* A, const int* descA, QrWorkspace<T>& ws, char uplo,
                          int g0, int m_w, int jb, int lc0, int lr0, int lrp, int ldv,
                          T* V, T* T_panel, T* taup, bool need_T)
{
    InplaceQrPanel<Backend, T> panel(handle, A, descA, ws, uplo, g0, m_w, jb,
                                     lc0, lr0, lrp, ldv, V, T_panel, taup, need_T);
    for (int step = 0; step < jb; ++step) {
        const auto col = panel.column_at(step);
        panel.stage_anchor(col);
        T tau_v{};
        const auto s = panel.compute_reflector(col, tau_v);
        if (s.trivial) continue;
        panel.scale_reflector_tail(col, s);
        panel.update_remaining_columns(col, tau_v);
        panel.store_diagonal_beta(col, s);
    }
    panel.build_explicit_V_and_tau();
    panel.build_triangular_factor();
}

#define INSTANTIATE_QR_PANEL_DIST(BACKEND, TYPE)                                    \
    template void qr_panel_distributed<BACKEND, TYPE>(                              \
        const DdlaHandle_t&, TYPE*, const int*, QrWorkspace<TYPE>&, char, int, int, int, int, int, int, \
        int, TYPE*, TYPE*, TYPE*, bool)

#define INSTANTIATE_QR_PANEL(BACKEND, TYPE)                                         \
    template void qr_panel_gathered<BACKEND, TYPE>(                                 \
        const DdlaHandle_t&, TYPE*, const int*, QrWorkspace<TYPE>&, char, int, int, int, int, int, int, int, \
        int, TYPE*, TYPE*, TYPE*, bool)

DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_QR_PANEL_DIST)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_QR_PANEL)

#undef INSTANTIATE_QR_PANEL
#undef INSTANTIATE_QR_PANEL_DIST

} // namespace qr_impl
} // namespace ddla
