// ---------------------------------------------------------------------------
// Distributed Householder QR (pgeqrf, ScaLAPACK PxGEQRF) and QL
// (pgeqlf, PxGEQLF) factorization -- ONE implementation, see the end of this
// header for the source layout.  The description below is written for QR; QL is
// the same machinery run right to left.  Classic right-looking structure, the same
// loop on every grid (a 1x1 grid included):
//
//     for each logical panel at j0 within its physical block column:
//         gathered panel -- the owner process column sends its window rows
//                           to ONE rank (the process row owning global row
//                           j0), the root factors the whole window there with
//                           the single-process ddla::geqrf(uplo) (no communication),
//                           builds T, and sends the rows and T back; tau
//                           travels in T's diagonal
//         Row bcast      -- V and T shared with every process column
//         larfb          -- C := Q_panel^H C on the trailing columns
//
// Output convention (LAPACK ?GEQRF): R occupies the upper triangle of the
// leading block; below the diagonal sits V with an implicit unit diagonal,
// so Q = H(1)...H(k), k = min(m,n), with H = I - tau v v^H.  Complex R has a
// real diagonal, and tau entries for global columns >= k are left untouched.
//
// Two panel variants, chosen per call by DDLA_QR_PANEL (every rank must agree; checked here):
//   'gather' (the default)  the panel is gathered on one rank and factored there, described below;
//   'inplace'               the panel is factored column by column IN PLACE on the distributed A
//                           (qr_panel_distributed, pgeqr2_panel.cpp): per column a local dot (nrm2
//                           when the sum of squares could under- or overflow) + ONE Col allreduce
//                           for the norm, the same exact xLARFG scalars on every rank, vendor scal,
//                           and gemv + ONE Col allreduce + gerc for the in-panel update; V^H V by
//                           herk + one allreduce and T by the host LARFT recurrence.  Nothing is
//                           gathered, but every column costs a host round trip: on the V100 it is
//                           1.3-4.6x slower than the gathered panel (2026-10-20 section of
//                           pgeqrf-development.md), so it is the opt-in.
// Everything else (the Row bcast of [V|T], the blocked update) is shared.
//
// Per panel the owner column costs exactly two point-to-point rounds (gather,
// scatter) with the root plus the one Col-scope allreduce of larfb; the jb
// panel columns themselves run without any collective.  On a single-process-row
// grid (or a 1x1 handle) the root factors A in place, QR and QL alike.
//
// Root panel factorization: the window (m_w x jb, natural order, on Wg or in A
// itself) is factored by ddla::geqrf(uplo, ...) (src/geqrf.cpp): LAPACK ?geqrf /
// ?geqlf on the CPU, the vendor geqrf on the GPU (cuSOLVER / hipSOLVER have no
// ?geqlf, so uplo = 'L' runs the QR of the J-reversed copy there).  It leaves R / L
// and V in LAPACK storage and the jb taus, so the window needs no post-processing
// before the scatter.  T (the LARFT part): ddla::larft(direct, ...) on the window ('F' for
// QR, 'B' for QL; src/larft.cpp: LAPACK ?larft on the CPU, V^H V by herk + the reflector_build_T
// kernel on the GPU).  T is skipped where nothing consumes it (see qr_panel_geo);
// peers take tau from T's diagonal.
//
// The block-reflector apply is a private helper (no public punmqr/pungqr);
// it follows ZLARFB with TRANS='C'/'T' (zlarfb.f): W = V^H C (Col allreduce),
// W = T^H W (out-of-place TRMM), C -= V W.  V is replicated across the owner
// column by construction (every rank builds its own copy from identical
// gathered data) and broadcast along the process row together with T.
//
// At the end of the call one D2H copies the local tau prefix back (the only
// blocking host wait of the whole factorization on the GPU path).
//
// Source layout: this file holds the shared block driver qr_impl::qr_block_run
// (panel -> Row broadcast -> update) and its scratch size, plan / panel list, and
// the public pgeqrf / pgeqlf entries (checks, scratch, driver, tau copy-out).
// A logical panel stays within one descriptor block column, so its gather
// and scatter stay on that owner column's communicator. The public blocked
// path caps the logical width independently of the descriptor block size.
// The panel implementations live in pgeqr2_panel.cpp and the BLAS-3 trailing
// shared update in punmtr.cpp; both use matrix arguments and QrWorkspace from pgeqrf_impl.h.
//
// QL: A(0:m, ja:ja+n) = Q L, LAPACK ?GEQLF storage: the reflector of block column jj
// has its unit entry at row m - n + jj, V above it, L lower triangular in the bottom
// n x n block (for m < n only the last min(m, n) columns carry reflectors).  The
// panels run RIGHT to LEFT; panel columns [j_lo, j_hi) factor the window rows
// [0, m - n + j_hi - ja) with geqrf('L') (T_L lower triangular, tau_L(c) = diag(T_L)(c)),
// and the block columns LEFT of the panel are updated by Q_panel^H from the left with
// the lower-triangular T_L.  The stage-1 panel of the Hermitian
// eigensolver (phe2hb) runs qr_block_run with uplo 'L',
// bcast_all and a V copy-out (one panel per call: nbw divides the block size).
// ---------------------------------------------------------------------------

#include <ddla/ddla.h>

#include "ddla_connector.h"
#include "comm_traits.h"
#include "PBLAS/pblas_workspace.h"
#include "ddla_desc.h"
#include "pgeqrf_impl.h"
#include "punmtr_impl.h"
#if DDLA_HAS_GPU
#include "pgeqrf_kernels.h"
#endif
#include "check_agree.h"
#include "lapack_impl.h"
#include "matrix_transfer.h"
#include "plan_util.h"
#include "qr_driver_workspace.h"
#include "require_backend.h"
#include "instantiate.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <complex>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace ddla {

namespace qr_impl {

// DDLA_QR_PANEL: see pgeqrf_impl.h.
bool qr_panel_inplace_env()
{
    const char* v = std::getenv("DDLA_QR_PANEL");
    if (v == nullptr || *v == '\0' || std::strcmp(v, "gather") == 0) return false;
    if (std::strcmp(v, "inplace") == 0) return true;
    std::fprintf(stderr, "pgeqrf: ignoring DDLA_QR_PANEL=%s (need 'gather' or 'inplace')\n", v);
    return false;
}

// ---- plan ---------------------------------------------------------------------

constexpr int kQrPanelWidth = 128;

void qr_check_args(const DdlaHandle_t& handle, const int* descA,
                   int m, int n, int ja, const char* who)
{
    if (handle == nullptr)
        throw std::runtime_error(std::string(who) + ": null handle");
    check_desc(descA, handle);
    if (m < 0 || n < 0 || ja < 0 || m > descA[DDLA_M_] || static_cast<long long>(ja) + n > descA[DDLA_N_])
        throw std::runtime_error(std::string(who)
                                 + ": m/n/ja outside the descriptor dimensions");
}

QrPlan qr_make_plan(const DdlaHandle_t& handle, const int* descA, char uplo,
                    int m, int n, int ja, const char* who)
{
    qr_check_args(handle, descA, m, n, ja, who);
    return qr_geometry(handle, descA, uplo, m, n, ja);
}

QrPlan qr_geometry(const DdlaHandle_t& handle, const int* descA, char uplo,
                   int m, int n, int ja, int panel_width_limit)
{
    QrPlan p;
    p.uplo = uplo;
    p.m = m; p.n = n; p.ja = ja;
    p.mb = descA[DDLA_MB_]; p.nb = descA[DDLA_NB_];
    p.rsrc = descA[DDLA_RSRC_]; p.csrc = descA[DDLA_CSRC_];
    ddlaGetGridDims(handle, p.nprows, p.npcols);
    ddlaGetGridCoords(handle, p.myprow, p.mypcol);
    const int k = std::min(m, n);
    p.jr_lo = uplo == 'L' ? ja + n - k : ja;
    p.jr_hi = uplo == 'L' ? ja + n : ja + k;
    p.nbws = p.nb;
    if (panel_width_limit > 0) {
        // Bound the logical width by a rounded-up rank share of the reflector
        // columns. A wide physical block still belongs to the same process column.
        const int ranks = handle->nprocs;
        const int share = k / ranks + (k % ranks != 0);
        p.nbws = std::min({p.nb, panel_width_limit, std::max(1, share)});
    }
    if (uplo == 'L') {
        int widest = 1;
        qr_for_each_panel(p, [&](const QrPanel& q) { widest = std::max(widest, q.j_hi - q.j_lo); });
        p.nbws = widest;
    }
    return p;
}

std::vector<QrPanel> qr_panels(const QrPlan& p)
{
    std::vector<QrPanel> v;
    qr_for_each_panel(p, [&](const QrPanel& q) { v.push_back(q); });
    return v;
}

// ---- workspace ----------------------------------------------------------------

namespace {

// Elements of the [V|T] slot: V (ldv_max x nbws) followed by T (nbws x nbws).
inline std::size_t qr_slot_elems(const QrPlan& p)
{
    const std::size_t ldv_max = static_cast<std::size_t>(
        std::max(1, num_loc(p.m, p.mb, p.myprow, p.rsrc, p.nprows)));
    const std::size_t jb = static_cast<std::size_t>(p.nbws);
    return ldv_max * jb + jb * jb;
}

// Elements of the gathered window Wg and of the root's block staging S, each: the m x nbws
// window when the gathered panel runs on more than one process row.  A single process row
// factors A in place (QR and QL alike, no gathered window); the in-place panel gathers
// nothing.
inline std::size_t qr_window_elems(const QrPlan& p, bool inplace)
{
    return !inplace && p.nprows > 1
        ? static_cast<std::size_t>(std::max(p.m, 1)) * static_cast<std::size_t>(p.nbws) : 0;
}

// Elements of tau: the block's taus indexed j - ja (tau_by_block), else this rank's local
// columns up to the last reflector column.
inline std::size_t qr_tau_elems(const QrPlan& p, bool tau_by_block)
{
    return tau_by_block
        ? static_cast<std::size_t>(std::max(1, p.n))
        : static_cast<std::size_t>(std::max(1, num_loc(p.jr_hi, p.nb, p.mypcol, p.csrc, p.npcols)));
}

// Entries (rt) of the in-place panel's norm record: [ar, ai, one T-wide slot per process row].
template <typename T>
inline std::size_t qr_record_elems(const QrPlan& p)
{
    using rt = typename real_type<T>::type;
    return 2 + static_cast<std::size_t>(p.nprows) * (sizeof(T) / sizeof(rt));
}

// Elements of the update's W and of its reduced copy Wp, each: nbws x the block's local
// columns, when any panel has columns to update.
inline std::size_t qr_update_elems(const QrPlan& p)
{
    bool upd = false;
    qr_for_each_panel(p, [&](const QrPanel& q) { upd = upd || qr_has_trailing(p, q); });
    if (!upd) return 0;
    const int nloc = num_loc(p.ja + p.n, p.nb, p.mypcol, p.csrc, p.npcols)
                   - num_loc(p.ja, p.nb, p.mypcol, p.csrc, p.npcols);
    return static_cast<std::size_t>(p.nbws) * static_cast<std::size_t>(std::max(1, nloc));
}

} // namespace

// Backend, in carving order: Wg and S (the gathered panel on more than one process row), the
// [V|T] slot, tau, the in-place panel's VV, rec and w with their Col-allreduce receive
// buffers VVr, recr and wr, then ONE region for what is never live at the same time: the
// geqrf and the larft scratch of every gathered panel this rank roots, and the update's
// W | Wp.  Host: the gather/scatter peer list (h->nprocs - 1 blocks bound every window), or
// the in-place panel's record, taus, V^H V and T.
template <typename T>
void qr_block_workspace_size(const DdlaHandle_t& handle, const QrPlan& p, bool bcast_all, bool tau_by_block, bool inplace,
                             T* A, int lld, T* tau,
                             std::size_t* backend_bytes, std::size_t* host_bytes)
{
    using rt = typename real_type<T>::type;
    *backend_bytes = *host_bytes = 0;
    if (p.jr_lo == p.jr_hi) return;
    const std::size_t jb = static_cast<std::size_t>(p.nbws);
    std::size_t bytes = detail::padded_bytes<T>(qr_window_elems(p, inplace))
                      + detail::padded_bytes<T>(qr_window_elems(p, inplace))
                      + detail::padded_bytes<T>(qr_slot_elems(p))
                      + detail::padded_bytes<T>(qr_tau_elems(p, tau_by_block));
    if (inplace)
        bytes += detail::padded_bytes<T>(jb * jb) + detail::padded_bytes<rt>(qr_record_elems<T>(p))
               + detail::padded_bytes<T>(jb)
               + detail::padded_bytes<T>(jb * jb) + detail::padded_bytes<rt>(qr_record_elems<T>(p))
               + detail::padded_bytes<T>(jb);
    std::size_t shared = 2 * detail::padded_bytes<T>(qr_update_elems(p));
    if (!inplace) {
        // The root of a gathered panel: the rank of the owner process column holding the
        // window's anchor row (QR its first row, QL its last); it factors an m_w x jb window
        // with leading dimension m_w (Wg) or, on one process row, lld (A itself).
        qr_for_each_panel(p, [&](const QrPanel& q) {
            const int pc = indxg2p(q.j_lo, p.nb, p.csrc, p.npcols);
            const int pr = indxg2p(p.uplo == 'L' ? q.g0 + q.m_w - 1 : q.g0, p.mb, p.rsrc, p.nprows);
            if (p.mypcol != pc || p.myprow != pr) return;
            std::size_t lib = 0;
            lapack_impl::geqrf_workspace_size<T>(handle, p.uplo, q.m_w, q.j_hi - q.j_lo, A,
                                                 p.nprows > 1 ? q.m_w : lld, tau, &lib);
            shared = std::max(shared, lib);
            lapack_impl::larft_workspace_size<T>(handle, q.m_w, q.j_hi - q.j_lo, &lib);
            shared = std::max(shared, lib);
        });
    }
    *backend_bytes = bytes + shared;
    if (inplace)
        *host_bytes = detail::padded_bytes<rt>(qr_record_elems<T>(p)) + detail::padded_bytes<T>(jb)
                    + detail::padded_bytes<T>(jb * jb) + detail::padded_bytes<T>(jb * jb);
    else
        *host_bytes = detail::padded_bytes<matrix_impl::Block<T>>(static_cast<std::size_t>(handle->nprocs - 1));
}


namespace {

// One logical panel step of blocked QR/QL:
//   [panel rows, panel cols] = [g0 : g0 + m_w, j_lo : j_hi) within one block column.
// Trailing columns updated by Q_panel^H lie right of [j_lo, j_hi) for QR and left for QL.
struct QrPanelStep {
    QrPanel panel;
    int jb, owner_col, local_col, local_row, local_rows, ldv;
    bool has_trailing, need_T, broadcast_vt;
    int trailing_col0, trailing_cols;
};

// Blocked right-looking (QR) / left-looking (QL) distributed factorization driver.
// Carves QrWorkspace in exact qr_block_workspace_size order and advances panel by panel:
//   factor_panel -> broadcast_panel -> export_panel_factors -> update_trailing_matrix.
template <DdlaBackend Backend, typename T>
class DistributedQr {
    const DdlaHandle_t& handle_;
    T* const A_;
    const int* const descA_;
    const QrPlan& plan_;
    const bool bcast_all_;
    const bool tau_by_block_;
    const bool inplace_;
    T* const vmr_;
    const int ld_vmr_;
    QrWorkspace<T> ws_;
    T* vt_slot_;

public:
    DistributedQr(const DdlaHandle_t& handle, T* A, const int* descA, const QrPlan& p,
                  bool bcast_all, bool tau_by_block, bool inplace,
                  T* vmr, int ld_vmr, T* tout, int ld_tout,
                  void* backend_work, std::size_t backend_bytes,
                  void* host_work, std::size_t host_bytes)
        : handle_(handle), A_(A), descA_(descA), plan_(p),
          bcast_all_(bcast_all), tau_by_block_(tau_by_block), inplace_(inplace),
          vmr_(vmr), ld_vmr_(ld_vmr)
    {
        using rt = typename real_type<T>::type;
        const std::size_t jb = static_cast<std::size_t>(p.nbws);
        char* const base = static_cast<char*>(backend_work);
        char* w = base;
        ws_.Wg = detail::take<T>(w, qr_window_elems(p, inplace));
        ws_.S = detail::take<T>(w, qr_window_elems(p, inplace));
        vt_slot_ = detail::take<T>(w, qr_slot_elems(p));
        ws_.tau = detail::take<T>(w, qr_tau_elems(p, tau_by_block));
        if (inplace) {
            ws_.VV = detail::take<T>(w, jb * jb);
            ws_.rec = detail::take<rt>(w, qr_record_elems<T>(p));
            ws_.w = detail::take<T>(w, jb);
            ws_.VVr = detail::take<T>(w, jb * jb);
            ws_.recr = detail::take<rt>(w, qr_record_elems<T>(p));
            ws_.wr = detail::take<T>(w, jb);
        }
        // The rest: gathered root's geqrf / larft scratch overlaid by W | Wp.
        ws_.lib = w;
        ws_.lib_bytes = backend_bytes - static_cast<std::size_t>(w - base);
        ws_.W = detail::take<T>(w, qr_update_elems(p));
        ws_.Wp = detail::take<T>(w, qr_update_elems(p));
        assert(static_cast<std::size_t>(w - base) <= backend_bytes);

        char* const hbase = static_cast<char*>(host_work);
        char* hw = hbase;
        if (inplace) {
            ws_.rec_h = detail::take<rt>(hw, qr_record_elems<T>(p));
            ws_.tau_h = detail::take<T>(hw, jb);
            ws_.vv_h = detail::take<T>(hw, jb * jb);
            ws_.t_h = detail::take<T>(hw, jb * jb);
        } else {
            ws_.blocks = detail::take<matrix_impl::Block<T>>(hw, static_cast<std::size_t>(handle->nprocs - 1));
            ws_.blocks_bytes = host_bytes;
        }
        assert(static_cast<std::size_t>(hw - hbase) <= host_bytes);
        ws_.tout = tout;
        ws_.ld_tout = ld_tout;
    }

    QrPanelStep step_at(const QrPanel& q) const
    {
        const int jb = q.j_hi - q.j_lo;
        // One block column per panel: owner_col owns every column of q contiguously.
        assert(q.j_lo / plan_.nb == (q.j_hi - 1) / plan_.nb);
        const int owner_col = indxg2p(q.j_lo, plan_.nb, plan_.csrc, plan_.npcols);
        const int local_col = indxg2l(q.j_lo, plan_.nb, plan_.npcols);
        const int local_row = num_loc(q.g0, plan_.mb, plan_.myprow, plan_.rsrc, plan_.nprows);
        const int local_rows = num_loc(q.g0 + q.m_w, plan_.mb, plan_.myprow, plan_.rsrc, plan_.nprows) - local_row;
        const int ldv = std::max(1, local_rows);
        const bool has_trailing = qr_has_trailing(plan_, q);
        // T is consumed by trailing larfb, Row broadcast, peers taking tau from diag(T),
        // or the stage-1 T^H export; only a 1x1 grid's last panel with no export skips T.
        const bool need_T = has_trailing || plan_.nprows > 1 || plan_.npcols > 1 || ws_.tout != nullptr;
        const bool broadcast_vt = plan_.npcols > 1 && (has_trailing || bcast_all_);
        const bool ql = (plan_.uplo == 'L');
        const int trailing_col0 = has_trailing
            ? num_loc(ql ? plan_.ja : q.j_hi, plan_.nb, plan_.mypcol, plan_.csrc, plan_.npcols)
            : 0;
        const int trailing_cols = has_trailing
            ? num_loc(ql ? q.j_lo : plan_.ja + plan_.n, plan_.nb, plan_.mypcol, plan_.csrc, plan_.npcols)
              - trailing_col0
            : 0;
        return {q, jb, owner_col, local_col, local_row, local_rows, ldv,
                has_trailing, need_T, broadcast_vt, trailing_col0, std::max(0, trailing_cols)};
    }

    T* V_slot() const { return vt_slot_; }
    T* T_slot(const QrPanelStep& s) const { return vt_slot_ + static_cast<std::size_t>(s.ldv) * s.jb; }
    T* tau_slot(const QrPanelStep& s) const
    {
        return ws_.tau + (tau_by_block_ ? s.panel.j_lo - plan_.ja : s.local_col);
    }
    T* taus() const { return ws_.tau; }

    void factor_panel(const QrPanelStep& s)
    {
        if (plan_.mypcol != s.owner_col) return;
        T* const V = V_slot();
        T* const T_panel = T_slot(s);
        T* const taup = tau_slot(s);
        if (inplace_) {
            qr_panel_distributed<Backend, T>(handle_, A_, descA_, ws_, plan_.uplo,
                                             s.panel.g0, s.panel.m_w, s.jb, s.local_col,
                                             s.local_row, s.local_rows, s.ldv,
                                             V, T_panel, taup, s.need_T);
        } else {
            qr_panel_gathered<Backend, T>(handle_, A_, descA_, ws_, plan_.uplo,
                                          s.panel.g0, s.panel.m_w, s.jb, s.panel.j_lo, s.local_col,
                                          s.local_row, s.local_rows, s.ldv,
                                          V, T_panel, taup, s.need_T);
        }
    }

    void broadcast_panel(const QrPanelStep& s)
    {
        if (!s.broadcast_vt) return;
        // V and T travel together (contiguous in VT); uniform count on every rank of the row.
        commBcast<Backend>(handle_, CommScope::Row, V_slot(),
                           static_cast<std::size_t>(s.ldv) * s.jb
                             + static_cast<std::size_t>(s.jb) * s.jb,
                           s.owner_col);
    }

    void export_panel_factors(const QrPanelStep& s)
    {
        T* const V = V_slot();
        T* const T_panel = T_slot(s);
        if (ws_.tout != nullptr) {
            DDLA_CHECK(ddlaMemset(handle_, ws_.tout, 0,
                                  static_cast<std::size_t>(ws_.ld_tout) * ws_.ld_tout * sizeof(T)));
            if constexpr (Backend == DdlaBackend::CPU) {
                geam<Backend, T>(handle_, 'C', 'N', s.jb, s.jb,
                                 T(1), T_panel, s.jb, T(0), nullptr, s.jb,
                                 ws_.tout, ws_.ld_tout);
            } else {
    #if DDLA_HAS_GPU
                // Vendor GEAM changes signed zeros/nonfinite complex components;
                // T^H is an exact copy, so retain the existing GPU primitive.
                detail::qr_adjoint_T<T>(handle_, ws_.tout, ws_.ld_tout, T_panel, s.jb);
    #endif
            }
        }
        if (vmr_ != nullptr && s.local_rows > 0 && s.jb > 0) {
            DDLA_CHECK(ddlaMemcpy2D(handle_, vmr_ + static_cast<std::size_t>(s.panel.j_lo - plan_.ja) * ld_vmr_,
                                    static_cast<std::size_t>(ld_vmr_) * sizeof(T), V,
                                    static_cast<std::size_t>(s.ldv) * sizeof(T),
                                    static_cast<std::size_t>(s.local_rows) * sizeof(T),
                                    static_cast<std::size_t>(s.jb)));
        }
    }

    void update_trailing_matrix(const QrPanelStep& s)
    {
        if (!s.has_trailing || s.trailing_cols <= 0) return;
        T* block = A_;
        if (s.local_rows > 0) {
            block += static_cast<std::size_t>(s.local_row)
                   + static_cast<std::size_t>(s.trailing_col0) * descA_[DDLA_LLD_];
        }
        const char trans = std::is_same<T, typename real_type<T>::type>::value ? 'T' : 'C';
        detail::punmtr_run<Backend, T>(handle_, 'L', plan_.uplo, trans,
                                       s.local_rows, s.trailing_cols, s.jb,
                                       s.ldv, s.jb, descA_[DDLA_LLD_], s.jb,
                                       plan_.nprows > 1, V_slot(), T_slot(s), block,
                                       ws_.W, ws_.Wp);
    }
};

} // namespace

// ---- the loop: panel -> share -> export -> update -------------------------------
// Every grid, a 1x1 grid included.  One [V | T] slot, one stream, one larfb per panel (on a
// multi-rank grid the update's Col allreduce must not be split).  The buffers are carved in
// the order qr_block_workspace_size counts them.
template <DdlaBackend Backend, typename T>
T* qr_block_run(const DdlaHandle_t& handle, T* A, const int* descA, const QrPlan& p, bool bcast_all, bool tau_by_block, bool inplace,
                T* vmr, int ld_vmr, T* tout, int ld_tout,
                void* backend_work, std::size_t backend_bytes,
                void* host_work, std::size_t host_bytes)
{
    if (p.jr_lo == p.jr_hi) return nullptr;
    DistributedQr<Backend, T> qr(handle, A, descA, p, bcast_all, tau_by_block, inplace,
                                 vmr, ld_vmr, tout, ld_tout,
                                 backend_work, backend_bytes, host_work, host_bytes);
    qr_for_each_panel(p, [&](const QrPanel& q) {
        const QrPanelStep step = qr.step_at(q);
        qr.factor_panel(step);
        qr.broadcast_panel(step);
        qr.export_panel_factors(step);
        qr.update_trailing_matrix(step);
    });
    return qr.taus();
}

#define INSTANTIATE_QR_SETUP(TYPE)                                                    \
    template void qr_block_workspace_size<TYPE>(const DdlaHandle_t&, const QrPlan&,   \
        bool, bool, bool, TYPE*, int, TYPE*, std::size_t*, std::size_t*)

DDLA_FOR_EACH_TYPE(INSTANTIATE_QR_SETUP)

#undef INSTANTIATE_QR_SETUP

#define INSTANTIATE_QR_BLOCK(BACKEND, TYPE)                                           \
    template TYPE* qr_block_run<BACKEND, TYPE>(const DdlaHandle_t&, TYPE*, const int*, const QrPlan&,     \
        bool, bool, bool, TYPE*, int, TYPE*, int, void*, std::size_t, void*, std::size_t)

DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_QR_BLOCK)

#undef INSTANTIATE_QR_BLOCK

} // namespace qr_impl

// ---- public entry ---------------------------------------------------------------
//
// pgeqrf = check -> workspace size -> run (the same three components as every routine; the
// stage-1 adapter of the eigensolver uses the block-level functions above directly).
namespace qr_impl {

// Component 1.  Collective: a bad argument on any rank (a null tau on a rank that owns reflector columns, say)
// makes every rank throw, and DDLA_QR_PANEL -- which selects different collectives -- must agree across ranks.
template <DdlaBackend Backend>
bool pgeqrf_check(const DdlaHandle_t& handle, char uplo, int m, int n, const int* descA, const void* tau)
{
    const char* name = uplo == 'L' || uplo == 'l' ? "pgeqlf" : "pgeqrf";
    return detail::agree_check(handle, name, [&](detail::Agree& agree) {
        detail::require_backend<Backend>(handle, name);
        uplo = normalize_uplo(uplo, name);
        agree.mode("QR/QL factorization", int(uplo));
        qr_check_args(handle, descA, m, n, /*ja=*/0, name);
        const QrPlan p = qr_geometry(handle, descA, uplo, m, n, /*ja=*/0, kQrPanelWidth);
        const int k = p.jr_hi - p.jr_lo;   // min(m, n) reflectors
        // Ranks that own no reflector column never write tau, so a caller sizing tau as
        // exactly the owned columns may hand them a null pointer.
        const int lo = num_loc(p.jr_lo, p.nb, p.mypcol, p.csrc, p.npcols);
        const int hi = num_loc(p.jr_hi, p.nb, p.mypcol, p.csrc, p.npcols);
        if (k > 0 && tau == nullptr && hi > lo)
            throw std::runtime_error(std::string(name) + ": null tau array");
        bool inplace = false;
        if (k != 0) {
            // The panel variant (DDLA_QR_PANEL).  Every rank must run the same collectives.
            inplace = qr_panel_inplace_env();
            agree.mode("DDLA_QR_PANEL", inplace ? 1 : 0);
        }
        return inplace;
    });
}

// Component 2: the block driver's scratch over A(0:m, 0:n) (qr_block_workspace_size: backend
// Wg | S | [V|T] | tau | the in-place panel's buffers | the root's geqrf / larft scratch
// overlaid by W | Wp; host the peer list or the in-place panel's host state).
// A logical panel stays within one physical block column. The LAPACK / vendor
// queries of the gathered root are made with A and tau.
template <typename T>
void pgeqrf_workspace_size(const DdlaHandle_t& handle, char uplo, bool inplace, int m, int n,
                           T* A, const int* descA, T* tau,
                           std::size_t* backend_bytes, std::size_t* host_bytes)
{
    *backend_bytes = *host_bytes = 0;
    if (m == 0 || n == 0) return;
    if (handle->nprocs == 1 && !inplace && (uplo!='L' || handle->backend==DdlaBackend::CPU)) {
        lapack_impl::geqrf_workspace_size<T>(handle,uplo,m,n,A,descA[DDLA_LLD_],tau,backend_bytes);
        if (handle->backend == DdlaBackend::GPU)
            *backend_bytes += detail::padded_bytes<T>(std::min(m,n));
        return;
    }
    qr_block_workspace_size<T>(handle, qr_geometry(handle, descA, uplo, m, n, /*ja=*/0, kQrPanelWidth), false, false, inplace,
                               A, descA[DDLA_LLD_], tau, backend_bytes, host_bytes);
}

// Component 3.
template <DdlaBackend Backend, typename T>
void pgeqrf_run(const DdlaHandle_t& handle, char uplo, bool inplace, int m, int n,
                T* A, const int* descA, T* tau,
                void* backend_work, std::size_t backend_bytes,
                void* host_work, std::size_t host_bytes)
{
    try {
        if (m == 0 || n == 0) return;
        if (handle->nprocs == 1 && !inplace && (uplo!='L' || handle->backend==DdlaBackend::CPU)) {
            const int k=std::min(m,n), first=uplo=='L' ? n-k : 0;
            char* work=static_cast<char*>(backend_work);
            T* factors=tau+first;
            std::size_t used=0;
            if constexpr (Backend == DdlaBackend::GPU) {
                factors=detail::take<T>(work,k);
                used=detail::padded_bytes<T>(k);
            }
            lapack_impl::geqrf_run<Backend,T>(handle,uplo,m,n,A,descA[DDLA_LLD_],factors,
                work,backend_bytes-used);
            if constexpr (Backend == DdlaBackend::GPU) {
                DDLA_CHECK(ddlaMemcpy(handle,tau+first,factors,std::size_t(k)*sizeof(T)));
                DDLA_CHECK(ddlaSynchronize(handle));
            }
            return;
        }
        const QrPlan p = qr_geometry(handle, descA, uplo, m, n, /*ja=*/0, kQrPanelWidth);

        const T* const taus = qr_block_run<Backend, T>(handle, A, descA, p, false, false, inplace, nullptr, 0, nullptr, 0,
                                                       backend_work, backend_bytes, host_work, host_bytes);

        // Host tau: one copy of the local reflector-column range (local columns [lo, hi) are
        // contiguous), then one sync on EVERY rank -- on the GPU the only blocking host wait of
        // the call (a CPU handle copies on the host and the sync is a no-op).
        const int lo = num_loc(p.jr_lo, p.nb, p.mypcol, p.csrc, p.npcols);
        const int hi = num_loc(p.jr_hi, p.nb, p.mypcol, p.csrc, p.npcols);
        if (hi > lo)
            DDLA_CHECK(ddlaMemcpy(handle, tau + lo, taus + lo, static_cast<std::size_t>(hi - lo) * sizeof(T)));
        DDLA_CHECK(ddlaSynchronize(handle));
    } catch (...) {
        // Retire queued host reads before the caller reuses or releases scratch.
        if (ddlaGetBackend(handle) == DdlaBackend::GPU)
            try { (void)ddlaSynchronize(handle); } catch (...) {}
        throw;
    }
}

} // namespace qr_impl

namespace {

template <DdlaBackend Backend, typename T>
void factorize(
    const DdlaHandle_t& handle, char uplo,
    int m, int n,
    T* A, const int* descA,
    T* tau,
    int& info)
{
    info = 0;
    const bool inplace = qr_impl::pgeqrf_check<Backend>(handle, uplo, m, n, descA, tau);
    if (m == 0 || n == 0) return;
    std::size_t backend_bytes = 0, host_bytes = 0;
    qr_impl::QrDriverWorkspace ws(handle, "pgeqrf workspace preparation", [&](std::size_t* b_bytes, std::size_t* h_bytes) {
        qr_impl::pgeqrf_workspace_size<T>(handle, uplo, inplace, m, n, A, descA, tau, b_bytes, h_bytes);
        backend_bytes = *b_bytes;
        host_bytes = *h_bytes;
    });
    qr_impl::pgeqrf_run<Backend, T>(handle, uplo, inplace, m, n, A, descA, tau,
                                    ws.backend.data(), backend_bytes, ws.host.data(), host_bytes);
}

} // namespace

template <DdlaBackend Backend, typename T>
void pgeqrf(const DdlaHandle_t& handle, int m, int n,
            T* A, const int* descA, T* tau, int& info)
{
    factorize<Backend, T>(handle, 'U', m, n, A, descA, tau, info);
}

template <DdlaBackend Backend, typename T>
void pgeqlf(const DdlaHandle_t& handle, int m, int n,
            T* A, const int* descA, T* tau, int& info)
{
    factorize<Backend, T>(handle, 'L', m, n, A, descA, tau, info);
}

#define INSTANTIATE_PGEQRF(BACKEND, TYPE)                                          \
    template void pgeqrf<BACKEND, TYPE>(                                           \
        const DdlaHandle_t&, int, int, TYPE*, const int*, TYPE*, int&);             \
    template void pgeqlf<BACKEND, TYPE>(                                           \
        const DdlaHandle_t&, int, int, TYPE*, const int*, TYPE*, int&);                                                  \
    template void qr_impl::pgeqrf_run<BACKEND, TYPE>(                              \
        const DdlaHandle_t&, char, bool, int, int, TYPE*,          \
        const int*, TYPE*, void*, std::size_t, void*, std::size_t)
#define INSTANTIATE_PGEQRF_SIZE(TYPE)                                              \
    template void qr_impl::pgeqrf_workspace_size<TYPE>(                            \
        const DdlaHandle_t&, char, bool, int, int, TYPE*,          \
        const int*, TYPE*, std::size_t*, std::size_t*)

template bool qr_impl::pgeqrf_check<DdlaBackend::CPU>(
    const DdlaHandle_t&, char, int, int, const int*, const void*);
INSTANTIATE_PGEQRF(DdlaBackend::CPU, float);
INSTANTIATE_PGEQRF(DdlaBackend::CPU, double);
INSTANTIATE_PGEQRF(DdlaBackend::CPU, std::complex<float>);
INSTANTIATE_PGEQRF(DdlaBackend::CPU, std::complex<double>);

#if DDLA_HAS_GPU
template bool qr_impl::pgeqrf_check<DdlaBackend::GPU>(
    const DdlaHandle_t&, char, int, int, const int*, const void*);
INSTANTIATE_PGEQRF(DdlaBackend::GPU, float);
INSTANTIATE_PGEQRF(DdlaBackend::GPU, double);
INSTANTIATE_PGEQRF(DdlaBackend::GPU, std::complex<float>);
INSTANTIATE_PGEQRF(DdlaBackend::GPU, std::complex<double>);
#endif

DDLA_FOR_EACH_TYPE(INSTANTIATE_PGEQRF_SIZE)

#undef INSTANTIATE_PGEQRF_SIZE
#undef INSTANTIATE_PGEQRF

} // namespace ddla
