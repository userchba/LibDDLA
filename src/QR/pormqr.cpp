// ---------------------------------------------------------------------------
// Distributed Householder reflector application (pormqr / punmqr) and
// orthogonal Q generation (porgqr / pungqr) via compact-WY panels.
// ---------------------------------------------------------------------------
#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>

#include "BLAS/blas_impl.h"
#include "QR/qr_tau.h"
#include "check_agree.h"
#include "comm_traits.h"
#include "ddla_desc.h"
#include "helpers.h"
#include "instantiate.h"
#include "lapack_impl.h"
#include "punmtr_impl.h"
#include "require_backend.h"

#include <algorithm>
#include <climits>
#include <complex>
#include <type_traits>
#include <vector>

namespace ddla {
namespace pormqr_impl {

struct Geometry {
    char side = 'L', trans = 'N';
    int m = 0, n = 0, k = 0, nq = 0, rows = 0, cols = 0, lda = 1, ldc = 1;
    int mb = 1, nb = 1, rsrc = 0, csrc = 0, cap = 0;
};

template <DdlaBackend B, bool Generate, class T>
Geometry check(const DdlaHandle_t &h, char side, char trans, int m, int n, int k, const T *a,
               const int *da, const T *tau, T *c, const int *dc) {
    Geometry p;
    detail::agree_check(h, "qr application", [&](detail::Agree &) {
        detail::require_backend<B>(h, "qr application");
        p.side = blas_impl::upper(side);
        p.trans = blas_impl::upper(trans);
        constexpr bool real = std::is_arithmetic_v<T>;
        if ((p.side != 'L' && p.side != 'R') ||
            (p.trans != 'N' && p.trans != 'C' && !(real && p.trans == 'T')))
            throw std::invalid_argument("qr application invalid side or transpose");
        if (real && p.trans == 'T')
            p.trans = 'C';
        p.m = m;
        p.n = n;
        p.k = k;
        p.nq = p.side == 'L' ? m : n;
        if (m < 0 || n < 0 || k < 0 || k > p.nq || (Generate && (n > m || k > n)))
            throw std::invalid_argument("qr application invalid dimensions");
        p.cap = std::min(k, 32);
        if (p.cap && p.nq > INT_MAX / 2 / p.cap)
            throw std::overflow_error("qr application panel collective exceeds int");
        check_desc(da, h);
        check_desc(dc, h);
        if (p.nq > da[DDLA_M_] || k > da[DDLA_N_] || m > dc[DDLA_M_] || n > dc[DDLA_N_])
            throw std::invalid_argument("qr application extents exceed descriptors");
        p.lda = da[DDLA_LLD_];
        p.ldc = dc[DDLA_LLD_];
        p.mb = da[DDLA_MB_];
        p.nb = da[DDLA_NB_];
        p.rsrc = da[DDLA_RSRC_];
        p.csrc = da[DDLA_CSRC_];
        const int ar = num_loc(p.nq, p.mb, h->myprow_, p.rsrc, h->nprows_);
        const int ac = num_loc(k, p.nb, h->mypcol_, p.csrc, h->npcols_);
        p.rows = num_loc(m, dc[DDLA_MB_], h->myprow_, dc[DDLA_RSRC_], h->nprows_);
        p.cols = num_loc(n, dc[DDLA_NB_], h->mypcol_, dc[DDLA_CSRC_], h->npcols_);
        if (p.cap && std::max(1, p.side == 'L' ? p.cols : p.rows) > INT_MAX / 2 / p.cap)
            throw std::overflow_error("qr application product collective exceeds int");
        if (!m || !n)
            return;
        if ((Generate || k) && p.rows && p.cols && !c)
            throw std::invalid_argument("qr application missing output");
        if (!k)
            return;
        if ((ar && ac && !a) || (ac && !tau))
            throw std::invalid_argument("qr application missing reflector data");
        if constexpr (!Generate) {
            if (detail::matrix_overlaps(a, p.lda, ar, ac, c, p.ldc, p.rows, p.cols) ||
                detail::memory_overlaps(
                    tau, std::size_t(ac) * sizeof(T), c,
                    p.rows && p.cols ? (std::size_t(p.cols - 1) * p.ldc + p.rows) * sizeof(T) : 0))
                throw std::invalid_argument("qr application output overlaps factors or tau");
        } else if (detail::memory_overlaps(
                       tau, std::size_t(ac) * sizeof(T), c,
                       p.rows && p.cols ? (std::size_t(p.cols - 1) * p.ldc + p.rows) * sizeof(T)
                                        : 0)) {
            throw std::invalid_argument("orgqr output overlaps tau");
        }
    });
    int signature[8 + 7 + 7] = {int(B), Generate, p.side, p.trans, m, n, k, int(sizeof(T))};
    detail::descriptor_signature(signature + 8, da);
    detail::descriptor_signature(signature + 15, dc);
    detail::agree_signature(h, "qr application", signature);
    return p;
}

template <class T> struct Workspace {
    vector<T> panel, reduced, view, tmat, product, reduced_product, device_tau;
    vector<char> larft;
    std::vector<T> host_tau;
    std::size_t larft_bytes = 0;
    explicit Workspace(const DdlaHandle_t &h)
        : panel(h), reduced(h), view(h), tmat(h), product(h), reduced_product(h), device_tau(h),
          larft(h) {}
};

template <class T>
void prepare(const DdlaHandle_t &h, const Geometry &p, const T *tau, Workspace<T> &w) {
    detail::agree_check(h, "qr application", [&](detail::Agree &) {
        const auto count = std::size_t(p.nq) * p.cap;
        w.panel.resize(count);
        w.reduced.resize(count);
        w.view.resize(std::size_t(std::max(1, p.side == 'L' ? p.rows : p.cols)) * p.cap);
        w.tmat.resize(std::size_t(p.cap) * p.cap);
        const auto work = std::size_t(p.cap) * std::max(1, p.side == 'L' ? p.cols : p.rows);
        w.product.resize(work);
        w.reduced_product.resize(work);
        w.device_tau.resize(p.k);
        w.host_tau.assign(p.k, T(0));
        lapack_impl::larft_workspace_size<T>(h, p.nq, p.cap, &w.larft_bytes);
        w.larft.resize(w.larft_bytes);
    });
    qr_impl::replicate_tau(h, p.k, p.nb, p.csrc, tau, w.host_tau.data());
    DDLA_CHECK(ddlaMemcpy(h, w.device_tau.data(), w.host_tau.data(), std::size_t(p.k) * sizeof(T)));
}

// Entries on/above R's diagonal are never copied. The unit entry is explicit.
template <class T>
void pack(const DdlaHandle_t &h, const Geometry &p, int first, int width, const T *a, T *panel) {
    const int height = p.nq - first;
    DDLA_CHECK(ddlaMemset(h, panel, 0, std::size_t(height) * width * sizeof(T)));
    for (int j = 0; j < width; ++j) {
        const int column = first + j;
        if (indxg2p(column, p.nb, p.csrc, h->npcols_) != h->mypcol_)
            continue;
        const int lc = indxg2l(column, p.nb, h->npcols_);
        const int end = num_loc(p.nq, p.mb, h->myprow_, p.rsrc, h->nprows_);
        for (int i = num_loc(column + 1, p.mb, h->myprow_, p.rsrc, h->nprows_); i < end;) {
            const int global = indxl2g(i, p.mb, h->myprow_, p.rsrc, h->nprows_);
            const int count = std::min(end - i, p.mb - global % p.mb);
            DDLA_CHECK(ddlaMemcpy(h, panel + (global - first) + std::size_t(j) * height,
                                  a + i + std::size_t(lc) * p.lda,
                                  std::size_t(count) * sizeof(T)));
            i += count;
        }
    }
}

struct ReflectorPanel {
    int first, width, height;
};

// Apply Q or Q^H in compact-WY panels H_p = I - V_p T_p V_p^H:
//   gather_reflector_panel -> build_triangular_factor -> extract_local_view -> apply_to_trailing.
template <DdlaBackend B, class T>
class ReflectorApplication {
    const DdlaHandle_t &h_;
    const Geometry &p_;
    const T *const a_;
    T *const c_;
    const int *const dc_;
    Workspace<T> &w_;
    const bool backwards_;
    const int panels_;

public:
    ReflectorApplication(const DdlaHandle_t &h, const Geometry &p, const T *a, T *c,
                         const int *dc, Workspace<T> &w)
        : h_(h), p_(p), a_(a), c_(c), dc_(dc), w_(w),
          backwards_((p.side == 'L') == (p.trans == 'N')),
          panels_((p.k - 1) / p.cap + 1) {}

    int panel_count() const { return panels_; }

    ReflectorPanel panel_at(int index) const {
        const int first = (backwards_ ? panels_ - 1 - index : index) * p_.cap;
        return {first, std::min(p_.cap, p_.k - first), p_.nq - first};
    }

    // Each panel acts as identity on coordinates [0, first). Pack suffix [first, nq),
    // reduce across the process grid, and plant explicit diagonal 1s.
    T *gather_reflector_panel(const ReflectorPanel &panel) const {
        pack(h_, p_, panel.first, panel.width, a_, w_.panel.data());
        commAllReduce<B>(h_, CommScope::Grid, w_.panel.data(), w_.reduced.data(),
                         std::size_t(panel.height) * panel.width, cclSum);
        T *const full = w_.reduced.data();
        const T one = T(1);
        for (int j = 0; j < panel.width; ++j)
            DDLA_CHECK(ddlaMemcpy(h_, full + j + std::size_t(j) * panel.height, &one, sizeof(T)));
        return full;
    }

    void build_triangular_factor(const ReflectorPanel &panel, T *v_full) const {
        lapack_impl::larft_run<B, T>(h_, 'F', panel.height, panel.width, v_full, panel.height,
                                     w_.device_tau.data() + panel.first, w_.tmat.data(), p_.cap,
                                     w_.larft.data(), w_.larft_bytes);
    }

    void extract_local_view(const ReflectorPanel &panel, const T *v_full, T *&v_local,
                            int &ldv, int &skip) const {
        const bool left = p_.side == 'L';
        const int block = dc_[left ? DDLA_MB_ : DDLA_NB_];
        const int source = dc_[left ? DDLA_RSRC_ : DDLA_CSRC_];
        const int me = left ? h_->myprow_ : h_->mypcol_;
        const int ranks = left ? h_->nprows_ : h_->npcols_;
        const int count = left ? p_.rows : p_.cols;
        skip = num_loc(panel.first, block, me, source, ranks);
        ldv = std::max(1, count - skip);
        v_local = w_.view.data();
        for (int i = skip; i < count;) {
            const int global = indxl2g(i, block, me, source, ranks);
            const int run = std::min(count - i, block - global % block);
            DDLA_CHECK(ddlaMemcpy2D(h_, v_local + (i - skip), std::size_t(ldv) * sizeof(T),
                                    v_full + (global - panel.first),
                                    std::size_t(panel.height) * sizeof(T),
                                    std::size_t(run) * sizeof(T), panel.width));
            i += run;
        }
    }

    void apply_to_trailing(const ReflectorPanel &panel, const T *v_local, int ldv, int skip) const {
        const bool left = p_.side == 'L';
        const int rows = left ? p_.rows - skip : p_.rows;
        const int cols = left ? p_.cols : p_.cols - skip;
        T *const target =
            rows && cols ? c_ + (left ? std::size_t(skip) : std::size_t(skip) * p_.ldc) : c_;
        const bool reduce = (left ? h_->nprows_ : h_->npcols_) > 1;
        detail::punmtr_run<B, T>(h_, p_.side, 'U', p_.trans, rows, cols, panel.width, ldv, p_.cap,
                                 p_.ldc, left ? panel.width : std::max(1, rows), reduce, v_local,
                                 w_.tmat.data(), target, w_.product.data(), w_.reduced_product.data());
    }
};

template <DdlaBackend B, class T>
void apply_run(const DdlaHandle_t &h, const Geometry &p, const T *a, T *c,
               const int *dc, Workspace<T> &w) {
    ReflectorApplication<B, T> app(h, p, a, c, dc, w);
    for (int index = 0; index < app.panel_count(); ++index) {
        const ReflectorPanel panel = app.panel_at(index);
        T *const v_full = app.gather_reflector_panel(panel);
        app.build_triangular_factor(panel, v_full);
        T *v_local = nullptr;
        int ldv = 1, skip = 0;
        app.extract_local_view(panel, v_full, v_local, ldv, skip);
        app.apply_to_trailing(panel, v_local, ldv, skip);
    }
    DDLA_CHECK(ddlaSynchronize(h));
}

template <class T>
void identity(const DdlaHandle_t &h, const Geometry &p, T *a, const int *da) {
    const T one = T(1);
    for (int j = 0; j < p.cols; ++j) {
        if (p.rows)
            DDLA_CHECK(
                ddlaMemset(h, a + std::size_t(j) * p.ldc, 0, std::size_t(p.rows) * sizeof(T)));
        const int global = indxl2g(j, da[DDLA_NB_], h->mypcol_, da[DDLA_CSRC_], h->npcols_);
        if (global >= p.m)
            continue;
        if (indxg2p(global, da[DDLA_MB_], da[DDLA_RSRC_], h->nprows_) != h->myprow_)
            continue;
        const int row = indxg2l(global, da[DDLA_MB_], h->nprows_);
        DDLA_CHECK(ddlaMemcpy(h, a + row + std::size_t(j) * p.ldc, &one, sizeof(T)));
    }
    DDLA_CHECK(ddlaSynchronize(h));
}

template <class T>
void save_reflector_tails(const DdlaHandle_t &h, const Geometry &p, const T *a,
                          const Geometry &stored, T *saved) {
    // Save only reflector tails before A becomes I; R and parent padding stay unread.
    for (int j = 0; j < p.k; ++j) {
        if (indxg2p(j, p.nb, p.csrc, h->npcols_) != h->mypcol_)
            continue;
        const int column = indxg2l(j, p.nb, h->npcols_);
        const int first = num_loc(j + 1, p.mb, h->myprow_, p.rsrc, h->nprows_);
        if (p.rows > first)
            DDLA_CHECK(ddlaMemcpy(h, saved + first + std::size_t(column) * stored.lda,
                                  a + first + std::size_t(column) * p.lda,
                                  std::size_t(p.rows - first) * sizeof(T)));
    }
}

template <DdlaBackend B, class T>
void apply(const DdlaHandle_t &h, char side, char trans, int m, int n, int k, const T *a,
           const int *da, const T *tau, T *c, const int *dc, int &info) {
    const auto p = check<B, false>(h, side, trans, m, n, k, a, da, tau, c, dc);
    info = 0;
    if (!m || !n || !k)
        return;
    Workspace<T> w(h);
    prepare(h, p, tau, w);
    apply_run<B>(h, p, a, c, dc, w);
}

template <DdlaBackend B, class T>
void generate(const DdlaHandle_t &h, int m, int n, int k, T *a, const int *da,
              const T *tau, int &info) {
    const auto p = check<B, true>(h, 'L', 'N', m, n, k, a, da, tau, a, da);
    info = 0;
    if (!m || !n)
        return;
    if (!k) {
        identity(h, p, a, da);
        return;
    }
    Workspace<T> w(h);
    vector<T> saved(h);
    Geometry stored = p;
    detail::agree_check(h, "qr application", [&](detail::Agree &) {
        const int columns = num_loc(k, p.nb, h->mypcol_, p.csrc, h->npcols_);
        stored.lda = std::max(1, p.rows);
        saved.resize(std::size_t(stored.lda) * columns);
    });
    prepare(h, p, tau, w);
    save_reflector_tails(h, p, a, stored, saved.data());
    identity(h, p, a, da);
    apply_run<B>(h, stored, saved.data(), a, da, w);
}

} // namespace pormqr_impl

template <DdlaBackend B, class T>
void pormqr(const DdlaHandle_t &h, char side, char trans, int m, int n, int k, const T *a,
            const int *da, const T *tau, T *c, const int *dc, int &info) {
    pormqr_impl::apply<B, T>(h, side, trans, m, n, k, a, da, tau, c, dc, info);
}

template <DdlaBackend B, class T>
void porgqr(const DdlaHandle_t &h, int m, int n, int k, T *a, const int *da, const T *tau,
            int &info) {
    pormqr_impl::generate<B, T>(h, m, n, k, a, da, tau, info);
}

#define DDLA_DIST_QR_APPLY(B, T)                                                                   \
    template void pormqr<B, T>(const DdlaHandle_t &, char, char, int, int, int, const T *,         \
                               const int *, const T *, T *, const int *, int &);                   \
    template void porgqr<B, T>(const DdlaHandle_t &, int, int, int, T *, const int *, const T *,   \
                               int &)
DDLA_FOR_EACH_BACKEND_TYPE(DDLA_DIST_QR_APPLY)
#undef DDLA_DIST_QR_APPLY

} // namespace ddla
