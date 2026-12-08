#include "pgemm_geometry.h"
#include "comm_traits.h"
#include "instantiate.h"

#include <cassert>

namespace ddla { namespace pgemm_impl {
namespace {

int ab_full_stages(int kfull, int bpg)
{
    return kfull / bpg + (kfull % bpg != 0);
}
// The k slices of the SUMMA branch: runs of bpg whole k-blocks, then the
// partial tail block.  ab_stages counts them, ab_stage(s) is slice s.
int ab_stages(int k, int nb, int bpg)
{
    const int kfull = k / nb;
    return ab_full_stages(kfull, bpg) + (k % nb > 0 ? 1 : 0);
}

KStage ab_stage(int s, int k, int nb, int bpg)
{
    const int kfull = k / nb;
    if (s < ab_full_stages(kfull, bpg)) {
        const int cnt = std::min(bpg, kfull - s * bpg);
        return KStage{s * bpg * nb, cnt, cnt * nb};
    }
    return KStage{kfull * nb, 1, k - kfull * nb};
}
// Keep panel copies on the calling CPU thread. Starting a second OpenMP
// pool here can leave spinning workers competing with the threaded BLAS.
// The BLAS thread count is untouched, and the handle budget is restored.
template <DdlaBackend Backend> class HostPanelThreads {
    DdlaHandle_t h_;
    int saved_;
    bool enabled_;
public:
    explicit HostPanelThreads(DdlaHandle_t h, bool enabled) : h_(h), saved_(h->host_threads), enabled_(enabled) {
        if constexpr (Backend == DdlaBackend::CPU) { if (enabled_) h_->host_threads = 1; }
    }
    ~HostPanelThreads() {
        if constexpr (Backend == DdlaBackend::CPU) { if (enabled_) h_->host_threads = saved_; }
    }
    HostPanelThreads(const HostPanelThreads&) = delete;
    HostPanelThreads& operator=(const HostPanelThreads&) = delete;
};
// One SUMMA call, borrowing its scratch and the handle's streams and events.
template <DdlaBackend Backend, typename T, typename TA, typename TB>
class Summa {
    static constexpr int slot_count = Backend == DdlaBackend::CPU ? 1 : 2;

    struct Slot {
        TA* a;
        TB* b;
        bool reuse_pending;
    };

    const DdlaHandle_t h_;
    const char transa_, transb_;
    const int m_, n_, k_;
    const TA* const a_;
    const int* const desc_a_;
    const TB* const b_;
    const int* const desc_b_;
    const int* const desc_c_;
    const int block_, blocks_per_gemm_, stages_;
    const int local_rows_, local_cols_, lld_c_;
    void* const data_queue_;
    Slot slots_[slot_count] = {};
    TB* b_block_;
    char* a_transport_;
    char* b_transport_;
    char* a_host_transport_;
    char* b_host_transport_;
    std::size_t a_transport_bytes_[2], b_transport_bytes_[2];
    void* gemm_work_;
    std::size_t gemm_bytes_;

public:
    Summa(const DdlaHandle_t& h, char transa, char transb, int m, int n, int k,
          const TA* a, const int* desc_a, const TB* b, const int* desc_b,
          const int* desc_c, int panel_width, void* backend_work, std::size_t backend_bytes,
          void* host_work, [[maybe_unused]] std::size_t host_bytes)
        : h_(h), transa_(transa), transb_(transb), m_(m), n_(n), k_(k),
          a_(a), desc_a_(desc_a), b_(b), desc_b_(desc_b), desc_c_(desc_c),
          block_(ab_block(transa, desc_a)),
          blocks_per_gemm_(ab_blocks_per_gemm(h, k, block_, panel_width)),
          stages_(ab_stages(k, block_, blocks_per_gemm_)),
          local_rows_(num_loc(m, desc_c[DDLA_MB_], h->myprow_, desc_c[DDLA_RSRC_], h->nprows_)),
          local_cols_(num_loc(n, desc_c[DDLA_NB_], h->mypcol_, desc_c[DDLA_CSRC_], h->npcols_)),
          lld_c_(desc_c[DDLA_LLD_]), data_queue_(Backend == DdlaBackend::GPU ? h->stream_data : nullptr)
    {
        // Carve scratch in the order pgemm_workspace_size counts it.
        std::size_t count[3];
        ab_counts(h, transa, transb, m, n, k, desc_a, desc_b, desc_c, panel_width, count);
        ab_panel_bytes<TA, TB>(h, transa, transb, m, n, block_, desc_a, desc_b, desc_c,
                               a_transport_bytes_, b_transport_bytes_);
        char* bw = static_cast<char*>(backend_work);
        char* hw = static_cast<char*>(host_work);
        for (auto& slot : slots_) {
            slot.a = detail::take<TA>(bw, count[0]);
            slot.b = detail::take<TB>(bw, count[1]);
        }
        b_block_ = detail::take<TB>(bw, count[2]);
        a_transport_ = detail::take<char>(bw, a_transport_bytes_[0]);
        b_transport_ = detail::take<char>(bw, b_transport_bytes_[0]);
        a_host_transport_ = a_transport_bytes_[1] ? detail::take<char>(hw, a_transport_bytes_[1]) : nullptr;
        b_host_transport_ = b_transport_bytes_[1] ? detail::take<char>(hw, b_transport_bytes_[1]) : nullptr;
        const auto used = static_cast<std::size_t>(bw - static_cast<char*>(backend_work));
        assert(used <= backend_bytes);
        assert(host_bytes == 0 || static_cast<std::size_t>(hw - static_cast<char*>(host_work)) <= host_bytes);
        gemm_work_ = bw;
        gemm_bytes_ = backend_bytes - used;
    }

    int stage_count() const { return stages_; }

    void begin()
    {
        if constexpr (Backend == DdlaBackend::GPU) {
            // The nonblocking data stream needs input uploads and scratch
            // allocations from the compute stream, including a default stream.
            DDLA_CHECK(detail::event_record_on(h_, h_->summa_input, h_->stream));
            DDLA_CHECK(detail::event_wait_on(h_, h_->summa_input, data_queue_));
        }
    }

    void broadcast_panels(int step)
    {
        const int index = step % slot_count;
        const auto& slot = slots_[index];
        if constexpr (Backend == DdlaBackend::GPU) {
            if (slot.reuse_pending)
                DDLA_CHECK(detail::event_wait_on(h_, h_->summa_reuse[index], data_queue_));
        }

        const KStage stage = ab_stage(step, k_, block_, blocks_per_gemm_);
        // Resolve ownership and conjugation per descriptor block. A appends
        // by columns; B appends through a pitched copy when blocks are grouped.
        for (int b = 0; b < stage.cnt; ++b) {
            const int g = stage.start + b * block_;
            const int width = std::min(block_, k_ - g);
            const auto offset = static_cast<std::size_t>(g - stage.start);
            pblas::panel_run<Backend, TA>(h_, true, transa_,
                transa_ == 'N' ? m_ : width, transa_ == 'N' ? width : m_,
                a_, transa_ == 'N' ? 0 : g, transa_ == 'N' ? g : 0,
                desc_a_, desc_c_, slot.a + offset * local_rows_,
                a_transport_, a_transport_bytes_[0], a_host_transport_, a_transport_bytes_[1], data_queue_,
                Backend == DdlaBackend::GPU ? h_->summa_metadata[0] : nullptr);
            TB* const destination = stage.cnt == 1 ? slot.b : b_block_;
            pblas::panel_run<Backend, TB>(h_, false, transb_,
                transb_ == 'N' ? width : n_, transb_ == 'N' ? n_ : width,
                b_, transb_ == 'N' ? g : 0, transb_ == 'N' ? 0 : g,
                desc_b_, desc_c_, destination,
                b_transport_, b_transport_bytes_[0], b_host_transport_, b_transport_bytes_[1], data_queue_,
                Backend == DdlaBackend::GPU ? h_->summa_metadata[1] : nullptr);
            if (stage.cnt != 1)
                DDLA_CHECK(detail::memcpy2d_on(h_, slot.b + offset,
                    std::size_t(stage.kk) * sizeof(TB), b_block_, std::size_t(width) * sizeof(TB),
                    std::size_t(width) * sizeof(TB), local_cols_, data_queue_));
        }
        if constexpr (Backend == DdlaBackend::GPU)
            DDLA_CHECK(detail::event_record_on(h_, h_->summa_ready[index], data_queue_));
    }

    void local_gemm(int step, const T& alpha, const T& beta, T* c)
    {
        const int index = step % slot_count;
        auto& slot = slots_[index];
        const int width = ab_stage(step, k_, block_, blocks_per_gemm_).kk;
        if constexpr (Backend == DdlaBackend::GPU)
            DDLA_CHECK(detail::event_wait_on(h_, h_->summa_ready[index], h_->stream));
        if (local_rows_ > 0 && local_cols_ > 0) {
            local_gemm_run<Backend, T, TA, TB>(
                h_, 'N', 'N', local_rows_, local_cols_, width, alpha,
                slot.a, local_rows_, slot.b, width, beta, c, lld_c_, gemm_work_, gemm_bytes_);
        }
        if constexpr (Backend == DdlaBackend::GPU) {
            // Empty-output ranks also retire the slot after waiting for it.
            DDLA_CHECK(detail::event_record_on(h_, h_->summa_reuse[index], h_->stream));
            slot.reuse_pending = true;
        }
    }

    void finish()
    {
        if constexpr (Backend == DdlaBackend::GPU) {
            // Return with both scratch and host metadata safe to reuse.
            DDLA_CHECK(ddlaSynchronize(h_));
            DDLA_CHECK(detail::synchronize_on(h_, data_queue_));
        }
    }
};

template <DdlaBackend Backend, typename T, typename TA, typename TB>
void ab_run(
    const DdlaHandle_t& h, char transa, char transb, int m, int n, int k,
    const T& alpha, const TA* a, const int* desc_a, const TB* b, const int* desc_b,
    const T& beta, T* c, const int* desc_c, int panel_width,
    void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes)
{
    Summa<Backend, T, TA, TB> summa(h, transa, transb, m, n, k, a, desc_a, b, desc_b, desc_c,
                                    panel_width, backend_work, backend_bytes, host_work, host_bytes);
    summa.begin();
    summa.broadcast_panels(0);
    for (int step = 0; step < summa.stage_count(); ++step) {
        summa.local_gemm(step, alpha, step == 0 ? beta : T(1), c);
        if (step + 1 < summa.stage_count())
            summa.broadcast_panels(step + 1);
    }
    summa.finish();
}

} // namespace

// Component 3.
template <DdlaBackend Backend, typename T, typename TA, typename TB>
void pgemm_run(
    const DdlaHandle_t& h, Algorithm algorithm, int panel_width, char transa, char transb,
    int m, int n, int k, const T& alpha,
    const TA* A, const int* descA, const TB* B, const int* descB,
    const T& beta, T* C, const int* descC,
    void* backend_work, std::size_t backend_bytes,
    void* host_work, std::size_t host_bytes)
{
    // Check before entering the cleanup path: an open CCL group may hold
    // submissions that a queue drain cannot complete. Raw callers must keep
    // the collectively prepared no-group precondition on every rank.
    if constexpr (Backend == DdlaBackend::GPU) {
        if (m > 0 && n > 0 && k > 0 && alpha != T(0) &&
            h->communication() == DdlaCommunication::CCL && h->communication_group_depth)
            throw std::invalid_argument("pgemm: active CCL group must be closed before a GPU product");
    }
    try {
        if (m == 0 || n == 0) {
            return;
        }
        // Empty outputs are untouched. A zero product must not read A or B,
        // and beta == 0 must not read the previous (possibly uninitialized) C.
        if (k == 0 || alpha == T(0)) {
            if (beta == T(1)) return;
            int nprows = 0, npcols = 0, myprow = -1, mypcol = -1;
            ddlaGetGridDims(h, nprows, npcols);
            ddlaGetGridCoords(h, myprow, mypcol);
            const int m_loc_C = num_loc(m, descC[DDLA_MB_], myprow, descC[DDLA_RSRC_], nprows);
            const int n_loc_C = num_loc(n, descC[DDLA_NB_], mypcol, descC[DDLA_CSRC_], npcols);
            const int lldC = descC[DDLA_LLD_];
            blas_impl::matrix_scal_run<Backend,T>(h,m_loc_C,n_loc_C,beta,C,lldC);
            return;
        }

        if (h->nprocs == 1) {
            local_gemm_run<Backend,T,TA,TB>(h,transa,transb,m,n,k,alpha,A,descA[DDLA_LLD_],
                B,descB[DDLA_LLD_],beta,C,descC[DDLA_LLD_],backend_work,backend_bytes);
            return;
        }

        if (algorithm == Algorithm::AB) {
            ab_run<Backend, T, TA, TB>(h, transa, transb, m, n, k, alpha, A, descA, B, descB, beta, C, descC,
                                       panel_width, backend_work, backend_bytes, host_work, host_bytes);
        } else {
            stationary_run<Backend, T, TA, TB>(h, algorithm == Algorithm::BC, transa, transb,
                                       m, n, k, alpha, A, descA, B, descB, beta, C, descC,
                                       backend_work, backend_bytes, host_work, host_bytes);
        }
    } catch (...) {
        // Retire queued host reads before the caller reuses or releases scratch.
        if (ddlaGetBackend(h) == DdlaBackend::GPU) {
            try { (void)ddlaSynchronize(h); } catch (...) {}
            try { (void)detail::synchronize_on(h, h->stream_data); } catch (...) {}
        }
        throw;
    }
}
namespace {

template <bool keep_a, DdlaBackend Backend, typename T, typename TA, typename TB>
class StationaryGemm {
    using TX = std::conditional_t<keep_a, TB, TA>;

    const DdlaHandle_t h_;
    const char ta_, tb_;
    const int lda_, ldb_;
    const StationaryGeometry geometry_;
    T* partial_;
    TX* panel_;
    TX* aligned_;
    T* temporary_;
    char* add_in_;
    char* add_out_;
    char* add_in_host_;
    char* add_out_host_;
    std::size_t in_bytes_[2], out_bytes_[2];
    void* gemm_work_;
    std::size_t gemm_bytes_;

public:
    StationaryGemm(const DdlaHandle_t& h, char ta, char tb, int m, int n, int k,
        const int* da, const int* db, const int* dc, bool beta_is_nonzero,
        void* backend_work, std::size_t backend_bytes,
        void* host_work, [[maybe_unused]] std::size_t host_bytes)
        : h_(h), ta_(ta), tb_(tb), lda_(da[DDLA_LLD_]), ldb_(db[DDLA_LLD_]),
          geometry_(stationary_geometry(h, keep_a, ta, tb, m, n, k, da, db, dc))
    {
        // Carve scratch in the order stationary_workspace_size counts it.
        std::size_t count[4];
        panel_scratch<T, TX>(h, keep_a, geometry_, ta, tb, m, n, k, beta_is_nonzero,
            da, db, dc, count, in_bytes_, out_bytes_);
        char* w = static_cast<char*>(backend_work);
        char* hw = static_cast<char*>(host_work);
        partial_ = detail::take<T>(w, count[0]);
        panel_ = detail::take<TX>(w, count[1]);
        aligned_ = detail::take<TX>(w, count[2]);
        temporary_ = detail::take<T>(w, count[3]);
        add_in_ = detail::take<char>(w, in_bytes_[0]);
        add_out_ = detail::take<char>(w, out_bytes_[0]);
        add_in_host_ = detail::take<char>(hw, in_bytes_[1]);
        add_out_host_ = detail::take<char>(hw, out_bytes_[1]);
        const auto used = static_cast<std::size_t>(w - static_cast<char*>(backend_work));
        assert(used <= backend_bytes);
        assert(static_cast<std::size_t>(hw - static_cast<char*>(host_work)) <= host_bytes);
        gemm_work_ = w;
        gemm_bytes_ = backend_bytes - used;
    }

    const StationaryGeometry& geometry() const { return geometry_; }

    char broadcast_panel(const StationaryPanel& p, const TA* a, const TB* b)
    {
        const char op = keep_a ? tb_ : ta_;
        const TX* input;
        if constexpr (keep_a) input = b;
        else input = a;

        const auto& g = geometry_;
        const int coordinate = g.thin_k_rows ? h_->mypcol_ : h_->myprow_;
        if (input != nullptr && coordinate == p.input_owner)
            input += g.thin_k_rows ? std::size_t(p.input_offset) * p.view[DDLA_LLD_] : p.input_offset;

        const int* desc = p.view;
        char panel_op = op;
        if (g.thin_k_rows != g.k_rows) {
            // Align the thin panel's K blocks with those of the fixed input.
            pgeadd_impl::pgeadd_run<Backend, TX>(h_, op == 'C' ? 'C' : 'T', 'N',
                p.aligned[DDLA_M_], p.aligned[DDLA_N_],
                TX(1), input, 1, 1, p.view, TX(0), static_cast<const TX*>(nullptr), 1, 1, p.aligned,
                aligned_, 1, 1, p.aligned, add_in_, in_bytes_[0], add_in_host_, in_bytes_[1]);
            input = aligned_;
            desc = p.aligned;
            panel_op = op == 'N' ? 'T' : 'N';
        }

        pblas::broadcast_panel<Backend, TX>(h_, g.k_rows, desc[DDLA_M_], desc[DDLA_N_],
            input, 0, 0, desc, panel_);
        return panel_op;
    }

    void local_gemm(int width, char panel_op, const T& alpha, const TA* a, const TB* b)
    {
        const auto& g = geometry_;
        const int panel_ld = g.k_rows ? std::max(1, g.kloc) : width;
        if (g.floc > 0 && g.kloc > 0) {
            if constexpr (keep_a)
                local_gemm_run<Backend, T, TA, TB>(h_, ta_, panel_op, g.floc, width, g.kloc,
                    alpha, a, lda_, panel_, panel_ld, T(0), partial_, g.floc, gemm_work_, gemm_bytes_);
            else
                local_gemm_run<Backend, T, TA, TB>(h_, panel_op, tb_, width, g.floc, g.kloc,
                    alpha, panel_, panel_ld, b, ldb_, T(0), partial_, width, gemm_work_, gemm_bytes_);
        } else {
            DDLA_CHECK(ddlaMemset(h_, partial_, 0, std::size_t(g.floc) * width * sizeof(T)));
        }
    }

    void reduce_panel(const StationaryPanel& p)
    {
        const auto& g = geometry_;
        const auto scope = g.k_rows ? CommScope::Col : CommScope::Row;
        commReduceSum<Backend>(h_, scope, partial_, partial_, std::size_t(g.floc) * p.width, p.root);
    }

    void write_panel(const StationaryPanel& p, const T& beta, T* c)
    {
        const auto& g = geometry_;
        const T* result = partial_;
        const int* desc = p.result;
        char result_op = 'N';
        if (g.transpose_output) {
            // The fixed operand's transpose leaves the reduced slab on the
            // other process axis. PGEADD restores C's layout.
            const int coordinate = g.k_rows ? h_->myprow_ : h_->mypcol_;
            if (coordinate == p.root && g.floc > 0)
                blas_impl::geam_run<Backend>(h_, 'T', 'N',
                    keep_a ? p.width : g.floc, keep_a ? g.floc : p.width,
                    T(1), partial_, keep_a ? g.floc : p.width, T(0), static_cast<const T*>(nullptr), 1,
                    temporary_, p.temporary[DDLA_LLD_]);
            result = temporary_;
            desc = p.temporary;
            result_op = 'T';
        }

        // Every rank joins the update. Each C panel receives beta once.
        T* dest = c;
        if (dest != nullptr)
            dest += keep_a ? std::size_t(p.output_offset) * p.output[DDLA_LLD_] : p.output_offset;
        pgeadd_impl::pgeadd_run<Backend, T>(h_, result_op, 'N', p.cm, p.cn,
            T(1), result, 1, 1, desc, beta, dest, 1, 1, p.output,
            dest, 1, 1, p.output, add_out_, out_bytes_[0], add_out_host_, out_bytes_[1]);
    }
};

template <bool keep_a, DdlaBackend Backend, typename T, typename TA, typename TB>
void stationary_run_fixed(const DdlaHandle_t& h, char ta, char tb,
    int m, int n, int k, const T& alpha, const TA* a, const int* da,
    const TB* b, const int* db, const T& beta, T* c, const int* dc,
    void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes)
{
    // Mixed local GEMM owns an OpenMP team and needs the handle's thread budget.
    HostPanelThreads<Backend> panel_threads(h, std::is_same_v<T, TA> && std::is_same_v<T, TB>);
    StationaryGemm<keep_a, Backend, T, TA, TB> gemm(h, ta, tb, m, n, k, da, db, dc, beta != T(0),
        backend_work, backend_bytes, host_work, host_bytes);
    stationary_panels(h, keep_a, gemm.geometry(), m, n, k, da, db, dc, [&](const StationaryPanel& p) {
        const char panel_op = gemm.broadcast_panel(p, a, b);
        gemm.local_gemm(p.width, panel_op, alpha, a, b);
        gemm.reduce_panel(p);
        gemm.write_panel(p, beta, c);
    });
}

} // namespace

template <DdlaBackend Backend, typename T, typename TA, typename TB>
void stationary_run(const DdlaHandle_t& h, bool keep_a, char ta,char tb,
                    int m,int n,int k,const T& alpha,const TA* a,const int* da,
                    const TB* b,const int* db,const T& beta,T* c,const int* dc,
                    void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes)
{
    try {
        if (keep_a) stationary_run_fixed<true,Backend>(h,ta,tb,m,n,k,alpha,a,da,b,db,beta,c,dc,
                                                       backend_work,backend_bytes,host_work,host_bytes);
        else stationary_run_fixed<false,Backend>(h,ta,tb,m,n,k,alpha,a,da,b,db,beta,c,dc,
                                                 backend_work,backend_bytes,host_work,host_bytes);
    } catch (...) {
        // Retire queued host reads before the caller reuses or releases scratch.
        if (ddlaGetBackend(h) == DdlaBackend::GPU)
            try { (void)ddlaSynchronize(h); } catch (...) {}
        throw;
    }
}
#define INSTANTIATE_PGEMM_RUN(B, T, TA, TB) \
    template void pgemm_run<B,T,TA,TB>(const DdlaHandle_t&, \
        Algorithm, int, char, char, int, int, int, \
        const T&, const TA*, const int*, const TB*, const int*, \
        const T&, T*, const int*, void*, std::size_t, void*, std::size_t)
#define INSTANTIATE_PGEMM_RUN_BACKEND(B) \
    INSTANTIATE_PGEMM_RUN(B, float, float, float); \
    INSTANTIATE_PGEMM_RUN(B, double, double, double); \
    INSTANTIATE_PGEMM_RUN(B, std::complex<float>, std::complex<float>, std::complex<float>); \
    INSTANTIATE_PGEMM_RUN(B, std::complex<double>, std::complex<double>, std::complex<double>); \
    INSTANTIATE_PGEMM_RUN(B, std::complex<float>, float, std::complex<float>); \
    INSTANTIATE_PGEMM_RUN(B, std::complex<float>, std::complex<float>, float); \
    INSTANTIATE_PGEMM_RUN(B, std::complex<double>, double, std::complex<double>); \
    INSTANTIATE_PGEMM_RUN(B, std::complex<double>, std::complex<double>, double)
#define DDLA_INSTANTIATE_STATIONARY(B, T, TA, TB) \
    template void stationary_run<B,T,TA,TB>(const DdlaHandle_t&, bool, char, char, int, int, int, \
        const T&, const TA*, const int*, const TB*, const int*, const T&, T*, const int*, \
        void*, std::size_t, void*, std::size_t)
#define DDLA_INSTANTIATE_STATIONARY_BACKEND(B) \
    DDLA_INSTANTIATE_STATIONARY(B, float, float, float); \
    DDLA_INSTANTIATE_STATIONARY(B, double, double, double); \
    DDLA_INSTANTIATE_STATIONARY(B, std::complex<float>, std::complex<float>, std::complex<float>); \
    DDLA_INSTANTIATE_STATIONARY(B, std::complex<double>, std::complex<double>, std::complex<double>); \
    DDLA_INSTANTIATE_STATIONARY(B, std::complex<float>, float, std::complex<float>); \
    DDLA_INSTANTIATE_STATIONARY(B, std::complex<float>, std::complex<float>, float); \
    DDLA_INSTANTIATE_STATIONARY(B, std::complex<double>, double, std::complex<double>); \
    DDLA_INSTANTIATE_STATIONARY(B, std::complex<double>, std::complex<double>, double)

DDLA_FOR_EACH_BACKEND(INSTANTIATE_PGEMM_RUN_BACKEND)
DDLA_FOR_EACH_BACKEND(DDLA_INSTANTIATE_STATIONARY_BACKEND)

#undef DDLA_INSTANTIATE_STATIONARY_BACKEND
#undef DDLA_INSTANTIATE_STATIONARY
#undef INSTANTIATE_PGEMM_RUN_BACKEND
#undef INSTANTIATE_PGEMM_RUN

}} // namespace ddla::pgemm_impl
