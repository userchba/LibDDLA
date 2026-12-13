#include "helpers.h"
#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include "ddla_desc.h"
#include "ddla_stream.h"
#include "comm_traits.h"
#include "ptrtrm_impl.h"
#include "BLAS/blas_impl.h"
#include "BLAS/gemmt_impl.h"
#include "require_backend.h"
#include "check_agree.h"
#include "plan_util.h"
#include "pgeadd_impl.h"
#include "pblas_workspace.h"
#include "instantiate.h"
#include <algorithm>
#include <cassert>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <stdexcept>
#include <vector>

namespace ddla {
namespace {

// Element counts of the broadcast panels of A / B (whole block rows/columns
// of nb x nb blocks).
std::size_t pack_a_count(int nrows,int nb) { return std::size_t(std::max(nrows,1))*nb*nb; }
std::size_t pack_b_count(int ncols,int nb) { return std::size_t(std::max(ncols,1))*nb*nb; }

// All triangular updates use the same staged pointer lists: count triples
// in the host lists ha / hb / hc, uploaded to stageA / stageB / stageC. Copies
// and GEMMs are ordered on the handle's queue before the next batch reuses
// the device lists; the host lists are pageable, so the uploads have read
// them when ddlaMemcpy returns and the next batch refills them right away.
template <DdlaBackend Backend, typename T>
void flush_batch(const DdlaHandle_t& h, const T** ha, const T** hb, T** hc, std::size_t& count,
                 const T** stageA, const T** stageB, T** stageC,
                 const T& alpha, int m, int n, int k, const T& beta,
                 int lda, int ldb, int ldc)
{
    try {
        if (count==0) return;
        DDLA_CHECK(ddlaMemcpy(h,stageA,ha,count*sizeof(const T*)));
        DDLA_CHECK(ddlaMemcpy(h,stageB,hb,count*sizeof(const T*)));
        DDLA_CHECK(ddlaMemcpy(h,stageC,hc,count*sizeof(T*)));
        blas_impl::gemmBatched_run<Backend,T>(h,'N','N',m,n,k,alpha,
            static_cast<const T* const*>(stageA),lda,
            static_cast<const T* const*>(stageB),ldb,beta,
            static_cast<T* const*>(stageC),ldc,static_cast<int>(count));
        count=0;
    } catch (...) {
        // Retire queued host reads before the caller reuses or releases scratch.
        if (ddlaGetBackend(h) == DdlaBackend::GPU)
            try { (void)ddlaSynchronize(h); } catch (...) {}
        throw;
    }
}

// Used only for the zero-product path. Zero fills do not load old C, and a
// matching-triangle update never touches the opposite triangle or padding.
template <DdlaBackend Backend, typename T>
void scale_output(const DdlaHandle_t& h, char ua, char ub, int n,
                  const T& beta, T* C, const int* dc)
{
    if (n==0 || beta==T(1)) return;
    const int nb=dc[DDLA_MB_],r=h->myprow_,c=h->mypcol_,pr=h->nprows_,pc=h->npcols_;
    const int rs=dc[DDLA_RSRC_],cs=dc[DDLA_CSRC_],ldc=dc[DDLA_LLD_];
    const int rows=num_loc(n,nb,r,rs,pr),cols=num_loc(n,nb,c,cs,pc);
    for (int j=0;j<cols;++j) {
        const int global_j=indxl2g(j,nb,c,cs,pc);
        const int first=ua==ub && ua=='L' ? num_loc(global_j,nb,r,rs,pr) : 0;
        const int end=ua==ub && ua=='U' ? num_loc(global_j+1,nb,r,rs,pr) : rows;
        if (end<=first) continue;
        T* out=C+first+std::size_t(j)*ldc;
        if (beta==T(0)) DDLA_CHECK(ddlaMemset(h,out,0,std::size_t(end-first)*sizeof(T)));
        else blas_impl::geam_run<Backend,T>(h,'N','N',end-first,1,beta,out,ldc,T(0),
                             static_cast<const T*>(nullptr),1,out,ldc);
    }
}

template <typename T>
void ptrtrm_base_workspace_size(const DdlaHandle_t& handle, int n,
                           const int* descA, const int* descB, const int* descC,
                           std::size_t* backend_bytes, std::size_t* host_bytes)
{
    *backend_bytes = *host_bytes = 0;
    if (n == 0) return;
    const int pr=handle->nprows_,pc=handle->npcols_,r=handle->myprow_,c=handle->mypcol_;
    const int nb=descA[DDLA_MB_],rs=descA[DDLA_RSRC_],cs=descA[DDLA_CSRC_];
    const int lldA=descA[DDLA_LLD_],lldB=descB[DDLA_LLD_],lldC=descC[DDLA_LLD_];
    const int K=n>0?(n-1)/nb+1:0;
    const int shiftR=(r-rs+pr)%pr,shiftC=(c-cs+pc)%pc;
    const int nrows=shiftR<K?(K-1-shiftR)/pr+1:0;
    const int ncols=shiftC<K?(K-1-shiftC)/pc+1:0;
    const std::size_t maxbatch=std::size_t(nrows)*ncols+1;

    std::size_t local_bytes = 0;
    blas_impl::trtrm_workspace_size<T>(handle, nb, &local_bytes);
    *backend_bytes = detail::padded_bytes<T>(pack_a_count(nrows,nb)) + detail::padded_bytes<T>(pack_b_count(ncols,nb))
                   + 2 * detail::padded_bytes<const T*>(maxbatch) + detail::padded_bytes<T*>(maxbatch)
                   + local_bytes;
    *host_bytes = 2 * detail::padded_bytes<const T*>(maxbatch) + detail::padded_bytes<T*>(maxbatch)
                + detail::padded_bytes<std::size_t>(std::size_t(nrows))
                + detail::padded_bytes<std::size_t>(std::size_t(ncols));
}

#if DDLA_HAS_GPU
// A four-column process row can broadcast in two rounds. The root
// seeds one peer, then both send to the other pair. XOR rotates the tree
// with the root, including when the descriptor has a nonzero source.
template <typename T>
void broadcast_row_pair(const DdlaHandle_t& h, T* panel, std::size_t count,
                        int root, bool adjacent_first, void* queue)
{
    const int col = h->mypcol_;
    const int first = adjacent_first ? 1 : 2;
    const int second = adjacent_first ? 2 : 1;
    const int relative = col ^ root;
    auto exchange = [&](int bit) {
        if (relative & bit)
            commRecv<DdlaBackend::GPU>(h,CommScope::Row,panel,count,col^bit,queue);
        else
            commSend<DdlaBackend::GPU>(h,CommScope::Row,panel,count,col^bit,queue);
    };
    if (!(relative & second)) exchange(first);
    exchange(second);
}

constexpr std::size_t gather_limit = 64u << 20;

// On gfx906, UCX RDMA reads from compact, non-page-aligned device
// offsets can fail on a partial panel. Align both ends of the pipeline.
constexpr std::size_t mpi_page = 4096;

struct PanelPlan {
    std::size_t bytes;
    bool gather, overlap;
    std::size_t alignment;

    std::size_t slot(std::size_t bytes) const {
        return (bytes+alignment-1)/alignment*alignment;
    }
};

// Only the allocation depends on local ownership. The schedule, including
// the choice to overlap, must agree even on ranks with empty panels.
// The workspace query has no uplo arguments, so cover both product types.
template <typename T>
PanelPlan panel_plan(const DdlaHandle_t& h, int n, int nb, int rows, int cols)
{
    const int pr = h->nprows_, pc = h->npcols_;
    const int blocks = n ? (n-1)/nb + 1 : 0;
    const auto single = detail::padded_bytes<T>(std::size_t(rows)*nb)
                      + detail::padded_bytes<T>(std::size_t(cols)*nb);
    PanelPlan plan{single,false,false,1};
    if (pr != 2 || (pc != 2 && pc != 4) || blocks < pc) return plan;
#if defined(DDLA_USE_CUDA) && defined(DDLA_USE_CCL)
    if (h->communication() == DdlaCommunication::CCL) {
        // A single four-owner cycle cannot amortize its extra scratch
        // allocation and padding. Keep the protected single broadcasts.
        if (pc == 4 && blocks < 2*pc) return plan;
        plan.gather = true;
        plan.bytes = std::max(single,std::min(gather_limit,single*pc));
    }
#endif
    const bool multi_hip = h->all_hip_gfx906 && h->node_ranks < h->nprocs;
    if (pc == 4 && (plan.gather || multi_hip)) {
        // Consecutive centre-out indices sum to blocks-1 or blocks-2.
        // Two prefixes (or suffixes) therefore span at most blocks+2
        // tiles in total. Rounding each up for P owners gives at most
        // floor((blocks+2+2*(P-1))/P) = blocks/P+2 tiles per owner.
        const auto tiles = std::size_t(blocks/pr) + blocks/pc + 4;
        const auto pair = detail::padded_bytes<T>(tiles*nb*nb);
        if (multi_hip || pair <= gather_limit) {
            plan.overlap = true;
            // Four independently rounded slots need at most three
            // extra pages beyond their rounded combined size.
            if (h->communication() == DdlaCommunication::MPI &&
                (n%nb || (std::size_t(nb)*nb*sizeof(T))%mpi_page))
                plan.alignment = mpi_page;
            const auto padding = plan.alignment == 1 ? 0 : 3*mpi_page;
            plan.bytes = std::max(plan.bytes,plan.slot(pair)+padding);
        }
    }
    return plan;
}

template <typename T>
struct DevicePanel {
    int w, ar, ac, i, j, di, dj, first, left, m, p;
    T *a, *b;
    std::size_t a_size() const { return std::size_t(m)*w; }
    std::size_t b_size() const { return std::size_t(p)*w; }
};

// NN panels are contiguous rectangles in local block-cyclic storage.
template <typename T>
void device_panels(const DdlaHandle_t& h, char ua, char ub, int n,
    const T& alpha, const T* A, const int* da, const T* B, const int* db,
    const T& beta, T* C, const int* dc, void* work, std::size_t bytes)
{
    constexpr auto gpu = DdlaBackend::GPU;
    const int nb = dc[DDLA_MB_], rs = dc[DDLA_RSRC_], cs = dc[DDLA_CSRC_];
    const int r = h->myprow_, c = h->mypcol_, pr = h->nprows_, pc = h->npcols_;
    const int lda = da[DDLA_LLD_], ldb = db[DDLA_LLD_], ldc = dc[DDLA_LLD_];
    auto rows = [&](int i) { return num_loc(i,nb,r,rs,pr); };
    auto cols = [&](int j) { return num_loc(j,nb,c,cs,pc); };
    const int mloc = rows(n), nloc = cols(n);
    // The multi-node predicate is uniform even with uneven node sizes.
    // With contiguous placement on two nodes, column-major MPI can use
    // two concurrent cross-node sends. RCCL seeds the other pair first.
    const bool multi = h->node_ranks < h->nprocs;
    const bool tuned_mpi = multi && h->all_hip_gfx906 &&
        h->communication() == DdlaCommunication::MPI && pr > 1 && pc > 1;
    const bool column_major = h->major == 'C';
    const auto plan = panel_plan<T>(h,n,nb,mloc,nloc);
    assert(plan.bytes <= bytes);
    const bool same = ua == ub;
    const bool pair_rows = multi && h->all_hip_gfx906 && pr == 2 && pc == 4 &&
        (column_major || h->communication() == DdlaCommunication::CCL || (same && plan.overlap));
    const bool b_first = tuned_mpi && !column_major;
    T* const base = static_cast<T*>(work);
    const int blocks = 1 + (n-1)/nb;
    // Between exchanges, the previous updates and the next packs share a
    // stream and one agreement. Drain queued work even on a local throw.
    // Transport failures are outside this protocol.
    std::exception_ptr failure;
    auto local = [&](auto&& operation) {
        if (failure) return;
        try { operation(); }
        catch (...) { failure = std::current_exception(); }
    };
    auto finish_local = [&] {
        const auto status = ddlaSynchronize(h);
        local([&] { DDLA_CHECK(status); });
        detail::agree_failure(h,failure,"ptrtrm device panel");
    };
    // Mixed products start with the widest rectangle. For matching
    // triangles on gfx906 MPI, start with all process rows (C) or all
    // process columns (R) active to overlap first-use communication.
    const bool reverse = same ? tuned_mpi && ua == (column_major ? 'U' : 'L')
                              : ua == 'U';
    auto describe = [&](int index) {
        const int k = index*nb;
        const int w = std::min(nb,n-k);
        const int ar = indxg2p(k,nb,rs,pr), ac = indxg2p(k,nb,cs,pc);
        const int i = rows(k), j = cols(k);
        const int di = r == ar ? w : 0, dj = c == ac ? w : 0;
        const int first = ua == 'U' ? 0 : i, left = ub == 'U' ? j : 0;
        const int m = ua == 'U' ? i+di : mloc-i;
        const int p = ub == 'U' ? nloc-j : j+dj;
        return DevicePanel<T>{w,ar,ac,i,j,di,dj,first,left,m,p,nullptr,nullptr};
    };
    auto pack = [&](const DevicePanel<T>& panel, std::size_t a_capacity, std::size_t b_capacity) {
        const auto& [w,ar,ac,i,j,di,dj,first,left,m,p,a,b] = panel;
        // Zero the unused suffix of each equal-sized gather slot.
        if (c == ac && a_capacity > panel.a_size())
            DDLA_CHECK(ddlaMemset(h,a+panel.a_size(),0,(a_capacity-panel.a_size())*sizeof(T)));
        if (r == ar && b_capacity > panel.b_size())
            DDLA_CHECK(ddlaMemset(h,b+panel.b_size(),0,(b_capacity-panel.b_size())*sizeof(T)));
        if (c == ac && m > 0) {
            DDLA_CHECK(ddlaMemcpy2D(h,a,std::size_t(m)*sizeof(T),
                A+first+std::size_t(j)*lda,std::size_t(lda)*sizeof(T),std::size_t(m)*sizeof(T),w));
            if (r == ar) DDLA_CHECK(ddlaMemsetTri(h,ua=='U'?'L':'U',w,w,a+(i-first),m,0,false));
        }
        if (r == ar && p > 0) {
            DDLA_CHECK(ddlaMemcpy2D(h,b,std::size_t(w)*sizeof(T),
                B+i+std::size_t(left)*ldb,std::size_t(ldb)*sizeof(T),std::size_t(w)*sizeof(T),p));
            if (c == ac) DDLA_CHECK(ddlaMemsetTri(h,ub=='U'?'L':'U',w,w,b+std::size_t(j-left)*w,w,0,false));
        }
    };
    auto apply = [&](const DevicePanel<T>& panel, int step, bool descending) {
        const auto& [w,ar,ac,i,j,di,dj,first,left,m,p,a,b] = panel;
        if (m == 0 || p == 0) return;
        T* const out = C+first+std::size_t(left)*ldc;
        auto update = [&](int x,int y,int nr,int nc,T scale) {
            if (nr && nc) blas_impl::gemm_run<gpu,T>(h,'N','N',nr,nc,panel.w,alpha,
                panel.a+x,panel.m,panel.b+std::size_t(y)*panel.w,panel.w,scale,out+x+std::size_t(y)*ldc,ldc);
        };
        // The first rectangle and each newly reached strip get beta once.
        // Subsequent contributions to the interior only accumulate.
        const T scale = step == 0 ? beta : T(1);
        if (!same) {
            update(0,0,m,p,scale);
            return;
        }
        if (descending && ua == 'L') {
            update(di,0,m-di,p,scale);
            update(0,0,di,p-dj,beta);
        } else if (descending) {
            update(0,dj,m,p-dj,scale);
            update(0,0,m-di,dj,beta);
        } else if (ua == 'U') {
            update(0,0,m-di,p,scale);
            update(m-di,dj,di,p-dj,beta);
        } else {
            update(0,0,m,p-dj,scale);
            update(di,p-dj,m-di,dj,beta);
        }
        if (di && dj) blas_impl::trtrm_run<gpu,T>(h,ua,'N',ub,'N',w,alpha,
            a+(i-first),m,b+std::size_t(j-left)*w,w,beta,C+i+std::size_t(j)*ldc,ldc,nullptr,0);
    };

    auto broadcast = [&](const DevicePanel<T>& panel, int step, void* queue) {
        const auto na = panel.a_size(), nb_data = panel.b_size();
        if (na && pair_rows) {
            broadcast_row_pair(h,panel.a,na,panel.ac,tuned_mpi && column_major,queue);
        } else if (na) {
            // Avoid an extra UCX rendezvous for the narrow first UL tail.
            const bool short_tail = b_first && pr == 2 && pc == 4 && !same &&
                                    step == 0 && panel.w < nb && na <= 65536/sizeof(T);
            const auto chunk = short_tail ? 4096/sizeof(T) : na;
            for (std::size_t pos = 0; pos < na; pos += chunk)
                commBcast<gpu>(h,CommScope::Row,panel.a+pos,std::min(chunk,na-pos),panel.ac,queue);
        }
        if (nb_data) commBcast<gpu>(h,CommScope::Col,panel.b,nb_data,panel.ar,queue);
    };

    if (same && plan.overlap) {
        // Grow a contiguous interval from the middle. Alternating ends
        // keeps adjacent panels complementary, including on shifted grids.
        // The compute stream reads k-1 before reusing k-1's space for k+1.
        const int middle = blocks/2 + blocks%2;
        const bool mpi = h->communication() == DdlaCommunication::MPI;
        void* queue = h->stream_data;
        auto drain_data = [&] {
            const auto status = detail::synchronize_on(h,queue);
            local([&] { DDLA_CHECK(status); });
        };
        DevicePanel<T> previous{};
        for (int step = 0; step < blocks; ++step) {
            const bool down = step%2 == 0;
            auto panel = describe(down ? middle-1-step/2 : middle+step/2);
            auto slot = [&](std::size_t count) { return plan.slot(count*sizeof(T))/sizeof(T); };
            const auto na = slot(panel.a_size()), nb_data = slot(panel.b_size());
            assert(na+nb_data+slot(previous.a_size())+slot(previous.b_size()) <= plan.bytes/sizeof(T));
            T* start = down ? base : base + plan.bytes/sizeof(T) - na - nb_data;
            panel.a = start + (b_first ? nb_data : 0);
            panel.b = start + (b_first ? 0 : na);
            local([&] { pack(panel,panel.a_size(),panel.b_size()); });
            if (!mpi && step) drain_data();
            finish_local();

            // Both inputs are ready and agreed. MPI blocks the host, so
            // enqueue the independent prior update first. Even if it
            // throws, finish this agreed exchange before reporting it.
            auto update_previous = [&] {
                if (step) local([&] { apply(previous,step-1,!down); });
            };
            if (mpi) update_previous();
            try { broadcast(panel,step,queue); }
            catch (...) {
                (void)detail::synchronize_on(h,queue);
                (void)ddlaSynchronize(h);
                throw;
            }
            if (!mpi) update_previous();
            previous = panel;
        }
        if (!mpi) drain_data();
        local([&] { apply(previous,blocks-1,blocks%2 != 0); });
        finish_local();
        return;
    }

    for (int step = 0; step < blocks;) {
        // Test this cycle's active triangular ranges, not a full rectangle
        // for every cycle. Each range starts on a block boundary, so its
        // first owner gives a source-independent maximum on the whole grid.
        bool gather = plan.gather && blocks-step >= pc;
        if (gather) {
            const int first = reverse ? blocks-step-pc : step;
            const int begin = first*nb;
            const int end = first+pc == blocks ? n : (first+pc)*nb;
            const std::size_t amax = num_loc(ua == 'U' ? end : n-begin,nb,0,0,pr);
            const std::size_t bmax = num_loc(ub == 'L' ? end : n-begin,nb,0,0,pc);
            gather = amax + bmax <= gather_limit / sizeof(T) / nb / pc;
        }
        const int count = gather ? pc : 1;
        DevicePanel<T> panels[4];
        std::size_t na = 0, nb_pair[2] = {};
        for (int t = 0; t < count; ++t) {
            auto& panel = panels[t];
            panel = describe(reverse ? blocks-1-step-t : step+t);
            na = std::max(na,panel.a_size());
            nb_pair[t/2] = std::max(nb_pair[t/2],panel.b_size());
        }
        // Compact the two B pairs independently. A cycle has one A
        // panel per column and one B panel per row in each pair.
        assert(count*na + (gather ? 2 : 1)*(nb_pair[0]+nb_pair[1]) <= plan.bytes/sizeof(T));
        T* const a_base = na ? base + (b_first ? nb_pair[0] : 0) : nullptr;
        T* const b_base = nb_pair[0] || nb_pair[1] ? base + (b_first ? 0 : count*na) : nullptr;
        local([&] {
            for (int t = 0; t < count; ++t) {
                auto& panel = panels[t];
                if (na) panel.a = a_base + (gather ? panel.ac*na : 0);
                if (nb_pair[t/2]) panel.b = b_base + (gather ? (t/2)*2*nb_pair[0] + panel.ar*nb_pair[t/2] : 0);
                pack(panel,na,nb_pair[t/2]);
            }
        });
        finish_local();
        if (gather) {
            if (na) commAllGather<gpu>(h,CommScope::Row,a_base+c*na,a_base,na);
            for (int pair = 0; pair < count/2; ++pair) {
                const auto size = nb_pair[pair];
                if (!size) continue;
                T* slot = b_base + pair*2*nb_pair[0];
                commAllGather<gpu>(h,CommScope::Col,slot+r*size,slot,size);
            }
        } else {
            broadcast(panels[0],step,h->stream);
        }
        local([&] {
            for (int t = 0; t < count; ++t) apply(panels[t],step+t,reverse);
        });
        step += count;
    }
    finish_local();
}
#endif

// One k sweep for all four effective triangle pairs and N/T/C operands.
// Transpose is selected once by ptrtrm_run. The false specialization contains
// no pgeadd calls, descriptors, extra workspace query or transposed-panel views.
// Matching triangles retain the row/column/corner schedule; mixed triangles
// retain the prefix/prefix or suffix/suffix batches and their first-write beta.
template <bool UpperA, bool UpperB, bool Transpose, DdlaBackend Backend, typename T>
void ptrtrm_sweep(const DdlaHandle_t& handle, char ta, char tb, int n,
    const int* descA, const int* descB, const int* descC,
    const T& alpha, const T* A, const T* B, const T& beta, T* C,
    void* backend_work, std::size_t backend_bytes, void* host_work, std::size_t host_bytes)
{
    const int pr=handle->nprows_,pc=handle->npcols_,r=handle->myprow_,c=handle->mypcol_;
    const int nb=descA[DDLA_MB_],rs=descA[DDLA_RSRC_],cs=descA[DDLA_CSRC_];
    const int lldA=descA[DDLA_LLD_],lldB=descB[DDLA_LLD_],lldC=descC[DDLA_LLD_];
    const int K=(n-1)/nb+1;
    const int shiftR=(r-rs+pr)%pr,shiftC=(c-cs+pc)%pc;
    const int nrows=shiftR<K?(K-1-shiftR)/pr+1:0,ncols=shiftC<K?(K-1-shiftC)/pc+1:0;
    const std::size_t maxbatch=std::size_t(nrows)*ncols+1;
    auto width=[&](int g){return std::min(nb,n-g*nb);};
    std::size_t base_bytes=backend_bytes,base_host_bytes=host_bytes;
    if constexpr (Transpose)
        ptrtrm_base_workspace_size<T>(handle,n,descA,descB,descC,&base_bytes,&base_host_bytes);
    char* w=static_cast<char*>(backend_work);char* hw=static_cast<char*>(host_work);
    T* const packA=detail::take<T>(w,pack_a_count(nrows,nb));
    T* const packB=detail::take<T>(w,pack_b_count(ncols,nb));
    DDLA_CHECK(ddlaMemset(handle,packA,0,sizeof(T)));
    DDLA_CHECK(ddlaMemset(handle,packB,0,sizeof(T)));
    const T** const stageA=detail::take<const T*>(w,maxbatch);
    const T** const stageB=detail::take<const T*>(w,maxbatch);
    T** const stageC=detail::take<T*>(w,maxbatch);
    const T** const ha=detail::take<const T*>(hw,maxbatch);
    const T** const hb=detail::take<const T*>(hw,maxbatch);
    T** const hc=detail::take<T*>(hw,maxbatch);
    std::size_t* const offsA=detail::take<std::size_t>(hw,std::size_t(nrows));
    std::size_t* const offsB=detail::take<std::size_t>(hw,std::size_t(ncols));
    const std::size_t used=std::size_t(w-static_cast<char*>(backend_work));
    assert(used<=base_bytes);
    assert(std::size_t(hw-static_cast<char*>(host_work))<=base_host_bytes);
    void* const local=w;const std::size_t local_bytes=base_bytes-used;
    std::size_t staged=0;
    auto push=[&](const T* a,const T* b,T* out){
        assert(staged<maxbatch);ha[staged]=a;hb[staged]=b;hc[staged]=out;++staged;
    };
    auto flush=[&](int m,int nn,int k,const T& bta,int lda,int ldb,int ldc){
        flush_batch<Backend,T>(handle,ha,hb,hc,staged,stageA,stageB,stageC,alpha,m,nn,k,bta,lda,ldb,ldc);
    };
    const T one=T(1);
    for(int k=0;k<K;++k) {
        const int wk=width(k),k0=k*nb;
        const int ar=indxg2p(k0,nb,rs,pr),ac=indxg2p(k0,nb,cs,pc);
        std::size_t countA=0,countB=0;
        int panel_lda_a=wk;
        if constexpr (Transpose) {
            // pgeadd also moves blocks to their owners in op(A)/op(B).
            // A is a column-major local slab; B has the same layout as NN.
            const int fa=UpperA?0:k0,ma=UpperA?k0+wk:n-k0;
            const int fb=UpperB?k0:0,cols_b=UpperB?n-k0:k0+wk;
            int ap[DDLA_DLEN_],bp[DDLA_DLEN_];
            pblas::describe(ap,handle,ma,wk,nb,nb,indxg2p(fa,nb,rs,pr),ac);
            pblas::describe(bp,handle,wk,cols_b,nb,nb,ar,indxg2p(fb,nb,cs,pc),wk);
            void* add=static_cast<char*>(backend_work)+base_bytes;
            void* add_host=static_cast<char*>(host_work)+base_host_bytes;
            pgeadd_impl::pgeadd_run<Backend,T>(handle,ta,'N',ma,wk,T(1),A,
                (ta=='N'?fa:k0)+1,(ta=='N'?k0:fa)+1,descA,T(0),nullptr,1,1,ap,
                packA,1,1,ap,add,backend_bytes-base_bytes,add_host,host_bytes-base_host_bytes);
            pgeadd_impl::pgeadd_run<Backend,T>(handle,tb,'N',wk,cols_b,T(1),B,
                (tb=='N'?k0:fb)+1,(tb=='N'?fb:k0)+1,descB,T(0),nullptr,1,1,bp,
                packB,1,1,bp,add,backend_bytes-base_bytes,add_host,host_bytes-base_host_bytes);
            panel_lda_a=ap[DDLA_LLD_];
            for(int t=0;t<nrows;++t) {
                const int i=shiftR+t*pr;
                offsA[t]=(UpperA?i<=k:i>=k)?num_loc(i*nb-fa,nb,r,ap[DDLA_RSRC_],pr):0;
            }
            for(int t=0;t<ncols;++t) {
                const int j=shiftC+t*pc;
                offsB[t]=(UpperB?j>=k:j<=k)?std::size_t(wk)*num_loc(j*nb-fb,nb,c,bp[DDLA_CSRC_],pc):0;
            }
            if(r==ar && c==ac) {
                DDLA_CHECK(ddlaMemsetTri(handle, UpperA ? 'L' : 'U', wk, wk, packA+offsA[(k-shiftR)/pr], panel_lda_a, 0, false));
                DDLA_CHECK(ddlaMemsetTri(handle, UpperB ? 'L' : 'U', wk, wk, packB+offsB[(k-shiftC)/pc], wk, 0, false));
            }
            countA=std::size_t(num_loc(ma,nb,r,ap[DDLA_RSRC_],pr))*wk;
            countB=std::size_t(num_loc(cols_b,nb,c,bp[DDLA_CSRC_],pc))*wk;
        } else {
            // Preserve direct block copies and the unused-A-panel skip in NN.
            const bool need_packA=UpperA!=UpperB || (UpperA?k<K-1:k>0);
            if(need_packA) for(int t=0;t<nrows;++t) {
                const int i=shiftR+t*pr;offsA[t]=countA;
                if(UpperA?i<=k:i>=k) countA+=std::size_t(width(i))*wk;
            }
            for(int t=0;t<ncols;++t) {
                const int j=shiftC+t*pc;offsB[t]=countB;
                if(UpperB?j>=k:j<=k) countB+=std::size_t(wk)*width(j);
            }
            if(c==ac && need_packA) {
                const int qk=(k-shiftC)/pc;
                for(int t=0;t<nrows;++t) {
                    const int i=shiftR+t*pr;
                    if(!(UpperA?i<=k:i>=k)) continue;
                    T* out=packA+offsA[t];
                    DDLA_CHECK(ddlaMemcpy2D(handle,out,std::size_t(width(i))*sizeof(T),
                        A+std::size_t(t)*nb+std::size_t(qk)*nb*lldA,std::size_t(lldA)*sizeof(T),
                        std::size_t(width(i))*sizeof(T),wk));
                    if(i==k) DDLA_CHECK(ddlaMemsetTri(handle, UpperA ? 'L' : 'U', wk, wk, out, wk, 0, false));
                }
            }
            if(r==ar) {
                const int pk=(k-shiftR)/pr;
                for(int t=0;t<ncols;++t) {
                    const int j=shiftC+t*pc;
                    if(!(UpperB?j>=k:j<=k)) continue;
                    T* out=packB+offsB[t];
                    DDLA_CHECK(ddlaMemcpy2D(handle,out,std::size_t(wk)*sizeof(T),
                        B+std::size_t(pk)*nb+std::size_t(t)*nb*lldB,std::size_t(lldB)*sizeof(T),
                        std::size_t(wk)*sizeof(T),width(j)));
                    if(j==k) DDLA_CHECK(ddlaMemsetTri(handle, UpperB ? 'L' : 'U', wk, wk, out, wk, 0, false));
                }
            }
        }
        commBcast<Backend>(handle,CommScope::Row,packA,countA?countA:1,ac);
        commBcast<Backend>(handle,CommScope::Col,packB,countB?countB:1,ar);
        auto packed_lda_a=[&](int block_rows){if constexpr(Transpose)return panel_lda_a;else return block_rows;};
        if constexpr (UpperA==UpperB) {
            if(r==ar && c==ac) {
                const std::size_t p=std::size_t((k-shiftR)/pr)*nb,q=std::size_t((k-shiftC)/pc)*nb;
                const T* akk;const T* bkk;int lda,ldb;
                if constexpr(Transpose) {
                    akk=packA+offsA[(k-shiftR)/pr];bkk=packB+offsB[(k-shiftC)/pc];lda=panel_lda_a;ldb=wk;
                } else {akk=A+p+q*lldA;bkk=B+p+q*lldB;lda=lldA;ldb=lldB;}
                blas_impl::trtrm_run<Backend,T>(handle,UpperA?'U':'L','N',UpperB?'U':'L','N',wk,alpha,
                    akk,lda,bkk,ldb,beta,C+p+q*lldC,lldC,local,local_bytes);
            }
            auto row_b=[&](int t,std::size_t pk){
                if constexpr(Transpose)return packB+offsB[t];else return B+pk+std::size_t(t)*nb*lldB;
            };
            auto column_a=[&](int t,std::size_t qk){
                if constexpr(Transpose)return packA+offsA[t];else return A+std::size_t(t)*nb+qk*lldA;
            };
            // Row hook: block row k of C, first write (upper) / last write (lower).
            if (r == ar && ncols > 0 && (UpperA ? k < K-1 : k > 0)) {
                const std::size_t pk = std::size_t((k - shiftR) / pr) * nb;
                const T* akk = packA + offsA[(k - shiftR) / pr];
                const T bta = UpperA ? beta : one;
                for (int pass = 0; pass < 2; ++pass) {
                    for (int t = 0; t < ncols; ++t) {
                        const int j = shiftC + t * pc;
                        if (!(UpperA ? j > k : j < k)) continue;
                        if ((j == K - 1) != (pass == 1)) continue;
                        push(akk, row_b(t,pk), C + pk + std::size_t(t) * nb * lldC);
                    }
                    flush(wk, pass == 1 ? width(K - 1) : nb, wk,
                          bta, packed_lda_a(wk), Transpose ? wk : lldB, lldC);
                }
            }

            // Column hook: block column k of C, last write (upper) / first write (lower).
            if (c == ac && nrows > 0) {
                const std::size_t qk = std::size_t((k - shiftC) / pc) * nb;
                const T* bkk = packB + offsB[(k - shiftC) / pc];
                const T bta = UpperA ? one : beta;
                for (int pass = 0; pass < 2; ++pass) {
                    for (int t = 0; t < nrows; ++t) {
                        const int i = shiftR + t * pr;
                        if (!(UpperA ? i < k : i > k)) continue;
                        if ((i == K - 1) != (pass == 1)) continue;
                        push(column_a(t,qk), bkk, C + std::size_t(t) * nb + qk * lldC);
                    }
                    flush(pass == 1 ? width(K - 1) : nb, wk, wk,
                          bta, Transpose ? panel_lda_a : lldA, wk, lldC);
                }
            }

            // Off-diagonal corner: strictly inside the triangle interval of both
            // indices, so only the outer side can meet the partial last block.
            if (nrows > 0 && ncols > 0) {
                for (int pass = 0; pass < 2; ++pass) {
                    for (int t = 0; t < nrows; ++t) {
                        const int i = shiftR + t * pr;
                        if (!(UpperA ? i < k : i > k)) continue;
                        if ((i == K - 1) != (!UpperA && pass == 1)) continue;
                        for (int s = 0; s < ncols; ++s) {
                            const int j = shiftC + s * pc;
                            if (!(UpperA ? j > k : j < k)) continue;
                            if ((j == K - 1) != (UpperA && pass == 1)) continue;
                            push(packA + offsA[t], packB + offsB[s],
                                 C + std::size_t(t) * nb + std::size_t(s) * nb * lldC);
                        }
                    }
                    flush(UpperA ? nb : (pass == 1 ? width(K - 1) : nb),
                          UpperA ? (pass == 1 ? width(K - 1) : nb) : nb,
                          wk, one,
                          packed_lda_a(!UpperA && pass == 1 ? width(K - 1) : wk), wk, lldC);
                }
            }

        } else {
            // Full and partial last blocks must have separate lda/m/n values.
            // When beta==1, old and newly reached tiles can share one batch.
            const int passes=UpperA && beta!=T(1) ? 2 : 1;
            for (int tail_i=0;tail_i<2;++tail_i) for (int tail_j=0;tail_j<2;++tail_j) {
                const int mi=tail_i ? width(K-1) : nb,nj=tail_j ? width(K-1) : nb;
                for (int pass=0;pass<passes;++pass) {
                    for (int t=0;t<nrows;++t) {
                        const int i=shiftR+t*pr;
                        if (!(UpperA ? i<=k : i>=k) || ((i==K-1)!=(tail_i==1))) continue;
                        for (int s=0;s<ncols;++s) {
                            const int j=shiftC+s*pc;
                            if (!(UpperA ? j<=k : j>=k) || ((j==K-1)!=(tail_j==1))) continue;
                            const bool first=UpperA ? k==std::max(i,j) : k==0;
                            if (passes==2 && first!=(pass==1)) continue;
                            assert(staged<maxbatch);
                            ha[staged]=packA+offsA[t];
                            hb[staged]=packB+offsB[s];
                            hc[staged]=C+std::size_t(t)*nb+std::size_t(s)*nb*lldC;
                            ++staged;
                        }
                    }
                    const T bta=UpperA ? (passes==2 && pass==1 ? beta : T(1)) : (k==0 ? beta : T(1));
                    flush_batch<Backend,T>(handle,ha,hb,hc,staged,stageA,stageB,stageC,alpha,mi,nj,wk,bta,packed_lda_a(mi),wk,lldC);
                }
            }

        }
    }
}

template <bool Transpose,DdlaBackend Backend,typename T>
void dispatch_sweep(const DdlaHandle_t& h,char ua,char ub,char ta,char tb,int n,
    const int* da,const int* db,const int* dc,const T& alpha,const T* A,const T* B,
    const T& beta,T* C,void* w,std::size_t bytes,void* hw,std::size_t host_bytes)
{
    if(ua=='U') {
        if(ub=='U') ptrtrm_sweep<true,true,Transpose,Backend,T>(h,ta,tb,n,da,db,dc,alpha,A,B,beta,C,w,bytes,hw,host_bytes);
        else ptrtrm_sweep<true,false,Transpose,Backend,T>(h,ta,tb,n,da,db,dc,alpha,A,B,beta,C,w,bytes,hw,host_bytes);
    } else {
        if(ub=='U') ptrtrm_sweep<false,true,Transpose,Backend,T>(h,ta,tb,n,da,db,dc,alpha,A,B,beta,C,w,bytes,hw,host_bytes);
        else ptrtrm_sweep<false,false,Transpose,Backend,T>(h,ta,tb,n,da,db,dc,alpha,A,B,beta,C,w,bytes,hw,host_bytes);
    }
}

} // namespace

namespace ptrtrm_impl {

// Phase 1: validate the stored triangles, operations and distributed layout.

template <DdlaBackend Backend, typename T>
void ptrtrm_check(const DdlaHandle_t& h, char ua, char ta, char ub, char tb, int n,
    const T& alpha, const T* A, const int* da, const T* B, const int* db,
    const T& beta, const T* C, const int* dc)
{
    detail::agree_check(h,"ptrtrm",[&](detail::Agree& agree) {
        detail::require_backend<Backend>(h,"ptrtrm");
        check_desc(da,h); check_desc(db,h); check_desc(dc,h);
        ua=static_cast<char>(std::toupper(static_cast<unsigned char>(ua)));
        ub=static_cast<char>(std::toupper(static_cast<unsigned char>(ub)));
        ta=static_cast<char>(std::toupper(static_cast<unsigned char>(ta)));
        tb=static_cast<char>(std::toupper(static_cast<unsigned char>(tb)));
        if ((ta!='N' && ta!='T' && ta!='C') || (tb!='N' && tb!='T' && tb!='C'))
            throw std::invalid_argument("ptrtrm: transa/transb must be N, T or C");
        const char ea=ta=='N'?ua:(ua=='U'?'L':'U');
        const char eb=tb=='N'?ub:(ub=='U'?'L':'U');
        if ((ua!='U' && ua!='L') || (ub!='U' && ub!='L'))
            throw std::invalid_argument("ptrtrm: both input triangles must be U or L");
        if (n<0 || n>da[DDLA_M_] || n>da[DDLA_N_] || n>db[DDLA_M_] ||
            n>db[DDLA_N_] || n>dc[DDLA_M_] || n>dc[DDLA_N_])
            throw std::invalid_argument("ptrtrm: order outside descriptors");
        const int nb=da[DDLA_MB_],rs=da[DDLA_RSRC_],cs=da[DDLA_CSRC_];
        if (da[DDLA_NB_]!=nb || db[DDLA_MB_]!=nb || db[DDLA_NB_]!=nb ||
            dc[DDLA_MB_]!=nb || dc[DDLA_NB_]!=nb)
            throw std::invalid_argument("ptrtrm: A, B and C need matching square blocks");
        if (db[DDLA_RSRC_]!=rs || dc[DDLA_RSRC_]!=rs || db[DDLA_CSRC_]!=cs || dc[DDLA_CSRC_]!=cs)
            throw std::invalid_argument("ptrtrm: A, B and C need matching source coordinates");
        // One mode covers all 36 flag combinations without expanding Agree.
        const auto op_mode=[](char t){return t=='N'?0:t=='T'?1:2;};
        agree.mode("ptrtrm operand flags",(ua=='U'?2:0)+(ub=='U')+4*op_mode(ta)+12*op_mode(tb));
        agree.mode("ptrtrm order",n);
        agree.mode("ptrtrm coefficient modes",(alpha==T(0) ? 4 : 0)+(beta==T(0) ? 2 : 0)+(beta==T(1)));
        agree.mode("ptrtrm block size",nb);
        agree.mode("ptrtrm row source",rs);
        agree.mode("ptrtrm column source",cs);
        if (n==0 || (alpha==T(0) && beta==T(1))) return;
        const int r=h->myprow_,c=h->mypcol_,pr=h->nprows_,pc=h->npcols_;
        const int rows=num_loc(n,nb,r,rs,pr),cols=num_loc(n,nb,c,cs,pc);
        const auto stored=[&](char u) {
            if (rows==0 || cols==0) return false;
            return u=='U' ? indxl2g(0,nb,r,rs,pr)<=indxl2g(cols-1,nb,c,cs,pc)
                          : indxl2g(rows-1,nb,r,rs,pr)>=indxl2g(0,nb,c,cs,pc);
        };
        const bool output=ea==eb ? stored(ea) : rows>0 && cols>0;
        if (output && !C) throw std::invalid_argument("ptrtrm: null C");
        if (alpha!=T(0)) {
            if ((stored(ua) && !A) || (stored(ub) && !B))
                throw std::invalid_argument("ptrtrm: null input");
            if (detail::matrix_overlaps(A,da[DDLA_LLD_],rows,cols,C,dc[DDLA_LLD_],rows,cols) ||
                detail::matrix_overlaps(B,db[DDLA_LLD_],rows,cols,C,dc[DDLA_LLD_],rows,cols))
                throw std::invalid_argument("ptrtrm: C must not overlap A or B");
        }
        return;
    });
}

// Extra redistribution workspace is shared by both panel extractions.
template <typename T>
void ptrtrm_workspace_size(const DdlaHandle_t& h, char ta, char tb, int n,
    const int* da, const int* db, const int* dc, std::size_t* bytes, std::size_t* host)
{
    if (h->nprocs == 1) {
        *host=0;
        blas_impl::trtrm_workspace_size<T>(h,n,bytes);
        return;
    }
#if DDLA_HAS_GPU
    if (h->backend == DdlaBackend::GPU && ta == 'N' && tb == 'N') {
        const int nb = dc[DDLA_MB_];
        const auto rows = num_loc(n,nb,h->myprow_,dc[DDLA_RSRC_],h->nprows_);
        const auto cols = num_loc(n,nb,h->mypcol_,dc[DDLA_CSRC_],h->npcols_);
        *bytes = panel_plan<T>(h,n,nb,rows,cols).bytes;
        *host = 0;
        return;
    }
#endif
    ptrtrm_base_workspace_size<T>(h,n,da,db,dc,bytes,host);
    if(n==0 || (ta=='N' && tb=='N')) return;
    std::size_t extra=0,extra_host=0;
    const int nb=da[DDLA_MB_];
    for(int operand=0;operand<2;++operand) {
        int d[DDLA_DLEN_];
        pblas::describe(d,h,operand?nb:n,operand?n:nb,nb,nb,0,0);
        std::size_t b=0,hb=0;
        pgeadd_impl::pgeadd_workspace_size<T>(h,operand?tb:ta,'N',true,false,
            d[DDLA_M_],d[DDLA_N_],d,&b,&hb);
        extra=std::max(extra,b);extra_host=std::max(extra_host,hb);
    }
    *bytes+=extra;*host+=extra_host;
}

// Phase 3: execute the normalized four-flag operation on reusable scratch.

template <DdlaBackend Backend, typename T>
void ptrtrm_run(const DdlaHandle_t& h, char ua, char ta, char ub, char tb, int n,
    const T& alpha, const T* A, const int* da, const T* B, const int* db,
    const T& beta, T* C, const int* dc, void* work, std::size_t bytes,
    void* host, std::size_t host_bytes)
{
    if(n==0 || (alpha==T(0) && beta==T(1))) return;
    if (h->nprocs == 1) {
        blas_impl::trtrm_run<Backend,T>(h,ua,ta,ub,tb,n,alpha,A,da[DDLA_LLD_],
            B,db[DDLA_LLD_],beta,C,dc[DDLA_LLD_],work,bytes);
        return;
    }
    const char ea=ta=='N'?ua:(ua=='U'?'L':'U'),eb=tb=='N'?ub:(ub=='U'?'L':'U');
    if(alpha==T(0)) scale_output<Backend,T>(h,ea,eb,n,beta,C,dc);
#if DDLA_HAS_GPU
    else if (Backend == DdlaBackend::GPU && ta == 'N' && tb == 'N')
        device_panels(h,ea,eb,n,alpha,A,da,B,db,beta,C,dc,work,bytes);
#endif
    else if(ta=='N' && tb=='N')
        dispatch_sweep<false,Backend,T>(h,ea,eb,ta,tb,n,da,db,dc,alpha,A,B,beta,C,work,bytes,host,host_bytes);
    else
        dispatch_sweep<true,Backend,T>(h,ea,eb,ta,tb,n,da,db,dc,alpha,A,B,beta,C,work,bytes,host,host_bytes);
}

}} // namespace ddla::ptrtrm_impl

namespace ddla {

template <DdlaBackend Backend, typename T>
void ptrtrm(const DdlaHandle_t& h, char ua, char ta, char ub, char tb, int n,
    const T& alpha, const T* A, const int* da, const T* B, const int* db,
    const T& beta, T* C, const int* dc)
{
    ptrtrm_impl::ptrtrm_check<Backend,T>(h,ua,ta,ub,tb,n,alpha,A,da,B,db,beta,C,dc);
    auto upper=[](char x){return static_cast<char>(std::toupper(static_cast<unsigned char>(x)));};
    ua=upper(ua);ub=upper(ub);ta=upper(ta);tb=upper(tb);
    if(n==0 || (alpha==T(0) && beta==T(1))) return;
    if(alpha==T(0)) {
        scale_output<Backend,T>(h,ta=='N'?ua:(ua=='U'?'L':'U'),tb=='N'?ub:(ub=='U'?'L':'U'),n,beta,C,dc);
        return;
    }
    std::size_t bytes=0,host_bytes=0;
    vector<char> work(h);
    std::vector<char> host;
    auto prepare = [&] {
        ptrtrm_impl::ptrtrm_workspace_size<T>(h,ta,tb,n,da,db,dc,&bytes,&host_bytes);
        work.resize(bytes);
        host.resize(host_bytes);
    };
    if (h->nprocs > 1)
        detail::agree_local(h, "ptrtrm workspace preparation", prepare);
    else
        prepare();
    ptrtrm_impl::ptrtrm_run<Backend,T>(h,ua,ta,ub,tb,n,alpha,A,da,B,db,beta,C,dc,
        work.data(),bytes,host.data(),host_bytes);
}

#define INSTANTIATE_PTRTRM(BACKEND, TYPE) \
    template void ptrtrm<BACKEND, TYPE>(const DdlaHandle_t&,char,char,char,char,int,const TYPE&,const TYPE*,const int*,const TYPE*,const int*,const TYPE&,TYPE*,const int*); \
    template void ptrtrm_impl::ptrtrm_check<BACKEND, TYPE>(const DdlaHandle_t&,char,char,char,char,int,const TYPE&,const TYPE*,const int*,const TYPE*,const int*,const TYPE&,const TYPE*,const int*); \
    template void ptrtrm_impl::ptrtrm_run<BACKEND, TYPE>(const DdlaHandle_t&,char,char,char,char,int,const TYPE&,const TYPE*,const int*,const TYPE*,const int*,const TYPE&,TYPE*,const int*,void*,std::size_t,void*,std::size_t)
#define INSTANTIATE_PTRTRM_SIZE(TYPE) \
    template void ptrtrm_impl::ptrtrm_workspace_size<TYPE>(const DdlaHandle_t&,char,char,int,const int*,const int*,const int*,std::size_t*,std::size_t*)
DDLA_FOR_EACH_BACKEND_TYPE(INSTANTIATE_PTRTRM)
DDLA_FOR_EACH_TYPE(INSTANTIATE_PTRTRM_SIZE)
#undef INSTANTIATE_PTRTRM_SIZE
#undef INSTANTIATE_PTRTRM

} // namespace ddla
