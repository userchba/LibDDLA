#include "api_grid_test_common.h"
#include "BLAS/blas_impl.h"
#include "ddla_stream.h"

#include <cstring>

using namespace api_grid_test;

namespace {
enum class Fault { none, copy, update, delayed_copy, delayed_update, final_update };
Fault fault = Fault::none;
int target = -1;
bool pending = false, injected = false;
struct LocalFailure {};
}

// Interpose in this executable only. Delay the simulated device fault until
// a real stream synchronization so that the MPI transport cannot mask it.
namespace ddla {
ddlaStatus_t ddlaMemcpy2D(const DdlaHandle_t& h, void* dst, std::size_t dpitch,
                         const void* src, std::size_t spitch, std::size_t width, std::size_t height)
{
    if (h->myid == target && fault == Fault::copy) throw LocalFailure{};
    const auto status = detail::memcpy2d_on(h,dst,dpitch,src,spitch,width,height,h->stream);
    if (h->myid == target && fault == Fault::delayed_copy &&
        status == ddlaStatus_t::DDLA_STATUS_SUCCESS) pending = true;
    return status;
}

ddlaStatus_t detail::synchronize_on(const DdlaHandle_t& h, void* queue)
{
    if (gpuStreamSynchronize(static_cast<gpuStream_t>(queue)) != gpuSuccess)
        return ddlaStatus_t::DDLA_STATUS_INTERNAL_ERROR;
    if (pending && queue == h->stream) {
        pending = false;
        injected = true;
        return ddlaStatus_t::DDLA_STATUS_INTERNAL_ERROR;
    }
    return ddlaStatus_t::DDLA_STATUS_SUCCESS;
}

// The library can inline synchronize_on in its public entry point.
ddlaStatus_t ddlaSynchronize(const DdlaHandle_t& h)
{
    return detail::synchronize_on(h,h->stream);
}

// Zero panels and beta=1 leave C unchanged. The double retry below uses
// real GEMMs on the same handle and verifies the full product.
template <>
void blas_impl::gemm_run<DdlaBackend::GPU,float>(const DdlaHandle_t& h, char, char,
    int, int, int k, const float&, const float*, int, const float*, int, const float&, float*, int)
{
    if (h->myid == target && fault == Fault::update) throw LocalFailure{};
    if (h->myid == target && (fault == Fault::delayed_update ||
        (fault == Fault::final_update && k == 3))) pending = true;
}
}

namespace {
void check_failure(DdlaHandle_t h, int n, Fault mode, char ub)
{
    int d[DDLA_DLEN_];
    DDLA_CHECK(ddlaDescInit(d,h,n,n,4,4,0,1));
    // UL starts at the last block. For n=7 the (0,1) updater owns
    // neither input panel. For n=3 even the rank with no rows or columns
    // must observe the failure of the sole owner on the final panel.
    const bool pack = mode == Fault::copy || mode == Fault::delayed_copy;
    // The second block column wraps to zero only on a two-column grid.
    const int next_col = 2 % h->npcols_;
    target = pack && n > 4 ? h->rc_to_rank(1,next_col) :
        h->rc_to_rank(0,ub == 'U' ? next_col : 1);
    // UU, eight blocks, shifted column source. The last update alone
    // has inner dimension 3. Rank (0,0) owns the final off-diagonal strip.
    if (mode == Fault::final_update) target = h->rc_to_rank(0,0);
    const auto zeros = make_local<float>(h,d,[](int,int){ return 0.f; });
    DeviceBuffer<float> a(h,zeros.size()), b(h,zeros.size()), c(h,zeros.size());
    upload(h,a.ptr,zeros);
    upload(h,b.ptr,zeros);
    upload(h,c.ptr,zeros);
    fault = mode;
    injected = pending = false;
    bool caught = false;
    try {
        ptrtrm<float>(h,'U','N',ub,'N',n,1,a.ptr,d,b.ptr,d,1,c.ptr,d);
    } catch (const LocalFailure&) {
        caught = h->myid == target && (mode == Fault::copy || mode == Fault::update);
    } catch (const std::runtime_error& e) {
        caught = h->myid == target ? injected :
            std::strstr(e.what(),"ptrtrm device panel failed on another rank") != nullptr;
    }
    fault = Fault::none;
    const std::string label = std::string("U") + ub + (pack ? " pack" : " update") +
        (mode == Fault::copy || mode == Fault::update ? " throw" : " sync") +
        " n=" + std::to_string(n);
    require_close(h,label + " reached every rank",caught ? 0 : 1,0);

    const auto eye = make_local<double>(h,d,[](int i,int j){ return double(i == j); });
    DeviceBuffer<double> x(h,eye.size()), y(h,eye.size());
    upload(h,x.ptr,eye);
    const std::vector<double> initial(eye.size(),0);
    upload(h,y.ptr,initial);
    ptrtrm<double>(h,'U','N',ub,'N',n,1,x.ptr,d,x.ptr,d,0,y.ptr,d);
    const auto result = download(h,y.ptr,eye.size());
    require_close(h,"retry after " + label,result == eye ? 0 : 1,0);
}
}

int main(int argc, char** argv)
{
    ddla_test_mpi_init(&argc,&argv);
    int size;
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    if (size != 4 && size != 8) MPI_Abort(MPI_COMM_WORLD,1);
    for (char order : {'C','R'}) {
        DdlaHandle_t h = nullptr;
        DDLA_CHECK(ddlaInit(h,DdlaBackend::GPU));
        DDLA_CHECK(ddlaSet(h,MPI_COMM_WORLD,2,size/2,order));
        if (std::getenv("DDLA_PTRTRM_GPU_AWARE_MPI"))
            DDLA_CHECK(ddlaSetCommunication(h,DdlaCommunication::MPI));
        for (Fault mode : {Fault::copy,Fault::delayed_copy,Fault::update,Fault::delayed_update}) {
            check_failure(h,7,mode,'L');
            check_failure(h,3,mode,'L');
            check_failure(h,7,mode,'U');
            // Short broadcasts and two complete owner cycles on a
            // shifted grid, both with a partial last block.
            check_failure(h,13,mode,'U');
            check_failure(h,31,mode,'L');
        }
        if (size == 8) check_failure(h,31,Fault::final_update,'U');
        DDLA_CHECK(ddlaDestroy(h));
    }
    MPI_Finalize();
}
