#include "api_grid_test_common.h"
#include "BLAS/blas_impl.h"
#include "ddla_stream.h"
#include "lapack_impl.h"

#include <cstring>
#include <string>
#include <type_traits>

using namespace api_grid_test;

namespace {
struct InjectedFailure {};
using PanelScalar = std::complex<double>;
using UpdateScalar = std::complex<float>;
constexpr int nb = 4;
int failure_rank = -1;
bool fail_pack = false;
enum class SyncFault { None, Diagonal, Panel };
SyncFault sync_fault = SyncFault::None;
bool pending = false;
bool injected = false;
}

#if DDLA_HAS_GPU
// Only this executable interposes these functions. For n=7 and nb=4 the
// first diagonal is square and the first panel is 3x4 or 4x3.
namespace ddla {
ddlaStatus_t ddlaMemcpy2D(const DdlaHandle_t& h, void* dst, std::size_t dpitch,
                         const void* src, std::size_t spitch, std::size_t width, std::size_t height)
{
    const auto status = detail::memcpy2d_on(h, dst, dpitch, src, spitch, width, height, h->stream);
    const auto phase = width == height * sizeof(float) ? SyncFault::Diagonal : SyncFault::Panel;
    // Rectangular packing uses the complex GEAM override below.
    if (!fail_pack && h->myid == failure_rank && sync_fault == phase &&
        status == ddlaStatus_t::DDLA_STATUS_SUCCESS)
        pending = true;
    return status;
}

// Fail after the real stream completes so the device is usable for the retry.
// GPU-aware MPI calls this private entry point directly.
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

// Also override the public entry point. The library can inline synchronize_on.
ddlaStatus_t ddlaSynchronize(const DdlaHandle_t& h)
{
    return detail::synchronize_on(h, h->stream);
}
}
#endif

// Only the diagonal owner calls POTRF. Override double in this executable
// and leave float untouched for a real factorization on the same handle.
namespace ddla::lapack_impl {
template <>
void potrf_run<ddla_test::execution_backend, double>(
    const DdlaHandle_t&, char, int, double*, int, int*, void*, std::size_t)
{
    throw InjectedFailure{};
}
}

// For 4I every off-diagonal panel is zero, so TRSM is a no-op on the
// other owners. Only one owner of the first panel throws.
namespace ddla::blas_impl {
template <>
void trsm_run<ddla_test::execution_backend, PanelScalar>(
    const DdlaHandle_t& h, char, char, char, char, int, int, const PanelScalar&,
    PanelScalar*, int, PanelScalar*, int)
{
    if (!fail_pack && h->myid == failure_rank) throw InjectedFailure{};
}

// The rectangular path packs the solved panel before agreeing on success.
template <>
void geam_run<ddla_test::execution_backend, PanelScalar>(
    const DdlaHandle_t& h, char, char, int, int, const PanelScalar&, const PanelScalar*, int,
    const PanelScalar&, const PanelScalar*, int, PanelScalar*, int, void*)
{
    if (fail_pack && h->myid == failure_rank) {
        if (sync_fault == SyncFault::Panel) pending = true;
        else throw InjectedFailure{};
    }
}

// The update by a zero panel also leaves 4I unchanged. Exercise the next
// diagonal owner and a different rank updating a strictly off-diagonal tile.
template <>
void herk_run<ddla_test::execution_backend, UpdateScalar>(
    const DdlaHandle_t& h, char, char, int, int, const float&, const UpdateScalar*, int,
    const float&, UpdateScalar*, int)
{
    if (h->myid == failure_rank) throw InjectedFailure{};
}

template <>
void gemmBatched_run<ddla_test::execution_backend, UpdateScalar>(
    const DdlaHandle_t& h, char, char, int, int, int, const UpdateScalar&,
    const UpdateScalar* const*, int, const UpdateScalar* const*, int,
    const UpdateScalar&, UpdateScalar* const*, int, int, void*, std::size_t)
{
    if (h->myid == failure_rank) throw InjectedFailure{};
}
}

namespace {
template <class T>
void check_failure(DdlaHandle_t h, char uplo, bool reverse, int n, int row, int col,
                   SyncFault fault = SyncFault::None)
{
    const std::string phase = fault == SyncFault::Panel || std::is_same_v<T, PanelScalar> ? "panel" :
                              std::is_same_v<T, UpdateScalar> ? "update" : "diagonal";
    int d[DDLA_DLEN_];
    DDLA_CHECK(ddlaDescInit(d, h, n, n, nb, nb, 0, h->npcols_ - 1));
    const int owner = h->rc_to_rank(row % h->nprows_, (d[DDLA_CSRC_] + col) % h->npcols_);
    failure_rank = owner;
    const auto input = make_local<T>(h, d, [](int i, int j) { return T(i == j ? 4 : 0); });
    DeviceBuffer<T> a(h, input.size());
    upload(h, a.ptr, input);
    sync_fault = fault;
    pending = injected = false;
    int info = -1;
    bool caught = false;
    try {
        if (reverse) ppotrf_bottom_right<T>(h, uplo, n, a.ptr, d, info);
        else ppotrf<T>(h, uplo, n, a.ptr, 1, 1, d, info);
    } catch (const InjectedFailure&) {
        caught = fault == SyncFault::None && h->myid == owner;
    } catch (const std::runtime_error& e) {
        const std::string message = phase == "diagonal" ? "diagonal block failed" : phase + " failed";
        caught = h->myid == owner ? injected && fault != SyncFault::None
                                  : std::strstr(e.what(), message.c_str()) != nullptr;
    }
    sync_fault = SyncFault::None;
    std::string label = fail_pack ? "packing" : phase;
    if (fault != SyncFault::None) label += " sync";
    require_close(h, label + " exception reached every rank", caught ? 0 : 1, 0);

    const auto good = make_local<float>(h, d, [](int i, int j) { return i == j ? 4.f : 0.f; });
    DeviceBuffer<float> retry(h, good.size());
    upload(h, retry.ptr, good);
    if (reverse) ppotrf_bottom_right<float>(h, uplo, n, retry.ptr, d, info);
    else ppotrf<float>(h, uplo, n, retry.ptr, 1, 1, d, info);
    require_close(h, "factorization after " + label + " failure", info == 0 ? 0 : 1, 0);
}
}

int main(int argc, char** argv)
{
    ddla_test_mpi_init(&argc, &argv);
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    if (size < 2) {
        MPI_Finalize();
        return 77;
    }
    const int side = int(std::sqrt(size));
    const int rows = side * side == size ? side : 1;
    DdlaHandle_t h = nullptr;
    DDLA_CHECK(ddlaInit(h, ddla_test::execution_backend));
    DDLA_CHECK(ddlaSet(h, MPI_COMM_WORLD, rows, size / rows, 'C'));
    if (DDLA_HAS_GPU && std::getenv("DDLA_CHOLESKY_GPU_AWARE_MPI"))
        DDLA_CHECK(ddlaSetCommunication(h, DdlaCommunication::MPI));
    for (char uplo : {'U', 'L'}) {
        for (bool reverse : {false, true}) {
            if (reverse && rows != size / rows) continue;
            const int first = reverse ? 2 : 0;
            check_failure<double>(h, uplo, reverse, 11, first, first);
            // On a 2x2 grid the first panel has one active owner or two.
            for (int n : {7, 11}) {
                const int diag = reverse ? (n - 1) / nb : 0;
                const int next = reverse ? diag - 1 : diag + 1;
                const bool column = reverse ? uplo == 'U' : uplo == 'L';
                check_failure<PanelScalar>(h, uplo, reverse, n, column ? next : diag, column ? diag : next);
            }
            if (DDLA_HAS_GPU) {
                const int diag = reverse ? 1 : 0;
                const int next = 1 - diag;
                const bool column = reverse ? uplo == 'U' : uplo == 'L';
                check_failure<float>(h, uplo, reverse, 7, diag, diag, SyncFault::Diagonal);
                if (rows == size / rows)
                    check_failure<float>(h, uplo, reverse, 7, column ? next : diag, column ? diag : next,
                                         SyncFault::Panel);
            }
            if (rows != size / rows) {
                fail_pack = true;
                check_failure<PanelScalar>(h, uplo, false, 11, uplo == 'L' ? 1 : 0, uplo == 'U' ? 1 : 0);
                if (DDLA_HAS_GPU)
                    check_failure<PanelScalar>(h, uplo, false, 11, uplo == 'L' ? 1 : 0,
                                               uplo == 'U' ? 1 : 0, SyncFault::Panel);
                fail_pack = false;
            }
            // With two tiles the next diagonal is the last one.
            const int last = reverse ? 0 : 1;
            check_failure<UpdateScalar>(h, uplo, reverse, 7, last, last);
            if (rows == size / rows) {
                // Three full tiles put the off-diagonal GEMM on a non-owner.
                const int lo = reverse ? 0 : 1;
                const int hi = lo + 1;
                check_failure<UpdateScalar>(h, uplo, reverse, 12, uplo == 'L' ? hi : lo, uplo == 'L' ? lo : hi);
            }
        }
    }
    DDLA_CHECK(ddlaDestroy(h));
    MPI_Finalize();
}
