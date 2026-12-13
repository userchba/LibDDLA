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
}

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
    if (fail_pack && h->myid == failure_rank) throw InjectedFailure{};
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
void check_failure(DdlaHandle_t h, char uplo, bool reverse, int n, int row, int col)
{
    const std::string phase = std::is_same_v<T, PanelScalar> ? "panel" :
                              std::is_same_v<T, UpdateScalar> ? "update" : "diagonal";
    int d[DDLA_DLEN_];
    DDLA_CHECK(ddlaDescInit(d, h, n, n, nb, nb, 0, h->npcols_ - 1));
    const int owner = h->rc_to_rank(row % h->nprows_, (d[DDLA_CSRC_] + col) % h->npcols_);
    failure_rank = owner;
    const auto input = make_local<T>(h, d, [](int i, int j) { return T(i == j ? 4 : 0); });
    DeviceBuffer<T> a(h, input.size());
    upload(h, a.ptr, input);
    int info = -1;
    bool caught = false;
    try {
        if (reverse) ppotrf_bottom_right<T>(h, uplo, n, a.ptr, d, info);
        else ppotrf<T>(h, uplo, n, a.ptr, 1, 1, d, info);
    } catch (const InjectedFailure&) {
        caught = h->myid == owner;
    } catch (const std::runtime_error& e) {
        const std::string message = phase == "diagonal" ? "diagonal block failed" : phase + " failed";
        caught = h->myid != owner && std::strstr(e.what(), message.c_str());
    }
    const std::string label = fail_pack ? "packing" : phase;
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
            if (rows != size / rows) {
                fail_pack = true;
                check_failure<PanelScalar>(h, uplo, false, 11, uplo == 'L' ? 1 : 0, uplo == 'U' ? 1 : 0);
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
