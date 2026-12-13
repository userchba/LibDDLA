#include "api_grid_test_common.h"
#include "ddla_stream.h"
#include "lapack_impl.h"

#include <cstring>

using namespace api_grid_test;

namespace {
struct InjectedFailure {};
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

namespace {
void check_failure(DdlaHandle_t h, char uplo, bool reverse)
{
    constexpr int n = 11, nb = 4;
    int d[DDLA_DLEN_];
    DDLA_CHECK(ddlaDescInit(d, h, n, n, nb, nb, 0, h->npcols_ - 1));
    const int first = reverse ? (n - 1) / nb : 0;
    const int owner = h->rc_to_rank(first % h->nprows_, (d[DDLA_CSRC_] + first) % h->npcols_);
    const auto input = make_local<double>(h, d, [](int i, int j) { return i == j ? 4.0 : 0.0; });
    DeviceBuffer<double> a(h, input.size());
    upload(h, a.ptr, input);
    int info = -1;
    bool caught = false;
    try {
        if (reverse) ppotrf_bottom_right<double>(h, uplo, n, a.ptr, d, info);
        else ppotrf<double>(h, uplo, n, a.ptr, 1, 1, d, info);
    } catch (const InjectedFailure&) {
        caught = h->myid == owner;
    } catch (const std::runtime_error& e) {
        caught = h->myid != owner && std::strstr(e.what(), "diagonal block failed");
    }
    require_close(h, "diagonal exception reached every rank", caught ? 0 : 1, 0);

    const auto good = make_local<float>(h, d, [](int i, int j) { return i == j ? 4.f : 0.f; });
    DeviceBuffer<float> retry(h, good.size());
    upload(h, retry.ptr, good);
    if (reverse) ppotrf_bottom_right<float>(h, uplo, n, retry.ptr, d, info);
    else ppotrf<float>(h, uplo, n, retry.ptr, 1, 1, d, info);
    require_close(h, "factorization after diagonal failure", info == 0 ? 0 : 1, 0);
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
        check_failure(h, uplo, false);
        if (rows == size / rows) check_failure(h, uplo, true);
    }
    DDLA_CHECK(ddlaDestroy(h));
    MPI_Finalize();
}
