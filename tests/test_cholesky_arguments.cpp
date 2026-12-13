#include "api_grid_test_common.h"

using namespace api_grid_test;

namespace {
void check_arguments(const DdlaHandle_t& h, const Shape& shape)
{
    const int n = shape.m, nb = shape.nb;
    const int rank = ddlaGetRank(h);
    const bool other = rank == 1;
    int d[DDLA_DLEN_], different[DDLA_DLEN_];
    DDLA_CHECK(ddlaDescInit(d, h, n, n + 1, nb, nb, 0, 0));
    d[DDLA_LLD_] += rank; // Local padding is allowed to differ.
    std::copy_n(d, DDLA_DLEN_, different);
    if (other) --different[DDLA_N_]; // Both parents contain the full n-by-n problem.

    const auto input = make_local<double>(h, d, [](int i, int j) { return i == j ? 4.0 : 0.0; });
    DeviceBuffer<double> a(h, input.size()), b(h, input.size());
    upload(h, a.ptr, input);
    upload(h, b.ptr, input);
    int info = -1;

    if (ddlaGetSize(h) > 1) {
        const char uplo = other ? 'U' : 'L';
        const int order = other ? 0 : n;
        int rows, cols, shifted[DDLA_DLEN_];
        ddlaGetGridDims(h, rows, cols);
        DDLA_CHECK(ddlaDescInit(shifted, h, n, n, nb, nb, other && rows > 1, other && cols > 1));
        auto check_factor = [&](const std::string& name, auto factor) {
            expect_invalid(h, name + " descriptor", [&] { factor('L', n, different); });
            expect_invalid(h, name + " uplo", [&] { factor(uplo, n, d); });
            expect_invalid(h, name + " order", [&] { factor('L', order, d); });
            expect_invalid(h, name + " source on empty input", [&] { factor('L', 0, shifted); });
            expect_invalid(h, name + " null descriptor", [&] { factor('L', n, other ? nullptr : d); });
            factor('L', 0, d);
            require_close(h, name + " empty input with local padding", info == 0 ? 0 : 1, 0);
        };
        check_factor("ppotrf", [&](char u, int m, const int* desc) {
            ppotrf(h, u, m, a.ptr, 1, 1, desc, info);
        });
        if (!skip_non_square_grid(h, "ppotrf_bottom_right")) {
            check_factor("ppotrf_bottom_right", [&](char u, int m, const int* desc) {
                ppotrf_bottom_right(h, u, m, a.ptr, desc, info);
            });
        }

        // Square B makes both sides locally valid. Vary one argument at a time.
        auto solve = [&](char side, char u, char trans, int m, int nrhs, const int* da, const int* db) {
            ppotrs(h, side, u, trans, m, nrhs, a.ptr, da, b.ptr, db);
        };
        expect_invalid(h, "ppotrs side", [&] { solve(other ? 'R' : 'L', 'L', 'N', n, n, d, d); });
        expect_invalid(h, "ppotrs uplo", [&] { solve('L', uplo, 'N', n, n, d, d); });
        expect_invalid(h, "ppotrs trans", [&] { solve('L', 'L', other ? 'C' : 'N', n, n, d, d); });
        expect_invalid(h, "ppotrs order", [&] { solve('L', 'L', 'N', other ? n - 1 : n, n, d, d); });
        expect_invalid(h, "ppotrs nrhs", [&] { solve('L', 'L', 'N', n, order, d, d); });
        expect_invalid(h, "ppotrs A", [&] { solve('L', 'L', 'N', n, n, different, d); });
        expect_invalid(h, "ppotrs B", [&] { solve('L', 'L', 'N', n, n, d, different); });
        expect_invalid(h, "pposv nrhs", [&] {
            pposv(h, 'L', 'L', 'N', n, order, a.ptr, 1, 1, d, b.ptr, 1, 1, d, info);
        });
        expect_invalid(h, "pposv A offset", [&] {
            pposv(h, 'L', 'L', 'N', n, n, a.ptr, other ? 2 : 1, 1, d, b.ptr, 1, 1, d, info);
        });
        require_close(h, "rejected calls preserve A and B",
            download(h, a.ptr, input.size()) == input && download(h, b.ptr, input.size()) == input ? 0 : 1, 0);
    }

    pposv(h, 'L', 'L', 'N', n, n, a.ptr, 1, 1, d, b.ptr, 1, 1, d, info);
    const auto identity = make_local<double>(h, d, [](int i, int j) { return i == j ? 1.0 : 0.0; });
    const auto solution = download(h, b.ptr, input.size());
    require_close(h, "pposv with local padding", info == 0 && solution == identity ? 0 : 1, 0);
}
}

int main(int argc, char** argv)
{
    return run_grid_test(argc, argv, "test_cholesky_arguments", check_arguments);
}
