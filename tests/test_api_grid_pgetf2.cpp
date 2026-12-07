#include <ddla/ddla_vector.h>
#include "test_backend.h"
#include "api_grid_test_common.h"
#include "LU/lu_internal.h"

#include <type_traits>

using namespace api_grid_test;

namespace {

template <typename T>
T scalar(double real, double imag = 0.0)
{
    if constexpr (std::is_same_v<T, std::complex<float>>
                  || std::is_same_v<T, std::complex<double>>){
        using Real = typename T::value_type;
        return T(static_cast<Real>(real), static_cast<Real>(imag));
    }else{
        (void)imag;
        return static_cast<T>(real);
    }
}

template <typename T>
constexpr bool is_complex_v = std::is_same_v<T, std::complex<float>>
                           || std::is_same_v<T, std::complex<double>>;

template <typename T>
const char* scalar_name();

template <>
const char* scalar_name<float>() { return "float"; }

template <>
const char* scalar_name<double>() { return "double"; }

template <>
const char* scalar_name<std::complex<float>>() { return "complex<float>"; }

template <>
const char* scalar_name<std::complex<double>>() { return "complex<double>"; }

template <typename T, typename Matrix>
void run_case(const ddla::DdlaHandle_t& handle, const int* desc,
              const std::string& case_name, int panel_width, Matrix matrix,
              int expected_info, int expected_pivot = -1)
{
    auto h_A = make_local<T>(handle, desc, matrix);
    DeviceBuffer<T> d_A(handle, h_A.size());
    upload(handle, d_A.ptr, h_A);
    check_ddla_sync(handle);

    std::vector<int> ipiv(ddla_test::m_loc(handle, desc), -1);
    ddla::vector<int> backend_ipiv(handle, ipiv.size());
    DDLA_CHECK(ddlaMemcpy(handle, backend_ipiv.data(), ipiv.data(), ipiv.size() * sizeof(int)));
    int info = -1;
    ddla::pgetf2<ddla_test::execution_backend>(handle, desc[DDLA_M_], desc[DDLA_N_], panel_width, d_A.ptr, 1, 1, desc, backend_ipiv.data(), info);
    DDLA_CHECK(ddlaMemcpy(handle, ipiv.data(), backend_ipiv.data(), ipiv.size() * sizeof(int)));
    check_ddla_sync(handle);

    const std::string label = std::string("pgetf2(handle, ") + scalar_name<T>()
                            + "/" + case_name + ")";
    require_close(handle, label + " info", std::abs(info - expected_info), 0.0);
    if(expected_pivot >= 0){
        int myprow = 0, mypcol_unused = 0;
        ddlaGetGridCoords(handle, myprow, mypcol_unused);
        const double pivot_error = myprow == 0
                                 ? std::abs(ipiv[0] - expected_pivot) : 0.0;
        require_close(handle, label + " pivot", pivot_error, 0.0);
    }
}

// The pivot sits in the SAME process row as the diagonal row, so pgetf2 exchanges the two rows locally (a BLAS swap
// across every local column) -- unlike the cross-row case, which moves the row through a buffer.  The pivot index
// alone cannot tell a wrong exchange, so the whole matrix is compared after the factorization: with a panel width of
// 1 only column 0 is eliminated (multipliers = the exchanged column / pivot) and every other column is just exchanged.
template <typename T>
void run_same_row_swap(const ddla::DdlaHandle_t& handle, const int* desc, int p)
{
    auto entry = [=](int i, int j) -> T {
        if(j == 0) return scalar<T>(i == p ? 9.0 : 1.0 / (i + 1));
        return scalar<T>(0.01 * (i + 1) + 0.1 * (j + 1), 0.001 * (i - j));
    };
    auto expected = [=](int i, int j) -> T {
        const int src = i == 0 ? p : (i == p ? 0 : i);      // the row exchanged into position i
        if(j >= 1) return entry(src, j);
        if(i == 0) return entry(p, 0);                       // the pivot
        return entry(src, 0) / scalar<T>(9.0);               // multiplier
    };

    auto h_A = make_local<T>(handle, desc, entry);
    DeviceBuffer<T> d_A(handle, h_A.size());
    upload(handle, d_A.ptr, h_A);
    check_ddla_sync(handle);

    std::vector<int> ipiv(ddla_test::m_loc(handle, desc), -1);
    ddla::vector<int> backend_ipiv(handle, ipiv.size());
    DDLA_CHECK(ddlaMemcpy(handle, backend_ipiv.data(), ipiv.data(), ipiv.size() * sizeof(int)));
    int info = -1;
    ddla::pgetf2<ddla_test::execution_backend>(handle, desc[DDLA_M_], desc[DDLA_N_], 1, d_A.ptr, 1, 1, desc, backend_ipiv.data(), info);
    DDLA_CHECK(ddlaMemcpy(handle, ipiv.data(), backend_ipiv.data(), ipiv.size() * sizeof(int)));
    check_ddla_sync(handle);
    check_ddla_sync(handle);
    const auto out = download(handle, d_A.ptr, h_A.size());

    const std::string label = std::string("pgetf2(handle, ") + scalar_name<T>() + "/same-row-swap)";
    require_close(handle, label + " info", std::abs(info), 0.0);
    const double tol = (std::is_same_v<T, float> || std::is_same_v<T, std::complex<float>>) ? 1.0e-5 : 1.0e-12;
    require_close(handle, label + " matrix", local_max_error(handle, desc, out, expected), tol);
}

// The exact quotients are ordinary doubles although the pivot reciprocal overflows.
template <typename T>
void check_subnormal_pivot(const ddla::DdlaHandle_t& h, int width)
{
    const int block = width;
    const int n = block + 3;
    int desc[ddla::DDLA_DLEN_];
    DDLA_CHECK(ddlaDescInit(desc, h, n, n, block, block, 0, 0));
    const double tiny = std::ldexp(1.0, -1030);
    const T pivot = scalar<T>(tiny, tiny);
    auto entry = [&](int i, int j) {
        if (j == 0) return i == 0 ? pivot : i == 1 ? pivot * 0.5 : i == block ? pivot * 0.25 : T(0);
        if (j == 1) return T(i == 0 || i == 1 ? 2 : i == block ? 0.5 : 0);
        return T(i == j);
    };
    auto local = make_local<T>(h, desc, entry);
    DeviceBuffer<T> a(h, local.size());
    upload(h, a.ptr, local);
    ddla::vector<int> piv(h, ddla_test::m_loc(h, desc));
    int info = -1;
    ddla::pgetf2<ddla_test::execution_backend>(
        h, n, n, width, a.ptr, 1, 1, desc, piv.data(), info);
    const auto out = download(h, a.ptr, local.size());
    require_close(h, "subnormal pgetf2 info", std::abs(info), 0);
    require_close(h, "subnormal pgetf2 multipliers and trailing update",
                  local_max_error<T>(h, desc, out, [&](int i, int j) {
                      if (j == 0 && i > 0) return T(i == 1 ? 0.5 : i == block ? 0.25 : 0);
                      if (j == 1 && i > 0) return T(i == 1);
                      return entry(i, j);
                  }), 0);
}

template <typename T>
void check_scalar_type(const ddla::DdlaHandle_t& handle,
                       const int* desc, int n, int nb)
{
    int nprows = 0, npcols_unused = 0;
    ddlaGetGridDims(handle, nprows, npcols_unused);

    const int same_row = nb > 1 ? 1 : nb * nprows;     // a row of the diagonal row's own process row
    if(same_row < n) run_same_row_swap<T>(handle, desc, same_row);

    run_case<T>(handle, desc, "normal", std::min(nb, n), [=](int i, int j){
        if(i == j){
            return scalar<T>(4.0 + 0.1 * i);
        }
        return scalar<T>(0.015 * ((i + 2 * j) % 5 - 2),
                         0.01 * ((2 * i + j) % 7 - 3));
    }, 0);

    const int remote_row = nprows > 1 ? nb : 1;
    run_case<T>(handle, desc, "cross-row", 1, [=](int i, int j){
        if(j == 0){
            return scalar<T>(i == remote_row ? 9.0 : 1.0 / (i + 1));
        }
        return i == j ? scalar<T>(2.0) : scalar<T>(0.0);
    }, 0, remote_row + 1);

    const int competing_row = nprows > 1 ? nb : 3;
    run_case<T>(handle, desc, "tie", 1, [=](int i, int j){
        if(j == 0){
            if(i == 0){
                return is_complex_v<T> ? scalar<T>(4.0, 4.0) : scalar<T>(8.0);
            }
            if(i == competing_row){
                return scalar<T>(8.0);
            }
            return scalar<T>(0.25);
        }
        return i == j ? scalar<T>(2.0) : scalar<T>(0.0);
    }, 0, 1);

    if constexpr (is_complex_v<T>){
        run_case<T>(handle, desc, "complex-metric", 1, [=](int i, int j){
            if(j == 0){
                if(i == 0) return scalar<T>(4.0, 4.0);
                if(i == competing_row) return scalar<T>(7.0);
                return scalar<T>(0.25);
            }
            return i == j ? scalar<T>(2.0) : scalar<T>(0.0);
        }, 0, 1);
    }

    run_case<T>(handle, desc, "tiny-nonzero", 1, [](int i, int j){
        if(i != j) return scalar<T>(0.0);
        return scalar<T>(i == 0 ? 1.0e-12 : 1.0);
    }, 0);

    run_case<T>(handle, desc, "exact-singular", 1, [](int i, int j){
        if(j == 0) return scalar<T>(0.0);
        return i == j ? scalar<T>(1.0) : scalar<T>(0.0);
    }, 1);

    // A full-block-width panel (the schedule pgetrf drives) hitting a singular
    // column must still report info=1 and stop before the inner updates.
    run_case<T>(handle, desc, "blocked-singular", std::min(nb, n), [](int i, int j){
        if(j == 0) return scalar<T>(0.0);
        return i == j ? scalar<T>(1.0) : scalar<T>(0.0);
    }, 1);
}

} // namespace

void check_pgetf2(const ddla::DdlaHandle_t& handle, const Shape& base)
{
    const int nb = base.nb;
    const int n = square_size(handle, base);
    int descA[ddla::DDLA_DLEN_];
    DDLA_CHECK(ddlaDescInit(descA, handle, n, n, nb, nb, 0, 0));

    // The first pivot has eight or nine trailing columns.
    for (int width : {9, 10}) {
        check_subnormal_pivot<double>(handle, width);
        check_subnormal_pivot<std::complex<double>>(handle, width);
    }
    check_scalar_type<float>(handle, descA, n, nb);
    check_scalar_type<double>(handle, descA, n, nb);
    check_scalar_type<std::complex<float>>(handle, descA, n, nb);
    check_scalar_type<std::complex<double>>(handle, descA, n, nb);
}

int main(int argc, char** argv)
{
    return run_grid_test(argc, argv, "test_api_grid_pgetf2", check_pgetf2);
}
