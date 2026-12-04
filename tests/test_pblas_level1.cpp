#include "api_grid_test_common.h"
#include "ddla_stream.h"
#include "ddla_desc.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <ddla/ddla_vector.h>
#include <dlfcn.h>
#include <functional>
#include <type_traits>

using namespace ddla;
using namespace api_grid_test;
namespace
{
static_assert(local_matrix_offset(11, 50000, 50000) == 2500000011ULL,
              "padded vector offsets must remain representable beyond INT_MAX");
template <class T> using Real = typename real_type<T>::type;
template <class T> constexpr bool complex_v = !std::is_arithmetic_v<T>;
template <class T> T scalar(double re, double im = 0)
{
    if constexpr (complex_v<T>)
        return T(Real<T>(re), Real<T>(im));
    else
        return T(re);
}
template <class T> T conjugate(T x)
{
    if constexpr (complex_v<T>)
        return std::conj(x);
    else
        return x;
}
template <class T> double abs1(T x)
{
    if constexpr (complex_v<T>)
        return std::abs(double(x.real())) + std::abs(double(x.imag()));
    else
        return std::abs(double(x));
}
template <class T> T xv(int k)
{
    return scalar<T>((k % 7 - 3) * .5, (k % 5 - 2) * .25);
}
template <class T> T yv(int k)
{
    return scalar<T>((k % 9 - 4) * .25, (k % 3 - 1) * .5);
}
template <class T> double tolerance()
{
    return sizeof(Real<T>) == 4 ? 3e-5 : 2e-12;
}
template <class T> double error(T got, T expected)
{
    double e = double(std::abs(got - expected));
    return e / (1 + double(std::abs(expected)));
}
template <class T> bool bits_equal(const std::vector<T> &a, const std::vector<T> &b)
{
    return a.size() == b.size() &&
           (a.empty() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(T)));
}
struct Segment
{
    int n, i, j;
    bool row;
    int index(int r, int c) const
    {
        if (row)
            return r == i - 1 && c >= j - 1 && c < j - 1 + n ? c - j + 1 : -1;
        return c == j - 1 && r >= i - 1 && r < i - 1 + n ? r - i + 1 : -1;
    }
    int inc(const int *d) const
    {
        return row ? d[DDLA_M_] : 1;
    }
    int origin() const
    {
        return row ? j : i;
    }
};
template <class T> struct Matrix
{
    DdlaHandle_t h;
    int d[9];
    Segment s;
    std::vector<T> initial;
    ddla::vector<T> data;
    template <class F>
    Matrix(DdlaHandle_t handle, Segment segment, int mb, int nb, int tag, F f, bool thin = false,
           int columns = 57)
        : h(handle), s(segment), data(handle)
    {
        DDLA_CHECK(ddlaDescInit(d, h, thin ? 1 : 53, columns, mb, nb, (tag + 1) % h->nprows_,
                                tag % h->npcols_));
        d[DDLA_LLD_] += 2 + h->myid % 3;
        initial =
            make_local<T>(h, d,
                          [&](int r, int c)
                          {
                              int k = s.index(r, c);
                              return k >= 0 ? f(k) : scalar<T>(101 + r + 53 * c + tag * 10000, -17);
                          });
        for (int c = 0; c < ddla_test::n_loc(h, d); ++c)
            for (int r = ddla_test::m_loc(h, d); r < d[DDLA_LLD_]; ++r)
                initial[r + std::size_t(c) * d[DDLA_LLD_]] = scalar<T>(-901 - r - c, -31);
        data.resize(initial.size());
        restore();
    }
    T *active()
    {
        for (int k = 0; k < s.n; ++k)
        {
            const int r = s.i - 1 + (s.row ? 0 : k), c = s.j - 1 + (s.row ? k : 0);
            if (indxg2p(r, d[DDLA_MB_], d[DDLA_RSRC_], h->nprows_) == h->myprow_ &&
                indxg2p(c, d[DDLA_NB_], d[DDLA_CSRC_], h->npcols_) == h->mypcol_)
                return data.data();
        }
        return nullptr;
    }
    void restore()
    {
        upload(h, data.data(), initial);
    }
    template <class F> void check(const char *name, F f, bool exact = false)
    {
        auto expected = initial;
        for (int c = 0; c < ddla_test::n_loc(h, d); ++c)
            for (int r = 0; r < ddla_test::m_loc(h, d); ++r)
            {
                int k = s.index(indx_l2g_r(d, h, r), indx_l2g_c(d, h, c));
                if (k >= 0)
                    expected[r + std::size_t(c) * d[DDLA_LLD_]] = f(k);
            }
        auto got = download(h, data.data(), initial.size());
        double e = 0;
        if (exact)
            e = bits_equal(got, expected) ? 0 : 1;
        else
            for (std::size_t q = 0; q < got.size(); ++q)
            {
                double v = error(got[q], expected[q]);
                if (!std::isfinite(v))
                    e = std::numeric_limits<double>::infinity();
                else
                    e = std::max(e, v);
            }
        require_close(h, name, e, exact ? 0 : tolerance<T>());
    }
    void unchanged(const char *name)
    {
        require_close(h, name,
                      bits_equal(download(h, data.data(), initial.size()), initial) ? 0 : 1, 0);
    }
};
template <class T> void reductions(DdlaHandle_t h, bool row, bool thin = false)
{
    Segment s{19, thin ? 1 : 5, 7, row};
    Matrix<T> x(h, s, 3, 5, 1, [](int k) { return xv<T>(k); }, thin);
    T selected{};
    int index = -1;
    pamax<T>(h, s.n, x.data.data(), s.i, s.j, x.d, s.inc(x.d), selected, index);
    int largest = 0, smallest = 0;
    double sum = 0, norm = 0;
    for (int k = 0; k < s.n; ++k)
    {
        if (abs1(xv<T>(k)) > abs1(xv<T>(largest)))
            largest = k;
        if (abs1(xv<T>(k)) < abs1(xv<T>(smallest)))
            smallest = k;
        sum += abs1(xv<T>(k));
        norm = std::hypot(norm, double(std::abs(xv<T>(k))));
    }
    require_close(
        h, "pamax value/global index",
        std::max(error(selected, xv<T>(largest)), index == s.origin() + largest ? 0. : 1.),
        tolerance<T>());
    pamin<T>(h, s.n, x.data.data(), s.i, s.j, x.d, s.inc(x.d), selected, index);
    require_close(
        h, "pamin value/global index",
        std::max(error(selected, xv<T>(smallest)), index == s.origin() + smallest ? 0. : 1.),
        tolerance<T>());
    Real<T> result = -1;
    pasum<T>(h, s.n, x.data.data(), s.i, s.j, x.d, s.inc(x.d), result);
    require_close(h, "pasum abs1", error(double(result), sum), tolerance<T>());
    pnrm2<T>(h, s.n, x.data.data(), s.i, s.j, x.d, s.inc(x.d), result);
    require_close(h, "pnrm2 stable", error(double(result), norm), tolerance<T>());
    pamax<T>(h, 0, nullptr, s.i, s.j, x.d, s.inc(x.d), selected, index);
    require_close(h, "empty extrema", selected == T{} && index == 0 ? 0 : 1, 0);
    pasum<T>(h, 0, nullptr, s.i, s.j, x.d, s.inc(x.d), result);
    require_close(h, "empty sum", result == 0 ? 0 : 1, 0);
    pnrm2<T>(h, 0, nullptr, s.i, s.j, x.d, s.inc(x.d), result);
    require_close(h, "empty norm", result == 0 ? 0 : 1, 0);
    pnrm2<T>(h, s.n, x.active(), s.i, s.j, x.d, s.inc(x.d), result);
    require_close(h, "nonowners accept null input", error(double(result), norm), tolerance<T>());
    x.unchanged("reductions preserve parent and padding");
    Matrix<T> zeros(h, s, 3, 5, 1, [](int) { return T{}; }, thin);
    pamin<T>(h, s.n, zeros.data.data(), s.i, s.j, zeros.d, s.inc(zeros.d), selected, index);
    require_close(h, "all-zero minimum index", selected == T{} && index == s.origin() ? 0 : 1, 0);
    pamax<T>(h, s.n, zeros.data.data(), s.i, s.j, zeros.d, s.inc(zeros.d), selected, index);
    require_close(h, "all-zero maximum index", selected == T{} && index == s.origin() ? 0 : 1, 0);
    // Stable finite cases that overflow/underflow an unscaled sum of squares.
    for (bool huge : {false, true})
    {
        const Real<T> a = huge ? std::numeric_limits<Real<T>>::max() / Real<T>(128)
                               : std::numeric_limits<Real<T>>::min() * Real<T>(128);
        Matrix<T> extreme(h, s, 3, 5, 1, [&](int) { return T(a); }, thin);
        pnrm2<T>(h, s.n, extreme.data.data(), s.i, s.j, extreme.d, s.inc(extreme.d), result);
        const Real<T> expected = a * std::sqrt(Real<T>(s.n));
        require_close(h, huge ? "huge finite norm" : "tiny finite norm",
                      std::abs(double(result / expected) - 1), tolerance<T>());
    }
}
template <class T> void binary(DdlaHandle_t h, bool xr, bool yr)
{
    Segment sx{19, 5, 7, xr}, sy{19, 6, 4, yr};
    Matrix<T> x(h, sx, 3, 5, 1, [](int k) { return xv<T>(k); });
    Matrix<T> y(h, sy, 4, 2, 2, [](int k) { return yv<T>(k); });
    auto pair = [&](auto fn)
    {
        fn(h, sx.n, x.data.data(), sx.i, sx.j, x.d, sx.inc(x.d), y.data.data(), sy.i, sy.j, y.d,
           sy.inc(y.d));
    };
    pair([](auto... args) { pcopy<T>(args...); });
    y.check("pcopy redistributed exact", [](int k) { return xv<T>(k); }, true);
    x.unchanged("pcopy source");
    y.restore();
    pcopy<T>(h, sx.n, x.active(), sx.i, sx.j, x.d, sx.inc(x.d), y.active(), sy.i, sy.j, y.d,
             sy.inc(y.d));
    y.check("pcopy null nonowners", [](int k) { return xv<T>(k); }, true);
    y.restore();
    if constexpr (!std::is_integral_v<T>)
    {
        const T alpha = scalar<T>(.75, -.25);
        paxpy<T>(h, sx.n, alpha, x.data.data(), sx.i, sx.j, x.d, sx.inc(x.d), y.data.data(), sy.i,
                 sy.j, y.d, sy.inc(y.d));
        y.check("paxpy redistributed", [&](int k) { return yv<T>(k) + alpha * xv<T>(k); });
        x.unchanged("paxpy source");
        y.restore();
        T d{}, expected{}, expectedc{};
        for (int k = 0; k < sx.n; ++k)
        {
            expected += xv<T>(k) * yv<T>(k);
            expectedc += conjugate(xv<T>(k)) * yv<T>(k);
        }
        if constexpr (complex_v<T>)
        {
            pdotu<T>(h, sx.n, x.data.data(), sx.i, sx.j, x.d, sx.inc(x.d), y.data.data(), sy.i,
                     sy.j, y.d, sy.inc(y.d), d);
            require_close(h, "pdotu redistributed", error(d, expected), tolerance<T>());
            pdotc<T>(h, sx.n, x.data.data(), sx.i, sx.j, x.d, sx.inc(x.d), y.data.data(), sy.i,
                     sy.j, y.d, sy.inc(y.d), d);
            require_close(h, "pdotc redistributed", error(d, expectedc), tolerance<T>());
        }
        else
        {
            pdot<T>(h, sx.n, x.data.data(), sx.i, sx.j, x.d, sx.inc(x.d), y.data.data(), sy.i, sy.j,
                    y.d, sy.inc(y.d), d);
            require_close(h, "pdot redistributed", error(d, expected), tolerance<T>());
        }
        pair([](auto... args) { pswap<T>(args...); });
        x.check("pswap x", [](int k) { return yv<T>(k); }, true);
        y.check("pswap y", [](int k) { return xv<T>(k); }, true);
        x.restore();
        y.restore();
        const Real<T> c = Real<T>(.8);
        const T s = scalar<T>(.36, .48);
        prot<T>(h, sx.n, x.data.data(), sx.i, sx.j, x.d, sx.inc(x.d), y.data.data(), sy.i, sy.j,
                y.d, sy.inc(y.d), c, s);
        x.check("prot x", [&](int k) { return c * xv<T>(k) + s * yv<T>(k); });
        y.check("prot y", [&](int k) { return c * yv<T>(k) - conjugate(s) * xv<T>(k); });
        x.restore();
        y.restore();
        pscal<T>(h, sx.n, alpha, x.data.data(), sx.i, sx.j, x.d, sx.inc(x.d));
        x.check("vector pscal", [&](int k) { return alpha * xv<T>(k); });
        x.restore();
        if constexpr (complex_v<T>)
        {
            pscal<T, Real<T>>(h, sx.n, Real<T>(.25), x.data.data(), sx.i, sx.j, x.d, sx.inc(x.d));
            x.check("mixed-real vector pscal", [](int k) { return Real<T>(.25) * xv<T>(k); });
            x.restore();
        }
        else
        {
            for (T flag : {T(-2), T(-1), T(0), T(1)})
            {
                T p[5] = {flag, T(.3), T(.4), T(-.2), T(.7)};
                protm<T>(h, sx.n, x.data.data(), sx.i, sx.j, x.d, sx.inc(x.d), y.data.data(), sy.i,
                         sy.j, y.d, sy.inc(y.d), p);
                x.check("protm x",
                        [&](int k)
                        {
                            T a = flag == -2  ? 1
                                  : flag == 0 ? 1
                                              : p[1],
                              b = flag == -2  ? 0
                                  : flag == 1 ? 1
                                              : p[3];
                            return a * xv<T>(k) + b * yv<T>(k);
                        });
                y.check("protm y",
                        [&](int k)
                        {
                            T a = flag == -2  ? 0
                                  : flag == 1 ? -1
                                              : p[2],
                              b = flag == -2  ? 1
                                  : flag == 0 ? 1
                                              : p[4];
                            return a * xv<T>(k) + b * yv<T>(k);
                        });
                x.restore();
                y.restore();
            }
        }
    }
}
template <class T> void same_parent(DdlaHandle_t h)
{
    Segment a{19, 5, 7, true}, b{19, 9, 7, true};
    Matrix<T> x(h, a, 3, 5, 1, [](int k) { return xv<T>(k); });
    auto expected = x.initial;
    auto read = [&](int r, int c)
    {
        int k = a.index(r, c);
        return k >= 0 ? xv<T>(k) : scalar<T>(101 + r + 53 * c + 10000, -17);
    };
    for (int c = 0; c < ddla_test::n_loc(h, x.d); ++c)
        for (int r = 0; r < ddla_test::m_loc(h, x.d); ++r)
        {
            int gr = indx_l2g_r(x.d, h, r), gc = indx_l2g_c(x.d, h, c);
            if (a.index(gr, gc) >= 0)
                expected[r + std::size_t(c) * x.d[DDLA_LLD_]] = read(b.i - 1, gc);
            if (b.index(gr, gc) >= 0)
                expected[r + std::size_t(c) * x.d[DDLA_LLD_]] = read(a.i - 1, gc);
        }
    pswap<T>(h, a.n, x.data.data(), a.i, a.j, x.d, a.inc(x.d), x.data.data(), b.i, b.j, x.d,
             b.inc(x.d));
    require_close(h, "same-parent distinct strided rows",
                  bits_equal(download(h, x.data.data(), x.initial.size()), expected) ? 0 : 1, 0);
    x.restore();
    expect_invalid(h, "overlapping swap",
                   [&]
                   {
                       pswap<T>(h, a.n, x.data.data(), a.i, a.j, x.d, a.inc(x.d), x.data.data(),
                                a.i, a.j + 1, x.d, a.inc(x.d));
                   });
    // Copy and axpy snapshot a partially overlapping source before the first write.
    pcopy<T>(h, a.n - 1, x.data.data(), a.i, a.j, x.d, a.inc(x.d), x.data.data(), a.i, a.j + 1, x.d,
             a.inc(x.d));
    x.check("overlap pcopy snapshot", [](int k) { return k ? xv<T>(k - 1) : xv<T>(0); }, true);
}
template <class T> T raw_value(int k)
{
    using R = Real<T>;
    auto part = [](int q)
    {
        using U = std::conditional_t<sizeof(R) == 4, std::uint32_t, std::uint64_t>;
        U bits;
        if (q % 3 == 0)
            bits = U(1) << (sizeof(R) * 8 - 1);
        else if (q % 3 == 1)
        {
            if constexpr (sizeof(R) == 4)
                bits = U(0x7fc00100u) + U(q);
            else
                bits = U(0x7ff8000000000100ULL) + U(q);
        }
        else
            return R(q);
        R value;
        std::memcpy(&value, &bits, sizeof(R));
        return value;
    };
    if constexpr (complex_v<T>)
    {
        R parts[2] = {part(k), part(k + 1)};
        T value;
        std::memcpy(&value, parts, sizeof(T));
        return value;
    }
    else
        return part(k);
}
template <class T> void bit_copy(DdlaHandle_t h)
{
    Segment a{19, 5, 7, true}, b{19, 6, 4, false};
    Matrix<T> x(h, a, 3, 5, 1, [](int k) { return raw_value<T>(k); });
    Matrix<T> y(h, b, 4, 2, 2, [](int k) { return yv<T>(k); });
    pcopy<T>(h, 19, x.data.data(), a.i, a.j, x.d, a.inc(x.d), y.data.data(), b.i, b.j, y.d,
             b.inc(y.d));
    y.check("pcopy NaN payload and signed zero", [](int k) { return raw_value<T>(k); }, true);
    x.unchanged("bit-copy input unchanged");
}
void invalid(DdlaHandle_t h)
{
    Segment s{19, 5, 7, true};
    Matrix<double> x(h, s, 3, 5, 1, [](int k) { return xv<double>(k); });
    for (int kind = 0; kind < 7; ++kind)
    {
        int d[9];
        std::copy(x.d, x.d + 9, d);
        const int *dx = d;
        const double *px = x.data.data();
        int n = s.n, i = s.i, inc = s.inc(d);
        bool last = h->myid == h->nprocs - 1;
        if (kind == 0 && last)
            dx = nullptr;
        if (kind == 1 && last)
            d[DDLA_MB_] = 0;
        if (kind == 2)
            i = 0;
        if (kind == 3)
            inc = 2;
        if (kind == 4)
            n = -1;
        if (kind == 5 && last)
            d[DDLA_N_] = 1;
        if (kind == 6 &&
            h->myprow_ == indxg2p(s.i - 1, x.d[DDLA_MB_], x.d[DDLA_RSRC_], h->nprows_) &&
            h->mypcol_ == indxg2p(s.j - 1, x.d[DDLA_NB_], x.d[DDLA_CSRC_], h->npcols_))
            px = nullptr;
        expect_invalid(h, "collective vector validation",
                       [&]
                       {
                           double result;
                           pasum<double>(h, n, px, i, s.j, dx, inc, result);
                       });
    }
    if (h->nprocs > 1)
    {
        expect_invalid(h, "mismatched valid counts",
                       [&]
                       {
                           double result;
                           pasum<double>(h, h->myid == 0 ? 0 : 1, x.data.data(), s.i, s.j, x.d,
                                         s.inc(x.d), result);
                       });
        bool caught = false;
        try
        {
            if (h->myid == 0)
            {
                double result;
                pasum<double>(h, 0, nullptr, s.i, s.j, x.d, s.inc(x.d), result);
            }
            else
            {
                float result;
                pasum<std::complex<float>>(h, 0, nullptr, s.i, s.j, x.d, s.inc(x.d), result);
            }
        }
        catch (const std::exception &)
        {
            caught = true;
        }
        require_close(h, "equal-size scalar mismatch agreed", caught ? 0 : 1, 0);
    }
    if (h->nprocs > 1)
    {
        for (int kind = 0; kind < 2; ++kind)
        {
            bool caught = false;
            try
            {
                double a = 3, b = 4, c = 0, t = 0, p[5] = {};
                if (h->myid == 0)
                    protg<double>(h, a, b, c, t);
                else if (kind == 0)
                    protmg<double>(h, a, b, c, t, p);
                else
                    pasum<double>(h, 0, nullptr, s.i, s.j, x.d, s.inc(x.d), c);
            }
            catch (const std::exception &)
            {
                caught = true;
            }
            require_close(h, "different Level1 operations rejected collectively", caught ? 0 : 1,
                          0);
        }
    }
    {
        double a = 3, b = 4, c = 0, t = 0;
        if (h->myid == h->nprocs - 1)
            h->communication_group_depth = 1;
        bool caught = false;
        try
        {
            protg<double>(h, a, b, c, t);
        }
        catch (const std::exception &)
        {
            caught = true;
        }
        h->communication_group_depth = 0;
        require_close(h, "rotation generator rejects active group collectively", caught ? 0 : 1, 0);
    }
    x.unchanged("rejections preserve input");
    double result;
    pasum<double>(h, s.n, x.data.data(), s.i, s.j, x.d, s.inc(x.d), result);
    require_close(h, "recovery after rejection", result > 0 ? 0 : 1, 0);
}
template <class T> void generators(DdlaHandle_t h)
{
    const T a0 = scalar<T>(3, 2), b0 = scalar<T>(4, -1);
    T a = h->myid == 0 ? a0 : T(-99), b = h->myid == 0 ? b0 : T(-98), s{};
    Real<T> c{};
    protg<T>(h, a, b, c, s);
    require_close(h, "protg normalization", std::abs(double(c * c + std::norm(s)) - 1),
                  tolerance<T>());
    require_close(h, "protg annihilation",
                  double(std::abs(c * b0 - conjugate(s) * a0)) /
                      (1 + double(std::abs(a0)) + double(std::abs(b0))),
                  tolerance<T>());
    require_close(h, "protg first result", error(a, c * a0 + s * b0), tolerance<T>());
    if constexpr (!complex_v<T>)
    {
        T d1 = h->myid == 0 ? T(2) : T(-1), d2 = h->myid == 0 ? T(3) : T(-1),
          x1 = h->myid == 0 ? T(4) : T(-1), y1 = h->myid == 0 ? T(5) : T(-1), param[5] = {};
        protmg<T>(h, d1, d2, x1, y1, param);
        // Weighted norm is preserved by the generated modified rotation.
        T oldx = 4, oldy = 5, flag = param[0], rx = oldx, ry = oldy;
        if (flag == T(-1))
        {
            rx = param[1] * oldx + param[3] * oldy;
            ry = param[2] * oldx + param[4] * oldy;
        }
        if (flag == T(0))
        {
            rx = oldx + param[3] * oldy;
            ry = param[2] * oldx + oldy;
        }
        if (flag == T(1))
        {
            rx = param[1] * oldx + oldy;
            ry = -oldx + param[4] * oldy;
        }
        require_close(h, "protmg weighted norm",
                      error(d1 * rx * rx + d2 * ry * ry, T(2 * 16 + 3 * 25)), tolerance<T>());
        require_close(h, "protmg annihilation", double(std::abs(ry)), tolerance<T>());
        require_close(h, "protmg x1", error(x1, rx), tolerance<T>());
    }
}
} // namespace
template <class F> F hook(const char *name)
{
    void *p = dlsym(RTLD_DEFAULT, name);
    F f = nullptr;
    static_assert(sizeof(p) == sizeof(f));
    std::memcpy(&f, &p, sizeof(f));
    if (!f)
        throw std::runtime_error(name);
    return f;
}
void allocation_checks(DdlaHandle_t h, bool memory, int order)
{
    Segment s{order, 1, 1, true};
    Matrix<double> x(h, s, 1, 64, 1, [](int k) { return xv<double>(k); }, true, order);
    Matrix<double> y(h, s, 1, 127, 2, [](int k) { return yv<double>(k); }, true, order);
    auto call = [&]
    { pcopy<double>(h, order, x.data.data(), 1, 1, x.d, 1, y.data.data(), 1, 1, y.d, 1); };
    if (memory)
    {
        hook<void (*)()>("level1_probe_memory_begin")();
        call();
        DDLA_CHECK(ddlaSynchronize(h));
        const auto peak = hook<std::size_t (*)()>("level1_probe_memory_peak")();
        const auto largest = hook<std::size_t (*)()>("level1_probe_memory_largest")();
        hook<void (*)()>("level1_probe_memory_end")();
        const int nx = ddla_test::n_loc(h, x.d), ny = ddla_test::n_loc(h, y.d);
        const std::size_t limit = 16ULL * (nx + ny + 1) * sizeof(double) + 4096;
        require_close(h, "workspace bounded by local vector size", peak <= limit ? 0 : 1, 0);
        std::cout << "LEVEL1_MEMORY rank=" << h->myid << " ranks=" << h->nprocs << " n=" << order
                  << " nx=" << nx << " ny=" << ny << " managed_peak=" << peak
                  << " largest=" << largest << " staging_a=" << h->host_buffer_capacities()[0]
                  << " staging_b=" << h->host_buffer_capacities()[1] << std::endl;
    }
    else
    {
        for (unsigned skip : {0u, 1u})
        {
            y.restore();
            DDLA_CHECK(ddlaSynchronize(h));
            if (!hook<int (*)()>("pblas_alloc_failure_prewarm")())
                throw std::runtime_error("allocation hook prewarm");
            if (h->myid == h->nprocs - 1)
                hook<void (*)(int, unsigned)>("level1_probe_fail_after")(1, skip);
            bool caught = false;
            try
            {
                call();
            }
            catch (const std::exception &)
            {
                caught = true;
            }
            hook<void (*)()>("pblas_alloc_failure_disarm")();
            unsigned fired = hook<unsigned (*)()>("pblas_alloc_failure_fired")();
            require_close(h, "allocation failure agreed", caught ? 0 : 1, 0);
            require_close(h, "backend allocation hook fired",
                          fired == unsigned(h->myid == h->nprocs - 1) ? 0 : 1, 0);
            y.unchanged("allocation failure preserves destination");
            call();
            y.check("recovery after allocation failure", [](int k) { return xv<double>(k); }, true);
        }
    }
    if (!memory)
    {
        y.restore();
        DDLA_CHECK(ddlaSynchronize(h));
        if (h->myid == h->nprocs - 1)
            hook<void (*)()>("level1_probe_copy_arm")();
        bool caught = false;
        try
        {
            call();
        }
        catch (const std::exception &)
        {
            caught = true;
        }
        const auto fired = hook<unsigned (*)()>("level1_probe_copy_fired")();
        require_close(h, "copy failure agreed", caught ? 0 : 1, 0);
        require_close(h, "copy failure hook reached real snapshot",
                      fired == unsigned(h->myid == h->nprocs - 1) ? 0 : 1, 0);
        y.unchanged("snapshot failure preserves destination");
        call();
    }
    y.check("memory/fault copy output", [](int k) { return xv<double>(k); }, true);
}
int main(int argc, char **argv)
{
    ddla_test_mpi_init(&argc, &argv);
    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    try
    {
        if (argc > 1)
        {
            DdlaHandle_t h = nullptr;
            DDLA_CHECK(ddlaInit(h, ddla_test::execution_backend));
            if (std::getenv("DDLA_LEVEL1_HOST_STAGED") && h->backend == DdlaBackend::GPU)
                DDLA_CHECK(ddlaSetCommunication(h, DdlaCommunication::HostStagedMPI));
            DDLA_CHECK(ddlaSet(h, MPI_COMM_WORLD, 1, p));
            const bool memory = std::string(argv[1]) == "--memory";
            allocation_checks(h, memory, memory ? std::atoi(argv[2]) : 513);
            DDLA_CHECK(ddlaDestroy(h));
            if (!rank)
                std::cout << "PBLAS_LEVEL1_PASS ranks=" << p << std::endl;
            MPI_Finalize();
            return 0;
        }
        std::vector<std::pair<int, int>> grids{{1, p}};
        if (p > 1)
            grids.push_back({p, 1});
        for (int r = 2; r * r <= p; ++r)
            if (p % r == 0)
            {
                grids.push_back({r, p / r});
                break;
            }
        for (char major : {'R', 'C'})
            for (auto [rows, cols] : grids)
            {
                DdlaHandle_t h = nullptr;
                DDLA_CHECK(ddlaInit(h, ddla_test::execution_backend));
                if (std::getenv("DDLA_LEVEL1_HOST_STAGED") && h->backend == DdlaBackend::GPU)
                    DDLA_CHECK(ddlaSetCommunication(h, DdlaCommunication::HostStagedMPI));
                DDLA_CHECK(ddlaSet(h, MPI_COMM_WORLD, rows, cols, major));
                if (!rank)
                    std::cout << "LEVEL1_GRID " << rows << 'x' << cols << " major=" << major
                              << std::endl;
                auto type = [&](auto v)
                {
                    using T = decltype(v);
                    for (bool row : {false, true})
                        reductions<T>(h, row);
                    reductions<T>(h, true, true);
                    for (bool xr : {false, true})
                        for (bool yr : {false, true})
                            binary<T>(h, xr, yr);
                    same_parent<T>(h);
                    generators<T>(h);
                    bit_copy<T>(h);
                };
                type(float{});
                type(double{});
                type(std::complex<float>{});
                type(std::complex<double>{});
                for (bool xr : {false, true})
                    for (bool yr : {false, true})
                        binary<int>(h, xr, yr);
                invalid(h);
                DDLA_CHECK(ddlaDestroy(h));
            }
        if (!rank)
            std::cout << "PBLAS_LEVEL1_PASS ranks=" << p << std::endl;
        MPI_Finalize();
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << "rank=" << rank << " " << e.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
}
