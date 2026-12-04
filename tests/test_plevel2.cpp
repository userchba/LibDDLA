#include "api_grid_test_common.h"
#include "ddla_stream.h"
#include <ddla/ddla_vector.h>
#include <cstring>

namespace {
using namespace ddla;
using namespace api_grid_test;

template <typename T>
T number(double re, double im = 0)
{
    if constexpr (std::is_arithmetic_v<T>) return T(re);
    else return T(typename T::value_type(re), typename T::value_type(im));
}

template <typename T>
T conjugate(T value, bool apply = true)
{
    if constexpr (std::is_arithmetic_v<T>) return value;
    else return apply ? std::conj(value) : value;
}

template <typename T>
struct Matrix {
    DdlaHandle_t h;
    int d[DDLA_DLEN_] = {};
    std::vector<T> global;
    ddla::vector<T> data;

    Matrix(DdlaHandle_t handle, int m, int n, int mb, int nb)
        : h(handle), global(std::size_t(m) * n, T(318)), data(h)
    {
        DDLA_CHECK(ddlaDescInit(d, h, m, n, mb, nb, h->nprows_-1, h->npcols_-1));
        d[DDLA_LLD_] += 2;
        data.resize(local_size(h, d));
    }

    T& entry(int i, int j) { return global[i + std::size_t(j)*d[DDLA_M_]]; }
    std::vector<T> local() {
        auto out = make_local<T>(h, d, [&](int r, int c) { return entry(r, c); });
        for (int c = 0; c < ddla_test::n_loc(h, d); ++c)
            for (int r = ddla_test::m_loc(h, d); r < d[DDLA_LLD_]; ++r)
                out[r + std::size_t(c)*d[DDLA_LLD_]] = T(-999);
        return out;
    }

    void send() {
        const auto source = local();
        upload(h, data.data(), source);
        DDLA_CHECK(ddlaSynchronize(h));
    }

    void verify(const std::string& name) {
        const auto expected = local();
        const auto actual = download(h, data.data(), expected.size());
        double error = 0;
        for (std::size_t k = 0; k < expected.size(); ++k) {
            if (std::memcmp(&expected[k], &actual[k], sizeof(T)) == 0) continue;
            const double e = std::abs(expected[k] - actual[k]);
            error = std::isfinite(e) ? std::max(e, error) : std::numeric_limits<double>::infinity();
        }
        require_close(h, name, error, 300 * std::numeric_limits<typename real_type<T>::type>::epsilon() * std::max(1, d[DDLA_M_]));
    }
};

template <typename T>
struct Vector : Matrix<T> {
    bool row;
    int i, j, inc;
    Vector(DdlaHandle_t h, int n, bool row_, bool one_row = false)
        : Matrix<T>(h, one_row ? 1 : (row_ ? 4 : n+3), row_ ? n+4 : 5, 3, 2),
          row(row_), i(one_row ? 1 : 2), j(3), inc(row ? this->d[DDLA_M_] : 1) {}
    T& at(int k) { return this->entry(i-1 + (row ? 0 : k), j-1 + (row ? k : 0)); }
};

template <typename T>
T value(int i, int j) { return number<T>(.0625 * (i + 2*j + 1), .03125 * (2*i - j)); }

template <typename T>
void general(DdlaHandle_t h, int m, int n)
{
    const T alpha = number<T>(.7, -.4), beta = number<T>(-.3, .2);
    Matrix<T> a(h, m+4, n+5, 3, 5);
    const int ia = 3, ja = 2;
    for (int c = 0; c < n; ++c)
        for (int r = 0; r < m; ++r) a.entry(ia-1+r, ja-1+c) = value<T>(r,c);
    a.send();
    for (char trans : {'N','T','C'}) {
        const int nx = trans == 'N' ? n : m, ny = trans == 'N' ? m : n;
        Vector<T> x(h, nx, trans != 'T', trans == 'N'), y(h, ny, trans == 'T');
        for (int k = 0; k < nx; ++k) x.at(k) = value<T>(k,2);
        for (int k = 0; k < ny; ++k) y.at(k) = value<T>(4,k);
        x.send(); y.send();
        pgemv<T>(h, trans, m, n, alpha, a.data.data(), ia, ja, a.d,
                 x.data.data(), x.i, x.j, x.d, x.inc, beta, y.data.data(), y.i, y.j, y.d, y.inc);
        for (int r = 0; r < ny; ++r) {
            T sum = 0;
            for (int k = 0; k < nx; ++k)
                sum += (trans == 'N' ? value<T>(r,k) :
                        conjugate(value<T>(k,r), trans == 'C')) * x.at(k);
            y.at(r) = alpha*sum + beta*y.at(r);
        }
        y.verify(std::string("PGEMV ") + trans);
        pgemv<T>(h, trans, m, n, T(0), nullptr, ia, ja, a.d,
                 nullptr, x.i, x.j, x.d, x.inc, T(0), y.data.data(), y.i, y.j, y.d, y.inc);
        for (int k = 0; k < ny; ++k) y.at(k) = T(0);
        y.verify("PGEMV zero alpha and beta");
    }
    Vector<T> x(h,m,false), y(h,n,true);
    for (int k = 0; k < m; ++k) x.at(k) = value<T>(1,k);
    for (int k = 0; k < n; ++k) y.at(k) = value<T>(k,2);
    x.send(); y.send();
    for (int adjoint = 0; adjoint < (std::is_arithmetic_v<T> ? 1 : 2); ++adjoint) {
        if constexpr (std::is_arithmetic_v<T>)
            pger<T>(h, m,n,alpha,x.data.data(),x.i,x.j,x.d,x.inc,y.data.data(),y.i,y.j,y.d,y.inc,
                    a.data.data(),ia,ja,a.d);
        else if (adjoint)
            pgerc<T>(h, m,n,alpha,x.data.data(),x.i,x.j,x.d,x.inc,y.data.data(),y.i,y.j,y.d,y.inc,
                     a.data.data(),ia,ja,a.d);
        else
            pgeru<T>(h, m,n,alpha,x.data.data(),x.i,x.j,x.d,x.inc,y.data.data(),y.i,y.j,y.d,y.inc,
                     a.data.data(),ia,ja,a.d);
        for (int c = 0; c < n; ++c)
            for (int r = 0; r < m; ++r)
                a.entry(ia-1+r,ja-1+c) += alpha*x.at(r)*conjugate(y.at(c),adjoint);
        a.verify("PGER/U/C");
    }
}

template <typename T>
void structured(DdlaHandle_t h, int n, char uplo)
{
    constexpr bool complex = !std::is_arithmetic_v<T>;
    const T nan = number<T>(std::numeric_limits<double>::quiet_NaN());
    const T alpha = number<T>(.4,.7);
    const int ia = 2, ja = 4;
    Matrix<T> a(h,n+4,n+5,3,5);
    Vector<T> x(h,n,false), y(h,n,true);
    auto selected = [&](int r,int c) { return uplo == 'L' ? r >= c : r <= c; };
    auto A = [&](int r,int c) -> T& { return a.entry(ia-1+r,ja-1+c); };
    for (int c = 0; c < n; ++c)
        for (int r = 0; r < n; ++r)
            A(r,c) = selected(r,c) ? (r == c ? number<T>(4.0,7.0) : value<T>(r,c)) : nan;
    for (int k = 0; k < n; ++k) { x.at(k) = value<T>(k,1); y.at(k) = nan; }
    a.send(); x.send(); y.send();
    if constexpr (complex)
        phemv<T>(h,uplo,n,alpha,a.data.data(),ia,ja,a.d,x.data.data(),x.i,x.j,x.d,x.inc,
                 T(0),y.data.data(),y.i,y.j,y.d,y.inc);
    else
        psymv<T>(h,uplo,n,alpha,a.data.data(),ia,ja,a.d,x.data.data(),x.i,x.j,x.d,x.inc,
                 T(0),y.data.data(),y.i,y.j,y.d,y.inc);
    for (int r = 0; r < n; ++r) {
        T sum = 0;
        for (int c = 0; c < n; ++c) {
            const T ac = r == c ? T(std::real(A(r,c))) :
                         selected(r,c) ? A(r,c) : conjugate(A(c,r));
            sum += ac*x.at(c);
        }
        y.at(r) = alpha*sum;
    }
    y.verify("PSYMV/PHEMV");
    for (int k = 0; k < n; ++k) y.at(k) = value<T>(3,k);
    y.send();
    const auto real_alpha = std::real(alpha);
    if constexpr (complex)
        pher<T>(h,uplo,n,real_alpha,x.data.data(),x.i,x.j,x.d,x.inc,a.data.data(),ia,ja,a.d);
    else
        psyr<T>(h,uplo,n,real_alpha,x.data.data(),x.i,x.j,x.d,x.inc,a.data.data(),ia,ja,a.d);
    for (int c = 0; c < n; ++c)
        for (int r = 0; r < n; ++r) if (selected(r,c)) {
            A(r,c) += real_alpha*x.at(r)*conjugate(x.at(c));
            if (r == c) A(r,c) = T(std::real(A(r,c)));
        }
    a.verify("PSYR/PHER");
    if constexpr (complex)
        pher2<T>(h,uplo,n,alpha,x.data.data(),x.i,x.j,x.d,x.inc,y.data.data(),y.i,y.j,y.d,y.inc,a.data.data(),ia,ja,a.d);
    else
        psyr2<T>(h,uplo,n,alpha,x.data.data(),x.i,x.j,x.d,x.inc,y.data.data(),y.i,y.j,y.d,y.inc,a.data.data(),ia,ja,a.d);
    for (int c = 0; c < n; ++c)
        for (int r = 0; r < n; ++r) if (selected(r,c)) {
            A(r,c) += alpha*x.at(r)*conjugate(y.at(c)) +
                      conjugate(alpha)*y.at(r)*conjugate(x.at(c));
            if (r == c) A(r,c) = T(std::real(A(r,c)));
        }
    a.verify("PSYR2/PHER2");
    for (char diag : {'N','U'}) {
        for (int c = 0; c < n; ++c)
            for (int r = 0; r < n; ++r)
                A(r,c) = selected(r,c) ? (r == c ? (diag == 'U' ? nan : number<T>(2,.5)) :
                         T(.1)*value<T>(r,c)) : nan;
        a.send();
        for (char trans : {'N','T','C'}) {
            for (int k = 0; k < n; ++k) y.at(k) = x.at(k);
            y.send();
            ptrmv<T>(h,uplo,trans,diag,n,a.data.data(),ia,ja,a.d,y.data.data(),y.i,y.j,y.d,y.inc);
            for (int r = 0; r < n; ++r) {
                T sum = 0;
                for (int k = 0; k < n; ++k) {
                    const int i = trans == 'N' ? r : k, j = trans == 'N' ? k : r;
                    if (selected(i,j)) sum += (i == j && diag == 'U' ? T(1) :
                        conjugate(A(i,j),trans == 'C'))*x.at(k);
                }
                y.at(r) = sum;
            }
            y.verify("PTRMV");
            ptrsv<T>(h,uplo,trans,diag,n,a.data.data(),ia,ja,a.d,y.data.data(),y.i,y.j,y.d,y.inc);
            for (int k = 0; k < n; ++k) y.at(k) = x.at(k);
            y.verify("PTRSV");
        }
    }
}

void argument_checks(DdlaHandle_t h)
{
    if (indxg2p(std::numeric_limits<int>::max() - 1, 1, 2, 3) != 2)
        throw std::runtime_error("wrong owner for a large global index");
    const int large_block = 1 << 30;
    if (num_loc(1, large_block, 0, 0, 4) != 1 ||
        num_loc(1, large_block, 3, 0, 4) != 0 ||
        indxg2l(large_block + 1, large_block, 4) != 1 ||
        indxl2g(1, large_block, 0, 3, 4) != large_block + 1)
        throw std::runtime_error("incorrect large block-cycle mapping");
    int d[DDLA_DLEN_];
    DDLA_CHECK(ddlaDescInit(d, h, 1, 1, large_block, large_block, 0, 0));
    const bool owns = h->myprow_ == 0 && h->mypcol_ == 0;
    ddla::vector<double> a(h, owns ? 3 : 0);
    double* A = a.data();
    double* x = owns ? A + 1 : nullptr;
    double* y = owns ? A + 2 : nullptr;
    if (owns) {
        const double v[] = {2, 3, 4};
        DDLA_CHECK(ddlaMemcpy(h, A, v, sizeof(v)));
        DDLA_CHECK(ddlaSynchronize(h));
    }
    pgemv<double>(h,'N',1,1,1.,A,1,1,d,x,1,1,d,1,1.,y,1,1,d,1);
    const auto result = download(h,y,owns ? 1 : 0);
    require_close(h,"null operands on empty ranks",owns ? std::abs(result[0] - 10.) : 0.,0.);
    double dot = 0;
    pdot<double>(h, 1, A, 1, 1, d, 1, x, 1, 1, d, 1, dot);
    require_close(h, "PDOT with an oversized block cycle", std::abs(dot - 6.), 0.);
    pger<double>(h,1,1,1.,x,1,1,d,1,y,1,1,d,1,A,1,1,d);
    const auto updated = download(h,A,owns ? 1 : 0);
    require_close(h,"two-input update on empty owners",owns ? std::abs(updated[0] - 32.) : 0.,0.);
    auto rejects = [&](const char* name, auto call) {
        bool caught = false;
        try { call(); } catch (const std::exception&) { caught = true; }
        require_close(h, name, caught ? 0. : 1., 0.);
    };
    rejects("reject missing owned input", [&] {
        pgemv<double>(h,'N',1,1,1.,nullptr,1,1,d,x,1,1,d,1,1.,y,1,1,d,1);
    });
    rejects("reject invalid vector increment", [&] {
        pgemv<double>(h,'N',1,1,1.,A,1,1,d,x,1,1,d,2,1.,y,1,1,d,1);
    });
    pgemv<double>(h,'N',1,1,0.,nullptr,1,1,d,nullptr,1,1,d,1,1.,nullptr,1,1,d,1);
    pgemv<double>(h,'N',0,0,1.,nullptr,2,2,d,nullptr,2,2,d,1,1.,nullptr,2,2,d,1);
}

template <typename T>
void suite(DdlaHandle_t h, int m, int n)
{
    general<T>(h,m,n);
    for (char uplo : {'L','U'}) structured<T>(h,n,uplo);
}
} // namespace

int main(int argc, char** argv)
{
    auto backend = ddla::DdlaBackend::CPU;
    bool staged = false;
    int arguments = 1;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--gpu") backend = ddla::DdlaBackend::GPU;
        else if (std::string(argv[i]) == "--staged") staged = true;
        else argv[arguments++] = argv[i];
    }
    argc = arguments;
    return api_grid_test::run_grid_test(argc, argv, "PBLAS level 2",
        [staged](ddla::DdlaHandle_t h, const api_grid_test::Shape& shape) {
            if (ddlaGetBackend(h) == DdlaBackend::GPU &&
                (staged || !ddlaCommunicationAvailable(h, DdlaCommunication::CCL))) {
                DDLA_CHECK(ddlaSetCommunication(h, DdlaCommunication::HostStagedMPI));
            }
            argument_checks(h);
            suite<float>(h,shape.m,shape.n);
            suite<double>(h,shape.m,shape.n);
            suite<std::complex<float>>(h,shape.m,shape.n);
            suite<std::complex<double>>(h,shape.m,shape.n);
        }, backend);
}
