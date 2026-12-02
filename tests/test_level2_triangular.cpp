#include "matrix_test_common.h"
#include "mpi_test_init.h"
#include <ddla/ddla_vector.h>

namespace {
template <class T>
ddla::vector<T> upload(DdlaHandle_t h, const std::vector<T>& values)
{
    ddla::vector<T> result(h, values.size());
    DDLA_CHECK(ddlaMemcpy(h, result.data(), values.data(), values.size() * sizeof(T)));
    return result;
}

template <class T>
void verify(const char* routine, const ddla::vector<T>& values, const std::vector<T>& expected)
{
    std::vector<T> actual(expected.size());
    DDLA_CHECK(ddlaMemcpy(values.handle(), actual.data(), values.data(), actual.size() * sizeof(T)));
    DDLA_CHECK(ddlaSynchronize(values.handle()));
    using R = typename real_type<T>::type;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        const double err = std::abs(wide(actual[i]) - wide(expected[i]));
        if (!(err <= 64 * std::numeric_limits<R>::epsilon() * std::max(1., std::abs(wide(expected[i])))))
            throw std::runtime_error(std::string(routine) + " mismatch at element " + std::to_string(i));
    }
}

int offset(int i, int length, int inc)
{
    return inc > 0 ? i * inc : (length - 1 - i) * -inc;
}

template <class T>
T coefficient(const std::vector<T>& full, int lda, int i, int j, char trans)
{
    T a = trans == 'N' ? full[i + lda*j] : full[j + lda*i];
    if constexpr (!std::is_floating_point_v<T>)
        if (trans == 'C') a = std::conj(a);
    return a;
}

template <class T>
void triangular_case(DdlaHandle_t h, char storage, char uplo, char trans, char diag)
{
    constexpr int n = 5, k = 1, inc = -2;
    const bool band = storage == 'B', packed = storage == 'P';
    const int lda = band ? k + 3 : n + 2;
    const T poison = scalar<T>(std::numeric_limits<double>::quiet_NaN());
    std::vector<T> a(packed ? n * (n + 1) / 2 : lda * n, poison), full(n*n);
    int packed_index = 0;
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < n; ++i) {
            if ((uplo == 'U' ? i > j : i < j) || (band && std::abs(i - j) > k)) continue;
            T v = value<T>(i,j,5) * T(0.25);
            if (i == j) v = diag == 'U' ? T(1) : scalar<T>(1.25,0.125);
            full[i + n*j] = v;
            const int row = band ? (uplo == 'U' ? k + i - j : i - j) : i;
            const int pos = packed ? packed_index++ : row + lda*j;
            if (i != j || diag != 'U') a[pos] = v;
        }
    }
    std::vector<T> x(2*n, T(-17));
    for (int i = 0; i < n; ++i) x[offset(i,n,inc)] = value<T>(i,0,2);
    auto b = x;
    for (int i = 0; i < n; ++i) {
        T sum = 0;
        for (int j = 0; j < n; ++j) sum += coefficient(full,n,i,j,trans) * x[offset(j,n,inc)];
        b[offset(i,n,inc)] = sum;
    }

    auto A = upload(h, a);
    if (band || packed) {
        auto v = upload(h, x);
        if (band) tbmv(h,uplo,trans,diag,n,k,A.data(),lda,v.data(),inc);
        else tpmv(h,uplo,trans,diag,n,A.data(),v.data(),inc);
        verify(band ? "tbmv" : "tpmv", v, b);
    }
    auto rhs = upload(h, b);
    if (band) tbsv(h,uplo,trans,diag,n,k,A.data(),lda,rhs.data(),inc);
    else if (packed) tpsv(h,uplo,trans,diag,n,A.data(),rhs.data(),inc);
    else trsv(h,uplo,trans,diag,n,A.data(),lda,rhs.data(),inc);
    verify(band ? "tbsv" : packed ? "tpsv" : "trsv", rhs, x);
}

template <class T>
void multiply_case(DdlaHandle_t h, char trans, bool band)
{
    constexpr int m = 4, n = 6, kl = 1, ku = 2, batch = 3, incx = -2, incy = 3;
    const int lda = (band ? kl + ku + 1 : m) + 2;
    const int lx = trans == 'N' ? n : m, ly = trans == 'N' ? m : n;
    const int sa = lda*n + 3, sx = 2*lx + 2, sy = 3*ly + 2;
    const T alpha = scalar<T>(0.75,-0.25), beta = scalar<T>(-0.5,0.25);
    const T poison = scalar<T>(std::numeric_limits<double>::quiet_NaN());
    std::vector<T> a(sa*batch,poison), x(sx*batch,T(13)), y(sy*batch,T(-11)), expected = y;
    for (int q = 0; q < batch; ++q) {
        std::vector<T> full(m*n);
        for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i) {
            if (band && (i - j > kl || j - i > ku)) continue;
            full[i + j*m] = value<T>(i,j,4+q);
            a[q*sa + (band ? ku+i-j : i) + lda*j] = full[i + j*m];
        }
        for (int j = 0; j < lx; ++j) x[q*sx + offset(j,lx,incx)] = value<T>(j,0,q+3);
        for (int i = 0; i < ly; ++i) {
            const int idx = q*sy + i*incy;
            y[idx] = value<T>(0,i,q+1);
            T sum = 0;
            for (int j = 0; j < lx; ++j)
                sum += coefficient(full,m,i,j,trans) * x[q*sx + offset(j,lx,incx)];
            expected[idx] = alpha*sum + beta*y[idx];
        }
    }
    auto A = upload(h,a), X = upload(h,x), Y = upload(h,y);
    if (band) {
        for (int q = 0; q < batch; ++q)
            gbmv(h,trans,m,n,kl,ku,alpha,A.data()+q*sa,lda,X.data()+q*sx,incx,
                 beta,Y.data()+q*sy,incy);
        verify("gbmv", Y, expected);
        return;
    }
    gemvStridedBatched(h,trans,m,n,alpha,A.data(),lda,sa,X.data(),incx,sx,beta,Y.data(),incy,sy,batch);
    verify("gemvStridedBatched", Y, expected);

    DDLA_CHECK(ddlaMemcpy(h,Y.data(),y.data(),y.size()*sizeof(T)));
    std::vector<const T*> ap(batch), xp(batch);
    std::vector<T*> yp(batch);
    for (int q = 0; q < batch; ++q) {
        const int i = batch - q - 1;
        ap[q] = A.data()+i*sa;
        xp[q] = X.data()+i*sx;
        yp[q] = Y.data()+i*sy;
    }
    auto Ap = upload(h,ap), Xp = upload(h,xp);
    auto Yp = upload(h,yp);
    gemvBatched(h,trans,m,n,alpha,Ap.data(),lda,Xp.data(),incx,beta,Yp.data(),incy,batch);
    verify("gemvBatched", Y, expected);
}

void invalid_strides(DdlaHandle_t h)
{
    ddla::vector<float> x(h,3), a(h,3), y(h,3);
    for (long long stride : {0LL, std::numeric_limits<long long>::max(),
                             std::numeric_limits<long long>::min()}) {
        bool caught = false;
        try {
            gemvStridedBatched(h,'N',1,1,1.f,a.data(),1,stride,x.data(),1,1,0.f,y.data(),1,1,3);
        } catch (const std::invalid_argument&) { caught = true; }
        if (!caught) throw std::runtime_error("gemvStridedBatched accepted an invalid batch stride");
    }
}

template <class T>
void ger_case(DdlaHandle_t h)
{
    constexpr int m = 4, n = 3, lda = 6;
    std::vector<T> a(lda*n,T(-4)), x(2*m), y(3*n);
    const T alpha = T(0.5);
    auto expected = a;
    for (int i = 0; i < m; ++i) x[2*i] = T(i + 1);
    for (int j = 0; j < n; ++j) y[3*j] = T(j + 2);
    for (int j = 0; j < n; ++j) for (int i = 0; i < m; ++i)
        expected[i+j*lda] += alpha*x[offset(i,m,-2)]*y[3*j];
    auto A = upload(h,a), X = upload(h,x), Y = upload(h,y);
    ger(h,m,n,alpha,X.data(),-2,Y.data(),3,A.data(),lda);
    verify("ger", A, expected);
}

template <class T>
void run(DdlaHandle_t h)
{
    for (char trans : {'N','T','C'}) {
        multiply_case<T>(h,trans,true);
        multiply_case<T>(h,trans,false);
        for (char uplo : {'L','U'}) for (char diag : {'N','U'})
            for (char storage : {'B','P','F'}) triangular_case<T>(h,storage,uplo,trans,diag);
    }
    if constexpr (std::is_floating_point_v<T>) ger_case<T>(h);
}
} // namespace

int main(int argc, char** argv)
{
    ddla_test_mpi_init(&argc,&argv);
    try {
        const bool gpu = argc > 1 && (std::string(argv[1]) == "--gpu" || std::string(argv[1]) == "gpu");
        DdlaHandle_t h = nullptr;
        DDLA_CHECK(ddlaInit(h,gpu ? DdlaBackend::GPU : DdlaBackend::CPU));
        DDLA_CHECK(ddlaSet(h,MPI_COMM_SELF,1,1));
        invalid_strides(h);
        run<float>(h); run<double>(h);
        run<std::complex<float>>(h); run<std::complex<double>>(h);
        DDLA_CHECK(ddlaDestroy(h));
        std::cout << "LEVEL2_TRIANGULAR_PASS backend=" << (gpu ? "gpu" : "cpu") << std::endl;
        MPI_Finalize();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        MPI_Abort(MPI_COMM_WORLD,1);
        return 1;
    }
}
