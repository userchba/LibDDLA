#include "BLAS/blas_impl.h"
#include "BLAS/gemm_mixed_cpu.h"
#include "ddla_stream.h"
#include "mpi_test_init.h"
#include "trtrm_test_common.h"
#include <omp.h>
#include <string>

using namespace trtrm_test;

namespace {
void require(bool ok, const char* what)
{
    if (!ok) throw std::runtime_error(what);
}

int default_team_size()
{
    int team = 0;
    #pragma omp parallel
    {
        #pragma omp single
        team = omp_get_num_threads();
    }
    return team;
}

// Reproduce the one-deep last panel of a mixed PGEMM. The next team
// must omit num_threads, as a threaded BLAS may rely on the default.
// omp_get_max_threads alone stays unchanged even when only one worker runs.
void check_serial_tail(DdlaHandle_t h, int threads)
{
    using Z = std::complex<double>;
    constexpr int m = 256, n = 768;
    std::vector<double> a(m,2);
    std::vector<Z> b(n,Z(1,-1)), c(m*n);
    gemm<double>(h,'N','N',m,n,1,Z(1),a.data(),m,b.data(),1,Z(0),c.data(),m);
    require(default_team_size() == threads,"serial mixed panel changed the next OpenMP team");
    require(std::all_of(c.begin(),c.end(),[](Z x){ return x==Z(2,-2); }),"bad serial mixed panel");
}

// Observe the scratch actually touched by the run, independently of the
// dispatch predicates. A serial fallback or an extra pack changes this.
template <typename T>
struct Scratch {
    static constexpr int guard = 32;
    const T marker = T(-999999);
    std::vector<T> storage;
    explicit Scratch(std::size_t bytes) : storage(bytes/sizeof(T)+2*guard,marker)
    {
        require(bytes && bytes%sizeof(T) == 0,"bad scratch size");
    }
    T* data() { return storage.data()+guard; }
    std::size_t used()
    {
        auto untouched = [&](T x){ return x == marker; };
        require(std::all_of(storage.begin(),storage.begin()+guard,untouched) &&
                std::all_of(storage.end()-guard,storage.end(),untouched),"scratch overrun");
        auto end = storage.end()-guard;
        while (end != storage.begin()+guard && untouched(end[-1])) --end;
        return end-(storage.begin()+guard);
    }
};

template <class T>
T stored(char op, T x)
{
    if constexpr (!std::is_arithmetic_v<T>) if (op == 'C') return std::conj(x);
    return x;
}

// Separable integer data give an exact, independent O(n^2) oracle. Vary
// both factors with k and sum only the intersection of the two triangles.
template <class T>
void triangle(DdlaHandle_t h, bool upper_a, char ta, bool upper_b, char tb, bool zero)
{
    constexpr int n = 519, lda = n+3, ldb = n+5, ldc = n+7;
    const char ua = upper_a == (ta == 'N') ? 'U' : 'L';
    const char ub = upper_b == (tb == 'N') ? 'U' : 'L';
    const T alpha = value<T>(1,-1), beta = zero ? T(0) : value<T>(-1,1);
    const T guard = value<T>(-813,15), old = value<T>(7,-5);
    std::vector<T> a(lda*n,poison<T>()), b(ldb*n,poison<T>()), c(ldc*(n+1),guard);
    auto row = [](int i){ return value<T>(i%7-3,i%3-1); };
    auto col = [](int j){ return value<T>(j%5-2,1-j%4); };
    int prefix[n+1] = {};
    for (int k=0; k<n; ++k) {
        const int x = 1+k%3, y = 2-k%5;
        prefix[k+1] = prefix[k]+x*y;
        for (int i=0; i<n; ++i) {
            if (upper_a ? i<=k : i>=k)
                a[ta=='N' ? i+k*lda : k+i*lda] = stored(ta,row(i)*T(x));
            if (upper_b ? k<=i : k>=i)
                b[tb=='N' ? k+i*ldb : i+k*ldb] = stored(tb,T(y)*col(i));
            if (upper_a!=upper_b || (upper_a ? i<=k : i>=k))
                c[i+k*ldc] = zero ? poison<T>() : old;
        }
    }
    std::size_t bytes = 0;
    blas_impl::trtrm_workspace_size<T>(h,n,&bytes);
    Scratch<T> work(bytes);
    blas_impl::trtrm_run<DdlaBackend::CPU,T>(h,ua,ta,ub,tb,n,alpha,a.data(),lda,
        b.data(),ldb,beta,c.data(),ldc,work.data(),bytes);
    const auto used = work.used();
    if (h->host_threads > 1) {
        // Last packed B diagonal starts at (n+512)*block, with a 7x7 tail.
        const int block = upper_a == upper_b || h->host_threads > 8 ? 64 : 128;
        require(used == (n+512)*block+7*7,"wrong TRTRM tile width or serial fallback");
    } else {
        // UU has two full panels, the largest is 512 x 256.
        require(used == (upper_a && upper_b ? 512 : n)*256,"expected serial TRTRM");
    }
    for (int j=0; j<=n; ++j) for (int i=0; i<ldc; ++i) {
        T expected = guard;
        if (i<n && j<n && (upper_a!=upper_b || (upper_a ? i<=j : i>=j))) {
            const int lo = std::max(upper_a ? i : 0,upper_b ? 0 : j);
            const int hi = std::min(upper_a ? n : i+1,upper_b ? j+1 : n);
            expected = alpha*row(i)*col(j)*T(prefix[hi]-prefix[lo])+beta*old;
        }
        require(c[i+j*ldc] == expected,"TRTRM value, opposite triangle or padding");
    }
}

template <class T>
void triangles(DdlaHandle_t h)
{
    triangle<T>(h,true,'N',true,'N',true);
    triangle<T>(h,false,'C',false,'T',false);
    triangle<T>(h,true,'T',false,'C',true);
    triangle<T>(h,false,'N',true,'C',false);
}

template <bool cr>
void mixed(DdlaHandle_t h, bool direct, int k, bool rebalance)
{
    using Z = std::complex<double>;
    using A = std::conditional_t<cr,Z,double>;
    using B = std::conditional_t<cr,double,Z>;
    const int t = h->host_threads;
    // The uneven grid starts with t+1 tiles. Use t even tiles for a
    // direct CR control that is independent of rebalancing.
    const int length = t*128 + (direct && !rebalance ? 0 : 1);
    const int m = cr ? length : 129, n = cr ? 129 : length;
    const int lda = m+1, ldb = k+2, ldc = m+3;
    const Z alpha = direct ? Z(2) : Z(1,-1), beta = direct ? Z(0) : Z(-1,1);
    const Z guard(-813,15), old(3,-5);
    std::vector<A> a(lda*k,poison<A>());
    std::vector<B> b(ldb*n,poison<B>());
    std::vector<Z> c(ldc*n,guard);
    int sum = 0;
    for (int l=0; l<k; ++l) {
        sum += (l%3+1)*(l%5-1);
        for (int i=0; i<m; ++i) a[i+l*lda] = value<A>(i%7-3,1)*A(l%3+1);
        for (int j=0; j<n; ++j) b[l+j*ldb] = value<B>(j%5-2,-2)*B(l%5-1);
    }
    for (int j=0; j<n; ++j) std::fill_n(c.data()+j*ldc,m,direct ? poison<Z>() : old);
    std::size_t bytes = 0;
    detail::mixed_gemm_cpu_workspace_size<double>(h,m,n,k,cr,&bytes);
    Scratch<double> work(bytes);
    detail::mixed_gemm_cpu<double>(h,'N','N',m,n,k,alpha,a.data(),lda,b.data(),ldb,
                                   beta,c.data(),ldc,true,work.data(),bytes);
    const auto used = work.used();
    if (direct) require(used == 0,"direct CR used packed scratch");
    else if (rebalance) {
        // t tiles of width 129 and panel depth 256, with one short tile.
        const int last = length-(t-1)*129;
        require(used == std::size_t(2*129*(t*(256+129)-129+last)),"mixed tiles did not rebalance");
    } else {
        // A final short tile can leave part of the last result slot intact.
        const int width = (length+t)/(t+1);
        const int depth = t == 1 ? k : 512;
        const std::size_t full = std::size_t(2)*t*width*(depth+129);
        const int unused = (t+1)*width-length;
        require(used <= full && used >= full-2*unused*129,"expected original mixed tiles");
    }
    for (int j=0; j<n; ++j) for (int i=0; i<ldc; ++i) {
        const Z expected = i<m ? alpha*Z(value<A>(i%7-3,1))*Z(value<B>(j%5-2,-2))*double(sum)+beta*old : guard;
        require(c[i+j*ldc] == expected,"mixed product value or padding");
    }
}
}

int main(int argc, char** argv)
{
    ddla_test_mpi_init(&argc,&argv);
    DdlaHandle_t h = nullptr;
    int result = 0;
    try {
        require(argc == 2,"expected one thread budget");
        const int threads = std::stoi(argv[1]);
        DDLA_CHECK(ddlaInit(h,DdlaBackend::CPU));
        DDLA_CHECK(ddlaSet(h,MPI_COMM_WORLD));
        require(h->host_threads == threads,"unexpected handle budget");
        const int team = default_team_size();
        require(team == threads,"unexpected OpenMP team size");
        check_serial_tail(h,team);
        triangles<float>(h);
        triangles<double>(h);
        triangles<std::complex<float>>(h);
        triangles<std::complex<double>>(h);
        mixed<false>(h,false,513,threads == 4);
        mixed<true>(h,false,513,threads == 4);
        mixed<true>(h,true,513,false);
        if (threads == 4) mixed<true>(h,true,513,true);
        if (threads == 8) {
            mixed<false>(h,false,2048,true);
            mixed<true>(h,false,2048,true);
            mixed<true>(h,true,2048,true);
        }
        std::cout << "CPU product tiles PASS threads=" << team << '\n';
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        result = 1;
    }
    if (h) ddlaDestroy(h);
    MPI_Finalize();
    return result;
}
