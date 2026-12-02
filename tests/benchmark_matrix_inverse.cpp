#include "api_grid_test_common.h"
#include "ddla_stream.h"
#include "inverse_benchmark_affinity.h"
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <ddla/ddla_vector.h>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#if DDLA_HAS_GPU
#include "ddla_connector.h"
#endif
#ifndef DDLA_BENCH_HAS_SCALAPACK
#define DDLA_BENCH_HAS_SCALAPACK 0
#endif

using namespace ddla;
using namespace api_grid_test;
namespace allocation_probe
{
std::atomic<bool> active{false};
std::mutex mutex;
std::map<void *, std::size_t> sizes;
std::size_t live = 0, peak = 0, largest = 0;
template <class F> F next(F self)
{
    void *p = nullptr;
    std::memcpy(&p, &self, sizeof(p));
    Dl_info i{};
    if (!dladdr(p, &i) || !i.dli_sname)
        std::abort();
    p = dlsym(RTLD_NEXT, i.dli_sname);
    F f = nullptr;
    std::memcpy(&f, &p, sizeof(f));
    if (!f)
        std::abort();
    return f;
}
void begin()
{
    std::lock_guard<std::mutex> lock(mutex);
    sizes.clear();
    live = peak = largest = 0;
    active = true;
}
std::array<std::size_t, 3> end()
{
    active = false;
    std::lock_guard<std::mutex> lock(mutex);
    return {peak, largest, live};
}
} // namespace allocation_probe
namespace ddla
{
ddlaStatus_t ddlaMalloc(const DdlaHandle_t &h, void **p, std::size_t n)
{
    using F = ddlaStatus_t (*)(const DdlaHandle_t &, void **, std::size_t);
    static F f = allocation_probe::next<F>(&ddlaMalloc);
    auto s = f(h, p, n);
    if (allocation_probe::active && s == ddlaStatus_t::DDLA_STATUS_SUCCESS && n)
    {
        std::lock_guard<std::mutex> lock(allocation_probe::mutex);
        allocation_probe::sizes[*p] = n;
        allocation_probe::live += n;
        allocation_probe::peak = std::max(allocation_probe::peak, allocation_probe::live);
        allocation_probe::largest = std::max(allocation_probe::largest, n);
    }
    return s;
}
ddlaStatus_t ddlaFree(const DdlaHandle_t &h, void *p)
{
    using F = ddlaStatus_t (*)(const DdlaHandle_t &, void *);
    static F f = allocation_probe::next<F>(&ddlaFree);
    if (allocation_probe::active && p)
    {
        std::lock_guard<std::mutex> lock(allocation_probe::mutex);
        auto i = allocation_probe::sizes.find(p);
        if (i != allocation_probe::sizes.end())
        {
            allocation_probe::live -= i->second;
            allocation_probe::sizes.erase(i);
        }
    }
    return f(h, p);
}
} // namespace ddla

#if DDLA_BENCH_HAS_SCALAPACK
extern "C"
{
    void Cblacs_get(int, int, int *);
    void Cblacs_gridinit(int *, const char *, int, int);
    void Cblacs_gridexit(int);
    void descinit_(int *, const int *, const int *, const int *, const int *, const int *,
                   const int *, const int *, const int *, int *);
#define SCALAR(P, T)                                                                               \
    void P##getrf_(const int *, const int *, T *, const int *, const int *, const int *, int *,    \
                   int *);                                                                         \
    void P##getri_(const int *, T *, const int *, const int *, const int *, const int *, T *,      \
                   const int *, int *, const int *, int *);                                        \
    void P##trtri_(const char *, const char *, const int *, T *, const int *, const int *,         \
                   const int *, int *);                                                            \
    void P##potri_(const char *, const int *, T *, const int *, const int *, const int *, int *);
    SCALAR(pd, double)
    SCALAR(pz, std::complex<double>)
#undef SCALAR
}
template <class T> struct Sca;
#define SCALAR(T, P)                                                                               \
    template <> struct Sca<T>                                                                      \
    {                                                                                              \
        static void factor(int n, T *a, const int *d, int *p, int &info)                           \
        {                                                                                          \
            int one = 1;                                                                           \
            P##getrf_(&n, &n, a, &one, &one, d, p, &info);                                         \
        }                                                                                          \
        static void inverse(int n, T *a, const int *d, const int *p, T *w, int nw, int *iw,        \
                            int ni, int &info)                                                     \
        {                                                                                          \
            int one = 1;                                                                           \
            P##getri_(&n, a, &one, &one, d, p, w, &nw, iw, &ni, &info);                            \
        }                                                                                          \
        static void triangle(int n, T *a, const int *d, int &info)                                 \
        {                                                                                          \
            int one = 1;                                                                           \
            P##trtri_("U", "N", &n, a, &one, &one, d, &info);                                      \
        }                                                                                          \
        static void positive(int n, T *a, const int *d, int &info, char uplo = 'L')                    \
        {                                                                                          \
            int one = 1;                                                                           \
            P##potri_(&uplo, &n, a, &one, &one, d, &info);                                           \
        }                                                                                          \
    };
SCALAR(double, pd)
SCALAR(std::complex<double>, pz)
#undef SCALAR

extern "C"
{
#define SOLVES(P, T)                                                                               \
    void P##getrs_(const char *, const int *, const int *, const T *, const int *, const int *,    \
                   const int *, const int *, T *, const int *, const int *, const int *, int *);   \
    void P##trtrs_(const char *, const char *, const char *, const int *, const int *, const T *,  \
                   const int *, const int *, const int *, T *, const int *, const int *,           \
                   const int *, int *);                                                            \
    void P##potrs_(const char *, const int *, const int *, const T *, const int *, const int *,    \
                   const int *, T *, const int *, const int *, const int *, int *);
    SOLVES(pd, double)
    SOLVES(pz, std::complex<double>)
#undef SOLVES
}
template <class T> struct ScaSolve;
#define SOLVES(T, P)                                                                               \
    template <> struct ScaSolve<T>                                                                 \
    {                                                                                              \
        static void run(const std::string &family, int n, int r, const T *a, const int *da,        \
                        const int *p, T *b, const int *db, int &info,                               \
                        char potri_uplo = 'L')                                                     \
        {                                                                                          \
            int one = 1;                                                                           \
            if (family == "trtri")                                                                 \
                P##trtrs_("U", "N", "N", &n, &r, a, &one, &one, da, b, &one, &one, db, &info);     \
            else if (family == "potri")                                                            \
                P##potrs_(&potri_uplo, &n, &r, a, &one, &one, da, b, &one, &one, db, &info);               \
            else                                                                                   \
                P##getrs_("N", &n, &r, a, &one, &one, da, p, b, &one, &one, db, &info);            \
        }                                                                                          \
    };
SOLVES(double, pd)
SOLVES(std::complex<double>, pz)
#undef SOLVES
#endif

namespace
{
template <class T> T value(double re, double im = 0)
{
    if constexpr (std::is_same_v<T, double>)
        return re;
    else
        return T(re, im);
}
template <class T> T conj_value(T x)
{
    if constexpr (std::is_same_v<T, double>)
        return x;
    else
        return std::conj(x);
}
std::uint64_t hash(int i, int j)
{
    std::uint64_t v =
        std::uint64_t(i + 1) * 0x9e3779b97f4a7c15ULL + std::uint64_t(j + 1) * 0xbf58476d1ce4e5b9ULL;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ULL;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebULL;
    return v ^ (v >> 31);
}
template <class T> T small(int i, int j, int n)
{
    auto v = hash(i, j);
    return value<T>((double(v & 65535) / 65536 - .5) * .025 / std::sqrt(double(n)),
                    (double((v >> 16) & 65535) / 65536 - .5) * .025 / std::sqrt(double(n)));
}
template <class T> T entry(int i, int j, int n, int nb, const std::string &family)
{
    if (family == "trtri")
        return i <= j ? (i == j ? T(2 + .001 * (i % 17)) : small<T>(i, j, n)) : T(0);
    if (family == "potri")
    {
        if (i == j)
            return T(3 + .001 * (i % 17));
        return i > j ? small<T>(i, j, n) : conj_value(small<T>(j, i, n));
    }
    int r = i;
    if (family == "getri")
        r = (i + n / 3 + 1) % n;
    if (family == "getri_bpiv")
    {
        const int k = i / nb * nb, w = std::min(nb, n - k);
        r = k + (i - k + 1) % w;
    }
    return r == j ? T(3 + .001 * (r % 17)) : small<T>(r, j, n);
}
template <class T> T probe_value(int i, int j)
{
    return value<T>((i * 17 + j * 13) % 43 / 43. - .5, (i * 7 + j * 19) % 47 / 47. - .5);
}
void require_all(DdlaHandle_t h, bool okay, const char *name)
{
    int bad = !okay;
    MPI_Allreduce(MPI_IN_PLACE, &bad, 1, MPI_INT, MPI_MAX, h->comm);
    if (bad)
        throw std::runtime_error(name);
}
struct Options
{
    int nb = 128, repeats = 3, pr = 0, pc = 0;
    std::vector<int> sizes{512, 2048, 4096, 8192};
    std::string type = "both";
    char potri_uplo = 'L';
};
Options options(int argc, char **argv, int p)
{
    Options o;
    o.pr = 1;
    o.pc = p;
    for (int r = 1; r * r <= p; ++r)
        if (p % r == 0)
        {
            o.pr = r;
            o.pc = p / r;
        }
    for (int i = 1; i < argc; ++i)
    {
        std::string k = argv[i];
        if (i + 1 == argc)
            throw std::runtime_error("option missing value");
        std::string v = argv[++i];
        if (k == "--sizes")
        {
            o.sizes.clear();
            std::stringstream s(v);
            std::string x;
            while (std::getline(s, x, ','))
                o.sizes.push_back(std::stoi(x));
        }
        else if (k == "--type")
            o.type = v;
        else if (k == "--potri-uplo")
        {
            if (v != "U" && v != "L")
                throw std::runtime_error("--potri-uplo expects U or L");
            o.potri_uplo = v[0];
        }
        else if (k == "--nb")
            o.nb = std::stoi(v);
        else if (k == "--repeats")
            o.repeats = std::stoi(v);
        else if (k == "--grid")
        {
            auto q = v.find('x');
            o.pr = std::stoi(v.substr(0, q));
            o.pc = std::stoi(v.substr(q + 1));
        }
        else
            throw std::runtime_error("unknown option");
    }
    if (o.pr * o.pc != p || o.nb < 1 || o.repeats < 1 ||
        std::any_of(o.sizes.begin(), o.sizes.end(), [](int n) { return n < 1; }))
        throw std::runtime_error("invalid benchmark dimensions");
    return o;
}
template <class T> struct Matrix
{
    DdlaHandle_t h;
    int d[9];
    std::size_t count;
    ddla::vector<T> a;
    Matrix(DdlaHandle_t handle, int m, int n, int nb) : h(handle), a(handle)
    {
        DDLA_CHECK(ddlaDescInit(d, h, m, n, nb, nb, 0, 0));
        count = local_size(h, d);
        a.resize(count);
    }
    template <class F> void fill(F f)
    {
        auto x = make_local<T>(h, d, f);
        upload(h, a.data(), x);
    }
    void copy(const Matrix &x)
    {
        DDLA_CHECK(ddlaMemcpy(h, a.data(), x.a.data(), count * sizeof(T)));
    }
};

template <class Fn> double timed(DdlaHandle_t h, Fn f)
{
    DDLA_CHECK(ddlaSynchronize(h));
    MPI_Barrier(h->comm);
    double t = MPI_Wtime();
    f();
    DDLA_CHECK(ddlaSynchronize(h));
    double local = MPI_Wtime() - t, all = 0;
    MPI_Allreduce(&local, &all, 1, MPI_DOUBLE, MPI_MAX, h->comm);
    if (!(all > 0 && std::isfinite(all)))
        throw std::runtime_error("invalid timing");
    return all;
}
double median(std::vector<double> x)
{
    std::sort(x.begin(), x.end());
    return x[x.size() / 2];
}
void sample(DdlaHandle_t h, const char *type, const std::string &family,
            const std::string &operation, int n, int nb, int nrhs, int rep, double t, double flops)
{
    if (h->myid)
        return;
    std::cout << "INVERSE_SAMPLE backend=" << (h->backend == DdlaBackend::CPU ? "cpu" : "cuda")
              << " type=" << type << " family=" << family << " op=" << operation << " n=" << n
              << " nb=" << nb << " nrhs=" << nrhs << " ranks=" << h->nprocs << " pr=" << h->nprows_
              << " pc=" << h->npcols_ << " threads="
              << (std::getenv("OPENBLAS_NUM_THREADS") ? std::getenv("OPENBLAS_NUM_THREADS") : "0")
              << " rep=" << rep << " seconds=" << std::setprecision(14) << t
              << " gflops=" << flops / t / 1e9 << std::endl;
}
void summary(DdlaHandle_t h, const char *type, const std::string &family,
             const std::string &operation, int n, int nb, int nrhs,
             const std::vector<double> &times)
{
    if (h->myid)
        return;
    std::cout << "INVERSE_SUMMARY backend=" << (h->backend == DdlaBackend::CPU ? "cpu" : "cuda")
              << " type=" << type << " family=" << family << " op=" << operation << " n=" << n
              << " nb=" << nb << " nrhs=" << nrhs << " ranks=" << h->nprocs << " pr=" << h->nprows_
              << " pc=" << h->npcols_ << " median=" << std::setprecision(14) << median(times)
              << " min=" << *std::min_element(times.begin(), times.end())
              << " max=" << *std::max_element(times.begin(), times.end())
              << " repeats=" << times.size() << std::endl;
}

template <class T>
void factor(const std::string &f, DdlaHandle_t h, int n, T *a, const int *d, int *p, int &info,
            char potri_uplo = 'L')
{
    info = 0;
    if (f == "getri")
        pgetrf<T>(h, n, n, a, 1, 1, d, p, info);
    else if (f == "getri_nopiv")
        pgetrf_nopiv<T>(h, n, n, a, d, info);
    else if (f == "getri_bpiv")
        pgetrf_bpiv<T>(h, n, n, a, d, p, info);
    else if (f == "potri")
        ppotrf<T>(h, potri_uplo, n, a, 1, 1, d, info);
}
template <class T>
void inverse(const std::string &f, DdlaHandle_t h, int n, T *a, const int *d, const int *p,
             int &info, char potri_uplo = 'L')
{
    info = 0;
    if (f == "getri")
        pgetri<T>(h, n, a, d, p, info);
    else if (f == "getri_nopiv")
        pgetri_nopiv<T>(h, n, a, d, info);
    else if (f == "getri_bpiv")
        pgetri_bpiv<T>(h, n, a, d, p, info);
    else if (f == "trtri")
        ptrtri<T>(h, 'U', 'N', n, a, d, info);
    else
        ppotri<T>(h, potri_uplo, n, a, d, info);
}
template <class T>
void solve(const std::string &f, DdlaHandle_t h, int n, int r, T *a, const int *d, int *p, T *b,
           const int *db, char potri_uplo = 'L')
{
    if (f == "getri")
        pgetrs<T>(h, 'L', 'N', n, r, a, d, p, b, db);
    else if (f == "getri_nopiv")
        pgetrs_nopiv<T>(h, 'L', 'N', n, r, a, d, b, db);
    else if (f == "getri_bpiv")
        pgetrs_bpiv<T>(h, 'L', 'N', n, r, a, d, p, b, db);
    else if (f == "trtri")
        ptrtrs<T>(h, 'L', 'U', 'N', 'N', n, r, a, d, b, db);
    else
        ppotrs<T>(h, 'L', potri_uplo, 'N', n, r, a, d, b, db);
}

template <class T>
double check_probe(DdlaHandle_t h, int n, int nb, const T *a, const int *da, const T *inv,
                   const int *di, const char *context = "inverse")
{
    Matrix<T> v(h, n, 3, nb), w(h, n, 3, nb), z(h, n, 3, nb);
    v.fill([](int i, int j) { return probe_value<T>(i, j); });
    double worst = 0;
    for (int side = 0; side < 2; ++side)
    {
        const T *first = side ? a : inv;
        const int *df = side ? da : di;
        const T *second = side ? inv : a;
        const int *ds = side ? di : da;
        pgemm<T>(h, 'N', 'N', n, 3, n, T(1), first, df, v.a.data(), v.d, T(0),
                 w.a.data(), w.d);
        pgemm<T>(h, 'N', 'N', n, 3, n, T(1), second, ds, w.a.data(), w.d, T(0),
                 z.a.data(), z.d);
        auto got = download(h, z.a.data(), z.count);
        double e =
            local_max_error<T>(h, z.d, got, [](int i, int j) { return probe_value<T>(i, j); });
        if (!std::isfinite(e))
            e = std::numeric_limits<double>::infinity();
        MPI_Allreduce(MPI_IN_PLACE, &e, 1, MPI_DOUBLE, MPI_MAX, h->comm);
        worst = std::max(worst, e);
    }
    const bool valid = std::isfinite(worst) && worst < 2e-9;
    if (!valid && !h->myid)
        std::cerr << "INVERSE_PROBE_FAILURE context=" << context
                  << " max_error=" << worst << std::endl;
    const std::string message = std::string(context) + " left/right probe failure";
    require_all(h, valid, message.c_str());
    return worst;
}

std::vector<int> global_pivots(DdlaHandle_t h, int n, int nb, const std::string &family,
                               const int *d, const int *p)
{
    std::vector<int> full(n);
    for (int i = 0; i < n; ++i)
        full[i] = i + 1;
    if (family == "getri_nopiv")
        return full;
    const int ml = num_loc(n, nb, h->myprow_, 0, h->nprows_);
    std::vector<int> local(ml);
    DDLA_CHECK(ddlaMemcpy(h, local.data(), p, ml * sizeof(int)));
    DDLA_CHECK(ddlaSynchronize(h));
    if (family == "getri")
    {
        std::fill(full.begin(), full.end(), 0);
        if (h->mypcol_ == 0)
            for (int i = 0; i < ml; ++i)
                full[indxl2g(i, nb, h->myprow_, 0, h->nprows_)] = local[i];
        MPI_Allreduce(MPI_IN_PLACE, full.data(), n, MPI_INT, MPI_MAX, h->comm);
    }
    else
    {
        for (int k = 0; k < n; k += nb)
        {
            int w = std::min(nb, n - k), r = indxg2p(k, nb, 0, h->nprows_),
                c = indxg2p(k, nb, 0, h->npcols_);
            if (h->myprow_ == r && h->mypcol_ == c)
            {
                int first = num_loc(k, nb, r, 0, h->nprows_);
                for (int j = 0; j < w; ++j)
                    full[k + j] = k + local[first + j];
            }
            MPI_Bcast(full.data() + k, w, MPI_INT, h->rc_to_rank(r, c), h->comm);
        }
    }
    return full;
}

template <class T>
void run_case(DdlaHandle_t h, const Options &o, int n, const char *type, const std::string &family,
              int context)
{
    const int nb = o.nb;
    const double domain = std::is_same_v<T, double> ? 1 : 4, nn = double(n);
    Matrix<T> original(h, n, n, nb), factors(h, n, n, nb), work(h, n, n, nb);
    original.fill([&](int i, int j) { return entry<T>(i, j, n, nb, family); });
    ddla::vector<int> piv(h, num_loc(n, nb, h->myprow_, 0, h->nprows_));
    int info = 0;
    if (family == "trtri")
        factors.copy(original);
    else
    {
        std::vector<double> samples;
        for (int rep = -1; rep < o.repeats; ++rep)
        {
            factors.copy(original);
            double t = timed(h, [&] {
                factor<T>(family, h, n, factors.a.data(), factors.d, piv.data(), info,
                          o.potri_uplo);
            });
            require_all(h, info == 0, "factorization INFO");
            if (rep >= 0)
            {
                samples.push_back(t);
                sample(h, type, family, "factor", n, nb, 0, rep, t,
                       domain * nn * nn * nn * (family == "potri" ? 1. / 3 : 2. / 3));
            }
        }
        summary(h, type, family, "factor", n, nb, 0, samples);
    }
#if DDLA_BENCH_HAS_SCALAPACK
    std::vector<T> sca, sw;
    std::vector<int> sp, siw;
    int sd[9] = {};
    bool use_sca = h->backend == DdlaBackend::CPU;
    if (use_sca)
    {
        int zero = 0, err = 0;
        descinit_(sd, &n, &n, &nb, &nb, &zero, &zero, &context, &work.d[DDLA_LLD_], &err);
        require_all(h, err == 0, "Sca descriptor");
        sca = download(h, factors.a.data(), factors.count);
        if (family.rfind("getri", 0) == 0)
        {
            auto full = global_pivots(h, n, nb, family, factors.d, piv.data());
            int ml = num_loc(n, nb, h->myprow_, 0, h->nprows_);
            sp.assign(ml + nb, 0);
            for (int i = 0; i < ml; ++i)
                sp[i] = full[indxl2g(i, nb, h->myprow_, 0, h->nprows_)];
            T q{};
            int qi = 0;
            Sca<T>::inverse(n, sca.data(), sd, sp.data(), &q, -1, &qi, -1, info);
            require_all(h, info == 0, "Sca workspace query");
            sw.resize(std::max(1, int(std::ceil(std::real(q)))));
            siw.resize(std::max(1, qi));
        }
    }
    const auto sca_input = sca;
#endif
    std::vector<double> inv_times, sca_times;
    for (int rep = -1; rep < o.repeats; ++rep)
    {
        auto own = [&]
        {
            work.copy(factors);
            double t = timed(h, [&] {
                inverse<T>(family, h, n, work.a.data(), work.d, piv.data(), info,
                           o.potri_uplo);
            });
            require_all(h, info == 0, "inverse INFO");
            if (rep >= 0)
            {
                inv_times.push_back(t);
                sample(h, type, family, "inverse", n, nb, n, rep, t,
                       domain * nn * nn * nn *
                           (family == "trtri"   ? 1. / 3
                            : family == "potri" ? 2. / 3
                                                : 4. / 3));
            }
        };
#if DDLA_BENCH_HAS_SCALAPACK
        auto reference = [&]
        {
            if (!use_sca)
                return;
            sca = sca_input;
            double t =
                timed(h,
                      [&]
                      {
                          if (family == "trtri")
                              Sca<T>::triangle(n, sca.data(), sd, info);
                          else if (family == "potri")
                              Sca<T>::positive(n, sca.data(), sd, info, o.potri_uplo);
                          else
                              Sca<T>::inverse(n, sca.data(), sd, sp.data(), sw.data(),
                                              int(sw.size()), siw.data(), int(siw.size()), info);
                      });
            require_all(h, info == 0, "Sca inverse INFO");
            if (rep >= 0)
            {
                sca_times.push_back(t);
                sample(h, type, family, "scalapack_inverse", n, nb, n, rep, t,
                       domain * nn * nn * nn *
                           (family == "trtri"   ? 1. / 3
                            : family == "potri" ? 2. / 3
                                                : 4. / 3));
            }
        };
        if (rep % 2 == 0)
        {
            reference();
            own();
        }
        else
        {
            own();
            reference();
        }
#else
        own();
#endif
    }
    summary(h, type, family, "inverse", n, nb, n, inv_times);
#if DDLA_BENCH_HAS_SCALAPACK
    if (use_sca)
        summary(h, type, family, "scalapack_inverse", n, nb, n, sca_times);
#endif
    // A separate warm call observes API workspace; the timing observer is disabled above.
    work.copy(factors);
    DDLA_CHECK(ddlaSynchronize(h));
    auto host_before = h->host_buffer_capacities();
    allocation_probe::begin();
    inverse<T>(family, h, n, work.a.data(), work.d, piv.data(), info, o.potri_uplo);
    DDLA_CHECK(ddlaSynchronize(h));
    auto bytes = allocation_probe::end();
    require_all(h, info == 0, "memory inverse INFO");
    auto host_after = h->host_buffer_capacities();
    for (int rank = 0; rank < h->nprocs; ++rank)
    {
        MPI_Barrier(h->comm);
        if (rank == h->myid)
            std::cout << "INVERSE_MEMORY backend="
                      << (h->backend == DdlaBackend::CPU ? "cpu" : "cuda") << " type=" << type
                      << " family=" << family << " n=" << n << " ranks=" << h->nprocs
                      << " rank=" << rank << " factor_bytes=" << work.count * sizeof(T)
                      << " managed_peak=" << bytes[0] << " largest=" << bytes[1]
                      << " retained=" << bytes[2] << " staging_a=" << host_after[0]
                      << " staging_b=" << host_after[1] << " cache_growth="
                      << host_after[0] + host_after[1] - host_before[0] - host_before[1]
                      << std::endl;
    }
    double completion = 0;
    if (family == "potri")
        completion = timed(h, [&] { pherm_complete<T>(h, o.potri_uplo, n, work.a.data(), work.d); });
    const double error = check_probe<T>(h, n, nb, original.a.data(), original.d,
                                        work.a.data(), work.d, "DDLA inverse");
#if DDLA_BENCH_HAS_SCALAPACK
    if (use_sca)
    {
        if (family == "potri")
            pherm_complete<T>(h, o.potri_uplo, n, sca.data(), sd);
        check_probe<T>(h, n, nb, original.a.data(), original.d, sca.data(), sd,
                       "ScaLAPACK inverse");
    }
#endif
    Matrix<T> identity(h, n, n, nb);
    std::vector<double> solve_identity;
    for (int rep = -1; rep < o.repeats; ++rep)
    {
        identity.fill([](int i, int j) { return T(i == j); });
        double t = timed(h,
                         [&]
                         {
                             solve<T>(family, h, n, n, factors.a.data(), factors.d, piv.data(),
                                      identity.a.data(), identity.d, o.potri_uplo);
                         });
        if (rep >= 0)
        {
            solve_identity.push_back(t);
            sample(h, type, family, "solve_identity", n, nb, n, rep, t,
                   domain * nn * nn * nn * (family == "trtri" ? 1 : 2));
        }
    }
    summary(h, type, family, "solve_identity", n, nb, n, solve_identity);
    check_probe<T>(h, n, nb, original.a.data(), original.d, identity.a.data(), identity.d,
                   "DDLA identity solve");
#if DDLA_BENCH_HAS_SCALAPACK
    if (use_sca)
    {
        int db[9];
        std::copy(identity.d, identity.d + 9, db);
        db[DDLA_CTXT_] = context;
        auto input = make_local<T>(h, identity.d, [](int i, int j) { return T(i == j); });
        auto out = input;
        std::vector<double> times;
        for (int rep = -1; rep < o.repeats; ++rep)
        {
            out = input;
            double t = timed(h,
                             [&]
                             {
                                 ScaSolve<T>::run(family, n, n, sca_input.data(), sd, sp.data(),
                                                  out.data(), db, info, o.potri_uplo);
                             });
            require_all(h, info == 0, "Sca identity solve INFO");
            if (rep >= 0)
            {
                times.push_back(t);
                sample(h, type, family, "scalapack_solve_identity", n, nb, n, rep, t,
                       domain * nn * nn * nn * (family == "trtri" ? 1 : 2));
            }
        }
        summary(h, type, family, "scalapack_solve_identity", n, nb, n, times);
        check_probe<T>(h, n, nb, original.a.data(), original.d, out.data(), db,
                       "ScaLAPACK identity solve");
    }
#endif
    identity.fill([](int i, int j) { return T(i == j); });
    DDLA_CHECK(ddlaSynchronize(h));
    allocation_probe::begin();
    solve<T>(family, h, n, n, factors.a.data(), factors.d, piv.data(), identity.a.data(),
             identity.d, o.potri_uplo);
    DDLA_CHECK(ddlaSynchronize(h));
    const auto solve_bytes = allocation_probe::end();
    for (int rank = 0; rank < h->nprocs; ++rank)
    {
        MPI_Barrier(h->comm);
        if (rank == h->myid)
            std::cout << "INVERSE_SOLVE_MEMORY backend="
                      << (h->backend == DdlaBackend::CPU ? "cpu" : "cuda") << " type=" << type
                      << " family=" << family << " n=" << n << " ranks=" << h->nprocs
                      << " rank=" << rank << " caller_output_bytes=" << identity.count * sizeof(T)
                      << " managed_peak=" << solve_bytes[0] << " retained=" << solve_bytes[2]
                      << std::endl;
    }
    // These buffers are benchmark fixtures, distributed with the matrix. Neither
    // production inverse constructs an identity matrix nor replicates an inverse.
    for (int rhs : {1, 32, 256})
    {
        if (rhs > n)
            continue;
        Matrix<T> x(h, n, rhs, nb), b(h, n, rhs, nb), solution(h, n, rhs, nb),
            applied(h, n, rhs, nb);
        x.fill([](int i, int j) { return probe_value<T>(i, j); });
        pgemm<T>(h, 'N', 'N', n, rhs, n, T(1), original.a.data(), original.d, x.a.data(),
                 x.d, T(0), b.a.data(), b.d);
        std::vector<double> direct, apply;
        for (int rep = -1; rep < o.repeats; ++rep)
        {
            auto one = [&]
            {
                solution.copy(b);
                double t = timed(h,
                                 [&]
                                 {
                                     solve<T>(family, h, n, rhs, factors.a.data(), factors.d,
                                              piv.data(), solution.a.data(), solution.d, o.potri_uplo);
                                 });
                if (rep >= 0)
                {
                    direct.push_back(t);
                    sample(h, type, family, "solve_rhs", n, nb, rhs, rep, t,
                           domain * nn * nn * rhs * (family == "trtri" ? 1 : 2));
                }
            };
            auto two = [&]
            {
                double t = timed(h,
                                 [&]
                                 {
                                     pgemm<T>(h, 'N', 'N', n, rhs, n, T(1), work.a.data(), work.d,
                                              b.a.data(), b.d, T(0), applied.a.data(), applied.d);
                                 });
                if (rep >= 0)
                {
                    apply.push_back(t);
                    sample(h, type, family, "inverse_apply", n, nb, rhs, rep, t,
                           domain * 2 * nn * nn * rhs);
                }
            };
            if (rep % 2)
            {
                one();
                two();
            }
            else
            {
                two();
                one();
            }
        }
        summary(h, type, family, "solve_rhs", n, nb, rhs, direct);
        summary(h, type, family, "inverse_apply", n, nb, rhs, apply);
        for (auto *out : {&solution, &applied})
        {
            auto got = download(h, out->a.data(), out->count);
            double e = local_max_error<T>(h, out->d, got,
                                          [](int i, int j) { return probe_value<T>(i, j); });
            require_close(h, "inverse/solve benchmark solution", e, 2e-9);
        }
#if DDLA_BENCH_HAS_SCALAPACK
        if (use_sca)
        {
            int db[9];
            std::copy(b.d, b.d + 9, db);
            db[DDLA_CTXT_] = context;
            auto input = download(h, b.a.data(), b.count), out = input;
            std::vector<double> times;
            for (int rep = -1; rep < o.repeats; ++rep)
            {
                out = input;
                double t = timed(h,
                                 [&]
                                 {
                                     ScaSolve<T>::run(family, n, rhs, sca_input.data(), sd,
                                                      sp.data(), out.data(), db, info, o.potri_uplo);
                                 });
                require_all(h, info == 0, "Sca RHS solve INFO");
                if (rep >= 0)
                {
                    times.push_back(t);
                    sample(h, type, family, "scalapack_solve_rhs", n, nb, rhs, rep, t,
                           domain * nn * nn * rhs * (family == "trtri" ? 1 : 2));
                }
            }
            summary(h, type, family, "scalapack_solve_rhs", n, nb, rhs, times);
            double e =
                local_max_error<T>(h, b.d, out, [](int i, int j) { return probe_value<T>(i, j); });
            require_close(h, "Sca solve benchmark solution", e, 2e-9);
        }
#endif
        if (!h->myid)
            std::cout << "INVERSE_BREAK_EVEN type=" << type << " family=" << family << " n=" << n
                      << " nrhs=" << rhs << " ranks=" << h->nprocs
                      << " inverse_build=" << median(inv_times) + completion
                      << " solve=" << median(direct) << " apply=" << median(apply)
                      << " first_solve_using_inverse="
                      << median(inv_times) + completion + median(apply) << " break_even_batches="
                      << (median(direct) > median(apply)
                              ? (median(inv_times) + completion) / (median(direct) - median(apply))
                              : -1)
                      << " probe_error=" << error << std::endl;
    }
}

void metadata(DdlaHandle_t h)
{
    cpu_set_t mask;
    CPU_ZERO(&mask);
    sched_getaffinity(0, sizeof(mask), &mask);
    if (h->backend == DdlaBackend::CPU)
    {
        verify_cpu_affinity(h);
        std::vector<cpu_set_t> masks(h->nprocs);
        MPI_Allgather(&mask, sizeof(mask), MPI_BYTE, masks.data(), sizeof(mask), MPI_BYTE, h->comm);
        std::set<std::pair<int, int>> physical;
        bool okay = true;
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
        {
            int owners = 0;
            for (const auto &m : masks)
                owners += CPU_ISSET(cpu, &m);
            if (owners > 1)
                okay = false;
            if (owners)
            {
                int package = -1, core = -1;
                std::ifstream("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                              "/topology/physical_package_id") >>
                    package;
                std::ifstream("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                              "/topology/core_id") >>
                    core;
                physical.insert({package, core});
            }
        }
        const char *expected = std::getenv("INVERSE_BENCH_EXPECT_PHYSICAL");
        require_all(h, okay && (!expected || int(physical.size()) == std::atoi(expected)),
                    "full physical core union/affinity");
        if (!h->myid)
            std::cout << "INVERSE_AFFINITY physical_cores=" << physical.size()
                      << " ranks=" << h->nprocs << " pass=1" << std::endl;
    }
#if defined(DDLA_USE_CUDA)
    else
    {
        int device = 0;
        GPU_CHECK(gpuGetDevice(&device));
        cudaDeviceProp p{};
        GPU_CHECK(cudaGetDeviceProperties(&p, device));
        std::ostringstream uuid;
        uuid << std::hex << std::setfill('0');
        for (unsigned char x : p.uuid.bytes)
            uuid << std::setw(2) << unsigned(x);
        for (int r = 0; r < h->nprocs; ++r)
        {
            MPI_Barrier(h->comm);
            if (r == h->myid)
                std::cout << "INVERSE_GPU rank=" << r << " device=" << device
                          << " uuid=" << uuid.str() << " model=" << p.name
                          << " host_cpus=" << CPU_COUNT(&mask) << std::endl;
        }
    }
#endif
    {
        using Fn = void (*)(const DdlaHandle_t &, int, double *, const int *, const int *, int &);
        Fn function = &ddla::pgetri<double>;
        void *address = nullptr;
        std::memcpy(&address, &function, sizeof(address));
        // A function address in a non-PIE executable can name its PLT entry.
        // Resolve the named symbol after this executable before checking the
        // shared library that actually supplies the numerical operation.
        Dl_info provider{};
        if (dladdr(address, &provider) && provider.dli_sname)
            if (void *resolved = dlsym(RTLD_NEXT, provider.dli_sname))
                address = resolved;
        bool okay = dladdr(address, &provider) && provider.dli_fname;
        const char *expected = std::getenv("INVERSE_BENCH_LIBRARY");
        if (expected && okay)
        {
            char actual[4096], wanted[4096];
            okay = realpath(provider.dli_fname, actual) && realpath(expected, wanted) &&
                   std::strcmp(actual, wanted) == 0;
        }
        if (!okay)
            std::cerr << "INVERSE_PROVIDER_MISMATCH actual="
                      << (provider.dli_fname ? provider.dli_fname : "unresolved")
                      << " expected=" << (expected ? expected : "unspecified") << std::endl;
        require_all(h, okay, "loaded DDLA provider mismatch");
        if (!h->myid)
            std::cout << "INVERSE_PROVIDER library=" << provider.dli_fname << " pass=1"
                      << std::endl;
    }
    allocation_probe::begin();
    void *p = nullptr;
    DDLA_CHECK(ddlaMalloc(h, &p, 37));
    DDLA_CHECK(ddlaFree(h, p));
    auto observed = allocation_probe::end();
    require_all(h, observed[0] == 37 && observed[2] == 0, "allocator observer calibration");
}
} // namespace
int main(int argc, char **argv)
{
    ddla_test_mpi_init(&argc, &argv);
    int rank, p;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &p);
    try
    {
        auto o = options(argc, argv, p);
        DdlaHandle_t h = nullptr;
        DDLA_CHECK(ddlaInit(h, ddla_test::execution_backend));
        DDLA_CHECK(ddlaSet(h, MPI_COMM_WORLD, o.pr, o.pc));
        metadata(h);
        if (!rank)
            std::cout << "INVERSE_POTRI_UPLO uplo=" << o.potri_uplo << std::endl;
        if (std::getenv("INVERSE_BENCH_NEGATIVE"))
        {
            {
                Matrix<double> a(h, 7, 7, 4), inv(h, 7, 7, 4);
                a.fill([](int i, int j) { return double(i == j); });
                inv.copy(a);
                if (h->myprow_ == 0 && h->mypcol_ == 0)
                {
                    double bad = std::numeric_limits<double>::quiet_NaN();
                    DDLA_CHECK(ddlaMemcpy(h, inv.a.data(), &bad, sizeof(bad)));
                }
                DDLA_CHECK(ddlaSynchronize(h));
                bool caught = false;
                try
                {
                    check_probe<double>(h, 7, 4, a.a.data(), a.d, inv.a.data(), inv.d);
                }
                catch (const std::exception &)
                {
                    caught = true;
                }
                require_all(h, caught, "NaN inverse corruption escaped the numerical validator");
            }
            DDLA_CHECK(ddlaDestroy(h));
            if (!rank)
                std::cout << "INVERSE_NEGATIVE_CONTROL_PASS" << std::endl;
            MPI_Finalize();
            return 0;
        }
        int context = -1;
#if DDLA_BENCH_HAS_SCALAPACK
        Cblacs_get(-1, 0, &context);
        Cblacs_gridinit(&context, "R", o.pr, o.pc);
#endif
        auto run = [&](auto v, const char *type)
        {
            using T = decltype(v);
            for (int n : o.sizes)
                for (const std::string &family :
                     {"trtri", "getri", "getri_nopiv", "getri_bpiv", "potri"})
                    run_case<T>(h, o, n, type, family, context);
        };
        if (o.type == "both" || o.type == "d")
            run(double{}, "d");
        if (o.type == "both" || o.type == "z")
            run(std::complex<double>{}, "z");
#if DDLA_BENCH_HAS_SCALAPACK
        Cblacs_gridexit(context);
#endif
        if (h->backend == DdlaBackend::CPU)
            verify_cpu_affinity(h);
        DDLA_CHECK(ddlaDestroy(h));
        if (!rank)
            std::cout << "INVERSE_BENCHMARK_PASS ranks=" << p << std::endl;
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
