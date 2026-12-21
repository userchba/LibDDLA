#include "krylov_projection.h"
#include "iterative_matrix.h"
#include "blas_pointer_mode.h"
#include "host_threads.h"
#include "instantiate.h"
#include "require_backend.h"
#include <cassert>
#include <climits>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace ddla::spectral_impl::krylov {

template<class T>
Plan check(const DdlaHandle_t& h, DdlaBackend backend, char uplo, int n, int k,
           const char* which, int q, const T* a, const int* da, const typename real_type<T>::type* w,
           const T* z, const int* dz, double tolerance, int limit, double target) {
    auto p = detail::agree_check(h, "pheevd_krylov", [&](detail::Agree&) {
        detail::require_backend(h, backend, "pheevd_krylov");
        Plan s;
        if (which && !std::strcmp(which,"LA")) s.which = Which::LA;
        else if (which && !std::strcmp(which,"SA")) s.which = Which::SA;
        else if (which && !std::strcmp(which,"LM")) s.which = Which::LM;
        else if (which && !std::strcmp(which,"TM")) s.which = Which::TM;
        else throw std::invalid_argument("pheevd_krylov: expected LA, SA, LM or TM");
        s.target = s.which == Which::TM && target != 0 ? target : 0;
        if ((uplo != 'U' && uplo != 'L') || n < 0 || n > INT_MAX/64 ||
            k < 0 || k > n || q < k || q > n || (k && q == k && k < n) ||
            !std::isfinite(tolerance) || tolerance <= 0 || limit < 1 || !std::isfinite(s.target))
            throw std::invalid_argument("pheevd_krylov: invalid options or dimensions");
        s.n = n;
        s.k = k;
        s.q = q;
        s.uplo = uplo;
        s.tolerance = tolerance;
        s.limit = limit;
        if (!k) return s;
        check_desc(da, h);
        check_desc(dz, h);
        if (da[DDLA_M_] < n || da[DDLA_N_] < n || da[DDLA_MB_] != da[DDLA_NB_] ||
            da[DDLA_RSRC_] || da[DDLA_CSRC_] || dz[DDLA_M_] < n || dz[DDLA_N_] < k)
            throw std::invalid_argument("pheevd_krylov: incompatible descriptors");
        std::copy_n(da, DDLA_DLEN_, s.a.begin());
        std::copy_n(dz, DDLA_DLEN_, s.z.begin());
        s.rows = num_loc(n,da[DDLA_MB_],h->myprow_,0,h->nprows_);
        s.cols = num_loc(n,da[DDLA_NB_],h->mypcol_,0,h->npcols_);
        const int zr = num_loc(n,dz[DDLA_MB_],h->myprow_,dz[DDLA_RSRC_],h->nprows_);
        const int zc = num_loc(k,dz[DDLA_NB_],h->mypcol_,dz[DDLA_CSRC_],h->npcols_);
        if (!w || (s.rows && s.cols && !a) || (zr && zc && !z))
            throw std::invalid_argument("pheevd_krylov: missing active data");
        if (detail::matrix_overlaps(a,da[DDLA_LLD_],s.rows,s.cols,z,dz[DDLA_LLD_],zr,zc) ||
            detail::matrix_overlaps(a,da[DDLA_LLD_],s.rows,s.cols,w,k,k,1) ||
            detail::matrix_overlaps(z,dz[DDLA_LLD_],zr,zc,w,k,k,1))
            throw std::invalid_argument("pheevd_krylov: A, w and Z must be disjoint");
        const detail::RowShare share(n,h->nprocs);
        s.first = share.lo(h->myid);
        s.local = share.count(h->myid);
        s.ld = std::max(1, s.local);
        s.block = std::min({Plan::max_block, k, std::max(1,q-k)});
        return s;
    });
    int sig[27] = {n,k,q,limit,uplo,int(p.which),int(backend),int(sizeof(T)),int(std::is_arithmetic_v<T>)};
    static_assert(sizeof(double) == 2*sizeof(int), "unexpected scalar size");
    std::memcpy(sig+9,&tolerance,sizeof(double));
    std::memcpy(sig+11,&p.target,sizeof(double));
    if (k) {
        detail::descriptor_signature(sig+13,da);
        detail::descriptor_signature(sig+20,dz);
    }
    detail::agree_signature(h,"pheevd_krylov",sig);
    return p;
}

// Counter-based starts are invariant to communicator size and grid order.
static double sample(std::uint64_t key) {
    key += 0x9e3779b97f4a7c15ULL;
    key = (key^(key>>30))*0xbf58476d1ce4e5b9ULL;
    key = (key^(key>>27))*0x94d049bb133111ebULL;
    return double((key^(key>>31))>>11)/9007199254740992.0 - 0.5;
}

template<DdlaBackend B, class T>
class Solver {
    using R = typename real_type<T>::type;
    const DdlaHandle_t h;
    const Plan& p;
    Operator<B,T> op;
    Projection<B,T> projection;
    std::vector<T> basis, image, next, coefficients;
    std::vector<R> values;
    std::vector<int> order, active;
    std::uint64_t seed = 0;
    int exponent = 0;
    double norm = 0;

    T* column(std::vector<T>& matrix, int j) { return matrix.data()+std::size_t(j)*p.ld; }

    double length(const T* x) const {
        double total = 0;
        for (int i = 0; i < p.local; ++i) {
            const double v = std::abs(x[i]);
            total += v*v;
        }
        sum(h, &total, 1);
        return std::sqrt(total);
    }

    // One batched reduction per projection pass. Repeat when cancellation
    // removed a substantial fraction of the candidate (DGKS criterion).
    bool orthogonalize(std::vector<T>& v, int j, bool replenish) {
        T* x = column(v,j);
        for (int attempt = 0; attempt < (replenish ? 4 : 1); ++attempt) {
            if (attempt) {
                ++seed;
                for (int i = 0; i < p.local; ++i) {
                    const auto key = seed*0x9e3779b97f4a7c15ULL + p.first + i;
                    if constexpr (std::is_arithmetic_v<T>) x[i] = T(sample(key));
                    else x[i] = T(R(sample(key)),R(sample(~key)));
                }
            }
            const double incoming = length(x);
            if (!std::isfinite(incoming)) return false;
            if (!incoming) continue;
            double size = incoming;
            if (j) for (int pass = 0; pass < 2; ++pass) {
                if (p.local)
                    blas_impl::gemm_run<DdlaBackend::CPU,T>(h, 'C','N',j,1,p.local,T(1),
                        v.data(),p.ld,x,p.ld,T(0),coefficients.data(),j);
                else std::fill_n(coefficients.data(), j, T(0));
                sum(h, coefficients.data(), j);
                if (p.local)
                    blas_impl::gemm_run<DdlaBackend::CPU,T>(h, 'N','N',p.local,1,j,T(-1),
                        v.data(),p.ld,coefficients.data(),j,T(1),x,p.ld);
                size = length(x);
                if (size >= 0.7071067811865476*incoming) break;
            }
            if (!std::isfinite(size)) return false;
            if (size <= 4*std::numeric_limits<R>::epsilon()*incoming) continue;
            for (int i = 0; i < p.local; ++i) x[i] /= R(size);
            return true;
        }
        return false;
    }

    void apply(int start, int end) {
        for (int j = start; j < end; j += p.block)
            op.apply(column(basis,j), column(image,j), std::min(p.block,end-j));
    }

    // Expand from the unconverged retained Ritz vectors. Each following
    // panel comes from applying the operator to the previous panel.
    bool expand(int retained, int pending) {
        int used = retained;
        if (!retained) {
            // Multiple starts allow repeated eigenvalues to contribute more
            // than one direction. Orthogonalization replenishes null columns.
            used = std::min(p.k,p.q);
            for (int j = 0; j < used; ++j)
                if (!orthogonalize(basis,j,true)) return false;
            apply(0,used);
        } else {
            // Certification already produced A times the first k vectors.
            apply(p.which == Which::TM ? 0 : p.k, used);
        }
        int source = 0;
        while (used < p.q) {
            // Stream a whole block of pending directions through the bounded
            // operator panels, even when k exceeds the communication width.
            const int width = std::min(pending,p.q-used);
            assert(width > 0);
            for (int j = 0; j < width; ++j) {
                const int from = source ? source+j : active[j];
                std::copy_n(column(image,from), p.local, column(basis,used+j));
                if (!orthogonalize(basis,used+j,true)) return false;
            }
            apply(used,used+width);
            source = used;
            pending = width;
            used += width;
        }
        return true;
    }

    // Reapply the original scaled matrix. Certification never uses an
    // inverse residual or a reciprocal near a pole of the spectral transform.
    int certify(int& converged) {
        converged = 0;
        for (int j = 0; j < p.k; j += p.block) {
            const int width = std::min(p.block,p.k-j);
            op.apply(column(next,j),column(image,j),width,true);
            double stats[2*Plan::max_block]{};
            for (int l = 0; l < width; ++l) {
                const T* x = column(next,j+l);
                const T* ax = column(image,j+l);
                for (int i = 0; i < p.local; ++i) {
                    const double re = std::real(x[i]), im = std::imag(x[i]);
                    stats[l] += re*std::real(ax[i]) + im*std::imag(ax[i]);
                    stats[width+l] += re*re+im*im;
                }
            }
            sum(h, stats, 2*width);
            double residual[Plan::max_block]{};
            for (int l = 0; l < width; ++l) {
                if (!(stats[width+l] > 0) || !std::isfinite(stats[l])) return 2;
                values[j+l] = R(std::scalbn(stats[l]/stats[width+l],exponent));
                if (!std::isfinite(values[j+l])) return 6;
                const double lambda = std::scalbn(double(values[j+l]),-exponent);
                const T* x = column(next,j+l);
                const T* ax = column(image,j+l);
                for (int i = 0; i < p.local; ++i) {
                    const double re = std::real(ax[i])-lambda*std::real(x[i]);
                    const double im = std::imag(ax[i])-lambda*std::imag(x[i]);
                    residual[l] += re*re+im*im;
                }
            }
            sum(h, residual, width);
            for (int l = 0; l < width; ++l) {
                if (!std::isfinite(residual[l])) return 2;
                const double lambda = std::scalbn(double(values[j+l]),-exponent);
                const double scale = (norm+std::abs(lambda))*std::sqrt(stats[width+l]);
                if (std::sqrt(residual[l]) <= p.tolerance*scale) ++converged;
                else active[j+l-converged] = j+l;
            }
        }
        return 0;
    }

public:
    Solver(const DdlaHandle_t& handle, const Plan& input, T* a)
        : h(handle), p(input), op(h,p,a), projection(h,p), basis(std::size_t(p.ld)*p.q),
          image(basis.size()), next(basis.size()), coefficients(p.q), values(p.k),
          order(p.k), active(p.k) {}

    int run(T* a, R* w, T* z, int& iterations, int& converged) {
        projection.prepare();
        int status = prepare_iterative_matrix<B,T>(h,p.uplo,p.n,a,p.a.data(),exponent,norm);
        if (status) return status;
        status = op.factor(exponent);
        if (status) return status;
        std::iota(active.begin(),active.end(),0);
        const int guard = std::min((p.q-p.k)/2,std::max(0,p.q-2*p.k));
        int retained = 0;
        while (iterations < p.limit) {
            if (!expand(retained,p.k-converged)) return 2;
            retained = p.k + guard;
            status = projection.rotate(basis.data(),image.data(),retained,next.data());
            if (status) return status;
            // Restore a numerically orthonormal retained basis. Keep converged
            // Ritz vectors in the subspace but skip them as expansion seeds.
            for (int j = 0; j < retained; ++j)
                if (!orthogonalize(next,j,false)) return 2;
            status = certify(converged);
            if (status) return status;
            ++iterations;
            if (converged == p.k || iterations == p.limit) break;
            basis.swap(next);
        }
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int i, int j) {
            return values[i] == values[j] ? i < j : values[i] < values[j];
        });
        for (int j = 0; j < p.k; ++j) w[j] = values[order[j]];
        op.publish(next.data(),z,order.data());
        return converged == p.k ? 0 : 1;
    }
};
}

namespace ddla {
template<DdlaBackend B, class T>
void pheevd_krylov(const DdlaHandle_t& h, char uplo, int n, int nev, const char* which,
                   int ncv, T* a, const int* da, typename real_type<T>::type* w, T* z,
                   const int* dz, double tolerance, int limit, int& info,
                   typename real_type<T>::type target, int* iterations, int* converged) {
    namespace ks = spectral_impl::krylov;
    const auto p = ks::check<T>(h,B,uplo,n,nev,which,ncv,a,da,w,z,dz,tolerance,limit,target);
    int cycles = 0, accepted = 0;
    info = 0;
    if (nev) {
        detail::ScopedBlasThreads threads(h->host_threads);
#if DDLA_HAS_GPU
        std::optional<detail::blas_host_pointer_mode_scope> mode;
        if constexpr (B == DdlaBackend::GPU)
            detail::agree_local(h, "krylov BLAS state", [&] {
                mode.emplace(static_cast<gpublasHandle_t>(h->blasH));
            });
#endif
        std::optional<ks::Solver<B,T>> solver;
        detail::agree_local(h, "krylov resources", [&] { solver.emplace(h,p,a); });
        try {
            info = solver->run(a,w,z,cycles,accepted);
        } catch (...) {
            if constexpr (B == DdlaBackend::GPU) (void)ddlaSynchronize(h);
            throw;
        }
    }
    if (iterations) *iterations = cycles;
    if (converged) *converged = accepted;
}

#define INST_KRYLOV(B,T) \
    template void pheevd_krylov<B,T>(const DdlaHandle_t&, char, int, int, const char*, int, \
        T*, const int*, typename real_type<T>::type*, T*, const int*, double, int, int&, \
        typename real_type<T>::type, int*, int*)
DDLA_FOR_EACH_BACKEND_TYPE(INST_KRYLOV)
#undef INST_KRYLOV
}
