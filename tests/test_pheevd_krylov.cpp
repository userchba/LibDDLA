#include "api_grid_test_common.h"
#include "mpi_datatype.h"
#include <cassert>
#include <cstring>
#include <numeric>
#include <type_traits>

using namespace api_grid_test;
namespace {
using Wide = std::complex<double>;
template<class T> T narrow(Wide x) {
    using R = typename real_type<T>::type;
    if constexpr (std::is_arithmetic_v<T>) return R(x.real());
    else return T(R(x.real()), R(x.imag()));
}

// A = D (I-2uu') diag(lambda) (I-2uu') D*, D diagonal unitary.
// The most negative and most positive eigenvalues have different magnitudes.
template<class T> void run(DdlaHandle_t h, char uplo, const char* which, int n, int k, int q,
                           int limit = 50, bool repeated = false, int scale = 0) {
    using R = typename real_type<T>::type;
    const double tol = std::is_same_v<R,float> ? 2.e-6 : 2.e-12;
    const R factor = std::scalbn(R(1),scale), target = R(0.375)*factor;
    int pr,pc;
    ddlaGetGridDims(h,pr,pc);
    int da[DDLA_DLEN_], dz[DDLA_DLEN_];
    DDLA_CHECK(ddlaDescInit(da,h,n+2,n+1,4,4,0,0));
    DDLA_CHECK(ddlaDescInit(dz,h,n+1,k+2,3,2,pr-1,pc-1));
    da[DDLA_LLD_] += 2;
    dz[DDLA_LLD_] += 3;
    DeviceBuffer<T> a(h,local_size(h,da)), z(h,local_size(h,dz));
    std::vector<double> spectrum(n);
    double sum = 0, weighted = 0;
    for (int i = 0; i < n; ++i) {
        spectrum[i] = i-n/2;
        if (i == 0) spectrum[i] = -n;
        if (i == n-1) spectrum[i] = 0.75*n;
        if (repeated && i == n-2) spectrum[i] = 0.75*n;
        sum += (i+1.)*(i+1.);
        weighted += (i+1.)*(i+1.)*spectrum[i];
    }
    const auto entry = [&,spectrum](int i,int j) {
        const double angle = std::is_arithmetic_v<T> ? 0. : 0.27*(i-j);
        return narrow<T>(std::polar(1.,angle)*double(factor)*((i==j ? spectrum[i] : 0.)
            +(i+1.)*(j+1.)/sum*(4*weighted/sum-2*spectrum[i]-2*spectrum[j])));
    };
    const R nan = std::numeric_limits<R>::quiet_NaN();
    const T sentinel = T(812);
    const auto input = make_local<T>(h,da,[&](int i,int j) {
        if (i >= n || j >= n) return sentinel;
        if (uplo=='L' ? i<j : j<i) return T(nan);
        if constexpr (!std::is_arithmetic_v<T>)
            if (i==j) return T(std::real(entry(i,j)),nan);
        return entry(i,j);
    });
    std::vector<T> initial(local_size(h,dz),sentinel);
    std::vector<R> w(k+2,R(777));
    upload(h,a.ptr,input);
    upload(h,z.ptr,initial);
    int info = -1, cycles = -1, converged = -1;
    pheevd_krylov<T>(h,uplo,n,k,which,q,a.ptr,da,w.data()+1,z.ptr,dz,tol,limit,info,
                      target,&cycles,&converged);
    if (!ddlaGetRank(h)) {
        std::cout << "krylov " << which << " n=" << n << " k=" << k << " ncv=" << q
                  << " bytes=" << sizeof(T) << " info=" << info << " cycles=" << cycles
                  << " converged=" << converged << " values";
        for (int j = 0; j < k; ++j) std::cout << ' ' << w[j+1]/factor;
        std::cout << std::endl;
    }
    const bool limited = limit==1 && q<n;
    require_close(h,"krylov status",limited ? int(info!=1 || cycles!=1 || converged>=k) :
        int(info!=0 || cycles<1 || cycles>limit || converged!=k),0);
    require_close(h,"compact w guards",int(w.front()!=777 || w.back()!=777),0);
    if (limited) {
        const auto approx = download(h,z.ptr,initial.size());
        bool ok = true;
        for (int j = 0; j < k; ++j) ok = ok && std::isfinite(w[j+1]) && w[j+1]!=R(777);
        for (auto val : approx) ok = ok && std::isfinite(std::abs(val));
        require_close(h,"finite Ritz approximations",int(!ok),0);
        return;
    }
    std::sort(spectrum.begin(),spectrum.end(),[&](double x,double y) {
        if (!std::strcmp(which,"LA")) return x>y;
        if (!std::strcmp(which,"SA")) return x<y;
        if (!std::strcmp(which,"LM")) return std::abs(x)>std::abs(y);
        const double shift = !std::strcmp(which,"TM") ? 0.375 : 0;
        return std::abs(x-shift)<std::abs(y-shift);
    });
    spectrum.resize(k);
    std::sort(spectrum.begin(),spectrum.end());
    double error = 0;
    for (int j = 0; j < k; ++j) {
        const double diff = std::abs(w[j+1]/factor-spectrum[j]);
        error = std::isfinite(diff) ? std::max(error,diff) : INFINITY;
    }
    require_close(h,"selected eigenvalues",error,10*tol*n);
    const auto result = download(h,z.ptr,initial.size());
    const auto changed = download(h,a.ptr,input.size());
    std::vector<T> vectors(std::size_t(n)*k);
    bool padding = true;
    for (int j = 0; j < ddla_test::n_loc(h,dz); ++j)
        for (int i = 0; i < dz[DDLA_LLD_]; ++i) {
            const int r = indx_l2g_r(dz,h,i), c = indx_l2g_c(dz,h,j);
            const auto value = result[i+std::size_t(j)*dz[DDLA_LLD_]];
            if (i < ddla_test::m_loc(h,dz) && r<n && c<k) vectors[r+std::size_t(c)*n] = value;
            else padding = padding && value==sentinel;
        }
    for (int j = 0; j < ddla_test::n_loc(h,da); ++j)
        for (int i = 0; i < da[DDLA_LLD_]; ++i) {
            const auto offset = i+std::size_t(j)*da[DDLA_LLD_];
            if (i>=ddla_test::m_loc(h,da) || indx_l2g_r(da,h,i)>=n || indx_l2g_c(da,h,j)>=n)
                padding = padding && changed[offset]==input[offset];
        }
    require_close(h,"parent and LLD padding",int(!padding),0);
    MPI_CHECK(MPI_Allreduce(MPI_IN_PLACE,vectors.data(),int(vectors.size()),detail::mpi_datatype<T>(),
                            MPI_SUM,ddlaGetCommunicator(h)));
    // Reconstruct the original matrix independently of the modified A.
    double residual = 0, orth = 0, norm = 0;
    for (int i = 0; i < n; ++i) {
        double row = 0;
        for (int j = 0; j < n; ++j) row += std::abs(Wide(entry(i,j))/double(factor));
        norm = std::max(norm,row);
    }
    for (int j = 0; j < k; ++j) {
        const double lambda = double(w[j+1])/factor;
        double r2 = 0;
        for (int i = 0; i < n; ++i) {
            Wide r = -lambda*Wide(vectors[i+j*n]);
            for (int l = 0; l < n; ++l)
                r += (Wide(entry(i,l))/double(factor))*Wide(vectors[l+j*n]);
            r2 += std::norm(r);
        }
        residual = std::isfinite(r2) ? std::max(residual,std::sqrt(r2)/(norm+std::abs(lambda))) : INFINITY;
        for (int l = 0; l <= j; ++l) {
            Wide dot = 0;
            for (int i = 0; i < n; ++i) dot += std::conj(Wide(vectors[i+j*n]))*Wide(vectors[i+l*n]);
            orth = std::max(orth,std::abs(dot-double(j==l)));
        }
    }
    require_close(h,"independent residual",residual,tol*1.2);
    require_close(h,"orthogonality",orth,tol*2);
}

template<class T> void cases(DdlaHandle_t h) {
    run<T>(h,'L',"LA",25,1,8);
    run<T>(h,'U',"SA",25,2,12);
    run<T>(h,'L',"LM",25,2,10);
    run<T>(h,'U',"TM",25,3,13);
    run<T>(h,'U',"LA",17,2,10,50,true);
    run<T>(h,'L',"TM",9,2,9,50,false,-40);
    run<T>(h,'U',"SA",2,1,2,50,false,40);
    run<T>(h,'L',"LA",1,1,1);
    run<T>(h,'L',"LM",25,2,4,1);
}

void special_cases(const DdlaHandle_t& h) {
    constexpr int n=13, k=3, q=8;
    int da[DDLA_DLEN_], dz[DDLA_DLEN_];
    DDLA_CHECK(ddlaDescInit(da,h,n,n,3,3,0,0));
    DDLA_CHECK(ddlaDescInit(dz,h,n,k,3,1,0,0));
    DeviceBuffer<double> a(h,local_size(h,da)), z(h,local_size(h,dz));
    double w[k]{};
    int info=-1, steps=-1, converged=-1;
    const auto diagonal = make_local<double>(h,da,[](int i,int j) {
        return i==j ? i-8. : 0.;
    });
    upload(h,a.ptr,diagonal);
    const int rank=ddlaGetRank(h);
    const auto reject = [&](const char* which, int ncv, double sigma, double tol, double* out) {
        bool caught=false;
        try {
            pheevd_krylov<double>(h,'L',n,k,which,ncv,a.ptr,da,out,z.ptr,dz,tol,3,info,sigma);
        } catch (const std::invalid_argument&) { caught=true; }
        require_close(h,"invalid options rejected on every rank",int(!caught),0);
    };
    reject(nullptr,q,0,1.e-9,w);
    reject("XX",q,0,1.e-9,w);
    reject("LM",k,0,1.e-9,w);
    reject("SA",n+1,0,1.e-9,w);
    reject("TM",q,INFINITY,1.e-9,w);
    reject("LA",q,0,0,w);
    reject("LA",q,0,1.e-9,rank ? w : nullptr);
    reject("SA",q,0,1.e-9,a.ptr);
    if (ddlaGetSize(h)>1) {
        reject(rank?"LA":"SA",q,0,1.e-9,w);
        reject("LM",rank?q:q+1,0,1.e-9,w);
        reject("TM",q,rank?1.25:1.5,1.e-9,w);
        reject("SA",q,0,rank?1.e-9:1.e-8,w);
    }
    const auto unchanged=download(h,a.ptr,diagonal.size());
    require_close(h,"validation preserves input",int(unchanged!=diagonal),0);
    pheevd_krylov<double>(h,'U',n,0,"LA",0,nullptr,nullptr,nullptr,nullptr,nullptr,
                           1.e-10,1,info,0,&steps,&converged);
    require_close(h,"empty request",int(info || steps || converged),0);
    pheevd_krylov(h,'L',n,k,"TM",q,a.ptr,da,w,z.ptr,dz,1.e-11,20,info,0.,&steps,&converged);
    require_close(h,"singular shift",int(info!=4 || steps || converged),0);
    const auto invalid=make_local<double>(h,da,[](int i,int j) {
        return i==1 && j==2 ? std::numeric_limits<double>::quiet_NaN() : 0.;
    });
    upload(h,a.ptr,invalid);
    pheevd_krylov(h,'U',n,k,"LA",q,a.ptr,da,w,z.ptr,dz,1.e-11,20,info);
    require_close(h,"nonfinite input",int(info!=3),0);
    const auto identity=make_local<double>(h,da,[](int i,int j) { return i==j ? -2. : 0.; });
    upload(h,a.ptr,identity);
    pheevd_krylov(h,'U',n,k,"LA",q,a.ptr,da,w,z.ptr,dz,1.e-11,5,info);
    require_close(h,"invariant-subspace breakdown recovery",
                  int(info || w[0]!=-2. || w[1]!=-2. || w[2]!=-2.),0);
}

void body(const DdlaHandle_t& h,const Shape&) {
    special_cases(h);
    run<double>(h,'U',"LA",65,4,22);
    run<double>(h,'L',"TM",65,4,22);
    run<double>(h,'U',"LM",7,7,7);
    run<double>(h,'U',"TM",41,10,32);
    cases<double>(h);
    cases<std::complex<double>>(h);
    cases<float>(h);
    cases<std::complex<float>>(h);
}
}
int main(int argc,char** argv) { return run_grid_test(argc,argv,"test_pheevd_krylov",body); }
