#include <ddla/ddla.h>
#include <ddla/ddla_vector.h>
#include "ddla_connector.h"
#include "punmtr_trd_impl.h"
#include "PBLAS/pblas_workspace.h"
#include "punmtr_impl.h"
#include "reflector_build_T.h"
#include "Eigensolver/pvector_redist.h"
#include "Eigensolver/pheevd_alias.h"
#include "BLAS/blas_impl.h"
#include "check_agree.h"
#include "plan_util.h"
#include "helpers.h"
#include "instantiate.h"
#include <algorithm>
#include <cassert>
#include <cctype>
#include <climits>
#include <complex>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ddla { namespace spectral_impl {
UnmtrTrdPlan punmtr_trd_geometry(const DdlaHandle_t& h,DdlaBackend backend,char side,char uplo,char trans,
    int m,int n,const int* a,const int* c) {
    UnmtrTrdPlan p;p.backend=backend;p.side=side;p.uplo=uplo;p.trans=trans;
    p.m=m;p.n=n;p.nq=side=='L'?m:n;
    ddlaGetGridDims(h,p.pr,p.pc);ddlaGetGridCoords(h,p.mr,p.mc);
    std::copy_n(a,DDLA_DLEN_,p.a.begin());std::copy_n(c,DDLA_DLEN_,p.c.begin());return p;
}
template<class T>UnmtrTrdPlan punmtr_trd_check(const DdlaHandle_t& h,DdlaBackend backend,char side,char uplo,char trans,
    int m,int n,const T* A,const int* a,const T* tau,T* C,const int* c) {
    auto p=detail::agree_check(h,"punmtr stored reflectors",[&](detail::Agree& agreement) {
        agreement.mode("punmtr interface",1);
        if(!h||ddlaGetBackend(h)!=backend)throw std::invalid_argument("punmtr: null handle or backend mismatch");
        const char s=static_cast<char>(std::toupper(static_cast<unsigned char>(side)));
        const char u=static_cast<char>(std::toupper(static_cast<unsigned char>(uplo)));
        char t=static_cast<char>(std::toupper(static_cast<unsigned char>(trans)));
        constexpr bool real=std::is_same<T,typename real_type<T>::type>::value;
        if((s!='L'&&s!='R')||(u!='U'&&u!='L')||(t!='N'&&t!='C'&&!(real&&t=='T')))
            throw std::invalid_argument("punmtr: invalid side/uplo/trans");
        if(t=='T')t='C';
        check_desc(a,h);check_desc(c,h);
        const int nq=s=='L'?m:n;
        const int nb=a[DDLA_NB_];
        if(m<0||n<0||m>c[DDLA_M_]||n>c[DDLA_N_]||nq>a[DDLA_M_]||nq>a[DDLA_N_]||nq>INT_MAX/2||
           a[DDLA_MB_]!=nb||a[DDLA_RSRC_]!=0||a[DDLA_CSRC_]!=0||
           (s=='L'?(c[DDLA_MB_]!=nb||c[DDLA_RSRC_]!=0):(c[DDLA_NB_]!=nb||c[DDLA_CSRC_]!=0)))
            throw std::invalid_argument("punmtr: incompatible extents, blocks or reflector ownership");
        auto result=punmtr_trd_geometry(h,backend,s,u,t,m,n,a,c);
        if(!m||!n||nq<2)return result;
        const int ar=num_loc(nq,nb,result.mr,0,result.pr),ac=num_loc(nq,nb,result.mc,0,result.pc);
        const int cr=num_loc(m,c[DDLA_MB_],result.mr,c[DDLA_RSRC_],result.pr);
        const int cc=num_loc(n,c[DDLA_NB_],result.mc,c[DDLA_CSRC_],result.pc);
        const auto width=std::size_t(std::min(nb,nq-1));
        const auto count=width*std::max(1,s=='L'?cc:cr);
        if(width*width>static_cast<std::size_t>(INT_MAX/2)||count>static_cast<std::size_t>(INT_MAX/2))
            throw std::overflow_error("punmtr: panel collective count exceeds int");
        if(!tau||(ar&&ac&&!A)||(cr&&cc&&!C))throw std::invalid_argument("punmtr: missing active data");
        const auto ab=detail::reflector_active_span<T>(ar,ac,a[DDLA_LLD_]);
        const auto cb=detail::reflector_active_span<T>(cr,cc,c[DDLA_LLD_]);
        if(detail::memory_overlaps(A,ab,C,cb)||detail::memory_overlaps(tau,std::size_t(nq-1)*sizeof(T),C,cb))
            throw std::invalid_argument("punmtr: output overlaps stored reflectors or tau");
        return result;
    });
    int sig[24]={int(backend),int(p.side),int(p.uplo),int(p.trans),m,n,p.pr,p.pc,int(h->major),p.nq};
    detail::descriptor_signature(sig+10,a);detail::descriptor_signature(sig+17,c);
    detail::agree_signature(h,"punmtr stored reflectors",sig);return p;
}
template<class T>void punmtr_trd_workspace_size(const DdlaHandle_t& h,const UnmtrTrdPlan& p,std::size_t* bytes) {
    *bytes=0;if(!p.m||!p.n||p.nq<2)return;
    const bool left=p.side=='L',lower=p.uplo=='L',transpose=left==lower;
    const int nb=p.a[DDLA_NB_];const int cap=std::min(nb,p.nq-1);
    const std::size_t lr=std::max(1,num_loc(p.nq,nb,left?p.mr:p.mc,0,left?p.pr:p.pc));
    const std::size_t lv=std::max(1,num_loc(p.nq,nb,lower?p.mc:p.mr,0,lower?p.pc:p.pr));
    const std::size_t axis=std::max(1,left?num_loc(p.n,p.c[DDLA_NB_],p.mc,p.c[DDLA_CSRC_],p.pc):
        num_loc(p.m,p.c[DDLA_MB_],p.mr,p.c[DDLA_RSRC_],p.pr));
    std::size_t transfer=0;
    if(transpose)ptranspose_vectors_workspace_size<T>(h,p.nq,cap,nb,&transfer);
    *bytes=detail::padded_bytes<T>(lr*cap)+2*detail::padded_bytes<T>(std::size_t(cap)*cap)+
        detail::padded_bytes<T>(cap*axis)+(transpose?detail::padded_bytes<T>(lv*cap):0)+transfer;
}
template<class T>std::array<std::size_t,2> punmtr_trd_staging_bytes(const DdlaHandle_t& h,const UnmtrTrdPlan& p)
{
    std::array<std::size_t,2> high{};
    if(p.backend!=DdlaBackend::GPU || h->communication()!=DdlaCommunication::HostStagedMPI || !p.m||!p.n||p.nq<2)return high;
    const bool left=p.side=='L',lower=p.uplo=='L',transpose=left==lower,forward=left==(p.trans=='N');
    const int nb=p.a[DDLA_NB_],logical_pr=lower?p.pc:p.pr,logical_pc=lower?p.pr:p.pc;
    const int logical_mr=lower?p.mc:p.mr,logical_mc=lower?p.mr:p.mc;
    const int cr=num_loc(p.m,p.c[DDLA_MB_],p.mr,p.c[DDLA_RSRC_],p.pr),cc=num_loc(p.n,p.c[DDLA_NB_],p.mc,p.c[DDLA_CSRC_],p.pc);
    auto both=[&](std::size_t count) {const auto b=pblas::communication_bytes(count,sizeof(T));high[0]=std::max(high[0],b);high[1]=std::max(high[1],b);};
    for(int first=forward?1:std::max(1,(p.nq-1)/nb*nb);first<p.nq;) {
        const int width=std::min(nb-first%nb,p.nq-first),owner=first/nb%logical_pc;
        const int extent=first+width-1;
        const int stored_rows=num_loc(extent,nb,logical_mr,0,logical_pr);
        if(logical_mc==owner && logical_pr>1)both(std::size_t(width)*width);
        if(logical_pc>1)
            high[0]=std::max(high[0],pblas::communication_bytes(std::size_t(std::max(stored_rows,width))*width,sizeof(T)));
        if(transpose) {
            const int active=num_loc(extent,nb,left?p.mr:p.mc,0,left?p.pr:p.pc);
            const auto g=ptranspose_vectors_geometry(h,p.backend,extent,width,nb,std::max(1,stored_rows),std::max(1,active),false,left);
            pblas::staging_max(high,ptranspose_vectors_staging_bytes(h,g,sizeof(T)));
        }
        if((left?p.pr:p.pc)>1 && (left?cc:cr)>0)
            both(left?std::size_t(width)*cc:std::size_t(std::max(1,cr))*width);
        if(forward)first+=width;
        else {if(first==1)break;first=std::max(1,first-nb);}
    }
    return high;
}
#define STAGING_SIZE(T) template std::array<std::size_t,2> punmtr_trd_staging_bytes<T>(const DdlaHandle_t&,const UnmtrTrdPlan&)
DDLA_FOR_EACH_TYPE(STAGING_SIZE)
#undef STAGING_SIZE

namespace {
#if DDLA_HAS_GPU
// The columns of a panel belong to one process column (one process row for
// lower storage). Read only the stored part of each reflector. The unit
// anchor and trailing zeros are implicit in the tridiagonal reduction.
template<class T>
__global__ void pack_reflectors_kernel(bool lower, const T* a, int lda, T* v, int rows,
                                       int first, int first_local, int nb, int mr, int pr) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x, j=blockIdx.y;
    if(i>=rows)return;
    const int global=(i/nb*pr+mr)*nb+i%nb, anchor=first+j-1, col=first_local+j;
    T value = T(global==anchor ? 1 : 0);
    if(global<anchor)
        value=lower ? detail::device_conj(a[col+std::size_t(i)*lda]) : a[i+std::size_t(col)*lda];
    v[i+std::size_t(j)*rows]=value;
}

#endif
} // namespace

template<DdlaBackend B,class T>void punmtr_trd_run(const DdlaHandle_t& h,const UnmtrTrdPlan& p,
    const T* A,const T* tau,T* C,void* backend_work,std::size_t backend_bytes) {
    if(!p.m||!p.n||p.nq<2)return;
    const bool left=p.side=='L',transpose=left==(p.uplo=='L');
    const int nq=p.nq,nb=p.a[DDLA_NB_],ld=p.a[DDLA_LLD_],ldc=p.c[DDLA_LLD_];
    const bool lower=p.uplo=='L';
    const int logical_pr=lower?p.pc:p.pr,logical_pc=lower?p.pr:p.pc;
    const int logical_mr=lower?p.mc:p.mr,logical_mc=lower?p.mr:p.mc;
    const int lr=std::max(1,num_loc(nq,nb,left?p.mr:p.mc,0,left?p.pr:p.pc));
    const int lv=std::max(1,num_loc(nq,nb,logical_mr,0,logical_pr));
    const int cr=num_loc(p.m,p.c[DDLA_MB_],p.mr,p.c[DDLA_RSRC_],p.pr);
    const int cc=num_loc(p.n,p.c[DDLA_NB_],p.mc,p.c[DDLA_CSRC_],p.pc);
    const int axis=std::max(1,left?cc:cr),cap=std::min(nb,nq-1);
    char* const base=static_cast<char*>(backend_work);char* next=base;
    T* v=detail::take<T>(next,std::size_t(lr)*cap);
    T* g=detail::take<T>(next,std::size_t(cap)*cap);
    T* t=detail::take<T>(next,std::size_t(cap)*cap);
    T* w=detail::take<T>(next,std::size_t(cap)*axis);
    T* stored=transpose?detail::take<T>(next,std::size_t(lv)*cap):v;
    assert(static_cast<std::size_t>(next-base)<=backend_bytes);
    void* transfer=next;const auto transfer_bytes=backend_bytes-static_cast<std::size_t>(next-base);
    const bool forward=left==(p.trans=='N');
    for(int first=forward?1:std::max(1,(nq-1)/nb*nb);first<nq;) {
        const int width=std::min(nb-first%nb,nq-first);
        const int owner=first/nb%logical_pc, extent=first+width-1;
        const int stored_rows=num_loc(extent,nb,logical_mr,0,logical_pr);
        const int active=num_loc(extent,nb,left?p.mr:p.mc,0,left?p.pr:p.pc);
        const int ld_stored=std::max(1,stored_rows), ldv=std::max(1,active);
        if(logical_mc==owner) {
            const int first_local=indxg2l(first,nb,logical_pc);
            if(stored_rows) {
                if constexpr(B==DdlaBackend::CPU) {
                    for(int j=0;j<width;++j) {
                        const int anchor=first+j-1, col=first_local+j;
                        const int prefix=num_loc(anchor,nb,logical_mr,0,logical_pr);
                        T* dst=stored+std::size_t(j)*ld_stored;
                        if(lower) {
                            for(int i=0;i<prefix;++i)dst[i]=detail::host_conj(A[col+std::size_t(i)*ld]);
                        } else if(prefix) {
                            std::copy_n(A+std::size_t(col)*ld,prefix,dst);
                        }
                        std::fill(dst+prefix,dst+stored_rows,T(0));
                        if(indxg2p(anchor,nb,0,logical_pr)==logical_mr)dst[prefix]=T(1);
                    }
                } else {
#if DDLA_HAS_GPU
                    using D=detail::DeviceScalarT<T>;
                    pack_reflectors_kernel<D><<<dim3((stored_rows+255)/256,width),256,0,static_cast<gpuStream_t>(h->stream)>>>(
                        lower,reinterpret_cast<const D*>(A),ld,reinterpret_cast<D*>(stored),stored_rows,
                        first,first_local,nb,logical_mr,logical_pr);
                    DDLA_CHECK(ddlaGetLastError(h));
#endif
                }
                blas_impl::gemm_run<B,T>(h,'C','N',width,width,stored_rows,T(1),stored,ld_stored,stored,ld_stored,T(0),g,width);
            } else {
                DDLA_CHECK(ddlaMemset(h,g,0,std::size_t(width)*width*sizeof(T)));
            }
            if(logical_pr>1)commAllReduce<B>(h,lower?CommScope::Row:CommScope::Col,g,g,width*width,cclSum);
            detail::reflector_build_T<B,T>(h,width,g,tau+first-1,t,width,false);
        }
        if(logical_pc>1) {
            if(stored_rows)commBcast<B>(h,lower?CommScope::Col:CommScope::Row,stored,std::size_t(stored_rows)*width,owner);
            commBcast<B>(h,lower?CommScope::Col:CommScope::Row,t,std::size_t(width)*width,owner);
        }
        if(transpose) {
            const auto transfer_plan=ptranspose_vectors_geometry(h,B,extent,width,nb,ld_stored,ldv,false,left);
            ptranspose_vectors_run<B,T>(h,transfer_plan,stored,v,transfer,transfer_bytes);
        }
        detail::punmtr_run<B,T>(h,p.side,'U',p.trans=='N'?'C':'N',left?active:cr,left?cc:active,
            width,ldv,width,ldc,left?width:std::max(1,cr),(left?p.pr:p.pc)>1,v,t,C,w,w);
        if(forward)first+=width;
        else {if(first==1)break;first=std::max(1,first-nb);}
    }
}
} // namespace spectral_impl

template<DdlaBackend B,class T>void punmtr(const DdlaHandle_t& h,char side,char uplo,char trans,int m,int n,
    const T* A,const int* a,const T* tau,T* C,const int* c) {
    const auto p=spectral_impl::punmtr_trd_check<T>(h,B,side,uplo,trans,m,n,A,a,tau,C,c);
    if(!m||!n||p.nq<2)return;
    std::size_t bytes=0;spectral_impl::punmtr_trd_workspace_size<T>(h,p,&bytes);
    vector<char> work(h);
    detail::agree_check(h,"punmtr stored allocation",[&](detail::Agree&){work.resize(bytes);});
    spectral_impl::punmtr_trd_run<B,T>(h,p,A,tau,C,work.data(),bytes);
}
#define DDLA_UNMTR_TRD(B,T) \
 template void punmtr<B,T>(const DdlaHandle_t&,char,char,char,int,int,const T*,const int*,const T*,T*,const int*); \
 template void spectral_impl::punmtr_trd_run<B,T>(const DdlaHandle_t&,const spectral_impl::UnmtrTrdPlan&,const T*,const T*,T*,void*,std::size_t)
DDLA_FOR_EACH_BACKEND_TYPE(DDLA_UNMTR_TRD)
#define DDLA_UNMTR_TRD_PLAN(T) \
 template spectral_impl::UnmtrTrdPlan spectral_impl::punmtr_trd_check<T>(const DdlaHandle_t&,DdlaBackend,char,char,char,int,int,const T*,const int*,const T*,T*,const int*); \
 template void spectral_impl::punmtr_trd_workspace_size<T>(const DdlaHandle_t&,const spectral_impl::UnmtrTrdPlan&,std::size_t*)
DDLA_FOR_EACH_TYPE(DDLA_UNMTR_TRD_PLAN)
#undef DDLA_UNMTR_TRD_PLAN
#undef DDLA_UNMTR_TRD
} // namespace ddla
