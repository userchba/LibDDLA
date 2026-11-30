#include "api_grid_test_common.h"
#include "ddla_stream.h"
#include <ddla/ddla_vector.h>
#include <cstdint>
#include <climits>
#include <cstring>
#include <dlfcn.h>
#include <functional>
using namespace ddla;
using namespace api_grid_test;
namespace {
template<class R> R component(int key) {
    using U=std::conditional_t<sizeof(R)==4,std::uint32_t,std::uint64_t>;
    U bits;
    if(key%17==0)bits=U(1)<<(sizeof(R)*8-1);
    else if(key%19==0) {if constexpr(sizeof(R)==4)bits=U(0x7fc00000u)|U(key&0x3fffff);else bits=U(0x7ff8000000000000ULL)|U(key);}
    else if(key%23==0) {if constexpr(sizeof(R)==4)bits=U(0xff800000u);else bits=U(0xfff0000000000000ULL);}
    else return R(key)+R(.25);
    R out;std::memcpy(&out,&bits,sizeof(R));return out;
}
template<class T> T value(int r,int c,int salt=0) {
    int key=1+r+97*c+salt;
    if constexpr(std::is_arithmetic_v<T>)return component<T>(key);
    else {using R=typename T::value_type;R parts[2]={component<R>(key),component<R>(key+11)};T out;std::memcpy(&out,parts,sizeof(T));return out;}
}
template<class T> bool same(const std::vector<T>&a,const std::vector<T>&b){return a.size()==b.size()&&(a.empty()||!std::memcmp(a.data(),b.data(),a.size()*sizeof(T)));}
template<class F> F hook(const char* name){void*p=dlsym(RTLD_DEFAULT,name);F f=nullptr;static_assert(sizeof(f)==sizeof(p));std::memcpy(&f,&p,sizeof(f));if(!f)throw std::runtime_error(name);return f;}
struct Grids {
    DdlaHandle_t h, a=nullptr,b=nullptr;MPI_Comm ca=MPI_COMM_NULL,cb=MPI_COMM_NULL;
    Grids(DdlaHandle_t execution,int kind,char major):h(execution){
        if(kind==0||kind==6){a=b=h;return;}
        int rank=h->myid,size=h->nprocs;
        bool in_a=kind<=2 || (kind==3?rank<std::max(1,size/2):kind==4?rank<std::max(1,size-1):rank==0);
        bool in_b=kind<=2 || (kind==3?rank>=size/2:kind==4?rank>0||size==1:rank==size-1);
        MPI_CHECK(MPI_Comm_split(h->comm,in_a?0:MPI_UNDEFINED,rank,&ca));
        MPI_CHECK(MPI_Comm_split(h->comm,in_b?0:MPI_UNDEFINED,size-1-rank,&cb));
        auto init=[&](DdlaHandle_t&g,MPI_Comm c,bool source){if(c==MPI_COMM_NULL)return;int p;MPI_Comm_size(c,&p);int rows=source?p:1;if(kind==2){rows=1;for(int q=1;q*q<=p;++q)if(p%q==0)rows=q;if(!source)rows=p/rows;}DDLA_CHECK(ddlaInit(g,h->backend));DDLA_CHECK(ddlaSet(g,c,rows,p/rows,source?major:(major=='R'?'C':'R')));};
        init(a,ca,true);init(b,cb,false);
    }
    ~Grids(){if(a&&a!=h)ddlaDestroy(a);if(b&&b!=h)ddlaDestroy(b);if(ca!=MPI_COMM_NULL)MPI_Comm_free(&ca);if(cb!=MPI_COMM_NULL)MPI_Comm_free(&cb);}
};
template<class T> struct Matrix {
    DdlaHandle_t grid;int d[DDLA_DLEN_]={};std::vector<T> before;ddla::vector<T> buffer;
    Matrix(DdlaHandle_t execution,DdlaHandle_t layout,int m,int n,int mb,int nb,int salt):grid(layout),buffer(execution){
        if(!grid)return;
        DDLA_CHECK(ddlaDescInit(d,grid,m,n,mb,nb,grid->nprows_-1,grid->npcols_-1));d[DDLA_LLD_]+=execution->myid%3+2;
        before=make_local<T>(grid,d,[&](int r,int c){return value<T>(r,c,salt);});
        const T guard=value<T>(7,9,301);
        for(int j=0;j<ddla_test::n_loc(grid,d);++j)for(int i=ddla_test::m_loc(grid,d);i<d[DDLA_LLD_];++i)before[i+std::size_t(j)*d[DDLA_LLD_]]=guard;
        buffer.resize(before.size());
        upload(grid,buffer.data(),before);
    }
    T* active(int i,int j,int m,int n){if(!grid)return nullptr;int rows=num_loc(i-1+m,d[DDLA_MB_],grid->myprow_,d[DDLA_RSRC_],grid->nprows_)-num_loc(i-1,d[DDLA_MB_],grid->myprow_,d[DDLA_RSRC_],grid->nprows_);int cols=num_loc(j-1+n,d[DDLA_NB_],grid->mypcol_,d[DDLA_CSRC_],grid->npcols_)-num_loc(j-1,d[DDLA_NB_],grid->mypcol_,d[DDLA_CSRC_],grid->npcols_);return rows&&cols?buffer.data():nullptr;}
    const int* desc(){return grid?d:nullptr;}
};
template<class T> void one(DdlaHandle_t h,Grids&g,int kind,bool tiny,int fault=-1,bool memory=false,int order=0){
    const int m=memory?order:tiny?1:19,n=memory?order:tiny?2:17;
    const int ia=2,ja=3,ib=kind==6?4:3,jb=kind==6?5:2;
    Matrix<T>a(h,g.a,m+7,n+8,memory?16:3,memory?16:5,0),b(h,g.b,m+7,n+8,memory?16:4,memory?16:2,1001);
    T* destination=kind==6?a.active(ib,jb,m,n):b.active(ib,jb,m,n);
    const int*db=kind==6?a.desc():b.desc();
    auto call=[&]{if(kind==0)pgemr2d<T>(h,m,n,a.active(ia,ja,m,n),ia,ja,a.desc(),destination,ib,jb,db);else pgemr2d<T>(h,m,n,a.active(ia,ja,m,n),ia,ja,a.desc(),destination,ib,jb,db,g.a,g.b);};
    if(fault>=0){
        if(!hook<int(*)()>("pblas_alloc_failure_prewarm")())throw std::runtime_error("hook prewarm");
        if(h->myid==h->nprocs-1)hook<void(*)(int,unsigned)>("gemr2d_probe_fail_after")(1,unsigned(fault));
        bool caught=false;try{call();}catch(const std::exception&){caught=true;}
        hook<void(*)()>("pblas_alloc_failure_disarm")();
        const auto fired=hook<unsigned(*)()>("pblas_alloc_failure_fired")();
        require_close(h,"GEMR2D fault collective",caught?0:1,0);
        require_close(h,"GEMR2D allocation hook fired",fired==unsigned(h->myid==h->nprocs-1)?0:1,0);
        require_close(h,"GEMR2D fault preserves output",same(download(h,b.buffer.data(),b.before.size()),b.before)?0:1,0);
    }
    if(memory)hook<void(*)()>("gemr2d_probe_memory_begin")();
    call();
    if(memory){
        const auto peak=hook<std::size_t(*)()>("gemr2d_probe_memory_peak")(),largest=hook<std::size_t(*)()>("gemr2d_probe_memory_largest")();
        hook<void(*)()>("gemr2d_probe_memory_end")();
        auto count=[&](Matrix<T>&x,int i,int j){if(!x.grid)return std::size_t(0);auto q=x.grid;return std::size_t(num_loc(i-1+m,x.d[DDLA_MB_],q->myprow_,x.d[DDLA_RSRC_],q->nprows_)-num_loc(i-1,x.d[DDLA_MB_],q->myprow_,x.d[DDLA_RSRC_],q->nprows_))*(num_loc(j-1+n,x.d[DDLA_NB_],q->mypcol_,x.d[DDLA_CSRC_],q->npcols_)-num_loc(j-1,x.d[DDLA_NB_],q->mypcol_,x.d[DDLA_CSRC_],q->npcols_));};
        std::cout<<"GEMR2D_MEMORY rank="<<h->myid<<" ranks="<<h->nprocs<<" n="<<order<<" source_bytes="<<count(a,ia,ja)*sizeof(T)<<" destination_bytes="<<count(b,ib,jb)*sizeof(T)<<" managed_peak="<<peak<<" largest="<<largest<<'\n';
    }
    auto&out=kind==6?a:b;auto expected=out.before;
    if(out.grid)for(int c=0;c<ddla_test::n_loc(out.grid,out.d);++c)for(int r=0;r<ddla_test::m_loc(out.grid,out.d);++r){int gr=indx_l2g_r(out.d,out.grid,r),gc=indx_l2g_c(out.d,out.grid,c);if(gr>=ib-1&&gr<ib-1+m&&gc>=jb-1&&gc<jb-1+n)expected[r+std::size_t(c)*out.d[DDLA_LLD_]]=value<T>(gr-ib+ia,gc-jb+ja);}
    require_close(h,"GEMR2D exact output, exterior and padding",same(download(h,out.buffer.data(),out.before.size()),expected)?0:1,0);
    if(kind!=6)require_close(h,"GEMR2D preserves source bits",same(download(h,a.buffer.data(),a.before.size()),a.before)?0:1,0);
    pgemr2d<T>(h,0,n,nullptr,m+8,ja,a.desc(),nullptr,m+8,jb,b.desc(),g.a,g.b);
}
void invalid(DdlaHandle_t h){
    Grids g(h,1,'R');Matrix<double>a(h,g.a,17,19,3,5,0),b(h,g.b,17,19,4,2,1001);
    for(int kind=0;kind<10;++kind){
        int d[9];std::copy(a.d,a.d+9,d);const int*da=d;auto ah=g.a;const double*ap=a.buffer.data();double*bp=b.buffer.data();int m=5,n=6,ia=2;
        if(kind==0&&h->myid==h->nprocs-1)d[DDLA_MB_]=0;
        if(kind==1&&h->myid==h->nprocs-1)da=nullptr;
        if(kind==2&&h->myid==h->nprocs-1)ah=nullptr;
        if(kind==3)ia=0;
        if(kind==4){m=0;n=h->myid==0?1:2;if(h->nprocs==1)n=-1;}
        if(kind==5&&h->myid==h->nprocs-1)d[DDLA_NB_]=6;
        if(kind==5&&h->nprocs==1)d[DDLA_M_]=1;
        if(kind==6&&h->myid==h->nprocs-1)h->communication_group_depth=1;
        if(kind==7&&h->myid==h->nprocs-1)ap=nullptr;
        if(kind==8&&h->myid==0)bp=nullptr;
        if(kind==9&&h->myid==h->nprocs-1){if(h->nprocs>1)d[DDLA_MB_]=INT_MAX;else d[DDLA_LLD_]=0;}
        bool caught=false;try{pgemr2d<double>(h,m,n,ap,ia,2,da,bp,2,2,b.d,ah,g.b);}catch(const std::exception&){caught=true;}
        h->communication_group_depth=0;
        require_close(h,"GEMR2D invalid metadata collective",caught?0:1,0);
        require_close(h,"GEMR2D rejection preserves output",same(download(h,b.buffer.data(),b.before.size()),b.before)?0:1,0);
    }
    if(h->nprocs>1){
        bool caught=false;try{if(h->myid==0)pgemr2d<double>(h,0,0,nullptr,1,1,a.d,nullptr,1,1,b.d,g.a,g.b);else pgemr2d<std::complex<float>>(h,0,0,nullptr,1,1,a.d,nullptr,1,1,b.d,g.a,g.b);}catch(const std::exception&){caught=true;}
        require_close(h,"GEMR2D equal-width scalar mismatch",caught?0:1,0);
    }
    if(h->nprocs>1){
        Matrix<double>x(h,h,17,19,3,5,0),y(h,h,17,19,4,2,1001);
        int oversized[9];std::copy(x.d,x.d+9,oversized);oversized[DDLA_NB_]=INT_MAX;
        bool caught=false;try{pgemr2d<double>(h,1,1,x.buffer.data(),1,1,oversized,y.buffer.data(),1,1,y.d);}catch(const std::exception&){caught=true;}
        require_close(h,"GEMR2D short oversized blocks rejected",caught?0:1,0);
    }
    if(h->nprocs>=4){
        MPI_Comm split=MPI_COMM_NULL;MPI_Comm_split(h->comm,h->myid<4?h->myid%2:MPI_UNDEFINED,h->myid,&split);
        DdlaHandle_t fragmented=nullptr;
        if(split!=MPI_COMM_NULL){DDLA_CHECK(ddlaInit(fragmented,h->backend));DDLA_CHECK(ddlaSet(fragmented,split,1,2));}
        Matrix<double>x(h,fragmented,17,19,3,5,0),y(h,h,17,19,4,2,1001);
        bool exposed=h->myid==0||h->myid==3,caught=false;
        try{pgemr2d<double>(h,5,6,x.buffer.data(),2,2,x.desc(),y.buffer.data(),2,2,y.d,exposed?fragmented:nullptr,h);}catch(const std::exception&){caught=true;}
        require_close(h,"GEMR2D inconsistent actual groups rejected",caught?0:1,0);
        require_close(h,"GEMR2D group rejection preserves output",same(download(h,y.buffer.data(),y.before.size()),y.before)?0:1,0);
        if(fragmented)DDLA_CHECK(ddlaDestroy(fragmented));if(split!=MPI_COMM_NULL)MPI_Comm_free(&split);
    }
    one<double>(h,g,1,false);
}
}
int main(int argc,char**argv){
    ddla_test_mpi_init(&argc,&argv);int rank=0;MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    try{
        DdlaHandle_t h=nullptr;DDLA_CHECK(ddlaInit(h,ddla_test::execution_backend));
        if(std::getenv("DDLA_GEMR2D_HOST_STAGED")&&h->backend==DdlaBackend::GPU)DDLA_CHECK(ddlaSetCommunication(h,DdlaCommunication::HostStagedMPI));
        int p;MPI_Comm_size(MPI_COMM_WORLD,&p);DDLA_CHECK(ddlaSet(h,MPI_COMM_WORLD,1,p));
        const std::string mode=argc>1?argv[1]:"";
        if(mode=="--fault"){Grids g(h,1,'R');for(int skip:{0,1})one<double>(h,g,1,false,skip);}
        else if(mode=="--memory"){Grids g(h,1,'R');one<double>(h,g,1,false,-1,true,std::atoi(argv[2]));}
        else{
            for(int kind=0;kind<7;++kind)for(char major:{'R','C'}){Grids g(h,kind,major);for(bool tiny:{false,true}){one<float>(h,g,kind,tiny);one<double>(h,g,kind,tiny);one<std::complex<float>>(h,g,kind,tiny);one<std::complex<double>>(h,g,kind,tiny);}}
            invalid(h);
        }
        DDLA_CHECK(ddlaDestroy(h));if(rank==0)std::cout<<"PGEMR2D_PASS ranks="<<p<<" mode="<<mode<<'\n';MPI_Finalize();return 0;
    }catch(const std::exception&e){std::cerr<<"pgemr2d test rank="<<rank<<": "<<e.what()<<'\n';MPI_Abort(MPI_COMM_WORLD,1);return 1;}
}
