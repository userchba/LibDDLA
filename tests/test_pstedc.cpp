#include "api_grid_test_common.h"
#include "workspace_test_common.h"
#include "Eigensolver/pstedc_impl.h"
#include "Eigensolver/pstedc_numeric.h"
#include "ddla_stream.h"
#include "mpi_datatype.h"
#include <array>
#include <cstdint>
#include <cstring>
#include <type_traits>

using namespace api_grid_test;
using namespace ddla::spectral_impl;
namespace {
struct Env {
    const char* key;bool had;std::string old;
    Env(const char* name,const char* value):key(name),had(std::getenv(name)!=nullptr),old(had?std::getenv(name):""){setenv(key,value,1);}
    ~Env(){if(had)setenv(key,old.c_str(),1);else unsetenv(key);}
};
bool no_growth(const workspace_test::Snapshot& s)
{return !s.ddla_alloc&&!s.ddla_free&&!s.pinned_alloc&&!s.raw_gpu_alloc&&!s.host_new&&!s.vendor_query&&!s.resource_setup;}
bool pure(const workspace_test::Snapshot& s)
{return no_growth(s)&&!s.copies&&!s.launches&&!s.syncs&&!s.collectives;}

// Exact query sizes surrounded by canaries, including CPU's merged host region.
class Scratch {
    static constexpr int guard=256;
    DdlaHandle_t h_;std::size_t b_,hbytes_;
    DeviceBuffer<unsigned char> backend_;std::vector<unsigned char> host_;
public:
    Scratch(DdlaHandle_t h,std::size_t b,std::size_t hb):h_(h),b_(b),hbytes_(hb),backend_(h,b+2*guard),host_(hb+2*guard,0x69)
    {DDLA_CHECK(ddlaMemset(h,backend_.ptr,0x69,b+2*guard));DDLA_CHECK(ddlaSynchronize(h));}
    void* backend(){return backend_.ptr+guard;}
    void* host(){return host_.data()+guard;}
    void check(){const auto all=download(h_,backend_.ptr,b_+2*guard);bool okay=true;
        for(int i=0;i<guard;++i)okay=okay&&all[i]==0x69&&all[guard+b_+i]==0x69&&host_[i]==0x69&&host_[guard+hbytes_+i]==0x69;
        require_close(h_,"row workspace exact-size guards",okay?0:1,0);}
};

template<DdlaBackend B,class R>
void solve(DdlaHandle_t h,int n,int padding,const char* kind,bool borrowed,R scale=R(1),int nblk=128)
{
    const ddla::detail::RowShare share(n,h->nprocs);
    const int nr=share.count(h->myid),lo=share.lo(h->myid);
    const int parentcols=n+5,ld=std::max(1,nr)+padding;
    const R sentinel=R(-731);
    std::vector<R> d(n+2,sentinel),e(n+2,sentinel),w(n+2,sentinel);
    for(int i=0;i<n;++i){
        const std::string type=kind;
        d[i+1]=type=="zero"?R(0):type=="diagonal"?R(i%5):R(2)+R((17*i)%23-11)/R(32);
        if(type=="toeplitz")d[i+1]=R(2);
        if(i+1<n){e[i+1]=R((13*i)%17+1)/R(128);if(i%2)e[i+1]=-e[i+1];
            if(type=="zero"||type=="diagonal"||(type=="split"&&i%7==0))e[i+1]=R(0);
            if(type=="toeplitz")e[i+1]=R(-1);
            if(type=="cluster"){d[i+1]=R(1)+R(i%3)*std::numeric_limits<R>::epsilon();e[i+1]*=std::numeric_limits<R>::epsilon()*R(4);}}
        d[i+1]*=scale;if(i+1<n)e[i+1]*=scale;
    }
    const auto original_d=d,original_e=e;
    const std::vector<R> initial(std::size_t(ld)*parentcols+2,sentinel);
    DeviceBuffer<R> output(h,initial.size());upload(h,output.ptr,initial);
    const auto plan=pstedc_check<R>(h,'V',n,nblk,d.data()+1,e.data()+1,w.data()+1,nr?output.ptr+1:nullptr,ld);
    if(n>0)require_close(h,"pstedc plan retains configured two-worker budget",plan.rows.threads==2?0:1,0);
    if(h->nprocs>1&&n>1)
        require_close(h,"pstedc nontrivial multi-rank solve never has a full-size leaf",pstedc_leaves(plan.rows)>1&&pstedc_max_leaf(plan.rows)<n?0:1,0);
    if(h->nprocs>1&&n>1){
        const int share=n/h->nprocs+(n%h->nprocs!=0);
        require_close(h,"secular strips fit a rank share",plan.rows.strip<=std::max(2,share)?0:1,0);
        require_close(h,"root chunks fit a rank share",plan.rows.root_chunk<=std::max(1,share)?0:1,0);
    }
    std::size_t bytes=0,hostbytes=0;
    workspace_test::Scope query(true);pstedc_workspace_size<R>(h,plan,&bytes,&hostbytes);
    const auto queried=query.finish();require_close(h,"row workspace query pure",pure(queried)?0:1,0);
    if(B==DdlaBackend::CPU)require_close(h,"pstedc CPU host region belongs to backend arena",hostbytes,0);
    // The query is rank-local and must also be callable on rank zero alone.
    bool alone=true;if(h->myid==0){workspace_test::Scope one(true);std::size_t b=0,hb=0;pstedc_workspace_size<R>(h,plan,&b,&hb);alone=pure(one.finish())&&b==bytes&&hb==hostbytes;}
    require_close(h,"pstedc one-rank query",alone?0:1,0);
    Scratch scratch(h,bytes,hostbytes);
    PstedcResources resources(h,plan.rows);
    for(int repeat=0;repeat<(borrowed?2:1);++repeat){
        d=original_d;e=original_e;upload(h,output.ptr,initial);int info=0;
        if(borrowed){workspace_test::Scope run;
            pstedc_run<B,R>(h,plan,d.data()+1,e.data()+1,w.data()+1,nr?output.ptr+1:nullptr,scratch.backend(),bytes,scratch.host(),hostbytes,&resources);
            const auto snapshot=run.finish();require_close(h,"pstedc borrowed run has no scratch growth or query",no_growth(snapshot)?0:1,0);
        }else pstedc<R>(h,'V',n,nblk,d.data()+1,e.data()+1,w.data()+1,nr?output.ptr+1:nullptr,ld,info);
        require_close(h,"pstedc solver info",info,0);
        const auto local=download(h,output.ptr,initial.size());std::vector<double> full(std::size_t(n)*n,0);
        bool padding=local.front()==sentinel&&local.back()==sentinel;
        for(int c=0;c<parentcols;++c)for(int r=0;r<ld;++r){
            const bool active=r<nr&&c<n;const R value=local[1+r+std::size_t(c)*ld];
            if(active)full[lo+r+std::size_t(c)*n]=value;
            else padding=padding&&value==sentinel;
        }
        if(n)MPI_Allreduce(MPI_IN_PLACE,full.data(),n*n,MPI_DOUBLE,MPI_SUM,h->comm);
        require_close(h,"pstedc row padding and extra columns",padding?0:1,0);
        require_close(h,"pstedc host guards",d.front()==sentinel&&d.back()==sentinel&&e.front()==sentinel&&e.back()==sentinel&&w.front()==sentinel&&w.back()==sentinel?0:1,0);
        double residual=0,orthogonality=0,norm=0;
        for(int i=0;i<n;++i)norm=std::max(norm,std::abs(double(original_d[i+1]))+(i?std::abs(double(original_e[i])):0)+(i+1<n?std::abs(double(original_e[i+1])):0));
        for(int j=0;j<n;++j)for(int i=0;i<n;++i){
            const auto at=[&](int r,int c){return full[r+std::size_t(c)*n];};
            double r=(double(original_d[i+1])-double(w[j+1]))*at(i,j);
            if(i)r+=double(original_e[i])*at(i-1,j);if(i+1<n)r+=double(original_e[i+1])*at(i+1,j);
            residual=std::max(residual,workspace_test::finite_error(std::abs(r)));
            long double dot=0;for(int k=0;k<n;++k)dot+=static_cast<long double>(at(k,i))*at(k,j);
            orthogonality=std::max(orthogonality,workspace_test::finite_error(double(std::abs(dot-(i==j?1.L:0.L)))));
        }
        const double eps=std::numeric_limits<R>::epsilon();
        if(norm>0)residual/=norm*std::max(1,n)*eps;
        orthogonality/=std::max(1,n)*eps;
        require_close(h,"pstedc independent tridiagonal residual scaled by n eps norm",residual,100);
        require_close(h,"pstedc independent orthogonality scaled by n eps",orthogonality,100);
        if(n){
            std::vector<R> rd(original_d.begin()+1,original_d.end()-1),re(original_e.begin()+1,original_e.end()-1),work(1);int iw=0,li=0;
            stedc('N',n,rd.data(),re.data(),static_cast<R*>(nullptr),1,work.data(),1,&iw,1,li);
            require_close(h,"independent host reference info",li,0);double error=0;
            for(int j=0;j<n;++j)error=std::max(error,workspace_test::finite_error(std::abs(double(w[j+1])-double(rd[j]))/(std::max(double(std::abs(scale)),std::abs(double(rd[j])))+std::numeric_limits<double>::min())));
            require_close(h,"pstedc eigenvalues match independent host LAPACK",error,eps*100*std::max(1,n));
        }
        scratch.check();
    }
    if(h->myid==0)std::cout<<"PSTEDC_CASE type="<<(std::is_same<R,float>::value?"s":"d")<<" n="<<n<<" padding="<<padding<<" case="<<kind
        <<" borrowed_run="<<borrowed<<" leaves="<<pstedc_leaves(plan.rows)<<" backend_bytes="<<bytes<<" host_bytes="<<hostbytes<<" PASS"<<std::endl;
}

template<class R> void independent_units(DdlaHandle_t h)
{
    // The large isolated units must not deflate the middle 2x2 at a rank cut.
    const R eps = std::numeric_limits<R>::epsilon();
    const int ld4=std::max(1,ddla::detail::RowShare(4,h->nprocs).count(h->myid));
    DeviceBuffer<R> z4(h,std::size_t(ld4)*4);
    for (char job : {'N','V'}) {
        std::array<R,4> d{{1,0,0,1}},e{{0,eps,0,0}},w{};
        int info=0;
        R* const values=job=='N'?d.data():w.data();
        pstedc<R>(h,job,4,1,d.data(),e.data(),values,z4.ptr,ld4,info);
        const std::array<R,4> expected{{-eps,eps,1,1}};
        double error=0;
        for (int j=0;j<4;++j)
            error=std::max(error,workspace_test::finite_error(std::abs(double(values[j]/expected[j]-1))));
        require_close(h,"PSTEDC independent block at machine epsilon",error,16*eps);
    }
    // After normalization the four nontrivial blocks have identical spectra.
    // nblk=2 puts a rank leaf cut inside a block on 2- and 4-rank grids.
    constexpr int n=13;
    const R small=std::scalbn(R(1),std::is_same<R,float>::value?-90:-700);
    const R large=R(1)/small;
    const std::array<R,4> scales{{large,small,small,large}};
    std::array<R,n> diag{},off{},w{};
    std::vector<std::pair<R,R>> expected;
    for (int b=0;b<4;++b) {
        R s=scales[b];
        for (int i=0;i<3;++i) diag[3*b+i]=R(2)*s;
        off[3*b]=off[3*b+1]=-s;
        for (R v : {R(2)-std::sqrt(R(2)),R(2),R(2)+std::sqrt(R(2))})
            expected.emplace_back(s*v,s);
    }
    diag[n-1]=small/R(4);
    expected.emplace_back(diag[n-1],small);
    std::sort(expected.begin(),expected.end());
    ddla::detail::RowShare rows(n,h->nprocs);
    int count=rows.count(h->myid),lo=rows.lo(h->myid),ld=std::max(1,count)+1;
    DeviceBuffer<R> vectors(h,std::size_t(ld)*n);
    for (char job : {'N','V'}) {
        auto d=diag,e=off;
        int info=0;
        pstedc<R>(h,job,n,2,d.data(),e.data(),w.data(),vectors.ptr,ld,info);
        double error=0;
        for (int j=0;j<n;++j)
            error=std::max(error,workspace_test::finite_error(std::abs(double(w[j]/expected[j].first)-1)));
        require_close(h,"PSTEDC relative eigenvalues of disparate exact blocks",error,64*std::numeric_limits<R>::epsilon());
        if (job=='N') continue;
        auto local=download(h,vectors.ptr,vectors.count);
        std::array<R,n*n> q{};
        for (int j=0;j<n;++j) for (int i=0;i<count;++i) q[lo+i+j*n]=local[i+j*ld];
        MPI_Allreduce(MPI_IN_PLACE,q.data(),n*n,ddla::detail::mpi_datatype<R>(),MPI_SUM,h->comm);
        error=0;
        for (int j=0;j<n;++j) {
            R norm=0;
            for (int i=0;i<n;++i) {
                const R s=i==n-1?small:scales[i/3];
                R x=q[i+j*n];
                R residual=x;
                if (s==expected[j].second) {
                    residual=(diag[i]/s-w[j]/s)*x;
                    if (i) residual+=(off[i-1]/s)*q[i-1+j*n];
                    if (i+1<n) residual+=(off[i]/s)*q[i+1+j*n];
                }
                error=std::max(error,workspace_test::finite_error(std::abs(double(residual))));
                norm+=x*x;
            }
            error=std::max(error,workspace_test::finite_error(std::abs(double(norm)-1)));
            for (int k=0;k<j;++k) {
                R dot=0;
                for (int i=0;i<n;++i) dot+=q[i+j*n]*q[i+k*n];
                error=std::max(error,workspace_test::finite_error(std::abs(double(dot))));
            }
        }
        require_close(h,"PSTEDC support and orthogonality with repeated normalized spectra",
                      error,128*std::numeric_limits<R>::epsilon());
    }
}

template<DdlaBackend B,class R>void cases(DdlaHandle_t h)
{
    independent_units<R>(h);

    for(int n:{0,1,2,3,7,33})solve<B,R>(h,n,3,"random",true);
    solve<B,R>(h,2,0,"random",true);solve<B,R>(h,7,0,"random",true);
    solve<B,R>(h,73,5,"random",true);solve<B,R>(h,73,3,"split",true);
    solve<B,R>(h,33,3,"zero",true);solve<B,R>(h,33,3,"diagonal",true);
    solve<B,R>(h,73,3,"cluster",true);solve<B,R>(h,131,3,"toeplitz",false);
    solve<B,R>(h,257,3,"toeplitz",true);
    solve<B,R>(h,257,0,"random",true,R(1),64);
    solve<B,R>(h,513,0,"random",true,R(1),512);
    {Env wider_leaves("DDLA_EIG_DC_LEAF","64");solve<B,R>(h,36,0,"random",true);}
    solve<B,R>(h,33,3,"random",false,std::is_same<R,float>::value?R(1e25):R(1e200));
    solve<B,R>(h,33,5,"random",true,std::is_same<R,float>::value?R(1e-25):R(1e-200));
    // A large leaf override must not create replicated full-size matrices.
    {Env large("DDLA_EIG_DC_LEAF","20000");
        const int ld=std::max(1,ddla::detail::RowShare(20000,h->nprocs).count(h->myid));
        auto plan=pstedc_policy<R>(h,'V',20000,128,ld);std::size_t b=0,hb=0;pstedc_workspace_size<R>(h,plan,&b,&hb);
        require_close(h,"nontrivial multi-rank leaf smaller than matrix",h->nprocs==1||plan.rows.leaf<20000?0:1,0);
        if(h->myid==0)std::cout<<"PSTEDC_WORKSPACE n=20000 scalar="<<sizeof(R)<<" ranks="<<h->nprocs<<" backend_bytes="<<b<<" host_bytes="<<hb<<std::endl;}
    // The public values-only call ignores z and ldz.
    {std::vector<R> d(7,R(2)),e(7,R(-1)),w(7),ref=d,off=e,work(1);int iw=0,info=0;
        pstedc<R>(h,'N',7, 128,d.data(),e.data(),w.data(),nullptr,0,info);
        stedc('N',7,ref.data(),off.data(),static_cast<R*>(nullptr),1,work.data(),1,&iw,1,info);
        double error=0;for(int i=0;i<7;++i)error=std::max(error,workspace_test::finite_error(std::abs(double(w[i]-ref[i]))));
        require_close(h,"values-only reference",error,100*std::numeric_limits<R>::epsilon());}
    // A bad stride, missing local output or inconsistent mode must fail collectively.
    std::vector<R> d(7,R(2)),e(7,R(-1)),w(7);
    const int nr=ddla::detail::RowShare(7,h->nprocs).count(h->myid),ld=std::max(1,nr);
    DeviceBuffer<R> output(h,std::size_t(ld)*7);
    const auto reject=[&](auto call,const char* label){
        bool caught=false;try{call();}catch(const std::invalid_argument&){caught=true;}
        require_close(h,label,caught?0:1,0);
    };
    reject([&]{(void)pstedc_check<R>(h,'V',7,h->myid==0?0:128,d.data(),e.data(),w.data(),output.ptr,ld);},
        "pstedc invalid nblk rejected collectively");
    if(h->nprocs>1)
        reject([&]{(void)pstedc_check<R>(h,'V',7,h->myid==0?64:128,d.data(),e.data(),w.data(),output.ptr,ld);},
            "pstedc nblk disagreement rejected");
    reject([&]{(void)pstedc_check<R>(h,'V',7, 128,d.data(),e.data(),w.data(),output.ptr,h->myid==0?0:ld);},
        "pstedc one-rank invalid row stride agreed");
    reject([&]{(void)pstedc_check<R>(h,'V',7, 128,d.data(),e.data(),w.data(),h->myid==0?nullptr:output.ptr,ld);},
        "pstedc one-rank missing row output agreed");
    if(h->nprocs>1){
        reject([&]{(void)pstedc_check<R>(h,'V',h->myid==0?6:7, 128,d.data(),e.data(),w.data(),output.ptr,7);},
            "pstedc dimension disagreement rejected");
        reject([&]{(void)pstedc_check<R>(h,h->myid==0?'N':'V',7,128,d.data(),e.data(),w.data(),output.ptr,ld);},
            "pstedc mode disagreement rejected");
    }

}
template<DdlaBackend B>void run(int pr,int pc,char major)
{
    Env threads("DDLA_EIG_THREADS","2");
    DdlaHandle_t h=nullptr;
    ddlaInit(h,B);
    bool rejected=true;
    for (char job : {'N','V'}) {
        float d=1,w=0,z=0;
        int info=0;
        try {
            pstedc<float>(h,job,1,1,&d,nullptr,&w,&z,1,info);
            rejected=false;
        } catch (const std::invalid_argument&) {}
    }
    ddlaSet(h,MPI_COMM_WORLD,pr,pc,major);
    require_close(h,"both modes reject a handle without ddlaSet",rejected?0:1,0);
    require_close(h,"pstedc handle configures two host workers",h->host_threads==2?0:1,0);
    cases<B,float>(h);cases<B,double>(h);
    if(h->myid==0)std::cout<<"PSTEDC PASS backend="<<int(B)<<" grid="<<pr<<"x"<<pc<<" major="<<major<<std::endl;
    ddlaDestroy(h);
}
} // namespace
int main(int argc,char** argv)
{
    ddla_test_mpi_init(&argc,&argv);int size=0;MPI_Comm_size(MPI_COMM_WORLD,&size);TestOptions options;std::string error;
    if(!parse_options(argc,argv,size,options,error)){std::cerr<<error<<std::endl;MPI_Abort(MPI_COMM_WORLD,2);}
    for(auto grid:options.grids)for(char major:{'R','C'}){
        run<DdlaBackend::CPU>(grid.first,grid.second,major);
#if DDLA_HAS_GPU
        run<DdlaBackend::GPU>(grid.first,grid.second,major);
#endif
    }
    MPI_Finalize();return 0;
}
