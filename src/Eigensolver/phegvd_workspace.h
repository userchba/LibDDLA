#ifndef DDLA_PHEGVD_WORKSPACE_H
#define DDLA_PHEGVD_WORKSPACE_H
#include "Eigensolver/pheevd_driver.h"
#include "Eigensolver/hegst_impl.h"
#include <array>

namespace ddla { namespace spectral_impl {
struct PhegvdPlan {
    DdlaBackend backend{};
    DdlaCommunication communication{};
    char job='N', uplo='U';
    int n=0, nev=0;
    bool vectors=false;
    std::array<int,DDLA_DLEN_> a{},b{},z{};
    HermitianPlan complete{};
};
struct PhegvdWorkspace {
    std::size_t factor_solve_backend=0, factor_solve_host=0;
    std::size_t congruence_backend=0, congruence_host=0;
    PheevdDriverWorkspace eigen{};
    std::size_t backend_bytes=0, host_bytes=0;
};
template<DdlaBackend B,class T>
PhegvdPlan phegvd_check(const DdlaHandle_t&,char,char,int,int,T*,const int*,T*,const int*,
    typename real_type<T>::type*,T*,const int*);
// Preparation is intentionally separate: the public wrapper does not read
// method/tuning options or prepare eigensolver resources before B succeeds.
// Prepared raw callers may create all plans/resources before factorization.
template<class T>
void phegvd_factor_solve_workspace_size(const DdlaHandle_t&,const PhegvdPlan&,T*,std::size_t*,std::size_t*);
template<DdlaBackend B,class T>
void phegvd_factor_run(const DdlaHandle_t&,const PhegvdPlan&,T*,int&,void*,std::size_t,void*,std::size_t);
template<DdlaBackend B,class T>
void phegvd_back_run(const DdlaHandle_t&,const PhegvdPlan&,T*,T*,void*,std::size_t,void*,std::size_t);
// Pure domain-wise maximum. The caller has checked p.complete and prepared
// the selected eigen plan/resources and topology; no owner is created here.
template<class T>
PhegvdWorkspace phegvd_workspace_size(const DdlaHandle_t&,const PhegvdPlan&,const PheevdDriverPlan&,
    const PheevdDriverResources<T>&,T*,T*,typename real_type<T>::type*);
// Fully prepared execution borrows disjoint work and matrix spans.
// The plans, resources and workspace must match the prepared handle state.
template<DdlaBackend B,class T>
void phegvd_run(const DdlaHandle_t&,const PhegvdPlan&,const PheevdDriverPlan&,PheevdDriverResources<T>&,
    const PhegvdWorkspace&,T*,T*,typename real_type<T>::type*,T*,int&,
    void*,std::size_t,void*,std::size_t);
} }
#endif
