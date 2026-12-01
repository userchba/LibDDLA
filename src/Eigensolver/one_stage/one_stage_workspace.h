#ifndef DDLA_ONE_STAGE_WORKSPACE_H
#define DDLA_ONE_STAGE_WORKSPACE_H

#include <ddla/ddla.h>
#include "pheevd_one_stage.h"
#include "phetrd_impl.h"
#include "Eigensolver/eig_workspace.h"
#include "Eigensolver/tridiagonal_rows.h"
#include <optional>
#include <array>
#include <cstddef>
#include <type_traits>

namespace ddla { namespace spectral_impl {

// All geometry, collective policy and alias decisions are frozen by check.
// Descriptors retain their rank-local LLD; only shared fields are agreed.
struct OneStagePlan : HetrdPlan {
    char job='N';int nev=0;
    // The full-storage reduction always produces upper reflectors.
    char reflector_uplo() const { return stored_only ? uplo : 'U'; }
    bool backup=false,redirect_output=false; // collective overlap, rank-local choice
    std::array<int,DDLA_DLEN_> z{},saved{},tridiagonal_vectors{};
    std::size_t output_scratch=0,saved_elements=0;
    HermitianPlan complete{};
    PstedcVectorPlan vectors{};PstedcPlan values{};
    selected::Plan selected_plan{};
};
template<class T> OneStagePlan one_stage_check(const DdlaHandle_t&,DdlaBackend,char,char,int,
    const T*,const int*,const typename real_type<T>::type*,const T*,const int*,int nev);
template<class T> OneStagePlan one_stage_check(const DdlaHandle_t&,DdlaBackend,char,char,int,
    const T*,const int*,const typename real_type<T>::type*,const T*,const int*,int nev,bool stored_only);


// The scratch of one_stage_run on this rank (none for n == 0).  Backend, in carving
// order: the reflector scalars tau (n - 1), then a region shared by Hermitian completion,
// the reduction, then eigenvalue-only D&C, or the prepared row solver followed by
// redistribution (plus a compact real 2D tile for complex output), then the
// back-transform. The row slab stays live through redistribution. Overlapping ranks
// keep the smaller of their active input and output tiles from redistribution through
// back-transform. Earlier phases can use that space. Host: the tridiagonal
// (d | e, 2n), then the phases' host scratch, the largest of them. Selected
// vectors keep nev columns; DC keeps n. GPU selected host scratch additionally
// holds a compact upload slab until its source reads have been retired.
template<class T> void one_stage_workspace_size(const DdlaHandle_t&,const OneStagePlan&,
    std::size_t* backend_bytes,std::size_t* host_bytes);

// Pure staged-device payload maxima of completion, reduction, real row
// redistribution and stored-reflector back-transform. DC uses host MPI arrays.
template<class T>std::array<std::size_t,2> one_stage_staging_bytes(const DdlaHandle_t&,const OneStagePlan&);

// Prepare the reduction cache and, only for DC, the row solver upload fence.
// Inherited reduction controls remain available to direct workspace callers.
class OneStageResources : public HetrdResources {
public:
    std::optional<PstedcResources> vectors;
    OneStageResources(const DdlaHandle_t& h,const OneStagePlan& p):HetrdResources(h,p) {
        if(p.n&&p.job=='V'&&!p.selected_plan.n)vectors.emplace(h,p.vectors);
    }
};
// The solve on the caller's scratch; times (may be null) receives the phase timings.
// GPU entry checks the frozen transport before touching matrix or scratch.
// No allocation.
template<DdlaBackend B,class T>
void one_stage_run(const DdlaHandle_t&,const OneStagePlan&,OneStageResources&,T* a,
    typename real_type<T>::type* eval,T* z,int& info,detail::OneStageTimes* times,
    void* backend_work,std::size_t backend_bytes,void* host_work,std::size_t host_bytes);

static_assert(std::is_trivially_copyable<OneStagePlan>::value,"one-stage check owns no resources");
} }
#endif
