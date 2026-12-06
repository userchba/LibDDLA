// Compile the existing fused Householder algorithms for 256-bit registers.
// The ordinary host translation unit checks the ISA before calling here.
#define DDLA_HH_COMPILE_AVX2
#include "hb2st_householder_grouped_real_fast.h"

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
namespace ddla { namespace detail {
template<class T,int W>
bool hh_avx2_pair(hhpair::real_t<T>* tile,const hhpair::PanelView<T>& panel,int active,bool chain) noexcept {
    using namespace avx2::hhpair_fma;
    using Ops=NativeOps<hhpair::real_t<T>>;
    if(chain) return apply_impl<T,W,Strategy::Chain,Ops>(tile,panel,active);
    return apply_impl<T,W,Strategy::Independent,Ops>(tile,panel,active);
}

template<class T,int W,int K>
bool hh_avx2_group(T* tile,const hhpair::PanelView<T>& panel,const T* gram,std::size_t elements,int active) noexcept {
    avx2::hhgroup_real::PanelView<T,K> grouped;
    static_cast<hhpair::PanelView<T>&>(grouped)=panel;
    grouped.gram=gram;
    grouped.gram_elements=elements;
    return avx2::hhgroup_real_fast::apply_impl<T,W,K,avx2::hhpair_fma::NativeOps<T>>(tile,grouped,active);
}

#define DDLA_PAIR(T,W) template bool hh_avx2_pair<T,W>(hhpair::real_t<T>*,const hhpair::PanelView<T>&,int,bool) noexcept;
#define DDLA_GROUP(T,W,K) template bool hh_avx2_group<T,W,K>(T*,const hhpair::PanelView<T>&,const T*,std::size_t,int) noexcept;
#define DDLA_WIDTH(W) DDLA_PAIR(float,W) DDLA_PAIR(double,W) DDLA_PAIR(std::complex<float>,W) DDLA_PAIR(std::complex<double>,W) \
    DDLA_GROUP(float,W,4) DDLA_GROUP(float,W,6) DDLA_GROUP(double,W,4) DDLA_GROUP(double,W,6)
DDLA_WIDTH(8)
DDLA_WIDTH(16)
DDLA_WIDTH(32)
DDLA_WIDTH(64)
#undef DDLA_WIDTH
#undef DDLA_GROUP
#undef DDLA_PAIR
}}
#endif
