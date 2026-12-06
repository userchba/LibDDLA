#ifndef DDLA_HB2ST_HOUSEHOLDER_SIMD_H
#define DDLA_HB2ST_HOUSEHOLDER_SIMD_H

#include "hb2st_householder_paired.h"
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <cpuid.h>
#endif

// The AVX2 translation unit instantiates the same panel kernels in its own
// namespace. Their argument records are the target-independent paired panels.
#ifdef DDLA_HH_COMPILE_AVX2
#define DDLA_HH_NATIVE_TARGET "avx2,fma"
#define DDLA_HH_NATIVE_BEGIN namespace avx2 {
#define DDLA_HH_NATIVE_END }
#else
#define DDLA_HH_NATIVE_TARGET "avx512f,fma"
#define DDLA_HH_NATIVE_BEGIN
#define DDLA_HH_NATIVE_END
#endif

namespace ddla { namespace detail {
inline bool hh_avx2_supported() noexcept {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    // Some GCC runtimes return no extensions for an unrecognized CPUID vendor.
    // Query the feature bits and the OS-enabled XMM/YMM state independently.
    static const bool available = [] {
        unsigned eax, ebx, ecx, edx;
        constexpr unsigned required = bit_AVX | bit_FMA | bit_OSXSAVE;
        if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx) || (ecx & required) != required)
            return false;
        if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) || !(ebx & bit_AVX2))
            return false;
        __asm__ volatile ("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
        return (eax & 0x6u) == 0x6u;
    }();
    return available;
#else
    return false;
#endif
}

template<class T,int W>
bool hh_avx2_pair(hhpair::real_t<T>*,const hhpair::PanelView<T>&,int active,bool chain) noexcept;

template<class T,int W,int K>
bool hh_avx2_group(T*,const hhpair::PanelView<T>&,const T* gram,std::size_t elements,int active) noexcept;
}}
#endif
