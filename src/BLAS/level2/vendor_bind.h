#pragma once

#include "ddla_stream.h"

#if DDLA_HAS_GPU
#define DDLA_LEVEL2_GPU(T, routine) static constexpr auto gpu = DDLA_GPU_BLAS(routine)
#else
#define DDLA_LEVEL2_GPU(T, routine)
#endif

// Use in a run file to declare one Fortran symbol and bind both vendor calls.
#define DDLA_LEVEL2_BIND(T, cpu_name, gpu_name) \
    extern "C" VendorSignature<T> cpu_name; \
    template <> struct Vendor<T> { \
        static constexpr auto cpu = cpu_name; \
        DDLA_LEVEL2_GPU(T, gpu_name); \
    }
