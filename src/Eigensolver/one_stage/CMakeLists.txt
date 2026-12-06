# Direct Householder reduction, tridiagonal back-transform and one-stage driver.
target_sources(ddla_lib PRIVATE pheevd_one_stage.cpp phetrd.cpp punmtr_trd.cpp phetrd_cpu_avx2.cpp)

set_source_files_properties(phetrd_cpu_avx2.cpp TARGET_DIRECTORY ddla_lib
    PROPERTIES COMPILE_OPTIONS "${_ddla_cpu_kernel_opts}")
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    set_property(SOURCE phetrd_cpu_avx2.cpp TARGET_DIRECTORY ddla_lib APPEND PROPERTY
        COMPILE_OPTIONS -mno-avx256-split-unaligned-load -mno-avx256-split-unaligned-store)
endif()

if(DDLA_USE_CUDA)
    set_source_files_properties(pheevd_one_stage.cpp phetrd.cpp punmtr_trd.cpp
        TARGET_DIRECTORY ddla_lib PROPERTIES LANGUAGE CUDA)
endif()
if(DDLA_USE_HIP)
    set_source_files_properties(pheevd_one_stage.cpp phetrd.cpp punmtr_trd.cpp
        TARGET_DIRECTORY ddla_lib PROPERTIES LANGUAGE HIP)
endif()
