# Cholesky factorization and the triangular solves built on it.  The source
# set is identical on every backend; potrf_bottom_right_transform.cpp keeps a
# GPU kernel next to its CPU arm (plain C++ in a CPU-only build) and switches
# LANGUAGE under CUDA/HIP.
target_sources(ddla_lib PRIVATE
    potri.cpp
    ppotri.cpp
    potrf.cpp
    potrfBatched.cpp
    ppotrf.cpp
    ppstrf.cpp
    potrf_bottom_right.cpp
    potrf_bottom_right_transform.cpp
    ppotrf_bottom_right.cpp
    ppotrs.cpp
    pposv.cpp
)
# Source properties are looked up in the directory of ddla_lib (src/), so set
# them there explicitly (TARGET_DIRECTORY, CMake >= 3.18).
set_source_files_properties(potrfBatched.cpp TARGET_DIRECTORY ddla_lib
    PROPERTIES COMPILE_OPTIONS "${_ddla_cpu_kernel_opts}")
if(DDLA_USE_CUDA)
    target_sources(ddla_lib PRIVATE potrfBatched_kernels.cpp)
    set_source_files_properties(potrf_bottom_right_transform.cpp potrfBatched_kernels.cpp TARGET_DIRECTORY ddla_lib
        PROPERTIES LANGUAGE CUDA)
endif()
if(DDLA_USE_HIP)
    target_sources(ddla_lib PRIVATE potrfBatched_kernels.cpp)
    set_source_files_properties(potrf_bottom_right_transform.cpp potrfBatched_kernels.cpp TARGET_DIRECTORY ddla_lib
        PROPERTIES LANGUAGE HIP)
endif()
