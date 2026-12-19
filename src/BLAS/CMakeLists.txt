# BLAS wrappers. Sources containing device kernels use CUDA or HIP below.
target_sources(ddla_lib PRIVATE
    trtri.cpp
    copy.cpp
    asum.cpp
    iamin.cpp
    dotu.cpp
    rot.cpp
    rotm.cpp
    rotg.cpp
    rotmg.cpp
    dgmm.cpp
    gemm.cpp
    gemmt.cpp
    gemm_mixed.cpp
    herk.cpp
    her2k.cpp
    hemm.cpp
    hemmt.cpp
    nrm2.cpp
    dot.cpp
    trsm.cpp
    syrk.cpp
    syr2k.cpp
    symm.cpp
    symmt.cpp
    trmm.cpp
    trtrm.cpp
    gemmBatched.cpp
    trsmBatched.cpp
    scal.cpp
    rscl.cpp
    scalBatched.cpp
    geam.cpp
    swap.cpp
    axpy.cpp
    iamax.cpp
)

set(_ddla_blas2_routines
    gbmv gemv gemvBatched gemvStridedBatched ger gerc geru hbmv
    hemv her her2 hpmv hpr hpr2 sbmv spmv
    spr spr2 symv syr syr2 tbmv tbsv tpmv
    tpsv trmv trsv
)
foreach(routine IN LISTS _ddla_blas2_routines)
    target_sources(ddla_lib PRIVATE
        level2/${routine}_check.cpp
        level2/${routine}_workspace.cpp
        level2/${routine}_run.cpp)
endforeach()
unset(_ddla_blas2_routines)

# Source properties are looked up in the directory of the target that
# compiles the source, so every property below must carry
# TARGET_DIRECTORY ddla_lib (CMake >= 3.18) to reach src/CMakeLists.txt.
#
# BLAS/geam.cpp (the OpenMP CPU arm of ddla::geam) and BLAS/gemmBatched.cpp (its CPU arm runs one BLAS gemm per OpenMP thread) are plain host C++
# rounded with -ffp-contract=off, like the eigensolver host kernels
# (src/CMakeLists.txt computes ${_ddla_cpu_kernel_opts}).
set_source_files_properties(geam.cpp gemmBatched.cpp trsmBatched.cpp level2/gemvBatched_run.cpp
    level2/gemvStridedBatched_run.cpp TARGET_DIRECTORY ddla_lib
    PROPERTIES COMPILE_OPTIONS "${_ddla_cpu_kernel_opts}")

set_source_files_properties(scalBatched.cpp TARGET_DIRECTORY ddla_lib
    PROPERTIES COMPILE_OPTIONS "${_ddla_cpu_kernel_opts}")

if(DDLA_USE_CUDA)
    target_sources(ddla_lib PRIVATE gemm_vbatched.cpp geam_kernels.cpp)
    set_source_files_properties(rscl.cpp dgmm.cpp trtrm.cpp gemmt.cpp hemmt.cpp gemm_mixed.cpp gemm_vbatched.cpp geam_kernels.cpp TARGET_DIRECTORY ddla_lib
        PROPERTIES LANGUAGE CUDA)
endif()
if(DDLA_USE_HIP)
    target_sources(ddla_lib PRIVATE gemm_vbatched.cpp geam_kernels.cpp)
    set_source_files_properties(rscl.cpp dgmm.cpp trtrm.cpp gemmt.cpp hemmt.cpp gemm_mixed.cpp gemm_vbatched.cpp geam_kernels.cpp TARGET_DIRECTORY ddla_lib
        PROPERTIES LANGUAGE HIP)
endif()

# The host product kernels must retain host OpenMP/SIMD in dual builds.
target_sources(ddla_lib PRIVATE gemm_mixed_cpu.cpp trtrm_cpu.cpp)
set_source_files_properties(gemm_mixed_cpu.cpp trtrm_cpu.cpp TARGET_DIRECTORY ddla_lib
    PROPERTIES COMPILE_OPTIONS "${_ddla_cpu_kernel_opts}")

# Native IAMIN is an OpenBLAS extension; generic BLAS builds retain a CPU fallback.
target_compile_definitions(ddla_lib PRIVATE
    DDLA_CPU_BLAS_IAMIN=$<BOOL:${DDLA_CPU_BLAS_IAMIN_LINKS}>)

install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/LAPACK-LICENSE
    DESTINATION ${CMAKE_INSTALL_DATADIR}/licenses/LibDDLA RENAME LAPACK-BSD-3-Clause.txt)
