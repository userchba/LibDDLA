# PBLAS-level distributed operations: the parallel GEMM family, triangular
# multiplies/solves, pivoting (plapiv) and row swaps (pswap).  The source set
# is identical on every backend; pdam.cpp and pgeadd.cpp keep a GPU kernel
# next to their CPU arm (plain C++ in a CPU-only build) and switch LANGUAGE
# under CUDA/HIP.
target_sources(ddla_lib PRIVATE
    ptrtri.cpp
    pblas_level1.cpp
    pamax.cpp
    pamin.cpp
    pasum.cpp
    pnrm2.cpp
    pdot.cpp
    pdotu.cpp
    pdotc.cpp
    pcopy.cpp
    paxpy.cpp
    prot.cpp
    protm.cpp
    protg.cpp
    protmg.cpp
    pdiag_logdet.cpp
    pdgmm.cpp
    pscal.cpp
    pgemm.cpp
    pgemm_check.cpp
    pgemm_workspace_size.cpp
    pgemm_run.cpp
    pgemmt.cpp
    pherk.cpp
    pher2k.cpp
    psyrk.cpp
    psyr2k.cpp
    prankk_impl.cpp
    pgemm_select.cpp
    ptrtrs.cpp
    ptrmm.cpp
    phemm.cpp
    phemmt.cpp
    psymm.cpp
    psymmt.cpp
    ptrtrm.cpp
    plapiv.cpp
    pswap.cpp
    pgeadd.cpp
    pgemr2d.cpp
    pdam.cpp
)
set(_ddla_pblas2_routines
    pgemv pger pgerc pgeru phemv pher pher2 psymv psyr psyr2 ptrmv ptrsv)
foreach(routine IN LISTS _ddla_pblas2_routines)
    target_sources(ddla_lib PRIVATE
        level2/${routine}_check.cpp
        level2/${routine}_workspace.cpp
        level2/${routine}_run.cpp)
endforeach()
unset(_ddla_pblas2_routines)

# Source properties are looked up in the directory of ddla_lib (src/), so set
# them there explicitly (TARGET_DIRECTORY, CMake >= 3.18).
if(DDLA_USE_CUDA)
    set_source_files_properties(pdam.cpp pgeadd.cpp phemm.cpp TARGET_DIRECTORY ddla_lib
        PROPERTIES LANGUAGE CUDA)
endif()
if(DDLA_USE_HIP)
    set_source_files_properties(pdam.cpp pgeadd.cpp phemm.cpp pnrm2.cpp TARGET_DIRECTORY ddla_lib
        PROPERTIES LANGUAGE HIP)
endif()
