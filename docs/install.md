# Install LibDDLA

[简体中文](install.zh-CN.md)

## Dependencies for every build

LibDDLA (Dense Distributed Linear Algebra) always includes the CPU backend. Install these dependencies for CPU-only, CUDA, and HIP builds.

- **Build tools**. CMake 3.18 or newer and a C++17 compiler. The installed public C++ headers support C++11 or newer. HIP builds require CMake 3.21 or newer.
- **MPI**. Install an implementation such as Open MPI or MPICH, including its development headers and runtime launcher. CMake links `MPI::MPI_CXX`. Use the same MPI installation for configuration and launching jobs. MPI is also required in NCCL/RCCL mode for the process grid, communicator setup, and host communication.
- **Host BLAS, CBLAS, and LAPACK**. Use a build of OpenBLAS with LAPACK enabled or Intel oneMKL with the LP64 integer interface. The selected BLAS must export `cblas_cdotc_sub`, `cblas_zdotc_sub`, `cblas_cdotu_sub`, and `cblas_zdotu_sub`. CMake checks these complex dot-product symbols. Host LAPACK is used in GPU builds as well.
- **Optional features**. OpenMP enables threading in the host eigensolver kernels. Building the Fortran bindings requires a Fortran compiler. Building the Python bindings requires a Python 3 interpreter.

For example, the [Linux CPU CI configuration](../.github/workflows/ci.yml) installs `libopenmpi-dev`, `openmpi-bin`, `libopenblas-dev`, and `cmake` on top of a C++ toolchain.

Load your MPI and math-library environment before configuring. To select a combined OpenBLAS library or an LP64 oneMKL runtime explicitly, set `DDLA_CPU_BLAS_LIBRARY` to its library file, such as `/path/to/libopenblas.so` or `/path/to/libmkl_rt.so`. If your BLAS lacks LAPACK, also set `DDLA_LAPACK_LIBRARY`. With the explicit BLAS option unset, CMake accepts an existing library file from the `OPENBLAS` environment variable, then falls back to standard BLAS/LAPACK discovery. See the [CPU-only build example with OpenBLAS](../README.md#cpu-only).

## NVIDIA GPUs with CUDA

Install a CUDA-compatible NVIDIA driver on the GPU nodes and load a CUDA development toolchain. The NVIDIA HPC SDK (NVHPC) is the toolchain used in the LibDDLA HPC3 GPU validation. A standalone CUDA Toolkit also works with CMake and a compatible host compiler. The CUDA build needs the toolkit compiler and development headers, the CUDA runtime, cuBLAS, cuBLASLt, cuSOLVER, and cuRAND. See the [NVIDIA HPC SDK guide](https://docs.nvidia.com/hpc-sdk/compilers/hpc-compilers-user-guide/index.html) and [HPC3 validation configuration](../.ci/hpc3/README.md).

- Configure with `DDLA_USE_CUDA=ON`. Set `CMAKE_CUDA_ARCHITECTURES` to the target SM number, such as `70` for V100 or `80` for A100. See the [CUDA build example](../README.md#cpu--cuda).
- If CMake needs help finding the intended toolkit, set `CUDAToolkit_ROOT`. For a split NVHPC layout, `DDLA_CUDA_MATH_LIBRARY_DIR` can point to the versioned `math_libs/<version>/lib64` directory. The configure output reports the selected CUDA library providers. Individual library paths can be set with `CUBLAS_LIBRARY`, `CUBLASLT_LIBRARY`, `CUSOLVER_LIBRARY`, `CURAND_LIBRARY`, and `CUDART_LIBRARY`.
- **NCCL mode**. Install NCCL development headers and libraries and set `DDLA_USE_CCL=ON`. Make NCCL discoverable through its CMake package or the compiler and linker's normal search paths. LibDDLA uses MPI for the host-side work and NCCL for the CCL device communication path.
- **Direct MPI mode**. Use an MPI stack that accepts CUDA device pointers, for example an Open MPI build with CUDA support and a compatible transport. Set `DDLA_USE_CCL=OFF` for a CUDA build without NCCL, or select the `DdlaCommunication::MPI` policy on a GPU handle in a build that also supports NCCL. See [CUDA-aware MPI](https://docs.open-mpi.org/en/main/tuning-apps/accelerators/cuda.html).

## Hygon DCUs with HIP

Load the Hygon DCU ToolKit (DTK) and driver appropriate for the node. The DTK development environment must supply the HIP compiler and runtime, hipBLAS, hipSOLVER, hipRAND, and the Thrust and CUB compatibility headers used by the HIP sources. AMD GPUs use the corresponding libraries from ROCm. See the [KSSG DTK validation configuration](../.ci/kssg/README.md).

- Configure with `DDLA_USE_HIP=ON` and CMake 3.21 or newer. Let CMake find the HIP compiler in the loaded toolchain and pass `ROCM_PATH` as the DTK root if needed. Set `CMAKE_HIP_ARCHITECTURES` to the device target, such as `gfx906` for the DCUs used in KSSG validation. See the [HIP build example](../README.md#cpu--hip--rocm).
- **Use CCL (RCCL) on DCUs.** Provide the RCCL development headers and library from DTK/ROCm and set `DDLA_USE_CCL=ON`. GPU handles then default to `DdlaCommunication::CCL`.
- **Direct MPI is discouraged for production DCU runs** because of [cross-node correctness issues](hip-dtk.md#device-communication-on-hygon-dcus). For diagnostics, use an MPI stack that supports HIP device pointers from the installed DTK. Select `DdlaCommunication::MPI`, or build with `DDLA_USE_CCL=OFF` to default to MPI. The HIP build still adds `librccl.so` to its link list when it finds the library under `ROCM_PATH/lib` or `ROCM_PATH/lib64`. Keep it available at runtime if the built library records it as a dependency.

## Before running on GPUs

Enable one of `DDLA_USE_CUDA` and `DDLA_USE_HIP` per build. A GPU handle defaults to CCL when built with `DDLA_USE_CCL=ON` and to MPI otherwise. For production DCU jobs, [check that every rank uses CCL](../README.md#communication-modes) before starting the calculation.

**A successful first transfer is insufficient to validate direct GPU-aware MPI.** For diagnostics, first verify that the launcher, loaded MPI library and transport support your device buffers. Then run the following checks.

1. Use the application's message sizes and rank-to-device mapping. For multi-node jobs, confirm that the communicating ranks are on different nodes. Test both allocation bases and interior offsets for sends and receives.
2. Reuse the buffers for at least three transfers, filling them with distinct data each time. Synchronize all streams that prepare the buffers before MPI accesses them. Wait for MPI completion before reading or reusing either buffer.
3. Synchronize the consumer or readback stream before comparing every element with its expected value for that iteration. Check the application's numerical output as well as MPI return codes.

See the [HIP transfer reproducer](hip-mpi-reproducer.md) and the [installed-library smoke test](../README.md#testing).
