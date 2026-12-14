# 安装 LibDDLA

[English](install.md)

## 所有构建的依赖

LibDDLA（Dense Distributed Linear Algebra）始终包含 CPU 后端。纯 CPU、CUDA 和 HIP 构建均需要以下依赖。

- **构建工具**。CMake 3.18 或更新版本，以及支持 C++17 的编译器。安装后的 C++ 公开头文件支持 C++11 或更新标准。HIP 构建要求 CMake 3.21 或更新版本。
- **MPI**。安装 Open MPI 或 MPICH 等实现，包括开发头文件和启动器。CMake 链接 `MPI::MPI_CXX`。配置和运行作业时使用同一套 MPI。选择 NCCL/RCCL 时也需要 MPI 来建立进程网格、初始化通信器和传输主机数据。
- **主机 BLAS、CBLAS 和 LAPACK**。可以使用启用了 LAPACK 的 OpenBLAS，或者使用 LP64 整数接口的 Intel oneMKL。所选 BLAS 必须提供 `cblas_cdotc_sub`、`cblas_zdotc_sub`、`cblas_cdotu_sub` 和 `cblas_zdotu_sub`。CMake 配置时会检查这些复数点积符号。GPU 构建也使用主机 LAPACK。
- **可选功能**。OpenMP 用于主机本征求解内核的多线程计算。构建 Fortran 绑定需要 Fortran 编译器，构建 Python 绑定需要 Python 3 解释器。

例如，[Linux CPU CI 配置](../.github/workflows/ci.yml)在 C++ 工具链基础上安装 `libopenmpi-dev`、`openmpi-bin`、`libopenblas-dev` 和 `cmake`。

运行 CMake 前先加载 MPI 和数学库环境。用 `DDLA_CPU_BLAS_LIBRARY` 显式选择带 LAPACK 的 OpenBLAS 或 LP64 oneMKL 运行库，例如 `/path/to/libopenblas.so` 或 `/path/to/libmkl_rt.so`。如果 BLAS 库没有 LAPACK，再设置 `DDLA_LAPACK_LIBRARY`。未显式指定 BLAS 时，CMake 会先检查 `OPENBLAS` 环境变量是否指向一个现有的库文件，再使用标准的 BLAS/LAPACK 查找机制。见 [CPU 构建示例](../README.md#cpu-only)。

## NVIDIA GPU，使用 CUDA

在 GPU 节点安装与 CUDA 工具链匹配的 NVIDIA 驱动，并加载 CUDA 开发环境。LibDDLA 在 HPC3 上验证时使用 NVIDIA HPC SDK（NVHPC）。独立安装的 CUDA Toolkit 配合兼容的主机编译器也可构建。CUDA 后端需要工具链的编译器、开发头文件、CUDA 运行库、cuBLAS、cuBLASLt、cuSOLVER 和 cuRAND。见 [NVIDIA HPC SDK 指南](https://docs.nvidia.com/hpc-sdk/compilers/hpc-compilers-user-guide/index.html)和 [HPC3 验证配置](../.ci/hpc3/README.md)。

- 配置 `DDLA_USE_CUDA=ON`，并用 `CMAKE_CUDA_ARCHITECTURES` 指定目标 SM，如 V100 的 `70` 或 A100 的 `80`。见 [CUDA 构建示例](../README.md#cpu--cuda)。
- 如果 CMake 找不到所需的工具链，可以设置 `CUDAToolkit_ROOT`。对于 CUDA 工具链和数学库分开安装的 NVHPC 布局，可以用 `DDLA_CUDA_MATH_LIBRARY_DIR` 指向对应版本的 `math_libs/<version>/lib64`。配置输出会列出实际使用的 CUDA 库。也可以分别设置 `CUBLAS_LIBRARY`、`CUBLASLT_LIBRARY`、`CUSOLVER_LIBRARY`、`CURAND_LIBRARY` 和 `CUDART_LIBRARY`。
- **NCCL 模式**。安装 NCCL 开发头文件和库，设置 `DDLA_USE_CCL=ON`，并让 CMake 能找到 NCCL 软件包，或者让编译器和链接器能找到头文件和库。LibDDLA 仍使用 MPI 处理主机侧的通信，CCL 设备通信走 NCCL。
- **直接 MPI 模式**。使用能接受 CUDA 设备指针的 MPI，例如启用 CUDA 支持且传输层与之兼容的 Open MPI。只构建直接 MPI 路径时设置 `DDLA_USE_CCL=OFF`。如果同时编译了 NCCL，也可以在 GPU handle 上选择 `DdlaCommunication::MPI`。见 [CUDA-aware MPI](https://docs.open-mpi.org/en/main/tuning-apps/accelerators/cuda.html)。

## 海光 DCU，使用 HIP

加载与节点适配的海光 DCU ToolKit（DTK）和驱动。DTK 开发环境需要提供 HIP 编译器和运行库、hipBLAS、hipSOLVER、hipRAND，以及 HIP 源码使用的 Thrust 和 CUB 兼容头文件。AMD GPU 则使用 ROCm 中对应的库。见 [KSSG DTK 验证配置](../.ci/kssg/README.md)。

- 使用 CMake 3.21 或更新版本，设置 `DDLA_USE_HIP=ON`。让 CMake 从已加载的工具链中找到 HIP 编译器，必要时将 `ROCM_PATH` 指向 DTK 根目录。用 `CMAKE_HIP_ARCHITECTURES` 指定设备目标，例如 KSSG 验证使用的 `gfx906`。见 [HIP 构建示例](../README.md#cpu--hip--rocm)。
- **DCU 加速建议使用 CCL（RCCL）。** 使用 DTK/ROCm 提供的 RCCL 开发头文件和库，设置 `DDLA_USE_CCL=ON`。这样创建的 GPU 句柄默认使用 `DdlaCommunication::CCL`，无需手动切换。进程网格和主机数据通信仍需 MPI。
- **正式计算不建议使用直接 MPI 模式。** 在 df_dcu 上，跨节点直接传递显存指针时曾出现[收到上一轮数据却没有报错的情况](hip-dtk.md#device-communication-on-hygon-dcus)。如需排查问题，请使用支持当前 DTK 的 HIP 设备指针的 MPI 和传输层，运行时选择 `DdlaCommunication::MPI`，或设置 `DDLA_USE_CCL=OFF` 让 GPU 句柄默认使用 MPI。HIP 构建在 `ROCM_PATH/lib` 或 `ROCM_PATH/lib64` 下发现 `librccl.so` 时仍会把它加入链接列表。若生成的库记录了这项依赖，运行时也需要能找到它。

## GPU 运行前检查

一次构建只启用 `DDLA_USE_CUDA` 和 `DDLA_USE_HIP` 中的一项。启用 `DDLA_USE_CCL=ON` 时 GPU 句柄默认使用 CCL，否则默认使用 MPI。DCU 正式计算前，请[检查所有进程是否都在使用 CCL](../README.md#communication-modes)。

**首次传输成功不足以验证 GPU-aware MPI 的正确性。** 如需排查直接 MPI 通信问题，先确认实际使用的启动器、MPI 动态库和传输层支持该设备的显存缓冲区，再做以下检查。

1. 使用正式作业的消息大小和进程到设备的映射。多节点作业要确认通信双方确实位于不同节点。发送和接收都要测试显存分配的起始地址和内部偏移地址。
2. 复用同一组缓冲区，至少连续传输三轮，每轮写入不同的数据。MPI 访问缓冲区前，同步所有准备收发数据的流。等 MPI 通信完成后再读取或复用缓冲区。
3. 等待后续计算或回读所在的流完成，再逐元素核对本轮期望值。除 MPI 返回码外，还要检查应用的数值结果。

见 [HIP 通信复现程序](hip-mpi-reproducer.md)和[安装后的冒烟测试](../README.md#testing)。
