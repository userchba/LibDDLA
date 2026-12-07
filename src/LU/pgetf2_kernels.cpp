#include "ddla_connector.h"
#include "pgetf2_kernels.h"
#include "ddla_stream.h"
#include "BLAS/rscl_device.h"

#include <climits>
#include <cassert>
#include <cstring>
#include <algorithm>
#include <complex>
#include <type_traits>

namespace ddla::detail {

namespace {

struct PivotBatch {
    int values[kLuPivotBatch];
};

__global__ void store_pivots_kernel(int count, PivotBatch batch, int* destination)
{
    if (threadIdx.x < count) destination[threadIdx.x] = batch.values[threadIdx.x];
}

__global__ void copy_pivots_kernel(int count, const int* source, int* destination, int offset)
{
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < std::size_t(count);
         i += std::size_t(gridDim.x) * blockDim.x)
        destination[i] = source[i] + offset;
}

constexpr int kPivotThreads = 256;

template <typename T>
struct alignas(sizeof(T) * 2) DeviceComplex {
    T real;
    T imag;
};

// The pivot kernels use the plain-component DeviceComplex above, rather
// than the thrust::complex mapping in helpers.h; keep their arithmetic and
// workspace representation unchanged.
template <typename T>
struct PivotScalar {
    using type = T;
};

template <>
struct PivotScalar<std::complex<float>> {
    using type = DeviceComplex<float>;
};

template <>
struct PivotScalar<std::complex<double>> {
    using type = DeviceComplex<double>;
};

template <typename T>
using PivotScalarT = typename PivotScalar<T>::type;

template <typename DeviceT>
struct PivotCandidate {
    double metric;
    int local_index;
    // ROCm may use a vector store for complex<float>; keep the value aligned.
    alignas(16) DeviceT value;
};

template <typename T>
__device__ __forceinline__ double component_abs(T value)
{
    return static_cast<double>(value < T(0) ? -value : value);
}

template <typename T>
__device__ __forceinline__ double pivot_metric(T value)
{
    return component_abs(value);
}

template <typename T>
__device__ __forceinline__ double pivot_metric(DeviceComplex<T> value)
{
    return component_abs(value.real) + component_abs(value.imag);
}

__device__ __forceinline__ bool better_candidate(
    double candidate_metric, int candidate_index,
    double current_metric, int current_index)
{
    return candidate_metric > current_metric
        || (candidate_metric == current_metric
            && candidate_index < current_index);
}

template <typename DeviceT>
__global__ void find_local_pivot_kernel(const DeviceT* column, int length,
                                        PivotCandidate<DeviceT>* result)
{
    __shared__ double metrics[kPivotThreads];
    __shared__ int indices[kPivotThreads];

    const int tid = threadIdx.x;
    double best_metric = -1.0;
    int best_index = INT_MAX;
    for(int index = tid; index < length; index += blockDim.x){
        const DeviceT value = column[index];
        const double metric = pivot_metric(value);
        if(better_candidate(metric, index, best_metric, best_index)){
            best_metric = metric;
            best_index = index;
        }
    }
    metrics[tid] = best_metric;
    indices[tid] = best_index;
    __syncthreads();

    for(int stride = kPivotThreads / 2; stride > 0; stride /= 2){
        if(tid < stride
           && better_candidate(metrics[tid + stride], indices[tid + stride],
                               metrics[tid], indices[tid])){
            metrics[tid] = metrics[tid + stride];
            indices[tid] = indices[tid + stride];
        }
        __syncthreads();
    }

    if(tid == 0){
        const int selected = indices[0];
        result->metric = metrics[0];
        result->local_index = selected;
        result->value = selected >= 0 && selected < length
                      ? column[selected] : DeviceT{};
    }
    return;
}

template <typename DeviceT>
__global__ void rscl_update_kernel(int rows, int cols, DeviceT pivot,
                                   DeviceT* column, const DeviceT* pivot_row,
                                   DeviceT* trailing, int lld)
{
    const std::size_t row = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (row >= std::size_t(rows)) return;

    const DeviceT multiplier = gpu_divide(column[row], pivot);
    column[row] = multiplier;
    for (int col = 0; col < cols; ++col)
        trailing[row + std::size_t(col) * lld] -= multiplier * pivot_row[col];
}

template <typename T>
T to_host_scalar(const PivotScalarT<T>& value)
{
    if constexpr (std::is_same_v<T, std::complex<float>>
                  || std::is_same_v<T, std::complex<double>>){
        return T(value.real, value.imag);
    }else{
        return value;
    }
}

} // namespace

void pgetf2_store_pivots(const DdlaHandle_t& handle, int count, const int* host_pivots, int* pivots)
{
    assert(count >= 0 && count <= kLuPivotBatch);
    if (count == 0) return;
    PivotBatch batch{};
    std::memcpy(batch.values, host_pivots, std::size_t(count) * sizeof(int));
    store_pivots_kernel<<<1, kLuPivotBatch, 0, static_cast<gpuStream_t>(handle->stream)>>>(count, batch, pivots);
    GPU_CHECK(gpuGetLastError());
}

void pgetf2_copy_pivots(const DdlaHandle_t& handle, int count, const int* source, int* destination, int offset)
{
    if (count == 0) return;
    const int blocks = static_cast<int>(std::min<std::size_t>((std::size_t(count) + 255) / 256, 65535));
    copy_pivots_kernel<<<blocks, 256, 0, static_cast<gpuStream_t>(handle->stream)>>>(count, source, destination, offset);
    GPU_CHECK(gpuGetLastError());
}

template <typename T>
std::size_t pgetf2_pivot_workspace_size()
{
    using DeviceT = PivotScalarT<T>;
    static_assert(sizeof(DeviceT) == sizeof(T));
    return sizeof(PivotCandidate<DeviceT>);
}

template <typename T>
void pgetf2_find_local_pivot(const DdlaHandle_t& handle, const T* d_column, int length,
                             void* d_workspace,
                             double& metric, int& local_index, T& value)
{
    const gpuStream_t stream = static_cast<gpuStream_t>(handle->stream);
    using DeviceT = PivotScalarT<T>;
    static_assert(sizeof(DeviceT) == sizeof(T));

    auto* d_result = static_cast<PivotCandidate<DeviceT>*>(d_workspace);
    find_local_pivot_kernel<<<1, kPivotThreads, 0, stream>>>(
        reinterpret_cast<const DeviceT*>(d_column), length, d_result);
    DDLA_CHECK(ddlaGetLastError(handle));

    PivotCandidate<DeviceT> result{};
    DDLA_CHECK(ddlaMemcpy(handle, &result, d_result, sizeof(result)));
    DDLA_CHECK(ddlaSynchronize(handle));

    metric = result.metric;
    local_index = result.local_index;
    value = to_host_scalar<T>(result.value);
    return;
}

template <typename T>
void pgetf2_rscl_update(const DdlaHandle_t& handle, int rows, int cols,
                        const T& pivot, T* column, const T* pivot_row,
                        T* trailing, int lld)
{
    using DeviceT = DeviceScalarT<T>;
    static_assert(sizeof(DeviceT) == sizeof(T));
    constexpr int threads = 256;
    const int blocks = 1 + (rows - 1) / threads;
    const auto stream = static_cast<gpuStream_t>(handle->stream);
    rscl_update_kernel<<<blocks, threads, 0, stream>>>(
        rows, cols, to_device_scalar(pivot),
        reinterpret_cast<DeviceT*>(column), reinterpret_cast<const DeviceT*>(pivot_row),
        reinterpret_cast<DeviceT*>(trailing), lld);
    DDLA_CHECK(ddlaGetLastError(handle));
}

template std::size_t pgetf2_pivot_workspace_size<float>();
template std::size_t pgetf2_pivot_workspace_size<double>();
template std::size_t pgetf2_pivot_workspace_size<std::complex<float>>();
template std::size_t pgetf2_pivot_workspace_size<std::complex<double>>();

template void pgetf2_find_local_pivot<float>(
    const DdlaHandle_t&, const float*, int, void*, double&, int&, float&);
template void pgetf2_find_local_pivot<double>(
    const DdlaHandle_t&, const double*, int, void*, double&, int&, double&);
template void pgetf2_find_local_pivot<std::complex<float>>(
    const DdlaHandle_t&, const std::complex<float>*, int, void*,
    double&, int&, std::complex<float>&);
template void pgetf2_find_local_pivot<std::complex<double>>(
    const DdlaHandle_t&, const std::complex<double>*, int, void*,
    double&, int&, std::complex<double>&);

template void pgetf2_rscl_update<float>(
    const DdlaHandle_t&, int, int, const float&, float*,
    const float*, float*, int);
template void pgetf2_rscl_update<double>(
    const DdlaHandle_t&, int, int, const double&, double*,
    const double*, double*, int);
template void pgetf2_rscl_update<std::complex<float>>(
    const DdlaHandle_t&, int, int, const std::complex<float>&, std::complex<float>*,
    const std::complex<float>*, std::complex<float>*, int);
template void pgetf2_rscl_update<std::complex<double>>(
    const DdlaHandle_t&, int, int, const std::complex<double>&, std::complex<double>*,
    const std::complex<double>*, std::complex<double>*, int);

} // namespace ddla::detail
