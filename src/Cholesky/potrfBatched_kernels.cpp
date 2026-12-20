#include "BLAS/blas_impl.h"
#include "ddla_connector.h"
#include "ddla_stream.h"
#include "helpers.h"
#include "instantiate.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ddla {
namespace lapack_impl {

#if DDLA_HAS_GPU

namespace {

constexpr int kPanelNB = 32;
constexpr int kHostChunk = 512;

inline int potrf_outer_nb(int n)
{
    if (n >= 2048) return 512;
    if (n >= 1024) return 256;
    if (n >= 512) return 128;
    if (n >= 128) return 64;
    return 32;
}

inline std::size_t align256(std::size_t bytes)
{
    return ((bytes + 255) / 256) * 256;
}

template <typename DevT, typename R>
__device__ __forceinline__ R dev_real_part(DevT v)
{
    if constexpr (std::is_same_v<DevT, R>) return v;
    else return v.real();
}

template <typename DevT, typename R>
__device__ __forceinline__ DevT dev_make_real(R r)
{
    if constexpr (std::is_same_v<DevT, R>) return r;
    else return DevT(r, R(0));
}

template <typename DevT>
__global__ void conj_flip_tri_kernel(
    bool to_lower, int n, DevT* const* Aarray, int lda, int batchCount)
{
    const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int c = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (r >= n || c >= n || r <= c) return; // iterate strictly lower (r > c)
    const long long ld = static_cast<long long>(lda);
    for (int b = static_cast<int>(blockIdx.z); b < batchCount; b += static_cast<int>(gridDim.z)) {
        DevT* const a = Aarray[b];
        if (to_lower) {
            a[static_cast<long long>(r) + static_cast<long long>(c) * ld] =
                detail::device_conj(a[static_cast<long long>(c) + static_cast<long long>(r) * ld]);
        } else {
            a[static_cast<long long>(c) + static_cast<long long>(r) * ld] =
                detail::device_conj(a[static_cast<long long>(r) + static_cast<long long>(c) * ld]);
        }
    }
}

// Always factors the LOWER triangle of A[k:k+jb, k:k+jb] (jb <= 32) in LDS.
template <typename DevT, typename R, int NB>
__global__ void potrf_panel_lower_kernel(
    int k, int jb, DevT* const* Aarray, int lda, int* infoArray, int batchCount)
{
    __shared__ DevT sA[NB][NB + 1];
    __shared__ R sInv;
    __shared__ int sFail;

    const int tx = static_cast<int>(threadIdx.x); // 0..31
    const int ty = static_cast<int>(threadIdx.y); // 0..7
    const long long ld = static_cast<long long>(lda);
    const long long diag_off = static_cast<long long>(k) * (ld + 1);

    for (int b = static_cast<int>(blockIdx.x); b < batchCount; b += static_cast<int>(gridDim.x)) {
        if (tx == 0 && ty == 0) sFail = infoArray[b];
        __syncthreads();
        if (sFail != 0) continue;

        DevT* const a = Aarray[b] + diag_off;
        for (int j = ty; j < jb; j += 8) {
            if (tx < jb && tx >= j) {
                sA[tx][j] = a[static_cast<long long>(tx) + static_cast<long long>(j) * ld];
            }
        }
        __syncthreads();

        int local_fail = 0;
        for (int j = 0; j < jb; ++j) {
            if (tx == 0 && ty == 0) {
                const R d = dev_real_part<DevT, R>(sA[j][j]);
                if (!(d > R(0))) {
                    sFail = k + j + 1;
                    infoArray[b] = sFail;
                } else {
                    const R r = sqrt(d);
                    sA[j][j] = dev_make_real<DevT, R>(r);
                    sInv = R(1) / r;
                    sFail = 0;
                }
            }
            __syncthreads();
            if (sFail != 0) {
                local_fail = sFail;
                break;
            }
            if (ty == 0 && tx > j && tx < jb) {
                sA[tx][j] *= sInv;
            }
            __syncthreads();
            for (int r = j + 1 + ty; r < jb; r += 8) {
                if (tx > j && tx <= r) {
                    sA[r][tx] -= sA[r][j] * detail::device_conj(sA[tx][j]);
                }
            }
            __syncthreads();
        }

        if (local_fail == 0) {
            for (int j = ty; j < jb; j += 8) {
                if (tx < jb && tx >= j) {
                    a[static_cast<long long>(tx) + static_cast<long long>(j) * ld] = sA[tx][j];
                }
            }
        }
        __syncthreads();
    }
}

// Inverts each diagonal 32x32 block of lower-triangular L[k:k+jb, k:k+jb] and
// stores L_ii^{-H} (UPPER triangular, zeros strictly below diagonal) into
// inv_base[b * inv_ld * inv_ld] with leading dim inv_ld (= nb_outer).
template <typename DevT, typename R, int NB>
__global__ void trtri_diag_conjT_32_kernel(
    int k, int jb, DevT* const* Aarray, int lda,
    DevT* inv_base, int inv_ld, const int* infoArray, int batchCount)
{
    __shared__ DevT sL[NB][NB + 1];
    __shared__ DevT sInv[NB][NB + 1];
    __shared__ int sFail;

    const int blk = static_cast<int>(blockIdx.x);
    const int p = blk * NB;
    const int pb = min(NB, jb - p);
    if (pb <= 0) return;

    const int tx = static_cast<int>(threadIdx.x); // 0..31
    const int ty = static_cast<int>(threadIdx.y); // 0..7
    const long long ld = static_cast<long long>(lda);
    const long long ild = static_cast<long long>(inv_ld);
    const long long inv_stride = ild * ild;

    for (int b = static_cast<int>(blockIdx.y); b < batchCount; b += static_cast<int>(gridDim.y)) {
        if (tx == 0 && ty == 0) sFail = infoArray[b];
        __syncthreads();

        DevT* const inv_out = inv_base + static_cast<long long>(b) * inv_stride
                            + static_cast<long long>(p) * (ild + 1);
        if (sFail != 0) {
            for (int j = ty; j < pb; j += 8) {
                if (tx < pb) {
                    inv_out[static_cast<long long>(tx) + static_cast<long long>(j) * ild] = DevT(0);
                }
            }
            __syncthreads();
            continue;
        }

        DevT* const a = Aarray[b] + static_cast<long long>(k + p) * (ld + 1);
        for (int j = ty; j < pb; j += 8) {
            if (tx < pb) {
                sL[tx][j] = (tx >= j)
                    ? a[static_cast<long long>(tx) + static_cast<long long>(j) * ld]
                    : DevT(0);
                sInv[tx][j] = DevT(0);
            }
        }
        __syncthreads();

        // Parallel column-wise forward substitution for lower-triangular L^{-1}.
        // Column j (0..pb-1) is completely independent across threads j!
        if (ty == 0 && tx < pb) {
            const int j = tx;
            const R djj = dev_real_part<DevT, R>(sL[j][j]);
            sInv[j][j] = (djj != R(0)) ? dev_make_real<DevT, R>(R(1) / djj) : DevT(0);
            for (int i = j + 1; i < pb; ++i) {
                DevT acc(0);
                for (int m = j; m < i; ++m) {
                    acc -= sL[i][m] * sInv[m][j];
                }
                const R dii = dev_real_part<DevT, R>(sL[i][i]);
                sInv[i][j] = (dii != R(0)) ? (acc * (R(1) / dii)) : DevT(0);
            }
        }
        __syncthreads();

        // Store conjugate transpose L_ii^{-H} (upper triangle populated, lower zero).
        for (int j = ty; j < pb; j += 8) {
            if (tx < pb) {
                inv_out[static_cast<long long>(tx) + static_cast<long long>(j) * ild] =
                    (tx <= j) ? detail::device_conj(sInv[j][tx]) : DevT(0);
            }
        }
        __syncthreads();
    }
}

template <typename DevT>
__global__ void fill_panel_ptrs_kernel(
    int k, int off, int mode, int p, int sz, int inv_ld, int tmp_ld,
    DevT* const* Aarray, int lda,
    DevT* inv_base, DevT* w_base, DevT* tmp_base,
    int batchCount,
    DevT** pA, DevT** pB, DevT** pC)
{
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= batchCount) return;
    const long long ld = static_cast<long long>(lda);
    const long long ild = static_cast<long long>(inv_ld);
    const long long inv_stride = ild * ild;
    const long long tmp_stride = static_cast<long long>(tmp_ld) * ild;
    DevT* const base = Aarray[b];
    DevT* const invb = inv_base + static_cast<long long>(b) * inv_stride;
    DevT* const wb = w_base + static_cast<long long>(b) * inv_stride;
    DevT* const tmpb = tmp_base + static_cast<long long>(b) * tmp_stride;

    if (mode == 0) {
        // Sub-panel A21 update: tmp = A21 * inv11^H  (A21 at (k+p+sz, k+p), inv11^H at (p, p))
        pA[b] = base + static_cast<long long>(k + p + sz) + static_cast<long long>(k + p) * ld;
        pB[b] = invb + static_cast<long long>(p) * (ild + 1);
        pC[b] = tmpb;
    } else if (mode == 1) {
        // Sub-panel A22 update: A22 -= A21 * A21^H
        pA[b] = tmpb;
        pB[b] = base + static_cast<long long>(k + p + sz) * (ld + 1);
        pC[b] = base + static_cast<long long>(k + p + sz) + static_cast<long long>(k + p) * ld;
    } else if (mode == 2) {
        // trtri merge step 1: W = L21^H * inv2  (L21 at (k+p+sz, k+p), inv2 at (p+sz, p+sz), W at (p, p+sz))
        pA[b] = base + static_cast<long long>(k + p + sz) + static_cast<long long>(k + p) * ld;
        pB[b] = invb + static_cast<long long>(p + sz) * (ild + 1);
        pC[b] = wb + static_cast<long long>(p) + static_cast<long long>(p + sz) * ild;
    } else {
        // trtri merge step 2: inv12 = -inv1 * W
        pA[b] = invb + static_cast<long long>(p) * (ild + 1);
        pB[b] = wb + static_cast<long long>(p) + static_cast<long long>(p + sz) * ild;
        pC[b] = invb + static_cast<long long>(p) + static_cast<long long>(p + sz) * ild;
    }
    (void)off;
}

template <typename DevT>
__global__ void copy_tmp_to_A21_kernel(
    int k, int jb, int rem, int tmp_ld,
    const DevT* tmp_base, int inv_ld,
    DevT* const* Aarray, int lda, int batchCount)
{
    const int r = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int c = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (r >= rem || c >= jb) return;
    const long long ld = static_cast<long long>(lda);
    const long long tld = static_cast<long long>(tmp_ld);
    const long long tmp_stride = tld * static_cast<long long>(inv_ld);
    const long long dst_off = static_cast<long long>(k + jb) + static_cast<long long>(k) * ld;
    for (int b = static_cast<int>(blockIdx.z); b < batchCount; b += static_cast<int>(gridDim.z)) {
        const DevT* const src = tmp_base + static_cast<long long>(b) * tmp_stride;
        DevT* const dst = Aarray[b] + dst_off;
        dst[static_cast<long long>(r) + static_cast<long long>(c) * ld] =
            src[static_cast<long long>(r) + static_cast<long long>(c) * tld];
    }
}

template <typename T>
inline gpublasStatus_t gpublasSyrkHerkLowerN(
    gpublasHandle_t handle, int n, int k,
    const typename real_type<T>::type& alpha,
    const T* A, int lda,
    const typename real_type<T>::type& beta,
    T* C, int ldc)
{
    if constexpr (std::is_same_v<T, float>) {
        return gpublasSsyrk(handle, GPUBLAS_FILL_MODE_LOWER, GPUBLAS_OP_N, n, k, &alpha, A, lda, &beta, C, ldc);
    } else if constexpr (std::is_same_v<T, double>) {
        return gpublasDsyrk(handle, GPUBLAS_FILL_MODE_LOWER, GPUBLAS_OP_N, n, k, &alpha, A, lda, &beta, C, ldc);
    } else if constexpr (std::is_same_v<T, std::complex<float>>) {
        return gpublasCherk(handle, GPUBLAS_FILL_MODE_LOWER, GPUBLAS_OP_N, n, k, &alpha,
            reinterpret_cast<const gpublasComplex*>(A), lda, &beta,
            reinterpret_cast<gpublasComplex*>(C), ldc);
    } else {
        return gpublasZherk(handle, GPUBLAS_FILL_MODE_LOWER, GPUBLAS_OP_N, n, k, &alpha,
            reinterpret_cast<const gpublasDoubleComplex*>(A), lda, &beta,
            reinterpret_cast<gpublasDoubleComplex*>(C), ldc);
    }
}

} // namespace

std::size_t potrf_batched_gpu_workspace_bytes(int n, int batchCount, std::size_t elem_bytes)
{
    if (n <= kPanelNB || batchCount <= 0) return 0;
    const int nb = potrf_outer_nb(n);
    const int max_rem = std::max(0, n - nb);
    const int tmp_ld = std::max(1, std::max(max_rem, nb));
    const std::size_t b = static_cast<std::size_t>(batchCount);
    const std::size_t inv_bytes = align256(b * static_cast<std::size_t>(nb) * nb * elem_bytes);
    const std::size_t w_bytes = align256(b * static_cast<std::size_t>(nb) * nb * elem_bytes);
    const std::size_t tmp_bytes = align256(b * static_cast<std::size_t>(tmp_ld) * nb * elem_bytes);
    const std::size_t ptr_bytes = align256(3 * b * sizeof(void*));
    return inv_bytes + w_bytes + tmp_bytes + ptr_bytes;
}

template <typename T>
void potrf_batched_gpu_launch(
    const DdlaHandle_t& handle,
    bool upper,
    int n,
    T* const Aarray[],
    int lda,
    int* infoArray,
    int batchCount,
    void* backend_work,
    std::size_t backend_bytes)
{
    if (n <= 0 || batchCount <= 0) return;
    using DevT = detail::DeviceScalarT<T>;
    using R = typename real_type<T>::type;
    auto* const stream = static_cast<gpuStream_t>(handle->stream);
    auto* const blas = static_cast<gpublasHandle_t>(handle->blasH);
    GPU_CHECK(gpuMemsetAsync(infoArray, 0, static_cast<std::size_t>(batchCount) * sizeof(int), stream));

    if (upper && n > 1) {
        const unsigned gxy = static_cast<unsigned>((n + 15) / 16);
        const unsigned gz = static_cast<unsigned>(std::min(batchCount, 32768));
        conj_flip_tri_kernel<DevT><<<dim3(gxy, gxy, gz), dim3(16, 16, 1), 0, stream>>>(
            true, n, reinterpret_cast<DevT* const*>(Aarray), lda, batchCount);
        GPU_CHECK(gpuGetLastError());
    }

    if (n <= kPanelNB) {
        const unsigned gx = static_cast<unsigned>(std::min(batchCount, 65535));
        potrf_panel_lower_kernel<DevT, R, kPanelNB><<<gx, dim3(32, 8, 1), 0, stream>>>(
            0, n, reinterpret_cast<DevT* const*>(Aarray), lda, infoArray, batchCount);
        GPU_CHECK(gpuGetLastError());
        if (upper && n > 1) {
            const unsigned gxy = static_cast<unsigned>((n + 15) / 16);
            const unsigned gz = static_cast<unsigned>(std::min(batchCount, 32768));
            conj_flip_tri_kernel<DevT><<<dim3(gxy, gxy, gz), dim3(16, 16, 1), 0, stream>>>(
                false, n, reinterpret_cast<DevT* const*>(Aarray), lda, batchCount);
            GPU_CHECK(gpuGetLastError());
        }
        return;
    }

    const int nb = potrf_outer_nb(n);
    const int max_rem = std::max(0, n - nb);
    const int tmp_ld = std::max(1, std::max(max_rem, nb));
    const std::size_t b = static_cast<std::size_t>(batchCount);
    const std::size_t elem_bytes = sizeof(T);
    const std::size_t inv_bytes = align256(b * static_cast<std::size_t>(nb) * nb * elem_bytes);
    const std::size_t w_bytes = align256(b * static_cast<std::size_t>(nb) * nb * elem_bytes);
    const std::size_t tmp_bytes = align256(b * static_cast<std::size_t>(tmp_ld) * nb * elem_bytes);
    const std::size_t ptr_bytes = align256(3 * b * sizeof(void*));
    assert(backend_work != nullptr && backend_bytes >= inv_bytes + w_bytes + tmp_bytes + ptr_bytes);
    (void)backend_bytes; (void)ptr_bytes;

    char* cur = static_cast<char*>(backend_work);
    T* const d_inv = reinterpret_cast<T*>(cur); cur += inv_bytes;
    T* const d_W = reinterpret_cast<T*>(cur); cur += w_bytes;
    T* const d_tmp = reinterpret_cast<T*>(cur); cur += tmp_bytes;
    T** const pA = reinterpret_cast<T**>(cur);
    T** const pB = pA + b;
    T** const pC = pB + b;

    const unsigned pgrid = static_cast<unsigned>((batchCount + 255) / 256);
    const unsigned bgrid = static_cast<unsigned>(std::min(batchCount, 65535));
    const unsigned gy_diag = static_cast<unsigned>(std::min(batchCount, 32768));
    const T one(1), neg_one(-1), zero(0);
    const R r_one(1), r_neg_one(-1);

    // Stage host pointers once (for complex herk4) only when n >= 1024.
    constexpr bool is_complex = !std::is_same_v<T, R>;
    const bool use_herk_possible = is_complex && (n >= 1024);
    T* h_A_stack[kHostChunk];
    const bool staged_once = use_herk_possible && (batchCount <= kHostChunk);
    if (staged_once) {
        GPU_CHECK(gpuMemcpyAsync(h_A_stack, Aarray,
            static_cast<std::size_t>(batchCount) * sizeof(T*), gpuMemcpyDeviceToHost, stream));
        GPU_CHECK(gpuStreamSynchronize(stream));
    }
    // Zero d_inv once so strictly-lower off-diagonal 32x32 blocks remain zero during trtri merges.
    GPU_CHECK(gpuMemsetAsync(d_inv, 0, b * static_cast<std::size_t>(nb) * nb * elem_bytes, stream));
    const long long ld = static_cast<long long>(lda);
    const long long tmp_stride = static_cast<long long>(tmp_ld) * static_cast<long long>(nb);

    // Invert lower-triangular L[k0:k0+jb, k0:k0+jb] -> upper-triangular L^{-H} in d_inv[0:jb, 0:jb].
    auto invert_lower_to_inv = [&](int k0, int jb) {
        const int ndiag = (jb + kPanelNB - 1) / kPanelNB;
        trtri_diag_conjT_32_kernel<DevT, R, kPanelNB><<<dim3(ndiag, gy_diag, 1), dim3(32, 8, 1), 0, stream>>>(
            k0, jb, reinterpret_cast<DevT* const*>(Aarray), lda,
            reinterpret_cast<DevT*>(d_inv), nb, infoArray, batchCount);
        GPU_CHECK(gpuGetLastError());

        for (int sz = kPanelNB; sz < jb; sz *= 2) {
            for (int p = 0; p + sz < jb; p += 2 * sz) {
                const int sz2 = std::min(sz, jb - (p + sz));
                fill_panel_ptrs_kernel<DevT><<<pgrid, 256, 0, stream>>>(
                    k0, 0, 2, p, sz, nb, tmp_ld,
                    reinterpret_cast<DevT* const*>(Aarray), lda,
                    reinterpret_cast<DevT*>(d_inv), reinterpret_cast<DevT*>(d_W), reinterpret_cast<DevT*>(d_tmp),
                    batchCount, reinterpret_cast<DevT**>(pA), reinterpret_cast<DevT**>(pB), reinterpret_cast<DevT**>(pC));
                GPU_CHECK(gpuGetLastError());
                blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
                    handle, 'C', 'N', sz, sz2, sz2, one, pA, lda, pB, nb, zero, pC, nb, batchCount);

                fill_panel_ptrs_kernel<DevT><<<pgrid, 256, 0, stream>>>(
                    k0, 0, 3, p, sz, nb, tmp_ld,
                    reinterpret_cast<DevT* const*>(Aarray), lda,
                    reinterpret_cast<DevT*>(d_inv), reinterpret_cast<DevT*>(d_W), reinterpret_cast<DevT*>(d_tmp),
                    batchCount, reinterpret_cast<DevT**>(pA), reinterpret_cast<DevT**>(pB), reinterpret_cast<DevT**>(pC));
                GPU_CHECK(gpuGetLastError());
                blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
                    handle, 'N', 'N', sz, sz2, sz, neg_one, pA, nb, pB, nb, zero, pC, nb, batchCount);
            }
        }
    };

    // Solve A21 <- A21 * L11^{-H} (into d_tmp and copied to A21) and update A22 -= tmp * tmp^H.
    auto trsm_and_update = [&](int k0, int jb, int rem, bool allow_herk4) {
        fill_panel_ptrs_kernel<DevT><<<pgrid, 256, 0, stream>>>(
            k0, 0, 0, 0, jb, nb, tmp_ld,
            reinterpret_cast<DevT* const*>(Aarray), lda,
            reinterpret_cast<DevT*>(d_inv), reinterpret_cast<DevT*>(d_W), reinterpret_cast<DevT*>(d_tmp),
            batchCount, reinterpret_cast<DevT**>(pA), reinterpret_cast<DevT**>(pB), reinterpret_cast<DevT**>(pC));
        GPU_CHECK(gpuGetLastError());
        blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
            handle, 'N', 'N', rem, jb, jb, one, pA, lda, pB, nb, zero, pC, tmp_ld, batchCount);

        copy_tmp_to_A21_kernel<DevT><<<dim3((rem + 15) / 16, (jb + 15) / 16, gy_diag), dim3(16, 16, 1), 0, stream>>>(
            k0, jb, rem, tmp_ld, reinterpret_cast<const DevT*>(d_tmp), nb,
            reinterpret_cast<DevT* const*>(Aarray), lda, batchCount);
        GPU_CHECK(gpuGetLastError());

        if (allow_herk4 && is_complex && rem >= 512) {
            const long long c_off = static_cast<long long>(k0 + jb) * (ld + 1);
            const bool multi = handle->batched_lanes_ready && batchCount >= 4;
            const int lanes = multi ? std::min(batchCount, DdlaStream::kBatchedSolverLanes) : 1;
            for (int base_b = 0; base_b < batchCount; base_b += kHostChunk) {
                const int cnt = std::min(kHostChunk, batchCount - base_b);
                if (!staged_once) {
                    GPU_CHECK(gpuMemcpyAsync(h_A_stack, Aarray + base_b,
                        static_cast<std::size_t>(cnt) * sizeof(T*), gpuMemcpyDeviceToHost, stream));
                    GPU_CHECK(gpuStreamSynchronize(stream));
                }
                if (multi) {
                    GPU_CHECK(gpuEventRecord(static_cast<gpuEvent_t>(handle->batched_start), stream));
                    for (int l = 0; l < lanes; ++l) {
                        auto* const ls = static_cast<gpuStream_t>(handle->batched_streams[l]);
                        auto* const lb = static_cast<gpublasHandle_t>(handle->batched_blas[l]);
                        GPU_CHECK(gpuStreamWaitEvent(ls, static_cast<gpuEvent_t>(handle->batched_start), 0));
                        for (int i = l; i < cnt; i += lanes) {
                            const int bi = base_b + i;
                            const T* const ab = d_tmp + static_cast<long long>(bi) * tmp_stride;
                            T* const cb = h_A_stack[i] + c_off;
                            BLAS_CHECK(gpublasSyrkHerkLowerN<T>(lb, rem, jb, r_neg_one, ab, tmp_ld, r_one, cb, lda));
                        }
                        GPU_CHECK(gpuEventRecord(static_cast<gpuEvent_t>(handle->batched_done[l]), ls));
                    }
                    for (int l = 0; l < lanes; ++l)
                        GPU_CHECK(gpuStreamWaitEvent(stream, static_cast<gpuEvent_t>(handle->batched_done[l]), 0));
                } else {
                    for (int i = 0; i < cnt; ++i) {
                        const int bi = base_b + i;
                        const T* const ab = d_tmp + static_cast<long long>(bi) * tmp_stride;
                        T* const cb = h_A_stack[i] + c_off;
                        BLAS_CHECK(gpublasSyrkHerkLowerN<T>(blas, rem, jb, r_neg_one, ab, tmp_ld, r_one, cb, lda));
                    }
                }
            }
        } else {
            fill_panel_ptrs_kernel<DevT><<<pgrid, 256, 0, stream>>>(
                k0, 0, 1, 0, jb, nb, tmp_ld,
                reinterpret_cast<DevT* const*>(Aarray), lda,
                reinterpret_cast<DevT*>(d_inv), reinterpret_cast<DevT*>(d_W), reinterpret_cast<DevT*>(d_tmp),
                batchCount, reinterpret_cast<DevT**>(pA), reinterpret_cast<DevT**>(pB), reinterpret_cast<DevT**>(pC));
            GPU_CHECK(gpuGetLastError());
            blas_impl::gemmBatched_run<DdlaBackend::GPU, T>(
                handle, 'N', 'C', rem, rem, jb, neg_one, pA, tmp_ld, pA, tmp_ld, one, pB, lda, batchCount);
        }
    };

    // Factor diagonal block A[k0:k0+jb, k0:k0+jb] using 2-level blocking (128 -> 32).
    auto factor_diag_32 = [&](int k0, int jb) {
        for (int p = 0; p < jb; p += kPanelNB) {
            const int pb = std::min(kPanelNB, jb - p);
            const int prem = jb - p - pb;
            potrf_panel_lower_kernel<DevT, R, kPanelNB><<<bgrid, dim3(32, 8, 1), 0, stream>>>(
                k0 + p, pb, reinterpret_cast<DevT* const*>(Aarray), lda, infoArray, batchCount);
            GPU_CHECK(gpuGetLastError());
            if (prem > 0) {
                invert_lower_to_inv(k0 + p, pb);
                trsm_and_update(k0 + p, pb, prem, false);
            }
        }
    };

    for (int k = 0; k < n; k += nb) {
        const int jb = std::min(nb, n - k);

        // 1. Factor diagonal block L11 (jb x jb).
        if (jb > 128) {
            constexpr int kSubNB = 128;
            for (int q = 0; q < jb; q += kSubNB) {
                const int qb = std::min(kSubNB, jb - q);
                const int qrem = jb - q - qb;
                factor_diag_32(k + q, qb);
                if (qrem > 0) {
                    invert_lower_to_inv(k + q, qb);
                    trsm_and_update(k + q, qb, qrem, false);
                }
            }
        } else {
            factor_diag_32(k, jb);
        }

        const int rem = n - k - jb;
        if (rem <= 0) continue;

        // 2-4. Invert L11 -> L11^{-H}, solve A21, and update A22.
        invert_lower_to_inv(k, jb);
        trsm_and_update(k, jb, rem, use_herk_possible);
    }

    if (upper && n > 1) {
        const unsigned gxy = static_cast<unsigned>((n + 15) / 16);
        const unsigned gz = static_cast<unsigned>(std::min(batchCount, 32768));
        conj_flip_tri_kernel<DevT><<<dim3(gxy, gxy, gz), dim3(16, 16, 1), 0, stream>>>(
            false, n, reinterpret_cast<DevT* const*>(Aarray), lda, batchCount);
        GPU_CHECK(gpuGetLastError());
    }
}

#define INSTANTIATE_POTRF_GPU(TYPE)                                            \
    template void potrf_batched_gpu_launch<TYPE>(                              \
        const DdlaHandle_t&, bool, int, TYPE* const[], int, int*, int,         \
        void*, std::size_t)

DDLA_FOR_EACH_TYPE(INSTANTIATE_POTRF_GPU)
#undef INSTANTIATE_POTRF_GPU

#endif // DDLA_HAS_GPU

} // namespace lapack_impl
} // namespace ddla
